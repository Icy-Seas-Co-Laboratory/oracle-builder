#!/usr/bin/env python3
"""Sign a private macOS desktop runtime without ``codesign --deep``.

Every Mach-O leaf is signed explicitly before the outer application bundle.
Only fixed, manifest-backed process executables receive JIT entitlements. Node
and ordinary Python hosts use MAP_JIT. Pelagia Server's Python hosts receive an
additional LLVM compatibility exception only when its pinned Numba/llvmlite
runtime is present. The Tauri host and loaded libraries receive no exceptions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import plistlib
import re
import subprocess
import sys
import tempfile


DEFAULT_APP_IDENTIFIER = "org.icyseas.oracle-builder"
PELAGIA_SERVER_APP_IDENTIFIER = "org.icyseas.pelagia.server"
MACH_O_MAGICS = {
    bytes.fromhex(value)
    for value in (
        "feedface",
        "cefaedfe",
        "feedfacf",
        "cffaedfe",
        "cafebabe",
        "bebafeca",
        "cafebabf",
        "bfbafeca",
    )
}
NODE_RELATIVE_PATH = Path("Contents/Resources/resources/node")
PYTHON_RUNTIME_PREFIXES = (
    Path("Contents/Resources/resources/python-runtime"),
    Path("Contents/Resources/resources"),
)
PYTHON_LAUNCHERS = (Path("bin/python"), Path("bin/python3"), Path("bin/python3.12"))
ORACLE_REQUIRED_JIT_HOSTS = {
    NODE_RELATIVE_PATH,
    *(PYTHON_RUNTIME_PREFIXES[0] / launcher for launcher in PYTHON_LAUNCHERS),
}
EXPECTED_JIT_ENTITLEMENTS = {"com.apple.security.cs.allow-jit": True}
EXPECTED_PYTHON_LLVM_ENTITLEMENTS = {
    "com.apple.security.cs.allow-jit": True,
    "com.apple.security.cs.allow-unsigned-executable-memory": True,
}
SERVER_LLVM_LIBRARY = Path(
    "lib/python{major}.{minor}/site-packages/llvmlite/binding/libllvmlite.dylib"
)
SERVER_NUMBA_PACKAGE = Path("lib/python{major}.{minor}/site-packages/numba/__init__.py")
IDENTITY_PATTERN = re.compile(r'^\s*\d+\)\s+([0-9A-Fa-f]{40})\s+"([^"]+)"')


def run(*arguments: str | os.PathLike[str], check: bool = True) -> subprocess.CompletedProcess[bytes]:
    result = subprocess.run(
        [os.fspath(argument) for argument in arguments],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if check and result.returncode:
        output = (result.stdout + result.stderr).decode(errors="replace").strip()
        raise RuntimeError(f"command failed ({result.returncode}): {arguments[0]}\n{output}")
    return result


def resolve_developer_id(selector: str) -> tuple[str, str]:
    """Return the exact certificate fingerprint and name for *selector*."""

    result = run("security", "find-identity", "-v", "-p", "codesigning")
    identities = []
    for line in result.stdout.decode(errors="replace").splitlines():
        match = IDENTITY_PATTERN.match(line)
        if match:
            identities.append((match.group(1).upper(), match.group(2)))
    normalized = selector.strip()
    matches = [
        identity
        for identity in identities
        if normalized.upper() == identity[0] or normalized == identity[1]
    ]
    if len(matches) != 1:
        raise RuntimeError(
            "the signing identity must select exactly one valid keychain identity"
        )
    fingerprint, name = matches[0]
    if not name.startswith("Developer ID Application:"):
        raise RuntimeError("macOS beta distribution requires a Developer ID Application identity")
    return fingerprint, name


def is_mach_o(path: Path) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    try:
        with path.open("rb") as handle:
            return handle.read(4) in MACH_O_MAGICS
    except OSError:
        return False


def mach_o_files(app: Path) -> list[Path]:
    files = [path for path in app.rglob("*") if is_mach_o(path)]
    return sorted(files, key=lambda path: (len(path.parts), str(path)), reverse=True)


def embedded_identifier(
    app: Path, path: Path, app_identifier: str = DEFAULT_APP_IDENTIFIER
) -> str:
    relative = path.relative_to(app).as_posix().encode()
    suffix = hashlib.sha256(relative).hexdigest()[:20]
    return f"{app_identifier}.embedded.{suffix}"


def app_bundle_metadata(app: Path) -> dict[str, object]:
    value = plistlib.loads((app / "Contents/Info.plist").read_bytes())
    if not isinstance(value, dict):
        raise RuntimeError("the application Info.plist is invalid")
    return value


def jit_hosts(app: Path) -> set[Path]:
    """Discover only the fixed Node and manifest-backed Python process hosts."""

    hosts: set[Path] = set()
    node = app / NODE_RELATIVE_PATH
    if node.exists():
        if not is_mach_o(node):
            raise RuntimeError("the fixed Node host is not a regular Mach-O executable")
        hosts.add(NODE_RELATIVE_PATH)

    for prefix in PYTHON_RUNTIME_PREFIXES:
        absolute_prefix = app / prefix
        launchers = [prefix / launcher for launcher in PYTHON_LAUNCHERS]
        existing = [relative for relative in launchers if (app / relative).exists()]
        manifest = absolute_prefix / "runtime-manifest.json"
        if existing and not manifest.is_file():
            raise RuntimeError(f"Python launchers exist without {manifest.relative_to(app)}")
        if not manifest.exists():
            continue
        try:
            metadata = json.loads(manifest.read_bytes())
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(f"invalid private-runtime manifest: {manifest}") from error
        if not isinstance(metadata, dict):
            raise RuntimeError(f"invalid private-runtime manifest: {manifest}")
        # The Client stages Node at the same resource root used by Server's
        # Python prefix. Its manifest must not create a Python JIT exception.
        if (
            prefix == PYTHON_RUNTIME_PREFIXES[1]
            and not existing
            and "python" not in metadata
            and metadata.get("schema") == 1
            and metadata.get("application") == "pelagia-client"
            and isinstance(metadata.get("node"), str)
            and NODE_RELATIVE_PATH in hosts
        ):
            continue
        declared = Path(str(metadata.get("python", "")))
        if declared not in PYTHON_LAUNCHERS or not (absolute_prefix / declared).is_file():
            raise RuntimeError(f"private-runtime manifest has an invalid Python launcher: {manifest}")
        if not existing:
            raise RuntimeError(f"private-runtime manifest has no Python launchers: {manifest}")
        for relative in existing:
            if not is_mach_o(app / relative):
                raise RuntimeError(f"private Python host is not Mach-O: {relative}")
            hosts.add(relative)
    return hosts


def _python_hosts(hosts: set[Path]) -> set[Path]:
    return {
        host
        for host in hosts
        if any(host.parent == prefix / "bin" for prefix in PYTHON_RUNTIME_PREFIXES)
    }


def _server_runtime_root(app: Path) -> Path:
    runtime = app / PYTHON_RUNTIME_PREFIXES[1]
    try:
        app_root = app.resolve(strict=True)
        if runtime.is_symlink():
            raise RuntimeError("Pelagia Server's private runtime must not be a symbolic link")
        runtime_root = runtime.resolve(strict=True)
    except OSError as error:
        raise RuntimeError("Pelagia Server's private runtime is missing") from error
    if not runtime_root.is_relative_to(app_root):
        raise RuntimeError("Pelagia Server's private runtime escapes the application bundle")
    return runtime_root


def _server_llvm_python_hosts(app: Path, hosts: set[Path]) -> set[Path]:
    """Validate the exact packaged runtime that needs LLVM's non-MAP_JIT path."""

    server_prefix = PYTHON_RUNTIME_PREFIXES[1]
    python_hosts = _python_hosts(hosts)
    if not python_hosts or any(host.parent != server_prefix / "bin" for host in python_hosts):
        raise RuntimeError("Pelagia Server has an unexpected private Python host layout")

    manifest = app / server_prefix / "runtime-manifest.json"
    try:
        metadata = json.loads(manifest.read_bytes())
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"invalid Pelagia Server runtime manifest: {manifest}") from error
    if not isinstance(metadata, dict):
        raise RuntimeError(f"invalid Pelagia Server runtime manifest: {manifest}")
    packages = metadata.get("installed_packages")
    if metadata.get("schema") != 1 or not isinstance(packages, list) or not all(
        isinstance(package, str) for package in packages
    ):
        raise RuntimeError(f"invalid Pelagia Server runtime manifest: {manifest}")

    pinned: dict[str, list[str]] = {"numba": [], "llvmlite": []}
    for package in packages:
        match = re.fullmatch(r"(?i)(numba|llvmlite)==([^\s=]+)", package)
        if match:
            pinned[match.group(1).lower()].append(match.group(2))
    if any(len(versions) != 1 for versions in pinned.values()):
        raise RuntimeError(
            "Pelagia Server's LLVM exception requires exactly one pinned numba and llvmlite"
        )

    version = metadata.get("python_version")
    match = re.fullmatch(r"Python (\d+)\.(\d+)\.\d+", version) if isinstance(version, str) else None
    if not match:
        raise RuntimeError("Pelagia Server runtime manifest has an invalid Python version")
    values = {"major": match.group(1), "minor": match.group(2)}
    runtime = app / server_prefix
    runtime_root = _server_runtime_root(app)
    llvm_library = runtime / Path(str(SERVER_LLVM_LIBRARY).format(**values))
    numba_package = runtime / Path(str(SERVER_NUMBA_PACKAGE).format(**values))
    if not is_mach_o(llvm_library):
        raise RuntimeError("Pelagia Server's declared llvmlite runtime library is missing")
    if numba_package.is_symlink() or not numba_package.is_file():
        raise RuntimeError("Pelagia Server's declared numba runtime package is missing")
    try:
        resolved_library = llvm_library.resolve(strict=True)
        resolved_numba = numba_package.resolve(strict=True)
    except OSError as error:
        raise RuntimeError("Pelagia Server's declared scientific runtime is missing") from error
    if not resolved_library.is_relative_to(runtime_root):
        raise RuntimeError("Pelagia Server's llvmlite runtime library escapes the private runtime")
    if not resolved_numba.is_relative_to(runtime_root):
        raise RuntimeError("Pelagia Server's numba runtime package escapes the private runtime")
    return python_hosts


def entitlement_policy(app: Path, app_identifier: str) -> dict[Path, dict[str, object]]:
    """Return exact entitlements per process host, failing closed on Server metadata."""

    if app_identifier == PELAGIA_SERVER_APP_IDENTIFIER:
        _server_runtime_root(app)
    hosts = jit_hosts(app)
    policy = {host: dict(EXPECTED_JIT_ENTITLEMENTS) for host in hosts}
    if app_identifier == PELAGIA_SERVER_APP_IDENTIFIER:
        for host in _server_llvm_python_hosts(app, hosts):
            policy[host] = dict(EXPECTED_PYTHON_LLVM_ENTITLEMENTS)
    return policy


def entitlements(path: Path) -> dict[str, object]:
    result = run("codesign", "-d", "--entitlements", ":-", path)
    output = result.stdout + result.stderr
    start = output.find(b"<?xml")
    end = output.find(b"</plist>")
    if start < 0 or end < 0:
        return {}
    value = plistlib.loads(output[start : end + len(b"</plist>")])
    if not isinstance(value, dict):
        raise RuntimeError(f"codesign returned invalid entitlements for {path}")
    return value


def signing_details(path: Path) -> str:
    result = run("codesign", "-dv", "--verbose=4", path)
    return (result.stdout + result.stderr).decode(errors="replace")


def code_directory_hash(path: Path) -> str:
    match = re.search(r"^CDHash=(.+)$", signing_details(path), re.MULTILINE)
    if not match:
        raise RuntimeError(f"signed code has no CDHash: {path}")
    return match.group(1)


def signing_certificate_fingerprint(path: Path) -> str:
    """Return Apple's SHA-1 identity fingerprint for the leaf certificate."""

    with tempfile.TemporaryDirectory(prefix="oracle-signature-certificate-") as directory:
        prefix = Path(directory) / "certificate"
        run("codesign", "-d", f"--extract-certificates={prefix}", path)
        certificate = Path(f"{prefix}0").read_bytes()
    return hashlib.sha1(certificate, usedforsecurity=False).hexdigest().upper()


def sign_app(
    app: Path,
    fingerprint: str,
    entitlements_path: Path,
    python_entitlements_path: Path,
    app_identifier: str,
) -> int:
    leaves = mach_o_files(app)
    executable = str(app_bundle_metadata(app).get("CFBundleExecutable", ""))
    main = app / "Contents/MacOS" / executable
    if main not in leaves:
        raise RuntimeError("the native application executable is missing")
    policy = entitlement_policy(app, app_identifier)
    if app_identifier == DEFAULT_APP_IDENTIFIER:
        missing = sorted(str(path) for path in ORACLE_REQUIRED_JIT_HOSTS - policy.keys())
        if missing:
            raise RuntimeError(f"private runtime is missing JIT hosts: {', '.join(missing)}")
    if plistlib.loads(entitlements_path.read_bytes()) != EXPECTED_JIT_ENTITLEMENTS:
        raise RuntimeError("the JIT entitlement file contains an unexpected exception")
    if (
        EXPECTED_PYTHON_LLVM_ENTITLEMENTS in policy.values()
        and plistlib.loads(python_entitlements_path.read_bytes())
        != EXPECTED_PYTHON_LLVM_ENTITLEMENTS
    ):
        raise RuntimeError("the Python LLVM entitlement file contains an unexpected exception")

    inner = [path for path in leaves if path != main]
    print(f"Signing {len(inner)} embedded Mach-O files with hardened runtime")
    for index, path in enumerate(inner, start=1):
        relative = path.relative_to(app)
        arguments: list[str | os.PathLike[str]] = [
            "codesign",
            "--force",
            "--sign",
            fingerprint,
            "--timestamp",
            "--options",
            "runtime",
            "--identifier",
            embedded_identifier(app, path, app_identifier),
        ]
        expected = policy.get(relative)
        if expected == EXPECTED_JIT_ENTITLEMENTS:
            arguments.extend(("--entitlements", entitlements_path))
        elif expected == EXPECTED_PYTHON_LLVM_ENTITLEMENTS:
            arguments.extend(("--entitlements", python_entitlements_path))
        arguments.append(path)
        run(*arguments)
        if index % 50 == 0:
            print(f"  signed {index}/{len(inner)}")

    print("Signing the outer application bundle")
    run(
        "codesign",
        "--force",
        "--sign",
        fingerprint,
        "--timestamp",
        "--options",
        "runtime",
        app,
    )
    return len(leaves)


def verify_app(app: Path, expected_fingerprint: str, expected_name: str) -> int:
    leaves = mach_o_files(app)
    if not leaves:
        raise RuntimeError("the application contains no Mach-O code")
    app_identifier = str(app_bundle_metadata(app).get("CFBundleIdentifier", ""))
    policy = entitlement_policy(app, app_identifier)
    run("codesign", "--verify", "--strict", "--deep", app)
    team_identifier: str | None = None
    for path in [*leaves, app]:
        run("codesign", "--verify", "--strict", path)
        details = signing_details(path)
        if "flags=0x10000(runtime)" not in details:
            raise RuntimeError(f"hardened runtime is missing from {path}")
        if "Timestamp=" not in details:
            raise RuntimeError(f"secure timestamp is missing from {path}")
        match = re.search(r"^TeamIdentifier=(.+)$", details, re.MULTILINE)
        if not match:
            raise RuntimeError(f"TeamIdentifier is missing from {path}")
        if team_identifier is None:
            team_identifier = match.group(1)
        elif team_identifier != match.group(1):
            raise RuntimeError(f"foreign TeamIdentifier remains on {path}")
        authorities = re.findall(r"^Authority=(.+)$", details, re.MULTILINE)
        if not authorities or authorities[0] != expected_name:
            raise RuntimeError(f"unexpected signing authority on {path}")

        expected = policy.get(path.relative_to(app), {}) if path != app else {}
        actual = entitlements(path)
        if actual != expected:
            raise RuntimeError(f"unexpected entitlements on {path}: {sorted(actual)}")

    certificate = signing_details(app)
    authority = re.search(r"^Authority=(.+)$", certificate, re.MULTILINE)
    if not authority or not authority.group(1).startswith("Developer ID Application:"):
        raise RuntimeError("the outer app does not have a Developer ID Application signature")
    if signing_certificate_fingerprint(app) != expected_fingerprint:
        raise RuntimeError("the outer app was not signed by the selected certificate")
    print(
        f"Verified {len(leaves)} Mach-O files, TeamIdentifier={team_identifier}, "
        "hardened runtime, timestamps, and exact entitlement allowlist"
    )
    return len(leaves)


def run_server_scientific_smoke(app: Path) -> None:
    """Run the signed Server runtime probe before any Apple submission."""

    script = Path(__file__).with_name("test_signed_macos_scientific_runtime.py")
    if not script.is_file():
        raise RuntimeError("the Pelagia Server signed scientific-runtime probe is missing")
    result = run(sys.executable, script, "--app", app)
    output = result.stdout.decode(errors="replace").strip()
    print(f"Verified signed Pelagia Server scientific runtime: {output}")


def path_is_within(path: Path, directory: Path) -> bool:
    try:
        path.relative_to(directory)
    except ValueError:
        return False
    return True


def safe_dmg_output(app: Path, requested: Path) -> Path:
    """Resolve only the parent, never following the output leaf as a symlink."""

    expanded = requested.expanduser()
    if expanded.is_symlink():
        raise RuntimeError("the DMG output must not be a symbolic link")
    parent = expanded.parent.resolve(strict=True)
    output = parent / expanded.name
    if output.exists() and not output.is_file():
        raise RuntimeError("the DMG output must be a regular file or a new path")
    app_root = app.resolve(strict=True)
    bundle_root = app_root.parent.parent
    support_roots = (
        (bundle_root / "dmg").resolve(strict=True),
        (bundle_root / "share").resolve(strict=True),
    )
    if path_is_within(output, app_root) or any(
        path_is_within(output, support_root) for support_root in support_roots
    ):
        raise RuntimeError("the DMG output must be outside the app and bundler support tree")
    return output


def build_dmg(app: Path, output: Path, fingerprint: str) -> Path:
    bundle_root = app.parent.parent
    dmg_directory = bundle_root / "dmg"
    creator = dmg_directory / "bundle_dmg.sh"
    volume_icon = dmg_directory / "icon.icns"
    if not creator.is_file() or not volume_icon.is_file():
        raise RuntimeError("Tauri's generated DMG support files are missing; build the app first")
    if (app / ".DS_Store").exists():
        raise RuntimeError("remove the app-root .DS_Store before signing; DMG creation would mutate it")
    output = safe_dmg_output(app, output)
    print(f"Rebuilding read-only DMG from the signed app: {output}")
    metadata = app_bundle_metadata(app)
    product_name = str(metadata.get("CFBundleDisplayName") or metadata.get("CFBundleName") or app.stem)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.stem}.", suffix=".dmg", dir=output.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    temporary.unlink()
    try:
        run(
            creator,
            "--volname",
            product_name,
            "--icon",
            app.name,
            "180",
            "170",
            "--app-drop-link",
            "480",
            "170",
            "--window-size",
            "660",
            "400",
            "--hide-extension",
            app.name,
            "--volicon",
            volume_icon,
            temporary,
            app,
        )
        run("codesign", "--force", "--sign", fingerprint, "--timestamp", temporary)
        run("codesign", "--verify", "--strict", temporary)
        details = signing_details(temporary)
        if "Timestamp=" not in details:
            raise RuntimeError("secure timestamp is missing from the DMG")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    print("Verified the signed, timestamped DMG")
    return output


def notary_credentials(args: argparse.Namespace) -> tuple[str, ...] | None:
    profile = args.notary_keychain_profile
    key_path = args.notary_api_key_path
    key_id = args.notary_api_key_id
    issuer = args.notary_api_issuer
    if profile and (key_path or key_id or issuer):
        raise RuntimeError("notary keychain-profile and API-key authentication are mutually exclusive")
    if profile:
        return ("--keychain-profile", profile)
    values = (key_path, key_id, issuer)
    if any(values) and not all(values):
        raise RuntimeError("API-key notarization requires key path, key ID, and issuer")
    if key_path:
        resolved = Path(key_path).expanduser().resolve()
        if not resolved.is_file():
            raise RuntimeError("the notarization API private-key path is not a file")
        return ("--key", os.fspath(resolved), "--key-id", key_id, "--issuer", issuer)
    return None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def submit_to_notary(path: Path, credentials: tuple[str, ...]) -> dict[str, object]:
    result = run(
        "xcrun",
        "notarytool",
        "submit",
        path,
        *credentials,
        "--wait",
        "--output-format",
        "json",
    )
    try:
        response = json.loads(result.stdout)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("notarytool did not return a JSON result") from error
    if not isinstance(response, dict):
        raise RuntimeError("notarytool returned an invalid result")
    if response.get("status") != "Accepted":
        raise RuntimeError(f"Apple notarization status was {response.get('status', 'unknown')}")
    submission_id = response.get("id")
    if not isinstance(submission_id, str) or not submission_id:
        raise RuntimeError("accepted notarization result has no submission ID")
    log_result = run("xcrun", "notarytool", "log", submission_id, *credentials)
    try:
        log = json.loads(log_result.stdout)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("notarytool did not return a JSON log") from error
    if not isinstance(log, dict):
        raise RuntimeError("notarytool returned an invalid log")
    issues = log.get("issues")
    if issues not in (None, []):
        raise RuntimeError("Apple accepted the submission but its notary log contains issues")
    return {"id": submission_id, "status": "Accepted", "log": log}


def notarize_app(app: Path, credentials: tuple[str, ...]) -> dict[str, object]:
    """Notarize and staple the app before it is copied into the DMG."""

    with tempfile.TemporaryDirectory(prefix="oracle-app-notarization-") as directory:
        archive = Path(directory) / f"{app.name}.zip"
        run("ditto", "-c", "-k", "--keepParent", app, archive)
        archive_sha256 = sha256_file(archive)
        print("Submitting the signed application archive to Apple's notary service")
        submission = submit_to_notary(archive, credentials)
    print("Apple accepted the application; stapling its ticket before DMG creation")
    run("xcrun", "stapler", "staple", app)
    run("xcrun", "stapler", "validate", app)
    run("codesign", "--verify", "--strict", "--deep", app)
    run("spctl", "--assess", "--type", "execute", "--verbose=4", app)
    return {
        "archive_sha256": archive_sha256,
        "cdhash": code_directory_hash(app),
        "submission": submission,
    }


def validate_dmg_payload(
    dmg: Path,
    app_name: str,
    expected_cdhash: str,
    expected_fingerprint: str,
    expected_name: str,
) -> None:
    """Mount at a private path and prove the one payload app is the accepted app."""

    with tempfile.TemporaryDirectory(prefix="oracle-notarized-dmg-") as directory:
        mount_point = Path(directory) / "mount"
        mount_point.mkdir()
        attached_device: str | None = None
        try:
            attachment = run(
                "hdiutil",
                "attach",
                "-readonly",
                "-nobrowse",
                "-mountpoint",
                mount_point,
                "-plist",
                dmg,
            )
            value = plistlib.loads(attachment.stdout)
            entities = value.get("system-entities", []) if isinstance(value, dict) else []
            devices = [
                item["dev-entry"]
                for item in entities
                if isinstance(item, dict) and isinstance(item.get("dev-entry"), str)
            ]
            attached_device = devices[0] if devices else None
            reported = {
                Path(item["mount-point"]).resolve()
                for item in entities
                if isinstance(item, dict) and isinstance(item.get("mount-point"), str)
            }
            if reported != {mount_point.resolve()} or not os.path.ismount(mount_point):
                raise RuntimeError("the notarized DMG did not mount at its owned mount point")
            payload_apps = [entry for entry in mount_point.iterdir() if entry.suffix == ".app"]
            if (
                len(payload_apps) != 1
                or payload_apps[0].name != app_name
                or payload_apps[0].is_symlink()
                or not payload_apps[0].is_dir()
            ):
                raise RuntimeError("the notarized DMG must contain exactly the expected payload app")
            embedded_app = payload_apps[0]
            if code_directory_hash(embedded_app) != expected_cdhash:
                raise RuntimeError("the DMG payload app does not match the accepted application")
            run("xcrun", "stapler", "validate", embedded_app)
            verify_app(embedded_app, expected_fingerprint, expected_name)
            run("spctl", "--assess", "--type", "execute", "--verbose=4", embedded_app)
        finally:
            run("hdiutil", "detach", attached_device or mount_point, check=False)
            if os.path.ismount(mount_point):
                run("hdiutil", "detach", "-force", mount_point, check=False)
            if os.path.ismount(mount_point):
                raise RuntimeError("could not detach the owned DMG mount point")


def write_notary_evidence(path: Path, evidence: dict[str, object]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(evidence, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def notarize_dmg(
    dmg: Path,
    app_name: str,
    credentials: tuple[str, ...],
    app_evidence: dict[str, object],
    expected_fingerprint: str,
    expected_name: str,
) -> None:
    """Notarize the DMG containing an already stapled application."""

    signed_sha256 = sha256_file(dmg)
    print("Submitting the final signed DMG to Apple's notary service")
    submission = submit_to_notary(dmg, credentials)
    print("Apple accepted the DMG; stapling its ticket")
    run("xcrun", "stapler", "staple", dmg)
    run("xcrun", "stapler", "validate", dmg)
    run("codesign", "--verify", "--strict", dmg)
    run(
        "spctl",
        "--assess",
        "--type",
        "open",
        "--context",
        "context:primary-signature",
        "--verbose=4",
        dmg,
    )
    accepted_cdhash = app_evidence.get("cdhash")
    if not isinstance(accepted_cdhash, str) or not accepted_cdhash:
        raise RuntimeError("application notarization evidence has no CDHash")
    validate_dmg_payload(
        dmg, app_name, accepted_cdhash, expected_fingerprint, expected_name
    )
    evidence = {
        "schema": 1,
        "application": app_evidence,
        "dmg": {
            "signed_sha256": signed_sha256,
            "stapled_sha256": sha256_file(dmg),
            "submission": submission,
        },
    }
    evidence_path = dmg.with_suffix(f"{dmg.suffix}.notary.json")
    write_notary_evidence(evidence_path, evidence)
    print(f"Validated both offline tickets; wrote notarization evidence to {evidence_path}")


def package_dmg(
    app: Path,
    output: Path,
    fingerprint: str,
    identity_name: str,
    credentials: tuple[str, ...] | None,
) -> Path:
    """Preserve the required app-notary -> DMG-build -> DMG-notary order."""

    app_evidence = notarize_app(app, credentials) if credentials is not None else None
    if app_evidence is not None:
        verify_app(app, fingerprint, identity_name)
    dmg = build_dmg(app, output, fingerprint)
    if credentials is not None:
        assert app_evidence is not None
        notarize_dmg(
            dmg,
            app.name,
            credentials,
            app_evidence,
            fingerprint,
            identity_name,
        )
    return dmg


def validate_mode(args: argparse.Namespace) -> None:
    if args.verify_only and (args.dmg_output is not None or args.notarize):
        raise RuntimeError("--verify-only cannot be combined with packaging or notarization")


def parse_args() -> argparse.Namespace:
    default_entitlements = (
        Path(__file__).resolve().parents[1] / "deploy/desktop/macos-jit.entitlements.plist"
    )
    default_python_entitlements = (
        Path(__file__).resolve().parents[1]
        / "deploy/desktop/macos-python-llvm.entitlements.plist"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, required=True, help="existing Tauri .app bundle to sign")
    parser.add_argument(
        "--app-identifier",
        default=DEFAULT_APP_IDENTIFIER,
        help="exact CFBundleIdentifier expected in the input app",
    )
    parser.add_argument(
        "--identity",
        default=os.environ.get("APPLE_SIGNING_IDENTITY"),
        help="Developer ID Application name or SHA-1 fingerprint (default: APPLE_SIGNING_IDENTITY)",
    )
    parser.add_argument("--entitlements", type=Path, default=default_entitlements)
    parser.add_argument(
        "--python-entitlements", type=Path, default=default_python_entitlements
    )
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--dmg-output", type=Path, help="rebuild and sign a DMG after app verification")
    parser.add_argument(
        "--notarize",
        action="store_true",
        help="notarize/staple the app, then build, notarize, and staple the DMG",
    )
    authentication = parser.add_mutually_exclusive_group()
    authentication.add_argument(
        "--notary-keychain-profile",
        default=os.environ.get("APPLE_NOTARY_KEYCHAIN_PROFILE"),
    )
    authentication.add_argument(
        "--notary-api-key-path",
        type=Path,
        default=os.environ.get("APPLE_API_KEY_PATH"),
    )
    parser.add_argument("--notary-api-key-id", default=os.environ.get("APPLE_API_KEY"))
    parser.add_argument("--notary-api-issuer", default=os.environ.get("APPLE_API_ISSUER"))
    return parser.parse_args()


def main() -> int:
    if sys.platform != "darwin":
        raise RuntimeError("macOS signing must run on a Mac")
    args = parse_args()
    validate_mode(args)
    app = args.app.resolve()
    if not app.is_dir() or app.suffix != ".app":
        raise RuntimeError("--app must name an existing .app bundle")
    if str(app_bundle_metadata(app).get("CFBundleIdentifier", "")) != args.app_identifier:
        raise RuntimeError(f"refusing to sign an app other than {args.app_identifier}")
    if not args.identity:
        raise RuntimeError("pass --identity or set APPLE_SIGNING_IDENTITY")
    credentials = notary_credentials(args)
    if args.notarize and (not args.dmg_output or credentials is None):
        raise RuntimeError("--notarize requires --dmg-output and one complete authentication method")
    if not args.notarize and credentials is not None:
        raise RuntimeError("notary credentials were provided without the explicit --notarize flag")
    fingerprint, name = resolve_developer_id(args.identity)
    print(f"Using {name} ({fingerprint})")
    if not args.verify_only:
        sign_app(
            app,
            fingerprint,
            args.entitlements.resolve(),
            args.python_entitlements.resolve(),
            args.app_identifier,
        )
    verify_app(app, fingerprint, name)
    if not args.verify_only and args.app_identifier == PELAGIA_SERVER_APP_IDENTIFIER:
        run_server_scientific_smoke(app)
    if args.dmg_output:
        package_dmg(
            app,
            args.dmg_output,
            fingerprint,
            name,
            credentials if args.notarize else None,
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, plistlib.InvalidFileException) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from error
