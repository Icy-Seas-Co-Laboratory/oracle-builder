#!/usr/bin/env python3
"""Fail-closed Authenticode inventory and verification for Windows releases.

This utility deliberately runs only on GitHub-hosted Windows runners. It never
exports a certificate; every release-owned signature is bound to the exact
selected thumbprint and a trusted RFC 3161 counter-signature.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import shutil
import subprocess
import tempfile
import time
import uuid

TIMESTAMP_URL = "http://ts.ssl.com"


def fail(message: str) -> None:
    raise RuntimeError(message)


def require_release_runner() -> None:
    if (os.name != "nt" or os.environ.get("GITHUB_ACTIONS") != "true"
            or os.environ.get("RUNNER_OS") != "Windows"
            or os.environ.get("RUNNER_ENVIRONMENT") != "github-hosted"):
        fail("Windows signing is restricted to a GitHub-hosted Windows release runner.")


def normalized_thumbprint(value: str) -> str:
    result = value.replace(" ", "").upper()
    if len(result) != 40 or any(character not in "0123456789ABCDEF" for character in result):
        fail("A SHA-1 CurrentUser certificate thumbprint is required.")
    return result


def checked_publisher(value: str) -> str:
    if not value.strip() or "\r" in value or "\n" in value:
        fail("--expected-publisher must be non-empty and contain no CR/LF characters.")
    return value.strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(command: list[str]) -> str:
    completed = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if completed.returncode:
        fail(f"Signing command failed ({completed.returncode}): {command[0]}")
    return completed.stdout


def signtool() -> Path:
    root = Path(os.environ.get("ProgramFiles(x86)", "")) / "Windows Kits" / "10" / "bin"
    candidates = sorted((path for path in root.rglob("signtool.exe") if path.parent.name.casefold() == "x64"), reverse=True)
    if not candidates:
        fail("signtool.exe was not found on the Windows release runner.")
    return candidates[0]


def signature(path: Path) -> dict[str, str | bool]:
    script = (
        "param([Parameter(Mandatory=$true)][string]$Target)\n"
        "$ErrorActionPreference='Stop'\n"
        "Set-StrictMode -Version Latest\n"
        "Import-Module Microsoft.PowerShell.Security -ErrorAction Stop\n"
        "$s=Get-AuthenticodeSignature -LiteralPath $Target; "
        "$timestamp=$null -ne $s.TimeStamperCertificate; "
        "[pscustomobject]@{status=[string]$s.Status;subject=if($s.SignerCertificate){[string]$s.SignerCertificate.Subject}else{''};"
        "thumbprint=if($s.SignerCertificate){[string]$s.SignerCertificate.Thumbprint}else{''};"
        "timestamp_subject=if($s.TimeStamperCertificate){[string]$s.TimeStamperCertificate.Subject}else{''};"
        "has_rfc3161_timestamp=$timestamp} | ConvertTo-Json -Compress"
    )
    with tempfile.TemporaryDirectory(prefix="desktop-signature-") as temporary:
        script_path = Path(temporary) / "inspect-signature.ps1"
        script_path.write_text(script, encoding="utf-8")
        parsed = json.loads(run(["pwsh", "-NoLogo", "-NoProfile", "-NonInteractive", "-File", str(script_path), str(path)]))
    return {key: (bool(parsed[key]) if key == "has_rfc3161_timestamp" else str(parsed[key])) for key in parsed}


def verify_authenticode(path: Path, tool: Path) -> None:
    run([str(tool), "verify", "/pa", "/all", str(path)])


def contained(path: Path, root: Path, label: str) -> Path:
    value = path.resolve()
    try:
        value.relative_to(root.resolve())
    except ValueError:
        fail(f"{label} resolves outside the declared root.")
    return value


def safe_relative(value: str, label: str) -> Path:
    path = Path(value)
    windows_path = PureWindowsPath(value)
    if (not value or path.is_absolute() or path.anchor or path.drive or windows_path.is_absolute()
            or windows_path.anchor or windows_path.drive or any(part == ".." for part in windows_path.parts)):
        fail(f"{label} must be a safe relative path.")
    return path


def break_hardlink(path: Path) -> bool:
    if path.stat().st_nlink <= 1:
        return False
    replacement = path.with_name(f".{path.name}.{uuid.uuid4().hex}.replacement")
    shutil.copy2(path, replacement)
    os.replace(replacement, path)
    return True


def exact_installer(directory: Path) -> Path:
    installers = sorted(path for path in directory.glob("*.exe") if path.is_file())
    if len(installers) != 1:
        fail(f"Expected exactly one NSIS installer in {directory}; found {len(installers)}.")
    return installers[0]


def payload_executables(root: Path) -> list[Path]:
    if not root.is_dir():
        fail(f"Payload root is missing: {root}")
    return sorted(contained(path, root, "Payload executable") for path in root.rglob("*.exe") if path.is_file())


def vendor_signature(path: Path, tool: Path) -> dict[str, str | bool]:
    verify_authenticode(path, tool)
    metadata = signature(path)
    if metadata["status"] != "Valid":
        fail(f"{path.name} has invalid Authenticode status {metadata['status']!r}.")
    return metadata


def expected_our_signature(path: Path, thumbprint: str, publisher: str, tool: Path) -> dict[str, str | bool]:
    verify_authenticode(path, tool)
    metadata = signature(path)
    if metadata["status"] != "Valid":
        fail(f"{path.name} lacks a valid Authenticode signature.")
    if metadata["thumbprint"] != thumbprint:
        fail(f"{path.name} is not signed by the selected certificate thumbprint.")
    if publisher.casefold() not in str(metadata["subject"]).casefold():
        fail(f"{path.name} signer subject does not match the expected publisher.")
    if not metadata["has_rfc3161_timestamp"] or not metadata["timestamp_subject"]:
        fail(f"{path.name} lacks a verified RFC 3161 timestamp.")
    return metadata


def sign_unsigned_payload(path: Path, thumbprint: str, publisher: str, tool: Path, root: Path) -> dict[str, object]:
    before = signature(path)
    if before["status"] == "Valid":
        vendor_signature(path, tool)
        return {"relative_path": str(path.relative_to(root)), "action": "preserved_valid_vendor_signature", "before": before, "after": before, "sha256": sha256(path)}
    if before["status"] != "NotSigned":
        fail(f"Payload executable {path.name} has invalid or tampered signature status {before['status']!r}.")
    detached = break_hardlink(path)
    run([str(tool), "sign", "/fd", "SHA256", "/tr", TIMESTAMP_URL, "/td", "SHA256", "/sha1", thumbprint, str(path)])
    after = expected_our_signature(path, thumbprint, publisher, tool)
    return {"relative_path": str(path.relative_to(root)), "action": "signed_unsigned_payload", "hardlink_broken": detached, "before": before, "after": after, "sha256": sha256(path)}


def write_proof(path: Path, proof: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(proof, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def inventory_digest(inventory: list[object]) -> str:
    return hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()


def release_environment() -> tuple[str, str]:
    mode = os.environ.get("ESIGNER_MODE_EFFECTIVE", "")
    if mode != "PROD":
        fail("Windows release evidence requires effective eSigner PROD mode.")
    source_sha = os.environ.get("GITHUB_SHA", "").strip()
    if len(source_sha) not in (40, 64) or any(character not in "0123456789abcdefABCDEF" for character in source_sha):
        fail("GITHUB_SHA must identify the exact release source revision.")
    return mode, source_sha


def read_proof(
    path: Path,
    *,
    expected_mode: str,
    thumbprint: str,
    publisher: str,
    effective_mode: str,
    source_sha: str,
) -> dict[str, object]:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        fail(f"Cannot read release proof: {exc}")
    if not isinstance(parsed, dict) or parsed.get("passed") is not True:
        fail("Release proof is missing or did not pass.")
    if parsed.get("mode") != expected_mode:
        fail(f"Expected {expected_mode} release proof.")
    if parsed.get("certificate_thumbprint") != thumbprint:
        fail("Release proof certificate thumbprint does not match the active release identity.")
    if parsed.get("expected_publisher") != publisher:
        fail("Release proof publisher does not match the active release identity.")
    if parsed.get("effective_mode") != effective_mode or effective_mode != "PROD":
        fail("Release proof was not produced in effective eSigner PROD mode.")
    if parsed.get("source_sha") != source_sha:
        fail("Release proof source revision does not match the active workflow revision.")
    inventory = parsed.get("inventory")
    if not isinstance(inventory, list) or parsed.get("inventory_sha256") != inventory_digest(inventory):
        fail("Release proof inventory digest is missing or invalid.")
    return parsed


def indexed_inventory(inventory: object) -> dict[str, dict[str, object]]:
    if not isinstance(inventory, list):
        fail("Release proof payload inventory is invalid.")
    indexed: dict[str, dict[str, object]] = {}
    for entry in inventory:
        if not isinstance(entry, dict):
            fail("Release proof contains an invalid payload inventory entry.")
        relative = entry.get("relative_path")
        digest = entry.get("sha256")
        action = entry.get("action")
        if not isinstance(relative, str) or not isinstance(digest, str):
            fail("Release proof contains an invalid payload path or digest.")
        normalized = str(safe_relative(relative, "inventory relative_path"))
        if normalized in indexed or len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest.casefold()):
            fail("Release proof contains a duplicate path or invalid SHA-256 digest.")
        if action not in {"signed_unsigned_payload", "preserved_valid_vendor_signature"}:
            fail("Release proof contains an invalid payload signing classification.")
        indexed[normalized] = entry
    return indexed


def verify_staged_inventory(
    root: Path,
    presign_proof: dict[str, object],
    thumbprint: str,
    publisher: str,
    tool: Path,
) -> list[dict[str, object]]:
    expected = indexed_inventory(presign_proof.get("inventory"))
    current = {str(path.relative_to(root)): path for path in payload_executables(root)}
    if set(current) != set(expected):
        fail("Staged payload executable set changed after pre-signing.")
    verified: list[dict[str, object]] = []
    for relative in sorted(current):
        path = current[relative]
        entry = expected[relative]
        if sha256(path) != entry["sha256"]:
            fail(f"Staged payload executable changed after pre-signing: {relative}")
        if entry["action"] == "signed_unsigned_payload":
            metadata = expected_our_signature(path, thumbprint, publisher, tool)
        else:
            metadata = vendor_signature(path, tool)
        verified.append({
            "relative_path": relative,
            "action": entry["action"],
            "sha256": entry["sha256"],
            "signature": metadata,
        })
    return verified


def verify_installed(args: argparse.Namespace, thumbprint: str, publisher: str, tool: Path, proof: dict[str, object]) -> dict[str, object]:
    if args.installer_directory is None or args.install_root is None or args.app_exe is None:
        fail("verify-installed requires --installer-directory, --install-root, and --app-exe.")
    installer = exact_installer(args.installer_directory.resolve())
    install_root = args.install_root.resolve()
    runner_temp = Path(os.environ.get("RUNNER_TEMP", "")).resolve()
    contained(install_root, runner_temp, "Install root")
    if install_root.exists():
        fail("Install root must not already exist.")
    app_relative = safe_relative(args.app_exe, "--app-exe")
    payload_relative = safe_relative(args.payload_install_root, "--payload-install-root")
    uninstaller_relative = safe_relative(args.uninstaller_exe, "--uninstaller-exe")
    main_proof = proof.get("main_exe")
    installer_proof = proof.get("installer")
    inventory = indexed_inventory(proof.get("inventory"))
    if not isinstance(main_proof, dict) or not isinstance(main_proof.get("sha256"), str):
        fail("Release proof does not contain a main executable and payload inventory.")
    if not isinstance(installer_proof, dict) or not isinstance(installer_proof.get("sha256"), str):
        fail("Release proof does not contain an installer digest.")
    if sha256(installer) != installer_proof["sha256"]:
        fail("Installer does not match the verified release proof hash.")
    installer_signature = expected_our_signature(installer, thumbprint, publisher, tool)
    uninstaller_verified = False
    uninstaller = install_root / uninstaller_relative
    try:
        run([str(installer), "/S", f"/D={install_root}"])
        installed_main = install_root / app_relative
        if not installed_main.is_file() or sha256(installed_main) != main_proof.get("sha256"):
            fail("Installed main executable does not match the staged signed executable hash.")
        main_signature = expected_our_signature(installed_main, thumbprint, publisher, tool)
        installed_entries: list[dict[str, object]] = []
        for relative, entry in sorted(inventory.items()):
            installed = install_root / payload_relative / safe_relative(relative, "inventory relative_path")
            if not installed.is_file() or sha256(installed) != entry["sha256"]:
                fail(f"Installed payload executable does not match staged hash: {relative}")
            metadata = (
                expected_our_signature(installed, thumbprint, publisher, tool)
                if entry["action"] == "signed_unsigned_payload"
                else vendor_signature(installed, tool)
            )
            installed_entries.append({"relative_path": relative, "action": entry["action"], "sha256": entry["sha256"], "signature": metadata})
        if not uninstaller.is_file():
            fail("Installed NSIS uninstaller is missing.")
        uninstaller_signature = expected_our_signature(uninstaller, thumbprint, publisher, tool)
        uninstaller_verified = True
        return {"installer_sha256": sha256(installer), "installer_signature": installer_signature, "installed_main": {"relative_path": str(app_relative), "sha256": sha256(installed_main), "signature": main_signature}, "installed_payload": installed_entries, "installed_uninstaller": {"relative_path": str(uninstaller_relative), "sha256": sha256(uninstaller), "signature": uninstaller_signature}}
    finally:
        if install_root.exists():
            copied_uninstaller = runner_temp / f"{uuid.uuid4().hex}-uninstall.exe"
            try:
                if uninstaller_verified and uninstaller.is_file():
                    shutil.copy2(uninstaller, copied_uninstaller)
                    run([str(copied_uninstaller), "/S", f"_?={install_root}"])
                    for _ in range(60):
                        if not (install_root / app_relative).exists():
                            break
                        time.sleep(1)
                    else:
                        fail("NSIS uninstall did not remove the owned installed main executable.")
            finally:
                copied_uninstaller.unlink(missing_ok=True)
                if install_root.exists():
                    shutil.rmtree(install_root)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("presign-payload", "verify-release", "verify-installed"), required=True)
    parser.add_argument("--payload-root", type=Path)
    parser.add_argument("--certificate-thumbprint", required=True)
    parser.add_argument("--expected-publisher", required=True)
    parser.add_argument("--proof", required=True, type=Path)
    parser.add_argument("--main-exe", type=Path)
    parser.add_argument("--installer-directory", type=Path)
    parser.add_argument("--presign-proof", type=Path)
    parser.add_argument("--release-proof", type=Path)
    parser.add_argument("--install-root", type=Path)
    parser.add_argument("--app-exe")
    parser.add_argument("--payload-install-root", default="resources")
    parser.add_argument("--uninstaller-exe", default="uninstall.exe")
    args = parser.parse_args()
    require_release_runner()
    thumbprint = normalized_thumbprint(args.certificate_thumbprint)
    publisher = checked_publisher(args.expected_publisher)
    tool = signtool()
    effective_mode, source_sha = release_environment()
    proof: dict[str, object] = {"mode": args.mode, "timestamp_url": TIMESTAMP_URL, "certificate_thumbprint": thumbprint, "expected_publisher": publisher, "effective_mode": effective_mode, "source_sha": source_sha, "inventory": []}
    try:
        if args.mode == "presign-payload":
            if args.payload_root is None:
                fail("presign-payload requires --payload-root.")
            root = args.payload_root.resolve()
            proof["payload_root"] = str(root)
            proof["inventory"] = [sign_unsigned_payload(path, thumbprint, publisher, tool, root) for path in payload_executables(root)]
            proof["inventory_sha256"] = inventory_digest(proof["inventory"])
        elif args.mode == "verify-release":
            if args.payload_root is None or args.main_exe is None or args.installer_directory is None or args.presign_proof is None:
                fail("verify-release requires --payload-root, --main-exe, --installer-directory, and --presign-proof.")
            root = args.payload_root.resolve(); main = args.main_exe.resolve(); installer = exact_installer(args.installer_directory.resolve())
            if not main.is_file(): fail(f"Main application executable is missing: {main}")
            presign = read_proof(args.presign_proof, expected_mode="presign-payload", thumbprint=thumbprint, publisher=publisher, effective_mode=effective_mode, source_sha=source_sha)
            proof["main_exe"] = {"sha256": sha256(main), "signature": expected_our_signature(main, thumbprint, publisher, tool)}
            proof["installer"] = {"sha256": sha256(installer), "signature": expected_our_signature(installer, thumbprint, publisher, tool)}
            proof["payload_root"] = str(root)
            proof["presign_inventory_sha256"] = presign["inventory_sha256"]
            proof["inventory"] = verify_staged_inventory(root, presign, thumbprint, publisher, tool)
            proof["inventory_sha256"] = inventory_digest(proof["inventory"])
        else:
            if args.release_proof is None:
                fail("verify-installed requires --release-proof.")
            release_proof = read_proof(args.release_proof, expected_mode="verify-release", thumbprint=thumbprint, publisher=publisher, effective_mode=effective_mode, source_sha=source_sha)
            proof["installed"] = verify_installed(args, thumbprint, publisher, tool, release_proof)
            proof["inventory"] = release_proof["inventory"]
            proof["inventory_sha256"] = release_proof["inventory_sha256"]
        proof["passed"] = True
    except Exception as exc:
        proof["passed"] = False; proof["error"] = str(exc)
        write_proof(args.proof, proof)
        raise
    write_proof(args.proof, proof)


if __name__ == "__main__":
    main()
