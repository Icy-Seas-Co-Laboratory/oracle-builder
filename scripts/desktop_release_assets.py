#!/usr/bin/env python3
"""Stage and verify desktop release assets without network access."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

TAG = re.compile(r"v\d+\.\d+\.\d+(?:-[0-9A-Za-z]+(?:[.-][0-9A-Za-z]+)*)?$")
SHA = re.compile(r"[0-9a-f]{40}$")
SHA256 = re.compile(r"[0-9a-f]{64}$")
CDHASH = re.compile(r"[0-9A-Fa-f]{40,64}$")
TARGETS = {
    "windows": (("nsis", ".exe"), ("msi", ".msi")),
    "macos": (("dmg", ".dmg"),),
    "linux": (("deb", ".deb"), ("appimage", ".AppImage"), ("rpm", ".rpm")),
}
ARCH = {"X64": "x86_64", "ARM64": "aarch64", "x86_64": "x86_64", "aarch64": "aarch64"}
APPS = {"oracle-builder"}
UNSIGNED = "unsigned"
SIGNED_NOTARIZED = "signed-notarized"


def fail(message: str) -> None:
    raise ValueError(message)


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def metadata(args: argparse.Namespace) -> tuple[str, str]:
    if not TAG.fullmatch(args.tag): fail("tag must be vMAJOR.MINOR.PATCH, optionally with a safe prerelease")
    if not SHA.fullmatch(args.source_sha): fail("source SHA must be a lowercase 40-character commit digest")
    if not args.run_id.isdecimal() or not args.run_id: fail("run ID must contain digits only")
    if hasattr(args, "application") and (args.application not in APPS or args.platform not in TARGETS or args.architecture not in ARCH):
        fail("unsupported application, platform, or architecture")
    return args.tag, ARCH[args.architecture] if hasattr(args, "architecture") else ""


def safe_file(path: Path, root: Path) -> None:
    try: relative = path.relative_to(root)
    except ValueError: fail(f"path escapes root: {path}")
    current = root
    if current.is_symlink(): fail(f"asset has a symlink ancestor: {path}")
    for part in relative.parts:
        current /= part
        if current.is_symlink(): fail(f"asset has a symlink ancestor: {path}")
    if not path.is_file(): fail(f"asset must be a regular file: {path}")


def target_files(bundle: Path, platform: str) -> list[Path]:
    if bundle.is_symlink() or not bundle.is_dir(): fail("bundle root must be a real directory")
    files: list[Path] = []
    for directory, suffix in TARGETS[platform]:
        root = bundle / directory
        if root.is_symlink(): fail(f"bundle directory has a symlink ancestor: {directory}")
        if not root.is_dir(): fail(f"missing bundle directory: {directory}")
        # Tauri leaves an AppDir work tree with legitimate library symlinks.
        # Only the final installers at the bundle directory's top level ship.
        matches = sorted(root.glob(f"*{suffix}"))
        if not matches: fail(f"missing {suffix} bundle in {directory}")
        if len(matches) != 1: fail(f"expected one {suffix} bundle in {directory}")
        safe_file(matches[0], root)
        if matches[0].stat().st_size <= 0: fail(f"bundle must be non-empty: {matches[0]}")
        files.append(matches[0])
    return files


def empty_output(path: str) -> Path:
    output = Path(path)
    if output.exists() and (output.is_symlink() or any(output.iterdir())): fail("output directory must be empty")
    output.mkdir(parents=True, exist_ok=True)
    return output


def asset(path: Path) -> dict[str, object]:
    return {"filename": path.name, "size": path.stat().st_size, "sha256": digest(path)}


def write_manifest(output: Path, manifest: dict[str, object], arch: str, signing: str) -> None:
    name = f"{manifest['application']}-{manifest['tag']}-{manifest['platform']}-{arch}-{signing}.json"
    (output / name).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def stage(args: argparse.Namespace) -> None:
    tag, arch = metadata(args)
    if args.accelerator != ("metal" if args.platform == "macos" else "cpu"): fail("accelerator does not match the release target")
    output, bundle = empty_output(args.output), Path(args.bundle_root)
    assets = []
    for source in target_files(bundle, args.platform):
        destination = output / f"{args.application}-{tag}-{args.platform}-{arch}-{UNSIGNED}{source.suffix}"
        if destination.exists(): fail(f"duplicate staged asset: {destination.name}")
        shutil.copyfile(source, destination)
        assets.append(asset(destination))
    manifest = {
        "schema_version": 1, "application": args.application, "platform": args.platform,
        "architecture": arch, "tag": tag, "source_sha": args.source_sha, "run_id": args.run_id,
        "signing": UNSIGNED, "assets": assets, "accelerator": args.accelerator,
    }
    write_manifest(output, manifest, arch, UNSIGNED)


def accepted_submission(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict) or value.get("status") != "Accepted":
        fail(f"{label} notarization submission was not accepted")
    if not isinstance(value.get("id"), str) or not value["id"]:
        fail(f"{label} notarization submission has no ID")
    log = value.get("log")
    if not isinstance(log, dict) or log.get("issues") not in (None, []):
        fail(f"{label} notarization log is invalid")
    return value


def read_notary_evidence(path: Path, dmg: Path) -> dict[str, str]:
    safe_file(path, path.parent)
    try: proof = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error: fail(f"invalid notarization evidence {path}: {error}")
    if not isinstance(proof, dict) or proof.get("schema") != 1:
        fail("notarization evidence must use schema 1")
    application, dmg_proof = proof.get("application"), proof.get("dmg")
    if not isinstance(application, dict) or not isinstance(dmg_proof, dict):
        fail("notarization evidence is incomplete")
    cdhash, archive_sha = application.get("cdhash"), application.get("archive_sha256")
    if not isinstance(cdhash, str) or not CDHASH.fullmatch(cdhash):
        fail("notarization evidence has an invalid application CDHash")
    if not isinstance(archive_sha, str) or not SHA256.fullmatch(archive_sha):
        fail("notarization evidence has an invalid application archive digest")
    application_submission = accepted_submission(application.get("submission"), "application")
    dmg_submission = accepted_submission(dmg_proof.get("submission"), "DMG")
    signed_sha, stapled_sha = dmg_proof.get("signed_sha256"), dmg_proof.get("stapled_sha256")
    if not isinstance(signed_sha, str) or not SHA256.fullmatch(signed_sha):
        fail("notarization evidence has an invalid signed DMG digest")
    if not isinstance(stapled_sha, str) or not SHA256.fullmatch(stapled_sha) or stapled_sha != digest(dmg):
        fail("notarization evidence does not match the stapled DMG")
    return {
        "application_cdhash": cdhash.lower(),
        "application_submission_id": str(application_submission["id"]),
        "dmg_submission_id": str(dmg_submission["id"]),
        "stapled_sha256": stapled_sha,
    }


def stage_signed_macos(args: argparse.Namespace) -> None:
    args.platform = "macos"
    tag, arch = metadata(args)
    dmg, evidence = Path(args.dmg), Path(args.notary_evidence)
    safe_file(dmg, dmg.parent); safe_file(evidence, evidence.parent)
    if dmg.suffix != ".dmg" or dmg.stat().st_size <= 0: fail("signed macOS input must be a non-empty DMG")
    proof = read_notary_evidence(evidence, dmg)
    output = empty_output(args.output)
    prefix = f"{args.application}-{tag}-macos-{arch}-{SIGNED_NOTARIZED}"
    staged_dmg = output / f"{prefix}.dmg"
    staged_evidence = output / f"{prefix}.dmg.notary.json"
    shutil.copyfile(dmg, staged_dmg); shutil.copyfile(evidence, staged_evidence)
    manifest = {
        "schema_version": 1, "application": args.application, "platform": "macos",
        "architecture": arch, "tag": tag, "source_sha": args.source_sha, "run_id": args.run_id,
        "signing": SIGNED_NOTARIZED, "accelerator": "metal",
        "assets": [asset(staged_dmg), asset(staged_evidence)],
        "notarization": {"evidence": staged_evidence.name, "evidence_sha256": digest(staged_evidence), **proof},
    }
    write_manifest(output, manifest, arch, SIGNED_NOTARIZED)


def read_asset_entry(entry: object, path: Path, root: Path) -> Path:
    if not isinstance(entry, dict) or set(entry) != {"filename", "size", "sha256"}: fail(f"invalid asset entry: {path}")
    name, size, sha = entry["filename"], entry["size"], entry["sha256"]
    if not isinstance(name, str) or Path(name).name != name: fail(f"unsafe asset name: {path}")
    file = root / name
    safe_file(file, root)
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0 or not isinstance(sha, str) or not SHA256.fullmatch(sha): fail(f"invalid asset metadata: {path}")
    if file.stat().st_size != size or digest(file) != sha: fail(f"asset integrity mismatch: {file}")
    return file


def read_manifest(path: Path, root: Path, args: argparse.Namespace) -> tuple[tuple[str, str], set[Path]]:
    safe_file(path, root)
    try: data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error: fail(f"invalid manifest {path}: {error}")
    app, platform, arch, signing = data.get("application"), data.get("platform"), data.get("architecture"), data.get("signing")
    if app not in APPS or platform not in TARGETS or arch not in set(ARCH.values()): fail(f"invalid manifest target: {path}")
    required_signing = SIGNED_NOTARIZED if platform == "macos" else UNSIGNED
    expected = {"tag": args.tag, "source_sha": args.source_sha, "run_id": args.run_id, "signing": required_signing, "schema_version": 1}
    if any(data.get(key) != value for key, value in expected.items()): fail(f"manifest metadata mismatch: {path}")
    expected_manifest = f"{app}-{args.tag}-{platform}-{arch}-{signing}.json"
    if path.name != expected_manifest: fail(f"non-canonical manifest name: {path}")
    if data.get("accelerator") != ("metal" if platform == "macos" else "cpu"): fail(f"accelerator metadata mismatch: {path}")
    assets = data.get("assets")
    expected_count = 2 if platform == "macos" else len(TARGETS[platform])
    if not isinstance(assets, list) or len(assets) != expected_count: fail(f"wrong asset count: {path}")
    files = {read_asset_entry(entry, path, root) for entry in assets}
    prefix = f"{app}-{args.tag}-{platform}-{arch}-{signing}"
    if platform == "macos":
        dmg, evidence = root / f"{prefix}.dmg", root / f"{prefix}.dmg.notary.json"
        if files != {dmg, evidence}: fail(f"non-canonical signed macOS assets: {path}")
        proof = read_notary_evidence(evidence, dmg)
        notarization = data.get("notarization")
        expected_notarization = {"evidence": evidence.name, "evidence_sha256": digest(evidence), **proof}
        if notarization != expected_notarization: fail(f"notarization metadata mismatch: {path}")
    else:
        suffixes = {suffix for _, suffix in TARGETS[platform]}
        expected_files = {root / f"{prefix}{suffix}" for suffix in suffixes}
        if files != expected_files: fail(f"non-canonical asset name or wrong asset types: {path}")
        if "notarization" in data: fail(f"unsigned manifest contains notarization metadata: {path}")
    return (app, platform), files


def verify(args: argparse.Namespace) -> None:
    metadata(args)
    root = Path(args.directory)
    if root.is_symlink() or not root.is_dir(): fail("release asset directory must be a real directory")
    entries = list(root.iterdir())
    if any(entry.is_dir() or entry.is_symlink() for entry in entries): fail("release asset directory must be flat and contain no symlinks")
    manifests = sorted(path for path in root.glob("oracle-builder-*.json") if not path.name.endswith(".dmg.notary.json"))
    if len(manifests) != 3: fail("expected exactly three target manifests")
    seen, files = set(), set()
    for manifest in manifests:
        target, listed = read_manifest(manifest, root, args)
        if target in seen: fail(f"duplicate target manifest: {target}")
        if files & listed: fail("an asset is reused by multiple manifests")
        seen.add(target); files.update(listed)
    if seen != {(app, platform) for app in APPS for platform in TARGETS}: fail("release matrix is incomplete")
    installers = {path for path in entries if path.is_file() and path.suffix in {".exe", ".msi", ".dmg", ".deb", ".rpm", ".AppImage"}}
    if installers != {path for path in files if not path.name.endswith(".notary.json")}: fail("found unmanifested or missing installer asset")
    checksum = root / "SHA256SUMS.txt"
    allowed = files | set(manifests) | {checksum}
    if set(entries) - allowed: fail("found unexpected release upload file")
    rows = sorted((digest(path), path.name) for path in files | set(manifests))
    checksum.write_text("".join(f"{sha}  {name}\n" for sha, name in rows), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("stage", "stage-signed-macos", "verify"):
        command = commands.add_parser(name)
        command.add_argument("--tag", required=True); command.add_argument("--source-sha", required=True); command.add_argument("--run-id", required=True)
        if name == "stage":
            command.add_argument("--bundle-root", required=True); command.add_argument("--output", required=True)
            command.add_argument("--accelerator", required=True, choices=["cpu", "metal"])
            command.add_argument("--application", required=True); command.add_argument("--platform", required=True); command.add_argument("--architecture", required=True)
        elif name == "stage-signed-macos":
            command.add_argument("--dmg", required=True); command.add_argument("--notary-evidence", required=True); command.add_argument("--output", required=True)
            command.add_argument("--application", required=True); command.add_argument("--architecture", required=True)
        else: command.add_argument("--directory", required=True)
    args = parser.parse_args()
    try:
        if args.command == "stage": stage(args)
        elif args.command == "stage-signed-macos": stage_signed_macos(args)
        else: verify(args)
    except ValueError as error: parser.error(str(error))


if __name__ == "__main__": main()
