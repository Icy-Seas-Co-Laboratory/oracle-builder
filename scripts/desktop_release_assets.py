#!/usr/bin/env python3
"""Stage and verify explicitly unsigned desktop release assets without network access."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

TAG = re.compile(r"v\d+\.\d+\.\d+(?:-[0-9A-Za-z]+(?:[.-][0-9A-Za-z]+)*)?$")
SHA = re.compile(r"[0-9a-f]{40}$")
TARGETS = {
    "windows": (("nsis", ".exe"), ("msi", ".msi")),
    "macos": (("dmg", ".dmg"),),
    "linux": (("deb", ".deb"), ("appimage", ".AppImage"), ("rpm", ".rpm")),
}
ARCH = {"X64": "x86_64", "ARM64": "aarch64", "x86_64": "x86_64", "aarch64": "aarch64"}
APPS = {"oracle-builder"}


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


def stage(args: argparse.Namespace) -> None:
    tag, arch = metadata(args)
    if args.accelerator != ("metal" if args.platform == "macos" else "cpu"): fail("accelerator does not match the release target")
    output, bundle = Path(args.output), Path(args.bundle_root)
    if output.exists() and (output.is_symlink() or any(output.iterdir())): fail("output directory must be empty")
    output.mkdir(parents=True, exist_ok=True)
    assets = []
    for source in target_files(bundle, args.platform):
        suffix = source.suffix
        destination = output / f"{args.application}-{tag}-{args.platform}-{arch}-unsigned{suffix}"
        if destination.exists(): fail(f"duplicate staged asset: {destination.name}")
        shutil.copyfile(source, destination)
        assets.append({"filename": destination.name, "size": destination.stat().st_size, "sha256": digest(destination)})
    manifest = {
        "schema_version": 1, "application": args.application, "platform": args.platform,
        "architecture": arch, "tag": tag, "source_sha": args.source_sha, "run_id": args.run_id,
        "signing": "unsigned", "assets": assets,
        "accelerator": args.accelerator,
    }
    (output / f"{args.application}-{tag}-{args.platform}-{arch}-unsigned.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_manifest(path: Path, root: Path, args: argparse.Namespace) -> tuple[tuple[str, str], set[Path]]:
    safe_file(path, root)
    try: data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error: fail(f"invalid manifest {path}: {error}")
    expected = {"tag": args.tag, "source_sha": args.source_sha, "run_id": args.run_id, "signing": "unsigned", "schema_version": 1}
    if any(data.get(key) != value for key, value in expected.items()): fail(f"manifest metadata mismatch: {path}")
    app, platform, arch = data.get("application"), data.get("platform"), data.get("architecture")
    if app not in APPS or platform not in TARGETS or arch not in set(ARCH.values()): fail(f"invalid manifest target: {path}")
    expected_manifest = f"{app}-{args.tag}-{platform}-{arch}-unsigned.json"
    if path.name != expected_manifest: fail(f"non-canonical manifest name: {path}")
    if data.get("accelerator") != ("metal" if platform == "macos" else "cpu"): fail(f"accelerator metadata mismatch: {path}")
    assets = data.get("assets")
    if not isinstance(assets, list) or len(assets) != len(TARGETS[platform]): fail(f"wrong asset count: {path}")
    files: set[Path] = set()
    suffixes = {suffix for _, suffix in TARGETS[platform]}
    for asset in assets:
        if not isinstance(asset, dict) or set(asset) != {"filename", "size", "sha256"}: fail(f"invalid asset entry: {path}")
        name, size, sha = asset["filename"], asset["size"], asset["sha256"]
        if not isinstance(name, str) or Path(name).name != name or Path(name).suffix not in suffixes: fail(f"unsafe asset name: {path}")
        expected_asset = f"{app}-{args.tag}-{platform}-{arch}-unsigned{Path(name).suffix}"
        if name != expected_asset: fail(f"non-canonical asset name: {path}")
        file = root / name
        safe_file(file, root)
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0 or not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha): fail(f"invalid asset metadata: {path}")
        if file.stat().st_size != size or digest(file) != sha: fail(f"asset integrity mismatch: {file}")
        files.add(file)
    if {file.suffix for file in files} != suffixes: fail(f"wrong asset types: {path}")
    return (app, platform), files


def verify(args: argparse.Namespace) -> None:
    metadata(args)
    root = Path(args.directory)
    if root.is_symlink() or not root.is_dir(): fail("release asset directory must be a real directory")
    entries = list(root.iterdir())
    if any(entry.is_dir() or entry.is_symlink() for entry in entries): fail("release asset directory must be flat and contain no symlinks")
    manifests = sorted(root.glob("oracle-builder-*-unsigned.json"))
    if len(manifests) != 3: fail("expected exactly three target manifests")
    seen, files = set(), set()
    for manifest in manifests:
        target, listed = read_manifest(manifest, root, args)
        if target in seen: fail(f"duplicate target manifest: {target}")
        if files & listed: fail("an installer is reused by multiple manifests")
        seen.add(target); files.update(listed)
    if seen != {(app, platform) for app in APPS for platform in TARGETS}: fail("release matrix is incomplete")
    installers = {path for path in entries if path.is_file() and path.suffix in {".exe", ".msi", ".dmg", ".deb", ".rpm", ".AppImage"}}
    if installers != files: fail("found unmanifested or missing installer asset")
    checksum = root / "SHA256SUMS-unsigned.txt"
    allowed = files | set(manifests) | {checksum}
    if set(entries) - allowed: fail("found unexpected release upload file")
    rows = sorted((digest(path), path.name) for path in files | set(manifests))
    checksum.write_text("".join(f"{sha}  {name}\n" for sha, name in rows), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("stage", "verify"):
        command = commands.add_parser(name)
        command.add_argument("--tag", required=True); command.add_argument("--source-sha", required=True); command.add_argument("--run-id", required=True)
        if name == "stage":
            command.add_argument("--bundle-root", required=True); command.add_argument("--output", required=True)
            command.add_argument("--accelerator", required=True, choices=["cpu", "metal"])
            command.add_argument("--application", required=True); command.add_argument("--platform", required=True); command.add_argument("--architecture", required=True)
        else: command.add_argument("--directory", required=True)
    args = parser.parse_args()
    try: stage(args) if args.command == "stage" else verify(args)
    except ValueError as error: parser.error(str(error))


if __name__ == "__main__": main()
