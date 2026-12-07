#!/usr/bin/env python3
"""Stage a verified Node runtime for an Oracle Builder desktop package.

The desktop binary intentionally never discovers a release Node from PATH. CI
downloads the target runtime with its published SHA-256 and passes the resulting
executable through ``ORACLE_DESKTOP_NODE`` during packaging.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import tarfile
import tempfile
from urllib.request import urlopen
import zipfile


def download(url: str) -> bytes:
    with urlopen(url, timeout=60) as response:  # noqa: S310 -- caller constrains official TLS URL below.
        return response.read()


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage a checksum-verified Node runtime for Tauri packaging.")
    parser.add_argument("--version", default="v24.23.0")
    parser.add_argument("--target", required=True, help="Node target, e.g. darwin-arm64, linux-x64, win-x64")
    parser.add_argument("--destination", required=True)
    args = parser.parse_args()
    if not args.version.startswith("v") or any(part not in "abcdefghijklmnopqrstuvwxyz0123456789-" for part in args.target):
        parser.error("invalid Node version or target")
    suffix = "zip" if args.target.startswith("win-") else "tar.gz"
    filename = f"node-{args.version}-{args.target}.{suffix}"
    base = f"https://nodejs.org/dist/{args.version}"
    sums = download(f"{base}/SHASUMS256.txt").decode("utf-8")
    expected = next((line.split()[0] for line in sums.splitlines() if line.endswith(f"  {filename}")), None)
    if not expected:
        parser.error(f"Node does not publish {filename}")
    archive = download(f"{base}/{filename}")
    if sha256(archive).hexdigest() != expected:
        raise SystemExit("downloaded Node runtime checksum did not match SHASUMS256.txt")
    destination = Path(args.destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as raw:
        root = Path(raw)
        source = root / filename; source.write_bytes(archive)
        if suffix == "zip":
            with zipfile.ZipFile(source) as bundle: bundle.extractall(root)
            executable = next(root.glob("node-*/node.exe"))
            license_file = next(root.glob("node-*/LICENSE"))
            notice_file = next(root.glob("node-*/NOTICE"), None)
            output = destination / "node.exe"
        else:
            with tarfile.open(source, "r:gz") as bundle:
                bundle.extractall(root, filter="data")
            executable = next(root.glob("node-*/bin/node"))
            license_file = next(root.glob("node-*/LICENSE"))
            notice_file = next(root.glob("node-*/NOTICE"), None)
            output = destination / "node"
        shutil.copy2(executable, output)
        output.chmod(0o755)
        shutil.copy2(license_file, destination / "NODE-LICENSE.txt")
        if notice_file:
            shutil.copy2(notice_file, destination / "NODE-NOTICE.txt")
    print(output)


if __name__ == "__main__":
    main()
