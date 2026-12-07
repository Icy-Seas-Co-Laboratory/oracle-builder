#!/usr/bin/env python3
"""Assemble a release-owned Oracle Builder Python runtime.

This copies a uv-managed standalone Python prefix rather than creating a venv,
so the package never has a base-interpreter symlink back to CI or a checkout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def run(command: list[str], *, cwd: Path | None = None, capture: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=cwd, check=True, text=True, capture_output=capture)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def interpreter(prefix: Path) -> Path:
    for candidate in (prefix / "bin/python", prefix / "bin/python3", prefix / "python.exe", prefix / "python"):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    raise ValueError(f"private Python prefix lacks an executable interpreter: {prefix}")


def managed_prefix(uv: str, version: str) -> Path:
    run([uv, "python", "install", version])
    root = Path(run([uv, "python", "dir"], capture=True).stdout.strip())
    matches: list[tuple[tuple[int, ...], Path]] = []
    requested = tuple(int(part) for part in version.split('.'))
    for candidate in root.iterdir():
        if not candidate.is_dir():
            continue
        try:
            binary = interpreter(candidate)
            actual = tuple(int(part) for part in run([str(binary), "-c", "import sys; print('.'.join(map(str, sys.version_info[:3])))"], capture=True).stdout.strip().split('.'))
        except (OSError, subprocess.SubprocessError, ValueError):
            continue
        if actual[:len(requested)] == requested:
            matches.append((actual, candidate))
    if not matches:
        raise ValueError(f"uv did not provide a managed Python {version}")
    return sorted(matches, key=lambda item: item[0])[-1][1]


def prune_macos_test_data(prefix: Path, *, platform: str | None = None) -> list[str]:
    """Exclude only joblib's unused legacy archive fixtures from macOS apps."""

    if (platform or sys.platform) != "darwin":
        return []
    root = prefix.resolve(strict=True)
    relative = Path("lib/python3.12/site-packages/joblib/test/data")
    current = root
    for component in relative.parts:
        current = current / component
        if current.is_symlink():
            raise RuntimeError(f"refusing symlink in excluded test-data path: {current}")
    if not current.exists():
        return []
    if not current.is_dir():
        raise RuntimeError(f"excluded test-data path is not a directory: {current}")
    target = current.resolve(strict=True)
    try:
        target.relative_to(root)
    except ValueError as error:
        raise RuntimeError("excluded test-data path escapes the private runtime") from error
    shutil.rmtree(target)
    return [relative.as_posix()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a portable Oracle Builder desktop Python runtime.")
    parser.add_argument("--destination", required=True, help="Empty private runtime directory.")
    parser.add_argument("--accelerator", choices=("cpu", "metal", "cuda"), default="cpu")
    parser.add_argument("--python-version", default="3.12.16")
    parser.add_argument("--uv", default="uv")
    args = parser.parse_args()
    source = Path.cwd().resolve()
    if not (source / "pyproject.toml").is_file():
        raise SystemExit("run this command from the Oracle Builder repository root")
    destination = Path(args.destination).resolve()
    if destination.exists() and any(item.name != ".gitkeep" for item in destination.iterdir()):
        parser.error("destination must be empty; release staging never overwrites an installed runtime")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.staging-", dir=destination.parent))
    # mkdtemp is 0700. The portable runtime itself must be traversable by the
    # service account used by a system installation after it is atomically moved.
    if os.name != "nt":
        os.chmod(staging, 0o755)
    try:
        managed = managed_prefix(args.uv, args.python_version)
        # Dereference symlinks: after packaging there must be no dependency on
        # uv's cache, a project venv, or the CI machine's filesystem.
        shutil.copytree(managed, staging, symlinks=False, dirs_exist_ok=True)
        python = interpreter(staging)
        with tempfile.TemporaryDirectory(prefix="oracle-desktop-wheel-") as temporary:
            wheels = Path(temporary) / "wheels"; wheels.mkdir()
            run([args.uv, "build", "--wheel", "--out-dir", str(wheels), "."], cwd=source)
            wheel = next(wheels.glob("oracle_builder-*.whl"), None)
            if wheel is None:
                raise RuntimeError("uv build did not produce an oracle-builder wheel")
            release_wheels = staging / "wheels"; release_wheels.mkdir()
            packaged_wheel = release_wheels / wheel.name; shutil.copy2(wheel, packaged_wheel)
            extras = ["api"]
            if args.accelerator == "metal": extras.append("gpu-macos")
            elif args.accelerator == "cuda": extras.append("gpu-linux")
            requirements = staging / 'requirements.txt'
            export = [args.uv, 'export', '--frozen', '--no-dev', '--no-emit-project', '--output-file', str(requirements)]
            for extra in extras:
                export.extend(['--extra', extra])
            run(export, cwd=source)
            run([args.uv, "pip", "install", "--python", str(python), "--break-system-packages", "--require-hashes", "-r", str(requirements)], cwd=source)
            run([args.uv, "pip", "install", "--python", str(python), "--break-system-packages", '--no-deps', str(packaged_wheel)], cwd=source)
        environment = {key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "VIRTUAL_ENV"}}
        environment["PYTHONNOUSERSITE"] = "1"
        with tempfile.TemporaryDirectory(prefix="oracle-desktop-import-") as empty:
            check = subprocess.run([str(python), "-c", "import oracle_builder; print(oracle_builder.__file__)"], cwd=empty, env=environment, check=True, text=True, capture_output=True)
        packages = run([str(python), '-I', '-c', "import importlib.metadata,json; print(json.dumps(sorted(f'{d.metadata[\"Name\"]}=={d.version}' for d in importlib.metadata.distributions())))"], capture=True)
        excluded_test_data = prune_macos_test_data(staging)
        manifest = {"schema": 1, "python": str(python.relative_to(staging)), "python_version": run([str(python), "--version"], capture=True).stdout.strip(), "accelerator": args.accelerator, "lock_sha256": digest(source/'uv.lock'), "installed_packages": json.loads(packages.stdout), "oracle_builder_wheel": {"name": packaged_wheel.name, "sha256": digest(packaged_wheel)}, "import_check": 'oracle_builder from isolated private runtime', "source_checkout_required_at_runtime": False}
        if excluded_test_data:
            manifest["excluded_test_data"] = excluded_test_data
        (staging / "runtime-manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if destination.exists():
            (destination / ".gitkeep").unlink(missing_ok=True)
            destination.rmdir()
        os.replace(staging, destination)
        print(destination / manifest["python"])
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


if __name__ == "__main__":
    main()
