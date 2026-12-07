#!/usr/bin/env python3
"""Fail release packaging early when its private runtime resources are absent."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
resources = root / "apps" / "desktop" / "resources"
if os.environ.get("ORACLE_DESKTOP_ALLOW_UNSTAGED_RESOURCES") == "1":
    if os.environ.get("CI"):
        raise SystemExit("CI cannot bypass the desktop release resource check")
    print("desktop resource preflight bypassed for explicit development build")
    raise SystemExit(0)
node = resources / ("node.exe" if os.name == "nt" else "node")
manifest = resources / "python-runtime" / "runtime-manifest.json"
if not node.is_file() or not manifest.is_file():
    raise SystemExit("desktop release resources are incomplete: stage verified Node and private Python runtime first")
data = json.loads(manifest.read_text(encoding="utf-8"))
relative = data.get("python")
if not isinstance(relative, str): raise SystemExit("private Python runtime manifest has no interpreter path")
relative = Path(relative)
if relative.is_absolute() or '..' in relative.parts:
    raise SystemExit("private Python manifest must use a relative interpreter path")
python = (manifest.parent / relative).resolve()
if not python.is_relative_to(manifest.parent.resolve()):
    raise SystemExit("private Python interpreter resolves outside its runtime")
if not python.is_file(): raise SystemExit("private Python runtime interpreter is missing")
subprocess.run([str(node), '--version'], check=True, capture_output=True, timeout=10)
with tempfile.TemporaryDirectory(prefix="oracle-desktop-resource-check-") as directory:
    environment = {key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "VIRTUAL_ENV"}}
    environment["PYTHONNOUSERSITE"] = "1"
    subprocess.run([str(python), "-I", "-c", "import oracle_builder,pathlib,sys; assert pathlib.Path(oracle_builder.__file__).resolve().is_relative_to(pathlib.Path(sys.argv[1]).resolve())", str(manifest.parent)], cwd=directory, env=environment, check=True)
print("desktop release resources verified")
