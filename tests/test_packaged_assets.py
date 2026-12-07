"""Regression coverage for maintained configuration assets in wheels."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys

from oracle_builder.orchestration import service


PROJECT_ROOT = Path(__file__).parents[1]
CONFIG_ROOT = PROJECT_ROOT / "configs"
_RUNTIME_ASSETS = (
    *(path.relative_to(CONFIG_ROOT) for path in sorted((CONFIG_ROOT / "classification_defaults").glob("*.toml"))),
    *(path.relative_to(CONFIG_ROOT) for path in sorted((CONFIG_ROOT / "model_definition_templates").glob("*.toml"))),
    Path("example_segmentation_unet.toml"),
    Path("example_segmentation_residual_unet.toml"),
    Path("example_segmentation_unet_plus_plus.toml"),
)


def test_packaged_config_root_falls_back_to_package_resources(tmp_path, monkeypatch):
    """An installed wheel must not need a repository-level configs directory."""
    package_root = tmp_path / "installed" / "oracle_builder"
    packaged = package_root / "_maintained_configs"
    for relative in _RUNTIME_ASSETS:
        destination = packaged / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(CONFIG_ROOT / relative, destination)

    # Make the source-root lookup miss and present the copied package assets as
    # importlib.resources would in an installed (non-zip) wheel.
    monkeypatch.setattr(service, "__file__", str(tmp_path / "installed" / "oracle_builder" / "orchestration" / "service.py"))
    monkeypatch.setattr(service.resources, "files", lambda _package: package_root)
    assert service._maintained_config_root() == packaged


def test_build_py_copies_runtime_templates_byte_for_byte(tmp_path):
    """The wheel hook copies only maintained assets without rewriting TOML."""
    build_lib = tmp_path / "build-lib"
    subprocess.run(
        [sys.executable, "setup.py", "build_py", "--build-lib", str(build_lib)],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    packaged = build_lib / "oracle_builder" / "_maintained_configs"
    for relative in _RUNTIME_ASSETS:
        assert (packaged / relative).read_bytes() == (CONFIG_ROOT / relative).read_bytes()
