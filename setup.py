"""Setuptools hooks for the distributable Oracle Builder wheel.

The maintained authoring TOMLs deliberately remain in the repository-level
``configs`` directory for development. A wheel has no repository checkout,
though, so copy only the runtime-owned templates into the disposable build
tree. This avoids maintaining a second source copy while making installed and
desktop builds self contained.
"""

from __future__ import annotations

from pathlib import Path
import shutil

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py


_ROOT = Path(__file__).parent
_CONFIG_FILES = (
    *(Path("classification_defaults") / path.name for path in sorted((_ROOT / "configs" / "classification_defaults").glob("*.toml"))),
    *(Path("model_definition_templates") / path.name for path in sorted((_ROOT / "configs" / "model_definition_templates").glob("*.toml"))),
    Path("example_segmentation_unet.toml"),
    Path("example_segmentation_residual_unet.toml"),
    Path("example_segmentation_unet_plus_plus.toml"),
)


class build_py(_build_py):
    """Copy immutable runtime templates and exclude disposable bytecode."""

    def run(self) -> None:
        super().run()
        destination_root = Path(self.build_lib) / "oracle_builder" / "_maintained_configs"
        for relative in _CONFIG_FILES:
            source = _ROOT / "configs" / relative
            if not source.is_file():
                raise RuntimeError(f"Required maintained configuration is missing: {source}")
            destination = destination_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)

        # setuptools can reuse build/lib from an earlier local build. It is
        # safe to scrub that disposable output but never a developer cache.
        build_root = Path(self.build_lib)
        for cache in build_root.rglob("__pycache__"):
            shutil.rmtree(cache)
        # A locally-built contract package can itself contain a generated
        # ``build`` directory. It is not distributable source data and must
        # not become a nested Python package in the outer wheel.
        for stale_build in build_root.rglob("build"):
            if stale_build.is_dir():
                shutil.rmtree(stale_build)


setup(cmdclass={"build_py": build_py})
