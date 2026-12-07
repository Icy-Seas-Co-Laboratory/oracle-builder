"""Regression coverage for private desktop-runtime assembly."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "oracle_desktop_runtime_builder", ROOT / "scripts/build_desktop_python_runtime.py"
)
assert SPEC is not None and SPEC.loader is not None
BUILDER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILDER)
RELATIVE = Path("lib/python3.12/site-packages/joblib/test/data")


def test_macos_prunes_only_joblib_legacy_test_fixtures(tmp_path):
    target = tmp_path / RELATIVE
    target.mkdir(parents=True)
    (target / "legacy.gz").write_bytes(b"fixture")
    sibling = target.parent / "keep.py"
    sibling.write_text("keep")

    assert BUILDER.prune_macos_test_data(tmp_path, platform="darwin") == [
        RELATIVE.as_posix()
    ]
    assert not target.exists()
    assert sibling.read_text() == "keep"


def test_non_macos_runtime_is_unchanged(tmp_path):
    target = tmp_path / RELATIVE
    target.mkdir(parents=True)
    fixture = target / "legacy.gz"
    fixture.write_bytes(b"fixture")

    assert BUILDER.prune_macos_test_data(tmp_path, platform="linux") == []
    assert fixture.read_bytes() == b"fixture"


def test_macos_prune_rejects_symlinked_fixture_directory(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "preserve.gz").write_bytes(b"preserve")
    target = tmp_path / RELATIVE
    target.parent.mkdir(parents=True)
    try:
        target.symlink_to(outside, target_is_directory=True)
    except OSError as error:
        pytest.skip(f"symlinks unavailable: {error}")

    with pytest.raises(RuntimeError, match="symlink"):
        BUILDER.prune_macos_test_data(tmp_path, platform="darwin")
    assert (outside / "preserve.gz").read_bytes() == b"preserve"
