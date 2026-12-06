"""Bounded, runtime-free PCA artifact transport tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from oracle_builder.orchestration.pca_read import PcaIntegrityError, PcaUnavailable, read_pca


def _artifact(tmp_path: Path, *, components: int = 32, dimension: int = 40) -> tuple[Path, str]:
    root = tmp_path / "artifact"
    (root / "model").mkdir(parents=True)
    npz = root / "model/embedding_pca.npz"
    np.savez(npz, mean=np.arange(dimension, dtype=float), components=np.eye(dimension, dtype=float)[:components],
             explained_variance=np.ones(components), explained_variance_ratio=np.ones(components), sample_count=np.array(4))
    metadata = root / "model/embedding_pca.json"
    metadata.write_text(json.dumps({"schema": "oracle_builder_embedding_pca/v1", "sample_count": 4,
                                    "run_id": "run", "transform": "formula", "centered": True,
                                    "scaled": False, "whiten": False, "representation": "features",
                                    "status": "complete", "input_dimension": dimension,
                                    "component_count": components,
                                    "transform": "(embeddings - mean) @ components[:k].T"}))
    artifact_id, fingerprint = "artifact", "a" * 64
    inventory = [{"path": "model/embedding_pca.json", "sha256": hashlib.sha256(metadata.read_bytes()).hexdigest()},
                 {"path": "model/embedding_pca.npz", "sha256": hashlib.sha256(npz.read_bytes()).hexdigest()}]
    (root / "artifact.json").write_text(json.dumps({"artifact_id": artifact_id, "fingerprint_sha256": fingerprint,
                                                     "inventory": inventory}))
    return root, fingerprint


def test_valid_basis_is_deterministic_and_capped(tmp_path):
    root, fingerprint = _artifact(tmp_path, components=40, dimension=40)
    first = read_pca(root, artifact_id="artifact", fingerprint=fingerprint)
    second = read_pca(root, artifact_id="artifact", fingerprint=fingerprint)
    assert first == second
    assert first["components_returned"] == 32
    assert len(first["components"]) == 32


def test_missing_and_corrupt_are_distinct(tmp_path):
    root, fingerprint = _artifact(tmp_path)
    (root / "model/embedding_pca.npz").unlink()
    with pytest.raises(PcaUnavailable):
        read_pca(root, artifact_id="artifact", fingerprint=fingerprint)
    root, fingerprint = _artifact(tmp_path / "corrupt")
    (root / "model/embedding_pca.npz").write_bytes(b"not-an-npz")
    with pytest.raises(PcaIntegrityError):
        read_pca(root, artifact_id="artifact", fingerprint=fingerprint)


def test_identity_inventory_and_basis_guards(tmp_path):
    root, fingerprint = _artifact(tmp_path)
    with pytest.raises(PcaIntegrityError):
        read_pca(root, artifact_id="wrong", fingerprint=fingerprint)
    with pytest.raises(PcaIntegrityError):
        read_pca(root, artifact_id="artifact", fingerprint="b" * 64)
    manifest = json.loads((root / "artifact.json").read_text())
    manifest["inventory"][1]["sha256"] = "0" * 64
    (root / "artifact.json").write_text(json.dumps(manifest))
    with pytest.raises(PcaIntegrityError):
        read_pca(root, artifact_id="artifact", fingerprint=fingerprint)
    root, fingerprint = _artifact(tmp_path / "short", components=31)
    with pytest.raises(PcaUnavailable):
        read_pca(root, artifact_id="artifact", fingerprint=fingerprint)


def test_nonfinite_and_no_tensorflow_import(tmp_path):
    root, fingerprint = _artifact(tmp_path)
    with np.load(root / "model/embedding_pca.npz") as archive:
        values = {key: archive[key] for key in archive.files}
    values["components"][0, 0] = np.nan
    np.savez(root / "model/embedding_pca.npz", **values)
    with pytest.raises(PcaIntegrityError):
        read_pca(root, artifact_id="artifact", fingerprint=fingerprint)
    assert "tensorflow" not in __import__("sys").modules
