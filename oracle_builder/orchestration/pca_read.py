"""Bounded, runtime-free reads of sealed Oracle PCA products."""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
MAX_NPZ_BYTES = 16 * 1024 * 1024
MAX_JSON_BYTES = 1 * 1024 * 1024
MAX_INPUT_DIMENSION = 8192
MAX_COMPONENTS = 32


class PcaUnavailable(FileNotFoundError):
    pass


class PcaIntegrityError(ValueError):
    pass


def read_pca(root: Path, *, artifact_id: str, fingerprint: str) -> dict[str, Any]:
    manifest_path = root / "artifact.json"
    metadata_path = root / "model" / "embedding_pca.json"
    npz_path = root / "model" / "embedding_pca.npz"
    if not metadata_path.is_file() or not npz_path.is_file():
        raise PcaUnavailable("PCA product is not present in the sealed artifact")
    if npz_path.stat().st_size > MAX_NPZ_BYTES or metadata_path.stat().st_size > MAX_JSON_BYTES:
        raise PcaIntegrityError("PCA product exceeds the bounded read limit")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PcaIntegrityError("PCA metadata is corrupt") from exc
    if manifest.get("artifact_id") != artifact_id or manifest.get("fingerprint_sha256") != fingerprint:
        raise PcaIntegrityError("PCA artifact identity does not match the sealed catalog")
    inventory = {str(row.get("path")): row for row in manifest.get("inventory", [])}
    rel = "model/embedding_pca.npz"
    expected = inventory.get(rel)
    if not expected or not _SHA256.fullmatch(str(expected.get("sha256", ""))):
        raise PcaIntegrityError("PCA file is absent from the sealed inventory")
    digest = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    if digest != expected["sha256"]:
        raise PcaIntegrityError("PCA file does not match the sealed inventory")
    metadata_rel = "model/embedding_pca.json"
    expected_metadata = inventory.get(metadata_rel)
    metadata_digest = hashlib.sha256(metadata_path.read_bytes()).hexdigest()
    if not expected_metadata or metadata_digest != expected_metadata.get("sha256"):
        raise PcaIntegrityError("PCA metadata does not match the sealed inventory")
    try:
        with zipfile.ZipFile(npz_path) as archive:
            if any(info.file_size > MAX_NPZ_BYTES or info.file_size < 0 for info in archive.infolist()):
                raise PcaIntegrityError("PCA archive member exceeds the bounded read limit")
            if sum(info.file_size for info in archive.infolist()) > MAX_NPZ_BYTES:
                raise PcaIntegrityError("PCA archive expands beyond the bounded read limit")
    except (OSError, zipfile.BadZipFile) as exc:
        raise PcaIntegrityError("PCA archive is corrupt") from exc
    try:
        with np.load(npz_path, allow_pickle=False) as archive:
            mean = np.asarray(archive["mean"], dtype=np.float64)
            components = np.asarray(archive["components"], dtype=np.float64)
            variance = np.asarray(archive["explained_variance"], dtype=np.float64)
            ratio = np.asarray(archive["explained_variance_ratio"], dtype=np.float64)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise PcaIntegrityError("PCA matrix is corrupt or incomplete") from exc
    if mean.ndim != 1 or components.ndim != 2 or components.shape[1] != mean.size:
        raise PcaIntegrityError("PCA matrix dimensions are invalid")
    if mean.size < MAX_COMPONENTS or mean.size > MAX_INPUT_DIMENSION:
        raise PcaIntegrityError("PCA input dimension exceeds the bounded read limit")
    if components.shape[0] < MAX_COMPONENTS:
        raise PcaUnavailable("PCA product has fewer than 32 components")
    if components.shape[0] > mean.size or variance.ndim != 1 or ratio.ndim != 1 or len(variance) != components.shape[0] or len(ratio) != components.shape[0]:
        raise PcaIntegrityError("PCA component and variance dimensions are invalid")
    if metadata.get("schema") != "oracle_builder_embedding_pca/v1" or metadata.get("status") not in (None, "complete") or metadata.get("centered") is not True or metadata.get("scaled") is not False or metadata.get("whiten") is not False or metadata.get("representation") not in (None, "features", "embedding") or metadata.get("transform") not in (None, "(embeddings - mean) @ components[:k].T"):
        raise PcaIntegrityError("PCA metadata has an unsupported transform contract")
    if metadata.get("input_dimension") not in (None, mean.size) or metadata.get("component_count") not in (None, components.shape[0]):
        raise PcaIntegrityError("PCA metadata dimensions do not match the matrix")
    if not all(np.isfinite(values).all() for values in (mean, components, variance, ratio)):
        raise PcaIntegrityError("PCA matrix contains non-finite values")
    return {
        "schema": metadata.get("schema"), "artifact_id": artifact_id,
        "artifact_fingerprint_sha256": fingerprint, "run_id": metadata.get("run_id"),
        "input_dimension": int(mean.size), "component_count": int(components.shape[0]),
        "components_returned": MAX_COMPONENTS, "mean": mean.tolist(),
        "components": components[:MAX_COMPONENTS].tolist(),
        "explained_variance": variance[:MAX_COMPONENTS].tolist(),
        "explained_variance_ratio": ratio[:MAX_COMPONENTS].tolist(),
        "sample_count": metadata.get("sample_count"), "transform": metadata.get("transform"),
        "npz_sha256": digest,
    }
