"""Bounded, runtime-free reads of sealed Oracle PCA products."""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from oracle_data_contracts.model_pca import encode_model_pca_npz

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
MAX_NPZ_BYTES = 16 * 1024 * 1024
MAX_JSON_BYTES = 1 * 1024 * 1024
MAX_INPUT_DIMENSION = 8192
MAX_COMPONENTS = 32


class PcaUnavailable(FileNotFoundError):
    pass


class PcaIntegrityError(ValueError):
    pass


def _read_pca_arrays(
    root: Path, *, artifact_id: str, fingerprint: str,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate a sealed PCA product and return its bounded basis arrays."""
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
            mean = np.asarray(archive["mean"])
            components = np.asarray(archive["components"])
            variance = np.asarray(archive["explained_variance"])
            ratio = np.asarray(archive["explained_variance_ratio"])
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise PcaIntegrityError("PCA matrix is corrupt or incomplete") from exc
    if any(value.dtype not in {np.dtype("float32"), np.dtype("float64")} for value in (mean, components, variance, ratio)):
        raise PcaIntegrityError("PCA matrix must use float32 or float64 precision")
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
    summary = {
        "schema": metadata.get("schema"), "artifact_id": artifact_id,
        "artifact_fingerprint_sha256": fingerprint, "run_id": metadata.get("run_id"),
        "input_dimension": int(mean.size), "component_count": int(components.shape[0]),
        "components_returned": MAX_COMPONENTS,
        "sample_count": metadata.get("sample_count"), "transform": metadata.get("transform"),
        "npz_sha256": digest,
    }
    return summary, mean, components[:MAX_COMPONENTS], variance[:MAX_COMPONENTS], ratio[:MAX_COMPONENTS]


def read_pca(root: Path, *, artifact_id: str, fingerprint: str) -> dict[str, Any]:
    """Return the legacy JSON PCA envelope for clients without NPZ support."""
    summary, mean, components, variance, ratio = _read_pca_arrays(
        root, artifact_id=artifact_id, fingerprint=fingerprint,
    )
    return {
        **summary,
        "mean": mean.tolist(),
        "components": components.tolist(),
        "explained_variance": variance.tolist(),
        "explained_variance_ratio": ratio.tolist(),
    }


def read_pca_npz(root: Path, *, artifact_id: str, fingerprint: str) -> bytes:
    """Return PCA bytes at the sealed artifact's original float precision."""
    summary, mean, components, variance, ratio = _read_pca_arrays(
        root, artifact_id=artifact_id, fingerprint=fingerprint,
    )
    return encode_model_pca_npz(
        summary,
        mean=mean,
        components=components,
        explained_variance=variance,
        explained_variance_ratio=ratio,
    )
