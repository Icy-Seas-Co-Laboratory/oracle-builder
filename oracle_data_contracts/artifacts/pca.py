"""Validate portable PCA products without loading a model framework."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any


def pca_status(root: str | Path, manifest: dict[str, Any]) -> str:
    root = Path(root)
    metadata, matrix = root / "model/embedding_pca.json", root / "model/embedding_pca.npz"
    if not metadata.is_file():
        return "missing"
    try:
        import numpy as np

        value = json.loads(metadata.read_text(encoding="utf-8"))
        current = manifest.get("artifact_schema", {}).get("version") == "1.1.0"
        accepted_artifacts = {manifest["artifact_id"]} if current else {None, manifest["artifact_id"]}
        accepted_runs = {manifest["run_id"]} if current else {None, manifest["run_id"]}
        if (
            value.get("schema") != "oracle_builder_embedding_pca/v1"
            or value.get("schema_version", "1.0.0") != "1.0.0"
            or value.get("centered") is not True
            or value.get("scaled") is not False
            or value.get("whiten") is not False
            or value.get("artifact_id") not in accepted_artifacts
            or value.get("run_id") not in accepted_runs
        ):
            raise ValueError("PCA schema, transform, or model identity is invalid")
        for key in ("dataset_id", "revision_id", "fingerprint_sha256"):
            recorded = value.get("dataset", {}).get(key)
            if recorded is not None and recorded != manifest.get("dataset", {}).get(key):
                lineage = manifest.get("lineage", {})
                original = value.get("dataset", {})
                if not any(
                    original.get("dataset_id") == lineage.get(f"{prefix}_dataset_id")
                    and original.get("fingerprint_sha256") == lineage.get(f"{prefix}_dataset_fingerprint_sha256")
                    and original.get("fingerprint_sha256") is not None
                    for prefix in ("original_neural", "source_training")
                ):
                    raise ValueError("PCA belongs to a different training dataset")
        count = value.get("sample_count")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("PCA sample count is invalid")
        if value.get("status") == "unavailable":
            if count >= 2 or matrix.exists() or value.get("path") is not None:
                raise ValueError("Unavailable PCA contradicts its sample count or numerical assets")
            return "unavailable"
        if value.get("status") != "complete" or not matrix.is_file():
            raise ValueError("PCA numerical product is incomplete")
        with np.load(matrix, allow_pickle=False) as archive:
            mean, components = archive["mean"], archive["components"]
            variance, ratio = archive["explained_variance"], archive["explained_variance_ratio"]
            if (
                count < 2 or mean.ndim != 1 or not len(mean)
                or components.ndim != 2 or components.shape[1] != len(mean)
                or not 1 <= len(components) <= min(count - 1, len(mean))
                or variance.shape != (len(components),) or ratio.shape != variance.shape
                or value.get("input_dimension") != len(mean)
                or value.get("component_count") != len(components)
                or archive["sample_count"].shape != () or int(archive["sample_count"]) != count
                or not np.issubdtype(archive["sample_count"].dtype, np.integer)
                or not all(np.isrealobj(array) for array in (mean, components, variance, ratio))
                or not all(np.isfinite(array).all() for array in (mean, components, variance, ratio))
                or np.any(variance < 0) or np.any(ratio < 0) or float(ratio.sum()) > 1 + 1e-6
            ):
                raise ValueError("PCA dimensions, counts, or numerical values are invalid")
            total = value.get("total_variance")
            if (
                not isinstance(total, (int, float)) or not np.isfinite(total) or total < 0
                or not np.allclose(components @ components.T, np.eye(len(components)), atol=1e-6)
                or not np.allclose(ratio, variance / total if total > 0 else np.zeros_like(variance), atol=1e-8)
                or (total == 0 and np.any(variance != 0))
            ):
                raise ValueError("PCA basis or explained variance contract is invalid")
        return "complete"
    except (OSError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        raise ValueError("PCA product is corrupt or incomplete") from exc


def rebind_pca(root: str | Path, *, artifact_id: str, run_id: str) -> None:
    """Bind a copied transform to a new wrapper while retaining its fit origin."""
    path = Path(root) / "model/embedding_pca.json"
    if not path.is_file():
        return
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata.setdefault("origin_artifact_id", metadata.get("artifact_id"))
    metadata.setdefault("origin_run_id", metadata.get("run_id"))
    metadata["artifact_id"], metadata["run_id"] = artifact_id, run_id
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
