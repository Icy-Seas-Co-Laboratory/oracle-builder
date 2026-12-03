"""Low-memory representation artifacts for completed classification runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from oracle_builder.classification.features import build_feature_model
from oracle_builder.inference.batching import AdaptiveInference, posthoc_batch_size
from oracle_builder.posthoc.cache import export_embedding_caches_stream


def _record(ref) -> dict[str, Any]:
    value = ref.record()
    shape = value.get("original_shape") or []
    return {
        "sample_id": value.get("uuid"),
        "label": value.get("class_index"),
        "split": value.get("split"),
        "resolution_stratum": max(shape[:2]) if len(shape) >= 2 else None,
        "original_roi_shape": shape,
        "metadata": value.get("metadata", {}),
    }


def write_representation_artifacts(
    model,
    dataset,
    index,
    config: dict[str, Any],
    run_dir: str | Path,
    *,
    progress: Callable[[int, int], None] | None = None,
    inference: AdaptiveInference | None = None,
) -> dict[str, Any]:
    """Export named representations from an indexed streaming dataset.

    Requested representations are written into separate NPY memmap + JSONL
    provenance caches from one model pass per input batch. The working set is
    one inference batch, making this safe for large datasets even when
    downstream analysis runs elsewhere.
    """
    settings = config.get("output", {}).get("intermediate_artifacts", {})
    if not settings.get("enabled", True):
        return {"enabled": False, "caches": []}
    if not hasattr(index, "refs"):
        raise TypeError("representation artifacts require an indexed classification dataset")
    requested = settings.get(
        "representations",
        ["image_embedding", "fused_embedding", "projection_embedding"],
    )
    if not isinstance(requested, list) or not all(isinstance(item, str) for item in requested):
        raise ValueError("output.intermediate_artifacts.representations must be a list of names")
    requested = list(requested)
    if bool(settings.get("include_feature_map", False)):
        requested.append("feature_map")
    feature_model = build_feature_model(model, output_names=requested)
    available = set(feature_model.output.keys())
    selected = [name for name in requested if name in available]
    if not selected and "features" in available:
        selected = ["features"]
    if bool(settings.get("include_feature_map", False)) and "feature_map" in available:
        selected.append("feature_map")
    selected = list(dict.fromkeys(selected))
    output = Path(run_dir) / "intermediates" / "representations" / str(index.split)
    output.mkdir(parents=True, exist_ok=True)
    provenance = {
        "dataset_id": config.get("dataset", {}).get("dataset_id"),
        "dataset_fingerprint_sha256": config.get("dataset", {}).get("fingerprint_sha256"),
        "artifact_id": config.get("artifact", {}).get("artifact_id"),
        "run_id": config.get("run", {}).get("run_id"),
        "architecture_version": config.get("architecture", {}).get("version", 1),
        "model": config.get("run", {}).get("model"),
        "config": {
            "channels": config.get("preprocessing", {}).get("resolved_channels"),
            "pooling": config.get("pooling"),
            "image_embedding": config.get("image_embedding"),
            "metadata": config.get("metadata"),
            "fusion": config.get("fusion"),
            "classifier": config.get("classifier"),
        },
    }
    inference = inference or AdaptiveInference(posthoc_batch_size(config))

    def predict(inputs):
        outputs = feature_model(inputs, training=False)
        return {name: np.asarray(outputs[name]) for name in selected}

    def batches():
        for inputs, positions in dataset:
            positions_array = np.asarray(positions, dtype="int64")
            for selection, outputs in inference.batches(inputs, predict):
                batch_positions = positions_array[selection]
                yield (
                    outputs, batch_positions,
                    [_record(index.refs[int(position)]) for position in batch_positions],
                )

    caches = export_embedding_caches_stream(
        {name: output / name for name in selected},
        batches(),
        count=len(index.refs),
        provenance=provenance,
        progress=progress,
    )
    reports = []
    for representation in selected:
        cache = caches[representation]
        reports.append({
            "representation": representation,
            "path": str(cache.path.relative_to(Path(run_dir))),
            "shape": list(cache.shape),
            "format": cache.manifest["format"],
            "version": cache.manifest["version"],
        })
    report = {"enabled": True, "split": index.split, "caches": reports, "inference": inference.summary()}
    report_path = Path(run_dir) / "intermediates" / "representation_artifacts.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report
