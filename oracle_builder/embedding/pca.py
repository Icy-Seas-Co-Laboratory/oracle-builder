"""Portable, centered PCA of serving embeddings from the full training set."""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any, BinaryIO, Callable

import numpy as np

from oracle_builder import __version__
from oracle_builder.artifacts.versions import EMBEDDING_PCA_SCHEMA_VERSION


def embedding_batches(
    model: Any,
    dataset: Iterable,
    *,
    classifier: bool = True,
    sample_count: int | None = None,
) -> Iterator[np.ndarray]:
    """Extract serving embeddings; indexed inputs must cover every position once."""
    serving_predict = getattr(model, "predict_features" if classifier else "predict_embedding", None)
    if classifier and serving_predict is None:
        from oracle_builder.classification.features import build_embedding_model

        model = build_embedding_model(model)
    seen = np.zeros(sample_count, dtype=bool) if sample_count is not None else None
    for batch in dataset:
        if seen is None:
            inputs = batch
        else:
            inputs, positions = batch
            positions = np.asarray(positions)
            if (
                positions.ndim != 1
                or not np.issubdtype(positions.dtype, np.integer)
                or np.any(positions < 0)
                or np.any(positions >= len(seen))
                or len(np.unique(positions)) != len(positions)
                or np.any(seen[positions])
            ):
                raise ValueError("PCA extraction requires each training position exactly once")
            seen[positions] = True
        values = np.asarray(
            serving_predict(inputs, verbose=0) if serving_predict is not None else model(inputs, training=False)
        )
        if seen is not None and len(values) != len(positions):
            raise ValueError("PCA embedding batch does not match its training positions")
        yield values
    if seen is not None and not seen.all():
        raise ValueError("PCA extraction omitted training positions")


def _atomic_write(path: Path, write: Callable[[BinaryIO], Any]) -> None:
    """Replace a complete asset so interrupted finalization can safely retry."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
            temporary = Path(handle.name)
            write(handle)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_embedding_pca(
    batches: Iterable[np.ndarray],
    run_dir: str | Path,
    config: dict[str, Any],
    sample_ids: Sequence[str],
    *,
    fit_scope: str = "train",
    routing: str = "standard",
) -> dict[str, Any]:
    """Fit all examples using float64 batch-merged centered covariance.

    Numerical working memory is O(D² + B*D); membership tracking is O(N).
    No feature scaling, whitening, sampling, or truncation is applied during
    fitting. Components are rows, ordered by decreasing variance; future
    callers choose a prefix.
    """
    count = 0
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("PCA training sample identities must be unique")
    mean = scatter = None
    for batch in batches:
        values = np.asarray(batch, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] < 1 or not np.isfinite(values).all():
            raise ValueError("PCA requires finite two-dimensional embeddings")
        if mean is not None and values.shape[1] != mean.size:
            raise ValueError("PCA embedding dimension changed between batches")
        size = len(values)
        if not size:
            continue
        batch_mean = values.mean(axis=0)
        centered = values - batch_mean
        batch_scatter = centered.T @ centered
        if mean is None:
            mean, scatter = batch_mean, batch_scatter
        else:
            # Parallel variance merge avoids subtracting two large raw moments.
            delta = batch_mean - mean
            scatter += batch_scatter + np.outer(delta, delta) * (count * size / (count + size))
            mean += delta * (size / (count + size))
        count += size
    if count != len(sample_ids) or not count:
        raise ValueError(f"PCA extracted {count} embeddings for {len(sample_ids)} training examples")
    membership = hashlib.sha256()
    for item_id in sorted(sample_ids):
        membership.update((json.dumps(str(item_id)) + "\n").encode("utf-8"))
    metadata = {
        "schema": "oracle_builder_embedding_pca/v1",
        "schema_version": EMBEDDING_PCA_SCHEMA_VERSION,
        "producer": {"name": "oracle-builder", "version": __version__},
        "status": "complete" if count >= 2 else "unavailable",
        "path": "model/embedding_pca.npz" if count >= 2 else None,
        "representation": "features" if config.get("run", {}).get("task") != "embedding" else "embedding",
        "sample_count": count,
        "input_dimension": int(mean.size),
        "component_count": min(count - 1, int(mean.size)),
        "centered": True,
        "scaled": False,
        "whiten": False,
        "solver": "float64_centered_covariance_eigh",
        "fit_scope": fit_scope,
        "routing": routing,
        "model_training_mode": False,
        "augmentation": False,
        "sample_ids_sha256": membership.hexdigest(),
        "run_id": config.get("run", {}).get("run_id"),
        "artifact_id": config.get("artifact", {}).get("artifact_id"),
        "dataset": config.get("dataset", {}),
        "split_manifest_id": config.get("_split_manifest", {}).get("split_manifest_id"),
        "transform": "(embeddings - mean) @ components[:k].T",
    }
    model_dir = Path(run_dir) / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    if count >= 2:
        eigenvalues, eigenvectors = np.linalg.eigh((scatter + scatter.T) / (2 * (count - 1)))
        order = np.argsort(eigenvalues)[::-1][:metadata["component_count"]]
        variance = np.maximum(eigenvalues[order], 0.0)
        components = eigenvectors[:, order].T.copy()
        # Fix the arbitrary eigenvector signs for reproducible non-tied axes.
        pivots = np.argmax(np.abs(components), axis=1)
        components *= np.where(components[np.arange(len(components)), pivots] < 0, -1, 1)[:, None]
        total_variance = max(float(np.trace(scatter) / (count - 1)), 0.0)
        ratio = variance / total_variance if total_variance > 0 else np.zeros_like(variance)
        rank_tolerance = float(np.finfo(np.float64).eps * max(count, mean.size) * variance[0])
        metadata["effective_rank"] = int(np.count_nonzero(variance > rank_tolerance))
        metadata["rank_tolerance"] = rank_tolerance
        _atomic_write(
            model_dir / "embedding_pca.npz",
            lambda handle: np.savez(
                handle,
                mean=mean,
                components=components,
                explained_variance=variance,
                explained_variance_ratio=ratio,
                singular_values=np.sqrt(variance * (count - 1)),
                sample_count=np.asarray(count, dtype=np.int64),
            ),
        )
        metadata["total_variance"] = total_variance
    else:
        metadata["reason"] = "At least two training examples are required for PCA"
        metadata["effective_rank"] = 0
        (model_dir / "embedding_pca.npz").unlink(missing_ok=True)
    _atomic_write(
        model_dir / "embedding_pca.json",
        lambda handle: handle.write((json.dumps(metadata, indent=2, sort_keys=True) + "\n").encode("utf-8")),
    )
    return metadata


def transform_embeddings(
    embeddings: np.ndarray, pca_path: str | Path, *, n_components: int
) -> np.ndarray:
    """Apply a saved training basis to future embeddings without fitting again."""
    with np.load(pca_path, allow_pickle=False) as pca:
        mean, components = pca["mean"], pca["components"]
    if (
        isinstance(n_components, bool)
        or not isinstance(n_components, (int, np.integer))
        or not 1 <= n_components <= len(components)
    ):
        raise ValueError(f"n_components must be between 1 and {len(components)}")
    values = np.asarray(embeddings, dtype=np.float64)
    if values.ndim not in {1, 2} or values.shape[-1] != mean.size or not np.isfinite(values).all():
        raise ValueError(f"Expected finite embeddings with dimension {mean.size}")
    return (values - mean) @ components[:n_components].T


def write_classification_pca(
    model: Any,
    sqlite_path: str | Path,
    config: dict[str, Any],
    run_dir: str | Path,
    *,
    batch_size: int,
    bundle: Any = None,
) -> dict[str, Any]:
    """Fit the train split, using canonical serving routing for stratified runs."""
    from oracle_builder.data.sqlite_stream import (
        SQLiteClassificationSource,
        build_classification_index,
    )

    stratified = config.get("classification", {}).get("stratification", {}).get("enabled", False)
    if stratified:
        from oracle_builder.classification.stratified_data import add_stratum_dimension_input
        from oracle_builder.classification.stratified_training import (
            build_indices,
            make_canonical_bundle,
        )
        from oracle_builder.classification.stratification import dimensions

        indices = build_indices(sqlite_path, config)
        index = indices["train"]
        sample_ids = [ref.uuid for ref in index.refs]

        def batches():
            observed_ids = []
            for dimension in dimensions(config):
                canonical = make_canonical_bundle(sqlite_path, config, dimension, indices=indices)
                try:
                    selected = canonical.indices.get("train")
                    if selected is None:
                        continue
                    observed_ids.extend(ref.uuid for ref in selected.refs)
                    # Larger serving resolutions retain their configured
                    # batch-size reduction instead of reusing the base size.
                    child_batch_size = min(batch_size, int(canonical.source.config["data"]["batch_size"]))
                    dataset = add_stratum_dimension_input(
                        canonical.source.indexed_image_dataset(selected, batch_size=child_batch_size),
                        dimension,
                        config,
                    )
                    yield from embedding_batches(model, dataset, sample_count=len(selected))
                finally:
                    canonical.close()
            if sorted(observed_ids) != sorted(sample_ids):
                raise ValueError("PCA canonical routing must cover each training sample exactly once")

        return write_embedding_pca(
            batches(), run_dir, config, sample_ids,
            routing="canonical_max_original_dimension",
        )
    index = bundle.indices["train"] if bundle is not None else build_classification_index(
        sqlite_path, config, "train", labeled_only=True
    )
    source = bundle.source if bundle is not None else SQLiteClassificationSource(sqlite_path, config)
    try:
        return write_embedding_pca(
            embedding_batches(
                model, source.indexed_image_dataset(index, batch_size=batch_size, shuffle=False),
                sample_count=len(index),
            ),
            run_dir, config, [ref.uuid for ref in index.refs],
        )
    finally:
        if bundle is None:
            source.close()
