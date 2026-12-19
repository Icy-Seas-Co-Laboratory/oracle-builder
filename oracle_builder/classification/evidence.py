from __future__ import annotations

import json
from bisect import bisect_left
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

from oracle_builder.classification.features import predict_with_features
from oracle_builder.classification.features import build_feature_model
from oracle_builder.progress import BatchProgress


EVIDENCE_SCHEMA_VERSION = 1
# Fixed tie resolution keeps rescoring stable within the retrieved candidates.
EVIDENCE_SIMILARITY_TIE_RESOLUTION = 2e-6
EVIDENCE_SUPPORT_TIE_RESOLUTION = 2e-6
EVIDENCE_ALGORITHM = "faiss_hnsw_cosine_v1"
EXACT_EVIDENCE_ALGORITHM = "exhaustive_batched_operational_ties_v4"
_HNSW_LINKS = 24
_HNSW_BUILD_DEPTH = 100
_HNSW_SEARCH_DEPTH = 256
_HNSW_MIN_CANDIDATES = 32


def _normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype="float32")
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    return np.divide(values, norms, out=np.zeros_like(values), where=norms > 0)


def _operational_rank(values: np.ndarray, resolution: float) -> np.ndarray:
    """Return stable ranking buckets while retaining raw scores for display."""
    return np.rint(np.asarray(values, dtype="float64") / resolution)


def _coarse_similarity_guard(dimension: int) -> float:
    """Bound float32 dot-product drift before deterministic candidate rescoring."""
    epsilon = float(np.finfo("float32").eps)
    scaled = max(0.0, float(dimension) * epsilon)
    gamma = scaled / (1.0 - scaled) if scaled < 1.0 else 1.0
    return EVIDENCE_SIMILARITY_TIE_RESOLUTION + 2.0 * gamma


def _deterministic_similarities(
    query: np.ndarray, references: np.ndarray,
) -> np.ndarray:
    """Score a bounded candidate set with a fixed float64 elementwise reduction."""
    query64 = np.asarray(query, dtype="float64")
    references64 = np.asarray(references, dtype="float64")
    return np.sum(references64 * query64[None, :], axis=1, dtype="float64")


@dataclass
class IdentityEvidenceIndex:
    embeddings: np.ndarray
    labels: np.ndarray
    uuids: np.ndarray
    prototype_labels: np.ndarray
    prototypes: np.ndarray
    _uuid_rows: dict[str, list[int]] = field(init=False, repr=False, compare=False)
    _search_lock: Any = field(default_factory=Lock, init=False, repr=False, compare=False)
    _search_index: Any = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._uuid_rows = {}
        for row, reference_uuid in enumerate(self.uuids):
            self._uuid_rows.setdefault(str(reference_uuid), []).append(row)

    @classmethod
    def build(
        cls,
        embeddings: np.ndarray,
        labels: np.ndarray,
        uuids: list[str],
    ) -> "IdentityEvidenceIndex":
        normalized = _normalize(embeddings)
        labels = np.asarray(labels, dtype="int64")
        prototype_labels = np.unique(labels)
        prototypes = np.stack(
            [_normalize(normalized[labels == label].mean(axis=0, keepdims=True))[0] for label in prototype_labels]
        )
        return cls(
            embeddings=normalized,
            labels=labels,
            uuids=np.asarray(uuids, dtype=str),
            prototype_labels=prototype_labels,
            prototypes=prototypes,
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        if path.suffix != ".npz":
            path.mkdir(parents=True, exist_ok=True)
            np.save(path / "embeddings.npy", self.embeddings, allow_pickle=False)
            np.save(path / "labels.npy", self.labels, allow_pickle=False)
            np.save(path / "uuids.npy", self.uuids, allow_pickle=False)
            np.save(path / "prototype_labels.npy", self.prototype_labels, allow_pickle=False)
            np.save(path / "prototypes.npy", self.prototypes, allow_pickle=False)
            _write_metadata(path / "metadata.json", self)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            embeddings=self.embeddings,
            labels=self.labels,
            uuids=self.uuids,
            prototype_labels=self.prototype_labels,
            prototypes=self.prototypes,
        )
        _write_metadata(path.with_suffix(".json"), self)

    @classmethod
    def load(cls, path: str | Path) -> "IdentityEvidenceIndex":
        path = Path(path)
        if path.is_dir():
            return cls(
                embeddings=np.load(path / "embeddings.npy", mmap_mode="r"),
                labels=np.load(path / "labels.npy", mmap_mode="r"),
                uuids=np.load(path / "uuids.npy", mmap_mode="r"),
                prototype_labels=np.load(path / "prototype_labels.npy", mmap_mode="r"),
                prototypes=np.load(path / "prototypes.npy", mmap_mode="r"),
            )
        with np.load(path, allow_pickle=False) as values:
            return cls(
                embeddings=values["embeddings"],
                labels=values["labels"],
                uuids=values["uuids"],
                prototype_labels=values["prototype_labels"],
                prototypes=values["prototypes"],
            )

    def warm_search(self) -> None:
        """Build the process-local graph from the artifact's portable arrays."""
        with self._search_lock:
            if self._search_index is not None:
                return
            import faiss

            graph = faiss.IndexHNSWFlat(self.embeddings.shape[1], _HNSW_LINKS, faiss.METRIC_INNER_PRODUCT)
            graph.hnsw.efConstruction = _HNSW_BUILD_DEPTH
            graph.hnsw.efSearch = _HNSW_SEARCH_DEPTH
            # Make insertion repeatable and avoid oversubscribing a serving host
            # when several workers warm their copies of an artifact together.
            threads = faiss.omp_get_max_threads()
            faiss.omp_set_num_threads(1)
            try:
                graph.add(np.ascontiguousarray(self.embeddings, dtype="float32"))
            finally:
                faiss.omp_set_num_threads(threads)
            self._search_index = graph

    def packet(
        self,
        embedding: np.ndarray,
        probabilities: np.ndarray,
        *,
        query_uuid: str | None = None,
        k: int = 5,
    ) -> dict[str, Any]:
        return self.packet_batch(
            np.asarray(embedding)[None, :], np.asarray(probabilities)[None, :],
            query_uuids=[query_uuid], k=k,
        )[0]

    def packet_batch(
        self,
        embeddings: np.ndarray,
        probabilities: np.ndarray,
        *,
        query_uuids: list[str | None] | np.ndarray | None = None,
        k: int = 5,
        diagnostics: dict[str, Any] | None = None,
        query_block_size: int | None = None,
        reference_block_size: int | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve approximate cosine neighbors and rescore the shortlist.

        Explicit legacy block sizes select the exhaustive diagnostic path.
        """
        if query_block_size is not None or reference_block_size is not None:
            return self.packet_batch_exact(
                embeddings, probabilities, query_uuids=query_uuids, k=k, diagnostics=diagnostics,
                query_block_size=64 if query_block_size is None else query_block_size,
                reference_block_size=32_768 if reference_block_size is None else reference_block_size,
            )
        queries, probability_rows, query_ids = self._validated_queries(
            embeddings, probabilities, query_uuids
        )
        if diagnostics is not None:
            diagnostics.update(
                identity_evidence_algorithm=EVIDENCE_ALGORITHM,
                identity_evidence_tie_resolution=EVIDENCE_SIMILARITY_TIE_RESOLUTION,
                identity_evidence_support_tie_resolution=EVIDENCE_SUPPORT_TIE_RESOLUTION,
            )
        if not len(queries):
            return []
        self.warm_search()

        import faiss

        requested_k = int(k)
        reference_count = len(self.embeddings)
        output_k = min(max(requested_k, 1), reference_count)
        excluded = [self._uuid_rows.get(query_id, ()) for query_id in query_ids]
        shortlist = max(_HNSW_MIN_CANDIDATES, 4 * output_k)
        candidate_count = min(reference_count, shortlist + min(shortlist, max(map(len, excluded))))
        threads = faiss.omp_get_max_threads()
        faiss.omp_set_num_threads(1)
        try:
            _, candidates = self._search_index.search(queries, candidate_count)
        finally:
            faiss.omp_set_num_threads(threads)

        packets = []
        prototypes = np.asarray(self.prototypes)
        for query, original, probabilities_row, query_id, candidate_rows, excluded_rows in zip(
            queries, embeddings, probability_rows, query_ids, candidates, excluded, strict=True,
        ):
            eligible = candidate_rows[candidate_rows >= 0]
            if excluded_rows:
                eligible = eligible[~np.isin(eligible, excluded_rows)]
            needed = min(output_k, reference_count - len(excluded_rows))
            if not np.any(query):
                # All similarities tie for a zero vector.
                eligible = np.arange(needed + len(excluded_rows), dtype="int64")
                if excluded_rows:
                    eligible = eligible[~np.isin(eligible, excluded_rows)]
                eligible = eligible[:needed]
            elif len(eligible) < needed:
                # Rare underfilled HNSW searches use the bounded reference
                # path so duplicated source IDs still can't truncate evidence.
                packets.extend(self.packet_batch_exact(
                    np.asarray(original)[None, :], probabilities_row[None, :],
                    query_uuids=[query_id], k=requested_k,
                ))
                continue
            similarities = _deterministic_similarities(query, self.embeddings[eligible])
            indices, scores = _exact_top_k_rows(eligible[None, :], similarities[None, :], needed)
            selected = indices[0] >= 0
            neighbor_rows = indices[0, selected]
            packets.append(self._packet_from_neighbors(
                query, probabilities_row, prototypes @ query,
                _deterministic_similarities(query, prototypes),
                neighbor_rows, scores[0, selected],
                _deterministic_similarities(query, self.embeddings[neighbor_rows]),
                requested_k=requested_k, algorithm=EVIDENCE_ALGORITHM,
            ))
        return packets

    def packet_batch_exact(
        self,
        embeddings: np.ndarray,
        probabilities: np.ndarray,
        *,
        query_uuids: list[str | None] | np.ndarray | None = None,
        k: int = 5,
        query_block_size: int = 64,
        reference_block_size: int = 32_768,
        diagnostics: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Build exact evidence packets with bounded similarity working memory.

        Query and reference blocks are multiplied as matrices, while only each
        query's exact top-k candidates survive between reference blocks. Equal
        similarities are first canonically binned at the documented operational
        tie resolution, then ordered by reference index in
        ``_exact_top_k_rows``. This avoids both one BLAS call per ordinary
        sample and a full
        ``query_count * reference_count`` similarity matrix.
        """
        normalized_queries, probability_rows, resolved_query_uuids = self._validated_queries(
            embeddings, probabilities, query_uuids
        )
        if query_block_size < 1 or reference_block_size < 1:
            raise ValueError("Evidence block sizes must be positive")
        requested_k = int(k)
        output_k = min(max(requested_k, 1), len(self.embeddings))
        retained_k = output_k
        packets: list[dict[str, Any]] = []
        for query_start in range(0, len(normalized_queries), query_block_size):
            query_stop = min(query_start + query_block_size, len(normalized_queries))
            query_block = normalized_queries[query_start:query_stop]
            self_rows = [
                (row, indices)
                for row, query_uuid in enumerate(resolved_query_uuids[query_start:query_stop])
                if query_uuid is not None and (indices := self._uuid_rows.get(query_uuid))
            ]
            prototype_similarities = query_block @ np.asarray(self.prototypes).T

            best_indices = np.full((len(query_block), retained_k), -1, dtype="int64")
            best_similarities = np.full(
                (len(query_block), retained_k), -np.inf, dtype="float32"
            )
            coarse_guard = _coarse_similarity_guard(query_block.shape[1])
            for reference_start in range(0, len(self.embeddings), reference_block_size):
                reference_stop = min(
                    reference_start + reference_block_size, len(self.embeddings)
                )
                reference_embeddings = np.asarray(
                    self.embeddings[reference_start:reference_stop]
                )
                similarities = query_block @ reference_embeddings.T
                for row, indices in self_rows:
                    lower = bisect_left(indices, reference_start)
                    upper = bisect_left(indices, reference_stop, lo=lower)
                    for index in indices[lower:upper]:
                        similarities[row, index - reference_start] = -np.inf

                reference_indices = np.arange(
                    reference_start, reference_stop, dtype="int64"
                )
                for row, query in enumerate(query_block):
                    scores = similarities[row]
                    invalid = np.isnan(scores)
                    if invalid.any():
                        scores = np.where(invalid, -np.inf, scores)
                    # Find the cutoff directly on the scores. Only the shortlist
                    # needs indices and deterministic rescoring.
                    take = min(retained_k, scores.size)
                    if not take:
                        continue
                    kth = scores.size - take
                    cutoff = float(np.partition(scores, kth)[kth])
                    valid_positions = np.flatnonzero(
                        (scores > -np.inf) & (scores >= cutoff - coarse_guard)
                    )
                    retained = best_indices[row] >= 0
                    candidate_indices = np.concatenate((
                        best_indices[row, retained], reference_indices[valid_positions],
                    ))
                    candidate_similarities = np.concatenate((
                        best_similarities[row, retained], similarities[row, valid_positions],
                    ))
                    if not len(candidate_indices):
                        continue
                    rank_similarities = _deterministic_similarities(
                        query, np.asarray(self.embeddings)[candidate_indices],
                    )
                    selected_indices, selected_similarities = _exact_top_k_rows(
                        candidate_indices[None, :], candidate_similarities[None, :],
                        retained_k, rank_similarities=rank_similarities[None, :],
                    )
                    best_indices[row] = selected_indices[0]
                    best_similarities[row] = selected_similarities[0]

            for row, query in enumerate(query_block):
                valid = best_indices[row] >= 0
                candidate_indices = best_indices[row, valid]
                candidate_similarities = best_similarities[row, valid]
                candidate_rank_similarities = _deterministic_similarities(
                    query, np.asarray(self.embeddings)[candidate_indices],
                )
                packets.append(
                    self._packet_from_neighbors(
                        query,
                        probability_rows[query_start + row],
                        prototype_similarities[row],
                        _deterministic_similarities(
                            query, np.asarray(self.prototypes),
                        ),
                        candidate_indices[:output_k],
                        candidate_similarities[:output_k],
                        candidate_rank_similarities[:output_k],
                        requested_k=requested_k,
                    )
                )
        if diagnostics is not None:
            # Retain the established telemetry field for API compatibility.
            diagnostics["scalar_compatibility_fallback_count"] = 0
            diagnostics["identity_evidence_algorithm"] = EXACT_EVIDENCE_ALGORITHM
            diagnostics["identity_evidence_tie_resolution"] = EVIDENCE_SIMILARITY_TIE_RESOLUTION
            diagnostics["identity_evidence_support_tie_resolution"] = EVIDENCE_SUPPORT_TIE_RESOLUTION
        return packets

    def _validated_queries(
        self, embeddings: np.ndarray, probabilities: np.ndarray,
        query_uuids: list[str | None] | np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, list[str | None]]:
        queries = np.asarray(embeddings, dtype="float32")
        probability_rows = np.asarray(probabilities)
        if queries.ndim != 2:
            raise ValueError("Evidence embeddings must be a rank-2 batch")
        if probability_rows.ndim != 2:
            raise ValueError("Evidence probabilities must be a rank-2 batch")
        if len(queries) != len(probability_rows):
            raise ValueError("Evidence embeddings and probabilities must have equal batch sizes")
        if queries.shape[1] != self.embeddings.shape[1]:
            raise ValueError("Evidence embedding dimension does not match the index")
        if probability_rows.shape[1] < 1:
            raise ValueError("Evidence probabilities must include at least one class")

        if query_uuids is None:
            resolved_query_uuids: list[str | None] = [None] * len(queries)
        else:
            if isinstance(query_uuids, (str, bytes)) or len(query_uuids) != len(queries):
                raise ValueError("Evidence query UUIDs must match the query batch size")
            resolved_query_uuids = [
                None if value is None else str(value) for value in query_uuids
            ]

        return np.ascontiguousarray(_normalize(queries)), probability_rows, resolved_query_uuids

    def _packet_from_neighbors(
        self,
        query: np.ndarray,
        probabilities: np.ndarray,
        prototype_similarities: np.ndarray,
        prototype_rank_similarities: np.ndarray,
        neighbor_indices: np.ndarray,
        neighbor_similarities: np.ndarray,
        neighbor_rank_similarities: np.ndarray,
        *,
        requested_k: int,
        algorithm: str = EXACT_EVIDENCE_ALGORITHM,
    ) -> dict[str, Any]:
        prototype_ranks = _operational_rank(
            prototype_rank_similarities, EVIDENCE_SIMILARITY_TIE_RESOLUTION
        )
        prototype_order = np.lexsort(
            (
                self.prototype_labels,
                -prototype_ranks,
            )
        )
        prototype_best = int(prototype_order[0])
        prototype_margin = (
            float(
                (prototype_ranks[prototype_best] - prototype_ranks[prototype_order[1]])
                * EVIDENCE_SIMILARITY_TIE_RESOLUTION
            )
            if len(prototype_order) > 1 else 0.0
        )
        k_used = len(neighbor_indices)
        neighbor_labels = self.labels[neighbor_indices]
        label_counts: dict[int, int] = {}
        weighted_support_raw: dict[int, float] = {}
        for label, similarity in zip(
            neighbor_labels, neighbor_rank_similarities, strict=True,
        ):
            label = int(label)
            label_counts[label] = label_counts.get(label, 0) + 1
            weight = (float(similarity) + 1.0) / 2.0
            weighted_support_raw[label] = weighted_support_raw.get(label, 0.0) + max(weight, 0.0)
        support_total = sum(weighted_support_raw.values())
        weighted_support = {
            label: value / support_total if support_total else 0.0
            for label, value in weighted_support_raw.items()
        }
        support_ranks = {
            label: float(_operational_rank(
                np.asarray([value]), EVIDENCE_SUPPORT_TIE_RESOLUTION,
            )[0])
            for label, value in weighted_support.items()
        }
        support_order = sorted(
            weighted_support,
            key=lambda label: (
                -support_ranks[label],
                label,
            ),
        )
        strongest_label = support_order[0] if support_order else None
        strongest_support = weighted_support.get(strongest_label, 0.0)
        second_support = weighted_support.get(support_order[1], 0.0) if len(support_order) > 1 else 0.0
        support_margin = (
            (support_ranks[strongest_label] - support_ranks[support_order[1]])
            * EVIDENCE_SUPPORT_TIE_RESOLUTION
            if strongest_label is not None and len(support_order) > 1
            else strongest_support - second_support
        )

        predicted_class = int(np.argmax(probabilities))
        return {
            "schema_version": EVIDENCE_SCHEMA_VERSION,
            "softmax": {
                "probabilities": [float(value) for value in probabilities],
                "predicted_class": predicted_class,
                "confidence": float(np.max(probabilities)),
            },
            "embedding": {"dimension": int(query.shape[0]), "normalized": True},
            "prototype": {
                "similarities": {
                    str(int(label)): float(similarity)
                    for label, similarity in zip(
                        self.prototype_labels, prototype_similarities, strict=True
                    )
                },
                "predicted_class": int(self.prototype_labels[prototype_best]),
                "nearest_similarity": float(prototype_similarities[prototype_best]),
                "similarity_margin": prototype_margin,
            },
            "knn": {
                "algorithm": algorithm,
                "approximate": algorithm == EVIDENCE_ALGORITHM,
                "k_requested": requested_k,
                "k_used": int(k_used),
                "nearest_neighbor_similarity": (
                    float(neighbor_similarities[0]) if k_used else None
                ),
                "nearest_neighbor_uuid": str(self.uuids[neighbor_indices[0]]) if k_used else None,
                "strongest_label": strongest_label,
                "label_agreement": (
                    float(label_counts.get(strongest_label, 0) / k_used) if k_used else 0.0
                ),
                "label_counts": {str(label): count for label, count in label_counts.items()},
                "weighted_label_support": {
                    str(label): float(value) for label, value in weighted_support.items()
                },
                "label_support_margin": float(support_margin),
                "neighbors": [
                    {
                        "uuid": str(self.uuids[index]),
                        "label": int(self.labels[index]),
                        "similarity": float(similarity),
                    }
                    for index, similarity in zip(
                        neighbor_indices, neighbor_similarities, strict=True
                    )
                ],
            },
        }


def _exact_top_k_rows(
    indices: np.ndarray, similarities: np.ndarray, k: int,
    *, rank_similarities: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Select exhaustive row-wise top-k values with operational-tie ordering.

    Raw similarities are retained in the result, but their rank is based on a
    fixed float32-resolution bucket. This deliberately treats microscopic
    numerical drift as a tie and makes the associated reference-index
    tiebreaker independent of the matrix multiplication block shape.
    """
    output_indices = np.full((len(indices), k), -1, dtype="int64")
    output_similarities = np.full((len(indices), k), -np.inf, dtype="float32")
    for row in range(len(indices)):
        ranks = similarities if rank_similarities is None else rank_similarities
        valid_positions = np.flatnonzero(
            (indices[row] >= 0)
            & ~np.isnan(similarities[row])
            & ~np.isnan(ranks[row])
            & (similarities[row] > -np.inf)
            & (ranks[row] > -np.inf)
        )
        take = min(k, len(valid_positions))
        if not take:
            continue
        valid_similarities = ranks[row, valid_positions]
        rank_similarities = _operational_rank(
            valid_similarities, EVIDENCE_SIMILARITY_TIE_RESOLUTION
        )
        if take < len(valid_positions):
            partition = np.argpartition(-rank_similarities, take - 1)[:take]
            cutoff = np.min(rank_similarities[partition])
            above = valid_positions[rank_similarities > cutoff]
            tied = valid_positions[rank_similarities == cutoff]
            tied = tied[np.argsort(indices[row, tied], kind="stable")]
            selected = np.concatenate((above, tied[: take - len(above)]))
        else:
            selected = valid_positions
        order = np.lexsort(
            (
                indices[row, selected],
                -_operational_rank(
                    ranks[row, selected], EVIDENCE_SIMILARITY_TIE_RESOLUTION
                ),
            )
        )
        selected = selected[order]
        output_indices[row, :take] = indices[row, selected]
        output_similarities[row, :take] = similarities[row, selected]
    return output_indices, output_similarities


def build_evidence_index(
    model,
    x: np.ndarray,
    y: np.ndarray,
    records: list[dict[str, Any]],
    path: str | Path,
) -> IdentityEvidenceIndex:
    _, features = predict_with_features(model, x)
    if features is None:
        raise ValueError("Classification model does not expose identity embeddings")
    index = IdentityEvidenceIndex.build(
        features,
        np.asarray(y, dtype="int64"),
        [record["uuid"] for record in records],
    )
    index.save(path)
    return index


def build_evidence_index_streaming(
    model,
    dataset,
    sample_index,
    path: str | Path,
    *,
    progress: bool = True,
    progress_callback=None,
) -> IdentityEvidenceIndex:
    """Build an evidence index without retaining decoded source images."""
    feature_model = build_feature_model(model)
    embedding_dim = int(model.get_layer("features").output.shape[-1])
    path = Path(path)
    if path.suffix == ".npz":
        embeddings = np.empty((len(sample_index), embedding_dim), dtype="float32")
    else:
        path.mkdir(parents=True, exist_ok=True)
        embeddings = np.lib.format.open_memmap(
            path / "embeddings.npy",
            mode="w+",
            dtype="float32",
            shape=(len(sample_index), embedding_dim),
        )
    labels = np.asarray([ref.target for ref in sample_index.refs], dtype="int64")
    prototype_labels = np.unique(labels)
    prototype_sums = {
        int(label): np.zeros(embedding_dim, dtype="float64")
        for label in prototype_labels
    }
    prototype_counts = {int(label): 0 for label in prototype_labels}
    display = BatchProgress(
        "Building classification evidence",
        len(sample_index),
        enabled=progress,
    )
    processed = 0
    for images, positions in dataset:
        outputs = feature_model(images, training=False)
        batch_features = np.asarray(outputs["features"], dtype="float32")
        position_values = np.asarray(positions, dtype="int64")
        normalized_batch = _normalize(batch_features)
        embeddings[position_values] = normalized_batch
        batch_labels = labels[position_values]
        for label in np.unique(batch_labels):
            selected = normalized_batch[batch_labels == label]
            prototype_sums[int(label)] += selected.sum(axis=0)
            prototype_counts[int(label)] += len(selected)
        display.update(len(position_values))
        processed += len(position_values)
        if progress_callback is not None:
            progress_callback(processed, len(sample_index))
    display.close()
    prototypes = np.stack(
        [
            _normalize(
                (
                    prototype_sums[int(label)] / max(prototype_counts[int(label)], 1)
                )[None, :]
            )[0]
            for label in prototype_labels
        ]
    )
    index = IdentityEvidenceIndex(
        embeddings=embeddings,
        labels=labels,
        uuids=np.asarray([ref.uuid for ref in sample_index.refs], dtype=str),
        prototype_labels=prototype_labels,
        prototypes=prototypes,
    )
    if path.suffix == ".npz":
        index.save(path)
    else:
        np.save(path / "labels.npy", labels, allow_pickle=False)
        np.save(path / "uuids.npy", index.uuids, allow_pickle=False)
        np.save(path / "prototype_labels.npy", prototype_labels, allow_pickle=False)
        np.save(path / "prototypes.npy", prototypes, allow_pickle=False)
        embeddings.flush()
        _write_metadata(path / "metadata.json", index)
    return index


def _write_metadata(path: Path, index: IdentityEvidenceIndex) -> None:
    metadata = {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "metric": "cosine_similarity",
        "knn_algorithm": EVIDENCE_ALGORITHM,
        "normalized": True,
        "storage": "memory_mapped_npy" if path.name == "metadata.json" else "npz",
        "reference_count": int(len(index.labels)),
        "embedding_dim": int(index.embeddings.shape[1]),
        "classes": [int(label) for label in index.prototype_labels],
    }
    path.write_text(json.dumps(metadata, indent=2) + "\n")
