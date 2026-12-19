from __future__ import annotations

import numpy as np

from oracle_builder.classification.evidence import IdentityEvidenceIndex


def test_cosine_knn_packet_reports_requested_evidence_and_excludes_self():
    index = IdentityEvidenceIndex.build(
        embeddings=np.asarray(
            [
                [1.0, 0.0],
                [0.8, 0.6],
                [0.0, 1.0],
                [-1.0, 0.0],
            ],
            dtype="float32",
        ),
        labels=np.asarray([0, 0, 1, 2]),
        uuids=["self", "same-class", "other-class", "opposite"],
    )

    packet = index.packet(
        np.asarray([1.0, 0.0]),
        np.asarray([0.7, 0.2, 0.1]),
        query_uuid="self",
        k=3,
    )

    assert packet["softmax"]["predicted_class"] == 0
    assert packet["prototype"]["predicted_class"] == 0
    assert packet["knn"]["k_used"] == 3
    assert packet["knn"]["algorithm"] == "faiss_hnsw_cosine_v1"
    assert packet["knn"]["approximate"] is True
    assert packet["knn"]["nearest_neighbor_uuid"] == "same-class"
    assert np.isclose(packet["knn"]["nearest_neighbor_similarity"], 0.8)
    assert np.isclose(packet["knn"]["label_agreement"], 1 / 3)
    assert packet["knn"]["strongest_label"] == 0
    assert packet["knn"]["weighted_label_support"]["0"] > packet["knn"][
        "weighted_label_support"
    ]["1"]
    assert packet["knn"]["label_support_margin"] > 0
    assert all(neighbor["uuid"] != "self" for neighbor in packet["knn"]["neighbors"])


def test_normalized_cosine_and_euclidean_neighbor_rankings_match():
    rng = np.random.default_rng(123)
    references = rng.normal(size=(20, 8)).astype("float32")
    query = rng.normal(size=8).astype("float32")
    index = IdentityEvidenceIndex.build(
        references,
        np.arange(20) % 3,
        [f"roi-{index}" for index in range(20)],
    )
    normalized_query = query / np.linalg.norm(query)

    cosine_order = np.argsort(-(index.embeddings @ normalized_query))
    euclidean_order = np.argsort(
        np.sum((index.embeddings - normalized_query[None, :]) ** 2, axis=1)
    )

    np.testing.assert_array_equal(cosine_order, euclidean_order)


def test_evidence_index_round_trips_without_pickle(tmp_path):
    index = IdentityEvidenceIndex.build(
        np.eye(3, dtype="float32"),
        np.asarray([0, 1, 2]),
        ["a", "b", "c"],
    )
    path = tmp_path / "evidence.npz"

    index.save(path)
    loaded = IdentityEvidenceIndex.load(path)

    np.testing.assert_allclose(loaded.embeddings, index.embeddings)
    np.testing.assert_allclose(loaded.prototypes, index.prototypes)
    np.testing.assert_array_equal(loaded.uuids, index.uuids)
    assert path.with_suffix(".json").exists()


def test_packet_batch_matches_independent_scalar_search_across_blocks():
    rng = np.random.default_rng(711)
    references = rng.normal(size=(23, 7)).astype("float32")
    query_embeddings = rng.normal(size=(5, 7)).astype("float32")
    probabilities = rng.uniform(size=(5, 4)).astype("float32")
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    uuids = [f"reference-{position}" for position in range(len(references))]
    index = IdentityEvidenceIndex.build(
        references,
        np.arange(len(references)) % 4,
        uuids,
    )
    query_uuids = ["reference-2", None, "reference-12", None, "missing"]

    packets = index.packet_batch_exact(
        query_embeddings,
        probabilities,
        query_uuids=query_uuids,
        k=6,
        query_block_size=2,
        reference_block_size=5,
    )

    normalized_queries = query_embeddings / np.linalg.norm(
        query_embeddings, axis=1, keepdims=True
    )
    for position, packet in enumerate(packets):
        similarities = index.embeddings @ normalized_queries[position]
        eligible = np.asarray(
            [
                query_uuids[position] is None or uuid != query_uuids[position]
                for uuid in uuids
            ]
        )
        expected_indices = np.flatnonzero(eligible)
        expected_indices = expected_indices[
            np.lexsort((expected_indices, -similarities[expected_indices]))
        ][:6]
        neighbors = packet["knn"]["neighbors"]
        assert [row["uuid"] for row in neighbors] == [
            uuids[index] for index in expected_indices
        ]
        np.testing.assert_allclose(
            [row["similarity"] for row in neighbors],
            similarities[expected_indices],
            rtol=1e-6,
            atol=1e-7,
        )
        prototype_similarities = index.prototypes @ normalized_queries[position]
        np.testing.assert_allclose(
            list(packet["prototype"]["similarities"].values()),
            prototype_similarities,
            rtol=1e-6,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            packet["softmax"]["probabilities"], probabilities[position]
        )


def test_packet_batch_excludes_duplicate_self_uuids_and_handles_zero_queries():
    index = IdentityEvidenceIndex.build(
        np.asarray(
            [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]],
            dtype="float32",
        ),
        np.asarray([0, 1, 2, 3]),
        ["duplicate", "duplicate", "first-tie", "second-tie"],
    )
    queries = np.zeros((2, 2), dtype="float32")
    probabilities = np.asarray([[0.7, 0.1, 0.1, 0.1]] * 2, dtype="float32")

    small_blocks = index.packet_batch_exact(
        queries,
        probabilities,
        query_uuids=["duplicate", None],
        k=20,
        query_block_size=1,
        reference_block_size=1,
    )
    large_blocks = index.packet_batch_exact(
        queries,
        probabilities,
        query_uuids=["duplicate", None],
        k=20,
        query_block_size=8,
        reference_block_size=8,
    )

    assert small_blocks == large_blocks
    assert small_blocks[0]["knn"]["k_used"] == 2
    assert [
        row["uuid"] for row in small_blocks[0]["knn"]["neighbors"]
    ] == ["first-tie", "second-tie"]
    assert small_blocks[1]["knn"]["k_used"] == 4
    assert [
        row["label"] for row in small_blocks[1]["knn"]["neighbors"]
    ] == [0, 1, 2, 3]


def test_packet_batch_keeps_deterministic_batched_order_for_near_neighbors_after_self_exclusion(
    monkeypatch,
):
    index = IdentityEvidenceIndex.build(
        np.asarray(
            [
                [1.0, 0.0],
                [0.9, 0.1],
                [1.0, 0.0],
                [1.0, 0.001],
                [0.0, 1.0],
            ],
            dtype="float32",
        ),
        np.asarray([2, 2, 0, 1, 1]),
        ["self", "self", "first", "boundary", "distant"],
    )
    probabilities = np.asarray([[0.6, 0.3, 0.1]], dtype="float32")
    def unexpected_scalar(*_args, **_kwargs):
        raise AssertionError("near-neighbor batch must not fall back to scalar search")

    monkeypatch.setattr(index, "packet", unexpected_scalar)
    diagnostics = {}

    packets = index.packet_batch_exact(
        np.asarray([[1.0, 0.0]], dtype="float32"),
        probabilities,
        query_uuids=["self"],
        k=1,
        query_block_size=1,
        reference_block_size=2,
        diagnostics=diagnostics,
    )

    assert diagnostics == {
        "scalar_compatibility_fallback_count": 0,
        "identity_evidence_algorithm": "exhaustive_batched_operational_ties_v4",
        "identity_evidence_tie_resolution": 2e-6,
        "identity_evidence_support_tie_resolution": 2e-6,
    }
    assert packets[0]["knn"]["nearest_neighbor_uuid"] == "first"
    assert all(
        neighbor["uuid"] != "self"
        for neighbor in packets[0]["knn"]["neighbors"]
    )


def test_packet_batch_keeps_nonambiguous_and_tiny_indices_on_fast_path(monkeypatch):
    index = IdentityEvidenceIndex.build(
        np.asarray([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype="float32"),
        np.asarray([0, 1, 2]),
        ["first", "second", "third"],
    )

    def unexpected_scalar(*_args, **_kwargs):
        raise AssertionError("nonambiguous batch query used scalar compatibility path")

    monkeypatch.setattr(index, "packet", unexpected_scalar)
    diagnostics = {}
    packet = index.packet_batch_exact(
        np.asarray([[1.0, 0.0]], dtype="float32"),
        np.asarray([[0.8, 0.1, 0.1]], dtype="float32"),
        k=1,
        query_block_size=1,
        reference_block_size=1,
        diagnostics=diagnostics,
    )[0]

    assert packet["knn"]["nearest_neighbor_uuid"] == "first"
    assert diagnostics == {
        "scalar_compatibility_fallback_count": 0,
        "identity_evidence_algorithm": "exhaustive_batched_operational_ties_v4",
        "identity_evidence_tie_resolution": 2e-6,
        "identity_evidence_support_tie_resolution": 2e-6,
    }
    empty_diagnostics = {}
    assert index.packet_batch_exact(
        np.empty((0, 2), dtype="float32"),
        np.empty((0, 3), dtype="float32"),
        diagnostics=empty_diagnostics,
    ) == []
    assert empty_diagnostics == {
        "scalar_compatibility_fallback_count": 0,
        "identity_evidence_algorithm": "exhaustive_batched_operational_ties_v4",
        "identity_evidence_tie_resolution": 2e-6,
        "identity_evidence_support_tie_resolution": 2e-6,
    }

    tiny = IdentityEvidenceIndex.build(
        np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype="float32"),
        np.asarray([0, 1]),
        ["self", "remaining"],
    )
    monkeypatch.setattr(tiny, "packet", unexpected_scalar)
    tiny_packet = tiny.packet_batch(
        np.asarray([[1.0, 0.0]], dtype="float32"),
        np.asarray([[0.8, 0.2]], dtype="float32"),
        query_uuids=["self"],
        k=5,
    )[0]
    assert tiny_packet["knn"]["k_used"] == 1
    assert tiny_packet["knn"]["nearest_neighbor_uuid"] == "remaining"


def test_packet_batch_canonicalizes_near_ties_across_block_shapes():
    """A sub-resolution score difference cannot change an evidence label."""
    index = IdentityEvidenceIndex.build(
        np.asarray(
            [[1.0, 0.001], [1.0, 0.0], [0.0, 1.0]], dtype="float32"
        ),
        np.asarray([3, 8, 9]),
        ["stable-first", "raw-slightly-higher", "distant"],
    )
    queries = np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype="float32")
    probabilities = np.asarray([[0.1, 0.8, 0.1]] * 2, dtype="float32")

    small = index.packet_batch_exact(
        queries, probabilities, k=1, query_block_size=1, reference_block_size=1
    )
    large = index.packet_batch_exact(
        queries, probabilities, k=1, query_block_size=8, reference_block_size=8
    )

    assert small == large
    assert [packet["knn"]["nearest_neighbor_uuid"] for packet in small] == [
        "stable-first", "stable-first"
    ]
    assert [packet["knn"]["strongest_label"] for packet in small] == [3, 3]
    assert [packet["prototype"]["predicted_class"] for packet in small] == [3, 3]


def test_packet_batch_canonicalizes_adversarial_near_duplicates_with_filler_queries():
    rng = np.random.default_rng(991)
    base = rng.normal(size=257).astype("float32")
    base /= np.linalg.norm(base)
    references = rng.normal(size=(67, 257)).astype("float32")
    references[:12] = base + rng.normal(
        scale=1e-4, size=(12, 257),
    ).astype("float32")
    index = IdentityEvidenceIndex.build(
        references, np.arange(67) % 4, [str(index) for index in range(67)]
    )
    query = base[None, :]
    probabilities = np.asarray([[0.4, 0.3, 0.2, 0.1]], dtype="float32")
    small = index.packet_batch_exact(query, probabilities, k=5, query_block_size=1, reference_block_size=7)
    fillers = rng.normal(size=(15, 257)).astype("float32")
    large = index.packet_batch_exact(
        np.vstack((query, fillers)),
        np.repeat(probabilities, 16, axis=0),
        k=5,
        query_block_size=16,
        reference_block_size=67,
    )
    expected_neighbors = [row["uuid"] for row in small[0]["knn"]["neighbors"]]
    assert [row["uuid"] for row in large[0]["knn"]["neighbors"]] == expected_neighbors
    assert large[0]["knn"]["strongest_label"] == small[0]["knn"]["strongest_label"]
    assert large[0]["prototype"]["predicted_class"] == small[0]["prototype"]["predicted_class"]


def test_hnsw_batches_reuse_graph_and_preserve_softmax_and_prototype():
    rng = np.random.default_rng(29)
    vectors = rng.normal(size=(320, 16)).astype("float32")
    index = IdentityEvidenceIndex.build(vectors, np.arange(len(vectors)) % 3, [str(i) for i in range(len(vectors))])
    probabilities = np.asarray([[0.1, 0.8, 0.1], [0.4, 0.4, 0.2]], dtype="float32")
    diagnostics = {}

    packets = index.packet_batch(vectors[:2], probabilities, query_uuids=["0", "1"], diagnostics=diagnostics)
    graph = index._search_index
    exact = index.packet_batch_exact(vectors[:2], probabilities, query_uuids=["0", "1"])
    assert index._search_index is graph
    assert diagnostics["identity_evidence_algorithm"] == "faiss_hnsw_cosine_v1"
    for item_id, approximate, reference in zip(["0", "1"], packets, exact, strict=True):
        assert approximate["softmax"] == reference["softmax"]
        np.testing.assert_allclose(
            list(approximate["prototype"]["similarities"].values()),
            list(reference["prototype"]["similarities"].values()), atol=1e-7,
        )
        assert approximate["knn"]["k_used"] == 5
        assert all(row["uuid"] != item_id for row in approximate["knn"]["neighbors"])


def test_hnsw_backfills_when_many_reference_rows_share_the_query_identity():
    repeated = np.repeat(np.asarray([[1, 0]], dtype="float32"), 90, axis=0)
    vectors = np.concatenate((repeated, np.asarray([[0, 1], [0, -1]], dtype="float32")))
    index = IdentityEvidenceIndex.build(vectors, np.zeros(len(vectors)), ["same"] * len(repeated) + ["up", "down"])

    packet = index.packet(vectors[0], np.asarray([1.0]), query_uuid="same")
    assert packet["knn"]["approximate"] is False
    assert [row["uuid"] for row in packet["knn"]["neighbors"]] == ["up", "down"]
