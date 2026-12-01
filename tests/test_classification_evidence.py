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

    packets = index.packet_batch(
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

    small_blocks = index.packet_batch(
        queries,
        probabilities,
        query_uuids=["duplicate", None],
        k=20,
        query_block_size=1,
        reference_block_size=1,
    )
    large_blocks = index.packet_batch(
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
