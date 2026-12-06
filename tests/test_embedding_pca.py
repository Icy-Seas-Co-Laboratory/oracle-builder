from __future__ import annotations

import json

import numpy as np
import pytest

from oracle_builder.embedding.pca import (
    embedding_batches,
    transform_embeddings,
    write_classification_pca,
    write_embedding_pca,
)


@pytest.mark.parametrize("shape", [(19, 4), (4, 9)])
def test_full_centered_pca_matches_svd_and_round_trips(tmp_path, shape):
    values = np.random.default_rng(7).normal(size=shape) * np.arange(1, shape[1] + 1) + 1000
    ids = [str(i) for i in range(len(values))]
    metadata = write_embedding_pca((values[:3], values[3:7], values[7:]), tmp_path, {}, ids)
    centered = values - values.mean(axis=0)
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    count = min(shape[0] - 1, shape[1])
    with np.load(tmp_path / metadata["path"], allow_pickle=False) as saved:
        np.testing.assert_allclose(saved["mean"], values.mean(axis=0))
        np.testing.assert_allclose(saved["explained_variance"], singular_values[:count] ** 2 / (len(values) - 1))
        np.testing.assert_allclose(np.abs(saved["components"] @ vt[:count].T), np.eye(count), atol=1e-10)
        np.testing.assert_allclose(saved["components"] @ saved["components"].T, np.eye(count), atol=1e-12)
        expected = centered @ saved["components"][:2].T
    projected = transform_embeddings(values, tmp_path / metadata["path"], n_components=2)
    np.testing.assert_allclose(projected, expected, atol=1e-10)
    assert metadata["scaled"] is False
    assert metadata["whiten"] is False
    assert metadata["sample_count"] == len(values)
    # The training mean is reused for inference, even for a one-item request.
    np.testing.assert_allclose(
        transform_embeddings(values[0], tmp_path / metadata["path"], n_components=2), expected[0], atol=1e-10
    )


def test_constant_embeddings_and_single_example_are_explicit(tmp_path):
    metadata = write_embedding_pca([np.ones((3, 4))], tmp_path, {}, ["a", "b", "c"])
    with np.load(tmp_path / metadata["path"]) as saved:
        assert np.all(saved["explained_variance_ratio"] == 0)
    assert metadata["effective_rank"] == 0
    single = tmp_path  # A retry must remove an older numerical artifact.
    metadata = write_embedding_pca([np.ones((1, 4))], single, {}, ["a"])
    assert metadata["status"] == "unavailable"
    assert metadata["path"] is None
    assert not (single / "model/embedding_pca.npz").exists()
    assert json.loads((single / "model/embedding_pca.json").read_text()) == metadata


def test_failed_write_preserves_previous_complete_matrix(tmp_path, monkeypatch):
    metadata = write_embedding_pca([np.eye(3)], tmp_path, {}, ["a", "b", "c"])
    previous = (tmp_path / metadata["path"]).read_bytes()

    def fail(handle, **kwargs):
        handle.write(b"partial archive")
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez", fail)
    with pytest.raises(OSError, match="disk full"):
        write_embedding_pca([np.eye(3) * 2], tmp_path, {}, ["a", "b", "c"])
    assert (tmp_path / metadata["path"]).read_bytes() == previous
    assert sorted(path.name for path in (tmp_path / "model").iterdir()) == ["embedding_pca.json", "embedding_pca.npz"]


@pytest.mark.parametrize("positions", [[0, 0], [0], [0, 2], [-1, 0]])
def test_extraction_rejects_duplicate_missing_or_unknown_positions(positions):
    dataset = [(np.ones((len(positions), 3)), np.asarray(positions))]
    with pytest.raises(ValueError, match="PCA extraction"):
        list(embedding_batches(lambda x, **kwargs: x, dataset, classifier=False, sample_count=2))


def test_extraction_preserves_raw_scale_in_inference_mode():
    values = np.array([[3., 4.], [0., 2.]])
    calls = []

    def model(inputs, *, training):
        calls.append(training)
        return inputs

    extracted = list(embedding_batches(model, [(values, np.array([1, 0]))], classifier=False, sample_count=2))
    np.testing.assert_array_equal(extracted[0], values)
    assert calls == [False]


@pytest.mark.parametrize("classifier", [True, False])
def test_extraction_supports_savedmodel_serving_predictor(classifier):
    class Predictor:
        def predict_features(self, inputs, *, verbose):
            return inputs * 2

        def predict_embedding(self, inputs, *, verbose):
            return inputs * 3

    values = np.ones((2, 3))
    result = list(embedding_batches(Predictor(), [(values, np.array([0, 1]))],
                                   classifier=classifier, sample_count=2))
    np.testing.assert_array_equal(result[0], values * (2 if classifier else 3))


@pytest.mark.parametrize("values, ids", [
    (np.zeros((2, 3)), ["a"]),
    (np.zeros((0, 3)), []),
    (np.array([[np.nan, 0]]), ["a"]),
    (np.zeros((2, 2, 2)), ["a", "b"]),
])
def test_invalid_or_incomplete_embeddings_are_rejected(tmp_path, values, ids):
    with pytest.raises(ValueError, match="PCA"):
        write_embedding_pca([values], tmp_path, {}, ids)
    assert not (tmp_path / "model/embedding_pca.npz").exists()


@pytest.mark.parametrize("n_components", [0, 4, True, 1.5])
def test_transform_rejects_invalid_component_counts(tmp_path, n_components):
    metadata = write_embedding_pca([np.eye(3)], tmp_path, {}, ["a", "b", "c"])
    with pytest.raises(ValueError, match="n_components"):
        transform_embeddings(np.ones((2, 3)), tmp_path / metadata["path"], n_components=n_components)


@pytest.mark.parametrize("streaming", [True, False])
def test_classifier_uses_every_training_item_without_augmentation_or_holdouts(tmp_path, streaming):
    from oracle_builder.classification.features import build_embedding_model
    from oracle_builder.data.sqlite_dataset import create_synthetic_classification, load_arrays
    from oracle_builder.data.sqlite_stream import make_streaming_classification_bundle
    from oracle_builder.registry import get_model_builder

    database = tmp_path / "data.sqlite"
    create_synthetic_classification(database, n=12, shape=(8, 8, 1), classes=2)
    config = {
        "run": {"task": "classification", "seed": 7},
        "architecture": {"version": 1},
        "data": {"input_shape": [8, 8, 1], "num_classes": 2, "batch_size": 3,
                 "validation_split": 0.25, "test_split": 0.25,
                 "streaming": {"reader_workers": 1}},
        "preprocessing": {"resize_mode": "fit_pad", "normalization": "dtype", "rescale": True},
        "model": {"base_filters": 2, "embedding_dim": 4, "normalize_embeddings": False},
        "augmentation": {"enabled": True, "repeats_per_epoch": 5},
    }
    model = get_model_builder("simple_cnn")(config)
    images, _, records = load_arrays(database, config, split="train")
    assert 2 < len(records) < 12
    expected = np.asarray(build_embedding_model(model)(images, training=False), dtype=np.float64)
    bundle = make_streaming_classification_bundle(database, config) if streaming else None
    try:
        metadata = write_classification_pca(model, database, config, tmp_path, batch_size=3, bundle=bundle)
    finally:
        if bundle is not None:
            bundle.close()
    assert metadata["sample_count"] == len(records)
    with np.load(tmp_path / metadata["path"]) as saved:
        np.testing.assert_allclose(saved["mean"], expected.mean(axis=0), atol=1e-6)
        np.testing.assert_allclose(saved["explained_variance"], np.linalg.eigvalsh(np.cov(expected.T))[::-1], atol=1e-6)


@pytest.mark.parametrize("conditioned", [False, True])
def test_stratified_pca_uses_each_canonical_training_item_once(tmp_path, conditioned):
    import sqlite3
    from oracle_builder.classification.features import build_embedding_model
    from oracle_builder.classification.stratified_data import add_stratum_dimension_input
    from oracle_builder.classification.stratified_training import make_canonical_bundle, shared_model_config
    from oracle_builder.data.decoders import encode_npy
    from oracle_builder.data.sqlite_dataset import create_synthetic_classification
    from oracle_builder.registry import get_model_builder

    database = tmp_path / "data.sqlite"
    create_synthetic_classification(database, n=6, shape=(8, 8, 1), classes=2)
    with sqlite3.connect(database) as connection:
        assets = connection.execute("SELECT image_asset_id FROM classification_items ORDER BY item_id").fetchall()
        for i, (asset_id,) in enumerate(assets):
            side = 8 if i % 2 else 12
            values = np.full((side, side, 1), i / 6, dtype="float32")
            connection.execute(
                "UPDATE assets SET payload = ?, encoding = 'npy', shape_json = ? WHERE asset_id = ?",
                (encode_npy(values), json.dumps(list(values.shape)), asset_id),
            )
    config = {
        "run": {"task": "classification", "seed": 7},
        "architecture": {"version": 1},
        "data": {"input_shape": [8, 8, 1], "num_classes": 2, "batch_size": 2,
                 "validation_split": 0.0, "test_split": 0.0},
        "classification": {"stratification": {
            "enabled": True, "dimensions": [8, 16], "basis": "max_original_dimension",
            "conditioning": {"enabled": conditioned, "embedding_dim": 2},
            "training_routing": {"enabled": True, "adjacent_lower_probability": 1.0, "seed": 7},
        }},
        "preprocessing": {"resize_mode": "fit_pad", "normalization": "dtype", "rescale": True},
        "model": {"base_filters": 2, "embedding_dim": 4, "normalize_embeddings": False},
        "augmentation": {"enabled": True, "repeats_per_epoch": 5},
    }
    model = get_model_builder("simple_cnn")(shared_model_config(config))
    encoder = build_embedding_model(model)
    expected = []
    for dimension in [8, 16]:
        bundle = make_canonical_bundle(database, config, dimension)
        try:
            dataset = add_stratum_dimension_input(
                bundle.source.indexed_image_dataset(bundle.indices["train"], batch_size=2), dimension, config
            )
            expected.extend(np.asarray(encoder(inputs, training=False)) for inputs, _ in dataset)
        finally:
            bundle.close()
    expected = np.concatenate(expected).astype("float64")
    metadata = write_classification_pca(model, database, config, tmp_path, batch_size=2)
    assert metadata["sample_count"] == 6
    assert metadata["routing"] == "canonical_max_original_dimension"
    with np.load(tmp_path / metadata["path"]) as saved:
        np.testing.assert_allclose(saved["mean"], expected.mean(axis=0), atol=1e-6)
        np.testing.assert_allclose(saved["explained_variance"], np.linalg.eigvalsh(np.cov(expected.T))[::-1], atol=1e-6)
