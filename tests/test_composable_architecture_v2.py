from __future__ import annotations

import numpy as np
import pytest
import tensorflow as tf

from oracle_builder.artifacts.representations import write_representation_artifacts
from oracle_builder.classification.features import build_feature_model
from oracle_builder.models.resnet import build_model
from oracle_builder.models.efficientnet_v2 import build_model as build_efficientnet_v2
from oracle_builder.posthoc import open_embedding_cache


def _config():
    return {
        "architecture": {"version": 2},
        "run": {"task": "classification", "model": "resnet", "run_id": "run-v2"},
        "artifact": {"artifact_id": "artifact-v2"},
        "dataset": {"dataset_id": "dataset-v2", "fingerprint_sha256": "abc"},
        "data": {"input_shape": [16, 16, 1], "num_classes": 3},
        "model": {
            "base_filters": 4,
            "block_counts": [1, 1, 1, 1],
            "auxiliary_features": [{"name": "area", "source": "metadata.area"}],
        },
        "pooling": {"type": "avg_max"},
        "image_embedding": {"projection": {"type": "linear", "output_dim": 8}},
        "metadata": {"encoder": {"type": "mlp", "hidden_units": [4], "output_dim": 3}},
        "fusion": {"type": "projected", "output_dim": 6},
        "classifier": {"type": "cosine"},
        "normalization": {"type": "group", "groups": "auto"},
        "classification": {"stratification": {}},
        "output": {"intermediate_artifacts": {"enabled": True, "representations": ["image_embedding", "fused_embedding"], "batch_size": 2}},
    }


def test_v2_classifier_exposes_distinct_embedding_stages():
    model = build_model(_config())
    outputs = build_feature_model(model)(
        {"image": np.ones((2, 16, 16, 1), dtype="float32"), "metadata": np.ones((2, 1), dtype="float32")}
    )
    assert {"feature_map", "image_embedding", "metadata_embedding", "fused_embedding", "projection_embedding", "logits", "probabilities"}.issubset(outputs)
    assert outputs["image_embedding"].shape[-1] == 8
    assert outputs["metadata_embedding"].shape[-1] == 3
    assert outputs["fused_embedding"].shape[-1] == 6


@pytest.mark.parametrize("representation", ["image_embedding", "fused_embedding", "metadata_embedding"])
def test_embedding_only_model_prunes_unrequested_outputs_and_classifier(representation):
    model = build_model(_config())
    feature_model = build_feature_model(model, output_names=[representation])
    inputs = {"image": np.ones((2, 16, 16, 1), dtype="float32"), "metadata": np.ones((2, 1), dtype="float32")}
    expected = build_feature_model(model)(inputs, training=False)[representation]
    actual = feature_model(inputs, training=False)[representation]
    np.testing.assert_allclose(actual, expected)
    assert set(feature_model.output) == {representation}
    with pytest.raises(ValueError):
        feature_model.get_layer("logits")


def test_v2_prototype_head_and_efficientnet_v2_encoder_build():
    config = _config()
    config["classifier"] = {
        "type": "prototype", "prototypes_per_class": 2, "prototype_metric": "euclidean",
    }
    config["run"]["model"] = "efficientnet_v2_b0"
    config["model"] = {
        "width_coefficient": 0.25, "depth_coefficient": 0.2,
        "stem_filters": 8, "top_filters": 16,
    }
    config["data"]["input_shape"] = [16, 16, 1]
    model = build_efficientnet_v2(config)
    assert model.name == "efficientnet_v2_b0"
    assert model.get_layer("logits").prototypes.shape == (3, 2, 6)
    values = model(np.ones((2, 16, 16, 1), dtype="float32"))
    assert values.shape == (2, 3)


class _Ref:
    def __init__(self, index: int):
        self.index = index

    def record(self):
        return {"uuid": f"sample-{self.index}", "class_index": self.index % 3, "split": "test", "original_shape": [10, 12], "metadata": {"area": self.index}}


class _Index:
    split = "test"
    refs = [_Ref(0), _Ref(1), _Ref(2)]


def test_representation_artifacts_stream_to_mmap_cache(tmp_path):
    config = _config()
    config["model"].pop("auxiliary_features")
    model = build_model(config)
    values = np.ones((3, 16, 16, 1), dtype="float32")
    dataset = tf.data.Dataset.from_tensor_slices((values, np.arange(3, dtype="int64"))).batch(2)
    report = write_representation_artifacts(model, dataset, _Index(), config, tmp_path)
    assert {item["representation"] for item in report["caches"]} == {"image_embedding", "fused_embedding"}
    cache = open_embedding_cache(tmp_path / "intermediates" / "representations" / "test" / "image_embedding")
    assert cache.shape == (3, 8)
    assert cache.records()[0]["sample_id"] == "sample-0"


def test_representation_export_survives_first_and_late_oom_without_rewriting_rows(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from oracle_builder.inference.batching import AdaptiveInference

    config = _config()
    config["model"].pop("auxiliary_features")
    config["output"]["intermediate_artifacts"]["batch_size"] = 4
    model = build_model(config)
    feature_model = build_feature_model(model, output_names=["image_embedding", "fused_embedding"])
    weights = [value.copy() for value in model.get_weights()]
    images = np.ones((6, 16, 16, 1), dtype="float32")
    images[:, 0, 0, 0] = np.arange(6)
    expected = {name: np.asarray(value) for name, value in feature_model(images, training=False).items()}
    calls = []

    class LimitedModel:
        output = feature_model.output

        def __call__(self, inputs, training=False):
            first = int(inputs[0, 0, 0, 0])
            calls.append((first, len(inputs)))
            maximum = 2 if first < 4 else 1
            if len(inputs) > maximum:
                raise tf.errors.ResourceExhaustedError(None, None, "synthetic GPU OOM")
            return feature_model(inputs, training=training)

    monkeypatch.setattr("oracle_builder.artifacts.representations.build_feature_model", lambda *args, **kwargs: LimitedModel())
    inference = AdaptiveInference(4)
    progress = []
    dataset = tf.data.Dataset.from_tensor_slices((images, np.arange(6))).batch(4)
    index = SimpleNamespace(split="test", refs=[_Ref(value) for value in range(6)])
    report = write_representation_artifacts(model, dataset, index, config, tmp_path,
                                           inference=inference, progress=lambda done, total: progress.append(done))
    assert progress == [2, 4, 5, 6]
    assert calls == [(0, 4), (0, 2), (2, 2), (4, 2), (4, 1), (5, 1)]
    assert report["inference"]["oom_retries"] == 2
    for name, values in expected.items():
        cache = open_embedding_cache(tmp_path / "intermediates/representations/test" / name)
        np.testing.assert_allclose(cache.embeddings, values, atol=1e-5)
        assert [row["sample_id"] for row in cache.iter_records()] == [f"sample-{value}" for value in range(6)]
    for before, after in zip(weights, model.get_weights(), strict=True):
        np.testing.assert_array_equal(before, after)


def test_representation_artifacts_share_one_dataset_pass_and_model_call_per_batch(
    tmp_path, monkeypatch
):
    class CountingDataset:
        def __init__(self):
            self.traversals = 0
            self.batches = [
                (np.asarray([[1.0], [2.0]], dtype="float32"), np.asarray([0, 1])),
                (np.asarray([[3.0]], dtype="float32"), np.asarray([2])),
            ]

        def __iter__(self):
            self.traversals += 1
            yield from self.batches

    class FeatureModel:
        def __init__(self):
            self.calls = 0
            self.output = {
                "image_embedding": None,
                "fused_embedding": None,
            }

        def __call__(self, inputs, training=False):
            self.calls += 1
            values = np.asarray(inputs, dtype="float32")
            return {
                "image_embedding": np.concatenate((values, values + 10), axis=1),
                "fused_embedding": np.concatenate((values + 20, values + 30), axis=1),
            }

    dataset = CountingDataset()
    feature_model = FeatureModel()
    monkeypatch.setattr(
        "oracle_builder.artifacts.representations.build_feature_model",
        lambda _model, **_kwargs: feature_model,
    )
    progress = []
    config = _config()
    report = write_representation_artifacts(
        object(),
        dataset,
        _Index(),
        config,
        tmp_path,
        progress=lambda completed, total: progress.append((completed, total)),
    )

    assert dataset.traversals == 1
    assert feature_model.calls == 2
    assert progress == [(2, 3), (3, 3)]
    assert {item["representation"] for item in report["caches"]} == {
        "image_embedding",
        "fused_embedding",
    }
    image_cache = open_embedding_cache(
        tmp_path / "intermediates" / "representations" / "test" / "image_embedding"
    )
    fused_cache = open_embedding_cache(
        tmp_path / "intermediates" / "representations" / "test" / "fused_embedding"
    )
    np.testing.assert_array_equal(
        image_cache.embeddings, np.asarray([[1, 11], [2, 12], [3, 13]], dtype="float32")
    )
    np.testing.assert_array_equal(
        fused_cache.embeddings, np.asarray([[21, 31], [22, 32], [23, 33]], dtype="float32")
    )
    assert fused_cache.records()[2]["sample_id"] == "sample-2"
