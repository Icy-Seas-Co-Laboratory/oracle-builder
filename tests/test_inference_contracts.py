from __future__ import annotations

import json
import subprocess
import sys
import uuid

import numpy as np
import pytest

from oracle_builder.classification.evidence import IdentityEvidenceIndex
from oracle_builder.inference import (
    ArrayPayload,
    InferenceBundle,
    InferenceItem,
    InferenceResultSet,
    ModelReference,
    SourceReference,
    run_connector,
)


def test_prediction_contract_import_does_not_eagerly_import_the_workflow():
    # Training imports prediction serialization, which imports ArrayPayload.
    # That low-level contracts path must not recursively import the workflow.
    result = subprocess.run(
        [sys.executable, "-c", "import oracle_builder.evaluation.predictions"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr


def model_reference(task: str = "classification") -> ModelReference:
    return ModelReference(
        artifact_id=str(uuid.uuid4()),
        run_id=str(uuid.uuid4()),
        task=task,
        architecture="simple_cnn" if task == "classification" else "unet",
        artifact_fingerprint="a" * 64,
    )


def _assert_nested_approximately_equal(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_nested_approximately_equal(actual[key], expected[key])
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for actual_value, expected_value in zip(actual, expected, strict=True):
            _assert_nested_approximately_equal(actual_value, expected_value)
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-6, abs=1e-7)
    else:
        assert actual == expected


def test_inference_item_and_array_assets_have_uuid_and_hash_identity():
    source = SourceReference("pelagia", "roi", "pelagia-roi-42")
    first = ArrayPayload(np.arange(9, dtype="uint8").reshape(3, 3))
    second = ArrayPayload(np.arange(9, dtype="uint8").reshape(3, 3))
    item = InferenceItem(inputs={"image": first}, source=source)

    assert uuid.UUID(first.asset_id)
    assert first.sha256 == second.sha256
    assert len(item.input_sha256) == 64
    encoded = item.to_dict(include_data=False)
    assert encoded["schema_name"] == "oracle_builder.inference_item"
    assert encoded["source"]["resource_id"] == "pelagia-roi-42"
    assert "data_base64" not in encoded["inputs"]["image"]


def test_result_set_json_lines_is_a_streamable_envelope():
    execution = {
        "gpu_accelerated": False,
        "accelerator": "cpu",
        "device_type": "CPU",
        "device_name": "/device:CPU:0",
    }
    result_set = InferenceResultSet(
        model=model_reference(),
        execution=execution,
    ).complete()
    events = [json.loads(value) for value in result_set.to_json_lines()]

    assert events[0]["event"] == "result_set_start"
    assert events[0]["execution"] == execution
    assert events[-1]["event"] == "result_set_complete"
    assert events[-1]["counts"]["requested"] == 0


def test_connector_is_in_memory_by_default(tmp_path):
    class EchoBundle:
        model_reference = model_reference()

        def predict(
            self, item, *, result_set_id=None, sequence_number=None
        ):
            from oracle_builder.inference.contracts import InferenceResult

            return InferenceResult(
                request_id=item.request_id,
                item_id=item.item_id,
                model=self.model_reference,
                output={
                    "type": "classification",
                    "logits": [0.0],
                    "probabilities": [{"class_index": 0, "probability": 1.0}],
                },
                input_sha256=item.input_sha256,
                result_set_id=result_set_id,
                sequence_number=sequence_number,
            )

    result_set = run_connector(
        EchoBundle(),
        [InferenceItem.from_array(np.zeros((2, 2), dtype="uint8"))],
    )

    assert result_set.counts["succeeded"] == 1
    assert list(tmp_path.iterdir()) == []


def test_classification_bundle_uses_one_model_call_for_a_supplied_batch():
    class BatchRecordingModel:
        def __init__(self):
            self.batch_sizes = []

        def predict_outputs(self, values, verbose=0):
            self.batch_sizes.append(int(values.shape[0]))
            batch = int(values.shape[0])
            return {
                "logits": np.tile([[1.0, 2.0]], (batch, 1)),
                "probabilities": np.tile([[0.25, 0.75]], (batch, 1)),
                "features": np.tile([[0.6, 0.8]], (batch, 1)),
            }

    config = {
        "run": {"task": "classification", "model": "test"},
        "data": {"input_shape": [4, 4, 1]},
        "model": {"normalize_embeddings": True},
        "preprocessing": {
            "resize_mode": "fit_pad",
            "normalization": "dtype",
            "rescale": True,
            "channel_mode": "grayscale",
            "interpolation": "bilinear",
        },
    }
    model = BatchRecordingModel()
    bundle = InferenceBundle(model, config, model_reference())
    items = [
        InferenceItem.from_array(np.full((3, 5), value, dtype="uint8"))
        for value in (20, 80, 160)
    ]

    result_set = bundle.predict_batch(items)

    assert model.batch_sizes == [3]
    assert [result.request_id for result in result_set.results] == [
        item.request_id for item in items
    ]
    assert all(result.status == "ok" for result in result_set.results)
    assert result_set.execution["accelerator"] in {"gpu", "cpu"}
    assert isinstance(result_set.execution["gpu_accelerated"], bool)
    assert all(result.output["decision"]["class_index"] == 1 for result in result_set.results)


def test_classification_bundle_batches_exact_evidence_with_correlated_failures(monkeypatch):
    class Model:
        def predict_outputs(self, values, verbose=0):
            batch_size = len(values)
            return {
                "logits": np.asarray(
                    [[2.0, 1.0], [0.25, 1.75]], dtype="float32"
                )[:batch_size],
                "probabilities": np.asarray(
                    [[0.75, 0.25], [0.15, 0.85]], dtype="float32"
                )[:batch_size],
                "features": np.asarray(
                    [[1.0, 0.0], [0.0, 1.0]], dtype="float32"
                )[:batch_size],
            }

    evidence_index = IdentityEvidenceIndex.build(
        np.asarray(
            [[1.0, 0.0], [0.8, 0.6], [0.0, 1.0], [-0.8, -0.6]],
            dtype="float32",
        ),
        np.asarray([0, 0, 1, 1]),
        ["self-a", "a-neighbor", "self-b", "opposite"],
    )
    scalar_packet = evidence_index.packet
    batch_packet = evidence_index.packet_batch
    scalar_calls = []
    batch_calls = []

    def record_scalar(*args, **kwargs):
        scalar_calls.append(kwargs.get("query_uuid"))
        return scalar_packet(*args, **kwargs)

    def record_batch(*args, **kwargs):
        batch_calls.append(list(kwargs["query_uuids"]))
        return batch_packet(*args, **kwargs)

    monkeypatch.setattr(evidence_index, "packet", record_scalar)
    monkeypatch.setattr(evidence_index, "packet_batch", record_batch)
    config = {
        "run": {"task": "classification", "model": "test"},
        "data": {"input_shape": [2, 2, 1]},
        "dataset": {
            "labels": [
                {"class_index": 0, "name": "a"},
                {"class_index": 1, "name": "b"},
            ]
        },
        "model": {"normalize_embeddings": True},
        "preprocessing": {
            "resize_mode": "fit_pad",
            "normalization": "dtype",
            "rescale": True,
            "channel_mode": "grayscale",
            "interpolation": "bilinear",
        },
        "evidence": {"knn_k": 3},
    }
    bundle = InferenceBundle(
        Model(), config, model_reference(), evidence_index=evidence_index
    )
    items = [
        InferenceItem.from_array(
            np.ones((2, 2), dtype="uint8"),
            source=SourceReference("pelagia", "roi", "self-a"),
        ),
        InferenceItem.from_array(
            np.ones((2, 2), dtype="uint8"), metadata={"reject": True}
        ),
        InferenceItem.from_array(
            np.zeros((2, 2), dtype="uint8"),
            source=SourceReference("pelagia", "roi", "self-b"),
        ),
    ]
    prepare = bundle._prepare_classification

    def reject_marked(item):
        if item.metadata.get("reject"):
            raise ValueError("invalid test input")
        return prepare(item)

    monkeypatch.setattr(bundle, "_prepare_classification", reject_marked)

    result_set = bundle.predict_batch(items)

    assert batch_calls == [["self-a", "self-b"]]
    assert scalar_calls == []
    assert [result.status for result in result_set.results] == ["ok", "rejected", "ok"]
    assert [result.request_id for result in result_set.results] == [
        item.request_id for item in items
    ]
    assert [
        result_set.results[index].output["decision"]["label_name"]
        for index in (0, 2)
    ] == ["a", "b"]
    np.testing.assert_allclose(
        result_set.results[0].output["embedding"].values,
        [1.0, 0.0],
    )
    assert [
        row["probability"]
        for row in result_set.results[2].output["probabilities"]
    ] == pytest.approx([0.15, 0.85])
    expected = [
        scalar_packet(
            np.asarray([1.0, 0.0]),
            np.asarray([0.75, 0.25]),
            query_uuid="self-a",
            k=3,
        ),
        scalar_packet(
            np.asarray([0.0, 1.0]),
            np.asarray([0.15, 0.85]),
            query_uuid="self-b",
            k=3,
        ),
    ]
    _assert_nested_approximately_equal(result_set.results[0].output["evidence"], expected[0])
    _assert_nested_approximately_equal(result_set.results[2].output["evidence"], expected[1])
    diagnostics = result_set.parameters["batch_diagnostics"]
    assert diagnostics["item_count"] == 3
    assert diagnostics["prepared_item_count"] == 2
    assert diagnostics["scalar_compatibility_fallback_count"] == 0
    assert diagnostics["phase_timings_ms"].keys() == {"prepare", "model", "evidence"}
    assert all(value >= 0 for value in diagnostics["phase_timings_ms"].values())

    scalar_result = bundle.predict(items[0])
    assert scalar_result.status == "ok"
    assert scalar_calls == ["self-a"]


def test_classification_bundle_includes_posthoc_head_without_replacing_neural_output():
    class Model:
        def predict_outputs(self, values, verbose=0):
            batch = len(values)
            return {
                "logits": np.tile([[2.0, 1.0]], (batch, 1)),
                "probabilities": np.tile([[0.8, 0.2]], (batch, 1)),
                "features": np.tile([[1.0, 2.0]], (batch, 1)),
                "fused_embedding": np.tile([[3.0, 4.0]], (batch, 1)),
            }

    class Head:
        classes_ = np.array([0, 1])

        def predict_proba(self, values):
            assert values.tolist() == [[3.0, 4.0]]
            return np.array([[0.1, 0.9]])

    config = {
        "run": {"task": "classification", "model": "test"},
        "data": {"input_shape": [4, 4, 1]},
        "preprocessing": {"resize_mode": "fit_pad", "normalization": "dtype", "rescale": True,
                          "channel_mode": "grayscale", "interpolation": "bilinear"},
    }
    bundle = InferenceBundle(Model(), config, model_reference(), posthoc_head=Head())
    result = bundle.predict(InferenceItem.from_array(np.ones((4, 4), dtype="uint8")))
    assert result.status == "ok"
    assert result.output["decision"]["class_index"] == 0
    assert result.output["posthoc"]["class_index"] == 1


def test_classification_bundle_reconstructs_configured_derived_channels():
    class ShapeRecordingModel:
        def __init__(self):
            self.values = None

        def predict_outputs(self, values, verbose=0):
            self.values = values
            return {
                "logits": np.array([[0.0, 1.0]], dtype="float32"),
                "probabilities": np.array([[0.25, 0.75]], dtype="float32"),
                "features": np.array([[0.0, 1.0]], dtype="float32"),
            }

    config = {
        "run": {"task": "classification", "model": "test"},
        "data": {"input_shape": [4, 4, 3]},
        "model": {"normalize_embeddings": True},
        "preprocessing": {
            "resize_mode": "stretch",
            "normalization": "dtype",
            "rescale": True,
            "channel_mode": "grayscale",
            "interpolation": "bilinear",
            "derived_channels": {
                "gradient_magnitude": True,
                "local_contrast": True,
                "local_contrast_sigma": 1.0,
            },
        },
    }
    model = ShapeRecordingModel()
    bundle = InferenceBundle(model, config, model_reference())
    source = np.zeros((4, 4), dtype="uint8")
    source[:, 2:] = 255

    result = bundle.predict(InferenceItem.from_array(source))

    assert result.status == "ok"
    assert model.values.shape == (1, 4, 4, 3)
    assert model.values[0, ..., 1].max() > 0.0


def test_classification_bundle_returns_logits_probabilities_and_embedding():
    tf = pytest.importorskip("tensorflow")
    from oracle_builder.registry import get_model_builder

    config = {
        "run": {"task": "classification", "model": "simple_cnn"},
        "data": {"input_shape": [8, 8, 1], "num_classes": 2},
        "dataset": {
            "labels": [
                {"label_id": str(uuid.uuid4()), "class_index": 0, "name": "a"},
                {"label_id": str(uuid.uuid4()), "class_index": 1, "name": "b"},
            ]
        },
        "model": {
            "base_filters": 2,
            "dropout": 0.0,
            "embedding_dim": 4,
            "normalize_embeddings": True,
        },
        "preprocessing": {
            "resize_mode": "fit_pad",
            "normalization": "dtype",
            "rescale": True,
            "channel_mode": "auto",
            "interpolation": "bilinear",
        },
    }
    model = get_model_builder("simple_cnn")(config)
    bundle = InferenceBundle(model, config, model_reference())
    item = InferenceItem.from_array(np.full((5, 7), 128, dtype="uint8"))

    result = bundle.predict(item)

    assert result.status == "ok"
    assert result.output["type"] == "classification"
    assert result.output["logits_source"] == "model"
    assert len(result.output["logits"]) == 2
    probabilities = [
        row["probability"] for row in result.output["probabilities"]
    ]
    assert np.isclose(sum(probabilities), 1.0)
    assert result.output["embedding"].values.shape == (4,)
    assert uuid.UUID(result.result_id)
    assert len(result.input_sha256) == 64


def test_segmentation_bundle_returns_logits_and_hashed_array_outputs():
    pytest.importorskip("tensorflow")
    from oracle_builder.registry import get_model_builder

    config = {
        "run": {"task": "segmentation", "model": "unet"},
        "data": {"input_shape": [8, 8, 1], "output_shape": [8, 8, 1]},
        "model": {
            "base_filters": 2,
            "depth": 1,
            "dropout": 0.0,
            "final_activation": "sigmoid",
        },
        "training": {"segmentation_target": "validated_mask"},
        "evaluation": {"segmentation_threshold": 0.5},
        "tiling": {"enabled": False},
    }
    model = get_model_builder("unet")(config)
    bundle = InferenceBundle(model, config, model_reference("segmentation"))

    result = bundle.predict(
        InferenceItem.from_array(np.zeros((8, 8, 1), dtype="float32"))
    )

    assert result.status == "ok"
    assert result.output["logits_source"] == "model"
    assert result.output["logits"].values.shape == (8, 8, 1)
    assert result.output["probability_map"].values.shape == (8, 8, 1)
    assert len(result.output["mask"].sha256) == 64


def test_candidate_delta_bundle_reconstructs_rectangular_roi_without_broadcasting():
    class ConstantDeltaModel:
        def get_layer(self, _name):
            raise ValueError("no logits layer")

        def predict(self, batch, verbose=0):
            return np.full((*batch.shape[:3], 1), 0.8, dtype="float32")

    config = {
        "run": {"task": "segmentation", "model": "unet"},
        "data": {"input_shape": [4, 5, 2], "output_shape": [4, 5, 1]},
        "model": {"final_activation": "sigmoid"},
        "training": {"segmentation_target": "candidate_delta"},
        "evaluation": {"segmentation_threshold": 0.5},
        "tiling": {"enabled": False},
    }
    candidate = np.zeros((4, 5), dtype="uint8")
    candidate[0, 0] = 1
    result = InferenceBundle(
        ConstantDeltaModel(), config, model_reference("segmentation")
    ).predict(InferenceItem.from_array(
        np.zeros((4, 5), dtype="uint8"), candidate_mask=candidate,
    ))

    assert result.status == "ok"
    assert result.output["reconstructed_mask"].values.shape == (4, 5)
    assert result.output["reconstructed_probability_map"].values.shape == (4, 5)
    np.testing.assert_array_equal(result.output["reconstructed_mask"].values, 1 - candidate)
    assert np.isclose(result.output["reconstructed_probability_map"].values[0, 0], 0.2)
    assert np.isclose(result.output["reconstructed_probability_map"].values[0, 1], 0.8)
