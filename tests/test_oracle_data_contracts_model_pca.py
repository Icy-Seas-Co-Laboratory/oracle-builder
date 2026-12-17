from __future__ import annotations

import io
import zipfile

import numpy as np
import pytest

from oracle_data_contracts.model_pca import (
    MODEL_PCA_NPZ_MEDIA_TYPE,
    MODEL_PCA_NPZ_SCHEMA,
    MODEL_PCA_NPZ_VERSION,
    ModelPcaTransportError,
    decode_model_pca_npz,
    encode_model_pca_npz,
)


def _arrays(dimensions: int = 64):
    return {
        "mean": np.arange(dimensions, dtype=np.float32),
        "components": np.eye(dimensions, dtype=np.float32)[:32],
        "explained_variance": np.ones(32, dtype=np.float32),
        "explained_variance_ratio": np.full(32, 1 / 32, dtype=np.float32),
    }


def test_pca_transport_round_trip_is_float32_and_self_describing():
    arrays = _arrays()
    payload = encode_model_pca_npz(
        {"artifact_id": "artifact", "artifact_fingerprint_sha256": "a" * 64}, **arrays,
    )
    manifest, decoded = decode_model_pca_npz(payload)
    assert MODEL_PCA_NPZ_MEDIA_TYPE.endswith("+npz")
    assert manifest["schema_name"] == MODEL_PCA_NPZ_SCHEMA
    assert manifest["schema_version"] == MODEL_PCA_NPZ_VERSION
    assert manifest["artifact_id"] == "artifact"
    assert all(value.dtype == np.float32 for value in decoded.values())
    for name, expected in arrays.items():
        np.testing.assert_array_equal(decoded[name], expected)


def test_pca_transport_preserves_float64_coefficients_without_rounding():
    arrays = {name: value.astype(np.float64) + 1e-13 for name, value in _arrays().items()}
    payload = encode_model_pca_npz({}, **arrays)
    manifest, decoded = decode_model_pca_npz(payload)
    assert manifest["arrays"]["components"]["dtype"] == "float64"
    for name, expected in arrays.items():
        assert decoded[name].dtype == np.float64
        np.testing.assert_array_equal(decoded[name], expected)


def test_pca_transport_rejects_extra_or_object_archive_members():
    arrays = _arrays()
    payload = encode_model_pca_npz({}, **arrays)
    with zipfile.ZipFile(io.BytesIO(payload)) as source:
        rewritten = io.BytesIO()
        with zipfile.ZipFile(rewritten, "w") as target:
            for entry in source.infolist():
                target.writestr(entry, source.read(entry.filename))
            target.writestr("unexpected.npy", b"not-an-array")
    with pytest.raises(ModelPcaTransportError, match="members"):
        decode_model_pca_npz(rewritten.getvalue())


def test_pca_transport_requires_exact_fixed_dimensions():
    arrays = _arrays()
    arrays["components"] = arrays["components"][:-1]
    with pytest.raises(ModelPcaTransportError, match="dimensions"):
        encode_model_pca_npz({}, **arrays)


def test_pca_transport_decoder_rejects_nonfloating_array_dtypes():
    arrays = _arrays()
    payload = encode_model_pca_npz({}, **arrays)
    with zipfile.ZipFile(io.BytesIO(payload)) as source:
        rewritten = io.BytesIO()
        with zipfile.ZipFile(rewritten, "w") as target:
            for entry in source.infolist():
                name = entry.filename
                if name == "mean.npy":
                    value = np.load(io.BytesIO(source.read(name)), allow_pickle=False).astype(np.int32)
                    buffer = io.BytesIO()
                    np.save(buffer, value, allow_pickle=False)
                    target.writestr(name, buffer.getvalue())
                else:
                    target.writestr(entry, source.read(name))
    with pytest.raises(ModelPcaTransportError, match="float32 or float64"):
        decode_model_pca_npz(rewritten.getvalue())
