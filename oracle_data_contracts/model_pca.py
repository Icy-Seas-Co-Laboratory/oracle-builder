"""Small, bounded binary transport for sealed model PCA bases.

The format is a standard uncompressed NPZ archive with a UTF-8 JSON manifest
and four named float32 or float64 arrays.  It is intentionally separate from interactive
inference V2: PCA is an immutable control-plane artifact, not a result frame.
"""

from __future__ import annotations

import io
import json
import zipfile
from typing import Any

import numpy as np

MODEL_PCA_NPZ_MEDIA_TYPE = "application/vnd.oracle-builder.embedding-pca.v1+npz"
MODEL_PCA_NPZ_SCHEMA = "oracle_builder.embedding_pca.transport.v1"
MODEL_PCA_NPZ_VERSION = "1.0.0"
MAX_MODEL_PCA_PAYLOAD_BYTES = 16 * 1024 * 1024
MAX_MODEL_PCA_INPUT_DIMENSION = 8192
MODEL_PCA_COMPONENT_COUNT = 32
_ARRAY_NAMES = ("mean", "components", "explained_variance", "explained_variance_ratio")


class ModelPcaTransportError(ValueError):
    """The PCA binary payload is malformed or violates its fixed contract."""


def encode_model_pca_npz(
    metadata: dict[str, Any], *, mean: Any, components: Any,
    explained_variance: Any, explained_variance_ratio: Any,
) -> bytes:
    """Encode a validated PCA basis as an uncompressed, safe NPZ."""
    arrays = _validated_arrays(mean, components, explained_variance, explained_variance_ratio)
    manifest = {
        "schema_name": MODEL_PCA_NPZ_SCHEMA,
        "schema_version": MODEL_PCA_NPZ_VERSION,
        **dict(metadata),
        "arrays": {
            name: {"shape": list(values.shape), "dtype": str(values.dtype)}
            for name, values in zip(_ARRAY_NAMES, arrays, strict=True)
        },
    }
    try:
        manifest_bytes = json.dumps(
            manifest, sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ModelPcaTransportError("PCA metadata must be JSON serializable") from exc
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, values in (("manifest", np.frombuffer(manifest_bytes, dtype=np.uint8)), *zip(_ARRAY_NAMES, arrays, strict=True)):
            with archive.open(f"{name}.npy", "w") as member:
                np.save(member, values, allow_pickle=False)
    payload = buffer.getvalue()
    if len(payload) > MAX_MODEL_PCA_PAYLOAD_BYTES:
        raise ModelPcaTransportError("PCA payload exceeds the bounded read limit")
    return payload


def decode_model_pca_npz(payload: bytes) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Decode a PCA NPZ without object arrays, zip bombs, or shape ambiguity."""
    if not payload or len(payload) > MAX_MODEL_PCA_PAYLOAD_BYTES:
        raise ModelPcaTransportError("PCA payload exceeds the bounded read limit")
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            entries = archive.infolist()
            names = [entry.filename for entry in entries]
            expected = {f"{name}.npy" for name in ("manifest", *_ARRAY_NAMES)}
            if set(names) != expected or len(names) != len(expected):
                raise ModelPcaTransportError("PCA archive members do not match the fixed contract")
            if any("/" in name or "\\" in name for name in names):
                raise ModelPcaTransportError("PCA archive member names are invalid")
            if any(entry.file_size < 0 or entry.file_size > MAX_MODEL_PCA_PAYLOAD_BYTES for entry in entries) or sum(entry.file_size for entry in entries) > MAX_MODEL_PCA_PAYLOAD_BYTES:
                raise ModelPcaTransportError("PCA archive expands beyond the bounded read limit")
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            manifest_array = np.asarray(archive["manifest"])
            if manifest_array.dtype != np.dtype("uint8") or manifest_array.ndim != 1:
                raise ModelPcaTransportError("PCA manifest must be a one-dimensional uint8 array")
            raw_manifest = manifest_array.tobytes()
            manifest = json.loads(raw_manifest.decode("utf-8"))
            if not isinstance(manifest, dict) or manifest.get("schema_name") != MODEL_PCA_NPZ_SCHEMA or manifest.get("schema_version") != MODEL_PCA_NPZ_VERSION:
                raise ModelPcaTransportError("Unsupported PCA transport schema")
            arrays = {name: np.asarray(archive[name]) for name in _ARRAY_NAMES}
    except ModelPcaTransportError:
        raise
    except (OSError, ValueError, KeyError, UnicodeDecodeError, json.JSONDecodeError, zipfile.BadZipFile) as exc:
        raise ModelPcaTransportError("PCA payload is not a valid safe NPZ archive") from exc
    if any(value.dtype not in {np.dtype("float32"), np.dtype("float64")} for value in arrays.values()):
        raise ModelPcaTransportError("PCA arrays must use float32 or float64 precision")
    values = _validated_arrays(*(arrays[name] for name in _ARRAY_NAMES))
    descriptions = manifest.get("arrays")
    if not isinstance(descriptions, dict) or any(
        descriptions.get(name) != {"shape": list(value.shape), "dtype": str(value.dtype)}
        for name, value in zip(_ARRAY_NAMES, values, strict=True)
    ):
        raise ModelPcaTransportError("PCA manifest does not match its arrays")
    return manifest, dict(zip(_ARRAY_NAMES, values, strict=True))


def _validated_arrays(mean: Any, components: Any, variance: Any, ratio: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    values = tuple(np.asarray(value) for value in (mean, components, variance, ratio))
    mean_array, components_array, variance_array, ratio_array = values
    if (
        any(value.dtype not in {np.dtype("float32"), np.dtype("float64")} for value in values)
        or
        mean_array.ndim != 1
        or not MODEL_PCA_COMPONENT_COUNT <= mean_array.size <= MAX_MODEL_PCA_INPUT_DIMENSION
        or components_array.shape != (MODEL_PCA_COMPONENT_COUNT, mean_array.size)
        or variance_array.shape != (MODEL_PCA_COMPONENT_COUNT,)
        or ratio_array.shape != (MODEL_PCA_COMPONENT_COUNT,)
        or not all(np.isfinite(value).all() for value in values)
    ):
        raise ModelPcaTransportError("PCA arrays have invalid dimensions or values")
    return values

