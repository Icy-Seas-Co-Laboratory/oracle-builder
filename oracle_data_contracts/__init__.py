"""Dependency-light, versioned Oracle data and artifact contracts."""

from oracle_data_contracts.datasets import SCHEMA_NAME, SCHEMA_VERSION
from oracle_data_contracts.artifacts import ArtifactRef
from oracle_data_contracts.work_units import WORK_UNIT_SCHEMA_NAME, WORK_UNIT_SCHEMA_VERSION, WorkUnit, WorkUnitError
from oracle_data_contracts.inference_v2 import (
    ArrayPayload, InferenceItem, SourceReference, V2InferenceRequest,
    V2InferenceTransportError, V2ResponseOptions,
    decode_v2_inference_request, decode_v2_inference_result_set,
    encode_v2_inference_request,
)
from oracle_data_contracts.model_pca import (
    MODEL_PCA_NPZ_MEDIA_TYPE, MODEL_PCA_NPZ_SCHEMA, MODEL_PCA_NPZ_VERSION,
    ModelPcaTransportError, decode_model_pca_npz, encode_model_pca_npz,
)

__all__ = [
    "SCHEMA_NAME", "SCHEMA_VERSION", "ArtifactRef", "WORK_UNIT_SCHEMA_NAME",
    "WORK_UNIT_SCHEMA_VERSION", "WorkUnit", "WorkUnitError",
    "ArrayPayload", "InferenceItem", "SourceReference", "V2InferenceRequest",
    "V2InferenceTransportError", "V2ResponseOptions",
    "decode_v2_inference_request", "decode_v2_inference_result_set",
    "encode_v2_inference_request",
    "MODEL_PCA_NPZ_MEDIA_TYPE", "MODEL_PCA_NPZ_SCHEMA", "MODEL_PCA_NPZ_VERSION",
    "ModelPcaTransportError", "decode_model_pca_npz", "encode_model_pca_npz",
]
