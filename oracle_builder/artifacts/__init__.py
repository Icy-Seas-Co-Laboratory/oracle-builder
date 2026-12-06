"""Versioned, portable Oracle Builder model-run artifacts."""

from oracle_data_contracts.artifacts.layout import RunLayout
from oracle_data_contracts.artifacts.run import (
    RUN_ARTIFACT_SCHEMA_NAME,
    RUN_ARTIFACT_SCHEMA_VERSION,
    ARTIFACT_TYPES,
    create_run_artifact,
    migrate_legacy_run,
    pack_run_artifact,
    read_run_config,
    read_run_runtime,
    read_run_manifest,
    reopen_run_artifact,
    seal_run_artifact,
    unpack_run_artifact,
    update_run_artifact,
    validate_run_artifact,
    write_run_config,
)
from oracle_data_contracts.artifacts.splits import (
    SPLIT_MANIFEST_SCHEMA_NAME,
    SPLIT_MANIFEST_SCHEMA_VERSION,
    attach_split_manifest,
    create_split_manifest,
    create_unavailable_split_manifest,
    read_split_manifest,
    split_assignments,
    split_manifest_matches_dataset,
)
from oracle_data_contracts.artifacts.standard import (
    MODEL_ARTIFACT_PROFILES,
    MODEL_ARTIFACT_SCHEMA_NAME,
    MODEL_ARTIFACT_SCHEMA_VERSION,
    profile_for_artifact_type,
    standard_descriptor,
    write_model_contract,
)


def publish_deployment_asset(*args, **kwargs):
    """Lazily publish a lean deployment asset from a sealed training record."""
    from oracle_builder.artifacts.deployment import publish_deployment_asset as publish

    return publish(*args, **kwargs)


def upgrade_model_artifact(*args, **kwargs):
    """Create an upgraded artifact without modifying the source artifact."""
    from oracle_builder.artifacts.upgrade import upgrade_model_artifact as upgrade

    return upgrade(*args, **kwargs)

__all__ = [
    "RUN_ARTIFACT_SCHEMA_NAME",
    "RUN_ARTIFACT_SCHEMA_VERSION",
    "ARTIFACT_TYPES",
    "RunLayout",
    "SPLIT_MANIFEST_SCHEMA_NAME",
    "SPLIT_MANIFEST_SCHEMA_VERSION",
    "attach_split_manifest",
    "create_run_artifact",
    "create_split_manifest",
    "create_unavailable_split_manifest",
    "migrate_legacy_run",
    "pack_run_artifact",
    "read_run_config",
    "read_run_runtime",
    "read_run_manifest",
    "read_split_manifest",
    "reopen_run_artifact",
    "seal_run_artifact",
    "split_assignments",
    "split_manifest_matches_dataset",
    "unpack_run_artifact",
    "update_run_artifact",
    "validate_run_artifact",
    "write_run_config",
    "MODEL_ARTIFACT_PROFILES",
    "MODEL_ARTIFACT_SCHEMA_NAME",
    "MODEL_ARTIFACT_SCHEMA_VERSION",
    "profile_for_artifact_type",
    "standard_descriptor",
    "write_model_contract",
    "publish_deployment_asset",
    "upgrade_model_artifact",
]
