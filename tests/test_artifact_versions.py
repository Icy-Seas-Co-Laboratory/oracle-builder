from __future__ import annotations

import json

from oracle_builder import __version__ as builder_version
from oracle_data_contracts.artifacts import run, standard


def _manifest(schema_version: str) -> dict:
    return {
        "artifact_schema": {"name": run.RUN_ARTIFACT_SCHEMA_NAME, "version": schema_version},
        "producer": {"name": "oracle-builder", "version": "0.2.0"},
        "artifact_id": "artifact",
        "run_id": "run",
        "name": "example",
        "status": "complete",
        "dataset": {},
        "model": {},
        "artifact_revision": 9,
        "updated_by": [{"name": "updater"}],
        "upgrade_history": [{"version": "1.0.0"}],
        "lineage": {"source": "original"},
        "standard": {"name": "oracle_model_artifact", "version": "2.0.0"},
    }


def test_runtime_and_contract_versions_are_aligned():
    assert builder_version == "0.3.0"
    assert standard.MODEL_ARTIFACT_SCHEMA_VERSION == "2.1.0"
    assert run.RUN_ARTIFACT_SCHEMA_VERSION == "1.1.0"
    assert run.LEGACY_RUN_ARTIFACT_SCHEMA_VERSION == "1.0.0"


def test_legacy_fingerprint_ignores_additive_upgrade_fields():
    manifest = _manifest(run.LEGACY_RUN_ARTIFACT_SCHEMA_VERSION)
    inventory = []
    baseline = dict(manifest)
    for key in ("artifact_revision", "updated_by", "upgrade_history", "lineage", "standard"):
        baseline.pop(key)
    assert run._fingerprint(manifest, inventory) == run._fingerprint(baseline, inventory)


def test_new_fingerprint_covers_additive_upgrade_fields():
    manifest = _manifest(run.RUN_ARTIFACT_SCHEMA_VERSION)
    changed = json.loads(json.dumps(manifest))
    changed["artifact_revision"] += 1
    assert run._fingerprint(manifest, []) != run._fingerprint(changed, [])


def test_new_fingerprint_covers_capabilities():
    manifest = _manifest(run.RUN_ARTIFACT_SCHEMA_VERSION)
    changed = json.loads(json.dumps(manifest))
    changed["capabilities"] = {"embedding_pca": {"version": "1.0.0"}}
    assert run._fingerprint(manifest, []) != run._fingerprint(changed, [])


def test_supported_model_artifact_standard_versions_include_legacy():
    assert run.SUPPORTED_MODEL_ARTIFACT_STANDARD_VERSIONS == {"2.0.0", "2.1.0"}
