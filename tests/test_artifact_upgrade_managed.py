from __future__ import annotations

import hashlib
import io
import json
import uuid
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from oracle_builder import __version__
from oracle_builder.artifacts import (
    create_run_artifact, read_run_manifest, seal_run_artifact,
    update_run_artifact, validate_run_artifact,
)
from oracle_builder.orchestration.api import create_app
from oracle_builder.orchestration.artifact_upgrades import validate_upgrade_output
from oracle_builder.orchestration.service import Orchestrator
from oracle_builder.worker.pull import PullProtocolError, TrainingExecutor


def _source(tmp_path: Path):
    source_config = tmp_path / "source.toml"
    source_config.write_text('[run]\ntask="segmentation"\nmodel="tiny"\n')
    source = tmp_path / "source"
    config = {
        "run": {"task": "segmentation", "model": "tiny", "run_id": str(uuid.uuid4())},
        "data": {"input_shape": [8, 8, 1]}, "model": {},
    }
    create_run_artifact(source, run_id=config["run"]["run_id"], name="source", config=config,
                        source_config=source_config, artifact_type="model_product")
    for path, value in {
        "provenance/environment.json": "{}", "provenance/requirements.txt": "oracle-builder==0.2.0\n",
        "model/model_manifest.json": json.dumps({"schema_name": "oracle_builder_inference_bundle", "schema_version": "1.0.0", "task": "segmentation"}),
        "model/load_test_report.json": "{}", "model/final.keras": "immutable trained weights",
        "metrics/scientific-evaluation.json": '{"accuracy": 0.5}',
    }.items():
        (source / path).write_text(value)
    update_run_artifact(source, status="complete")
    manifest = read_run_manifest(source)
    manifest["artifact_schema"]["version"] = "1.0.0"
    manifest["standard"]["version"] = "2.0.0"
    manifest["producer"]["version"] = "0.2.0"
    (source / "artifact.json").write_text(json.dumps(manifest))
    sealed = seal_run_artifact(source)
    orchestrator = Orchestrator(tmp_path / "control.sqlite", workspace_root=tmp_path)
    orchestrator.scan(source)
    pool = orchestrator.create_worker_pool(name="Upgrades", allowed_actions=["train"])
    return orchestrator, source, sealed, pool


def _archive(root: Path) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for path in root.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(root).as_posix())
    return buffer.getvalue()


@pytest.mark.parametrize("recover_indexing", [False, True])
def test_managed_upgrade_leases_executes_publishes_and_replaces_catalog_revision(tmp_path, monkeypatch, recover_indexing):
    orchestrator, source, manifest, pool = _source(tmp_path)
    original = {path.relative_to(source).as_posix(): path.read_bytes() for path in source.rglob("*") if path.is_file()}
    created = orchestrator.create_artifact_upgrade(manifest["artifact_id"], worker_pool_id=pool["pool_id"])
    with pytest.raises(ValueError, match="already queued or running"):
        orchestrator.create_artifact_upgrade(manifest["artifact_id"], worker_pool_id=pool["pool_id"])
    job = orchestrator.job(created["job_id"])
    assert job["work_unit"]["configuration"] is None
    assert job["work_unit"]["parameters"]["artifact_upgrade"]["target_version"] == __version__
    worker = orchestrator.register_worker(
        pool_id=pool["pool_id"], name="upgrader", registration_token=pool["registration_token"],
        capabilities={"actions": ["train"], "artifact_upgrade_versions": [__version__]},
    )
    lease = orchestrator.acquire_next_worker_lease(worker_id=worker["worker_id"], worker_token=worker["worker_token"])
    assert lease and lease["job_id"] == created["job_id"]
    credentials = {"lease_id": lease["lease_id"], "worker_id": worker["worker_id"],
                   "worker_token": worker["worker_token"], "lease_token": lease["lease_token"]}
    orchestrator.acknowledge_worker_lease(**credentials)
    staging = tmp_path / "worker-output"
    staging.mkdir()
    TrainingExecutor().execute(work_unit=job["work_unit"], inputs={"model": source}, configuration=None,
                               staging=staging, emit_event=lambda *args: None)
    assert validate_run_artifact(staging)["valid"]
    orchestrator.upload_worker_lease_output_archive(**credentials, archive=_archive(staging))
    if recover_indexing:
        scan = orchestrator.scan
        monkeypatch.setattr(orchestrator, "scan", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("interrupted before catalog update")))
        with pytest.raises(RuntimeError, match="interrupted before catalog update"):
            orchestrator.complete_worker_lease(**credentials, success=True)
        pending = orchestrator.artifact_upgrade_job(created["job_id"])
        assert pending["status"] == "indexing"
        assert pending["output_artifact_id"] is None
        monkeypatch.setattr(orchestrator, "scan", scan)
        orchestrator.reconcile_worker_publications()
    else:
        orchestrator.complete_worker_lease(**credentials, success=True)
    completed = orchestrator.artifact_upgrade_job(created["job_id"])
    assert completed["status"] == "indexed"
    assert completed["output_artifact_id"] == manifest["artifact_id"]
    output = orchestrator.artifact(completed["output_artifact_id"])
    assert output and output["manifest"]["artifact_revision"] == 2
    assert output["manifest"]["run_id"] == manifest["run_id"]
    assert original == {path.relative_to(source).as_posix(): path.read_bytes() for path in source.rglob("*") if path.is_file()}
    assert len(orchestrator.artifacts()) == 1
    orchestrator.scan(source)  # A retained older revision must never replace the current catalog pointer.
    assert orchestrator.artifact(manifest["artifact_id"])["manifest"]["artifact_revision"] == 2
    with pytest.raises(ValueError, match="already has the latest"):
        orchestrator.create_artifact_upgrade(output["artifact_id"], worker_pool_id=pool["pool_id"])


def test_older_workers_cannot_lease_upgrade_jobs(tmp_path):
    orchestrator, _, manifest, pool = _source(tmp_path)
    orchestrator.create_artifact_upgrade(manifest["artifact_id"], worker_pool_id=pool["pool_id"])
    worker = orchestrator.register_worker(pool_id=pool["pool_id"], name="old", registration_token=pool["registration_token"],
                                          capabilities={"actions": ["train"]})
    assert orchestrator.acquire_next_worker_lease(worker_id=worker["worker_id"], worker_token=worker["worker_token"]) is None


def test_upgrade_api_requires_operator_and_returns_durable_status(tmp_path):
    orchestrator, _, manifest, pool = _source(tmp_path)
    token = "upgrade-test-operator"
    app = create_app(orchestrator, role_tokens={"operator": hashlib.sha256(token.encode()).hexdigest()})
    endpoint = f"/v1/artifacts/{manifest['artifact_id']}/upgrade"
    with TestClient(app) as client:
        assert client.get(endpoint + "-info").json()["latest_builder_version"] == __version__
        assert client.post(endpoint, json={"worker_pool_id": pool["pool_id"]}).status_code in {401, 403}
        headers = {"Authorization": f"Bearer {token}"}
        assert client.post(endpoint, json={"worker_pool_id": pool["pool_id"], "output": "/arbitrary"}, headers=headers).status_code == 422
        queued = client.post(endpoint, json={"worker_pool_id": pool["pool_id"]}, headers=headers)
        assert queued.status_code == 202, queued.text
        identifier = queued.json()["job_id"]
        status = client.get(f"/v1/artifact-upgrades/{identifier}")
        assert status.json()["source_artifact_id"] == manifest["artifact_id"]
        assert status.json()["status"] == "queued"


@pytest.mark.parametrize("substitution", ["model/final.keras", "metrics/scientific-evaluation.json"])
def test_upgrade_worker_rejects_wrong_target_and_weight_substitution(tmp_path, substitution):
    orchestrator, source, manifest, pool = _source(tmp_path)
    created = orchestrator.create_artifact_upgrade(manifest["artifact_id"], worker_pool_id=pool["pool_id"])
    unit = orchestrator.job(created["job_id"])["work_unit"]
    staging = tmp_path / "staging"
    staging.mkdir()
    bad_unit = json.loads(json.dumps(unit))
    bad_unit["parameters"]["artifact_upgrade"]["target_version"] = "999.0.0"
    with pytest.raises(PullProtocolError, match="pinned upgrade target"):
        TrainingExecutor().execute(work_unit=bad_unit, inputs={"model": source}, configuration=None,
                                   staging=staging, emit_event=lambda *args: None)
    TrainingExecutor().execute(work_unit=unit, inputs={"model": source}, configuration=None,
                               staging=staging, emit_event=lambda *args: None)
    (staging / substitution).write_bytes(b"substituted scientific asset")
    seal_run_artifact(staging)
    with pytest.raises(ValueError, match="weight assets"):
        validate_upgrade_output(orchestrator, staging, unit)


def test_managed_pca_upgrade_checks_exact_training_membership(tmp_path):
    import shutil
    from tests.test_artifact_upgrade import _classifier_artifact

    source, database, _ = _classifier_artifact(tmp_path)
    manifest = read_run_manifest(source)
    orchestrator = Orchestrator(tmp_path / "pca-control.sqlite", workspace_root=tmp_path)
    orchestrator.scan(source)
    dataset = orchestrator.ingest_dataset(database)
    pool = orchestrator.create_worker_pool(name="PCA upgrade", allowed_actions=["train"])
    created = orchestrator.create_artifact_upgrade(manifest["artifact_id"], worker_pool_id=pool["pool_id"],
                                                   dataset_id=dataset["dataset_id"])
    unit = orchestrator.job(created["job_id"])["work_unit"]
    materialized = tmp_path / "materialized-dataset"
    materialized.mkdir()
    shutil.copy2(database, materialized / "payload")
    staging = tmp_path / "pca-output"
    staging.mkdir()
    TrainingExecutor().execute(work_unit=unit, inputs={"model": source, "input": materialized},
                               configuration=None, staging=staging, emit_event=lambda *args: None)
    validate_upgrade_output(orchestrator, staging, unit)
    metadata_path = staging / "model/embedding_pca.json"
    metadata = json.loads(metadata_path.read_text())
    assert metadata["sample_count"] == 4
    # A worker cannot avoid fitting a large training set by claiming that
    # fewer than two examples existed and the capability was unavailable.
    metadata.update(status="unavailable", sample_count=1, path=None, component_count=0)
    metadata_path.write_text(json.dumps(metadata))
    (staging / "model/embedding_pca.npz").unlink()
    seal_run_artifact(staging)
    with pytest.raises(ValueError, match="training membership"):
        validate_upgrade_output(orchestrator, staging, unit)
