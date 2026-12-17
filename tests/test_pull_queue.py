from __future__ import annotations

import io
import hashlib
import json
import sqlite3
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from fastapi.testclient import TestClient

from oracle_builder.data.sqlite_dataset import create_synthetic_classification
from oracle_builder.orchestration.api import create_app
from oracle_builder.orchestration.service import Orchestrator
from oracle_data_contracts.artifacts import ArtifactRef


@pytest.fixture
def queue_setup(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    dataset_path = workspace / "frozen.sqlite"
    create_synthetic_classification(dataset_path, n=9, shape=(16, 16, 1), classes=3)
    with sqlite3.connect(dataset_path) as db:
        db.execute("UPDATE dataset SET lifecycle='frozen'")
    orch = Orchestrator(tmp_path / "control.sqlite", workspace_root=workspace, artifact_root=tmp_path / "artifacts")
    dataset = orch.ingest_dataset(dataset_path)
    definition = orch.create_model_definition(name="portable-resnet", template_id="resnet18")
    pool = orch.create_worker_pool(name="train-pool", allowed_actions=["train"])
    worker = orch.register_worker(pool_id=pool["pool_id"], name="Verifier", registration_token=pool["registration_token"],
                                  capabilities={"actions": ["train"], "training_verification_v1": True, "work_unit_v2": True, "training_segments_v1": True, "worker_control_v1": True})

    def queue(**kwargs):
        return orch.queue_model_definition_for_pool(
            definition["definition_id"], name="portable run", dataset_id=dataset["dataset_id"],
            worker_pool_id=pool["pool_id"], resources={"gpu_count": 0}, epochs=1, **kwargs)
    return orch, pool, worker, queue


def finish_verification(orch, worker, *, batch_size=4, success=True, report_overrides=None, batch_memory=None):
    lease = orch.acquire_next_worker_lease(worker_id=worker["worker_id"], worker_token=worker["worker_token"])
    assert lease and lease["work_unit"]["parameters"]["queue_execution"]["phase"] == "verify"
    credentials = {key: lease[key] for key in ("lease_id", "lease_token")}
    credentials.update(worker_id=worker["worker_id"], worker_token=worker["worker_token"])
    orch.acknowledge_worker_lease(**credentials)
    if batch_memory:
        orch.append_worker_lease_event(
            **credentials, event_id=str(uuid.uuid4()), event_type="batch_size_resolved",
            message="Measured training-batch VRAM", data={"batch_memory_observations": batch_memory},
        )
    if success:
        execution = lease["work_unit"]["parameters"]["queue_execution"]
        report = {"ready": True, "batch_size": batch_size, "work_unit_id": lease["job_id"],
                  "checks": ["configuration_resolution", "dataset_loading", "model_forward_backward"]}
        if execution.get("required_execution_contract_version") == 2:
            report.update({"execution_contract_version": 2, "unit_epochs": 1, "unit_steps": 0})
        if report_overrides:
            report.update(report_overrides)
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w") as bundle:
            if execution.get("required_execution_contract_version") == 2:
                import tempfile
                from pathlib import Path
                from oracle_builder.config import resolve_config
                from oracle_data_contracts.artifacts.splits import create_split_manifest
                with tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary)
                    unit = lease['work_unit']
                    config_path = orch.artifact_store.resolve(ArtifactRef.from_dict(unit['configuration'])) / 'payload'
                    dataset_path = orch.artifact_store.resolve(ArtifactRef.from_dict(unit['inputs']['input'])) / 'payload'
                    config = resolve_config(config_path, dataset_path, root)
                    manifest = create_split_manifest(root, dataset_path, config)
                    report['split_manifest'] = {key:value for key,value in manifest.items() if key != 'assignments'}
                    bundle.writestr('protocol/splits.json', (root/'protocol/splits.json').read_bytes())
            bundle.writestr("verification.json", json.dumps(report))
        orch.upload_worker_lease_output_archive(**credentials, archive=output.getvalue())
    orch.complete_worker_lease(**credentials, success=success, message="Passed" if success else "Model preflight failed")
    return lease


def test_v2_queue_rejects_legacy_verification_report(queue_setup):
    orch, _pool, worker, queue = queue_setup
    queued = queue(batch_size=4)
    orch.verify_queued_runs_for_pool(queued_run_ids=[queued["queued_run_id"]])
    with pytest.raises(ValueError, match="required execution contract V2"):
        finish_verification(orch, worker, report_overrides={"execution_contract_version": 1})
    assert orch.queued_run(queued["queued_run_id"])["status"] == "verifying"


def test_pretraining_selection_is_pinned_into_verification_and_training_units(queue_setup, monkeypatch):
    orch, pool, worker, queue = queue_setup
    baseline = queue(batch_size=4)
    dataset_ref = orch.specification(baseline["specification_id"])["parameters"]["artifact_inputs"]["input"]
    monkeypatch.setattr(orch, "pretraining_initialization", lambda identifier: {"artifact_ref": dataset_ref} if identifier == "source-id" else None)
    definition = orch.create_model_definition(
        name="ssl target", template_id="resnet18", config={"self_supervised": {"enabled": True}},
    )
    queued = orch.queue_model_definition_for_pool(
        definition["definition_id"], name="reuse", dataset_id=baseline["dataset_id"],
        worker_pool_id=pool["pool_id"], epochs=2, batch_size=4,
        initialization={"mode": "pretraining", "source_artifact_id": "source-id"},
    )
    orch.verify_queued_runs_for_pool(queued_run_ids=[queued["queued_run_id"]])
    lease = finish_verification(orch, worker, report_overrides={"self_supervised_whole_phase": True})
    assert lease["work_unit"]["inputs"]["pretraining_source"] == dataset_ref
    assert lease["work_unit"]["parameters"]["initialization"]["source_artifact_id"] == "source-id"
    started = orch.authorize_queued_runs_for_pool(queued_run_ids=[queued["queued_run_id"]], worker_pool_id=pool["pool_id"])
    unit = started["dispatched"][0]["work_unit"]
    assert unit["phase"] == "initialize"
    assert unit["inputs"]["pretraining_source"] == dataset_ref
    assert unit["parameters"]["initialization"]["source_artifact_id"] == "source-id"
    with pytest.raises(ValueError, match="not found"):
        orch.queue_model_definition_for_pool(
            definition["definition_id"], name="missing", dataset_id=baseline["dataset_id"],
            worker_pool_id=pool["pool_id"], epochs=2, batch_size=4,
            initialization={"mode": "pretraining", "source_artifact_id": "missing"},
        )


def test_pretraining_source_rejects_stratification_before_queueing(queue_setup, monkeypatch):
    orch, pool, _worker, queue = queue_setup
    baseline = queue(batch_size=4)
    monkeypatch.setattr(orch, "_definition_queue_config", lambda *_args: {
        "run": {"task": "classification"}, "self_supervised": {"enabled": True},
        "classification": {"stratification": {"enabled": True}}, "training": {}, "data": {},
    })
    with pytest.raises(ValueError, match="stratified"):
        orch.queue_model_definition_for_pool(
            baseline["definition_id"], name="stratified", dataset_id=baseline["dataset_id"],
            worker_pool_id=pool["pool_id"], epochs=2, batch_size=4,
            initialization={"mode": "pretraining", "source_artifact_id": "source"},
        )


def test_queue_verify_then_explicit_start(queue_setup):
    orch, pool, worker, queue = queue_setup
    queued = queue(batch_size=4)
    assert queued["status"] == "pending_verification"
    assert not queued["start_authorized"]
    assert orch.jobs() == []
    spec = orch.specification(queued["specification_id"])
    assert spec["parameters"]["run_name"] == "portable run"
    assert str(orch.workspace_root) not in str(spec["parameters"])
    assert orch.artifact_store.resolve(ArtifactRef.from_dict(spec["parameters"]["artifact_inputs"]["input"])).joinpath("payload").is_file()
    with pytest.raises(ValueError, match="verified"):
        orch.authorize_queued_runs_for_pool(queued_run_ids=[queued["queued_run_id"]], worker_pool_id=pool["pool_id"])
    with pytest.raises(ValueError, match="Verify"):
        orch.enqueue_specification_for_pool(queued["specification_id"], pool["pool_id"])
    orch.verify_queued_runs_for_pool(queued_run_ids=[queued["queued_run_id"]])
    assert orch.queued_run(queued["queued_run_id"])["status"] == "verifying"
    finish_verification(orch, worker)
    verified = orch.queued_run(queued["queued_run_id"])
    assert verified["status"] == "ready" and verified["preflight_status"] == "valid"
    assert verified["batch_size"] == 4
    assert not verified["start_authorized"]
    assert len(orch.jobs()) == 1
    assert orch.acquire_next_worker_lease(worker_id=worker["worker_id"], worker_token=worker["worker_token"]) is None
    orch.rename_queued_run(queued["queued_run_id"], "renamed before training")
    started = orch.authorize_queued_runs_for_pool(queued_run_ids=[queued["queued_run_id"]], worker_pool_id=pool["pool_id"])
    assert len(started["dispatched"]) == 1
    unit = started["dispatched"][0]["work_unit"]
    assert unit["parameters"]["run_name"] == "renamed before training"
    assert unit["parameters"]["queue_execution"]["mode"] == "verified"
    assert unit["parameters"]["queue_execution"]["batch_size"] == 4
    assert str(orch.workspace_root) not in str(unit)


def test_ssl_verification_schedules_a_whole_initialization_phase(queue_setup):
    """SSL gets one durable boundary before ordinary supervised segments."""
    orch, pool, worker, _queue = queue_setup
    definition = orch.create_model_definition(
        name="portable-resnet-with-ssl", template_id="resnet18",
        config={"self_supervised": {"enabled": True}},
    )
    dataset = next(item for item in orch.datasets() if item["lifecycle"] == "frozen")
    queued = orch.queue_model_definition_for_pool(
        definition["definition_id"], name="ssl portable run", dataset_id=dataset["dataset_id"],
        worker_pool_id=pool["pool_id"], resources={"gpu_count": 0}, epochs=2, batch_size=4,
    )
    orch.verify_queued_runs_for_pool(queued_run_ids=[queued["queued_run_id"]])
    finish_verification(orch, worker, report_overrides={"self_supervised_whole_phase": True})
    orch.authorize_queued_runs_for_pool(queued_run_ids=[queued["queued_run_id"]], worker_pool_id=pool["pool_id"])

    lease = orch.acquire_next_worker_lease(worker_id=worker["worker_id"], worker_token=worker["worker_token"])
    assert lease is not None
    unit = lease["work_unit"]
    assert unit["phase"] == "initialize"
    assert unit["parameters"]["execution_segment"] == {"phase": "initialize", "total_epochs": 2, "supervised_epochs": 2}
    assert unit["output_contract"]["kind"] == "training_checkpoint"


def test_legacy_verified_training_publishes_and_indexes_real_manifest(queue_setup, tmp_path):
    import uuid
    from oracle_builder.artifacts import create_run_artifact, update_run_artifact, seal_run_artifact

    orch, pool, worker, queue = queue_setup
    queued = queue(batch_size=4)
    orch.verify_queued_runs_for_pool(queued_run_ids=[queued["queued_run_id"]])
    # Retained legacy work units do not require the V2 segment contract.  A
    # migration fixture is used here because new intake always emits V2.
    with orch._connection() as db:
        row = db.execute("SELECT job_id,work_unit_json FROM jobs WHERE queued_run_id=?", (queued["queued_run_id"],)).fetchone()
        unit = json.loads(row["work_unit_json"])
        unit["parameters"]["queue_execution"].pop("required_execution_contract_version", None)
        payload = json.dumps(unit, sort_keys=True, separators=(",", ":"))
        db.execute("UPDATE jobs SET work_unit_json=?,work_unit_sha256=? WHERE job_id=?",
                   (payload, hashlib.sha256(payload.encode()).hexdigest(), row["job_id"]))
    finish_verification(orch, worker)
    orch.authorize_queued_runs_for_pool(queued_run_ids=[queued["queued_run_id"]], worker_pool_id=pool["pool_id"])
    lease = orch.acquire_next_worker_lease(worker_id=worker["worker_id"], worker_token=worker["worker_token"])
    credentials = {key: lease[key] for key in ("lease_id", "lease_token")}
    credentials.update(worker_id=worker["worker_id"], worker_token=worker["worker_token"])
    orch.acknowledge_worker_lease(**credentials)
    run = tmp_path / "real-manifest"
    source = tmp_path / "source.toml"
    source.write_text('[run]\ntask = "classification"\nmodel = "simple_cnn"\n')
    create_run_artifact(run, run_id=str(uuid.uuid4()), name="run", source_config=source, config={
        "run": {"task": "classification", "model": "simple_cnn"},
        "data": {"input_shape": [16, 16, 1], "num_classes": 3},
        "dataset": {"dataset_id": str(uuid.uuid4()), "lifecycle": "frozen"},
    })
    # A real interrupted artifact exercises the publication contract without
    # requiring TensorFlow or fabricated model bytes in this regression.
    update_run_artifact(run, status="interrupted")
    seal_run_artifact(run)
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as bundle:
        for path in run.rglob("*"):
            if path.is_file():
                bundle.write(path, path.relative_to(run))
    orch.upload_worker_lease_output_archive(**credentials, archive=output.getvalue())
    completion = orch.complete_worker_lease(**credentials, success=True)
    assert completion["output_ref"]["kind"] == "model_run"
    assert orch.queued_run(queued["queued_run_id"])["status"] == "indexed"
    artifact_id = completion["output_ref"]["artifact_id"]
    assert orch.artifact(artifact_id)["name"] == "portable run"
    assert orch.artifact(artifact_id)["manifest"]["name"] == "run"
    orch.scan(orch.artifact(artifact_id)["path"])
    assert orch.artifact(artifact_id)["name"] == "portable run"
    # Existing installations may already have indexed the old 'run' label.
    from oracle_builder.orchestration.database import _initialize_schema
    with orch._connection() as db:
        db.execute("DELETE FROM artifact_name_overrides WHERE artifact_id=?", (artifact_id,))
        db.execute("UPDATE artifacts SET name='run' WHERE artifact_id=?", (artifact_id,))
        _initialize_schema(db)
    assert orch.artifact(artifact_id)["name"] == "portable run"
    with TestClient(create_app(orch)) as client:
        renamed_run = client.patch(f"/v1/queued-runs/{queued['queued_run_id']}", json={"name": "New display name"})
        assert renamed_run.status_code == 200, renamed_run.text
        assert orch.artifact(artifact_id)["name"] == "New display name"
        renamed_model = client.patch(f"/v1/artifacts/{artifact_id}", json={"name": "Final display name"})
        assert renamed_model.status_code == 200, renamed_model.text
        assert orch.queued_run(queued["queued_run_id"])["name"] == "Final display name"
    assert orch.artifact(artifact_id)["manifest"]["name"] == "run"


def test_auto_batch_is_resolved_before_start_and_pinned_to_verifying_worker(queue_setup):
    orch, pool, worker, queue = queue_setup
    queued = queue(batch_size_mode="auto", maximum_batch_size=64)
    orch.verify_queued_runs_for_pool(queued_run_ids=[queued["queued_run_id"]], start_after_verification=True)
    finish_verification(orch, worker, batch_size=24)
    assert orch.queued_run(queued["queued_run_id"])["batch_size"] == 24
    assert orch.queued_run(queued["queued_run_id"])["status"] == "queued"
    assert len(orch.jobs()) == 2
    other = orch.register_worker(pool_id=pool["pool_id"], name="other", registration_token=pool["registration_token"], capabilities={"actions": ["train"], "training_verification_v1": True})
    assert orch.acquire_next_worker_lease(worker_id=other["worker_id"], worker_token=other["worker_token"]) is None
    lease = orch.acquire_next_worker_lease(worker_id=worker["worker_id"], worker_token=worker["worker_token"])
    assert lease["work_unit"]["parameters"]["queue_execution"]["batch_size"] == 24
    assert lease["work_unit"]["parameters"]["queue_execution"].get("phase") != "verify"


def test_failed_verification_never_autostarts_and_can_be_retried(queue_setup):
    orch, pool, worker, queue = queue_setup
    queued = queue(batch_size=4)
    ids = [queued["queued_run_id"]]
    orch.verify_queued_runs_for_pool(queued_run_ids=ids, start_after_verification=True)
    finish_verification(orch, worker, success=False)
    failed = orch.queued_run(ids[0])
    assert failed["status"] == "needs_attention" and not failed["start_authorized"]
    assert len(orch.jobs()) == 1
    orch.verify_queued_runs_for_pool(queued_run_ids=ids)
    finish_verification(orch, worker)
    assert orch.queued_run(ids[0])["status"] == "ready"
    assert len(orch.jobs()) == 2


def test_verification_batch_is_atomic_and_old_workers_cannot_train_it(queue_setup):
    orch, pool, worker, queue = queue_setup
    queued = queue(batch_size=4)
    with pytest.raises(KeyError):
        orch.verify_queued_runs_for_pool(queued_run_ids=[queued["queued_run_id"], "missing"])
    assert not orch.jobs()
    assert orch.queued_run(queued["queued_run_id"])["status"] == "pending_verification"
    orch.verify_queued_runs_for_pool(queued_run_ids=[queued["queued_run_id"]])
    old = orch.register_worker(pool_id=pool["pool_id"], name="old", registration_token=pool["registration_token"], capabilities={"actions": ["train"]})
    assert orch.acquire_next_worker_lease(worker_id=old["worker_id"], worker_token=old["worker_token"]) is None
    with pytest.raises(ValueError, match="unstarted"):
        orch.verify_queued_runs_for_pool(queued_run_ids=[queued["queued_run_id"]])


def test_start_selection_is_atomic_and_concurrent_start_is_single_job(queue_setup):
    orch, pool, worker, queue = queue_setup
    queued, unverified = queue(batch_size=4), queue(batch_size=4)
    orch.verify_queued_runs_for_pool(queued_run_ids=[queued["queued_run_id"]])
    finish_verification(orch, worker)
    with pytest.raises(ValueError, match="verified"):
        orch.authorize_queued_runs_for_pool(queued_run_ids=[queued["queued_run_id"], unverified["queued_run_id"]], worker_pool_id=pool["pool_id"])
    assert len(orch.jobs()) == 1
    assert not orch.queued_run(queued["queued_run_id"])["start_authorized"]
    def start():
        try:
            orch.authorize_queued_runs_for_pool(queued_run_ids=[queued["queued_run_id"]], worker_pool_id=pool["pool_id"])
            return True
        except ValueError:
            return False
    with ThreadPoolExecutor(max_workers=2) as executor:
        assert sorted(executor.map(lambda _: start(), range(2))) == [False, True]
    assert len(orch.jobs()) == 2


def test_verification_consent_survives_restart(queue_setup):
    orch, pool, worker, queue = queue_setup
    queued = queue(batch_size=4)
    orch.verify_queued_runs_for_pool(queued_run_ids=[queued["queued_run_id"]], start_after_verification=True)
    restarted = Orchestrator(orch.database, workspace_root=orch.workspace_root, artifact_root=orch.artifact_root)
    finish_verification(restarted, worker)
    assert restarted.queued_run(queued["queued_run_id"])["status"] == "queued"
    assert len(restarted.jobs()) == 2


def test_queue_verify_api_defaults_to_no_training(queue_setup):
    orch, pool, worker, queue = queue_setup
    queued = queue(batch_size=4)
    with TestClient(create_app(orch)) as client:
        result = client.post('/v1/queued-runs:verify', json={"queued_run_ids": [queued["queued_run_id"]]})
        assert result.status_code == 202, result.text
        assert not orch.queued_run(queued["queued_run_id"])["start_authorized"]
        result = client.post('/v1/queued-runs:start', json={"queued_run_ids": [queued["queued_run_id"]], "worker_pool_id": pool["pool_id"]})
        assert result.status_code == 422


def test_edit_queued_run_reseals_settings_and_preserves_original(queue_setup):
    orch, pool, worker, queue = queue_setup
    queued = queue(batch_size=4)
    original_id = queued["queued_run_id"]
    with TestClient(create_app(orch)) as client:
        result = client.post(f"/v1/queued-runs/{original_id}:replace", json={
            "name": "updated run", "dataset_id": queued["dataset_id"],
            "worker_pool_id": pool["pool_id"], "resources": {"gpu_count": 0},
            "batch_size_mode": "manual", "batch_size": 8, "epochs": 3,
        })
        assert result.status_code == 201, result.text
        updated = result.json()
        assert updated["queued_run_id"] != original_id
        assert updated["replaces_queued_run_id"] == original_id
        assert updated["status"] == "pending_verification"
        assert updated["batch_size"] == 8 and updated["epochs"] == 3
        assert updated["definition_revision"] == queued["definition_revision"]
        assert not updated["start_authorized"]
        assert orch.queued_run(original_id)["status"] == "archived"
        assert not orch.jobs()
        result = client.post("/v1/queued-runs:verify", json={"queued_run_ids": [updated["queued_run_id"]]})
        assert result.status_code == 202, result.text
        assert orch.queued_run(updated["queued_run_id"])["status"] == "verifying"
        blocked = client.post(f"/v1/queued-runs/{updated['queued_run_id']}:replace", json={
            "name": "unsafe edit", "dataset_id": queued["dataset_id"],
            "worker_pool_id": pool["pool_id"], "resources": {"gpu_count": 0},
            "batch_size_mode": "manual", "batch_size": 8, "epochs": 3,
        })
        assert blocked.status_code == 409


def test_move_unleased_training_keeps_queue_identity_and_reverifies_on_destination(queue_setup):
    orch, source, source_worker, queue = queue_setup
    queued = queue(batch_size_mode="auto", maximum_batch_size=24)
    queue_id = queued["queued_run_id"]
    old_spec_id = queued["specification_id"]
    orch.verify_queued_runs_for_pool(queued_run_ids=[queue_id], start_after_verification=True)
    source_memory = {
        "gpu_model": "Source GPU", "driver_version": "580.196.07", "tensorflow_version": "2.21.0",
        "vram_total_bytes": 8 * 2**30, "vram_free_bytes": 7 * 2**30,
        "batch_size": 8, "peak_bytes": 3 * 2**30,
    }
    finish_verification(orch, source_worker, batch_size=8, batch_memory=[source_memory])
    original = orch.queued_run(queue_id)
    old_job_id = original["latest_job_id"]
    assert original["status"] == "queued" and original["can_move"]
    assert orch.execution_run(old_spec_id)["status"] == "queued"
    before = orch.specification(old_spec_id)
    target = orch.create_worker_pool(name="destination", allowed_actions=["train"])
    worker = orch.register_worker(
        pool_id=target["pool_id"], name="Destination verifier", registration_token=target["registration_token"],
        capabilities=source_worker["capabilities"],
    )
    payload = {"worker_pool_id": target["pool_id"], "expected_specification_id": old_spec_id}
    with TestClient(create_app(orch)) as client:
        result = client.post(f"/v1/queued-runs/{queue_id}:move", json=payload)
        assert result.status_code == 202, result.text
        moved = result.json()
        retried = client.post(f"/v1/queued-runs/{queue_id}:move", json=payload)
        assert retried.status_code == 202 and retried.json()["latest_job_id"] == moved["latest_job_id"]
        stale = client.post(f"/v1/queued-runs/{queue_id}:move", json={**payload, "worker_pool_id": source["pool_id"]})
        assert stale.status_code == 409

    assert moved["queued_run_id"] == queue_id
    assert moved["worker_pool_id"] == target["pool_id"]
    assert moved["status"] == "verifying" and moved["start_authorized"]
    assert moved["specification_id"] != old_spec_id
    assert moved["resolved_toml_sha256"] == original["resolved_toml_sha256"]
    assert orch.job(old_job_id)["status"] == "cancelled"
    assert orch.execution_run(old_spec_id)["status"] == "cancelled"
    assert orch.specification(old_spec_id)["parameters"] == before["parameters"]
    assert orch.specification(old_spec_id)["status"] == "superseded"
    assert orch.acquire_next_worker_lease(worker_id=source_worker["worker_id"], worker_token=source_worker["worker_token"]) is None

    lease = finish_verification(orch, worker, batch_size=4)
    verification = lease["work_unit"]
    assert verification["inputs"] == {"input": before["parameters"]["artifact_inputs"]["input"]}
    assert verification["configuration"] == before["parameters"]["configuration_artifact"]
    assert verification["parameters"]["queue_execution"]["maximum_batch_size"] == 24
    assert verification["parameters"]["queue_execution"]["batch_memory_observations"] == [source_memory]
    trained = orch.queued_run(queue_id)
    assert trained["status"] == "queued" and trained["batch_size"] == 4
    job = orch.job(trained["latest_job_id"])
    assert job["worker_pool_id"] == target["pool_id"]
    execution = job["work_unit"]["parameters"]["queue_execution"]
    assert execution["verified_worker_id"] == worker["worker_id"]
    assert execution["batch_memory_observations"] == [source_memory]
    assert "batch_memory_observations" not in execution["requested_policy"]
    assert orch.execution_run(moved["specification_id"])["status"] == "queued"


def test_move_unstarted_run_does_not_authorize_training(queue_setup):
    orch, _source, source_worker, queue = queue_setup
    original = queue(batch_size=4)
    target = orch.create_worker_pool(name="destination", allowed_actions=["train"])
    worker = orch.register_worker(
        pool_id=target["pool_id"], name="Destination verifier", registration_token=target["registration_token"],
        capabilities=source_worker["capabilities"],
    )
    moved = orch.move_queued_run(
        original["queued_run_id"], worker_pool_id=target["pool_id"],
        expected_specification_id=original["specification_id"],
    )
    assert moved["status"] == "verifying" and not moved["start_authorized"]
    finish_verification(orch, worker)
    assert orch.queued_run(original["queued_run_id"])["status"] == "ready"
    assert len(orch.jobs()) == 1


def test_move_rejects_claimed_work_and_rolls_back_if_dispatch_fails(queue_setup, monkeypatch):
    orch, source, worker, queue = queue_setup
    original = queue(batch_size=4)
    queue_id = original["queued_run_id"]
    orch.verify_queued_runs_for_pool(queued_run_ids=[queue_id], start_after_verification=True)
    finish_verification(orch, worker)
    job_id = orch.queued_run(queue_id)["latest_job_id"]
    target = orch.create_worker_pool(name="destination", allowed_actions=["train"])
    inference_pool = orch.create_worker_pool(name="infer-only", allowed_actions=["infer"])
    args = {"expected_specification_id": original["specification_id"]}
    with pytest.raises(ValueError, match="enabled for training"):
        orch.move_queued_run(queue_id, worker_pool_id=inference_pool["pool_id"], **args)

    def fail_verification(*args, **kwargs):
        raise ValueError("dispatch failed")

    with monkeypatch.context() as patch:
        patch.setattr(orch, "_queue_verification_in_connection", fail_verification)
        with pytest.raises(ValueError, match="dispatch failed"):
            orch.move_queued_run(queue_id, worker_pool_id=target["pool_id"], **args)

    assert orch.job(job_id)["status"] == "queued"
    assert orch.execution_run(original["specification_id"])["status"] == "queued"
    assert orch.queued_run(queue_id)["worker_pool_id"] == source["pool_id"]
    lease = orch.acquire_next_worker_lease(worker_id=worker["worker_id"], worker_token=worker["worker_token"])
    assert lease["job_id"] == job_id
    assert not orch.queued_run(queue_id)["can_move"]
    with pytest.raises(ValueError, match="without claimed work"):
        orch.move_queued_run(queue_id, worker_pool_id=target["pool_id"], **args)
    assert orch.job(job_id)["status"] == "leased"


def test_move_and_source_claim_cannot_both_win(queue_setup):
    orch, source, worker, queue = queue_setup
    original = queue(batch_size=4)
    queue_id = original["queued_run_id"]
    orch.verify_queued_runs_for_pool(queued_run_ids=[queue_id], start_after_verification=True)
    finish_verification(orch, worker)
    target = orch.create_worker_pool(name="destination", allowed_actions=["train"])
    barrier = Barrier(2)

    def claim():
        barrier.wait(timeout=5)
        return orch.acquire_next_worker_lease(worker_id=worker["worker_id"], worker_token=worker["worker_token"])

    def move():
        barrier.wait(timeout=5)
        try:
            return orch.move_queued_run(queue_id, worker_pool_id=target["pool_id"],
                                        expected_specification_id=original["specification_id"])
        except ValueError as exc:
            assert "without claimed work" in str(exc)
            return None

    with ThreadPoolExecutor(max_workers=2) as executor:
        claim_result = executor.submit(claim)
        move_result = executor.submit(move)
        lease, moved = claim_result.result(), move_result.result()
    assert (lease is None) != (moved is None)
    final = orch.queued_run(queue_id)
    assert final["worker_pool_id"] == (source["pool_id"] if lease else target["pool_id"])


def test_failed_legacy_queue_row_can_be_replaced(queue_setup):
    orch, pool, worker, queue = queue_setup
    queued = queue(batch_size=4)
    orch.verify_queued_runs_for_pool(queued_run_ids=[queued["queued_run_id"]])
    finish_verification(orch, worker, success=False)
    with orch._connection() as db:
        db.execute("UPDATE queued_runs SET status='queued',start_authorized=1 WHERE queued_run_id=?", (queued["queued_run_id"],))
    assert orch.queued_run(queued["queued_run_id"])["can_edit"]
    updated = orch.replace_queued_run(
        queued["queued_run_id"], name="retry", dataset_id=queued["dataset_id"],
        worker_pool_id=pool["pool_id"], resources={"gpu_count": 0},
        batch_size_mode="manual", batch_size=4, epochs=1,
    )
    assert updated["status"] == "pending_verification"
    assert orch.queued_run(queued["queued_run_id"])["status"] == "archived"
    assert len(orch.jobs()) == 1


def test_edit_can_choose_another_model_definition(queue_setup):
    orch, pool, _worker, queue = queue_setup
    queued = queue(batch_size=4)
    alternate = orch.create_model_definition(name="alternate", template_id="resnet18")
    updated = orch.replace_queued_run(
        queued["queued_run_id"], name="alternate run",
        definition_id=alternate["definition_id"], dataset_id=queued["dataset_id"],
        worker_pool_id=pool["pool_id"], resources={"gpu_count": 0},
        batch_size_mode="manual", batch_size=4, epochs=2,
    )
    assert updated["definition_id"] == alternate["definition_id"]
    assert updated["definition_revision"] == alternate["revision"]
    assert orch.queued_run(queued["queued_run_id"])["status"] == "archived"


def test_restarted_worker_updates_verification_capability_on_poll(queue_setup):
    orch, pool, worker, queue = queue_setup
    queued = queue(batch_size=4)
    orch.verify_queued_runs_for_pool(queued_run_ids=[queued['queued_run_id']])
    old = orch.register_worker(pool_id=pool['pool_id'], name='upgraded', registration_token=pool['registration_token'], capabilities={'actions': ['train']})
    with TestClient(create_app(orch)) as client:
        response = client.post(f"/v1/workers/{old['worker_id']}:lease", headers={'Authorization': f"Bearer {old['worker_token']}"}, json={'capabilities': {'actions': ['train'], 'training_verification_v1': True, 'work_unit_v2': True, 'training_segments_v1': True, 'worker_control_v1': True}})
        assert response.status_code == 200, response.text
        assert response.json()['work_unit']['parameters']['queue_execution']['phase'] == 'verify'
    assert orch.registered_worker(old['worker_id'])['capabilities']['training_verification_v1'] is True


def test_published_verification_recovers_after_completion_transaction_crash(queue_setup, monkeypatch):
    orch, pool, worker, queue = queue_setup
    queued = queue(batch_size=4)
    orch.verify_queued_runs_for_pool(queued_run_ids=[queued['queued_run_id']], start_after_verification=True)
    original = orch._record_verification_in_connection
    def crash(*args, **kwargs):
        raise RuntimeError('simulated database transaction crash')
    monkeypatch.setattr(orch, '_record_verification_in_connection', crash)
    with pytest.raises(RuntimeError, match='simulated'):
        finish_verification(orch, worker)
    assert orch.queued_run(queued['queued_run_id'])['status'] == 'verifying'
    monkeypatch.setattr(orch, '_record_verification_in_connection', original)
    assert orch.reconcile_worker_publications() == 1
    assert orch.queued_run(queued['queued_run_id'])['status'] == 'queued'
    assert len(orch.jobs()) == 2
    assert orch.reconcile_worker_publications() == 0
    assert len(orch.jobs()) == 2


def test_verification_carries_gpu_memory_evidence_into_sealed_training(queue_setup):
    orch, _pool, worker, queue = queue_setup
    run = queue(batch_size_mode="auto", maximum_batch_size=64)
    queue_id = run["queued_run_id"]
    measurement = {
        "gpu_model": "Example GPU", "driver_version": "580.196.07", "tensorflow_version": "2.21.0",
        "vram_total_bytes": 8 * 2**30, "vram_free_bytes": 7 * 2**30,
        "batch_size": 16, "peak_bytes": 4 * 2**30,
    }
    orch.verify_queued_runs_for_pool(queued_run_ids=[queue_id], start_after_verification=True)
    finish_verification(orch, worker, batch_size=16, batch_memory=[
        measurement, {**measurement, "peak_bytes": -1},
    ])
    restarted = Orchestrator(orch.database, workspace_root=orch.workspace_root, artifact_root=orch.artifact_root)
    row = restarted.queued_run(queue_id)
    assert row["preflight_report"]["batch_memory_observations"] == [measurement]
    training = restarted.job(row["latest_job_id"])["work_unit"]
    assert training["parameters"]["queue_execution"]["batch_memory_observations"] == [measurement]


def test_cancelled_verification_cannot_autostart(queue_setup):
    orch, pool, worker, queue = queue_setup
    queued = queue(batch_size=4)
    result = orch.verify_queued_runs_for_pool(queued_run_ids=[queued['queued_run_id']], start_after_verification=True)
    job = result['dispatched'][0]
    orch.request_pull_job_cancellation(job['job_id'])
    assert orch.queued_run(queued['queued_run_id'])['status'] == 'cancelled'
    assert not orch.queued_run(queued['queued_run_id'])['start_authorized']
    assert orch.acquire_next_worker_lease(worker_id=worker['worker_id'], worker_token=worker['worker_token']) is None


def test_verification_success_is_retained_if_pool_disabled_before_autostart(queue_setup):
    orch, pool, worker, queue = queue_setup
    queued = queue(batch_size=4)
    orch.verify_queued_runs_for_pool(queued_run_ids=[queued['queued_run_id']], start_after_verification=True)
    original = orch._record_verification_in_connection
    def disable_then_record(db, *args):
        db.execute('UPDATE worker_pools SET enabled=0 WHERE pool_id=?', (pool['pool_id'],))
        return original(db, *args)
    orch._record_verification_in_connection = disable_then_record
    finish_verification(orch, worker)
    verified = orch.queued_run(queued['queued_run_id'])
    assert verified['status'] == 'ready'
    assert verified['preflight_status'] == 'valid'
    assert not verified['start_authorized']
    assert len(orch.jobs()) == 1


def test_runtime_admission_close_prevents_a_new_worker_claim_without_pausing_pool(queue_setup):
    orch, pool, worker, _queue = queue_setup

    closed = orch.set_runtime_admission(open=False)

    assert not closed["open"]
    assert orch.worker_pool(pool["pool_id"])["enabled"]
    assert orch.authenticate_worker(
        worker_id=worker["worker_id"],
        worker_token=worker["worker_token"],
    )["worker_id"] == worker["worker_id"]
    with pytest.raises(ValueError, match="Runtime admission is closed"):
        orch.acquire_next_worker_lease(
            worker_id=worker["worker_id"],
            worker_token=worker["worker_token"],
        )

    other_pool = orch.create_worker_pool(name="created-after-fence", allowed_actions=["train"])
    other_worker = orch.register_worker(
        pool_id=other_pool["pool_id"],
        name="other-worker",
        registration_token=other_pool["registration_token"],
        capabilities={"actions": ["train"]},
    )
    with pytest.raises(ValueError, match="Runtime admission is closed"):
        orch.acquire_next_worker_lease(
            worker_id=other_worker["worker_id"],
            worker_token=other_worker["worker_token"],
        )

    reopened = orch.set_runtime_admission(open=True)
    assert reopened["open"]
    assert orch.acquire_next_worker_lease(
        worker_id=worker["worker_id"],
        worker_token=worker["worker_token"],
    ) is None


@pytest.mark.parametrize('start', [False, True])
def test_worker_environment_change_invalidates_verified_batch(queue_setup, start):
    orch, pool, worker, queue = queue_setup
    queued = queue(batch_size=4)
    orch.verify_queued_runs_for_pool(queued_run_ids=[queued['queued_run_id']], start_after_verification=start)
    finish_verification(orch, worker)
    changed = {'actions': ['train'], 'training_verification_v1': True, 'work_unit_v2': True, 'training_segments_v1': True, 'worker_control_v1': True, 'execution_instance_id': 'new-worker-boot'}
    leased = orch.acquire_next_worker_lease(worker_id=worker['worker_id'], worker_token=worker['worker_token'], capabilities=changed)
    if start:
        # A V2 run verifies the pinned batch at the segment boundary, so an
        # authorized continuation remains schedulable after a worker restart.
        assert leased is not None
        assert orch.queued_run(queued['queued_run_id'])['status'] == 'leased'
        return
    assert leased is None
    held = orch.queued_run(queued['queued_run_id'])
    assert held['status'] == 'needs_attention'
    assert not held['start_authorized']
    assert 'restarted' in held['failure_reason']
    # An explicit new verification restores the ability to start on this boot.
    orch.verify_queued_runs_for_pool(queued_run_ids=[queued['queued_run_id']])
    finish_verification(orch, worker)
    assert orch.queued_run(queued['queued_run_id'])['status'] == 'ready'


def test_pool_and_worker_pause_preserve_active_lease_and_resume_independently(queue_setup):
    orch, pool, worker, queue = queue_setup
    credentials = {key: worker[key] for key in ("worker_id", "worker_token")}
    first = queue(batch_size=4)
    orch.verify_queued_runs_for_pool(queued_run_ids=[first["queued_run_id"]])
    active = orch.acquire_next_worker_lease(**credentials)
    assert active
    lease_credentials = {key: active[key] for key in ("lease_id", "lease_token")}

    orch.set_worker_pool_admission(pool["pool_id"], accepting_work=False)
    with pytest.raises(ValueError, match="Worker or pool is paused"):
        orch.authenticate_worker(**credentials, require_work_admission=True)
    orch.acknowledge_worker_lease(**credentials, **lease_credentials)
    assert orch.renew_worker_lease(**lease_credentials)["status"] == "active"
    orch.complete_worker_lease(**credentials, **lease_credentials, success=False)
    second = queue(batch_size=4)
    orch.verify_queued_runs_for_pool(queued_run_ids=[second["queued_run_id"]])
    assert orch.acquire_next_worker_lease(**credentials) is None

    orch.set_worker_admission(worker["worker_id"], accepting_work=False)
    orch.set_worker_pool_admission(pool["pool_id"], accepting_work=True)
    assert orch.acquire_next_worker_lease(**credentials) is None
    orch.set_worker_admission(worker["worker_id"], accepting_work=True)
    assert orch.acquire_next_worker_lease(**credentials)
