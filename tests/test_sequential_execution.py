"""CPU-free integration regressions for immutable sequential training units."""
from __future__ import annotations

import io
import hashlib
import json
from pathlib import Path
import uuid
import zipfile

import pytest
from fastapi.testclient import TestClient

from oracle_builder.artifacts import (
    create_run_artifact,
    read_run_config,
    read_run_manifest,
    seal_run_artifact,
    update_run_artifact,
    validate_run_artifact,
)
from oracle_builder.orchestration.service import Orchestrator
from oracle_builder.orchestration.api import create_app
from oracle_builder.training.control import FileSegmentControl
from oracle_builder.training.recovery import RECOVERY_SCHEMA, recovery_config_hash
from oracle_builder.worker.control import WorkerControl
from oracle_data_contracts.artifacts import ArtifactRef, directory_content_digest
from oracle_data_contracts.work_units import WorkUnit, WorkUnitV2


def _segment_artifact(
    root: Path, *, run_id: str, completed_epoch: int, stop_epoch: int,
    interrupted: bool = False, next_phase: str | None = None, phase: str = "train",
    pretraining_handoff: dict | None = None, batch_size: int | None = None,
) -> Path:
    root.mkdir(parents=True)
    source = root / "source.toml"
    source.write_text('[run]\ntask = "classification"\nmodel = "simple_cnn"\n', encoding="utf-8")
    config = {
        "run": {"run_id": run_id, "task": "classification", "model": "simple_cnn"},
        "data": {"input_shape": [8, 8, 1], "num_classes": 2, **({"batch_size": batch_size} if batch_size else {})},
        "training": {"loss": "sparse_categorical_crossentropy"},
        "dataset": {"dataset_id": str(uuid.uuid4()), "fingerprint_sha256": "a" * 64},
    }
    run = root / "run"
    create_run_artifact(run, run_id=run_id, name="segment", config=config, source_config=source)
    # Construct the smallest authentic recovery generation: resume validation
    # checks its identity, resolved-contract hash, and exact checkpoint bytes.
    # The model payload is deliberately opaque here; these scheduler tests do
    # not execute TensorFlow.
    generation_id = "scheduler-fixture"
    model = run / "model" / "recovery" / "generations" / generation_id / "model.keras"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"scheduler recovery checkpoint")
    checkpoint_digest = hashlib.sha256(model.read_bytes()).hexdigest()
    latest = run / "model" / "recovery" / "latest.keras"
    latest.write_bytes(model.read_bytes())
    manifest = read_run_manifest(run)
    resolved = read_run_config(run)
    recovery = {
        "schema": RECOVERY_SCHEMA,
        "artifact_id": manifest["artifact_id"],
        "run_id": run_id,
        "phase": "supervised",
        "completed_epoch": completed_epoch,
        "model_path": f"model/recovery/generations/{generation_id}/model.keras",
        "model_sha256": checkpoint_digest,
        "config_sha256": recovery_config_hash(resolved),
        "continuation": {"boundary": "epoch", "model_optimizer_state": "preserved"},
        "generation": {
            "id": generation_id,
            "path": f"model/recovery/generations/{generation_id}",
            "schema": "oracle_builder_training_checkpoint_generation/v1",
        },
    }
    if phase == "initialize":
        recovery["pretraining_completed"] = True
        recovery["pretraining_handoff"] = {
            "boundary": "portable_pretraining" if pretraining_handoff is not None else "whole_phase",
            "supervised_epoch": 0,
            "ssl_continuation": "not_portable",
            **(pretraining_handoff or {}),
        }
    (model.parent / "state.json").write_text(json.dumps(recovery), encoding="utf-8")
    (run / "model" / "recovery" / "state.json").write_text(json.dumps(recovery), encoding="utf-8")
    (root / "run" / "segment-result.json").write_text(json.dumps({
        "schema": "oracle_builder_training_segment_result/v1",
        "phase": phase,
        "cursor": {"completed_epoch": completed_epoch},
        "checkpoint": "model/recovery/state.json",
        # The workflow advances to finalization only after the full run
        # budget, not merely after this unit's boundary.
        "next_phase": next_phase or ("finalize" if completed_epoch >= 2 else "train"),
        "interrupted": interrupted,
    }), encoding="utf-8")
    update_run_artifact(root / "run", status="interrupted")
    seal_run_artifact(root / "run")
    assert validate_run_artifact(root / "run")["valid"]
    return root / "run"


def _zip_directory(root: Path) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        for item in sorted(root.rglob("*")):
            if item.is_file():
                archive.writestr(item.relative_to(root).as_posix(), item.read_bytes())
    return output.getvalue()


def _sequential_lease(tmp_path, *, unit_epochs: int = 1):
    orch = Orchestrator(tmp_path / "control.sqlite", workspace_root=tmp_path)
    pool = orch.create_worker_pool(name="sequential", allowed_actions=["train"])
    worker = orch.register_worker(
        pool_id=pool["pool_id"], name="worker", registration_token=pool["registration_token"],
        capabilities={"actions": ["train"], "worker_control_v1": True, "execution_instance_id": "boot"},
    )
    run_id, job_id = str(uuid.uuid4()), str(uuid.uuid4())
    unit = WorkUnitV2(
        run_id=run_id, work_unit_id=job_id, sequence=0, phase="train", predecessor_work_unit_id=None,
        inputs={"dataset": ArtifactRef("dataset", "dataset", "r1", "a" * 64)},
        configuration=ArtifactRef("configuration", "config", "r1", "b" * 64), resources={},
        parameters={"execution_segment": {"phase": "train", "start_epoch": 0, "stop_epoch": unit_epochs, "total_epochs": 2}},
        start_cursor={"completed_epoch": 0}, stop_boundary={"completed_epoch": unit_epochs},
        output_contract={"kind": "training_checkpoint", "schema_version": 1},
        compatibility={"worker_control_v1": True},
    )
    now = "2026-09-29T00:00:00+00:00"
    with orch._connection() as db:
        db.execute(
            """INSERT INTO jobs(job_id,specification_id,oracle_serve_url,action,parameters_json,resources_json,
               work_unit_json,work_unit_sha256,worker_pool_id,status,remote_status,submitted_at,updated_at)
               VALUES(?,NULL,?,'train','{}','{}',?,?,?,'queued','queued',?,?)""",
            (job_id, f"pull://{pool['pool_id']}", unit.canonical_json(), unit.sha256, pool["pool_id"], now, now),
        )
        db.execute(
            """INSERT INTO execution_runs(run_id,specification_id,queued_run_id,worker_pool_id,status,current_job_id,
               completed_epoch,total_epochs,unit_epochs,checkpoint_ref_json,created_at,updated_at)
               VALUES(?,?,NULL,?,'queued',?,0,2,?,NULL,?,?)""",
            (run_id, run_id, pool["pool_id"], job_id, unit_epochs, now, now),
        )
    lease = orch.acquire_next_worker_lease(worker_id=worker["worker_id"], worker_token=worker["worker_token"], ttl_seconds=60)
    assert lease is not None
    credentials = {"lease_id": lease["lease_id"], "worker_id": worker["worker_id"], "worker_token": worker["worker_token"], "lease_token": lease["lease_token"]}
    return orch, worker, unit, lease, credentials


def test_completed_initialization_is_cataloged_and_api_returns_immutable_source(tmp_path):
    orch, _worker, unit, _lease, credentials = _sequential_lease(tmp_path)
    unit_dict = unit.to_dict()
    unit_dict["phase"] = "initialize"
    unit_dict["parameters"]["execution_segment"] = {
        "phase": "initialize", "start_epoch": 0, "stop_epoch": 0, "total_epochs": 2,
    }
    unit_dict["start_cursor"] = {"completed_epoch": 0}
    unit_dict["stop_boundary"] = {"completed_epoch": 0}
    from oracle_data_contracts.work_units import WorkUnitV2
    initialized_unit = WorkUnitV2.from_dict(unit_dict)
    with orch._connection() as db:
        db.execute("UPDATE jobs SET work_unit_json=?,work_unit_sha256=? WHERE job_id=?",
                   (initialized_unit.canonical_json(), initialized_unit.sha256, unit.work_unit_id))
    artifact = _segment_artifact(
        tmp_path / "initialize", run_id=str(uuid.uuid4()), completed_epoch=0, stop_epoch=0,
        phase="initialize", next_phase="train",
    )
    _complete_segment(orch, credentials, artifact)
    manifest = read_run_manifest(artifact)
    # Simulate a pre-catalog successful completion: the worker lease keeps its
    # accepted immutable ref, so a metadata-only backfill recovers the result.
    with orch._connection() as db:
        db.execute("DELETE FROM pretraining_initializations WHERE artifact_id=?", (manifest["artifact_id"],))
    listed = orch.pretraining_initializations()
    assert len(listed) == 1
    entry = listed[0]
    assert entry["artifact_id"] == manifest["artifact_id"]
    assert entry["run_id"] == manifest["run_id"]
    assert entry["execution_run_id"] == unit.run_id
    assert entry["source_job_id"] == unit.work_unit_id
    assert entry["artifact_ref"]["kind"] == "job_output"
    assert entry["artifact_ref"]["fingerprint_sha256"]
    assert entry["status"] == "recorded"
    # The catalog publication is independent of later supervised execution.
    with orch._connection() as db:
        db.execute("UPDATE execution_runs SET status='failed' WHERE run_id=?", (unit.run_id,))
    assert orch.pretraining_initialization(manifest["artifact_id"])["artifact_ref"] == entry["artifact_ref"]
    with TestClient(create_app(orch)) as client:
        response = client.get("/v1/pretraining-initializations")
        detail = client.get(f"/v1/pretraining-initializations/{manifest['artifact_id']}")
    assert response.status_code == 200
    assert response.json()["initializations"][0]["artifact_ref"] == entry["artifact_ref"]
    assert detail.status_code == 200
    assert detail.json()["initialization"] == entry


@pytest.mark.parametrize("mismatch", [None, "source_artifact_id", "source_run_id", "source_fingerprint_sha256", "source_model_sha256"])
def test_initialization_publication_verifies_selected_source_provenance(tmp_path, mismatch):
    orch, _worker, unit, _lease, _credentials = _sequential_lease(tmp_path)
    source_artifact = _segment_artifact(
        tmp_path / "selected-source", run_id=str(uuid.uuid4()), completed_epoch=0, stop_epoch=0,
        phase="initialize", next_phase="train",
    )
    source_manifest = read_run_manifest(source_artifact)
    source_report = validate_run_artifact(source_artifact)
    source_state = json.loads((source_artifact / "model/recovery/state.json").read_text())
    source_ref = ArtifactRef(
        "job_output", str(uuid.uuid4()), "source-attempt", directory_content_digest(source_artifact),
    )
    orch.artifact_store.register_existing(source_ref, source_artifact)
    expected_handoff = {
        "source_artifact_id": source_manifest["artifact_id"],
        "source_run_id": source_manifest["run_id"],
        "source_fingerprint_sha256": source_report["fingerprint_sha256"],
        "source_model_sha256": source_state["model_sha256"],
    }
    supplied_handoff = dict(expected_handoff)
    if mismatch is not None:
        supplied_handoff[mismatch] = (
            "f" * 64 if mismatch.endswith("sha256") else str(uuid.uuid4())
        )
    unit_dict = unit.to_dict()
    unit_dict["phase"] = "initialize"
    unit_dict["inputs"]["pretraining_source"] = source_ref.to_dict()
    unit_dict["parameters"]["initialization"] = {
        "mode": "pretraining", "source_artifact_id": source_manifest["artifact_id"],
    }
    unit_dict["parameters"]["execution_segment"] = {
        "phase": "initialize", "start_epoch": 0, "stop_epoch": 0, "total_epochs": 2,
    }
    initialized_unit = WorkUnitV2.from_dict(unit_dict)
    with orch._connection() as db:
        db.execute("UPDATE jobs SET work_unit_json=?,work_unit_sha256=? WHERE job_id=?",
                   (initialized_unit.canonical_json(), initialized_unit.sha256, unit.work_unit_id))
    artifact = _segment_artifact(
        tmp_path / "initialize-provenance", run_id=str(uuid.uuid4()), completed_epoch=0,
        stop_epoch=0, phase="initialize", next_phase="train",
        pretraining_handoff=supplied_handoff,
    )
    if mismatch is None:
        result = orch._read_segment_result(artifact, unit_dict)
        assert result["phase"] == "initialize"
        output_ref = ArtifactRef(
            "job_output", unit.work_unit_id, "output-attempt", directory_content_digest(artifact),
        )
        orch.artifact_store.register_existing(output_ref, artifact)
        with orch._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            job = db.execute("SELECT * FROM jobs WHERE job_id=?", (unit.work_unit_id,)).fetchone()
            orch._commit_segment_in_connection(
                db, job=job, lease_id="test-lease", output_ref=output_ref, result=result,
                now="2026-11-02T00:00:00+00:00",
            )
        successor = _units_for_run(orch, unit.run_id)[-1]["work_unit"]
        assert "pretraining_source" not in successor["inputs"]
        assert successor["inputs"]["checkpoint"] == output_ref.to_dict()
        import shutil
        shutil.rmtree(source_artifact)
        assert orch.artifact_store.resolve(output_ref).is_dir()
        with pytest.raises(FileNotFoundError):
            orch.artifact_store.resolve(source_ref)
    else:
        with pytest.raises(ValueError, match="lineage does not match the selected pretraining source"):
            orch._read_segment_result(artifact, unit_dict)


def _complete_segment(orch, credentials, artifact: Path):
    acknowledged = orch.acknowledge_worker_lease(**credentials)
    orch.upload_worker_lease_output_archive(**credentials, archive=_zip_directory(artifact))
    return orch.complete_worker_lease(**credentials, success=True)


def _units_for_run(orch, run_id: str):
    with orch._connection() as db:
        rows = db.execute("SELECT job_id,status,work_unit_json FROM jobs ORDER BY submitted_at, job_id").fetchall()
    return [
        {"job_id": row["job_id"], "status": row["status"], "work_unit": json.loads(row["work_unit_json"])}
        for row in rows
        if json.loads(row["work_unit_json"] or "{}").get("run_id") == run_id
    ]


def test_retuned_batch_requires_epoch_evidence_and_carries_into_successor(tmp_path, monkeypatch):
    orch, _worker, initial, lease, credentials = _sequential_lease(tmp_path)
    device = {"gpu_model": "Small GPU", "driver_version": "580.196.07", "tensorflow_version": "2.21.0",
              "vram_total_bytes": 8 * 2**30, "vram_free_bytes": 6 * 2**30}
    earlier = {**device, "batch_size": 8, "peak_bytes": 3 * 2**30}
    accepted = {**device, "batch_size": 16, "peak_bytes": 4 * 2**30}
    orch.append_worker_lease_event(
        **credentials, event_id=str(uuid.uuid4()), event_type="batch_size_resolved",
        message="Verified replacement batch", data={"batch_memory_observations": [accepted]},
    )
    output = _segment_artifact(
        tmp_path / "retuned", run_id=str(uuid.uuid4()), completed_epoch=2, stop_epoch=2, batch_size=16,
    )
    checkpoint = ArtifactRef("job_output", str(uuid.uuid4()), "prior", "c" * 64)
    monkeypatch.setattr(orch.artifact_store, "resolve", lambda ref: output)
    unit = initial.to_dict()
    unit["sequence"] = 1
    unit["predecessor_work_unit_id"] = str(uuid.uuid4())
    unit["inputs"]["checkpoint"] = checkpoint.to_dict()
    unit["resources"] = {"gpu_count": 1}
    unit["start_cursor"] = {"completed_epoch": 1}
    unit["stop_boundary"] = {"completed_epoch": 2}
    unit["parameters"]["execution_segment"].update(start_epoch=1, stop_epoch=2)
    unit["parameters"]["queue_execution"] = {
        "mode": "verified", "batch_size": 32, "epoch_batch_retune": True,
        "requested_policy": {"mode": "auto", "minimum_batch_size": 8, "maximum_batch_size": 64},
        "batch_memory_observations": [earlier],
    }
    result = orch._read_segment_result(output, unit)
    with pytest.raises(ValueError, match="without a valid epoch retune"):
        orch._validate_training_output_inputs(output, unit, result)
    result["batch_retune"] = {
        "previous_batch_size": 32, "batch_size": 16, "completed_epoch": 1, "reason": "worker_vram",
    }
    orch._validate_training_output_inputs(output, unit, result)
    unit["parameters"]["queue_execution"]["epoch_batch_retune"] = False
    with pytest.raises(ValueError, match="without a valid epoch retune"):
        orch._validate_training_output_inputs(output, unit, result)
    unit["parameters"]["queue_execution"]["epoch_batch_retune"] = True

    work = WorkUnitV2.from_dict(unit)
    output_ref = ArtifactRef("job_output", initial.work_unit_id, "retuned", directory_content_digest(output))
    with orch._connection() as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("UPDATE jobs SET work_unit_json=?,work_unit_sha256=? WHERE job_id=?",
                   (work.canonical_json(), work.sha256, initial.work_unit_id))
        original = db.execute("SELECT * FROM jobs WHERE job_id=?", (initial.work_unit_id,)).fetchone()
        orch._commit_segment_in_connection(
            db, job=original, lease_id=lease["lease_id"], output_ref=output_ref, result=result,
            now="2026-11-02T00:00:00+00:00",
        )
    successor = _units_for_run(orch, initial.run_id)[-1]["work_unit"]
    assert successor["phase"] == "finalize"
    assert successor["inputs"]["checkpoint"] == output_ref.to_dict()
    assert successor["parameters"]["queue_execution"]["batch_size"] == 16
    assert successor["parameters"]["queue_execution"]["requested_policy"]["maximum_batch_size"] == 64
    assert successor["parameters"]["queue_execution"]["batch_memory_observations"] == [earlier, accepted]


def test_worker_directive_file_is_consumed_at_the_training_safe_boundary(tmp_path):
    """The worker's durable directive wire must match the Keras callback wire."""
    control_path = tmp_path / "execution-control.json"
    worker_control = WorkerControl(
        client=object(), credentials={}, control_file=control_path, ttl_seconds=30,
    )
    training_control = FileSegmentControl(control_path)

    worker_control._interrupt("pause", {"command_id": "pause-1", "sequence": 7, "reason": "operator"})
    assert training_control.poll().command == "pause"
    assert training_control.poll().sequence == 7

    worker_control._interrupt("stop_now", {"command_id": "stop-2", "sequence": 8})
    assert training_control.poll().command == "stop"
    assert training_control.poll().sequence == 8


def test_only_explicit_v2_portability_allows_a_reverified_batch_on_another_worker(tmp_path):
    orch = Orchestrator(tmp_path / "control.sqlite", workspace_root=tmp_path)
    pool = orch.create_worker_pool(name="portable", allowed_actions=["train"])
    origin = orch.register_worker(
        pool_id=pool["pool_id"], name="origin", registration_token=pool["registration_token"],
        capabilities={"actions": ["train"], "worker_control_v1": True, "training_verification_v1": True, "execution_instance_id": "origin"},
    )
    candidate = orch.register_worker(
        pool_id=pool["pool_id"], name="candidate", registration_token=pool["registration_token"],
        capabilities={"actions": ["train"], "worker_control_v1": True, "training_verification_v1": True, "execution_instance_id": "candidate"},
    )
    queue_execution = {
        "mode": "verified", "batch_size": 4,
        "verified_worker_id": origin["worker_id"], "verified_environment_sha256": "f" * 64,
    }
    portable = WorkUnitV2(
        run_id=str(uuid.uuid4()), work_unit_id=str(uuid.uuid4()), sequence=0, phase="train",
        predecessor_work_unit_id=None,
        inputs={"dataset": ArtifactRef("dataset", "data", "r1", "a" * 64)},
        configuration=ArtifactRef("configuration", "config", "r1", "b" * 64), resources={},
        parameters={"queue_execution": {**queue_execution, "revalidate_fixed_batch": True}},
        start_cursor={"completed_epoch": 0}, stop_boundary={"completed_epoch": 1},
        output_contract={"kind": "training_checkpoint", "schema_version": 1},
        compatibility={"worker_control_v1": True},
    ).to_dict()
    legacy = WorkUnit(
        work_unit_id=str(uuid.uuid4()), attempt_id=str(uuid.uuid4()), specification_id=str(uuid.uuid4()),
        action="train", inputs={"dataset": ArtifactRef("dataset", "data")}, configuration=None,
        staging=ArtifactRef("staging", "stage"), resources={}, parameters={"queue_execution": queue_execution},
    ).to_dict()
    with orch._connection() as db:
        candidate_row = db.execute("SELECT * FROM registered_workers WHERE worker_id=?", (candidate["worker_id"],)).fetchone()
        assert orch._worker_can_execute_unit(candidate_row, portable)
        assert not orch._worker_can_execute_unit(candidate_row, legacy)

    portable["compatibility"] = {"worker_control_v1": True, "missing_capability": True}
    with orch._connection() as db:
        candidate_row = db.execute("SELECT * FROM registered_workers WHERE worker_id=?", (candidate["worker_id"],)).fetchone()
        assert not orch._worker_can_execute_unit(candidate_row, portable)


def test_completed_segment_commits_exactly_one_immutable_successor_and_duplicate_completion_is_safe(tmp_path):
    orch, _worker, unit, lease, credentials = _sequential_lease(tmp_path)
    artifact = _segment_artifact(tmp_path / "artifact", run_id=unit.run_id, completed_epoch=1, stop_epoch=1)
    first = _complete_segment(orch, credentials, artifact)
    again = orch.complete_worker_lease(**credentials, success=True)
    assert again == first

    run = orch.execution_run(unit.run_id)
    assert run["completed_epoch"] == 1
    assert run["status"] == "queued"
    assert run["checkpoint_ref"]["kind"] == "job_output"
    units = _units_for_run(orch, unit.run_id)
    assert len(units) == 2
    successor = units[-1]
    assert successor["status"] == "queued"
    assert successor["work_unit"]["sequence"] == 1
    assert successor["work_unit"]["predecessor_work_unit_id"] == lease["job_id"]
    assert successor["work_unit"]["parameters"]["execution_segment"] == {
        "phase": "train", "start_epoch": 1, "stop_epoch": 2, "total_epochs": 2,
    }


def test_pause_commits_checkpoint_then_requires_explicit_resume(tmp_path):
    orch, _worker, unit, lease, credentials = _sequential_lease(tmp_path)
    command = orch.request_job_command(lease["job_id"], action="pause", reason="operator pause")
    artifact = _segment_artifact(tmp_path / "artifact", run_id=unit.run_id, completed_epoch=1, stop_epoch=1, interrupted=True)
    _complete_segment(orch, credentials, artifact)

    run = orch.execution_run(unit.run_id)
    successor = _units_for_run(orch, unit.run_id)[-1]
    assert run["status"] == successor["status"] == "paused"
    assert orch.job_commands(lease["job_id"])[0]["command_id"] == command["command_id"]
    assert orch.job_commands(lease["job_id"])[0]["status"] == "applied"
    resumed = orch.request_job_command(successor["job_id"], action="resume", reason="continue")
    assert resumed["status"] == "applied"
    assert orch.execution_run(unit.run_id)["status"] == "queued"
    assert orch.job(successor["job_id"])["status"] == "queued"


def test_manual_restart_requeues_failed_unit_from_committed_checkpoint(tmp_path):
    orch, worker, unit, _lease, credentials = _sequential_lease(tmp_path)
    artifact = _segment_artifact(tmp_path / "artifact", run_id=unit.run_id, completed_epoch=1, stop_epoch=1)
    _complete_segment(orch, credentials, artifact)
    committed = orch.execution_run(unit.run_id)["checkpoint_ref"]
    successor = _units_for_run(orch, unit.run_id)[-1]
    job_id = successor["job_id"]
    for _ in range(2):
        attempt = orch.acquire_next_worker_lease(worker_id=worker["worker_id"], worker_token=worker["worker_token"])
        assert attempt["job_id"] == job_id
        with orch._connection() as db:
            db.execute("UPDATE worker_leases SET expires_at='2000-01-01T00:00:00+00:00' WHERE lease_id=?", (attempt["lease_id"],))
        assert orch.expire_worker_leases() == 1
    assert orch.job(job_id)["status"] == "failed"

    from fastapi.testclient import TestClient
    from oracle_builder.orchestration.api import create_app
    with TestClient(create_app(orch)) as client:
        response = client.post(f"/v1/jobs/{job_id}:restart")
        assert response.status_code == 202
        restarted = response.json()["job"]

    assert restarted["status"] == "queued"
    assert restarted["retry_count"] == 0
    assert orch.execution_run(unit.run_id)["checkpoint_ref"] == committed
    assert orch.execution_run(unit.run_id)["completed_epoch"] == 1
    assert successor["work_unit"]["inputs"]["checkpoint"] == committed
    assert len(_units_for_run(orch, unit.run_id)) == 2
    new_lease = orch.acquire_next_worker_lease(worker_id=worker["worker_id"], worker_token=worker["worker_token"])
    assert new_lease["job_id"] == job_id
    with orch._connection() as db:
        attempts = db.execute("SELECT ordinal FROM execution_attempts WHERE job_id=? ORDER BY ordinal", (job_id,)).fetchall()
    assert [row[0] for row in attempts] == [1, 2, 3]


def _failed_finalization(tmp_path, *, artifact_run_id=None):
    orch, worker, unit, _lease, credentials = _sequential_lease(tmp_path, unit_epochs=2)
    artifact = _segment_artifact(
        tmp_path / "artifact", run_id=artifact_run_id or unit.run_id, completed_epoch=2, stop_epoch=2,
    )
    _complete_segment(orch, credentials, artifact)
    checkpoint = orch.execution_run(unit.run_id)["checkpoint_ref"]
    finalizer = _units_for_run(orch, unit.run_id)[-1]
    assert finalizer["work_unit"]["phase"] == "finalize"
    lease = orch.acquire_next_worker_lease(
        worker_id=worker["worker_id"], worker_token=worker["worker_token"],
    )
    assert lease["job_id"] == finalizer["job_id"]
    finalizer_credentials = {
        "lease_id": lease["lease_id"], "worker_id": worker["worker_id"],
        "worker_token": worker["worker_token"], "lease_token": lease["lease_token"],
    }
    orch.acknowledge_worker_lease(**finalizer_credentials)
    orch.complete_worker_lease(
        **finalizer_credentials, success=False,
        message="Artifact generation failed after training completed",
    )
    assert orch.job(finalizer["job_id"])["status"] == "failed"
    return orch, worker, unit, finalizer, checkpoint


def test_failed_finalization_can_retry_from_committed_checkpoint(tmp_path):
    orch, worker, unit, finalizer, checkpoint = _failed_finalization(tmp_path)
    job_id = finalizer["job_id"]
    queue_id = str(uuid.uuid4())
    with orch._connection() as db:
        db.execute("UPDATE jobs SET queued_run_id=? WHERE job_id=?", (queue_id, job_id))
        db.execute("UPDATE execution_runs SET queued_run_id=? WHERE run_id=?", (queue_id, unit.run_id))
    edit_state = orch._queued_run_edit_state({"queued_run_id": queue_id, "status": "failed", "start_authorized": 0})
    assert edit_state["can_restart"] is True
    assert edit_state["restart_phase"] == "finalize"

    from fastapi.testclient import TestClient
    from oracle_builder.orchestration.api import create_app
    with TestClient(create_app(orch)) as client:
        response = client.post(f"/v1/jobs/{job_id}:restart")
    assert response.status_code == 202, response.text
    assert response.json()["job"]["status"] == "queued"
    assert orch.execution_run(unit.run_id)["checkpoint_ref"] == checkpoint
    assert orch.execution_run(unit.run_id)["completed_epoch"] == 2
    assert len(_units_for_run(orch, unit.run_id)) == 2
    next_lease = orch.acquire_next_worker_lease(
        worker_id=worker["worker_id"], worker_token=worker["worker_token"],
    )
    assert next_lease["job_id"] == job_id
    assert next_lease["work_unit"]["phase"] == "finalize"


def test_failed_legacy_finalization_uses_checkpoint_pinned_on_unit(tmp_path):
    orch, worker, unit, finalizer, checkpoint = _failed_finalization(tmp_path)
    # Older persisted execution runs may lack this index even though the
    # immutable finalizer still pins its committed training checkpoint.
    with orch._connection() as db:
        db.execute("UPDATE execution_runs SET checkpoint_ref_json=NULL WHERE run_id=?", (unit.run_id,))

    queue_id = str(uuid.uuid4())
    with orch._connection() as db:
        db.execute("UPDATE jobs SET queued_run_id=? WHERE job_id=?", (queue_id, finalizer["job_id"]))
        db.execute("UPDATE execution_runs SET queued_run_id=? WHERE run_id=?", (queue_id, unit.run_id))
    edit_state = orch._queued_run_edit_state({"queued_run_id": queue_id, "status": "failed", "start_authorized": 0})
    assert edit_state["can_restart"] is True
    assert edit_state["restart_phase"] == "finalize"

    restarted = orch.restart_failed_training_unit(finalizer["job_id"])
    assert restarted["status"] == "queued"
    assert orch.execution_run(unit.run_id)["checkpoint_ref"] is None
    next_lease = orch.acquire_next_worker_lease(
        worker_id=worker["worker_id"], worker_token=worker["worker_token"],
    )
    assert next_lease["work_unit"]["inputs"]["checkpoint"] == checkpoint


def test_finalization_retry_allows_distinct_artifact_run_id(tmp_path):
    orch, _worker, _unit, finalizer, _checkpoint = _failed_finalization(
        tmp_path, artifact_run_id=str(uuid.uuid4()),
    )

    restarted = orch.restart_failed_training_unit(finalizer["job_id"])

    assert restarted["status"] == "queued"


def test_failed_finalization_rejects_a_damaged_checkpoint(tmp_path):
    orch, _worker, unit, finalizer, checkpoint = _failed_finalization(tmp_path)
    path = orch.artifact_store.resolve(ArtifactRef.from_dict(checkpoint))
    model = next((path / "model" / "recovery" / "generations").glob("*/model.keras"))
    model.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="checkpoint is missing or invalid"):
        orch.restart_failed_training_unit(finalizer["job_id"])
    assert orch.job(finalizer["job_id"])["status"] == "failed"
    assert orch.execution_run(unit.run_id)["completed_epoch"] == 2


def test_scientific_training_failure_cannot_use_finalization_retry(tmp_path):
    orch, worker, unit, _lease, credentials = _sequential_lease(tmp_path)
    artifact = _segment_artifact(
        tmp_path / "artifact", run_id=unit.run_id, completed_epoch=1, stop_epoch=1,
    )
    _complete_segment(orch, credentials, artifact)
    training = _units_for_run(orch, unit.run_id)[-1]
    lease = orch.acquire_next_worker_lease(
        worker_id=worker["worker_id"], worker_token=worker["worker_token"],
    )
    retry_credentials = {
        "lease_id": lease["lease_id"], "worker_id": worker["worker_id"],
        "worker_token": worker["worker_token"], "lease_token": lease["lease_token"],
    }
    orch.acknowledge_worker_lease(**retry_credentials)
    orch.complete_worker_lease(**retry_credentials, success=False, message="Training failed")
    with pytest.raises(ValueError, match="Only infrastructure failures or failed finalization"):
        orch.restart_failed_training_unit(training["job_id"])
    assert orch.job(training["job_id"])["status"] == "failed"


def test_pending_restart_fences_segment_commit_before_any_successor_is_created(tmp_path):
    orch, _worker, unit, lease, credentials = _sequential_lease(tmp_path)
    orch.acknowledge_worker_lease(**credentials)
    orch.request_job_command(lease["job_id"], action="restart", reason="discard unit")
    artifact = _segment_artifact(tmp_path / "artifact", run_id=unit.run_id, completed_epoch=1, stop_epoch=1)
    orch.upload_worker_lease_output_archive(**credentials, archive=_zip_directory(artifact))
    with pytest.raises(ValueError, match="stopped or restarted"):
        orch.complete_worker_lease(**credentials, success=True)
    assert len(_units_for_run(orch, unit.run_id)) == 1


def test_forged_early_finalize_result_cannot_skip_remaining_training(tmp_path):
    orch, _worker, unit, _lease, credentials = _sequential_lease(tmp_path)
    artifact = _segment_artifact(
        tmp_path / "artifact", run_id=unit.run_id, completed_epoch=1, stop_epoch=1,
        next_phase="finalize",
    )
    orch.acknowledge_worker_lease(**credentials)
    orch.upload_worker_lease_output_archive(**credentials, archive=_zip_directory(artifact))
    with pytest.raises(ValueError, match="authoritative training progress"):
        orch.complete_worker_lease(**credentials, success=True)
    assert len(_units_for_run(orch, unit.run_id)) == 1


def test_reconciliation_commits_published_segment_without_retraining(tmp_path):
    orch, _worker, unit, lease, credentials = _sequential_lease(tmp_path)
    acknowledged = orch.acknowledge_worker_lease(**credentials)
    artifact = _segment_artifact(tmp_path / "artifact", run_id=unit.run_id, completed_epoch=1, stop_epoch=1)
    orch.upload_worker_lease_output_archive(**credentials, archive=_zip_directory(artifact))
    staging = orch.artifact_store.staging(lease["job_id"], acknowledged["output_attempt_id"])
    staged_path = orch.artifact_store.staging_path(staging)
    digest = directory_content_digest(staged_path)
    assert orch.artifact_store.validate(staging, validate_run_artifact).valid
    orch.artifact_store.seal(staging)
    ref = ArtifactRef(
        "job_output", lease["job_id"], revision=acknowledged["output_attempt_id"],
        fingerprint_sha256=digest,
    )
    orch.artifact_store.publish(staging, ref)

    assert orch.reconcile_worker_publications() == 1
    run = orch.execution_run(unit.run_id)
    assert run["completed_epoch"] == 1 and len(_units_for_run(orch, unit.run_id)) == 2
    assert orch.reconcile_worker_publications() == 0


def test_reconciliation_publishes_interrupted_initialization_to_catalog(tmp_path):
    orch, _worker, unit, lease, credentials = _sequential_lease(tmp_path)
    unit_dict = unit.to_dict()
    unit_dict["phase"] = "initialize"
    unit_dict["parameters"]["execution_segment"] = {
        "phase": "initialize", "start_epoch": 0, "stop_epoch": 0, "total_epochs": 2,
    }
    unit_dict["stop_boundary"] = {"completed_epoch": 0}
    from oracle_data_contracts.work_units import WorkUnitV2
    initialized = WorkUnitV2.from_dict(unit_dict)
    with orch._connection() as db:
        db.execute("UPDATE jobs SET work_unit_json=?,work_unit_sha256=? WHERE job_id=?",
                   (initialized.canonical_json(), initialized.sha256, unit.work_unit_id))
    acknowledged = orch.acknowledge_worker_lease(**credentials)
    artifact = _segment_artifact(
        tmp_path / "initialize-reconcile", run_id=str(uuid.uuid4()), completed_epoch=0,
        stop_epoch=0, phase="initialize", next_phase="train",
    )
    orch.upload_worker_lease_output_archive(**credentials, archive=_zip_directory(artifact))
    staging = orch.artifact_store.staging(lease["job_id"], acknowledged["output_attempt_id"])
    staged_path = orch.artifact_store.staging_path(staging)
    digest = directory_content_digest(staged_path)
    assert orch.artifact_store.validate(staging, validate_run_artifact).valid
    orch.artifact_store.seal(staging)
    ref = ArtifactRef(
        "job_output", lease["job_id"], revision=acknowledged["output_attempt_id"],
        fingerprint_sha256=digest,
    )
    orch.artifact_store.publish(staging, ref)

    assert orch.reconcile_worker_publications() == 1
    manifest = read_run_manifest(artifact)
    entry = orch.pretraining_initialization(manifest["artifact_id"])
    assert entry is not None
    assert entry["artifact_ref"] == ref.to_dict()


def test_storage_failure_waits_across_restart_then_leases_same_checkpoint(tmp_path, monkeypatch):
    orch, worker, unit, _, credentials = _sequential_lease(tmp_path)
    artifact = _segment_artifact(tmp_path / "artifact", run_id=unit.run_id, completed_epoch=1, stop_epoch=1)
    _complete_segment(orch, credentials, artifact)
    identity = {key: worker[key] for key in ("worker_id", "worker_token")}
    lease = orch.acquire_next_worker_lease(**identity)
    credentials = {**identity, **{key: lease[key] for key in ("lease_id", "lease_token")}}
    orch.acknowledge_worker_lease(**credentials)
    with TestClient(create_app(orch)) as client:
        response = client.post(
            f"/v1/worker-leases/{lease['lease_id']}:complete",
            headers={"Authorization": f"Bearer {worker['worker_token']}"},
            json={"lease_token": lease["lease_token"], "outcome": "failed",
                  "error": "Worker scratch exhausted", "failure_code": "storage_exhausted"},
        )
    assert response.status_code == 200, response.text
    job_id = lease["job_id"]
    assert orch.job(job_id)["status"] == "queued"
    assert orch.job(job_id)["retry_count"] == 0
    restarted = Orchestrator(orch.database, workspace_root=tmp_path)
    assert restarted.acquire_next_worker_lease(**identity, storage_ready=True) is None
    with restarted._connection() as db:
        db.execute("UPDATE jobs SET storage_retry_at='2000-01-01' WHERE job_id=?", (job_id,))
    assert restarted.acquire_next_worker_lease(**identity, storage_ready=False) is None
    monkeypatch.setattr(restarted, "_publication_storage_ready", lambda: False)
    assert restarted.acquire_next_worker_lease(**identity, storage_ready=True) is None
    assert restarted.job(job_id)["retry_count"] == 0
    with restarted._connection() as db:
        db.execute("UPDATE jobs SET storage_retry_at='2000-01-01' WHERE job_id=?", (job_id,))
    monkeypatch.setattr(restarted, "_publication_storage_ready", lambda: True)
    retry = restarted.acquire_next_worker_lease(**identity, storage_ready=True)
    assert retry["job_id"] == job_id
    assert retry["work_unit"] == lease["work_unit"]
    assert retry["work_unit"]["start_cursor"]["completed_epoch"] == 1
    assert restarted.job(job_id)["retry_count"] == 1


@pytest.mark.parametrize("error,eligible", [
    ("orchestrator returned 500: Internal Server Error", False),
    ("Execution child exited with status 1: OSError: [Errno 28] No space left on device", True),
])
def test_bulk_storage_retry_requires_explicit_failure_evidence(tmp_path, error, eligible):
    orch, _, unit, lease, credentials = _sequential_lease(tmp_path)
    orch.acknowledge_worker_lease(**credentials)
    orch.complete_worker_lease(**credentials, success=False, message=error)
    job_id = lease["job_id"]
    with TestClient(create_app(orch)) as client:
        candidates = client.get("/v1/jobs/storage-retries").json()["jobs"]
        assert [job["job_id"] for job in candidates] == ([job_id] if eligible else [])
        response = client.post("/v1/jobs/storage-retries", json={"job_ids": [job_id]})
    assert response.status_code == 202
    assert response.json()["results"][0]["status"] == ("queued" if eligible else "rejected")
    with orch._connection() as db:
        assert db.execute("SELECT classification FROM execution_attempts WHERE job_id=?", (job_id,)).fetchone()[0] == "scientific"
    assert orch.execution_run(unit.run_id)["completed_epoch"] == 0


def test_live_telemetry_includes_timing_from_committed_training_unit(tmp_path):
    orch, _, unit, lease, credentials = _sequential_lease(tmp_path)
    orch.acknowledge_worker_lease(**credentials)
    orch.append_worker_lease_event(
        **credentials, event_id=str(uuid.uuid4()), event_type="training_progress",
        message="Epoch completed",
        data={"timing": {"elapsed_seconds": 24.0, "completed_epoch_count": 1,
                         "completed_epoch_seconds": 21.0}},
    )
    artifact = _segment_artifact(tmp_path / "artifact", run_id=unit.run_id, completed_epoch=1, stop_epoch=1)
    _complete_segment(orch, credentials, artifact)
    successor = _units_for_run(orch, unit.run_id)[-1]
    assert successor["job_id"] != lease["job_id"]
    timing = orch.job_telemetry(successor["job_id"])["summary"]
    assert timing["prior_training_seconds"] == 24.0
    assert timing["prior_completed_epoch_count"] == 1
    assert timing["prior_completed_epoch_seconds"] == 21.0
