from __future__ import annotations

import json
from pathlib import Path
import pytest

from oracle_builder.config import load_toml
from oracle_builder.orchestration.service import Orchestrator
from oracle_builder.registry import MODEL_REGISTRY


def test_durable_operation_ledger_records_progress_and_result(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    orchestrator = Orchestrator(tmp_path / "orchestrator.sqlite", workspace_root=workspace)
    operation = orchestrator.create_operation("catalog_scan", {"root": str(workspace)})
    assert operation["status"] == "queued"
    assert orchestrator.run_next_operation() is True
    completed = orchestrator.operation(operation["operation_id"])
    assert completed is not None
    assert completed["status"] == "completed"
    assert completed["result"]["root"] == str(workspace)
    # Operation detail carries the last durable stage, allowing the Web GUI to
    # display progress without maintaining a second in-memory event cache.
    assert completed["latest_event"]["event_type"] == "completed"
    events = orchestrator.operation_events(operation_id=operation["operation_id"])
    assert [event["event_type"] for event in events] == ["queued", "started", "completed"]
    assert orchestrator.operation_events(after=events[0]["sequence"], operation_id=operation["operation_id"])[0]["event_type"] == "started"


@pytest.mark.parametrize("timestamped", [False, True])
def test_server_logs_are_bounded_to_allow_listed_stack_files(tmp_path, timestamped):
    log_root = tmp_path / "logs"
    log_root.mkdir()
    filename = "orchestrator-20261206T014110Z-18377.log" if timestamped else "orchestrator.log"
    (log_root / filename).write_text("old\nnew\n", encoding="utf-8")
    if timestamped:
        (log_root / "orchestrator.log").symlink_to(filename)
    (log_root / "oracle-worker.log").write_text("worker\n", encoding="utf-8")
    orchestrator = Orchestrator(tmp_path / "orchestrator.sqlite", workspace_root=tmp_path, log_root=log_root)

    result = orchestrator.server_logs(tail_lines=1)

    logs = {entry["service"]: entry for entry in result["logs"]}
    assert logs["orchestrator"]["text"] == "new"
    assert logs["worker"]["text"] == "worker"
    assert logs["webgui"] == {"service": "webgui", "name": "Web GUI", "available": False, "message": "Log file is not available."}
    assert result["scheduler"] == {"endpoints": [], "findings": []}


def test_scheduled_operation_api_returns_accepted_operation(tmp_path):
    from fastapi.testclient import TestClient
    from oracle_builder.orchestration.api import create_app

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    orchestrator = Orchestrator(tmp_path / "orchestrator.sqlite", workspace_root=workspace)
    with TestClient(create_app(orchestrator)) as client:
        response = client.post("/v1/catalog:scan/schedule", json={"root": str(workspace)})
        assert response.status_code == 202
        operation_id = response.json()["operation"]["operation_id"]
        detail = client.get(f"/v1/operations/{operation_id}")
        assert detail.status_code == 200
        assert detail.json()["operation_id"] == operation_id


def test_operation_runner_skips_reconciliation_when_no_job_is_active(tmp_path):
    """Idle workspaces must not grow a no-op operation/event stream."""
    import time

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    orchestrator = Orchestrator(tmp_path / "orchestrator.sqlite", workspace_root=workspace)
    orchestrator.start_operation_runner(interval_seconds=0.005, reconciliation_seconds=0.0)
    try:
        time.sleep(0.03)
    finally:
        orchestrator.stop_operation_runner()
    assert orchestrator.operations() == []


def test_scheduled_validated_queue_returns_completed_queued_run(tmp_path, monkeypatch):
    """Portable pool queueing is accepted immediately and its queued run is durable output."""
    import time
    from fastapi.testclient import TestClient
    from oracle_builder.orchestration.api import create_app

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    orchestrator = Orchestrator(tmp_path / "orchestrator.sqlite", workspace_root=workspace)
    received = {}

    def validate(definition_id, **kwargs):
        received["definition_id"] = definition_id
        received.update(kwargs)
        kwargs["operation_progress"]("materializing", "Sealing mocked portable inputs", {})
        return {"queued_run_id": "queued-123", "status": "ready"}

    monkeypatch.setattr(orchestrator, "queue_model_definition_for_pool", validate)
    payload = {"name": "scheduled", "dataset_id": "dataset-1", "worker_pool_id": "pool-1", "batch_size_mode": "manual"}
    with TestClient(create_app(orchestrator)) as client:
        response = client.post("/v1/model-definitions/definition-1:validate-and-queue/schedule", json=payload)
        assert response.status_code == 202
        operation_id = response.json()["operation"]["operation_id"]
        for _ in range(50):
            detail = client.get(f"/v1/operations/{operation_id}").json()
            if detail["status"] in {"completed", "failed"}:
                break
            time.sleep(0.02)
        assert detail["status"] == "completed"
        assert detail["result"]["queued_run_id"] == "queued-123"
        assert received["definition_id"] == "definition-1"
        event_types = [event["event_type"] for event in orchestrator.operation_events(operation_id=operation_id)]
        assert event_types == ["queued", "started", "materializing", "completed"]


def _create_sealed_product(path, source_config, *, artifact_type="model_product", metrics=None, dataset_fingerprint=None, task="classification", detailed_evidence=False):
    from oracle_builder.artifacts import (
        RunLayout, create_run_artifact, create_unavailable_split_manifest,
        seal_run_artifact, update_run_artifact,
    )

    path = Path(path)
    run_id = "334a9730-d2e9-4802-8a8a-a7a660a3949d"
    config = {
        "run": {"run_id": run_id, "run_name": "external", "task": task, "model": "external"},
        "data": {"input_shape": [4], "num_classes": 2},
        "model": {"variant": "imported"},
        "training": {"loss": "sparse_categorical_crossentropy"},
        "preprocessing": {}, "evaluation": {},
        "dataset": {"dataset_id": "d4f550b2-9f8b-42eb-a3aa-6d6f20fc8aee" if dataset_fingerprint else None, "revision_id": None, "fingerprint_sha256": dataset_fingerprint},
        "paths": {"run_dir": str(path)},
    }
    create_run_artifact(path, run_id=run_id, name=path.name, config=config, source_config=source_config, artifact_type=artifact_type)
    layout = RunLayout(path)
    create_unavailable_split_manifest(path, config, reason="Imported product fixture")
    layout.environment.write_text("{}\n")
    layout.requirements.write_text("oracle-builder==0.1.0\n")
    layout.training_log.write_bytes(b"sqlite-placeholder")
    layout.metrics_json.write_text("{}\n")
    (layout.model / "model_manifest.json").write_text("{}\n")
    (layout.model / "load_test_report.json").write_text("{}\n")
    if metrics is not None:
        (layout.evaluation / "evaluation_summary.json").write_text(json.dumps({"task": task, **metrics}) + "\n")
    if detailed_evidence:
        (layout.evaluation / "confusion_matrix.json").write_text(json.dumps({
            "labels": [0, 1], "class_names": ["copepod", "other"], "matrix": [[8, 2], [1, 9]],
        }) + "\n")
        (layout.evaluation / "per_class_metrics.csv").write_text(
            "class_index,class_name,support,precision,recall,f1_score,average_precision\n"
            "0,copepod,10,0.88,0.8,0.84,0.9\n1,other,10,0.82,0.9,0.86,0.91\n"
        )
        (path / "figures").mkdir(exist_ok=True)
        (path / "figures" / "confusion_matrix.png").write_bytes(b"png-evidence")
    update_run_artifact(path, status="complete", summary={"evaluation": {"task": task, **metrics}} if metrics is not None else {"product": {"name": "external"}})
    return seal_run_artifact(path)


def test_posthoc_fit_can_be_created_and_started_for_frozen_dataset(tmp_path):
    import sqlite3
    from oracle_builder.data.sqlite_dataset import create_synthetic_classification
    from oracle_builder.datasets.schema import set_dataset_lifecycle

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source_config = workspace / "source.toml"
    source_config.write_text("[run]\ntask = 'classification'\n")
    product = workspace / "source-model"
    manifest = _create_sealed_product(product, source_config, metrics={"accuracy": 0.8})
    dataset_path = workspace / "frozen.sqlite"
    create_synthetic_classification(dataset_path, n=30, shape=(4, 4, 1), classes=2)
    with sqlite3.connect(dataset_path) as db:
        set_dataset_lifecycle(db, "frozen")

    orchestrator = Orchestrator(tmp_path / "orchestrator.sqlite", workspace_root=workspace,
                                artifact_root=tmp_path / "artifacts")
    orchestrator.scan(product)
    dataset = orchestrator.ingest_dataset(dataset_path)
    pool = orchestrator.create_worker_pool(name="Training", allowed_actions=["train"])
    created = orchestrator.create_posthoc_run(
        name="new head", model_artifact_id=manifest["artifact_id"],
        dataset_id=dataset["dataset_id"], worker_pool_id=pool["pool_id"],
    )
    assert created["status"] == "ready"
    started = orchestrator.start_posthoc_run(created["posthoc_run_id"])
    assert started["status"] == "queued"
    assert orchestrator.job(created["posthoc_run_id"])["status"] == "queued"


def test_posthoc_settings_are_persisted_and_scalar_fields_are_discovered(tmp_path):
    import json, sqlite3
    from oracle_builder.data.sqlite_dataset import create_synthetic_classification
    from oracle_builder.datasets.schema import set_dataset_lifecycle
    workspace = tmp_path / "workspace"; workspace.mkdir()
    source_config = workspace / "source.toml"; source_config.write_text("[run]\ntask = 'classification'\n")
    product = workspace / "source-model"
    manifest = _create_sealed_product(product, source_config, metrics={"accuracy": 0.8})
    dataset_path = workspace / "frozen.sqlite"; create_synthetic_classification(dataset_path, n=6, shape=(4, 8, 1), classes=2)
    with sqlite3.connect(dataset_path) as db:
        db.execute("UPDATE dataset_items SET metadata_json=? WHERE rowid=1", (json.dumps({"depth": 3.5, "flag": True, "label": "x", "nested": {"score": 2}, "invalid": float("nan"), "infinite": float("inf"), "dotted.key": 4}),))
        db.commit()
        set_dataset_lifecycle(db, "frozen")
    orchestrator = Orchestrator(tmp_path / "orchestrator.sqlite", workspace_root=workspace, artifact_root=tmp_path / "artifacts")
    orchestrator.scan(product); dataset = orchestrator.ingest_dataset(dataset_path)
    fields = orchestrator.dataset_scalar_fields(dataset["dataset_id"])
    sources = {field["source"] for field in fields["fields"]}
    assert {"metadata.depth", "metadata.nested.score", "roi.original_width_px", "roi.original_height_px", "roi.bounding_box_area_px", "roi.aspect_ratio"} <= sources
    assert "metadata.flag" not in sources and "metadata.label" not in sources
    assert not {"metadata.invalid", "metadata.infinite", "metadata.dotted.key"} & sources
    assert fields["item_count"] == 6
    assert next(field["count"] for field in fields["fields"] if field["source"] == "metadata.depth") == 1
    from fastapi.testclient import TestClient
    from oracle_builder.orchestration.api import create_app
    with TestClient(create_app(orchestrator)) as client:
        assert client.get(f"/v1/datasets/{dataset['dataset_id']}/scalar-fields").status_code == 200
        assert client.get("/v1/datasets/missing/scalar-fields").status_code == 404
    pool = orchestrator.create_worker_pool(name="Training", allowed_actions=["train"])
    run = orchestrator.create_posthoc_run(name="svm", model_artifact_id=manifest["artifact_id"], dataset_id=dataset["dataset_id"], worker_pool_id=pool["pool_id"], posthoc={"estimator": "linear_svm", "seed": 7, "pca_enabled": True, "pca_components": 3})
    assert run["parameters"]["posthoc"]["estimator"] == "linear_svm"
    assert run["parameters"]["posthoc"]["seed"] == 7
    assert run["parameters"]["posthoc"]["pca_components"] == 3
    assert run["work_unit"]["parameters"]["posthoc_fit"]["posthoc"]["seed"] == 7
    with TestClient(create_app(orchestrator)) as client:
        invalid = client.post("/v1/posthoc-runs", json={
            "name": "invalid", "model_artifact_id": manifest["artifact_id"],
            "dataset_id": dataset["dataset_id"], "worker_pool_id": pool["pool_id"],
            "posthoc": {"estimator": []},
        })
        assert invalid.status_code == 422


def test_dispatch_and_reconcile_keeps_orchestrator_job_identity(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    model = workspace / "external.keras"
    model.write_bytes(b"placeholder")
    info = workspace / "external.toml"
    info.write_text("[product]\nname = 'External'\n")
    orchestrator = Orchestrator(tmp_path / "orchestrator.sqlite", workspace_root=workspace, artifact_root=tmp_path / "artifacts")
    endpoint = orchestrator.register_compute_endpoint(name="local", base_url="http://oracle-serve:8100")
    experiment = orchestrator.create_model_import(name="external", model_path=model, info_path=info)
    specification = orchestrator.specifications(experiment["experiment_id"])[0]
    requests = []

    def request(base, method, endpoint, body=None):
        requests.append((base, method, endpoint, body))
        if endpoint == "/health/ready":
            return {"status": "ready", "compute_enabled": True}
        if endpoint == "/compute/status":
            return {"status": "ready", "queue": {"depth": 0, "capacity": 10}, "workers": [{"worker_id": "gpu-a", "status": "idle", "capabilities": {"actions": ["model_ingest"], "gpus": []}}]}
        if method == "POST":
            return {"status": "queued", "worker_id": None}
        return {"status": "succeeded", "worker_id": "gpu-a", "finished_at": "2026-08-11T00:00:00Z", "error": None}

    monkeypatch.setattr(orchestrator, "_request", request)
    job = orchestrator.dispatch(specification["specification_id"], endpoint["endpoint_id"])
    submission = next(body for _, method, route, body in requests if method == "POST" and route == "/compute/jobs")
    assert submission["work_unit"]["schema"] == {"name": "oracle_work_unit", "version": 1}
    assert submission["work_unit"]["work_unit_id"] == job["job_id"]
    assert str(workspace) not in json.dumps(submission["work_unit"])
    assert job["work_unit_sha256"]
    assert job["work_unit"]["staging"]["kind"] == "staging"
    submitted = next(item for item in requests if item[1] == "POST")
    assert submitted[3]["job_id"] == job["job_id"]
    assert job["status"] == "submitted"

    reconciled = orchestrator.reconcile_job(job["job_id"])
    assert reconciled["status"] == "artifact_invalid"
    assert reconciled["worker_id"] == "gpu-a"


def test_job_training_status_route_is_retired(tmp_path, monkeypatch):
    """Live path-based worker status was removed with the push execution API."""
    from fastapi.testclient import TestClient
    from oracle_builder.orchestration.api import create_app

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    model, info = workspace / "external.keras", workspace / "external.toml"
    model.write_bytes(b"placeholder")
    info.write_text("[product]\nname = 'External'\n")
    orchestrator = Orchestrator(tmp_path / "orchestrator.sqlite", workspace_root=workspace)
    endpoint = orchestrator.register_compute_endpoint(name="local", base_url="http://oracle-serve:8100")
    specification = orchestrator.specifications(
        orchestrator.create_model_import(name="external", model_path=model, info_path=info)["experiment_id"]
    )[0]

    def live_request(base, method, route, body=None):
        if route == "/health/ready":
            return {"status": "ready", "compute_enabled": True}
        if route == "/compute/status":
            return {"status": "ready", "queue": {"depth": 0, "capacity": 1}, "workers": [{
                "worker_id": "gpu-a", "status": "idle", "capabilities": {"actions": ["model_ingest"], "gpus": []},
            }]}
        if route == "/compute/jobs":
            return {"status": "queued", "worker_id": None}
        if route.endswith("/training-status"):
            return {"phase": "training", "epoch": 3, "available": True, "stale": False}
        raise AssertionError(route)

    monkeypatch.setattr(orchestrator, "_request", live_request)
    job = orchestrator.dispatch(specification["specification_id"], endpoint["endpoint_id"])
    with TestClient(create_app(orchestrator)) as client:
        response = client.get(f"/v1/jobs/{job['job_id']}/training-status")
        assert response.status_code == 404
        assert client.get("/v1/jobs/not-a-job/training-status").status_code == 404
    return

    def unavailable_request(base, method, route, body=None):
        if route.endswith("/training-status"):
            raise RuntimeError("oracle-serve returned 404: status snapshot not found")
        return live_request(base, method, route, body)

    monkeypatch.setattr(orchestrator, "_request", unavailable_request)
    status = orchestrator.job_training_status(job["job_id"])
    assert status["available"] is False
    assert status["stale"] is True
    assert status["job_status"] == "submitted"
    assert "no longer has this job" in status["message"]

    def starting_request(base, method, route, body=None):
        if route.endswith("/training-status"):
            return {"available": False, "message": "Training is starting."}
        return live_request(base, method, route, body)

    monkeypatch.setattr(orchestrator, "_request", starting_request)
    status = orchestrator.job_training_status(job["job_id"])
    assert status["available"] is False
    assert status["stale"] is False
    assert status["message"] == "Training is starting."


def test_job_training_status_exposes_last_persisted_progress_for_missing_worker_job(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    runs = workspace / "runs"
    runs.mkdir()
    orchestrator = Orchestrator(tmp_path / "orchestrator.sqlite", workspace_root=workspace, runs_root=runs)
    endpoint = orchestrator.register_compute_endpoint(name="local", base_url="http://oracle-serve:8100")
    with orchestrator._connection() as db:
        now = "2026-09-27T00:00:00+00:00"
        db.execute("""INSERT INTO experiments(experiment_id,name,description,status,plan_json,created_at,updated_at)
            VALUES('experiment', 'test', '', 'planned', '{}', ?, ?)""", (now, now))
        db.execute("""INSERT INTO run_specifications(specification_id,experiment_id,ordinal,name,action,parameters_json,resources_json,status,created_at,updated_at)
            VALUES('spec', 'experiment', 0, 'run', 'train', ?, '{}', 'dispatched', ?, ?)""", (json.dumps({"output": "recovery-run", "runs_dir": str(runs)}), now, now))
        db.execute("""INSERT INTO jobs(job_id,specification_id,oracle_serve_url,action,parameters_json,resources_json,status,submitted_at,updated_at,output_path)
            VALUES('missing-job', 'spec', 'http://oracle-serve:8100', 'train', ?, '{}', 'running', ?, ?, ?)""", (json.dumps({"output": "recovery-run", "runs_dir": str(runs)}), now, now, str(runs / "recovery-run")))
    run = runs / "recovery-run"
    run.mkdir()
    (run / "training-status.json").write_text(json.dumps({
        "state": "running", "epoch": 3, "total_epochs": 50, "batch": 42, "total_batches": 100,
        "updated_at": "2026-09-26T12:00:00Z", "input_path": "/not-disclosed",
    }), encoding="utf-8")
    monkeypatch.setattr(orchestrator, "_request", lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("oracle-serve returned 404: missing")))

    status = orchestrator.job_training_status("missing-job")

    assert status["available"] is False
    assert status["last_known"] is True
    assert status["recovery_action"] == "reconcile_stuck_jobs"
    assert status["snapshot"] == {"state": "running", "epoch": 3, "total_epochs": 50, "batch": 42, "total_batches": 100, "updated_at": "2026-09-26T12:00:00Z"}
    assert "no longer has this job" in status["message"]

    orchestrator._record_remote_job_unavailable(orchestrator.job("missing-job"), RuntimeError("oracle-serve returned 404: missing"))
    orchestrator._record_remote_job_unavailable(orchestrator.job("missing-job"), RuntimeError("oracle-serve returned 404: missing"))
    assert orchestrator.job("missing-job")["remote_status"] == "missing"
    assert [event["event_type"] for event in orchestrator.job_events("missing-job")] == ["remote_missing"]


def test_orchestrator_api_retires_path_based_model_import(tmp_path):
    from fastapi.testclient import TestClient
    from oracle_builder.orchestration.api import create_app

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    with TestClient(create_app(Orchestrator(tmp_path / "orchestrator.sqlite", workspace_root=workspace))) as client:
        created = client.post("/v1/model-imports", json={
            "name": "api-import", "model_path": "/old/external.keras", "info_path": "/old/external.toml",
        })
        assert created.status_code == 410
        assert "retired" in created.json()["detail"]


def test_successful_compute_is_validated_indexed_and_linked(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    model = workspace / "external.keras"
    model.write_bytes(b"placeholder")
    info = workspace / "external.toml"
    info.write_text("[product]\nname = 'External'\n")
    orchestrator = Orchestrator(
        tmp_path / "orchestrator.sqlite",
        workspace_root=workspace,
        artifact_root=tmp_path / "artifacts",
    )
    endpoint = orchestrator.register_compute_endpoint(name="local", base_url="http://oracle-serve:8100")
    experiment = orchestrator.create_model_import(name="external", model_path=model, info_path=info)
    specification = orchestrator.specifications(experiment["experiment_id"])[0]
    manifest = _create_sealed_product(specification["parameters"]["output"], info)

    def request(base, method, endpoint, body=None):
        if endpoint == "/health/ready":
            return {"status": "ready", "compute_enabled": True}
        if endpoint == "/compute/status":
            return {"status": "ready", "queue": {"depth": 0, "capacity": 10}, "workers": [{"worker_id": "gpu-a", "status": "idle", "capabilities": {"actions": ["model_ingest"], "gpus": []}}]}
        if method == "POST":
            return {"status": "queued", "worker_id": None}
        if endpoint.endswith("/events?after=0"):
            return {"events": [{
                "sequence": 1, "timestamp": "2026-08-11T00:00:00Z",
                "type": "completed", "message": "Job completed successfully",
                "data": {"output_path": specification["parameters"]["output"]},
            }]}
        return {
            "status": "succeeded", "worker_id": "gpu-a",
            "started_at": "2026-08-10T23:59:00Z",
            "finished_at": "2026-08-11T00:00:00Z", "error": None,
            "result": {"output_path": specification["parameters"]["output"], "exit_code": 0},
        }

    monkeypatch.setattr(orchestrator, "_request", request)
    job = orchestrator.dispatch(specification["specification_id"], endpoint["endpoint_id"])
    completed = orchestrator.reconcile_job(job["job_id"])

    assert completed["status"] == "indexed"
    assert completed["validation_status"] == "valid"
    assert completed["validation_report"]["artifact_id"] == manifest["artifact_id"]
    assert completed["artifact_id"] == manifest["artifact_id"]
    assert completed["artifact_path"] == specification["parameters"]["output"]
    assert orchestrator.specification(specification["specification_id"])["status"] == "indexed"
    assert [event["event_type"] for event in orchestrator.job_events(job["job_id"])] == [
        "completed", "status_changed", "validating", "artifact_indexed",
    ]


def test_dispatch_preflight_explains_missing_gpu_capacity(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    model = workspace / "external.keras"
    model.write_bytes(b"placeholder")
    info = workspace / "external.toml"
    info.write_text("[product]\nname = 'External'\n")
    orchestrator = Orchestrator(tmp_path / "orchestrator.sqlite", workspace_root=workspace, artifact_root=tmp_path / "artifacts")
    endpoint = orchestrator.register_compute_endpoint(name="cpu", base_url="http://compute:8100")
    experiment = orchestrator.create_model_import(name="external", model_path=model, info_path=info, resources={"gpu_count": 1})
    specification = orchestrator.specifications(experiment["experiment_id"])[0]

    def request(base, method, path, body=None):
        if path == "/health/ready":
            return {"status": "ready", "compute_enabled": True}
        return {"status": "ready", "queue": {"depth": 0, "capacity": 4}, "workers": [{"worker_id": "cpu", "status": "idle", "capabilities": {"actions": ["model_ingest"], "gpus": []}}]}

    monkeypatch.setattr(orchestrator, "_request", request)
    report = orchestrator.preflight(specification["specification_id"], endpoint["endpoint_id"])
    assert not report["ready"]
    assert "requests 1 GPU" in report["reasons"][0]


def test_file_explorer_stays_inside_allow_listed_root(tmp_path):
    workspace = tmp_path / "workspace"
    configs = workspace / "configs"
    configs.mkdir(parents=True)
    (configs / "baseline.toml").write_text("[run]\n")
    orchestrator = Orchestrator(tmp_path / "orchestrator.sqlite", browse_roots=[workspace])

    listing = orchestrator.files("root-1", "configs")
    assert listing["path"] == "configs"
    assert listing["entries"] == [{"name": "baseline.toml", "path": "configs/baseline.toml", "kind": "file", "size_bytes": 6}]
    try:
        orchestrator.files("root-1", "../")
    except ValueError as exc:
        assert "escapes" in str(exc)
    else:
        raise AssertionError("Explorer accepted a path outside its root")

    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        orchestrator.scan(outside)
    except ValueError as exc:
        assert "outside" in str(exc)
    else:
        raise AssertionError("Catalog scan accepted a root outside its allow list")

    invalid = workspace / "invalid-run"
    invalid.mkdir()
    (invalid / "artifact.json").write_text('{"artifact_schema":{"name":"oracle_builder_model_run","version":"1.0.0"},"artifact_id":"334a9730-d2e9-4802-8a8a-a7a660a3949d"}')
    report = orchestrator.scan(workspace)
    assert not report["artifacts"]
    assert "validation failed" in report["skipped"][0]["reason"]


def test_upload_api_stages_allowed_files_in_owned_artifact_root(tmp_path):
    from fastapi.testclient import TestClient
    from oracle_builder.orchestration.api import create_app

    artifact_root = tmp_path / "artifacts"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    with TestClient(create_app(Orchestrator(tmp_path / "orchestrator.sqlite", artifact_root=artifact_root, workspace_root=workspace))) as client:
        response = client.post("/v1/uploads/configs/baseline.toml", content=b"[run]\n")
        assert response.status_code == 201
        uploaded = response.json()
        assert uploaded["size_bytes"] == 6
        assert (artifact_root / "uploads" / "configs" / "baseline.toml").read_bytes() == b"[run]\n"
        assert client.post("/v1/uploads/configs/baseline.toml", content=b"[run]\n").status_code == 409
        assert client.post("/v1/uploads/configs/not-a-config.txt", content=b"x").status_code == 422


def test_typed_training_experiment_owns_dataset_path_and_materializes_seed_configs(tmp_path):
    import sqlite3
    from oracle_data_contracts.datasets.schema import initialize_database

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    dataset_path = workspace / "frozen.sqlite"
    with sqlite3.connect(dataset_path) as connection:
        initialize_database(connection, "classification")
        connection.execute("UPDATE dataset SET lifecycle='frozen', frozen_at='now'")
        connection.commit()
    config_path = workspace / "baseline.toml"
    config_path.write_text("""[run]
task = "classification"
model = "simple_cnn"

[data]
input_shape = [32, 32, 1]
""")
    orchestrator = Orchestrator(tmp_path / "orchestrator.sqlite", artifact_root=tmp_path / "artifacts", workspace_root=workspace)
    dataset = orchestrator.ingest_dataset(dataset_path)
    recipe = orchestrator.create_recipe(name="baseline", config_path=config_path)

    experiment = orchestrator.create_training_experiment(
        name="seed study", dataset_id=dataset["dataset_id"], recipe_ids=[recipe["recipe_id"]], seeds=[11, 12]
    )
    specifications = orchestrator.specifications(experiment["experiment_id"])
    assert [item["parameters"]["seed"] for item in specifications] == [11, 12]
    assert all(item["parameters"]["input"] == str(dataset_path) for item in specifications)
    assert all("runs_dir" in item["parameters"] for item in specifications)


def test_experiment_results_and_persisted_comparison_use_artifact_metrics(tmp_path):
    import sqlite3
    from oracle_data_contracts.datasets.schema import initialize_database

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    dataset_path = workspace / "frozen.sqlite"
    with sqlite3.connect(dataset_path) as connection:
        initialize_database(connection, "classification")
        connection.execute("UPDATE dataset SET lifecycle='frozen', frozen_at='now'")
        connection.commit()
    config_path = workspace / "baseline.toml"
    config_path.write_text('[run]\ntask="classification"\nmodel="simple_cnn"\n[data]\ninput_shape=[4]\n')
    orchestrator = Orchestrator(tmp_path / "orchestrator.sqlite", workspace_root=workspace, artifact_root=tmp_path / "artifacts")
    dataset = orchestrator.ingest_dataset(dataset_path)
    recipe = orchestrator.create_recipe(name="baseline", config_path=config_path)
    experiment = orchestrator.create_training_experiment(name="comparison study", dataset_id=dataset["dataset_id"], recipe_ids=[recipe["recipe_id"]], seeds=[1, 2])
    specifications = orchestrator.specifications(experiment["experiment_id"])
    artifact_ids = []
    for index, specification in enumerate(specifications):
        path = specification["parameters"]["runs_dir"] + "/" + specification["parameters"]["output"]
        manifest = _create_sealed_product(
            Path(path), specification["parameters"]["config"],
            artifact_type="model_run", dataset_fingerprint=dataset["fingerprint_sha256"],
            metrics={"accuracy": 0.8 + index * 0.1, "balanced_accuracy": 0.75 + index * 0.1, "macro_f1": 0.7 + index * 0.1},
            detailed_evidence=index == 0,
        )
        orchestrator.scan(path)
        artifact_ids.append(manifest["artifact_id"])
        with orchestrator._connection() as db:
            db.execute("UPDATE run_specifications SET artifact_id=?, status='indexed' WHERE specification_id=?", (manifest["artifact_id"], specification["specification_id"]))

    results = orchestrator.experiment_results(experiment["experiment_id"])
    assert results["summary"]["indexed"] == 2
    assert results["comparison"]["compatible"]
    assert results["candidates"][1]["artifact"]["primary_metrics"]["accuracy"] == 0.9

    evidence = orchestrator.artifact_evidence(artifact_ids[0])
    assert evidence["classification"]["confusion_matrix"]["matrix"] == [[8, 2], [1, 9]]
    assert evidence["classification"]["per_class_metrics"][0]["class_name"] == "copepod"
    assert evidence["availability"]["confusion_matrix"]
    assert evidence["media"][0]["kind"] == "figure"

    comparison = orchestrator.create_comparison(name="seed comparison", artifact_ids=artifact_ids)
    assert comparison["selection"]["artifact_ids"] == artifact_ids
    assert "accuracy" in comparison["protocol"]["common_metrics"]

    incompatible = _create_sealed_product(
        tmp_path / "artifacts" / "runs" / "other-dataset", config_path,
        artifact_type="model_run", dataset_fingerprint="b" * 64,
        metrics={"accuracy": 0.95, "balanced_accuracy": 0.9, "macro_f1": 0.9},
    )
    orchestrator.scan(tmp_path / "artifacts" / "runs" / "other-dataset")
    with pytest.raises(ValueError, match="different dataset revision"):
        orchestrator.create_comparison(name="invalid", artifact_ids=[artifact_ids[0], incompatible["artifact_id"]])

    # Manual groups preserve the user's relationship even when protocols differ;
    # compatibility is advice for interpreting the resulting metric matrix.
    group = orchestrator.create_comparison_group(
        name="baseline versus candidate",
        relationship_label="ablation",
        baseline_artifact_id=artifact_ids[0],
        members=[
            {"artifact_id": artifact_ids[0], "relationship_label": "baseline"},
            {"artifact_id": incompatible["artifact_id"], "relationship_label": "candidate", "note": "new data"},
        ],
    )
    assert not group["compatibility"]["compatible"]
    assert group["members"][1]["note"] == "new data"
    assert group["metrics"]["matrix"][1]["values"]["accuracy"]["delta"] == pytest.approx(0.15)
    assert len(orchestrator.artifact_catalog()) == 3

    from fastapi.testclient import TestClient
    from oracle_builder.orchestration.api import create_app
    with TestClient(create_app(orchestrator)) as client:
        assert client.get(f"/v1/experiments/{experiment['experiment_id']}/results").json()["summary"]["indexed"] == 2
        detail = client.get(f"/v1/artifacts/{artifact_ids[0]}/evidence")
        assert detail.status_code == 200
        media = client.get(f"/v1/artifacts/{artifact_ids[0]}/evidence/files/figures/confusion_matrix.png")
        assert media.status_code == 200
        assert media.content == b"png-evidence"
        assert client.get(f"/v1/artifacts/{artifact_ids[0]}/evidence/files/../artifact.json").status_code in {404, 422}
        saved = client.post("/v1/comparisons", json={"name": "API comparison", "artifact_ids": artifact_ids})
        assert saved.status_code == 201
        assert len(client.get("/v1/comparisons").json()["comparisons"]) == 2


def test_dataset_previews_and_artifact_inspector_are_bounded(tmp_path):
    import sqlite3
    from fastapi.testclient import TestClient
    from oracle_builder.data.sqlite_dataset import create_synthetic_classification
    from oracle_builder.orchestration.api import create_app

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "source.toml").write_text("[run]\ntask = 'classification'\n")
    dataset_path = workspace / "samples.sqlite"
    create_synthetic_classification(dataset_path, n=3, shape=(12, 12, 1))
    with sqlite3.connect(dataset_path) as db:
        db.execute("UPDATE dataset SET lifecycle='frozen'")
        db.commit()
    orchestrator = Orchestrator(
        tmp_path / "orchestrator.sqlite", workspace_root=workspace,
        artifact_root=tmp_path / "artifacts",
    )
    dataset = orchestrator.ingest_dataset(dataset_path)
    detail = orchestrator.dataset_detail(dataset["dataset_id"])
    assert detail["counts"]["items"] == 3
    previews = orchestrator.dataset_previews(dataset["dataset_id"], limit=2)
    assert previews["total"] == 3
    assert len(previews["items"]) == 2
    assert orchestrator.dataset_preview_image(dataset["dataset_id"], previews["items"][0]["item_id"]).startswith(b"\xff\xd8")

    artifact = _create_sealed_product(
        tmp_path / "artifacts" / "artifact", workspace / "source.toml", artifact_type="model_run",
        metrics={"accuracy": 0.9}, dataset_fingerprint=dataset["fingerprint_sha256"],
    )
    orchestrator.scan(tmp_path / "artifacts" / "artifact")
    # These inspector-only fixtures are intentionally added after the sealed
    # artifact has been catalogued; production runs seal them before scanning.
    (tmp_path / "artifacts" / "artifact" / "metrics" / "history.csv").write_text("epoch,loss,accuracy\n0,1.0,0.5\n1,0.5,0.9\n")
    (tmp_path / "artifacts" / "artifact" / "model" / "model_summary.txt").write_text("Model: test\n")
    performance = {"batch_size": 8, "benchmark": {"approximate_sample_latency_ms": 1.25}}
    (tmp_path / "artifacts" / "artifact" / "evaluation" / "performance.json").write_text(json.dumps(performance))
    assert orchestrator.artifact_history(artifact["artifact_id"])["columns"] == ["epoch", "loss", "accuracy"]
    assert orchestrator.artifact_detail(artifact["artifact_id"])["architecture"]["available"]
    with TestClient(create_app(orchestrator)) as client:
        assert client.get(f"/v1/datasets/{dataset['dataset_id']}/detail").status_code == 200
        assert client.get(f"/v1/datasets/{dataset['dataset_id']}/previews/{previews['items'][0]['item_id']}").headers["content-type"] == "image/jpeg"
        assert client.get(f"/v1/artifacts/{artifact['artifact_id']}/history").json()["rows"][1]["accuracy"] == 0.9
        detail_payload = client.get(f"/v1/artifacts/{artifact['artifact_id']}/detail").json()
        assert detail_payload["performance"] == performance
        assert detail_payload["latest_training_epoch"] == {"epoch": 1, "loss": 0.5, "accuracy": 0.9}


def test_model_catalog_tags_and_versioned_v2_drafts(tmp_path):
    from oracle_builder.data.sqlite_dataset import create_synthetic_classification

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = workspace / "source.toml"
    source.write_text("[run]\ntask = 'classification'\n")
    artifact_root = tmp_path / "artifacts"
    orchestrator = Orchestrator(tmp_path / "orchestrator.sqlite", workspace_root=workspace, artifact_root=artifact_root)
    artifact = _create_sealed_product(artifact_root / "baseline", source, metrics={"macro_f1": 0.81})
    orchestrator.scan(artifact_root / "baseline")

    tags = orchestrator.set_artifact_tags(artifact["artifact_id"], ["baseline", "reviewed"])
    assert [tag["name"] for tag in tags] == ["baseline", "reviewed"]
    catalog = orchestrator.artifact_catalog_query(filters={"tag": "baseline"})
    assert catalog["total"] == 1
    assert catalog["artifacts"][0]["artifact_id"] == artifact["artifact_id"]
    assert catalog["artifacts"][0]["macro_f1"] == 0.81
    assert catalog["artifacts"][0]["classifier_type"] == "linear"
    assert catalog["artifacts"][0]["artifact_size_bytes"] > 0
    assert catalog["artifacts"][0]["created_at"]
    assert orchestrator.artifact_catalog_query(filters={"artifact_size_bytes": {"gte": 1}}, sort="artifact_size_bytes")["total"] == 1
    assert orchestrator.artifact_detail(artifact["artifact_id"])["facts"]["macro_f1"] == 0.81
    assert {"stem_size", "artifact_size_bytes", "epochs", "parameter_count", "accuracy", "created_at"} <= {field["key"] for field in orchestrator.artifact_filter_schema()["fields"]}

    dataset_path = orchestrator.datasets_root / "samples.sqlite"
    create_synthetic_classification(dataset_path, n=4, shape=(8, 8, 1), classes=2)
    dataset = orchestrator.ingest_dataset(dataset_path)
    with orchestrator._connection() as db:
        db.execute("UPDATE datasets SET name='Arctic samples' WHERE dataset_id=?", (dataset["dataset_id"],))
        db.execute("UPDATE artifact_facts SET training_set=? WHERE artifact_id=?", (dataset["dataset_id"], artifact["artifact_id"]))
    schema = {field["key"]: field for field in orchestrator.artifact_filter_schema()["fields"]}
    assert schema["training_set"]["options"] == [{"value": dataset["dataset_id"], "label": "Arctic samples"}]
    assert schema["tag"]["options"] == [{"value": "baseline", "label": "baseline"}, {"value": "reviewed", "label": "reviewed"}]
    assert orchestrator.artifact_catalog_query(filters={"search": "ARCTIC reviewed", "classifier_type": "linear"})["total"] == 1
    assert orchestrator.artifact_catalog_query(filters={"search": "arctic"})["artifacts"][0]["dataset_name"] == "Arctic samples"
    assert orchestrator.artifact_catalog_query(filters={"search": "ARCTIC reviewed", "classifier_type": "other"})["total"] == 0
    assert orchestrator.artifact_catalog_query(filters={"search": "%"})["total"] == 0

    draft = orchestrator.create_model_draft(name="V2 baseline")
    assert draft["architecture"]["version"] == 2
    assert orchestrator.validate_model_draft(draft["draft_id"])["valid"]
    revised = orchestrator.update_model_draft(draft["draft_id"], name="V2 baseline revised")
    assert revised["revision"] == 2


def test_model_run_rename_survives_scan_without_changing_sealed_artifact(tmp_path):
    from fastapi.testclient import TestClient
    from oracle_builder.orchestration.api import create_app

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = workspace / "source.toml"
    source.write_text("[run]\ntask = 'classification'\n")
    root = tmp_path / "artifacts" / "baseline"
    orchestrator = Orchestrator(tmp_path / "orchestrator.sqlite", workspace_root=workspace, artifact_root=root.parent)
    artifact = _create_sealed_product(root, source)
    artifact_id = artifact["artifact_id"]
    original_manifest = (root / "artifact.json").read_bytes()
    orchestrator.scan(root)

    with TestClient(create_app(orchestrator)) as client:
        response = client.patch(f"/v1/artifacts/{artifact_id}", json={"name": "  Best baseline  "})
        assert response.status_code == 200, response.text
        assert response.json()["name"] == "Best baseline"
        assert client.patch(f"/v1/artifacts/{artifact_id}", json={"name": "   "}).status_code == 422
        assert client.patch("/v1/artifacts/missing", json={"name": "New name"}).status_code == 404
        assert client.get(f"/v1/artifacts/{artifact_id}/detail").json()["artifact"]["name"] == "Best baseline"
        assert client.post("/v1/artifacts/catalog/query", json={"filters": {"search": "Best baseline"}}).json()["total"] == 1

    orchestrator.scan(root)
    assert orchestrator.artifact(artifact_id)["name"] == "Best baseline"
    assert (root / "artifact.json").read_bytes() == original_manifest


def test_catalog_reindex_backfills_metadata_with_provenance_without_writing_artifact(tmp_path):
    from fastapi.testclient import TestClient
    from oracle_builder.orchestration.api import create_app

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = workspace / "source.toml"
    source.write_text("[run]\ntask = 'classification'\n")
    artifact_root = tmp_path / "artifacts"
    orchestrator = Orchestrator(tmp_path / "orchestrator.sqlite", workspace_root=workspace, artifact_root=artifact_root)
    artifact = _create_sealed_product(artifact_root / "legacy", source, metrics={})
    orchestrator.scan(artifact_root / "legacy")
    root = artifact_root / "legacy"
    before = (root / "artifact.json").read_bytes()
    (root / "config").mkdir(exist_ok=True)
    (root / "config" / "resolved.json").write_text(json.dumps({"training": {"epochs": 12}, "data": {"num_classes": 4}}))
    (root / "metrics").mkdir(exist_ok=True)
    (root / "metrics" / "history.csv").write_text("epoch,val_loss,val_accuracy,macro_f1\n0,1.0,0.5,0.6\n11,0.2,0.9,0.8\n")
    (root / "model").mkdir(exist_ok=True)
    (root / "model" / "model_summary.txt").write_text("Total params: 1,234\nTrainable params: 1,200\n")

    report = orchestrator.reindex_artifact_catalog([artifact["artifact_id"]])
    assert report == {"requested": [artifact["artifact_id"]], "refreshed": [artifact["artifact_id"]], "missing": [], "skipped": [], "artifact_files_changed": False}
    assert (root / "artifact.json").read_bytes() == before
    facts = orchestrator.artifact_detail(artifact["artifact_id"])["facts"]["facts"]
    assert facts["epochs"] == 12
    assert facts["parameter_count"] == 1234
    assert facts["accuracy"] == 0.9
    assert facts["field_sources"]["epochs"] == {"source": "resolved_config", "status": "recorded"}
    assert facts["field_sources"]["accuracy"] == {"source": "training_history", "status": "inferred", "split": "validation"}
    assert facts["field_sources"]["macro_f1"] == {"source": "training_history", "status": "inferred", "split": "train"}
    with TestClient(create_app(orchestrator)) as client:
        response = client.post("/v1/artifacts/catalog:reindex", json={"artifact_ids": [artifact["artifact_id"], "not-a-real-artifact"]})
        assert response.status_code == 200
        assert response.json()["missing"] == ["not-a-real-artifact"]


@pytest.mark.parametrize(
    ("architecture", "preset", "variant"),
    [
        ("resnet", "resnet18", "resnet18"), ("resnet18", "resnet18", "resnet18"),
        ("resnet34", "resnet34", "resnet34"), ("resnet50", "resnet50", "resnet50"),
        ("resnet101", "resnet101", "resnet101"), ("resnet152", "resnet152", "resnet152"),
        ("densenet", "densenet121", "densenet121"), ("densenet121", "densenet121", "densenet121"),
        ("densenet169", "densenet169", "densenet169"), ("densenet201", "densenet201", "densenet201"),
        ("efficientnet", "efficientnet_b0", "efficientnet_b0"), ("efficientnet_b0", "efficientnet_b0", "efficientnet_b0"),
        ("efficientnet_b7", "efficientnet_b7", "efficientnet_b7"),
        ("efficientnet_v2", "efficientnet_v2_b0", "efficientnet_v2_b0"),
        ("efficientnetv2", "efficientnet_v2_b0", "efficientnet_v2_b0"),
        ("efficientnetv2_b3", "efficientnet_v2_b3", "efficientnet_v2_b3"),
        ("efficientnet_v2_s", "efficientnet_v2_s", "efficientnet_v2_s"),
        ("efficientnet_v2_m", "efficientnet_v2_m", "efficientnet_v2_m"),
        ("efficientnet_v2_l", "efficientnet_v2_l", "efficientnet_v2_l"),
        ("convnext", "convnext_tiny", "convnext_tiny"), ("convnext_small", "convnext_small", "convnext_small"),
        ("mobilenet", "mobilenet_v3_small", "mobilenet_v3_small"), ("mobilenet_v3_large", "mobilenet_v3_large", "mobilenet_v3_large"),
    ],
)
def test_model_setup_routes_families_and_aliases_to_explicit_v2_variant_presets(tmp_path, architecture, preset, variant):
    orchestrator = Orchestrator(tmp_path / "orchestrator.sqlite", workspace_root=tmp_path)

    setup = orchestrator.model_setup(architecture)

    assert orchestrator._architecture_config_path(architecture).name == f"{preset}.toml"
    assert setup["config"]["architecture"]["version"] == 2
    # Model setup exposes the runtime translation of a V2 document: the
    # builder receives a family plus the selected concrete variant.
    assert setup["config"]["run"]["model"] == setup["config"]["encoder"]["family"]
    assert setup["config"]["model"]["variant"] == variant


@pytest.mark.parametrize(
    "architecture",
    sorted(MODEL_REGISTRY),
)
def test_every_registered_architecture_has_a_setup_recipe(tmp_path, architecture):
    orchestrator = Orchestrator(tmp_path / "orchestrator.sqlite", workspace_root=tmp_path)

    setup = orchestrator.model_setup(architecture)

    assert orchestrator._architecture_config_path(architecture).is_file()
    assert setup["config"]["architecture"]["version"] == 2


def test_configuration_schema_and_planning_derive_class_count_from_frozen_dataset(tmp_path):
    import sqlite3

    from oracle_builder.config import load_toml
    from oracle_builder.data.sqlite_dataset import create_synthetic_classification

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    dataset_path = workspace / "three_classes.sqlite"
    create_synthetic_classification(dataset_path, n=9, shape=(12, 12, 1), classes=3)
    with sqlite3.connect(dataset_path) as db:
        db.execute("UPDATE dataset SET lifecycle='frozen'")
        db.commit()
    orchestrator = Orchestrator(tmp_path / "orchestrator.sqlite", workspace_root=workspace, artifact_root=tmp_path / "artifacts")
    dataset = orchestrator.ingest_dataset(dataset_path)
    schema = orchestrator.configuration_schema()
    assert schema["defaults"]["architecture"]["version"] == 2
    assert "output" in schema["groups"]

    draft = orchestrator.create_model_draft(name="Provisional count", config={
        "data": {"input_shape": [12, 12, 1], "num_classes": 99},
        "training": {"loss": "sparse_categorical_crossentropy"},
    })
    experiment = orchestrator.plan_draft_training(draft["draft_id"], name="derived classes", dataset_id=dataset["dataset_id"])
    specification = orchestrator.specifications(experiment["experiment_id"])[0]
    sealed_config = load_toml(specification["parameters"]["config"])
    assert sealed_config["data"]["num_classes"] == 3


def test_v2_model_definitions_are_template_based_versioned_and_pinned(tmp_path):
    orchestrator = Orchestrator(tmp_path / "orchestrator.sqlite", workspace_root=Path.cwd())
    template = next(item for item in orchestrator.model_definition_templates() if item["template_id"] == "resnet18")
    assert template["config"]["architecture"]["version"] == 2
    definition = orchestrator.create_model_definition(name="exp001-resnet-128", template_id="resnet18")
    assert "model" not in definition["config"]
    assert "model" not in definition["config"]["run"]
    assert definition["revision"] == 1
    assert definition["template_id"] == "resnet18"
    assert "pretraining" not in definition["config"]

    duplicate = orchestrator.duplicate_model_definition(definition["definition_id"], revision=1, lineage_kind="sensitivity")
    assert duplicate["name"] == "exp001-resnet-128 V.2"
    assert duplicate["parent_definition_id"] == definition["definition_id"]
    assert duplicate["parent_revision"] == 1
    assert duplicate["lineage_kind"] == "sensitivity"

    sequential_duplicate = orchestrator.duplicate_model_definition(duplicate["definition_id"])
    assert sequential_duplicate["name"] == "exp001-resnet-128 V.3"
    # An already-used later version is skipped deterministically, including
    # when the copy originates from the unversioned parent.
    orchestrator.create_model_definition(name="exp001-resnet-128 V.4", template_id="resnet18")
    skipped_duplicate = orchestrator.duplicate_model_definition(definition["definition_id"])
    assert skipped_duplicate["name"] == "exp001-resnet-128 V.5"
    assert skipped_duplicate["parent_definition_id"] == definition["definition_id"]
    assert skipped_duplicate["parent_revision"] == 1
    assert skipped_duplicate["lineage_kind"] == "duplicate"

    with pytest.raises(ValueError, match="name already exists"):
        orchestrator.create_model_definition(name="EXP001-RESNET-128", template_id="resnet18")
    independently_named = orchestrator.create_model_definition(name="another definition", template_id="resnet18")
    with pytest.raises(ValueError, match="name already exists"):
        orchestrator.update_model_definition(
            independently_named["definition_id"],
            expected_revision=1,
            name=definition["name"],
        )

    revised = orchestrator.update_model_definition(definition["definition_id"], expected_revision=1, name="exp001 revised", config=definition["config"])
    assert revised["revision"] == 2
    assert len(orchestrator.model_definition_revisions(definition["definition_id"])) == 2
    with pytest.raises(ValueError, match="revision conflict"):
        orchestrator.update_model_definition(definition["definition_id"], expected_revision=1, config=definition["config"])


def test_first_class_ssl_and_mask_refinement_templates_are_strict_v2(tmp_path):
    """The product task templates must be usable without V1 authoring keys."""
    orchestrator = Orchestrator(tmp_path / "orchestrator.sqlite", workspace_root=Path.cwd())
    templates = {item["template_id"]: item for item in orchestrator.model_definition_templates()}

    ssl = templates["ssl_embedding_resnet18"]
    assert ssl["task"] == "embedding"
    assert ssl["config"]["self_supervised"]["enabled"] is True
    assert ssl["config"]["self_supervised"]["method"] == "simclr"
    assert ssl["config"]["encoder"] == {"family": "resnet", "variant": "resnet18"}

    for template_id, encoder in {
        "ssl_embedding_resnet34": {"family": "resnet", "variant": "resnet34"},
        "ssl_embedding_resnet50": {"family": "resnet", "variant": "resnet50"},
        "ssl_embedding_densenet121": {"family": "densenet", "variant": "densenet121"},
        "ssl_embedding_efficientnet_b0": {"family": "efficientnet", "variant": "efficientnet_b0"},
    }.items():
        assert templates[template_id]["task"] == "embedding"
        assert templates[template_id]["model"] == encoder["family"]
        assert templates[template_id]["variant"] == encoder["variant"]
        assert templates[template_id]["config"]["self_supervised"]["enabled"] is True

    mask = templates["mask_refinement_unet"]
    assert mask["task"] == "segmentation"
    assert mask["config"]["encoder"] == {"family": "unet", "variant": "unet"}
    assert mask["config"]["data"]["output_shape"] == [256, 256, 1]
    assert mask["config"]["training"]["segmentation_target"] == "candidate_delta"

    for template_id, template in (("ssl_embedding_resnet18", ssl), ("mask_refinement_unet", mask)):
        definition = orchestrator.create_model_definition(
            name=f"first-class {template_id}", template_id=template_id
        )
        assert definition["config"] == template["config"]
        assert "model" not in definition["config"]
        assert "model" not in definition["config"]["run"]
        assert "pretraining" not in definition["config"]

    # The queued artifact remains an authoring V2 document; runtime aliases
    # are introduced only by resolve_config on the compute worker.
    sealed_mask = orchestrator._definition_queue_config(
        orchestrator.create_model_definition(
            name="queued mask refinement", template_id="mask_refinement_unet"
        ),
        {"path": str(tmp_path / "not-read-for-segmentation.sqlite")},
    )
    assert sealed_mask["run"]["task"] == "segmentation"
    assert "model" not in sealed_mask
    assert "model" not in sealed_mask["run"]
    assert "pretraining" not in sealed_mask


def test_validated_queue_seals_definition_and_requires_explicit_start(tmp_path, monkeypatch):
    import sqlite3

    from oracle_builder.data.sqlite_dataset import create_synthetic_classification

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    dataset_path = workspace / "frozen.sqlite"
    create_synthetic_classification(dataset_path, n=9, shape=(16, 16, 1), classes=3)
    with sqlite3.connect(dataset_path) as db:
        db.execute("UPDATE dataset SET lifecycle='frozen'")
        db.commit()
    orchestrator = Orchestrator(tmp_path / "orchestrator.sqlite", workspace_root=workspace, artifact_root=tmp_path / "artifacts")
    dataset = orchestrator.ingest_dataset(dataset_path)
    endpoint = orchestrator.register_compute_endpoint(name="local", base_url="http://oracle-serve:8100")
    definition = orchestrator.create_model_definition(name="exp001-resnet-128", template_id="resnet18")
    assert "epochs" not in definition["config"]["training"]
    assert "epochs" not in definition["config"]["self_supervised"]
    requests = []

    def request(base, method, route, body=None, *, timeout_seconds=15):
        requests.append((base, method, route, body, timeout_seconds))
        if route == "/health/ready":
            return {"status": "ready", "compute_enabled": True}
        if route == "/compute/status":
            return {"status": "ready", "queue": {"depth": 0, "capacity": 10}, "workers": [{"worker_id": "gpu-a", "status": "idle", "capabilities": {"actions": ["train"], "gpus": [{"id": "0"}]}}]}
        if route == "/compute/batch-size-tune":
            assert body["resources"] == {"gpu_count": 1, "gpu_ids": ["0"]}
            assert body["parameters"]["maximum_batch_size"] == 64
            return {
                "ready": True, "probe_kind": "representative_forward_backward",
                "recommended_batch_size": 24, "largest_verified_batch_size": 32,
                "safety_factor": 0.8,
            }
        if route == "/compute/preflight":
            return {"ready": True, "reasons": [], "vram": {"verified": True}}
        if route == "/compute/jobs":
            return {"status": "queued", "worker_id": "gpu-a"}
        raise AssertionError(route)

    monkeypatch.setattr(orchestrator, "_request", request)
    queued = orchestrator.validate_and_queue_model_definition(
        definition["definition_id"], name="exp001 on frozen", dataset_id=dataset["dataset_id"], endpoint_id=endpoint["endpoint_id"], resources={"gpu_count": 1, "gpu_ids": ["0"]}, batch_size_mode="auto", maximum_batch_size=64, epochs=7,
    )
    assert queued["status"] == "ready"
    assert queued["start_authorized"] is False
    assert queued["batch_size"] == 24
    assert queued["epochs"] == 7
    assert queued["resources"] == {"gpu_count": 1, "gpu_ids": ["0"]}
    batch_tune_requests = [item for item in requests if item[2] == "/compute/batch-size-tune"]
    assert batch_tune_requests[0][4] == 930
    preflight_requests = [body for _, _, route, body, _ in requests if route == "/compute/preflight"]
    assert preflight_requests[0]["resources"] == {"gpu_count": 1, "gpu_ids": ["0"]}
    assert not any(route == "/compute/jobs" for _, _, route, _, _ in requests)
    assert Path(queued["resolved_toml_path"]).is_file()
    sealed = load_toml(queued["resolved_toml_path"])
    assert sealed["data"]["batch_size"] == 24
    assert sealed["training"]["epochs"] == 7
    assert sealed["distribution"]["strategy"] == "single"

    overridden = orchestrator.update_queued_run_batch_size(queued["queued_run_id"], batch_size=12)
    assert overridden["batch_size"] == 12
    assert overridden["batch_execution"]["mode"] == "manual_override"
    assert overridden["batch_execution"]["auto_tuned_batch_size"] == 24
    assert load_toml(queued["resolved_toml_path"])["data"]["batch_size"] == 12
    assert "epochs" not in orchestrator.model_definition(definition["definition_id"])["config"]["training"]

    started = orchestrator.authorize_queued_runs(queued_run_ids=[queued["queued_run_id"]], endpoint_id=endpoint["endpoint_id"])
    assert started["dispatched"]
    assert any(route == "/compute/jobs" for _, _, route, _, _ in requests)
    with pytest.raises(ValueError, match="before the run is authorized"):
        orchestrator.update_queued_run_batch_size(queued["queued_run_id"], batch_size=8)

    job_id = started["dispatched"][0]["job_id"]
    with orchestrator._connection() as db:
        db.execute("UPDATE jobs SET status='failed' WHERE job_id=?", (job_id,))
        db.execute("UPDATE queued_runs SET status='failed' WHERE queued_run_id=?", (queued["queued_run_id"],))
    orchestrator._record_event(job_id, "log", "ResourceExhaustedError: OOM during training", {})

    cleared = orchestrator.archive_terminal_queued_run(queued["queued_run_id"])

    assert cleared == {"queued_run_id": queued["queued_run_id"], "archived": True, "job_id": job_id}
    assert queued["queued_run_id"] not in {item["queued_run_id"] for item in orchestrator.queued_runs()}
    assert [event["event_type"] for event in orchestrator.job_events(job_id)][-2:] == ["log", "queue_cleared"]

    with pytest.raises(ValueError, match="pinned"):
        orchestrator.delete_model_definition(definition["definition_id"])
    unused = orchestrator.create_model_definition(name="unused definition", template_id="resnet18")
    assert orchestrator.delete_model_definition(unused["definition_id"])["deleted"] is True
    assert orchestrator.model_definition(unused["definition_id"]) is None


def _seed_scheduler_queue(orchestrator, endpoint_id, resources_list):
    """Insert minimal sealed rows; scheduler tests do not need model building."""
    import sqlite3
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc).isoformat()
    # Foreign keys are exercised by the validation workflow tests above.  This
    # focused scheduler fixture keeps the setup independent of config files.
    with sqlite3.connect(orchestrator.database) as db:
        for ordinal, resources in enumerate(resources_list):
            queue_id, spec_id = f"scheduler-queue-{ordinal}", f"scheduler-spec-{ordinal}"
            db.execute("""INSERT INTO queued_runs (
                queued_run_id,definition_id,definition_revision,dataset_id,name,description,
                specification_id,resolved_toml_path,resolved_toml_sha256,resources_json,
                initialization_json,preflight_endpoint_id,preflight_status,preflight_report_json,
                status,start_authorized,priority,created_at,updated_at
            ) VALUES (?, 'definition', 1, 'dataset', ?, '', ?, 'sealed.toml', 'digest', ?, '{}', ?, 'valid', '{}', 'ready', 1, 0, ?, ?)""",
                (queue_id, queue_id, spec_id, json.dumps(resources), endpoint_id, now, now),
            )
    return [f"scheduler-queue-{index}" for index in range(len(resources_list))]


def test_queue_actions_expose_latest_job_and_allow_clearing_completed_verification(tmp_path):
    orchestrator = Orchestrator(tmp_path / "queue.sqlite", workspace_root=tmp_path)
    endpoint = orchestrator.register_compute_endpoint(name="queue", base_url="http://queue-serve")
    [queue_id] = _seed_scheduler_queue(orchestrator, endpoint["endpoint_id"], [{"gpu_count": 0}])
    now = "2026-01-01T00:00:00+00:00"
    with orchestrator._connection() as db:
        db.execute("UPDATE queued_runs SET start_authorized=0 WHERE queued_run_id=?", (queue_id,))
        db.execute(
            """INSERT INTO jobs(job_id,oracle_serve_url,action,parameters_json,resources_json,
               work_unit_json,queued_run_id,status,submitted_at,updated_at)
               VALUES(?,?,?,?,?,?,?,?,?,?)""",
            ("verification-job", "pull://queue", "train", "{}", "{}",
             json.dumps({"parameters": {"queue_execution": {"phase": "verify"}}}),
             queue_id, "completed", now, now),
        )

    queued = orchestrator.queued_run(queue_id)
    assert queued["latest_job_id"] == "verification-job"
    assert queued["latest_job_status"] == "completed"
    assert queued["latest_job_resumable"] is False
    assert queued["can_edit"] is True
    assert queued["can_clear"] is True

    with orchestrator._connection() as db:
        db.execute(
            "UPDATE jobs SET status='running', work_unit_json=? WHERE job_id='verification-job'",
            (json.dumps({"parameters": {"execution_segment": {"phase": "train"}}}),),
        )
    running = orchestrator.queued_run(queue_id)
    assert running["latest_job_resumable"] is True
    assert running["can_edit"] is False
    assert running["can_clear"] is False
    with pytest.raises(ValueError, match="finished or failed"):
        orchestrator.archive_terminal_queued_run(queue_id)

    with orchestrator._connection() as db:
        db.execute("UPDATE jobs SET status='completed' WHERE job_id='verification-job'")
    assert orchestrator.archive_terminal_queued_run(queue_id)["archived"] is True


def test_historical_job_does_not_block_clearing_cancelled_queue_row(tmp_path):
    orchestrator = Orchestrator(tmp_path / "queue.sqlite", workspace_root=tmp_path)
    endpoint = orchestrator.register_compute_endpoint(name="queue", base_url="http://queue-serve")
    [queue_id] = _seed_scheduler_queue(orchestrator, endpoint["endpoint_id"], [{"gpu_count": 0}])
    now = "2026-01-01T00:00:00+00:00"
    with orchestrator._connection() as db:
        db.execute("UPDATE queued_runs SET status='cancelled' WHERE queued_run_id=?", (queue_id,))
        db.execute(
            """INSERT INTO jobs(job_id,oracle_serve_url,action,parameters_json,resources_json,
               queued_run_id,status,submitted_at,updated_at)
               VALUES(?,?,?,?,?,?,?,?,?)""",
            ("historical-job", "http://retired-worker", "train", "{}", "{}", queue_id, "historical", now, now),
        )

    queued = orchestrator.queued_run(queue_id)
    assert queued["latest_job_status"] == "historical"
    assert queued["can_clear"] is True
    assert orchestrator.archive_terminal_queued_run(queue_id)["archived"] is True


def _scheduler_endpoint(endpoint_id, *, workers=2, gpu_leases=None, cpu_capacity=8, cpu_in_use=0):
    return {
        "endpoint_id": endpoint_id, "base_url": "http://scheduler-serve", "enabled": True, "status": "ready",
        "workers": [{"worker_id": f"w{index}", "status": "idle", "capabilities": {"actions": ["train"], "gpus": [{"id": "0"}, {"id": "1"}]}} for index in range(workers)],
        "queue": {"resources": {"worker_slots": workers, "cpu_capacity": cpu_capacity, "cpu_in_use": cpu_in_use, "gpu_leases": gpu_leases or []}},
    }


def test_scheduler_fills_multiple_compatible_authorized_runs(tmp_path, monkeypatch):
    orchestrator = Orchestrator(tmp_path / "scheduler.sqlite", workspace_root=tmp_path)
    endpoint = orchestrator.register_compute_endpoint(name="scheduler", base_url="http://scheduler-serve")
    queue_ids = _seed_scheduler_queue(orchestrator, endpoint["endpoint_id"], [{"gpu_count": 1, "gpu_ids": ["0"]}, {"gpu_count": 1, "gpu_ids": ["1"]}])
    monkeypatch.setattr(orchestrator, "refresh_compute_endpoint", lambda _id: _scheduler_endpoint(endpoint["endpoint_id"]))
    monkeypatch.setattr(orchestrator, "specification", lambda spec_id: {"specification_id": spec_id, "action": "train", "parameters": {}, "resources": {"gpu_count": 1, "gpu_ids": ["0"] if spec_id.endswith("0") else ["1"]}})
    monkeypatch.setattr(orchestrator, "_request", lambda *_args, **_kwargs: {"ready": True, "reasons": []})
    dispatched = []
    def dispatch(spec_id, _endpoint_id):
        job = {"job_id": f"job-{spec_id}", "specification_id": spec_id}
        dispatched.append(job)
        return job
    monkeypatch.setattr(orchestrator, "dispatch", dispatch)

    assert len(orchestrator.schedule_queued_runs(endpoint["endpoint_id"])) == 2
    assert len(dispatched) == 2
    assert {row["status"] for row in orchestrator.queued_runs() if row["queued_run_id"] in queue_ids} == {"submitted"}


def test_scheduler_waits_for_conflicting_gpu_but_dispatches_compatible_run(tmp_path, monkeypatch):
    orchestrator = Orchestrator(tmp_path / "scheduler.sqlite", workspace_root=tmp_path)
    endpoint = orchestrator.register_compute_endpoint(name="scheduler", base_url="http://scheduler-serve")
    blocked, compatible = _seed_scheduler_queue(orchestrator, endpoint["endpoint_id"], [{"gpu_count": 1, "gpu_ids": ["0"]}, {"gpu_count": 1, "gpu_ids": ["1"]}])
    monkeypatch.setattr(orchestrator, "refresh_compute_endpoint", lambda _id: _scheduler_endpoint(endpoint["endpoint_id"], gpu_leases=["0"]))
    monkeypatch.setattr(orchestrator, "specification", lambda spec_id: {"specification_id": spec_id, "action": "train", "parameters": {}, "resources": {"gpu_count": 1, "gpu_ids": ["1"]}})
    monkeypatch.setattr(orchestrator, "_request", lambda *_args, **_kwargs: {"ready": True, "reasons": []})
    monkeypatch.setattr(orchestrator, "dispatch", lambda spec_id, _endpoint_id: {"job_id": f"job-{spec_id}", "specification_id": spec_id})

    result = orchestrator.schedule_queued_runs(endpoint["endpoint_id"])
    assert [job["specification_id"] for job in result] == ["scheduler-spec-1"]
    assert orchestrator.queued_run(blocked)["status"] == "waiting_for_resources"
    assert "GPU" in orchestrator.queued_run(blocked)["failure_reason"]
    assert orchestrator.queued_run(compatible)["status"] == "submitted"


def test_scheduler_explains_when_serve_has_no_idle_worker_slot(tmp_path, monkeypatch):
    orchestrator = Orchestrator(tmp_path / "scheduler.sqlite", workspace_root=tmp_path)
    endpoint = orchestrator.register_compute_endpoint(name="scheduler", base_url="http://scheduler-serve")
    [queued_run_id] = _seed_scheduler_queue(orchestrator, endpoint["endpoint_id"], [{"gpu_count": 0}])
    busy_endpoint = _scheduler_endpoint(endpoint["endpoint_id"], workers=1)
    busy_endpoint["workers"][0]["status"] = "running"
    monkeypatch.setattr(orchestrator, "refresh_compute_endpoint", lambda _id: busy_endpoint)

    assert orchestrator.schedule_queued_runs(endpoint["endpoint_id"]) == []
    queued = orchestrator.queued_run(queued_run_id)
    assert queued["status"] == "waiting_for_resources"
    assert queued["failure_reason"] == "Waiting for an idle compute worker slot (1 running)"


def test_server_log_diagnostics_identify_authorized_run_without_idle_worker(tmp_path):
    orchestrator = Orchestrator(tmp_path / "scheduler.sqlite", workspace_root=tmp_path)
    endpoint = orchestrator.register_compute_endpoint(name="diagnostic serve", base_url="http://scheduler-serve")
    _seed_scheduler_queue(orchestrator, endpoint["endpoint_id"], [{"gpu_count": 0}])
    busy_endpoint = _scheduler_endpoint(endpoint["endpoint_id"], workers=1)
    busy_endpoint["workers"][0]["status"] = "running"
    with orchestrator._connection() as db:
        db.execute(
            "UPDATE compute_endpoints SET status='ready', workers_json=?, queue_json=? WHERE endpoint_id=?",
            (json.dumps(busy_endpoint["workers"]), json.dumps(busy_endpoint["queue"]), endpoint["endpoint_id"]),
        )

    diagnostics = orchestrator.server_logs()["scheduler"]

    assert diagnostics["endpoints"][0]["idle_workers"] == 0
    assert diagnostics["endpoints"][0]["authorized_runs"] == 1
    assert "no idle worker slot" in diagnostics["endpoints"][0]["diagnosis"]
    assert diagnostics["findings"] == [
        "diagnostic serve: 1 authorized run(s) are blocked: Serve reports no idle worker slot (1 running)."
    ]


def test_scheduler_claim_prevents_duplicate_concurrent_dispatch(tmp_path, monkeypatch):
    import threading
    import time

    orchestrator = Orchestrator(tmp_path / "scheduler.sqlite", workspace_root=tmp_path)
    endpoint = orchestrator.register_compute_endpoint(name="scheduler", base_url="http://scheduler-serve")
    _seed_scheduler_queue(orchestrator, endpoint["endpoint_id"], [
        {"gpu_count": 1, "gpu_ids": ["0"]}, {"gpu_count": 1, "gpu_ids": ["1"]},
    ])
    monkeypatch.setattr(orchestrator, "refresh_compute_endpoint", lambda _id: _scheduler_endpoint(endpoint["endpoint_id"], workers=1))
    monkeypatch.setattr(orchestrator, "specification", lambda spec_id: {"specification_id": spec_id, "action": "train", "parameters": {}, "resources": {"gpu_count": 1, "gpu_ids": ["0"] if spec_id.endswith("0") else ["1"]}})
    monkeypatch.setattr(orchestrator, "_request", lambda *_args, **_kwargs: {"ready": True, "reasons": []})
    submitted = []
    def dispatch(spec_id, _endpoint_id):
        submitted.append(spec_id)
        time.sleep(0.1)
        return {"job_id": f"job-{spec_id}", "specification_id": spec_id}
    monkeypatch.setattr(orchestrator, "dispatch", dispatch)
    threads = [threading.Thread(target=orchestrator.schedule_queued_runs, args=(endpoint["endpoint_id"],)) for _ in range(2)]
    [thread.start() for thread in threads]
    [thread.join() for thread in threads]
    # Both ticks see two eligible rows, but the endpoint lease makes exactly
    # one of them spend the single idle worker snapshot.
    assert submitted == ["scheduler-spec-0"]


def test_reconciliation_does_not_restart_retired_push_endpoints(tmp_path, monkeypatch):
    import sqlite3
    from datetime import datetime, timezone

    orchestrator = Orchestrator(tmp_path / "scheduler.sqlite", workspace_root=tmp_path)
    endpoint = orchestrator.register_compute_endpoint(name="scheduler", base_url="http://scheduler-serve")
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(orchestrator.database) as db:
        db.execute("""INSERT INTO jobs(job_id,specification_id,oracle_serve_url,action,parameters_json,
            resources_json,status,submitted_at,updated_at) VALUES ('terminal-job', NULL, 'http://scheduler-serve',
            'train', '{}', '{}', 'running', ?, ?)""", (now, now))
    monkeypatch.setattr(orchestrator, "reconcile_job", lambda job_id: {"job_id": job_id, "oracle_serve_url": "http://scheduler-serve", "status": "failed"})
    refills = []
    monkeypatch.setattr(orchestrator, "schedule_queued_runs", lambda endpoint_id: refills.append(endpoint_id) or [])
    assert orchestrator.reconcile_active_jobs() == []
    assert refills == []


def test_startup_reconciles_project_runs_and_frozen_datasets(tmp_path):
    import sqlite3

    from fastapi.testclient import TestClient
    from oracle_builder.data.sqlite_dataset import create_synthetic_classification
    from oracle_builder.orchestration.api import create_app

    workspace = tmp_path / "workspace"
    runs, datasets = workspace / "runs", workspace / "datasets"
    runs.mkdir(parents=True)
    datasets.mkdir()
    source = workspace / "legacy-source.toml"
    source.write_text("[run]\ntask = 'classification'\n")
    artifact = _create_sealed_product(runs / "legacy-run", source, artifact_type="model_run", metrics={"macro_f1": 0.82})
    dataset_path = datasets / "frozen.sqlite"
    create_synthetic_classification(dataset_path, n=4, shape=(12, 12, 1))
    with sqlite3.connect(dataset_path) as db:
        db.execute("UPDATE dataset SET lifecycle='frozen'")
        db.commit()

    orchestrator = Orchestrator(tmp_path / "runtime" / "orchestrator.sqlite", workspace_root=workspace)
    assert orchestrator.runs_root == runs.resolve()
    assert orchestrator.datasets_root == datasets.resolve()
    assert not orchestrator.artifacts()
    assert not orchestrator.datasets()

    with TestClient(create_app(orchestrator)) as client:
        ready = client.get("/health/ready").json()
        assert ready["computer_name"]
        reconciliation = ready["startup_reconciliation"]
        assert artifact["artifact_id"] in reconciliation["artifacts"]["indexed"]
        assert len(reconciliation["datasets"]["registered"]) == 1
        assert {item["artifact_id"] for item in orchestrator.artifacts()} == {artifact["artifact_id"]}
        assert len(orchestrator.datasets()) == 1

    # The same durable inputs can be reconciled repeatedly without duplicates.
    second = orchestrator.reconcile_startup()
    assert not second["artifacts"]["indexed"]
    assert second["artifacts"]["refreshed"] == [artifact["artifact_id"]]
    assert not second["datasets"]["registered"]
    assert len(second["datasets"]["already_registered"]) == 1
