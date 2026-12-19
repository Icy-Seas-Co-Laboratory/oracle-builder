from __future__ import annotations

import hashlib
import json
import uuid

import pytest
from fastapi.testclient import TestClient

from oracle_builder.orchestration.api import create_app
from oracle_builder.orchestration.service import Orchestrator


def _ready_orchestrator(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    dataset_path = workspace / "frozen.sqlite"
    dataset_path.write_bytes(b"frozen-input")
    model_path = workspace / "model"
    model_path.mkdir()
    model_id = str(uuid.uuid4())
    model_path.joinpath("artifact.json").write_text(json.dumps({"artifact_id": model_id}), encoding="utf-8")
    model_fingerprint = hashlib.sha256(b"model").hexdigest()
    orch = Orchestrator(tmp_path / "control.sqlite", workspace_root=workspace)
    now = "2026-01-01T00:00:00+00:00"
    with orch._connection() as db:  # Fixtures create catalog facts directly; API behavior is under test.
        db.execute("""INSERT INTO datasets VALUES(?,?,?,?,?,?,?,?,?,?)""", (
            "dataset-1", "revision-1", "Frozen", "classification", "frozen", hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
            str(dataset_path), "{}", now, now,
        ))
        db.execute("""INSERT INTO artifacts VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
            model_id, None, "model_run", "Model", "classification", "tiny", None, "complete", "sealed", None,
            None, model_fingerprint, str(model_path), "{}", now, now,
        ))
    pool = orch.create_worker_pool(name="Inference", allowed_actions=["infer"])
    return orch, model_id, pool["pool_id"]


def test_inference_request_seals_path_free_work_and_lifecycle_api(tmp_path):
    orch, model_id, pool_id = _ready_orchestrator(tmp_path)
    with TestClient(create_app(orch)) as client:
        created = client.post("/v1/inference-runs", json={
            "name": "demo inference", "model_artifact_id": model_id, "dataset_id": "dataset-1",
            "worker_pool_id": pool_id, "split": "test", "prediction_set": "demo",
            "shard_size": None,  # Exercise the retained unsharded V1 contract.
        })
        assert created.status_code == 201, created.text
        run = created.json()["inference_run"]
        assert run["status"] == "ready"
        work = run["work_unit"]
        assert work["action"] == "infer"
        assert work["parameters"] == {"split": "test", "prediction_set": "demo"}
        assert "/" not in json.dumps(work)

        started = client.post(f"/v1/inference-runs/{run['inference_run_id']}:start")
        assert started.status_code == 200, started.text
        assert started.json()["inference_run"]["status"] == "queued"
        # Action routes are registered before the bare id route.
        assert client.get(f"/v1/inference-runs/{run['inference_run_id']}:download").status_code == 422


def test_closed_runtime_admission_prevents_new_inference_start(tmp_path):
    orch, model_id, pool_id = _ready_orchestrator(tmp_path)
    with TestClient(create_app(orch)) as client:
        created = client.post("/v1/inference-runs", json={
            "name": "fenced inference",
            "model_artifact_id": model_id,
            "dataset_id": "dataset-1",
            "worker_pool_id": pool_id,
        })
        run = created.json()["inference_run"]
        orch.set_runtime_admission(open=False)

        started = client.post(f"/v1/inference-runs/{run['inference_run_id']}:start")

    assert started.status_code == 422
    assert "Runtime admission is closed" in started.text
    assert orch.inference_run(run["inference_run_id"])["status"] == "ready"


@pytest.mark.parametrize("actual_names,mode", [
    (["Alpha", "Beta"], "confusion"),
    (["Source category", "Beta"], "mapping"),
    ([], "distribution"),
])
def test_reviews_only_the_published_prediction_set(tmp_path, actual_names, mode):
    import sqlite3

    from oracle_builder.orchestration.storage import ArtifactRef

    orch, model_id, pool_id = _ready_orchestrator(tmp_path)
    run = orch.create_inference_run(
        name="review", model_artifact_id=model_id, worker_pool_id=pool_id, dataset_id="dataset-1",
    )
    root = tmp_path / "published"
    root.mkdir()
    root.joinpath("artifact.json").write_text(json.dumps({"parameters": {"prediction_set": "review"}}))
    config = {"run": {"task": "classification"}, "dataset": {"labels": [
        {"class_index": 0, "name": "Alpha"}, {"class_index": 1, "name": "Beta"},
    ]}}
    with sqlite3.connect(root / "predictions.sqlite") as db:
        db.executescript("""
            CREATE TABLE prediction_sets(prediction_set TEXT, config_json TEXT);
            CREATE TABLE predictions(prediction_set TEXT, uuid TEXT, y_pred_blob BLOB, y_pred_encoding TEXT,
                                     y_prob_json TEXT, y_true_blob BLOB, split TEXT);
            CREATE TABLE classification_annotations(item_id TEXT, label_id INTEGER, is_current INTEGER, status TEXT);
            CREATE TABLE classification_labels(label_id INTEGER, name TEXT);
        """)
        db.execute("INSERT INTO prediction_sets VALUES(?,?)", ("review", json.dumps(config)))
        db.executemany("INSERT INTO predictions VALUES(?,?,?,?,?,?,?)", [
            ("review", "a", b"0", "int", "[0.6,0.4]", b"7", "inference"),
            ("review", "b", b"1", "int", "[0.1,0.9]", b"9", "inference"),
            ("review", "c", b"0", "int", "[0.8,0.2]", None, "inference"),
            ("older", "outside", b"1", "int", "[0.0,1.0]", None, "inference"),
        ])
        db.executemany("INSERT INTO classification_labels VALUES(?,?)", enumerate(actual_names, start=7))
        db.executemany("INSERT INTO classification_annotations VALUES(?,?,1,'accepted')",
                       [("a", 7), ("b", 8)][:len(actual_names)])
        db.execute("INSERT INTO classification_annotations VALUES('c',7,1,'candidate')")
    ref = ArtifactRef("inference_result", str(uuid.uuid4()), revision="1")
    orch.artifact_store.register_existing(ref, root)
    with orch._connection() as db:
        db.execute("UPDATE inference_runs SET status='completed',output_ref_json=? WHERE inference_run_id=?",
                   (json.dumps(ref.to_dict()), run["inference_run_id"]))

    with TestClient(create_app(orch)) as client:
        base = f"/v1/inference-runs/{run['inference_run_id']}/review"
        listed = client.get("/v1/inference-runs", params={"model_artifact_id": model_id}).json()
        assert listed["inference_runs"][0]["dataset_name"] == "Frozen"
        assert not client.get("/v1/inference-runs", params={"model_artifact_id": "another"}).json()["inference_runs"]
        response = client.get(base)
        assert response.status_code == 200, response.text
        summary = response.json()
        assert summary["mode"] == mode
        assert summary["total"] == 3
        assert summary["unlabeled"] == (1 if actual_names else 3)
        assert {row["name"]: row["count"] for row in summary["predicted_labels"]} == {"Alpha": 2, "Beta": 1}
        if actual_names:
            assert {"actual": actual_names[0], "predicted": 0, "count": 1} in summary["counts"]
            assert client.get(f"{base}/rois", params={"actual": actual_names[0], "predicted": 0}).json()["total"] == 1
        descending = client.get(f"{base}/rois", params={"limit": 2}).json()
        assert [row["item_id"] for row in descending["rows"]] == ["b", "c"]
        ascending = client.get(f"{base}/rois", params={"descending": False, "offset": 1, "limit": 1}).json()
        assert [row["item_id"] for row in ascending["rows"]] == ["c"]
        unlabeled = client.get(f"{base}/rois", params={"unlabeled": True, "predicted": 0}).json()
        assert unlabeled["total"] == (1 if actual_names else 2)
        assert client.get(f"{base}/rois/outside").status_code == 404
        assert client.get(f"{base}/rois", params={"sort": "invalid"}).status_code == 422


@pytest.mark.parametrize("cancel", [False, True])
def test_parallel_gpu_shards_claim_independently_and_join_once(tmp_path, cancel):
    import sqlite3

    from oracle_data_contracts.artifacts import ArtifactRef

    orch, model_id, _ = _ready_orchestrator(tmp_path)
    dataset = tmp_path / "workspace" / "frozen.sqlite"
    dataset.unlink()
    with sqlite3.connect(dataset) as db:
        db.execute("CREATE TABLE dataset_items(item_id TEXT)")
        db.executemany("INSERT INTO dataset_items VALUES(?)", [("a",), ("b",), ("c",)])
    pool = orch.create_worker_pool(name="GPU cluster", allowed_actions=["infer"])

    def worker(name, gpu_ids):
        registered = orch.register_worker(
            pool_id=pool["pool_id"], name=name, registration_token=pool["registration_token"],
            capabilities={"actions": ["infer"], "gpu_ids": gpu_ids, "inference_shards_v1": True},
        )
        return {key: registered[key] for key in ("worker_id", "worker_token")}

    cpu = worker("cpu", [])
    gpus = [worker(f"gpu-{index}", [str(index)]) for index in range(3)]
    run = orch.create_inference_run(
        name="parallel", model_artifact_id=model_id, dataset_id="dataset-1",
        worker_pool_id=pool["pool_id"], shard_size=1, parallel_gpu=True,
    )
    run_id = run["inference_run_id"]
    assert orch.start_inference_run(run_id)["shard_count"] == 3
    assert orch.acquire_next_worker_lease(**cpu) is None
    claims = [orch.acquire_next_worker_lease(**gpu) for gpu in gpus]
    assert {claim["work_unit"]["parameters"]["shard_id"] for claim in claims} == {
        "shard-00000", "shard-00001", "shard-00002",
    }

    if cancel:
        assert orch.cancel_inference_run(run_id)["status"] == "cancelled"
        for gpu, claim in zip(gpus, claims, strict=True):
            assert orch.worker_lease_cancellation(**gpu, lease_id=claim["lease_id"],
                                                  lease_token=claim["lease_token"])["cancel_requested"]
        assert orch.acquire_next_worker_lease(**cpu) is None
        return

    claims.sort(key=lambda claim: claim["work_unit"]["parameters"]["shard_id"])

    # Exercise the same transactional barrier used by validated publication
    # and publication recovery, completing the non-representative jobs first.
    def commit(claim):
        job_id = claim["work_unit"]["work_unit_id"]
        ref = ArtifactRef("inference_result", job_id, revision="sealed")
        with orch._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("UPDATE jobs SET status='completed' WHERE job_id=?", (job_id,))
            job = db.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
            return orch._commit_inference_shard(db, job, claim["lease_id"], ref, "now")

    assert commit(claims[2]) is None
    assert commit(claims[1]) is None
    assert orch.inference_run(run_id)["completed_shards"] == 2
    assert orch.acquire_next_worker_lease(**cpu) is None
    assert commit(claims[0]) is not None
    assert commit(claims[0]) is None
    merge = orch.acquire_next_worker_lease(**cpu)
    assert merge["work_unit"]["parameters"]["merge_item_ids"] == ["a", "b", "c"]
    assert orch.inference_run(run_id)["job_id"] == merge["work_unit"]["work_unit_id"]


def test_resident_requests_use_two_gpu_leases_and_yield_to_batch(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack

    from oracle_data_contracts.inference_v2 import V2_NPZ_MEDIA_TYPE

    orch, model_id, _ = _ready_orchestrator(tmp_path)
    pool = orch.create_worker_pool(name="Resident GPUs", allowed_actions=["infer"])

    def register(gpu):
        return orch.register_worker(
            pool_id=pool["pool_id"], name=gpu, registration_token=pool["registration_token"],
            capabilities={"actions": ["infer"], "gpu_ids": [gpu], "resident_inference_v1": True},
        )

    gpu_workers = [register("GPU-first"), register("GPU-second")]

    with TestClient(create_app(orch)) as client, ThreadPoolExecutor(max_workers=2) as requests, ExitStack() as sockets:
        connections = [
            sockets.enter_context(client.websocket_connect(
                f"/v1/workers/{worker['worker_id']}/resident",
                headers={"Authorization": f"Bearer {worker['worker_token']}"},
            ))
            for worker in gpu_workers
        ]
        url = f"/v2/inference/models/{model_id}"
        first = requests.submit(client.get, url)
        first_start = connections[0].receive_json()
        assert first_start["type"] == "start"
        assert first_start["model_ref"]["artifact_id"] == model_id

        second = requests.submit(client.post, url + ":predict", content=b"fixture-input",
                                 headers={"Content-Type": V2_NPZ_MEDIA_TYPE})
        second_start = connections[1].receive_json()
        assert second_start["type"] == "start"

        leases = [lease for lease in orch.worker_leases() if lease["status"] == "active"]
        assert {lease["gpu_id"] for lease in leases} == {"GPU-first", "GPU-second"}
        assert all(lease["activity"] == "resident_inference" for lease in leases)
        assert all(orch.job(lease["job_id"])["parameters"]["resident_inference"] for lease in leases)

        for connection in connections:
            connection.send_json({"type": "ready"})
        assert connections[0].receive_json() == {"type": "request", "action": "describe", "payload": False}
        assert connections[1].receive_json() == {"type": "request", "action": "predict", "payload": True}
        assert connections[1].receive_bytes() == b"fixture-input"

        run = orch.create_inference_run(
            name="batch", model_artifact_id=model_id, dataset_id="dataset-1",
            worker_pool_id=pool["pool_id"], resources={"gpu_count": 1},
        )
        orch.start_inference_run(run["inference_run_id"])
        connections[0].send_json({"status": 200})
        connections[0].send_bytes(b'{"capabilities":{"request_task":"classification"}}')
        connections[1].send_json({"status": 200})
        connections[1].send_bytes(b"fixture-output")
        assert first.result(timeout=5).json()["capabilities"]["request_task"] == "classification"
        predicted = second.result(timeout=5)
        assert predicted.status_code == 200
        assert predicted.headers["content-type"] == V2_NPZ_MEDIA_TYPE
        assert predicted.content == b"fixture-output"

        for connection in connections:
            assert connection.receive_json()["type"] == "stop"
            connection.send_json({"type": "stopped"})
            assert connection.receive()["type"] == "websocket.close"
        gpu = gpu_workers[0]
        claimed = orch.acquire_next_worker_lease(worker_id=gpu["worker_id"], worker_token=gpu["worker_token"])
        assert claimed["job_id"] == run["inference_run_id"]


def test_pool_capacity_can_expand_without_rotating_registration_credentials(tmp_path):
    orch, _, _ = _ready_orchestrator(tmp_path)
    pool = orch.create_worker_pool(name="GPU", allowed_actions=["infer"], max_workers=1)
    target = pool["pool_id"]
    secret = pool["registration_token"]
    orch.register_worker(pool_id=target, name="gpu-slot-0", registration_token=secret)
    with TestClient(create_app(orch)) as client:
        route = f"/v1/worker-pools/{target}/capacity"
        response = client.post(route, json={"max_workers": 2})
        assert response.status_code == 200, response.text
        assert response.json() == {"pool_id": target, "max_workers": 2, "registered_workers": 1}
        orch.register_worker(pool_id=target, name="gpu-slot-1", registration_token=secret)
        assert client.post(route, json={"max_workers": 1}).status_code == 422
        assert client.post(route, json={"max_workers": True}).status_code == 422
