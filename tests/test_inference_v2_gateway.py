"""Public V2 gateway keeps artifact selection and authorization at the control plane."""

from hashlib import sha256
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from oracle_builder.orchestration.api import create_app
from oracle_builder.orchestration.pca_read import PcaUnavailable
from oracle_builder.orchestration import resident_fleet
from test_pca_read import _artifact


FINGERPRINT = "a" * 64
ARTIFACT = {
    "artifact_id": "model-1", "artifact_type": "model_run", "lifecycle": "sealed",
    "status": "complete", "fingerprint_sha256": FINGERPRINT,
    "name": "Ready model", "task": "classification", "path": "/private/never-expose",
}


def test_resident_worker_keeps_model_between_polls_then_yields(monkeypatch):
    monkeypatch.setattr(resident_fleet, "_POLL_SECONDS", 0.02)
    monkeypatch.setattr(resident_fleet, "_RESIDENT_IDLE_SECONDS", 2)
    idle_poll = Event()
    yield_requested = Event()
    lease_ready = Event()
    finished = Event()

    def should_yield(_):
        if lease_ready.is_set():
            idle_poll.set()
        return yield_requested.is_set()

    orchestrator = SimpleNamespace(
        authenticate_worker=lambda **_: {
            "state": "idle",
            "capabilities": {
                "resident_inference_v1": True, "actions": ["infer"], "gpu_ids": ["0"],
            },
        },
        resident_should_yield=should_yield,
        resident_stop_requested=lambda _: False,
        start_resident_lease=lambda **_: {
            "lease": {"lease_id": "lease", "lease_token": "lease-token"},
            "model_ref": {}, "gpu_id": "0",
        },
        resident_lease_ready=lambda _: lease_ready.set(),
        finish_resident_lease=lambda *args, **kwargs: finished.set(),
    )
    app = FastAPI()
    fleet = resident_fleet.register_resident_workers(app, orchestrator)

    @app.post("/predict")
    async def predict():
        return (await fleet.forward(ARTIFACT, "predict", None)).content.decode()

    with TestClient(app) as client, ThreadPoolExecutor(1) as executor:
        with client.websocket_connect("/v1/workers/worker/resident", headers={"Authorization": "Bearer token"}) as ws:
            first = executor.submit(client.post, "/predict")
            assert ws.receive_json()["type"] == "start"
            # The worker can advertise lookahead even when the next request
            # arrives only after this response has already been emitted.
            ws.send_json({"type": "ready", "lookahead": True})
            assert ws.receive_json()["type"] == "request"
            ws.send_json({"status": 200})
            ws.send_bytes(b"first")
            assert first.result(timeout=2).json() == "first"
            assert idle_poll.wait(timeout=2)
            idle_poll.clear()
            assert idle_poll.wait(timeout=2)

            second = executor.submit(client.post, "/predict")
            assert ws.receive_json()["type"] == "request"
            ws.send_json({"status": 200})
            ws.send_bytes(b"second")
            assert second.result(timeout=2).json() == "second"
            yield_requested.set()
            assert ws.receive_json()["type"] == "stop"
            ws.send_json({"type": "stopped"})
            assert finished.wait(timeout=2)


@pytest.mark.parametrize("batch_capacity, correlated", [(2, False), (8, False), (8, True)])
def test_resident_worker_stages_and_correlates_predictions(monkeypatch, batch_capacity, correlated):
    monkeypatch.setattr(resident_fleet, "_POLL_SECONDS", 0.25)
    yield_requested = Event()
    admission_blocked = Event()
    orchestrator = SimpleNamespace(
        authenticate_worker=lambda **_: {"state": "idle", "capabilities": {
            "resident_inference_v1": True, "actions": ["infer"], "gpu_ids": ["0"],
            "cpu_capacity": batch_capacity,
        }},
        resident_should_yield=lambda _: yield_requested.is_set(),
        resident_stop_requested=lambda _: False,
        start_resident_lease=lambda **_: {
            "lease": {"lease_id": "lease", "lease_token": "lease-token"}, "model_ref": {}, "gpu_id": "0",
        },
        resident_lease_ready=lambda _: None,
        finish_resident_lease=lambda *args, **kwargs: None,
    )
    app = FastAPI()
    fleet = resident_fleet.register_resident_workers(app, orchestrator)
    assign = fleet._assign

    def observe_assignment(request, **timing):
        admitted = assign(request, **timing)
        if request.payload == str(batch_capacity).encode() and not admitted:
            admission_blocked.set()
        return admitted

    monkeypatch.setattr(fleet, "_assign", observe_assignment)

    @app.post("/predict/{value}")
    async def predict(value: int):
        payload = str(value).encode()
        return (await fleet.forward(ARTIFACT, "predict", payload)).content.decode()

    with TestClient(app) as client, ThreadPoolExecutor(batch_capacity + 1) as executor:
        with client.websocket_connect("/v1/workers/worker/resident", headers={"Authorization": "Bearer token"}) as ws:
            requests = [executor.submit(client.post, "/predict/0")]
            start = ws.receive_json()
            assert start["type"] == "start"
            assert start["batch_capacity"] == batch_capacity
            ready = {"type": "ready", "lookahead": True}
            if batch_capacity > 2:
                ready["batch_capacity"] = batch_capacity
            if correlated:
                assert start["correlation_ids"] is True
                ready["correlation_ids"] = True
            ws.send_json(ready)
            correlation_ids = {}

            def receive_request(value):
                command = ws.receive_json()
                if correlated:
                    correlation_ids[value] = command.pop("request_id")
                assert command == {"type": "request", "action": "predict", "payload": True}
                assert ws.receive_bytes() == str(value).encode()

            def send_reply(value):
                reply = {"type": "result", "status": 200}
                if correlated:
                    reply.update(request_id=correlation_ids[value], worker_ms=5.5)
                ws.send_json(reply)
                ws.send_bytes(str(value).encode())

            for value in range(batch_capacity):
                if value:
                    requests.append(executor.submit(client.post, f"/predict/{value}"))
                receive_request(value)
            assert all(not request.done() for request in requests)

            # The first response opens a single admission credit.
            requests.append(executor.submit(client.post, f"/predict/{batch_capacity}"))
            assert admission_blocked.wait(timeout=2)
            first_completed = batch_capacity - 1 if correlated else 0
            send_reply(first_completed)
            assert requests[first_completed].result(timeout=2).json() == str(first_completed)
            if correlated:
                assert not requests[0].done()
            receive_request(batch_capacity)

            remaining = [value for value in range(batch_capacity + 1) if value != first_completed]
            if correlated:
                remaining.reverse()
            for value in remaining:
                send_reply(value)
                assert requests[value].result(timeout=2).json() == str(value)
            yield_requested.set()
            assert ws.receive_json()["type"] == "stop"
            ws.send_json({"type": "stopped"})
            assert ws.receive()["type"] == "websocket.close"


class _Catalog:
    def artifact(self, artifact_id):
        return ARTIFACT if artifact_id == "model-1" else None

    def artifacts(self):
        return [ARTIFACT, {**ARTIFACT, "artifact_id": "draft", "lifecycle": "draft"}]

    def reconcile_startup(self):
        return {}

    def reconcile_worker_deployments(self):
        return {}

    def start_operation_runner(self):
        pass

    def stop_operation_runner(self):
        pass

    def _model_artifact_ref_for_inference(self, artifact):
        assert artifact is ARTIFACT
        return object()


def _app(calls):
    token = "analyst-token"
    app = create_app(
        _Catalog(), role_tokens={"analyst": sha256(token.encode()).hexdigest()},
        inference_runtime_url="http://127.0.0.1:8111", inference_runtime_token="internal-secret",
    )

    def reply(request):
        calls.append(request)
        assert request.headers["authorization"] == "Bearer internal-secret"
        assert request.headers["x-artifact-fingerprint"] == FINGERPRINT
        if request.url.path.endswith(":warm"):
            return httpx.Response(200, json={"state": "ready"})
        if request.url.path.endswith(":describe"):
            assert request.method == "GET"
            return httpx.Response(200, json={"capabilities": {
                "model_task": "classification", "request_task": "classification",
                "required_inputs": ["image"], "input_shape": [4, 4, 1],
                "default_outputs": ["class_probabilities", "primary_decision"],
                "possible_outputs": ["class_probabilities", "primary_decision"],
            }})
        return httpx.Response(200, content=b"result-frame", headers={"content-type": "application/vnd.oracle-builder.inference.v2+npz"})

    app.state.inference_http_client = httpx.AsyncClient(transport=httpx.MockTransport(reply))
    return app, token


def test_gateway_catalog_fingerprint_and_analyst_proxy():
    calls = []
    app, token = _app(calls)
    with TestClient(app) as client:
        models = client.get("/v2/inference/models").json()["models"]
        assert [row["artifact_id"] for row in models] == ["model-1"]
        assert "path" not in models[0]
        assert client.get("/v2/inference/models/model-1").status_code == 401
        detail = client.get("/v2/inference/models/model-1", headers={"Authorization": f"Bearer {token}"}).json()
        assert detail["capabilities"]["required_inputs"] == ["image"]
        assert "path" not in detail
        assert client.post("/v2/inference/models/model-1:warm").status_code == 401
        headers = {"Authorization": f"Bearer {token}", "X-Artifact-Fingerprint": "b" * 64}
        assert client.post("/v2/inference/models/model-1:warm", headers=headers).status_code == 409
        assert len(calls) == 1
        headers["X-Artifact-Fingerprint"] = FINGERPRINT
        assert client.post("/v2/inference/models/model-1:warm", headers=headers).status_code == 200
        headers["Content-Type"] = "application/vnd.oracle-builder.inference.v2+npz"
        result = client.post("/v2/inference/models/model-1:predict", headers=headers, content=b"request-frame")
        assert result.status_code == 200
        assert result.content == b"result-frame"
        assert len(calls) == 3


def test_gateway_websocket_auth_and_multiple_binary_frames():
    calls = []
    app, token = _app(calls)
    with TestClient(app) as client:
        try:
            with client.websocket_connect("/v2/inference/models/model-1/stream"):
                raise AssertionError("unauthorized websocket accepted")
        except WebSocketDisconnect as exc:
            assert exc.code == 1008
        with client.websocket_connect(
            "/v2/inference/models/model-1/stream",
            headers={"Authorization": f"Bearer {token}", "X-Artifact-Fingerprint": FINGERPRINT},
        ) as websocket:
            websocket.send_bytes(b"first")
            assert websocket.receive_bytes() == b"result-frame"
            websocket.send_bytes(b"second")
            assert websocket.receive_bytes() == b"result-frame"
    assert len(calls) == 2


def test_gateway_lists_embedding_and_clustering_artifacts():
    calls = []
    app, _ = _app(calls)
    app.state.orchestrator.artifacts = lambda: [
        {**ARTIFACT, "artifact_id": "classifier", "task": "classification"},
        {**ARTIFACT, "artifact_id": "encoder", "task": "embedding"},
        {**ARTIFACT, "artifact_id": "clusters", "task": "clustering"},
        {**ARTIFACT, "artifact_id": "refiner", "task": "segmentation"},
    ]
    app.state.orchestrator.artifact = lambda artifact_id: next(
        (row for row in app.state.orchestrator.artifacts() if row["artifact_id"] == artifact_id), None
    )
    with TestClient(app) as client:
        models = client.get("/v2/inference/models").json()["models"]
    assert {row["task"] for row in models} == {"classification", "embedding", "clustering", "segmentation"}


def test_gateway_reads_verified_labels_without_contacting_resident_runtime(tmp_path):
    calls = []
    app, token = _app(calls)
    root = tmp_path / "model"
    (root / "model").mkdir(parents=True)
    labels = [{"class_index": 4, "label_id": "label-4", "name": "copepod", "concept_id": "concept-4"}]
    payload = json.dumps({"outputs": {"labels": labels}}).encode()
    label_path = root / "model" / "model_manifest.json"
    label_path.write_bytes(payload)
    (root / "artifact.json").write_text(json.dumps({
        "artifact_id": "model-1", "fingerprint_sha256": FINGERPRINT,
        "inventory": [{"path": "model/model_manifest.json", "sha256": sha256(payload).hexdigest()}],
    }), encoding="utf-8")
    app.state.orchestrator.artifact_store = SimpleNamespace(resolve=lambda _: root)
    with TestClient(app) as client:
        assert client.get("/v2/inference/models/model-1/labels").status_code == 401
        headers = {"Authorization": f"Bearer {token}", "X-Artifact-Fingerprint": FINGERPRINT}
        response = client.get("/v2/inference/models/model-1/labels", headers=headers)
    assert response.status_code == 200
    assert response.json() == {
        "artifact_id": "model-1", "artifact_fingerprint_sha256": FINGERPRINT,
        "labels": labels,
    }
    assert calls == []


def test_gateway_pca_requires_role_fingerprint_and_reads_without_runtime(tmp_path):
    calls = []
    app, token = _app(calls)
    root, _ = _artifact(tmp_path)
    manifest = json.loads((root / "artifact.json").read_text())
    manifest["artifact_id"] = "model-1"
    manifest["fingerprint_sha256"] = FINGERPRINT
    (root / "artifact.json").write_text(json.dumps(manifest))
    app.state.orchestrator._model_artifact_ref_for_inference = lambda artifact: object()
    app.state.orchestrator.artifact_store = SimpleNamespace(resolve=lambda ref: root)
    with TestClient(app) as client:
        assert client.get("/v2/inference/models/model-1/pca").status_code == 401
        assert client.get("/v2/inference/models/model-1/pca", headers={"Authorization": f"Bearer {token}"}).status_code == 400
        bad = {"Authorization": f"Bearer {token}", "X-Artifact-Fingerprint": "b" * 64}
        assert client.get("/v2/inference/models/model-1/pca", headers=bad).status_code == 409
        good = {"Authorization": f"Bearer {token}", "X-Artifact-Fingerprint": FINGERPRINT}
        response = client.get("/v2/inference/models/model-1/pca", headers=good)
        assert response.status_code == 200
        assert response.json()["components_returned"] == 32
        from oracle_data_contracts.model_pca import (
            MODEL_PCA_NPZ_MEDIA_TYPE, decode_model_pca_npz,
        )
        binary = client.get(
            "/v2/inference/models/model-1/pca",
            headers={**good, "Accept": MODEL_PCA_NPZ_MEDIA_TYPE},
        )
        assert binary.status_code == 200
        assert binary.headers["content-type"].split(";", 1)[0] == MODEL_PCA_NPZ_MEDIA_TYPE
        manifest, arrays = decode_model_pca_npz(binary.content)
        assert manifest["artifact_id"] == "model-1"
        assert arrays["components"].shape[0] == 32
        (root / "model/embedding_pca.npz").unlink()
        missing = client.get("/v2/inference/models/model-1/pca", headers=good)
        assert missing.status_code == 404
        assert missing.json()["detail"]["code"] == "pca_unavailable"
        unknown = client.get("/v2/inference/models/unknown/pca", headers=good)
        assert unknown.status_code == 404 and unknown.json()["detail"]["code"] == "pca_unavailable"
        def unavailable_payload(ref):
            raise FileNotFoundError("/private/model/path")
        app.state.orchestrator.artifact_store.resolve = unavailable_payload
        absent = client.get("/v2/inference/models/model-1/pca", headers=good)
        assert absent.status_code == 404
        assert "/private" not in absent.text
    assert calls == []


def test_idle_resident_switches_model_after_confirming_previous_lease_released(monkeypatch):
    monkeypatch.setattr(resident_fleet, "_POLL_SECONDS", 0.02)
    monkeypatch.setattr(resident_fleet, "_MODEL_SWITCH_GRACE_SECONDS", 0)
    other = {**ARTIFACT, "artifact_id": "model-2", "fingerprint_sha256": "b" * 64}
    lifecycle = []

    def start(**kwargs):
        identity = kwargs["artifact"]["artifact_id"]
        lifecycle.append(("start", identity))
        return {"lease": {"lease_id": identity, "lease_token": "lease-token"},
                "model_ref": {"artifact_id": identity}, "gpu_id": "0"}

    orchestrator = SimpleNamespace(
        authenticate_worker=lambda **_: {"state": "idle", "capabilities": {
            "resident_inference_v1": True, "actions": ["infer"], "gpu_ids": ["0"],
        }},
        resident_should_yield=lambda _: False,
        resident_stop_requested=lambda _: False,
        start_resident_lease=start,
        resident_lease_ready=lambda _: None,
        finish_resident_lease=lambda identity, **_: lifecycle.append(("release", identity)),
    )
    app = FastAPI()
    fleet = resident_fleet.register_resident_workers(app, orchestrator)

    @app.post("/classify/{model}")
    async def predict(model: str):
        artifact = ARTIFACT if model == "first" else other
        return (await fleet.forward(artifact, "predict", None)).content.decode()

    with TestClient(app) as client, ThreadPoolExecutor(1) as executor:
        with client.websocket_connect("/v1/workers/worker/resident", headers={"Authorization": "Bearer token"}) as ws:
            first = executor.submit(client.post, "/classify/first")
            assert ws.receive_json()["model_ref"]["artifact_id"] == "model-1"
            ws.send_json({"type": "ready", "lookahead": True, "reload": True})
            assert ws.receive_json()["type"] == "request"
            ws.send_json({"type": "result", "status": 200})
            ws.send_bytes(b"first")
            assert first.result(timeout=3).json() == "first"

            second = executor.submit(client.post, "/classify/second")
            assert ws.receive_json()["type"] == "unload"
            assert lifecycle == [("start", "model-1")]
            ws.send_json({"type": "stopped"})
            assert ws.receive_json()["model_ref"]["artifact_id"] == "model-2"
            assert lifecycle == [("start", "model-1"), ("release", "model-1"), ("start", "model-2")]
            ws.send_json({"type": "ready", "lookahead": True, "reload": True})
            assert ws.receive_json()["type"] == "request"
            ws.send_json({"type": "result", "status": 200})
            ws.send_bytes(b"second")
            assert second.result(timeout=3).json() == "second"


def test_resident_prefers_exact_warm_model_and_reserves_idle_boundary_for_old_cold_request():
    import asyncio

    async def check():
        fleet = resident_fleet.ResidentFleet()
        now = asyncio.get_running_loop().time()
        warm_key = (ARTIFACT["artifact_id"], FINGERPRINT)
        warm = resident_fleet.ResidentSlot("warm", "GPU-1", model_key=warm_key, supports_reload=True, idle_since=now - 2)
        cold = resident_fleet.ResidentSlot("cold", "GPU-2")
        fleet.slots = {"cold": cold, "warm": warm}
        hot_request = resident_fleet.ResidentRequest(ARTIFACT, "predict", None, asyncio.Future(), enqueued_at=now)
        fleet._queued = [hot_request]
        assert fleet._assign(hot_request, age=0, now=now)
        assert warm.requests.get_nowait() is hot_request
        assert not cold.busy
        warm.busy = False

        other = {**ARTIFACT, "artifact_id": "different"}
        old_request = resident_fleet.ResidentRequest(other, "predict", None, asyncio.Future(), enqueued_at=now - 10)
        fleet.slots.pop("cold")
        fleet._queued = [old_request, hot_request]
        assert not fleet._assign(hot_request, age=0, now=now)
        assert fleet._assign(old_request, age=10, now=now)
        assert warm.requests.get_nowait() is old_request

    asyncio.run(check())


def test_resident_load_failure_prefers_another_worker_for_the_same_artifact():
    import asyncio

    async def check():
        fleet = resident_fleet.ResidentFleet()
        now = asyncio.get_running_loop().time()
        key = (ARTIFACT["artifact_id"], FINGERPRINT)
        failed = resident_fleet.ResidentSlot("failed", "GPU-1")
        other = resident_fleet.ResidentSlot("other", "GPU-2")
        fleet.slots = {"failed": failed, "other": other}
        fleet.record_load_failure(failed, key, now)
        request = resident_fleet.ResidentRequest(ARTIFACT, "warm", None, asyncio.Future(), enqueued_at=now)
        fleet._queued = [request]
        assert fleet._assign(request, age=0, now=now)
        assert other.requests.get_nowait() is request
        assert failed.requests.empty()

    asyncio.run(check())


def test_resident_shared_gpu_admission_requires_a_real_uuid_and_matching_limit():
    fleet = resident_fleet.ResidentFleet()
    gpu = "GPU-01234567-89ab-cdef-0123-456789abcdef"

    assert fleet.admits_worker(worker_id="first", gpu_id=gpu, gpu_slots=2)
    fleet.slots["first"] = resident_fleet.ResidentSlot("first", gpu, gpu_slots=2)
    assert fleet.admits_worker(worker_id="second", gpu_id=gpu, gpu_slots=2)
    assert not fleet.admits_worker(worker_id="mismatch", gpu_id=gpu, gpu_slots=3)
    fleet.slots["second"] = resident_fleet.ResidentSlot("second", gpu, gpu_slots=2)
    assert not fleet.admits_worker(worker_id="third", gpu_id=gpu, gpu_slots=2)

    # A CUDA ordinal or an arbitrary GPU-prefixed string has no cross-worker
    # physical-device identity and must retain one-resident-worker semantics.
    assert fleet.admits_worker(worker_id="ordinal-one", gpu_id="0", gpu_slots=1)
    fleet.slots["ordinal-one"] = resident_fleet.ResidentSlot("ordinal-one", "0")
    assert not fleet.admits_worker(worker_id="ordinal-two", gpu_id="0", gpu_slots=1)
    assert fleet.admits_worker(worker_id="fake-one", gpu_id="GPU-not-a-uuid", gpu_slots=1)
    fleet.slots["fake-one"] = resident_fleet.ResidentSlot("fake-one", "GPU-not-a-uuid")
    assert not fleet.admits_worker(worker_id="fake-two", gpu_id="GPU-not-a-uuid", gpu_slots=2)


def test_resident_assigns_to_least_loaded_compatible_warm_slot():
    import asyncio

    async def check():
        fleet = resident_fleet.ResidentFleet()
        now = asyncio.get_running_loop().time()
        key = (ARTIFACT["artifact_id"], FINGERPRINT)
        busy = resident_fleet.ResidentSlot(
            "busy", "GPU-1", model_key=key, busy=True, outstanding=2,
            batch_capacity=3, active_action="predict",
        )
        less_busy = resident_fleet.ResidentSlot(
            "less-busy", "GPU-2", model_key=key, busy=True, outstanding=1,
            batch_capacity=3, active_action="predict",
        )
        fleet.slots = {"busy": busy, "less-busy": less_busy}
        request = resident_fleet.ResidentRequest(ARTIFACT, "predict", None, asyncio.Future(), enqueued_at=now)
        fleet._queued = [request]
        assert fleet._assign(request, age=0, now=now)
        assert less_busy.requests.get_nowait() is request
        assert less_busy.outstanding == 2
        assert busy.outstanding == 2

    asyncio.run(check())


def test_resident_fleet_capacity_uses_calibrated_warm_and_profile_cold_slots():
    fleet = resident_fleet.ResidentFleet()
    key = (ARTIFACT["artifact_id"], FINGERPRINT)
    fleet.slots = {
        "warm": resident_fleet.ResidentSlot(
            "warm", "GPU-1", model_key=key, batch_capacity=6, requested_batch_capacity=8,
        ),
        "cold": resident_fleet.ResidentSlot(
            "cold", "GPU-2", batch_capacity=1, requested_batch_capacity=4,
        ),
    }
    assert fleet.max_concurrent_batches(key) == 10
    assert fleet.max_concurrent_batches() == 12


def test_resident_requeues_only_work_that_was_not_dispatched():
    import asyncio

    async def check():
        fleet = resident_fleet.ResidentFleet()
        first = resident_fleet.ResidentSlot("first", "GPU-1")
        second = resident_fleet.ResidentSlot("second", "GPU-2")
        fleet.slots = {"first": first, "second": second}
        task = asyncio.create_task(fleet.forward(ARTIFACT, "predict", b"frame"))
        request = await asyncio.wait_for(first.requests.get(), timeout=1)
        fleet.slots.pop("first")
        request.result.set_exception(resident_fleet._ReleasedBeforeDispatch())
        reassigned = await asyncio.wait_for(second.requests.get(), timeout=1)
        assert reassigned.payload == request.payload and reassigned.enqueued_at == request.enqueued_at
        reassigned.result.set_result(httpx.Response(200))
        assert (await task).status_code == 200

    asyncio.run(check())


def test_legacy_resident_releases_idle_model_without_accepting_replacement_request():
    import asyncio

    async def check():
        fleet = resident_fleet.ResidentFleet()
        now = asyncio.get_running_loop().time()
        old = resident_fleet.ResidentSlot(
            "legacy", "GPU-1", model_key=(ARTIFACT["artifact_id"], FINGERPRINT), idle_since=now - 10,
        )
        fleet.slots[old.worker_id] = old
        other = {**ARTIFACT, "artifact_id": "different"}
        request = resident_fleet.ResidentRequest(other, "warm", None, asyncio.Future(), enqueued_at=now)
        fleet._queued = [request]
        assert not fleet._assign(request, age=0, now=now)
        assert old.requests.get_nowait() is None
        assert not request.result.done()
        returned = resident_fleet.ResidentSlot("legacy", "GPU-1")
        fleet.slots[returned.worker_id] = returned
        assert fleet._assign(request, age=1, now=now + 1)
        assert returned.requests.get_nowait() is request

    asyncio.run(check())
