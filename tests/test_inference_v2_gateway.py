"""Public V2 gateway keeps artifact selection and authorization at the control plane."""

from hashlib import sha256
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import httpx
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


def test_resident_worker_prepares_one_next_frame_while_current_frame_runs(monkeypatch):
    """Lookahead transfers one frame early but preserves public result order."""
    monkeypatch.setattr(resident_fleet, "_POLL_SECONDS", 0.02)
    orchestrator = SimpleNamespace(
        authenticate_worker=lambda **_: {"state": "idle", "capabilities": {
            "resident_inference_v1": True, "actions": ["infer"], "gpu_ids": ["0"],
        }},
        resident_should_yield=lambda _: False,
        resident_stop_requested=lambda _: False,
        start_resident_lease=lambda **_: {
            "lease": {"lease_id": "lease", "lease_token": "lease-token"}, "model_ref": {}, "gpu_id": "0",
        },
        resident_lease_ready=lambda _: None,
        finish_resident_lease=lambda *args, **kwargs: None,
    )
    app = FastAPI()
    fleet = resident_fleet.register_resident_workers(app, orchestrator)

    @app.post("/predict")
    async def predict():
        return (await fleet.forward(ARTIFACT, "predict", b"frame")).content.decode()

    with TestClient(app) as client, ThreadPoolExecutor(2) as executor:
        with client.websocket_connect("/v1/workers/worker/resident", headers={"Authorization": "Bearer token"}) as ws:
            first = executor.submit(client.post, "/predict")
            assert ws.receive_json()["type"] == "start"
            ws.send_json({"type": "ready", "lookahead": True})
            assert ws.receive_json() == {"type": "request", "action": "predict", "payload": True}
            assert ws.receive_bytes() == b"frame"

            second = executor.submit(client.post, "/predict")
            assert ws.receive_json() == {"type": "request", "action": "predict", "payload": True}
            assert ws.receive_bytes() == b"frame"

            # The staged response cannot be released before this first result.
            ws.send_json({"type": "result", "status": 200})
            ws.send_bytes(b"first")
            assert first.result(timeout=2).json() == "first"
            ws.send_json({"type": "result", "status": 200})
            ws.send_bytes(b"second")
            assert second.result(timeout=2).json() == "second"
            assert ws.receive_json()["type"] == "stop"
            ws.send_json({"type": "stopped"})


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
