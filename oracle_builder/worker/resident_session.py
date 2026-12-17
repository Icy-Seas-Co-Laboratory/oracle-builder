"""Host a leased resident model only while the worker has no batch lease."""
from __future__ import annotations

import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from types import SimpleNamespace

import httpx
from websockets.exceptions import WebSocketException
from websockets.sync.client import connect

from oracle_data_contracts.inference_v2 import V2_NPZ_MEDIA_TYPE

_REQUEST_LIMIT = 32 * 1024 * 1024


def _start_runtime(root: Path, model_path: Path, ref: dict, token: str, gpu_id: str) -> subprocess.Popen:
    env = {key: value for key, value in os.environ.items()
           if not any(secret in key for secret in ("TOKEN", "PASSWORD", "SECRET"))}
    env.update(ORACLE_INFERENCE_RUNTIME_TOKEN=token, TF_FORCE_GPU_ALLOW_GROWTH="true")
    if gpu_id.startswith("GPU-") or ("CUDA_VISIBLE_DEVICES" not in env and gpu_id.isdecimal()):
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
    return subprocess.Popen(
        [sys.executable, "-m", "oracle_builder.worker.resident_session", str(root), str(model_path),
         str(ref["artifact_id"]), str(ref["fingerprint_sha256"])],
        stdin=subprocess.DEVNULL, env=env, start_new_session=True,
    )


def _runtime_port(root: Path, process: subprocess.Popen, client: httpx.Client) -> int:
    deadline = time.monotonic() + 90
    while process.poll() is None and time.monotonic() < deadline:
        try:
            port = int((root / "port").read_text())
            if client.get(f"http://127.0.0.1:{port}/internal/v2/health", timeout=1).status_code == 200:
                return port
        except (FileNotFoundError, httpx.TransportError):
            pass
        time.sleep(0.2)
    raise RuntimeError("Resident GPU process did not start")


def offer_resident_session(runtime, credentials) -> bool:
    """Offer this idle worker over its existing Orchestrator connection."""
    from oracle_builder.worker.supervisor import terminate_process_group

    url = runtime.client.base_url
    scheme, rest = url.split("://", 1)
    websocket_url = f"{'wss' if scheme == 'https' else 'ws'}://{rest}/v1/workers/{credentials.worker_id}/resident"
    runtime.scratch_root.mkdir(parents=True, exist_ok=True)
    process = None
    token = secrets.token_urlsafe(32)
    with tempfile.TemporaryDirectory(prefix="resident-slot-", dir=runtime.scratch_root) as directory:
        root = Path(directory)
        try:
            with connect(websocket_url, additional_headers={"Authorization": f"Bearer {credentials.worker_token}"},
                         open_timeout=5, close_timeout=2, max_size=_REQUEST_LIMIT, compression=None) as ws, (
                httpx.Client(trust_env=False, timeout=120)
            ) as client, ThreadPoolExecutor(max_workers=2, thread_name_prefix="resident-forward") as executor:
                try:
                    active = deque()

                    def receive_body(command):
                        body = ws.recv(timeout=10) if command.get("payload") else None
                        if body is not None and not isinstance(body, bytes):
                            raise ValueError("Resident request body must be binary")
                        return body

                    def forward(action, body):
                        method = "GET" if action == "describe" else "POST"
                        return client.request(
                            method, f"http://127.0.0.1:{port}/internal/v2/models/{ref['artifact_id']}:{action}", content=body,
                            headers={"Authorization": f"Bearer {token}", "X-Artifact-Fingerprint": ref["fingerprint_sha256"],
                                     "Content-Type": V2_NPZ_MEDIA_TYPE},
                        )

                    while True:
                        # Two bounded local HTTP requests may decode and
                        # prepare concurrently, but the resident runtime's
                        # prediction lane remains the sole model executor.
                        # Emit only the FIFO head to preserve result order.
                        if active and active[0].done():
                            response = active.popleft().result()
                            if len(response.content) > _REQUEST_LIMIT:
                                raise ValueError("Resident response exceeds the transfer limit")
                            ws.send(json.dumps({"type": "result", "status": response.status_code}))
                            ws.send(response.content)
                            continue
                        try:
                            command = json.loads(ws.recv(timeout=0.05 if active else 130))
                        except TimeoutError:
                            if not active:
                                raise
                            continue
                        if command["type"] == "stop":
                            # A cancelled client request may already be in the
                            # runtime lane. Drain accepted work before release.
                            for future in active:
                                future.result()
                            break
                        if command["type"] == "start":
                            if process is not None:
                                raise ValueError("Resident worker already owns a model allocation")
                            ref = command["model_ref"]
                            model_path = runtime._materialize_ref(
                                ref, lease_id=command["lease_id"], worker_token=credentials.worker_token,
                                lease_token=command["lease_token"], destination=root / "download",
                            )
                            process = _start_runtime(root, model_path, ref, token, command["gpu_id"])
                            port = _runtime_port(root, process, client)
                            ws.send(json.dumps({"type": "ready", "lookahead": True}))
                        elif command["type"] == "request" and process is not None:
                            action = command["action"]
                            if action not in {"describe", "warm", "predict"}:
                                raise ValueError("Unknown resident inference action")
                            if len(active) >= 2:
                                raise ValueError("Resident lookahead capacity is exhausted")
                            active.append(executor.submit(forward, action, receive_body(command)))
                        else:
                            raise ValueError("Unknown resident inference command")
                except Exception as exc:
                    print(f"Resident inference session ended: {type(exc).__name__}", file=sys.stderr, flush=True)
                    try:
                        ws.send(json.dumps({"type": "failed"}))
                    except WebSocketException:
                        pass
                finally:
                    if process is not None:
                        terminate_process_group(process)
                ws.send(json.dumps({"type": "stopped"}))
                return True
        except (WebSocketException, OSError, TimeoutError):
            # An older Orchestrator or an idle disconnect leaves the worker
            # available for normal batch polling on the next loop iteration.
            return False


def main() -> None:
    import tensorflow as tf
    import uvicorn

    from oracle_builder.inference.resident import ResidentInferenceRuntime
    from oracle_builder.inference.server_v2 import create_inference_runtime_app

    if len(tf.config.list_physical_devices("GPU")) != 1:
        raise RuntimeError("A resident worker must have exactly one visible GPU")
    root, model_path = map(Path, sys.argv[1:3])
    artifact_id, fingerprint = sys.argv[3:5]
    cache = root / "models"
    cache.mkdir()
    model_path.rename(cache / fingerprint)
    manifest = json.loads((cache / fingerprint / "artifact.json").read_text())
    catalog_row = {
        "artifact_id": artifact_id, "status": manifest.get("status"), "lifecycle": manifest.get("lifecycle"),
        "artifact_type": manifest.get("artifact_type", "model_run"), "fingerprint_sha256": fingerprint,
    }
    catalog = SimpleNamespace(artifact=lambda selector: catalog_row if selector == artifact_id else None)
    app = create_inference_runtime_app(
        catalog, ResidentInferenceRuntime(max_loaded_models=1),
        os.environ["ORACLE_INFERENCE_RUNTIME_TOKEN"], materialized_root=cache,
    )
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        (root / "port").write_text(str(listener.getsockname()[1]))
        uvicorn.Server(uvicorn.Config(app, access_log=False)).run(sockets=[listener])


if __name__ == "__main__":
    main()
