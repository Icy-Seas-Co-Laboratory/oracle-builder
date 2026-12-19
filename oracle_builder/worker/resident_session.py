"""Host a leased resident model only while the worker has no batch lease."""
from __future__ import annotations

import json
import os
from pathlib import Path
import secrets
import shutil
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

from oracle_builder.inference import RESIDENT_MAX_BATCHES
from oracle_data_contracts.inference_v2 import V2_NPZ_MEDIA_TYPE

_REQUEST_LIMIT = 32 * 1024 * 1024
# A cold fleet can import all GPU runtimes while the host is still flushing
# newly materialized model copies. Give that startup its own bounded deadline.
_RUNTIME_STARTUP_SECONDS = 300


class _ResidentStartupError(RuntimeError):
    pass


def _start_runtime(
    root: Path, model_path: Path, ref: dict, token: str, gpu_id: str, batch_cache: Path, batch_capacity: int,
    *, resident_environment: dict[str, str] | None = None,
) -> subprocess.Popen:
    env = {key: value for key, value in os.environ.items()
           if not any(secret in key for secret in ("TOKEN", "PASSWORD", "SECRET"))}
    env.update(ORACLE_INFERENCE_RUNTIME_TOKEN=token, TF_FORCE_GPU_ALLOW_GROWTH="true",
               ORACLE_RESIDENT_BATCH_CACHE=str(batch_cache),
               ORACLE_RESIDENT_BATCH_CAPACITY=str(batch_capacity))
    if resident_environment:
        env.update(resident_environment)
        # The allocation's negotiated admission is authoritative over a
        # launcher default when a coordinator selects a lower capacity.
        env["ORACLE_RESIDENT_BATCH_CAPACITY"] = str(batch_capacity)
    # Limit native compute threads before NumPy/sklearn import in the isolated
    # server. Independent postprocessing tasks each get one compute thread.
    env.update(dict.fromkeys(
        ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS",
         "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "LOKY_MAX_CPU_COUNT"),
        "1",
    ))
    if gpu_id.startswith("GPU-") or ("CUDA_VISIBLE_DEVICES" not in env and gpu_id.isdecimal()):
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
    return subprocess.Popen(
        [sys.executable, "-m", "oracle_builder.worker.resident_session", str(root), str(model_path),
         str(ref["artifact_id"]), str(ref["fingerprint_sha256"])],
        stdin=subprocess.DEVNULL, env=env, start_new_session=True,
    )


def _runtime_port(root: Path, process: subprocess.Popen, client: httpx.Client) -> int:
    deadline = time.monotonic() + _RUNTIME_STARTUP_SECONDS
    while process.poll() is None and time.monotonic() < deadline:
        try:
            port = int((root / "port").read_text())
            if client.get(f"http://127.0.0.1:{port}/internal/v2/health", timeout=1).status_code == 200:
                return port
        except (FileNotFoundError, httpx.TransportError):
            pass
        time.sleep(0.2)
    exit_code = process.poll()
    if exit_code is not None:
        raise _ResidentStartupError(f"Resident GPU process exited during startup ({exit_code})")
    raise _ResidentStartupError(
        f"Resident GPU process did not become ready in {_RUNTIME_STARTUP_SECONDS} seconds",
    )


def offer_resident_session(runtime, credentials) -> bool:
    """Offer this idle worker over its existing Orchestrator connection."""
    from oracle_builder.worker.supervisor import terminate_process_group
    from oracle_builder.worker.resident_profile import resident_worker_profile

    url = runtime.client.base_url
    worker_profile = getattr(runtime, "resident_profile", None) or resident_worker_profile()
    scheme, rest = url.split("://", 1)
    websocket_url = f"{'wss' if scheme == 'https' else 'ws'}://{rest}/v1/workers/{credentials.worker_id}/resident"
    runtime.scratch_root.mkdir(parents=True, exist_ok=True)
    process = None
    token = secrets.token_urlsafe(32)
    batch_cache = runtime.scratch_root / "resident-batch-profiles"
    with tempfile.TemporaryDirectory(prefix="resident-slot-", dir=runtime.scratch_root) as directory:
        session_root = Path(directory)
        root = None
        try:
            with connect(websocket_url, additional_headers={"Authorization": f"Bearer {credentials.worker_token}"},
                         open_timeout=5, close_timeout=2, max_size=_REQUEST_LIMIT, compression=None) as ws, (
                httpx.Client(trust_env=False, timeout=120)
            ) as client, ThreadPoolExecutor(max_workers=worker_profile.batch_capacity, thread_name_prefix="resident-forward") as executor:
                try:
                    active = deque()
                    correlated = False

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
                        completed = (
                            next((entry for entry in active if entry[1].done()), None)
                            if correlated else active[0] if active and active[0][1].done() else None
                        )
                        if completed is not None:
                            active.remove(completed)
                            request_id, future, received_at = completed
                            response = future.result()
                            if len(response.content) > _REQUEST_LIMIT:
                                raise ValueError("Resident response exceeds the transfer limit")
                            reply = {"type": "result", "status": response.status_code}
                            if correlated:
                                reply.update(request_id=request_id, worker_ms=(time.perf_counter() - received_at) * 1000.0)
                            ws.send(json.dumps(reply))
                            ws.send(response.content)
                            continue
                        try:
                            command = json.loads(ws.recv(timeout=0.05 if active else 130))
                        except TimeoutError:
                            if not active:
                                raise
                            continue
                        if command["type"] in {"stop", "unload"}:
                            # A cancelled client request may already be in the
                            # runtime lane. Drain accepted work before release.
                            for _, future, _ in active:
                                future.result()
                            if command["type"] == "stop":
                                break
                            if process is None or root is None or active:
                                raise ValueError("Resident reload requires an idle model allocation")
                            terminate_process_group(process)
                            if process.poll() is None:
                                raise RuntimeError("Resident process did not stop before reload")
                            process = None
                            shutil.rmtree(root)
                            root = None
                            ws.send(json.dumps({"type": "stopped"}))
                            continue
                        if command["type"] == "start":
                            if process is not None:
                                raise ValueError("Resident worker already owns a model allocation")
                            root = Path(tempfile.mkdtemp(prefix="load-", dir=session_root))
                            ref = command["model_ref"]
                            model_path = runtime._materialize_ref(
                                ref, lease_id=command["lease_id"], worker_token=credentials.worker_token,
                                lease_token=command["lease_token"], destination=root / "download",
                            )
                            requested = command.get("batch_capacity", worker_profile.batch_capacity)
                            if (type(requested) is not int or not 1 <= requested <= RESIDENT_MAX_BATCHES
                                    or requested > worker_profile.batch_capacity):
                                raise ValueError("Invalid resident batch capacity")
                            batch_capacity = requested
                            correlated = command.get("correlation_ids") is True
                            process = _start_runtime(
                                root, model_path, ref, token, command["gpu_id"], batch_cache, batch_capacity,
                                resident_environment=worker_profile.environment(),
                            )
                            port = _runtime_port(root, process, client)
                            ws.send(json.dumps({
                                "type": "ready", "batch_capacity": batch_capacity,
                                "lookahead": batch_capacity > 1, "reload": True,
                                "correlation_ids": correlated,
                                "resident_profile": worker_profile.capabilities(),
                            }))
                        elif command["type"] == "request" and process is not None:
                            action = command["action"]
                            if action not in {"describe", "warm", "predict"}:
                                raise ValueError("Unknown resident inference action")
                            if len(active) >= batch_capacity:
                                raise ValueError("Resident batch capacity is exhausted")
                            request_id = command.get("request_id")
                            if correlated and (type(request_id) is not int or request_id < 1
                                               or any(entry[0] == request_id for entry in active)):
                                raise ValueError("Invalid resident request correlation ID")
                            received_at = time.perf_counter()
                            response = executor.submit(forward, action, receive_body(command))
                            active.append((request_id, response, received_at))
                        else:
                            raise ValueError("Unknown resident inference command")
                except Exception as exc:
                    detail = f": {exc}" if isinstance(exc, _ResidentStartupError) else ""
                    print(f"Resident inference session ended: {type(exc).__name__}{detail}", file=sys.stderr, flush=True)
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
    from oracle_builder.worker.resident_profile import apply_cpu_affinity, resident_worker_profile

    worker_profile = resident_worker_profile()
    # TensorFlow inherits the child process's affinity.  Apply it before any
    # TensorFlow initialization so its native pools cannot escape the slot.
    apply_cpu_affinity(worker_profile)
    import tensorflow as tf
    import uvicorn

    from oracle_builder import __version__
    from oracle_builder.inference.batch_profile import ResidentBatchProfile
    from oracle_builder.inference.resident import ResidentInferenceRuntime
    from oracle_builder.inference.server_v2 import create_inference_runtime_app

    physical_gpus = tf.config.list_physical_devices("GPU")
    if len(physical_gpus) != 1:
        raise RuntimeError("A resident worker must have exactly one visible GPU")
    if worker_profile.vram_limit_mib is not None:
        try:
            tf.config.set_logical_device_configuration(
                physical_gpus[0], [tf.config.LogicalDeviceConfiguration(memory_limit=worker_profile.vram_limit_mib)],
            )
        except RuntimeError as exc:
            raise RuntimeError("Could not apply resident_vram_limit_mib before TensorFlow initialization") from exc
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
    from oracle_builder.worker.gpu_memory import worker_gpu_memory

    batch_directory = os.environ.get("ORACLE_RESIDENT_BATCH_CACHE")
    device = worker_gpu_memory() if batch_directory else None

    def read_peak_bytes() -> int | None:
        try:
            return tf.config.experimental.get_memory_info("GPU:0")["peak"]
        except (ValueError, RuntimeError):
            return None

    batch_profile = ResidentBatchProfile(
        Path(batch_directory), fingerprint=fingerprint, device=device,
        runtime_version=__version__, read_peak_bytes=read_peak_bytes,
    ) if batch_directory and device is not None else None
    batch_capacity = int(os.environ.get("ORACLE_RESIDENT_BATCH_CAPACITY", "1"))
    app = create_inference_runtime_app(
        catalog, ResidentInferenceRuntime(
            max_loaded_models=1, batch_profile=batch_profile, allow_request_chunking=True,
            classification_max_batch_size=worker_profile.batch_size or 1024,
            queue_capacity=batch_capacity, request_capacity=batch_capacity, postprocess_workers=1,
        ),
        os.environ["ORACLE_INFERENCE_RUNTIME_TOKEN"], materialized_root=cache,
    )
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        (root / "port").write_text(str(listener.getsockname()[1]))
        uvicorn.Server(uvicorn.Config(app, access_log=False)).run(sockets=[listener])


if __name__ == "__main__":
    main()
