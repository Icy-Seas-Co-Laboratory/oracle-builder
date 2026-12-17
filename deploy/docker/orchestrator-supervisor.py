"""Run the Orchestrator and its private inference runtime as one Docker service."""
from __future__ import annotations

import os
import secrets
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


def main() -> int:
    stop = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop.set())

    if os.environ.get("ORACLE_RESIDENT_FLEET_ONLY") == "1":
        env = {key: value for key, value in os.environ.items()
               if key not in {"ORACLE_INFERENCE_RUNTIME_URL", "ORACLE_INFERENCE_RUNTIME_TOKEN"}}
        os.execvpe("oracle-orchestrator", ["oracle-orchestrator", *sys.argv[1:]], env)

    data = Path(os.environ.get("ORACLE_DATA_ROOT", "/var/lib/oracle-builder"))
    port = os.environ.get("ORACLE_INFERENCE_RUNTIME_PORT", "8111")
    url = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "ORACLE_INFERENCE_RUNTIME_URL": url,
        "ORACLE_INFERENCE_RUNTIME_TOKEN": secrets.token_urlsafe(32),
    }
    runtime_env = {**env, "TF_FORCE_GPU_ALLOW_GROWTH": os.environ.get("TF_FORCE_GPU_ALLOW_GROWTH", "true")}
    runtime_args = [
        "--database", str(data / "control" / "orchestrator.sqlite"),
        "--workspace-root", str(data / "workspace"),
        "--artifact-root", str(data / "artifacts"),
        "--port", port,
        "--max-loaded-models", os.environ.get("ORACLE_RESIDENT_MAX_LOADED_MODELS", "2"),
    ]
    runtime_command = ["oracle-inference-runtime"]
    if os.environ.get("ORACLE_RESIDENT_REQUIRE_GPU") == "1":
        runtime_command = [
            sys.executable, "-c",
            "import tensorflow as tf\n"
            "if not tf.config.list_physical_devices('GPU'):\n"
            "    raise SystemExit('Resident inference requires a visible GPU')\n"
            "from oracle_builder.inference.server_v2 import main\n"
            "main()",
        ]

    children: list[tuple[str, subprocess.Popen]] = []
    try:
        resident = subprocess.Popen(runtime_command + runtime_args, env=runtime_env)
        children.append(("Resident inference runtime", resident))
        probe = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline = time.monotonic() + 90
        while not stop.is_set():
            if resident.poll() is not None:
                raise RuntimeError(f"Resident inference runtime exited during startup ({resident.returncode})")
            try:
                with probe.open(f"{url}/internal/v2/health", timeout=1) as response:
                    if response.status == 200:
                        break
            except (urllib.error.URLError, TimeoutError):
                pass
            if time.monotonic() >= deadline:
                raise RuntimeError("Timed out waiting for resident inference runtime")
            stop.wait(0.25)

        if not stop.is_set():
            print(f"Resident inference runtime ready at {url}", flush=True)
            children.append(("Oracle Orchestrator", subprocess.Popen(["oracle-orchestrator", *sys.argv[1:]], env=env)))
        while not stop.wait(0.25):
            for name, child in children:
                if child.poll() is not None:
                    raise RuntimeError(f"{name} exited ({child.returncode})")
        return 0
    except (OSError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr, flush=True)
        return 1
    finally:
        for _, child in reversed(children):
            if child.poll() is None:
                child.terminate()
        deadline = time.monotonic() + 8
        for _, child in reversed(children):
            try:
                child.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == "__main__":
    raise SystemExit(main())
