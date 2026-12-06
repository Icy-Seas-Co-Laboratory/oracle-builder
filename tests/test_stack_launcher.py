import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import pytest


LAUNCHER = Path(__file__).resolve().parents[1] / "scripts/start_oracle_stack.sh"


def launcher_environment(tmp_path, uv_script):
    commands = tmp_path / "bin"
    commands.mkdir()
    for name, body in {"uv": uv_script, "npm": "exit 0", "curl": "exit 22"}.items():
        path = commands / name
        path.write_text("#!/bin/bash\n" + body + "\n")
        path.chmod(0o755)
    (commands / "python3").symlink_to(sys.executable)
    environment = {
        **os.environ,
        "PATH": f"{commands}:/usr/bin:/bin",
        "ORACLE_RUNTIME_DIR": str(tmp_path / "runtime"),
        "ORACLE_ACCELERATOR": "cpu",
        "ORACLE_STACK_SKIP_SETUP": "1",
        "ORACLE_STACK_SKIP_ACCELERATOR_CHECK": "1",
        "ORACLE_HOST": "127.0.0.1",
        "ORACLE_STARTUP_TIMEOUT_SECONDS": "20",
    }
    # Exercise the real port validation without touching the running stack.
    with socket.socket() as first, socket.socket() as second, socket.socket() as third:
        for connection, name in zip(
            (first, second, third),
            ("ORCHESTRATOR", "INFERENCE", "WEBGUI"),
        ):
            connection.bind(("127.0.0.1", 0))
            environment[f"ORACLE_{name}_PORT"] = str(connection.getsockname()[1])
    return environment, tmp_path / "runtime/logs"


def test_restarts_preserve_service_logs_and_archive_legacy_file(tmp_path):
    environment, logs = launcher_environment(tmp_path, "echo startup-diagnostic; exit 17")
    logs.mkdir(parents=True)
    (logs / "orchestrator.log").write_text("previous launch\n")

    for _ in range(2):
        result = subprocess.run(
            ["/bin/bash", str(LAUNCHER)], env=environment,
            capture_output=True, text=True, timeout=10,
        )
        assert result.returncode == 1, result.stderr

    archives = list(logs.glob("orchestrator-before-*.log"))
    assert len(archives) == 1
    assert archives[0].read_text() == "previous launch\n"
    sessions = [path for path in logs.glob("orchestrator-*.log") if path not in archives]
    assert len(sessions) == 2
    assert all(path.read_text() == "startup-diagnostic\n" for path in sessions)
    assert (logs / "orchestrator.log").is_symlink()
    assert (logs / "orchestrator.log").resolve() in sessions
    lifecycle = list(logs.glob("stack-*.log"))
    assert len(lifecycle) == 2
    for path in lifecycle:
        content = path.read_text()
        assert "reason=command failed at line" in content
        assert "(status 1) exit_status=1" in content
        assert "orchestrator pid=" in content
        assert "exit_status=17" in content


@pytest.mark.parametrize("termination_signal", [signal.SIGTERM, signal.SIGINT])
def test_launcher_records_signal_and_exit_status(tmp_path, termination_signal):
    environment, logs = launcher_environment(tmp_path, "exec /bin/sleep 60")
    process = subprocess.Popen(
        ["/bin/bash", str(LAUNCHER)], env=environment,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            latest = logs / "stack.log"
            if latest.exists() and "Started orchestrator" in latest.read_text():
                break
            assert process.poll() is None
            time.sleep(0.02)
        else:
            pytest.fail("mock orchestrator did not start")
        process.send_signal(termination_signal)
        assert process.wait(timeout=5) == 128 + termination_signal
        content = latest.read_text()
        assert f"reason={termination_signal.name} received" in content
        assert f"exit_status={128 + termination_signal}" in content
        assert "orchestrator pid=" in content
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
