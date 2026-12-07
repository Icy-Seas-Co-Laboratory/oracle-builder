from argparse import Namespace
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import os
import signal
import subprocess
import time

import pytest

from oracle_builder.desktop import runtime


def test_private_runtime_imports_all_cross_platform_lock_consumers():
    from oracle_builder.orchestration.service import Orchestrator
    from oracle_builder.posthoc.shared_cache import reusable_representation_cache
    from oracle_builder.training.distribution import gpu_lease_scope
    from oracle_builder.worker.cache import WorkerArtifactCache

    assert callable(Orchestrator._worker_output_file_lock)
    assert callable(reusable_representation_cache)
    assert callable(gpu_lease_scope)
    assert callable(WorkerArtifactCache._lock)


def test_configure_persists_private_runtime_configuration(tmp_path, capsys):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    root = tmp_path / "runtime"

    assert runtime.configure(Namespace(
        runtime_dir=str(root), workspace_root=str(workspace), python=sys.executable,
        orchestrator_port=18110, inference_port=18111, accelerator="cpu", worker_profiles=None,
    )) == 0

    configured = runtime._load_config(root)
    assert configured.workspace == workspace
    assert Path(configured.python) == Path(sys.executable).resolve()
    if os.name != "nt":
        assert root.stat().st_mode & 0o077 == 0
        assert (root / "desktop-runtime.json").stat().st_mode & 0o077 == 0
    assert '"configured": true' in capsys.readouterr().out


def test_configure_rejects_missing_workspace(tmp_path):
    with pytest.raises(RuntimeError, match="workspace root does not exist"):
        runtime.configure(Namespace(
            runtime_dir=str(tmp_path / "runtime"), workspace_root=str(tmp_path / "missing"), python=sys.executable,
            orchestrator_port=18110, inference_port=18111, accelerator="cpu", worker_profiles=None,
        ))


def test_configure_refuses_existing_config_without_changing_bytes_or_directory_mode(tmp_path):
    workspace = tmp_path / "workspace"; workspace.mkdir()
    root = tmp_path / "runtime"
    args = Namespace(
        runtime_dir=str(root), workspace_root=str(workspace), python=sys.executable,
        orchestrator_port=18110, inference_port=18111, accelerator="cpu", worker_profiles=None,
    )
    runtime.configure(args)
    config_path = runtime._config_path(root)
    original = config_path.read_bytes()
    if os.name != "nt":
        root.chmod(0o750)

    with pytest.raises(RuntimeError, match="create-only"):
        runtime.configure(Namespace(**{**vars(args), "orchestrator_port": 19110}))

    assert config_path.read_bytes() == original
    if os.name != "nt":
        assert root.stat().st_mode & 0o077 == 0o050


def test_configure_preserves_mode_of_preexisting_runtime_directory(tmp_path):
    if os.name == "nt":
        pytest.skip("POSIX directory mode assertion")
    workspace = tmp_path / "workspace"; workspace.mkdir()
    root = tmp_path / "runtime"; root.mkdir(mode=0o755)

    runtime.configure(Namespace(
        runtime_dir=str(root), workspace_root=str(workspace), python=sys.executable,
        orchestrator_port=18110, inference_port=18111, accelerator="cpu", worker_profiles=None,
    ))

    assert root.stat().st_mode & 0o077 == 0o055


def test_configure_refuses_live_ledger_without_publishing_config(tmp_path):
    workspace = tmp_path / "workspace"; workspace.mkdir()
    root = tmp_path / "runtime"; root.mkdir()
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        runtime._atomic_json(runtime._state_path(root), {
            "children": {"inference": {"pid": child.pid, "birth": runtime._birth(child.pid)}},
        })
        with pytest.raises(RuntimeError, match="live Oracle desktop runtime ownership"):
            runtime.configure(Namespace(
                runtime_dir=str(root), workspace_root=str(workspace), python=sys.executable,
                orchestrator_port=18110, inference_port=18111, accelerator="cpu", worker_profiles=None,
            ))
        assert not runtime._config_path(root).exists()
    finally:
        child.terminate(); child.wait(timeout=10)


def test_configure_refuses_held_runtime_lock_without_publishing_config(tmp_path):
    workspace = tmp_path / "workspace"; workspace.mkdir()
    root = tmp_path / "runtime"; root.mkdir()
    descriptor = runtime._acquire_runtime_lock(root)
    try:
        with pytest.raises(RuntimeError, match="already running"):
            runtime.configure(Namespace(
                runtime_dir=str(root), workspace_root=str(workspace), python=sys.executable,
                orchestrator_port=18110, inference_port=18111, accelerator="cpu", worker_profiles=None,
            ))
        assert not runtime._config_path(root).exists()
    finally:
        runtime._release_runtime_lock(descriptor)


def test_secret_rejects_world_readable_file(tmp_path):
    if os.name == "nt":
        pytest.skip("Windows validates the secret DACL rather than POSIX mode bits")
    secret = tmp_path / "operator.token"
    secret.write_text("not-safe\n", encoding="utf-8")
    secret.chmod(0o644)
    with pytest.raises(RuntimeError, match="unsafe permissions"):
        runtime._secret(secret)


def test_secret_create_and_reread(tmp_path):
    secret = tmp_path / "operator.token"
    first = runtime._secret(secret)
    assert runtime._secret(secret) == first


def test_stopped_runtime_status_is_nonfatal(tmp_path, capsys):
    assert runtime.status(Namespace(runtime_dir=str(tmp_path))) == 3
    assert '"state": "stopped"' in capsys.readouterr().out


def test_windows_secret_create_and_reread_apply_file_acl(tmp_path, monkeypatch):
    applied: list[Path] = []
    monkeypatch.setattr(runtime.os, "name", "nt")
    monkeypatch.setattr(runtime, "_restrict_windows_secret", lambda path: applied.append(path))
    secret = tmp_path / "operator.token"
    first = runtime._secret(secret)
    assert runtime._secret(secret) == first
    assert applied[0].parent == secret.parent
    assert applied[0].name.startswith(".operator.token.")
    assert applied[0].name.endswith(".tmp")
    assert applied[1] == secret


def test_windows_protected_write_applies_acl_to_empty_temp_before_plaintext(tmp_path, monkeypatch):
    events = []
    monkeypatch.setattr(runtime.os, "name", "nt")

    def protect(path):
        assert path.read_bytes() == b""
        events.append(("protect", path))

    def write(descriptor, data):
        assert events and events[-1][0] == "protect"
        events.append(("write", bytes(data)))
        os.write(descriptor, data)
        os.fsync(descriptor)

    monkeypatch.setattr(runtime, "_restrict_windows_secret", protect)
    monkeypatch.setattr(runtime, "_write_protected_fd", write)
    state = tmp_path / "desktop-runtime-state.json"

    runtime._atomic_json(state, {"control_token": "credential"})

    assert [event[0] for event in events] == ["protect", "write"]
    assert json.loads(state.read_text(encoding="utf-8"))["control_token"] == "credential"


def test_unix_secret_temp_is_mode_0600_and_destination_absent_until_publish(tmp_path, monkeypatch):
    if os.name == "nt":
        pytest.skip("POSIX mode assertion")
    secret = tmp_path / "operator.token"
    observed = []

    def write(descriptor, data):
        observed.append(os.fstat(descriptor).st_mode & 0o077)
        assert not secret.exists()
        os.write(descriptor, data)
        os.fsync(descriptor)

    monkeypatch.setattr(runtime, "_write_protected_fd", write)
    value = runtime._secret(secret)

    assert observed == [0]
    assert secret.read_text(encoding="utf-8").strip() == value
    assert secret.stat().st_mode & 0o077 == 0


def test_protected_write_refuses_symlink_and_nonregular_targets(tmp_path):
    if os.name == "nt":
        pytest.skip("symlink creation is not guaranteed for unprivileged Windows tests")
    original = tmp_path / "original"
    original.write_text("keep", encoding="utf-8")
    linked = tmp_path / "state.json"
    linked.symlink_to(original)
    with pytest.raises(RuntimeError, match="not a regular file"):
        runtime._atomic_json(linked, {"control_token": "replace"})
    assert original.read_text(encoding="utf-8") == "keep"

    directory = tmp_path / "directory-target"; directory.mkdir()
    with pytest.raises(RuntimeError, match="not a regular file"):
        runtime._protected_write(directory, b"secret", replace=True)


def test_windows_acl_helper_uses_current_sid_and_system_only(tmp_path, monkeypatch):
    calls: list[list[str]] = []
    def fake_run(command, **_kwargs):
        calls.append(command)
        if command[0] == "whoami":
            return SimpleNamespace(stdout='"DESKTOP\\operator","S-1-5-21-123"\n')
        return SimpleNamespace(stdout="")
    monkeypatch.setattr(runtime.subprocess, "run", fake_run)
    runtime._restrict_windows_secret(tmp_path / "operator.token")
    assert calls[0] == ["whoami", "/user", "/fo", "csv", "/nh"]
    assert calls[1][0] == "icacls"
    assert "/inheritance:r" in calls[1]
    assert "*S-1-5-21-123:(F)" in calls[1]
    assert "*S-1-5-18:(F)" in calls[1]


def test_active_lease_in_any_pool_refuses_core_stop_and_restores_admission(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"; workspace.mkdir()
    config = runtime.RuntimeConfig(str(tmp_path / "runtime"), str(workspace), sys.executable)
    supervisor = runtime.Supervisor(config)
    supervisor.root.mkdir(exist_ok=True)
    runtime._atomic_json(supervisor.root / "desktop-worker.json", {"pool_id": "pool", "deployment_id": "deploy"})
    monkeypatch.setattr(runtime, "_secret", lambda _path: "operator")
    calls = []
    def api(path, _token, payload=None):
        calls.append((path, payload))
        if path == "/v1/runtime-admission" and payload is None: return {"open": True}
        if path == "/v1/runtime-admission": return {"open": payload["open"]}
        if path == "/v1/worker-leases":
            return {"leases": [{"worker_id": "external-pool-worker", "status": "active"}]}
        return {}
    monkeypatch.setattr(supervisor, "_api", api)
    with pytest.raises(RuntimeError, match="pause/yield or finish"):
        supervisor._stop_desktop_worker_if_idle()
    assert calls[1] == ("/v1/runtime-admission", {"open": False})
    assert calls[-1] == ("/v1/runtime-admission", {"open": True})


def test_desktop_registration_token_uses_protected_atomic_write(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"; workspace.mkdir()
    supervisor = runtime.Supervisor(runtime.RuntimeConfig(str(tmp_path / "runtime"), str(workspace), sys.executable))
    writes = []

    def api(path, _token, payload=None):
        if path == "/v1/worker-pools" and payload is None: return {"pools": []}
        if path == "/v1/worker-pools": return {"pool_id": "pool", "registration_token": "registration"}
        if path == "/v1/worker-deployments" and payload is None: return {"deployments": []}
        return {"deployment_id": "deployment"}

    monkeypatch.setattr(supervisor, "_api", api)
    original = runtime._protected_write

    def protected(path, data, *, replace):
        writes.append((path, data, replace))
        return original(path, data, replace=replace)

    monkeypatch.setattr(runtime, "_protected_write", protected)
    supervisor._provision_desktop_worker("operator")

    token_write = next(write for write in writes if write[0].name == "desktop-worker-registration.token")
    assert token_write[1] == b"registration\n"
    assert token_write[2] is True


def test_desktop_owned_idle_worker_is_stopped(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"; workspace.mkdir()
    config = runtime.RuntimeConfig(str(tmp_path / "runtime"), str(workspace), sys.executable)
    supervisor = runtime.Supervisor(config)
    supervisor.root.mkdir(exist_ok=True)
    runtime._atomic_json(supervisor.root / "desktop-worker.json", {"pool_id": "pool", "deployment_id": "deploy"})
    calls = []
    monkeypatch.setattr(runtime, "_secret", lambda _path: "operator")
    def api(path, _token, payload=None):
        calls.append((path, payload))
        if path == "/v1/runtime-admission" and payload is None: return {"open": True}
        if path == "/v1/runtime-admission": return {"open": payload["open"]}
        if path == "/v1/worker-leases": return {"leases": []}
        if path.endswith("/deploy"): return {"desired_state": "running", "state": "running"}
        return {"deployment_id": "deploy"}
    monkeypatch.setattr(supervisor, "_api", api)
    supervisor._stop_desktop_worker_if_idle()
    assert ("/v1/worker-deployments/deploy:stop", {"timeout_seconds": 15}) in calls
    assert calls[-1] == ("/v1/worker-deployments/deploy:stop", {"timeout_seconds": 15})


def test_safe_stop_closes_claims_before_sampling_and_restores_on_busy_inference(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"; workspace.mkdir()
    supervisor = runtime.Supervisor(runtime.RuntimeConfig(str(tmp_path / "runtime"), str(workspace), sys.executable))
    supervisor.root.mkdir(exist_ok=True)
    runtime._atomic_json(supervisor.root / "desktop-worker.json", {"pool_id": "desktop-pool", "deployment_id": "desktop-deploy"})
    monkeypatch.setattr(runtime, "_secret", lambda _path: "operator")
    calls = []

    def api(path, _token, payload=None):
        calls.append((path, payload))
        if path == "/v1/runtime-admission" and payload is None:
            return {"open": True}
        if path == "/v1/runtime-admission":
            return {"open": payload["open"]}
        if path == "/v1/worker-leases":
            return {"leases": []}
        if path == "/v1/inference-runs?limit=500":
            return {"inference_runs": [{"status": "running"}]}
        raise AssertionError(f"unexpected API call: {path}")

    monkeypatch.setattr(supervisor, "_api", api)
    with pytest.raises(RuntimeError, match="inference work is active"):
        supervisor._prepare_safe_stop()

    assert calls == [
        ("/v1/runtime-admission", None),
        ("/v1/runtime-admission", {"open": False}),
        ("/v1/worker-leases", None),
        ("/v1/inference-runs?limit=500", None),
        ("/v1/runtime-admission", {"open": True}),
    ]


def test_payload_is_degraded_when_a_core_child_exits(tmp_path):
    workspace = tmp_path / "workspace"; workspace.mkdir()
    supervisor = runtime.Supervisor(runtime.RuntimeConfig(str(tmp_path / "runtime"), str(workspace), sys.executable))
    supervisor.children = {"inference": SimpleNamespace(pid=1, poll=lambda: 1)}
    assert supervisor._payload()["state"] == "degraded"


def test_inference_activity_refuses_stop(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"; workspace.mkdir()
    supervisor = runtime.Supervisor(runtime.RuntimeConfig(str(tmp_path / "runtime"), str(workspace), sys.executable))
    monkeypatch.setattr(runtime, "_secret", lambda _path: "operator")
    monkeypatch.setattr(supervisor, "_api", lambda *_args: {"inference_runs": [{"status": "running"}]})
    with pytest.raises(RuntimeError, match="inference work is active"):
        supervisor._refuse_busy_inference()


def test_missing_birth_never_matches_or_adopts(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"; workspace.mkdir()
    root = tmp_path / "runtime"; root.mkdir()
    runtime._atomic_json(root / "desktop-runtime-state.json", {"children": {"inference": {"pid": 123, "birth": None}}})
    config = runtime.RuntimeConfig(str(root), str(workspace), sys.executable)
    monkeypatch.setattr(runtime, "_birth", lambda _pid: None)
    assert runtime._same({"pid": 123, "birth": None}) is False
    supervisor = runtime.Supervisor(config)
    monkeypatch.setattr(runtime, "_secret", lambda _path: "token")
    monkeypatch.setattr(supervisor, "_spawn", lambda name, *_args: supervisor.children.__setitem__(name, SimpleNamespace(pid=100 + len(supervisor.children), poll=lambda: None)))
    monkeypatch.setattr(supervisor, "_start_control", lambda: None)
    monkeypatch.setattr(supervisor, "_provision_desktop_worker", lambda _token: None)
    monkeypatch.setattr(supervisor, "_set_runtime_admission", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(supervisor, "_wait_for_core_readiness", lambda _token: None)
    supervisor.start()
    assert not isinstance(supervisor.children["inference"], runtime._AdoptedProcess)


def test_fresh_start_initializes_private_database_before_any_child_spawn(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"; workspace.mkdir()
    supervisor = runtime.Supervisor(runtime.RuntimeConfig(
        str(tmp_path / "runtime"), str(workspace), sys.executable,
        worker_profiles=str(tmp_path / "profiles.json"),
    ))
    events = []
    monkeypatch.setattr(runtime, "_secret", lambda _path: "token")
    monkeypatch.setattr(supervisor, "_initialize_private_database", lambda path: events.append(("initialize", path)))

    def spawn(name, *_args):
        events.append(("spawn", name))
        supervisor.children[name] = SimpleNamespace(pid=100 + len(supervisor.children), poll=lambda: None)

    monkeypatch.setattr(supervisor, "_spawn", spawn)
    monkeypatch.setattr(supervisor, "_wait_for_core_readiness", lambda _token: None)
    monkeypatch.setattr(supervisor, "_set_runtime_admission", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(supervisor, "_start_control", lambda: None)

    supervisor.start()

    assert events == [
        ("initialize", supervisor.root / "orchestrator.sqlite"),
        ("spawn", "inference"),
        ("spawn", "orchestrator"),
    ]


def test_desktop_start_reopens_runtime_admission_only_after_core_readiness(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"; workspace.mkdir()
    supervisor = runtime.Supervisor(runtime.RuntimeConfig(
        str(tmp_path / "runtime"), str(workspace), sys.executable,
    ))
    events = []
    monkeypatch.setattr(runtime, "_secret", lambda _path: "token")
    monkeypatch.setattr(supervisor, "_initialize_private_database", lambda _path: None)

    def spawn(name, *_args):
        supervisor.children[name] = SimpleNamespace(pid=100 + len(supervisor.children), poll=lambda: None)

    monkeypatch.setattr(supervisor, "_spawn", spawn)
    monkeypatch.setattr(supervisor, "_wait_for_core_readiness", lambda _token: events.append("ready"))
    monkeypatch.setattr(supervisor, "_provision_desktop_worker", lambda _token: events.append("provision"))
    monkeypatch.setattr(
        supervisor,
        "_set_runtime_admission",
        lambda _token, *, open: events.append(("admission", open)),
    )
    monkeypatch.setattr(supervisor, "_start_control", lambda: events.append("control"))

    supervisor.start()

    assert events == ["ready", "provision", ("admission", True), "control"]


def test_recovery_never_initializes_database_while_adopted_core_is_live(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"; workspace.mkdir()
    root = tmp_path / "runtime"; root.mkdir()
    record = {"pid": 123, "birth": "123:live"}
    runtime._atomic_json(runtime._state_path(root), {"children": {"inference": record}})
    supervisor = runtime.Supervisor(runtime.RuntimeConfig(
        str(root), str(workspace), sys.executable,
        worker_profiles=str(tmp_path / "profiles.json"),
    ))
    monkeypatch.setattr(runtime, "_same", lambda candidate: candidate.get("birth") == record["birth"])
    monkeypatch.setattr(runtime, "_secret", lambda _path: "token")
    monkeypatch.setattr(supervisor, "_initialize_private_database", lambda _path: pytest.fail("an adopted live core owns the database"))
    spawned = []

    def spawn(name, *_args):
        spawned.append(name)
        supervisor.children[name] = SimpleNamespace(pid=456, poll=lambda: None)

    monkeypatch.setattr(supervisor, "_spawn", spawn)
    monkeypatch.setattr(supervisor, "_wait_for_core_readiness", lambda _token: None)
    monkeypatch.setattr(supervisor, "_set_runtime_admission", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(supervisor, "_start_control", lambda: None)

    supervisor.start()

    assert isinstance(supervisor.children["inference"], runtime._AdoptedProcess)
    assert spawned == ["orchestrator"]


def test_os_lock_excludes_concurrent_real_supervisors(tmp_path):
    workspace = tmp_path / "workspace"; workspace.mkdir()
    root = tmp_path / "runtime"
    script = """
import sys, time
from oracle_builder.desktop.runtime import RuntimeConfig, Supervisor
supervisor = Supervisor(RuntimeConfig(sys.argv[1], sys.argv[2], sys.executable))
try:
    supervisor._acquire_lock()
except RuntimeError:
    print('blocked', flush=True)
    raise SystemExit(0)
print('acquired', flush=True)
time.sleep(3)
supervisor._release_lock()
"""
    command = [sys.executable, "-u", "-c", script, str(root), str(workspace)]
    first = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert first.stdout is not None
        assert first.stdout.readline().strip() == "acquired"
        second = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True)
        assert second.stdout.strip() == "blocked"
    finally:
        first.terminate()
        first.wait(timeout=10)


def test_output_publication_lock_excludes_concurrent_processes(tmp_path):
    """Exercise the installed backend, including the real Windows CRT lock."""
    lock = tmp_path / "publication.lock"
    first_attempt = tmp_path / "first-attempt"
    first_entered = tmp_path / "first-entered"
    second_attempt = tmp_path / "second-attempt"
    second_entered = tmp_path / "second-entered"
    release = tmp_path / "release"
    script = """
import sys, time
from pathlib import Path
from oracle_builder.orchestration.service import Orchestrator
lock, attempt, entered, release = map(Path, sys.argv[1:])
attempt.write_text('attempted', encoding='utf-8')
with Orchestrator._worker_output_file_lock(lock):
    entered.write_text('entered', encoding='utf-8')
    if str(release) != '.':
        deadline = time.monotonic() + 15
        while not release.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError('publication lock release was not signalled')
            time.sleep(0.05)
"""
    first = subprocess.Popen([
        sys.executable, "-c", script, str(lock), str(first_attempt),
        str(first_entered), str(release),
    ])
    second = None
    try:
        deadline = time.monotonic() + 10
        while not first_entered.exists():
            assert first.poll() is None
            assert time.monotonic() < deadline
            time.sleep(0.05)
        second = subprocess.Popen([
            sys.executable, "-c", script, str(lock), str(second_attempt),
            str(second_entered), ".",
        ])
        deadline = time.monotonic() + 10
        while not second_attempt.exists():
            assert second.poll() is None
            assert time.monotonic() < deadline
            time.sleep(0.05)
        time.sleep(0.25)
        assert not second_entered.exists()
        release.write_text("release", encoding="utf-8")
        first.wait(timeout=10)
        second.wait(timeout=10)
        assert first.returncode == 0
        assert second.returncode == 0
        assert second_entered.read_text(encoding="utf-8") == "entered"
    finally:
        for process in (second, first):
            if process is not None and process.poll() is None:
                process.terminate()
                process.wait(timeout=10)


def test_adopted_process_rechecks_immutable_birth_before_every_action(monkeypatch):
    adopted = runtime._AdoptedProcess({"pid": 123, "birth": "123:original"})
    monkeypatch.setattr(runtime, "_birth", lambda _pid: "123:reused")

    assert adopted.poll() == 1
    adopted.terminate()
    adopted.kill()


def test_request_state_never_contacts_stale_supervisor_port(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    runtime._atomic_json(runtime._state_path(root), {
        "pid": 999999,
        "birth": "999999:dead",
        "control_port": 12345,
        "control_token": "stale",
    })
    monkeypatch.setattr(runtime, "urlopen", lambda *_args, **_kwargs: pytest.fail("stale control port must not be contacted"))

    assert runtime._request_state(root) is None


def test_auto_ports_keep_available_preference_and_replace_occupied_port(tmp_path):
    import socket

    with socket.socket() as occupied, socket.socket() as free:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        free.bind(("127.0.0.1", 0))
        first = occupied.getsockname()[1]
        second = free.getsockname()[1]
        free.close()
        config = runtime.RuntimeConfig(str(tmp_path), str(tmp_path), sys.executable, first, second)
        selected = runtime._available_local_ports(config)

    assert selected.orchestrator_port not in {first, second}
    assert selected.inference_port == second


def test_start_does_not_report_degraded_control_response_as_running(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "_request_state", lambda _root: {"state": "degraded"})
    monkeypatch.setattr(runtime.subprocess, "Popen", lambda *_args, **_kwargs: pytest.fail("must not launch a competing supervisor"))

    with pytest.raises(RuntimeError, match="degraded"):
        runtime.start(Namespace(runtime_dir=str(tmp_path), timeout_seconds=0.1))


def test_private_python_environment_scrubs_ambient_import_context(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/ambient/source")
    monkeypatch.setenv("PYTHONHOME", "/ambient/python")
    monkeypatch.setenv("VIRTUAL_ENV", "/ambient/conda")
    monkeypatch.setenv("ORACLE_TEST_PRESERVED", "yes")

    environment = runtime._private_python_environment()

    assert "PYTHONPATH" not in environment
    assert "PYTHONHOME" not in environment
    assert "VIRTUAL_ENV" not in environment
    assert environment["PYTHONNOUSERSITE"] == "1"
    assert environment["PYTHONDONTWRITEBYTECODE"] == "1"
    assert environment["ORACLE_TEST_PRESERVED"] == "yes"


def test_core_readiness_probes_both_fixed_services(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"; workspace.mkdir()
    supervisor = runtime.Supervisor(runtime.RuntimeConfig(
        str(tmp_path / "runtime"), str(workspace), sys.executable,
        orchestrator_port=18110, inference_port=18111,
    ))
    supervisor.children = {
        "inference": SimpleNamespace(poll=lambda: None),
        "orchestrator": SimpleNamespace(poll=lambda: None),
    }
    requested = []

    class Response:
        def __init__(self, body): self.body = body
        def __enter__(self): return self
        def __exit__(self, *_args): return False
        def read(self): return json.dumps(self.body).encode()

    def open_request(request, **_kwargs):
        requested.append((request.full_url, request.headers.get("Authorization")))
        if request.full_url.endswith("/internal/v2/health"):
            return Response({"status": "ok"})
        return Response({"status": "degraded", "database": "ready"})

    monkeypatch.setattr(runtime, "urlopen", open_request)
    supervisor._wait_for_core_readiness("operator", timeout_seconds=1)

    assert requested == [
        ("http://127.0.0.1:18111/internal/v2/health", None),
        ("http://127.0.0.1:18110/health/ready", "Bearer operator"),
    ]


def test_sigkill_recovery_adopts_exact_surviving_core_pids(tmp_path, monkeypatch):
    if os.name == "nt":
        pytest.skip("SIGKILL crash adoption is POSIX-specific")
    workspace = tmp_path / "workspace"; workspace.mkdir()
    root = tmp_path / "runtime"
    script = """
import json, os, sys, time
from oracle_builder.desktop.runtime import RuntimeConfig, Supervisor, _atomic_json, _state_path
supervisor = Supervisor(RuntimeConfig(sys.argv[1], sys.argv[2], sys.executable, worker_profiles=sys.argv[3]))
supervisor._acquire_lock()
environment = os.environ.copy()
command = [sys.executable, '-c', 'import time; time.sleep(120)']
supervisor._spawn('inference', command, environment)
supervisor._spawn('orchestrator', command, environment)
_atomic_json(_state_path(supervisor.root), supervisor._ledger())
print(json.dumps({name: process.pid for name, process in supervisor.children.items()}), flush=True)
time.sleep(120)
"""
    holder = subprocess.Popen(
        [sys.executable, "-u", "-c", script, str(root), str(workspace), str(tmp_path / "profiles.json")],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    core_pids = {}
    try:
        assert holder.stdout is not None
        core_pids = json.loads(holder.stdout.readline())
        os.kill(holder.pid, signal.SIGKILL)
        holder.wait(timeout=10)

        supervisor = runtime.Supervisor(runtime.RuntimeConfig(
            str(root), str(workspace), sys.executable, worker_profiles=str(tmp_path / "profiles.json"),
        ))
        monkeypatch.setattr(runtime, "_secret", lambda _path: "token")
        monkeypatch.setattr(supervisor, "_wait_for_core_readiness", lambda _token: None)
        monkeypatch.setattr(supervisor, "_set_runtime_admission", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(supervisor, "_start_control", lambda: None)
        monkeypatch.setattr(supervisor, "_spawn", lambda *_args: pytest.fail("live core services must be adopted, not replaced"))
        supervisor._acquire_lock()
        try:
            supervisor.start()
        finally:
            supervisor._release_lock()

        assert {name: process.pid for name, process in supervisor.children.items()} == core_pids
        assert all(isinstance(process, runtime._AdoptedProcess) for process in supervisor.children.values())
    finally:
        for pid in core_pids.values():
            if runtime._birth(pid) is not None:
                with runtime.suppress(ProcessLookupError):
                    os.killpg(pid, signal.SIGKILL)


def test_real_child_exit_changes_payload_to_degraded(tmp_path):
    workspace = tmp_path / "workspace"; workspace.mkdir()
    supervisor = runtime.Supervisor(runtime.RuntimeConfig(str(tmp_path / "runtime"), str(workspace), sys.executable))
    command = [sys.executable, "-c", "import time; time.sleep(120)"]
    supervisor._spawn("inference", command, os.environ.copy())
    supervisor._spawn("orchestrator", command, os.environ.copy())
    try:
        assert supervisor._payload()["state"] == "running"
        inference = supervisor.children["inference"]
        if os.name == "nt":
            inference.kill()
        else:
            os.killpg(inference.pid, signal.SIGKILL)
        inference.wait(timeout=10)
        assert supervisor._payload()["state"] == "degraded"
    finally:
        supervisor.stop(verify_activity=False, cleanup_created_only=True)


def test_sigterm_shutdown_reaps_real_process_group_tree(tmp_path):
    if os.name == "nt":
        pytest.skip("POSIX process-group behavior")
    workspace = tmp_path / "workspace"; workspace.mkdir()
    supervisor = runtime.Supervisor(runtime.RuntimeConfig(str(tmp_path / "runtime"), str(workspace), sys.executable))
    script = """
import subprocess, sys, time
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])
print(child.pid, flush=True)
time.sleep(120)
"""
    supervisor._spawn("inference", [sys.executable, "-u", "-c", script], os.environ.copy())
    leader = supervisor.children["inference"]
    log = supervisor.logs / "inference.log"
    deadline = time.monotonic() + 10
    descendant_pid = None
    while time.monotonic() < deadline and descendant_pid is None:
        text = log.read_text(encoding="utf-8").strip()
        if text:
            descendant_pid = int(text.splitlines()[0])
        else:
            time.sleep(0.05)
    assert descendant_pid is not None
    descendant_birth = runtime._birth(descendant_pid)

    supervisor.stop(verify_activity=False, cleanup_created_only=True)

    assert runtime._birth(leader.pid) is None
    assert runtime._same({"pid": descendant_pid, "birth": descendant_birth}) is False


def test_stop_refuses_false_stopped_when_supervisor_is_unavailable_but_child_lives(tmp_path, monkeypatch):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        root = tmp_path / "runtime"; root.mkdir()
        runtime._atomic_json(runtime._state_path(root), {
            "pid": 999999,
            "birth": "dead",
            "children": {"inference": {"pid": child.pid, "birth": runtime._birth(child.pid)}},
        })
        monkeypatch.setattr(runtime, "_request_state", lambda *_args, **_kwargs: None)
        with pytest.raises(RuntimeError, match="degraded, not stopped"):
            runtime.stop(Namespace(runtime_dir=str(root), timeout_seconds=0.1))
    finally:
        child.terminate(); child.wait(timeout=10)


def test_partial_stop_failure_retains_birth_verified_survivor_ledger(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"; workspace.mkdir()
    supervisor = runtime.Supervisor(runtime.RuntimeConfig(str(tmp_path / "runtime"), str(workspace), sys.executable))
    record = {"pid": 123, "birth": "123:owned"}
    supervisor.supervisor_record = {"pid": os.getpid(), "birth": runtime._birth(os.getpid())}
    supervisor.children = {"inference": runtime._AdoptedProcess(record)}
    monkeypatch.setattr(runtime, "_same", lambda candidate: candidate.get("birth") in {record["birth"], supervisor.supervisor_record["birth"]})
    monkeypatch.setattr(supervisor, "_tree_records", lambda _name, _process: [{**record, "service": "inference", "leader": True}])
    monkeypatch.setattr(supervisor, "_signal_records", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(supervisor, "_wait_records", lambda records, _deadline: list(records))

    with pytest.raises(RuntimeError, match="partially"):
        supervisor.stop(verify_activity=False)

    ledger = runtime._read_json(runtime._state_path(supervisor.root))
    assert ledger["survivors"][0]["pid"] == 123
    assert ledger["survivors"][0]["birth"] == "123:owned"


def test_partial_stop_ledger_recovers_as_cleanup_only_supervisor(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"; workspace.mkdir()
    root = tmp_path / "runtime"; root.mkdir()
    record = {"pid": 123, "birth": "123:survivor"}
    runtime._atomic_json(runtime._state_path(root), {"children": {}, "survivors": [record]})
    supervisor = runtime.Supervisor(runtime.RuntimeConfig(str(root), str(workspace), sys.executable))
    monkeypatch.setattr(runtime, "_same", lambda candidate: candidate.get("birth") == record["birth"])
    monkeypatch.setattr(supervisor, "_spawn", lambda *_args: pytest.fail("partial-stop recovery must not launch new core services"))
    control_started = []
    monkeypatch.setattr(supervisor, "_start_control", lambda: control_started.append(True))

    supervisor.start()

    assert control_started == [True]
    assert supervisor.partial_stop_error is not None
    assert list(supervisor.survivors.values())[0].record == record


def test_startup_failure_cleanup_kills_only_new_child_and_preserves_adopted_ledger(tmp_path):
    workspace = tmp_path / "workspace"; workspace.mkdir()
    supervisor = runtime.Supervisor(runtime.RuntimeConfig(str(tmp_path / "runtime"), str(workspace), sys.executable))
    kwargs = {"start_new_session": True} if os.name != "nt" else {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    adopted_process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], **kwargs)
    created_process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], **kwargs)
    adopted_record = {"pid": adopted_process.pid, "birth": runtime._birth(adopted_process.pid)}
    created_record = {"pid": created_process.pid, "birth": runtime._birth(created_process.pid)}
    supervisor.children = {
        "inference": runtime._AdoptedProcess(adopted_record),
        "orchestrator": runtime._OwnedProcess(created_record, created_process),
    }
    supervisor.created_children = {"orchestrator"}
    try:
        supervisor.stop(verify_activity=False, cleanup_created_only=True)

        assert runtime._same(adopted_record) is True
        assert runtime._same(created_record) is False
        ledger = runtime._read_json(runtime._state_path(supervisor.root))
        assert ledger["children"]["inference"] == adopted_record
        assert ledger["survivors"] == []
    finally:
        if runtime._same(adopted_record):
            if os.name == "nt":
                adopted_process.kill()
            else:
                os.killpg(adopted_process.pid, signal.SIGKILL)
        adopted_process.wait(timeout=10)
