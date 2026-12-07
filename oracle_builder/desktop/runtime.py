"""Private supervisor used by the Oracle Builder desktop application.

It starts only a fixed orchestrator and resident-inference command shape.  The
desktop shell communicates with it over an authenticated loopback endpoint, so
stopping a runtime never relies on killing an arbitrary PID from a stale file.
"""
from __future__ import annotations

import argparse
import csv
import errno
from contextlib import ExitStack, suppress
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Iterable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def _write_protected_fd(descriptor: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(descriptor, view)
        if written <= 0:
            raise OSError("protected file write did not make progress")
        view = view[written:]
    os.fsync(descriptor)


def _protected_write(path: Path, data: bytes, *, replace: bool) -> bool:
    """Publish protected bytes without exposing plaintext before protection."""

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise RuntimeError(f"protected file target is not a regular file: {path}")
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    # Preserve the caller's concrete path flavor in tests that exercise the
    # Windows branch from a POSIX host.
    temporary = path.__class__(temporary_name)
    try:
        os.chmod(temporary, 0o600)
        if os.name == "nt":
            _restrict_windows_secret(temporary)
        _write_protected_fd(descriptor, data)
        os.close(descriptor)
        descriptor = -1
        if replace:
            if path.is_symlink() or (path.exists() and not path.is_file()):
                raise RuntimeError(f"protected file target is not a regular file: {path}")
            os.replace(temporary, path)
        else:
            try:
                os.link(temporary, path)
            except FileExistsError:
                return False
        if os.name != "nt":
            directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
            with suppress(OSError):
                directory = os.open(path.parent, directory_flags)
                try: os.fsync(directory)
                finally: os.close(directory)
        return True
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        with suppress(FileNotFoundError): temporary.unlink()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    _protected_write(path, json.dumps(value, sort_keys=True).encode("utf-8"), replace=True)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"could not read desktop runtime state: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError("desktop runtime state must be an object")
    return data


def _secret(path: Path) -> str:
    if path.exists():
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"desktop secret is not a regular file: {path}")
        if os.name == "nt":
            _restrict_windows_secret(path)
        elif path.stat().st_mode & 0o077:
            raise RuntimeError(f"desktop secret has unsafe permissions: {path}")
        value = path.read_text(encoding="utf-8").strip()
        if value:
            return value
        raise RuntimeError(f"desktop secret is empty: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    value = secrets.token_urlsafe(32)
    if _protected_write(path, (value + "\n").encode("utf-8"), replace=False):
        return value
    # A concurrent creator won the exclusive publication race. Read only its
    # fully written, already protected file through the ordinary validation.
    return _secret(path)


def _restrict_windows_secret(path: Path) -> None:
    """Give only the current user and LocalSystem access to one secret file.

    ``chmod(600)`` has no portable DACL meaning on NTFS. This fixed `icacls`
    invocation changes only this file, removes inherited access, and installs
    explicit ACEs for the current user's SID and LocalSystem.
    """
    try:
        result = subprocess.run(["whoami", "/user", "/fo", "csv", "/nh"], check=True, text=True, capture_output=True)
        rows = list(csv.reader([result.stdout.strip()]))
        sid = rows[0][-1] if rows and rows[0] else ""
        if not sid.startswith("S-1-"):
            raise RuntimeError("could not determine current Windows user SID")
        subprocess.run(["icacls", str(path), "/inheritance:r", "/grant:r", f"*{sid}:(F)", "*S-1-5-18:(F)"], check=True, text=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError, csv.Error) as exc:
        raise RuntimeError(f"could not restrict Windows desktop secret ACL: {exc}") from exc


@dataclass(frozen=True)
class RuntimeConfig:
    runtime_dir: str
    workspace_root: str
    python: str
    orchestrator_port: int = 8110
    inference_port: int = 8111
    accelerator: str = "cpu"
    worker_profiles: str | None = None

    @property
    def root(self) -> Path:
        return Path(self.runtime_dir).expanduser().resolve()

    @property
    def workspace(self) -> Path:
        return Path(self.workspace_root).expanduser().resolve()

    def validate(self) -> None:
        if self.accelerator not in {"cpu", "metal", "cuda"}:
            raise RuntimeError("accelerator must be cpu, metal, or cuda")
        if not self.workspace.is_dir():
            raise RuntimeError(f"workspace root does not exist: {self.workspace}")
        executable = Path(self.python).expanduser()
        if not executable.is_file():
            raise RuntimeError(f"Python runtime does not exist: {executable}")
        for value in (self.orchestrator_port, self.inference_port):
            if not 1024 <= value <= 65535:
                raise RuntimeError("desktop ports must be between 1024 and 65535")
        if self.orchestrator_port == self.inference_port:
            raise RuntimeError("orchestrator and inference ports must differ")


def _config_path(root: Path) -> Path:
    return root / "desktop-runtime.json"


def _state_path(root: Path) -> Path:
    return root / "desktop-runtime-state.json"


def _lock_path(root: Path) -> Path:
    return root / "desktop-runtime.lock"


def _acquire_runtime_lock(root: Path) -> int:
    descriptor = os.open(_lock_path(root), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        if os.name == "nt":
            import msvcrt
            if os.fstat(descriptor).st_size == 0:
                os.write(descriptor, b"\0")
            os.lseek(descriptor, 0, os.SEEK_SET)
            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(descriptor)
        raise RuntimeError("another Oracle desktop supervisor or configuration operation is already running") from exc
    return descriptor


def _release_runtime_lock(descriptor: int) -> None:
    if os.name == "nt":
        import msvcrt
        with suppress(OSError):
            os.lseek(descriptor, 0, os.SEEK_SET)
            msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        with suppress(OSError): fcntl.flock(descriptor, fcntl.LOCK_UN)
    os.close(descriptor)


def _birth(pid: int) -> str | None:
    try:
        import psutil
        process = psutil.Process(pid)
        if process.status() == psutil.STATUS_ZOMBIE:
            return None
        return f"{pid}:{process.create_time():.6f}"
    except Exception:
        return None


def _same(record: dict[str, Any]) -> bool:
    try:
        expected = record.get("birth")
        actual = _birth(int(record["pid"]))
        return isinstance(expected, str) and bool(expected) and actual is not None and actual == expected
    except (KeyError, TypeError, ValueError):
        return False


class _OwnedProcess:
    """A process handle whose immutable birth identity gates every action."""

    def __init__(self, record: dict[str, Any], process: subprocess.Popen[Any] | None = None):
        pid = int(record["pid"])
        birth = record.get("birth")
        if not isinstance(birth, str) or not birth:
            raise RuntimeError("owned process record requires a birth identity")
        self.pid = pid
        self.birth = birth
        group_id = record.get("group_id")
        self.group_id = int(group_id) if isinstance(group_id, int) else None
        self._process = process

    @property
    def record(self) -> dict[str, Any]:
        return {
            "pid": self.pid,
            "birth": self.birth,
            **({"group_id": self.group_id} if self.group_id is not None else {}),
        }

    def poll(self) -> int | None:
        if self._process is not None:
            exit_code = self._process.poll()
            if exit_code is not None:
                return exit_code
        return None if _same(self.record) else 1

    def wait(self, timeout: float | None = None) -> int:
        if self._process is not None:
            return self._process.wait(timeout=timeout)
        deadline = time.monotonic() + (timeout or 1e9)
        while self.poll() is None and time.monotonic() < deadline: time.sleep(0.05)
        if self.poll() is None: raise subprocess.TimeoutExpired(["adopted"], timeout)
        return 1

    def terminate(self) -> None:
        if _same(self.record):
            import psutil
            psutil.Process(self.pid).terminate()

    def kill(self) -> None:
        if _same(self.record):
            import psutil
            psutil.Process(self.pid).kill()


class _AdoptedProcess(_OwnedProcess):
    """Birth-verified handle for a child inherited from a dead supervisor."""


def _load_config(root: Path) -> RuntimeConfig:
    data = _read_json(_config_path(root))
    try:
        config = RuntimeConfig(**data)
    except TypeError as exc:
        raise RuntimeError(f"invalid desktop runtime configuration: {exc}") from exc
    config.validate()
    return config


def configure(args: argparse.Namespace) -> int:
    root = Path(args.runtime_dir).expanduser().resolve()
    config = RuntimeConfig(
        runtime_dir=str(root), workspace_root=str(Path(args.workspace_root).expanduser().resolve()),
        python=str(Path(args.python).expanduser().resolve()), orchestrator_port=args.orchestrator_port,
        inference_port=args.inference_port, accelerator=args.accelerator,
        worker_profiles=str(Path(args.worker_profiles).expanduser().resolve()) if args.worker_profiles else None,
    )
    existing_config = _config_path(root)
    if existing_config.exists() or existing_config.is_symlink():
        raise RuntimeError("desktop configuration is create-only; use start/status for this configuration or edit it manually only while the runtime is stopped")
    config.validate()
    if root.exists() and (root.is_symlink() or not root.is_dir()):
        raise RuntimeError(f"runtime directory is not a regular directory: {root}")
    if not root.exists():
        root.mkdir(parents=True, mode=0o700)
    descriptor = _acquire_runtime_lock(root)
    try:
        config_path = _config_path(root)
        if config_path.exists() or config_path.is_symlink():
            raise RuntimeError("desktop configuration is create-only; use start/status for this configuration or edit it manually only while the runtime is stopped")
        state_path = _state_path(root)
        if state_path.is_symlink() or (state_path.exists() and not state_path.is_file()):
            raise RuntimeError("desktop runtime ledger is not a regular file; configuration was not changed")
        ledger = _read_json(state_path) if state_path.exists() else {}
        records = [
            record
            for record in (ledger.get("children") or {}).values()
            if isinstance(record, dict)
        ]
        records.extend(record for record in (ledger.get("survivors") or []) if isinstance(record, dict))
        if _same(ledger) or any(_same(record) for record in records):
            raise RuntimeError("live Oracle desktop runtime ownership exists; configuration was not changed")
        payload = json.dumps(asdict(config), sort_keys=True).encode("utf-8")
        if not _protected_write(config_path, payload, replace=False):
            raise RuntimeError("desktop configuration is create-only; existing configuration was not changed")
    finally:
        _release_runtime_lock(descriptor)
    print(json.dumps({"runtime_dir": str(root), "configured": True}, sort_keys=True))
    return 0


def _ledger_process_records(ledger: dict[str, Any]) -> list[dict[str, Any]]:
    records = [
        record
        for record in (ledger.get("children") or {}).values()
        if isinstance(record, dict)
    ]
    records.extend(record for record in (ledger.get("survivors") or []) if isinstance(record, dict))
    return records


def _live_ledger_records(root: Path) -> list[dict[str, Any]]:
    try:
        return [record for record in _ledger_process_records(_read_json(_state_path(root))) if _same(record)]
    except RuntimeError:
        return []


def _validated_control_response(root: Path, ledger: dict[str, Any], value: object) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    supervisor = value.get("supervisor")
    if not isinstance(supervisor, dict) or supervisor != {"pid": ledger.get("pid"), "birth": ledger.get("birth")}:
        return None
    if not _same(supervisor):
        return None
    try:
        response_root = Path(str(value.get("runtime_dir", ""))).expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    return value if response_root == root else None


def _request_state(root: Path, method: str = "GET") -> dict[str, Any] | None:
    state_file = _state_path(root)
    if not state_file.exists():
        return None
    state = _read_json(state_file)
    if not _same(state):
        return None
    port, token = state.get("control_port"), state.get("control_token")
    if not isinstance(port, int) or not isinstance(token, str):
        return None
    request = Request(f"http://127.0.0.1:{port}/state", method=method, headers={"Authorization": f"Bearer {token}"})
    try:
        with urlopen(request, timeout=2) as response:  # noqa: S310 -- loopback state endpoint
            value = json.loads(response.read())
            return _validated_control_response(root, state, value)
    except HTTPError as exc:
        try:
            value = json.loads(exc.read())
            return _validated_control_response(root, state, value)
        except (OSError, ValueError, json.JSONDecodeError):
            return None
    except (URLError, OSError, ValueError):
        return None


def status(args: argparse.Namespace) -> int:
    root = Path(args.runtime_dir).expanduser().resolve()
    state = _request_state(root)
    if state:
        print(json.dumps(state, sort_keys=True)); return 0
    try:
        ledger = _read_json(_state_path(root))
        children = ledger.get("children", {})
        live = {name: _same(record) for name, record in children.items() if isinstance(record, dict)}
        survivor_live = any(_same(record) for record in ledger.get("survivors", ()) if isinstance(record, dict))
        if any(live.values()) or survivor_live:
            print(json.dumps({"state": "degraded", "runtime_dir": str(root), "children": live, "error": "supervisor is unavailable while owned children survive"}, sort_keys=True)); return 4
    except RuntimeError:
        pass
    print(json.dumps({"state": "stopped", "runtime_dir": str(root)}, sort_keys=True)); return 3


def credentials(args: argparse.Namespace) -> int:
    root = Path(args.runtime_dir).expanduser().resolve()
    config = _load_config(root)
    token = _secret(config.root / "secrets" / "operator.token")
    print(json.dumps({"orchestrator_url": f"http://127.0.0.1:{config.orchestrator_port}", "operator_token": token}, sort_keys=True))
    return 0


def _private_python_environment() -> dict[str, str]:
    environment = os.environ.copy()
    for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        environment.pop(name, None)
    environment.update({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"})
    return environment


def _available_local_ports(config: RuntimeConfig) -> RuntimeConfig:
    """Reserve both loopback addresses during selection so they stay distinct."""
    ports = {}
    occupied = {}
    with ExitStack() as reservations:
        for field in ("orchestrator_port", "inference_port"):
            preferred = getattr(config, field)
            listener = reservations.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
            if os.name == "nt":
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                listener.bind(("127.0.0.1", preferred))
            except OSError as exc:
                if exc.errno not in {errno.EADDRINUSE, errno.EACCES} and getattr(exc, "winerror", None) not in {10013, 10048}:
                    raise
                occupied[field] = listener
                continue
            listener.listen(1)
            ports[field] = preferred
        for field, listener in occupied.items():
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            ports[field] = listener.getsockname()[1]
    return replace(config, **ports)


def start(args: argparse.Namespace) -> int:
    root = Path(args.runtime_dir).expanduser().resolve()
    current = _request_state(root)
    if current:
        if current.get("state") == "running":
            print(json.dumps(current, sort_keys=True)); return 0
        raise RuntimeError(f"desktop runtime is {current.get('state', 'not ready')}; inspect it before starting")
    config = _load_config(root)
    command = [config.python, "-m", "oracle_builder.desktop.runtime", "run", "--runtime-dir", str(root)]
    if getattr(args, "auto_ports", False):
        command.append("--auto-ports")
    environment = _private_python_environment()
    kwargs: dict[str, Any] = {"stdin": subprocess.DEVNULL, "stderr": subprocess.STDOUT, "close_fds": True, "env": environment}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
    else:
        kwargs["start_new_session"] = True
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    with (logs / "supervisor.log").open("ab", buffering=0) as log:
        process = subprocess.Popen(command, stdout=log, **kwargs)
    deadline = time.monotonic() + args.timeout_seconds
    while time.monotonic() < deadline:
        current = _request_state(root)
        if current:
            if current.get("state") == "running":
                print(json.dumps(current, sort_keys=True)); return 0
            if current.get("state") in {"degraded", "stopping"}:
                raise RuntimeError(f"desktop runtime became {current['state']} during startup")
        if process.poll() is not None:
            raise RuntimeError("Local services exited during startup. Open the runtime logs for details.")
        time.sleep(0.1)
    raise RuntimeError("Local services did not become ready. Open the runtime logs for details.")


def stop(args: argparse.Namespace) -> int:
    root = Path(args.runtime_dir).expanduser().resolve()
    result = _request_state(root, method="DELETE")
    if result and result.get("error"):
        raise RuntimeError(str(result["error"]))
    if result is None:
        if _live_ledger_records(root):
            raise RuntimeError("desktop supervisor is unavailable while owned children survive; runtime is degraded, not stopped")
        print(json.dumps({"state": "stopped", "runtime_dir": str(root)}, sort_keys=True))
        return 0
    deadline = time.monotonic() + args.timeout_seconds
    while time.monotonic() < deadline:
        current = _request_state(root)
        if current is None:
            if _live_ledger_records(root):
                time.sleep(0.1)
                continue
            print(json.dumps({"state": "stopped", "runtime_dir": str(root)}, sort_keys=True))
            return 0
        if current.get("state") == "degraded":
            raise RuntimeError(str(current.get("error") or "desktop runtime stopped only partially; owned children survive"))
        time.sleep(0.1)
    raise RuntimeError("desktop runtime did not stop; it remains available for inspection")


class Supervisor:
    def __init__(self, config: RuntimeConfig):
        self.config = config
        self.root = config.root
        self.root.mkdir(parents=True, exist_ok=True)
        self.logs = self.root / "logs"; self.logs.mkdir(exist_ok=True)
        self.children: dict[str, Any] = {}
        self.created_children: set[str] = set()
        self.survivors: dict[str, _OwnedProcess] = {}
        self.stopping = threading.Event()
        self.stop_lock = threading.Lock()
        self.partial_stop_error: str | None = None
        self.cleanup_only = False
        self.control_token = secrets.token_urlsafe(32)
        self.server: ThreadingHTTPServer | None = None
        self.lock_fd: int | None = None
        self.supervisor_record: dict[str, Any] | None = None

    def _acquire_lock(self) -> None:
        descriptor = _acquire_runtime_lock(self.root)
        birth = _birth(os.getpid())
        if birth is None:
            os.close(descriptor)
            raise RuntimeError("could not record Oracle desktop supervisor identity")
        self.lock_fd = descriptor
        self.supervisor_record = {"pid": os.getpid(), "birth": birth}
        payload = json.dumps(self.supervisor_record).encode()
        os.lseek(descriptor, 0, os.SEEK_SET)
        os.write(descriptor, payload)
        os.ftruncate(descriptor, len(payload))
        os.fsync(descriptor)

    def _release_lock(self) -> None:
        if self.lock_fd is None:
            return
        _release_runtime_lock(self.lock_fd)
        self.lock_fd = None

    def _spawn(self, name: str, arguments: list[str], environment: dict[str, str]) -> None:
        log = (self.logs / f"{name}.log").open("ab", buffering=0)
        kwargs: dict[str, Any] = {"stdin": subprocess.DEVNULL, "stdout": log, "stderr": subprocess.STDOUT, "env": environment, "close_fds": True}
        if os.name == "nt": kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        else: kwargs["start_new_session"] = True
        process = subprocess.Popen(arguments, **kwargs)
        birth = _birth(process.pid)
        if birth is None:
            process.terminate()
            with suppress(subprocess.TimeoutExpired): process.wait(timeout=5)
            raise RuntimeError(f"could not record process identity for {name}")
        self.children[name] = _OwnedProcess({
            "pid": process.pid,
            "birth": birth,
            **({"group_id": process.pid} if os.name != "nt" else {}),
        }, process)
        self.created_children.add(name)

    def start(self) -> None:
        # A SIGKILLed supervisor may leave detached process groups alive. Do
        # not overwrite that ledger or create a competing core service; the
        # operator must inspect/recover the explicitly degraded runtime.
        try: prior = _read_json(_state_path(self.root))
        except RuntimeError: prior = {}
        for name, record in prior.get("children", {}).items():
            if name in {"inference", "orchestrator"} and isinstance(record, dict) and _same(record):
                self.children[name] = _AdoptedProcess(record)
        for index, record in enumerate(prior.get("survivors", ())):
            if isinstance(record, dict) and _same(record):
                self.survivors[f"prior:{index}:{record['pid']}"] = _AdoptedProcess(record)
        if self.survivors:
            self.partial_stop_error = "a prior partial stop left owned descendant processes; only cleanup is available"
            self.cleanup_only = True
            self._start_control()
            return
        db = self.root / "orchestrator.sqlite"
        if not self.children:
            self._initialize_private_database(db)
        operator_token = _secret(self.root / "secrets" / "operator.token")
        inference_token = _secret(self.root / "secrets" / "inference.token")
        roles = json.dumps({"operator": sha256(operator_token.encode()).hexdigest()})
        cache = self.root / "cache"
        matplotlib_cache = cache / "matplotlib"; keras_cache = cache / "keras"; xdg_cache = cache / "xdg"
        for directory in (matplotlib_cache, keras_cache, xdg_cache):
            directory.mkdir(parents=True, exist_ok=True)
        base_env = _private_python_environment()
        base_env.update({"ORACLE_INFERENCE_RUNTIME_TOKEN": inference_token, "ORACLE_ACCELERATOR": self.config.accelerator, "ORACLE_ACCELERATOR_BACKEND": self.config.accelerator, "PYTHONDONTWRITEBYTECODE": "1", "MPLCONFIGDIR": str(matplotlib_cache), "KERAS_HOME": str(keras_cache), "XDG_CACHE_HOME": str(xdg_cache)})
        artifacts = self.root / "artifacts"
        desktop_profile = self._desktop_profile() if not self.config.worker_profiles else None
        inference = [self.config.python, "-m", "oracle_builder.inference.server_v2", "--database", str(db), "--workspace-root", str(self.config.workspace), "--artifact-root", str(artifacts), "--host", "127.0.0.1", "--port", str(self.config.inference_port)]
        if "inference" not in self.children: self._spawn("inference", inference, base_env)
        orchestrator = [self.config.python, "-m", "oracle_builder.orchestration.cli", "--database", str(db), "--workspace-root", str(self.config.workspace), "--artifact-root", str(artifacts), "--runs-root", str(self.config.workspace / "runs"), "--datasets-root", str(self.config.workspace / "datasets"), "--log-root", str(self.logs), "--host", "127.0.0.1", "--port", str(self.config.orchestrator_port), "--inference-runtime-url", f"http://127.0.0.1:{self.config.inference_port}", "--role-tokens-sha256", roles]
        orchestrator += ["--worker-deployment-profiles", self.config.worker_profiles or str(desktop_profile)]
        if "orchestrator" not in self.children: self._spawn("orchestrator", orchestrator, base_env)
        self._wait_for_core_readiness(operator_token)
        if desktop_profile is not None:
            self._provision_desktop_worker(operator_token)
        self._set_runtime_admission(operator_token, open=True)
        self._start_control()

    @staticmethod
    def _initialize_private_database(database: Path) -> None:
        """Complete schema initialization before core processes may race it."""

        from oracle_builder.orchestration.database import connect

        connection = connect(database)
        connection.close()

    def _wait_for_core_readiness(self, operator_token: str, timeout_seconds: float = 90.0) -> None:
        """Require both fixed core services to answer their readiness routes."""

        deadline = time.monotonic() + timeout_seconds
        ready = {"inference": False, "orchestrator": False}
        urls = {
            "inference": f"http://127.0.0.1:{self.config.inference_port}/internal/v2/health",
            "orchestrator": f"http://127.0.0.1:{self.config.orchestrator_port}/health/ready",
        }
        while time.monotonic() < deadline:
            for name, process in self.children.items():
                if name in ready and process.poll() is not None:
                    raise RuntimeError(f"{name} exited before becoming ready")
            for name, url in urls.items():
                if ready[name]:
                    continue
                headers = {"Authorization": f"Bearer {operator_token}"} if name == "orchestrator" else {}
                try:
                    with urlopen(Request(url, headers=headers), timeout=0.5) as response:  # noqa: S310 -- fixed loopback readiness endpoints
                        value = json.loads(response.read())
                    if name == "inference":
                        ready[name] = isinstance(value, dict) and value.get("status") == "ok"
                    else:
                        ready[name] = isinstance(value, dict) and value.get("database") == "ready"
                except (HTTPError, URLError, OSError, ValueError, json.JSONDecodeError):
                    pass
            if all(ready.values()):
                return
            time.sleep(0.1)
        missing = ", ".join(name for name, is_ready in ready.items() if not is_ready)
        raise RuntimeError(f"Oracle desktop core readiness timed out: {missing}")

    def _desktop_profile(self) -> Path:
        """Write the one fixed local-process recipe owned by this runtime."""
        profile = self.root / "desktop-worker-profile.json"
        credentials = self.root / "worker-credentials"; scratch = self.root / "worker-scratch"
        credentials.mkdir(exist_ok=True); scratch.mkdir(exist_ok=True)
        token = self.root / "secrets" / "desktop-worker-registration.token"
        _atomic_json(profile, {"profiles": [{"profile_id": "desktop-local", "provider": "local-process", "orchestrator_url": f"http://127.0.0.1:{self.config.orchestrator_port}", "credentials_root": str(credentials), "scratch_root": str(scratch), "executors": ["train"], "registration_token_file": str(token), "capabilities": {"desktop_owned": "true"}}]})
        return profile

    def _api(self, path: str, token: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        data = json.dumps(payload).encode() if payload is not None else None
        request = Request(f"http://127.0.0.1:{self.config.orchestrator_port}{path}", data=data, headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
        with urlopen(request, timeout=3) as response:  # noqa: S310 -- fixed authenticated loopback API
            value = json.loads(response.read())
        return value if isinstance(value, dict) else {}

    def _provision_desktop_worker(self, operator_token: str) -> None:
        """Persist one stopped deployment; the GUI alone chooses when to start it."""
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            try:
                pools = self._api("/v1/worker-pools", operator_token).get("pools", [])
                pool = next((entry for entry in pools if entry.get("name") == "Desktop local pool"), None)
                if pool is None:
                    pool = self._api("/v1/worker-pools", operator_token, {"name": "Desktop local pool", "allowed_actions": ["train"], "max_workers": 1})
                    registration = pool.pop("registration_token", "")
                    if not isinstance(registration, str) or not registration: raise RuntimeError("desktop pool did not return registration token")
                    token_path = self.root / "secrets" / "desktop-worker-registration.token"
                    _protected_write(token_path, (registration + "\n").encode("utf-8"), replace=True)
                deployments = self._api("/v1/worker-deployments", operator_token).get("deployments", [])
                deployment = next((entry for entry in deployments if entry.get("name") == "Desktop local worker"), None)
                if deployment is None:
                    deployment = self._api("/v1/worker-deployments", operator_token, {"name": "Desktop local worker", "pool_id": pool["pool_id"], "profile_id": "desktop-local"})
                _atomic_json(self.root / "desktop-worker.json", {"pool_id": pool["pool_id"], "deployment_id": deployment["deployment_id"]})
                return
            except (URLError, OSError, ValueError, KeyError, RuntimeError):
                time.sleep(0.2)
        raise RuntimeError("desktop local worker provisioning did not become ready")

    def _safe_stop_context(self, operator_token: str) -> dict[str, Any]:
        admission = self._api("/v1/runtime-admission", operator_token)
        admission_open = admission.get("open")
        if admission_open not in {True, False, 0, 1}:
            raise RuntimeError("runtime admission state is invalid; runtime was not stopped")
        context: dict[str, Any] = {"original_admission_open": bool(admission_open)}
        marker = self.root / "desktop-worker.json"
        if not marker.exists():
            return context
        managed = _read_json(marker)
        deployment_id, pool_id = managed.get("deployment_id"), managed.get("pool_id")
        if not isinstance(deployment_id, str) or not deployment_id or not isinstance(pool_id, str) or not pool_id:
            raise RuntimeError("desktop worker marker is invalid; runtime was not stopped")
        context.update({"deployment_id": deployment_id, "pool_id": pool_id})
        return context

    def _set_runtime_admission(self, operator_token: str, *, open: bool) -> None:
        result = self._api("/v1/runtime-admission", operator_token, {"open": open})
        if bool(result.get("open", not open)) is not open:
            raise RuntimeError("runtime admission could not be changed")

    def _close_runtime_admission(self, operator_token: str) -> None:
        closed = self._api("/v1/runtime-admission", operator_token, {"open": False})
        if bool(closed.get("open", True)):
            raise RuntimeError("runtime admission could not be closed; runtime was not stopped")

    def _restore_runtime_admission(self, context: dict[str, Any], operator_token: str) -> None:
        if not context["original_admission_open"]:
            return
        restored = self._api("/v1/runtime-admission", operator_token, {"open": True})
        if not bool(restored.get("open", False)):
            raise RuntimeError("runtime admission remains closed")

    def _verify_all_workers_idle(self, operator_token: str) -> None:
        leases = self._api("/v1/worker-leases", operator_token).get("leases")
        if not isinstance(leases, list) or any(not isinstance(lease, dict) for lease in leases):
            raise RuntimeError("could not verify complete worker lease activity; runtime was not stopped")
        busy = [lease for lease in leases if lease.get("status") in {"active", "publication_pending", "publication_paused"}]
        if busy:
            raise RuntimeError("worker activity is still in progress; pause/yield or finish it before stopping this runtime")

    def _stop_desktop_deployment(self, context: dict[str, Any], operator_token: str) -> None:
        deployment_id = context.get("deployment_id")
        if not isinstance(deployment_id, str):
            return
        deployment = self._api(f"/v1/worker-deployments/{deployment_id}", operator_token)
        if deployment.get("desired_state") == "running" or deployment.get("state") == "running":
            self._api(f"/v1/worker-deployments/{deployment_id}:stop", operator_token, {"timeout_seconds": 15})

    def _prepare_safe_stop(self, *, verify_inference: bool = True) -> None:
        operator_token = _secret(self.root / "secrets" / "operator.token")
        context: dict[str, Any] | None = None
        try:
            context = self._safe_stop_context(operator_token)
            self._close_runtime_admission(operator_token)
            self._verify_all_workers_idle(operator_token)
            if verify_inference:
                self._refuse_busy_inference()
            self._stop_desktop_deployment(context, operator_token)
            # A completed runtime stop leaves its global claim gate closed.
            # The next explicit start reopens it only after both cores and
            # the desktop deployment configuration are ready.
            context = None
        except Exception as exc:
            if context is not None:
                try:
                    self._restore_runtime_admission(context, operator_token)
                except Exception as restore_exc:
                    self.partial_stop_error = "runtime admission remains closed after safe-stop refusal"
                    raise RuntimeError(self.partial_stop_error) from restore_exc
            if isinstance(exc, RuntimeError):
                raise
            raise RuntimeError(f"could not safely stop desktop worker: {exc}") from exc

    def _stop_desktop_worker_if_idle(self) -> None:
        """Compatibility helper for the worker-only safe-stop phase."""
        self._prepare_safe_stop(verify_inference=False)

    def _refuse_busy_inference(self) -> None:
        """Never terminate the resident inference service without durable proof."""
        token = _secret(self.root / "secrets" / "operator.token")
        try:
            response = self._api("/v1/inference-runs?limit=500", token)
        except (URLError, OSError, ValueError) as exc:
            raise RuntimeError(f"could not verify inference activity; runtime was not stopped: {exc}") from exc
        runs = response.get("inference_runs", response.get("runs"))
        if not isinstance(runs, list):
            raise RuntimeError("could not verify inference activity; runtime was not stopped")
        if len(runs) >= 500:
            raise RuntimeError("inference activity may be incomplete; runtime was not stopped")
        active = [run for run in runs if isinstance(run, dict) and str(run.get("status", run.get("state", ""))) in {"running", "queued", "submitted", "dispatching", "validating"}]
        if active:
            raise RuntimeError("inference work is active; cancel or finish it before stopping this runtime")

    @staticmethod
    def _record(process: Any) -> dict[str, Any]:
        record = getattr(process, "record", None)
        if isinstance(record, dict):
            return dict(record)
        return {"pid": int(process.pid), "birth": _birth(int(process.pid))}

    def _ledger(self, *, survivors: Iterable[dict[str, Any]] | None = None) -> dict[str, Any]:
        if not isinstance(self.supervisor_record, dict):
            birth = _birth(os.getpid())
            if birth is None:
                raise RuntimeError("could not record Oracle desktop supervisor identity")
            self.supervisor_record = {"pid": os.getpid(), "birth": birth}
        value: dict[str, Any] = {
            **self.supervisor_record,
            "runtime_dir": str(self.root),
            "children": {name: self._record(process) for name, process in self.children.items()},
            "survivors": list(survivors) if survivors is not None else [
                self._record(process) for process in self.survivors.values()
            ],
        }
        if self.server is not None:
            value.update({"control_port": self.server.server_port, "control_token": self.control_token})
        return value

    def _payload(self) -> dict[str, Any]:
        children = {
            name: {**self._record(process), "exit_code": process.poll()}
            for name, process in self.children.items()
        }
        core_ready = set(children) == {"inference", "orchestrator"} and all(value["exit_code"] is None for value in children.values())
        state = "stopping" if self.stopping.is_set() else ("running" if core_ready and not self.partial_stop_error else "degraded")
        return {
            "state": state,
            "runtime_dir": str(self.root),
            "supervisor": dict(self.supervisor_record or {}),
            "orchestrator_url": f"http://127.0.0.1:{self.config.orchestrator_port}",
            "inference_port": self.config.inference_port,
            "accelerator": self.config.accelerator,
            "children": children,
            **({"error": self.partial_stop_error} if self.partial_stop_error else {}),
        }

    def _start_control(self) -> None:
        supervisor = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, _format: str, *_args: object) -> None: pass
            def _authorized(self) -> bool:
                return secrets.compare_digest(self.headers.get("Authorization", ""), f"Bearer {supervisor.control_token}")
            def do_GET(self) -> None:
                if self.path != "/state" or not self._authorized(): self.send_error(403); return
                body = json.dumps(supervisor._payload()).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            def do_DELETE(self) -> None:
                if self.path != "/state" or not self._authorized(): self.send_error(403); return
                try:
                    if not supervisor.cleanup_only:
                        supervisor._prepare_safe_stop()
                except RuntimeError as exc:
                    body = json.dumps({**supervisor._payload(), "error": str(exc)}).encode()
                    self.send_response(409); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body); return
                body = json.dumps({**supervisor._payload(), "state": "stopping"}).encode()
                self.send_response(202); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
                threading.Thread(target=lambda: supervisor.stop(verify_activity=False), daemon=True).start()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        _atomic_json(_state_path(self.root), self._ledger())

    def _tree_records(self, name: str, process: Any) -> list[dict[str, Any]]:
        leader = self._record(process)
        records: dict[tuple[int, str], dict[str, Any]] = {}

        def add(record: dict[str, Any]) -> None:
            if _same(record):
                records[(int(record["pid"]), str(record["birth"]))] = {
                    **record,
                    "service": name,
                    "leader": int(record["pid"]) == int(leader["pid"]),
                }

        add(leader)
        try:
            import psutil
        except ImportError:
            return list(records.values())
        try:
            if os.name == "nt" and _same(leader):
                for child in psutil.Process(int(leader["pid"])).children(recursive=True):
                    birth = _birth(child.pid)
                    if birth is not None:
                        add({"pid": child.pid, "birth": birth})
            elif os.name != "nt":
                group_id = int(leader.get("group_id", leader["pid"]))
                for candidate in psutil.process_iter(["pid"]):
                    try:
                        if os.getpgid(candidate.pid) == group_id:
                            birth = _birth(candidate.pid)
                            if birth is not None:
                                add({"pid": candidate.pid, "birth": birth, "group_id": group_id})
                    except (OSError, psutil.Error):
                        continue
        except (OSError, psutil.Error):
            pass
        return list(records.values())

    @staticmethod
    def _signal_records(records: Iterable[dict[str, Any]], *, force: bool) -> None:
        ordered = sorted(records, key=lambda record: bool(record.get("leader")))
        for record in ordered:
            if not _same(record):
                continue
            try:
                if os.name == "nt":
                    import psutil
                    process = psutil.Process(int(record["pid"]))
                    process.kill() if force else process.terminate()
                else:
                    os.kill(int(record["pid"]), signal.SIGKILL if force else signal.SIGTERM)
            except (OSError, ProcessLookupError):
                continue
            except Exception as exc:
                if exc.__class__.__module__.startswith("psutil"):
                    continue
                raise

    @staticmethod
    def _wait_records(records: Iterable[dict[str, Any]], deadline: float) -> list[dict[str, Any]]:
        records = list(records)
        while time.monotonic() < deadline:
            live = [record for record in records if _same(record)]
            if not live:
                return []
            time.sleep(0.05)
        return [record for record in records if _same(record)]

    def stop(self, *, verify_activity: bool = True, cleanup_created_only: bool = False) -> None:
        with self.stop_lock:
            if self.stopping.is_set():
                return
            # Do this before setting the stopping flag or touching child services:
            # a refusal leaves the authenticated supervisor and its work intact.
            if verify_activity:
                self._prepare_safe_stop()
            self.stopping.set()
            if cleanup_created_only:
                targets = {name: process for name, process in self.children.items() if name in self.created_children}
            else:
                targets = {**self.children, **self.survivors}
            records: list[dict[str, Any]] = []
            for name, process in targets.items():
                records.extend(self._tree_records(name, process))

            # Signal the intact POSIX groups while their birth-verified leaders
            # still exist, then signal each immutable tree record as a fallback.
            if os.name != "nt":
                for process in targets.values():
                    record = self._record(process)
                    if _same(record):
                        with suppress(OSError): os.killpg(int(record.get("group_id", process.pid)), signal.SIGTERM)
            self._signal_records(records, force=False)
            survivors = self._wait_records(records, time.monotonic() + 20)
            if survivors:
                # Re-enumerate POSIX groups before force so descendants that
                # appeared during cooperative shutdown cannot be orphaned.
                if os.name != "nt":
                    known = {(record["pid"], record["birth"]): record for record in records}
                    for name, process in targets.items():
                        for record in self._tree_records(name, process):
                            known[(record["pid"], record["birth"])] = record
                    records = list(known.values())
                    survivors = [record for record in records if _same(record)]
                self._signal_records(survivors, force=True)
                survivors = self._wait_records(survivors, time.monotonic() + 5)

            # Poll owned Popen handles once more to reap exited leaders.
            for process in targets.values():
                process.poll()

            untargeted_children = [
                self._record(process)
                for name, process in self.children.items()
                if name not in targets and process.poll() is None
            ]
            untargeted_survivors = [
                self._record(process)
                for name, process in self.survivors.items()
                if name not in targets and process.poll() is None
            ]
            if survivors or untargeted_children or untargeted_survivors:
                _atomic_json(_state_path(self.root), self._ledger(survivors=[*survivors, *untargeted_survivors]))
                if survivors and not cleanup_created_only:
                    self.survivors = {
                        f"survivor:{record['pid']}": _AdoptedProcess(record)
                        for record in survivors
                    }
                    self.partial_stop_error = "desktop runtime stopped only partially; owned processes survive"
                    self.cleanup_only = True
                    self.stopping.clear()
                    raise RuntimeError(self.partial_stop_error)
                return

            with suppress(FileNotFoundError): _state_path(self.root).unlink()
            if self.server:
                self.server.shutdown()

    def run(self, *, auto_ports: bool = False) -> int:
        self._acquire_lock()
        try:
            if auto_ports and not _live_ledger_records(self.root):
                previous = _load_config(self.root)
                self.config = _available_local_ports(previous)
                if self.config != previous:
                    _atomic_json(_config_path(self.root), asdict(self.config))
                    print(
                        f"Selected available local ports {self.config.orchestrator_port} (orchestrator) "
                        f"and {self.config.inference_port} (inference) after checking "
                        f"{previous.orchestrator_port} and {previous.inference_port}.",
                        flush=True,
                    )
            self.start()
        except Exception:
            try:
                self.stop(verify_activity=False, cleanup_created_only=True)
            finally:
                self._release_lock()
            raise
        assert self.server is not None
        def signal_stop(_signum: int, _frame: object) -> None: threading.Thread(target=self.stop, daemon=True).start()
        with suppress(ValueError): signal.signal(signal.SIGTERM, signal_stop); signal.signal(signal.SIGINT, signal_stop)
        try: self.server.serve_forever(poll_interval=0.2)
        finally:
            try:
                self.stop()
            finally:
                self._release_lock()
        return 0


def run(args: argparse.Namespace) -> int:
    return Supervisor(_load_config(Path(args.runtime_dir).expanduser().resolve())).run(auto_ports=args.auto_ports)


def main() -> None:
    parser = argparse.ArgumentParser(description="Oracle Builder desktop runtime supervisor")
    sub = parser.add_subparsers(dest="command", required=True)
    configure_p = sub.add_parser("configure"); configure_p.add_argument("--runtime-dir", required=True); configure_p.add_argument("--workspace-root", required=True); configure_p.add_argument("--python", default=sys.executable); configure_p.add_argument("--orchestrator-port", type=int, default=8110); configure_p.add_argument("--inference-port", type=int, default=8111); configure_p.add_argument("--accelerator", default="cpu"); configure_p.add_argument("--worker-profiles")
    for command in ("start", "stop"):
        entry = sub.add_parser(command); entry.add_argument("--runtime-dir", required=True); entry.add_argument("--timeout-seconds", type=float, default=30)
        if command == "start":
            entry.add_argument("--auto-ports", action="store_true", help="Use available loopback ports if preferred ports are occupied.")
    status_p = sub.add_parser("status"); status_p.add_argument("--runtime-dir", required=True)
    credentials_p = sub.add_parser("credentials"); credentials_p.add_argument("--runtime-dir", required=True)
    run_p = sub.add_parser("run"); run_p.add_argument("--runtime-dir", required=True)
    run_p.add_argument("--auto-ports", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        result = {"configure": configure, "start": start, "stop": stop, "status": status, "credentials": credentials, "run": run}[args.command](args)
    except (RuntimeError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    raise SystemExit(result)


if __name__ == "__main__": main()
