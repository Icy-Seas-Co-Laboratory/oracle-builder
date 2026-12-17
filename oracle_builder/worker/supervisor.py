"""Bounded process-group termination while the parent retains lease control."""
from __future__ import annotations
import errno
import gzip
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time
import tempfile

from oracle_builder.storage_capacity import STORAGE_EXHAUSTED_EXIT
from oracle_builder.worker.executor_child import EVENT_PREFIX, RESULT_MARKER


_FAILURE_LOG_TAIL_BYTES = 4 * 1024 * 1024
_FAILURE_LOG_LIMIT = 20
_RESIDENT_IDLE_SECONDS = 120


def _retain_failure_log(scratch: Path) -> Path | None:
    """Keep a bounded diagnostic tail outside disposable execution scratch."""
    source = scratch / 'executor.log'
    if not source.is_file():
        return None
    failures = scratch.parent / 'failure-logs'
    target = failures / f'{scratch.name}.log.gz'
    temporary = failures / f'.{scratch.name}.{os.getpid()}.tmp'
    try:
        failures.mkdir(mode=0o700, exist_ok=True)
        os.chmod(failures, 0o700)
        with source.open('rb') as log, temporary.open('xb') as output:
            os.chmod(temporary, 0o600)
            log.seek(max(0, source.stat().st_size - _FAILURE_LOG_TAIL_BYTES))
            with gzip.GzipFile(fileobj=output, mode='wb') as compressed:
                compressed.write(log.read(_FAILURE_LOG_TAIL_BYTES))
        os.replace(temporary, target)
    except OSError:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        return None
    try:
        for old in sorted(failures.glob('*.log.gz'), key=lambda path: path.stat().st_mtime, reverse=True)[_FAILURE_LOG_LIMIT:]:
            old.unlink(missing_ok=True)
    except OSError:
        pass
    return target


def _process_group_exists(process_group_id: int) -> bool:
    """Return whether a process group still has a live member."""
    try:
        os.killpg(process_group_id, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def terminate_process_group(process, *, grace_seconds=2, process_group_id: int | None = None):
    """Terminate a session leader and every descendant in its process group.

    ``Popen.poll()`` only describes the leader. A multiprocessing child can
    outlive that leader, so signal the process group even after the direct
    child has exited.
    """
    process_group_id = process.pid if process_group_id is None else process_group_id
    if not _process_group_exists(process_group_id):
        if process.poll() is None:
            # Restricted hosts can deny process-group signals. Preserve the
            # old best-effort leader cleanup there; production workers run on
            # Linux where the group is available.
            try:
                process.terminate()
            except ProcessLookupError:
                return
            try:
                process.wait(timeout=grace_seconds)
            except subprocess.TimeoutExpired:
                try:
                    process.kill()
                except ProcessLookupError:
                    return
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        return
    try:
        os.killpg(process_group_id, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + max(0.0, float(grace_seconds))
    while time.monotonic() < deadline:
        # Reap a dead leader promptly. A dead leader may remain as a zombie
        # while descendants still need the rest of the grace period.
        process.poll()
        if not _process_group_exists(process_group_id):
            break
        time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
    if _process_group_exists(process_group_id):
        try:
            os.killpg(process_group_id, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if process.poll() is None:
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


class ResidentInference:
    """One GPU subprocess and its private immutable model materialization."""

    def __init__(self, scratch_root: Path, key):
        self.workspace = tempfile.TemporaryDirectory(prefix="resident-inference-", dir=scratch_root)
        self.key = key
        self.model_path = None
        self.model_grant_digest = None
        self.process = None
        self.last_used = time.monotonic()

    def expired(self) -> bool:
        return (time.monotonic() - self.last_used >= _RESIDENT_IDLE_SECONDS
                or (self.process is not None and self.process.poll() is not None))

    def close(self) -> None:
        process, self.process = self.process, None
        if process is not None:
            terminate_process_group(process)
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            process.stdout.close()
        self.workspace.cleanup()


def _start_executor(argument: str, *, resident: bool):
    environment = dict(os.environ)
    # Deployment secrets belong to the parent; execution receives only local
    # materializations. Remove the known worker/operator credentials.
    for key in list(environment):
        if 'TOKEN' in key or 'SECRET' in key or 'PASSWORD' in key:
            environment.pop(key)
    # Descendants of this executor must remain in its process group. The
    # executor uses this marker to avoid creating an isolated calibration
    # session that would escape worker cancellation.
    environment['ORACLE_SUPERVISED_EXECUTION'] = '1'
    return subprocess.Popen([sys.executable, '-m', 'oracle_builder.worker.executor_child', argument],
        stdin=subprocess.PIPE if resident else None,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True, env=environment,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))


def execute_supervised(*, work_unit, inputs, configuration, staging, emit_event, control, resident: ResidentInference | None = None):
    scratch = staging.parent
    request_path, result_path = scratch / 'executor-request.json', scratch / 'executor-result.json'
    request = {'work_unit': work_unit, 'inputs': {key: str(value) for key,value in inputs.items()},
        'configuration': str(configuration) if configuration else None, 'staging': str(staging),
        'control_file': str(control.control_file), 'result_path': str(result_path)}
    request_path.write_text(json.dumps(request, allow_nan=False))
    os.chmod(request_path, 0o600)
    if resident is None:
        process = _start_executor(str(request_path), resident=False)
    else:
        if resident.process is None:
            resident.process = _start_executor("--resident-inference", resident=True)
        process = resident.process
        process.stdin.write(json.dumps(str(request_path)) + "\n")
        process.stdin.flush()
    result_ready = threading.Event()
    keep_process = False
    events = queue.Queue(maxsize=256)
    def collect():
        # A full disk must not stop draining stdout or block the child.
        log = None
        try:
            try:
                log = (scratch / 'executor.log').open('w')
            except OSError:
                pass
            for line in process.stdout:
                if resident is not None and line.rstrip() == RESULT_MARKER:
                    result_ready.set()
                    break
                if log is not None:
                    try:
                        log.write(line)
                    except OSError:
                        try:
                            log.close()
                        except OSError:
                            pass
                        log = None
                if line.startswith(EVENT_PREFIX):
                    try:
                        event = json.loads(line[len(EVENT_PREFIX):])
                        control.progress(event['event'], event.get('data'))
                        events.put_nowait(event)
                    except (ValueError, KeyError, OSError, queue.Full):
                        pass
        finally:
            if log is not None:
                try:
                    log.close()
                except OSError:
                    pass
    reader = threading.Thread(target=collect, daemon=True)
    reader.start()
    telemetry_done = threading.Event()
    def send_events():
        while not telemetry_done.is_set():
            try:
                event = events.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                emit_event(event['event'], event['message'], event.get('data'))
            except Exception:
                pass
    sender = threading.Thread(target=send_events, daemon=True)
    sender.start()
    try:
        while process.poll() is None and not result_ready.is_set():
            control.check()
            time.sleep(0.1)
        control.check()
        reader.join(timeout=1)
        if process.returncode:
            if process.returncode == STORAGE_EXHAUSTED_EXIT:
                raise OSError(errno.ENOSPC, 'Execution child ran out of scratch space')
            saved_log = _retain_failure_log(scratch)
            detail = ''
            if result_path.is_file():
                try:
                    failure = json.loads(result_path.read_text()).get('execution_error', {})
                    detail = f"{failure.get('type', '')}: {failure.get('message', '')}".strip(': ')
                except (OSError, ValueError, AttributeError):
                    pass
            if not detail:
                log_path = scratch / 'executor.log'
                if log_path.is_file():
                    with log_path.open('rb') as log:
                        log.seek(max(0, log_path.stat().st_size - 1200))
                        detail = log.read(1200).decode(errors='replace')
            suffix = f' [diagnostic log: {saved_log}]' if saved_log else ''
            raise RuntimeError(f'Execution child exited with status {process.returncode}: {detail[:1400]}{suffix}')
        if not result_path.is_file():
            raise RuntimeError('Execution child did not write its result')
        result = json.loads(result_path.read_text())
        if resident is not None and not result_ready.is_set():
            raise RuntimeError("Resident inference child exited before acknowledging the request")
        keep_process = resident is not None
        return result
    finally:
        telemetry_done.set()
        if not keep_process:
            if resident is not None:
                resident.close()
            else:
                terminate_process_group(process)
                if process.stdout:
                    process.stdout.close()
