from __future__ import annotations

import errno

import pytest

from oracle_builder import _file_lock


class _FakeMsvcrt:
    LK_NBLCK = 1
    LK_UNLCK = 2
    calls: list[tuple[int, int, int]] = []
    failures: list[OSError] = []

    @classmethod
    def locking(cls, descriptor: int, operation: int, length: int) -> None:
        cls.calls.append((descriptor, operation, length))
        if cls.failures:
            raise cls.failures.pop(0)


@pytest.fixture
def windows_backend(monkeypatch):
    _FakeMsvcrt.calls = []
    _FakeMsvcrt.failures = []
    monkeypatch.setattr(_file_lock, "_WINDOWS", True)
    monkeypatch.setattr(_file_lock, "msvcrt", _FakeMsvcrt, raising=False)
    return _FakeMsvcrt


def test_windows_blocking_lock_retries_contention_and_unlocks(
    monkeypatch, tmp_path, windows_backend,
):
    waits = []
    windows_backend.failures = [OSError(errno.EACCES, "locked by another process")]
    monkeypatch.setattr(_file_lock.time, "sleep", waits.append)
    lock_path = tmp_path / "publication.lock"

    with lock_path.open("w+b") as handle:
        assert _file_lock.acquire_exclusive_file_lock(handle)
        _file_lock.release_file_lock(handle)
    assert lock_path.read_bytes() == b""

    operations = [call[1] for call in windows_backend.calls]
    assert operations == [
        windows_backend.LK_NBLCK,
        windows_backend.LK_NBLCK,
        windows_backend.LK_UNLCK,
    ]
    assert waits == [0.05]


def test_windows_nonblocking_lock_reports_only_contention(tmp_path, windows_backend):
    windows_backend.failures = [OSError(errno.EACCES, "locked by another process")]
    with (tmp_path / "publication.lock").open("w+b") as handle:
        assert not _file_lock.acquire_exclusive_file_lock(handle, blocking=False)

    windows_backend.failures = [OSError(errno.EIO, "storage failure")]
    with (tmp_path / "publication-error.lock").open("w+b") as handle:
        with pytest.raises(OSError, match="storage failure"):
            _file_lock.acquire_exclusive_file_lock(handle, blocking=False)
