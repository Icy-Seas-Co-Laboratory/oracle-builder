"""Small cross-platform advisory locks for Oracle-owned files."""
from __future__ import annotations

import errno
import os
import time
from typing import IO, Any


_WINDOWS = os.name == "nt"

if _WINDOWS:
    import msvcrt
else:
    import fcntl


def _contention(error: OSError) -> bool:
    return error.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}


def acquire_exclusive_file_lock(handle: IO[Any], *, blocking: bool = True) -> bool:
    """Lock one persistent file range, returning false only for nonblocking contention.

    Windows does not provide ``flock``. Its CRT can lock byte zero beyond an
    empty file's end, so every process contends on that same range without
    reading or writing through another process's mandatory lock. ``LK_LOCK``
    stops retrying after ten seconds; the explicit nonblocking loop retains
    POSIX's unbounded blocking behavior without hiding unrelated storage errors.
    """
    descriptor = handle.fileno()
    if not _WINDOWS:
        operation = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
        try:
            fcntl.flock(descriptor, operation)
            return True
        except OSError as exc:
            if not blocking and _contention(exc):
                return False
            raise

    while True:
        os.lseek(descriptor, 0, os.SEEK_SET)
        try:
            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
            return True
        except OSError as exc:
            if not _contention(exc):
                raise
            if not blocking:
                return False
            time.sleep(0.05)


def release_file_lock(handle: IO[Any]) -> None:
    descriptor = handle.fileno()
    if _WINDOWS:
        os.lseek(descriptor, 0, os.SEEK_SET)
        msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
