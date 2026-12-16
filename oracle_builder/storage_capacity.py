"""Shared storage failure and retry admission checks."""
from __future__ import annotations

import errno
import os
import shutil
import sqlite3
from pathlib import Path

STORAGE_EXHAUSTED = "storage_exhausted"
STORAGE_EXHAUSTED_EXIT = 73


def is_storage_exhausted(error: BaseException | None) -> bool:
    while error is not None:
        if isinstance(error, OSError) and error.errno == errno.ENOSPC:
            return True
        if isinstance(error, sqlite3.OperationalError) and getattr(error, "sqlite_errorcode", None) == sqlite3.SQLITE_FULL:
            return True
        error = error.__cause__
    return False


def has_storage_capacity(path: Path, *, minimum_free_bytes: int = 1024**3) -> bool:
    """Leave headroom for archive staging, metadata writes, and new files."""
    try:
        while not path.exists() and path != path.parent:
            path = path.parent
        if shutil.disk_usage(path).free < minimum_free_bytes:
            return False
        if hasattr(os, "statvfs"):
            stats = os.statvfs(path)
            if stats.f_files and stats.f_favail < 128:
                return False
        return True
    except OSError:
        return False
