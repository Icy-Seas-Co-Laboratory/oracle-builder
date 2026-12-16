"""Verified immutable artifact cache for pull workers.

The runtime supplies delivery bytes; this cache never treats a reference as a
path or trust a manifest carried only by those bytes.  Every reuse verifies the
content digest pinned in the authenticated delivery grant.
"""
from __future__ import annotations

import errno
import hashlib
import os
from pathlib import Path
import re
import shutil
import sys
import time
from contextlib import contextmanager
from typing import Any, BinaryIO, Callable, Mapping

from oracle_data_contracts.artifacts import (
    ArtifactIntegrityError,
    ArtifactRef,
    copy_verified_directory,
    directory_content_digest,
)
from oracle_builder._file_lock import acquire_exclusive_file_lock, release_file_lock
from oracle_builder.storage_capacity import has_storage_capacity

CACHE_FREE_SPACE_TARGET = 4 * 1024**3
CACHE_MAX_IDLE_SECONDS = 7 * 24 * 60 * 60
_CACHE_KEY = re.compile(r"[0-9a-f]{64}")
_DOWNLOAD_NAME = re.compile(r"\.([0-9a-f]{64})\.\d+\.tmp")
_QUARANTINE_NAME = re.compile(r"([0-9a-f]{64})-\d+")


def prune_representation_cache(root: Path, *, minimum_free_bytes: int, max_idle_seconds: int) -> None:
    """Evict old raw embeddings without touching active fits or saved models."""
    if not root.is_dir():
        return
    cutoff = time.time() - max_idle_seconds
    entries = []
    for path in root.iterdir():
        if re.fullmatch(r'[0-9a-f]{64}', path.name) and path.is_dir() and not path.is_symlink():
            try:
                entries.append((path.stat().st_mtime, path))
            except FileNotFoundError:
                continue
    for last_used, path in sorted(entries):
        pressure = not has_storage_capacity(root, minimum_free_bytes=minimum_free_bytes)
        if not pressure and last_used >= cutoff:
            break
        with (root / f'{path.name}.lock').open('a') as lock:
            if not acquire_exclusive_file_lock(lock, blocking=False):
                continue
            if path.exists() and (pressure or path.stat().st_mtime < cutoff):
                shutil.rmtree(path, ignore_errors=True)


def _copy_cached_file(reader: BinaryIO, writer: BinaryIO) -> None:
    """Clone data into an independent inode where the filesystem supports it."""
    if sys.platform.startswith("linux"):
        import fcntl
        try:
            fcntl.ioctl(writer.fileno(), 0x40049409, reader.fileno())  # Linux FICLONE
            return
        except OSError as exc:
            if exc.errno not in {errno.EOPNOTSUPP, errno.EXDEV, errno.ENOTTY, errno.EINVAL, errno.ENOSYS, errno.EPERM}:
                raise
    shutil.copyfileobj(reader, writer, length=1024 * 1024)


class ArtifactCacheError(RuntimeError):
    pass


class WorkerArtifactCache:
    def __init__(self, root: str | Path, *, max_entries: int = 32,
                 max_bytes: int = 8 * 1024**3) -> None:
        self.root = Path(root).expanduser().resolve()
        self.max_entries = max(1, int(max_entries))
        self.max_bytes = max(1, int(max_bytes))
        self.entries = self.root / "entries"; self.quarantine = self.root / "quarantine"
        self.entries.mkdir(parents=True, exist_ok=True); self.quarantine.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _expected(delivery: Mapping[str, Any]) -> str:
        digest = delivery.get("content_manifest_sha256")
        if not isinstance(digest, str) or len(digest) != 64:
            raise ArtifactCacheError("delivery grant lacks a pinned directory content digest")
        return digest.lower()

    def _key(self, ref: ArtifactRef, digest: str) -> str:
        return hashlib.sha256(f"{ref.uri}\0{digest}".encode()).hexdigest()

    def _valid(self, path: Path, expected: str) -> bool:
        payload = path / "payload"
        if not payload.is_dir() or payload.is_symlink():
            return False
        try:
            return directory_content_digest(payload) == expected
        except ArtifactIntegrityError:
            # A corrupted cache can contain links, sockets, or malformed
            # inventory entries. Treat every such shape as an invalid entry
            # so the caller quarantines it before a later retry downloads a
            # trusted snapshot.
            return False

    def _quarantine(self, path: Path) -> None:
        if path.exists():
            target = self.quarantine / f"{path.name}-{time.time_ns()}"
            os.replace(path, target)

    def _lock(self, key: str, *, blocking: bool):
        """Acquire a persistent inode lock; kernel releases it on process death."""
        path = self.entries / f".{key}.lock"
        handle = path.open("a+")
        try:
            acquired = acquire_exclusive_file_lock(handle, blocking=blocking)
        except Exception:
            handle.close()
            raise
        if acquired:
            return handle
        handle.close()
        return None

    @staticmethod
    def _unlock(handle) -> None:
        try:
            release_file_lock(handle)
        finally:
            handle.close()

    def materialize(
        self, ref: ArtifactRef, delivery: Mapping[str, Any],
        download: Callable[[Path], Path],
    ) -> Path:
        """Return a verified payload directory, fetching through ``download`` on miss.

        ``download(destination)`` must create and return a materialized artifact
        root whose payload lives at ``root/payload``. It receives only a
        worker-owned temporary path.
        """
        expected = self._expected(delivery); key = self._key(ref, expected); entry = self.entries / key
        lock = self._lock(key, blocking=True)
        if lock is None:
            raise ArtifactCacheError("timed out waiting for artifact cache materialization")
        try:
            return self._materialize_locked(key, entry, expected, download)
        finally:
            self._unlock(lock)

    def _materialize_locked(self, key: str, entry: Path, expected: str, download: Callable[[Path], Path]) -> Path:
            if entry.exists():
                if self._valid(entry, expected):
                    os.utime(entry, None); self._evict(); return entry / "payload"
                self._quarantine(entry)
                raise ArtifactCacheError("cached artifact content digest mismatch; entry quarantined")
            temporary = self.entries / f".{key}.{time.time_ns()}.tmp"; temporary.mkdir()
            try:
                materialized = Path(download(temporary)).resolve()
                if not materialized.is_relative_to(temporary) or not (materialized / "payload").is_dir():
                    raise ArtifactCacheError("delivery callback returned an unsafe or incomplete materialization")
                if directory_content_digest(materialized / "payload") != expected:
                    raise ArtifactCacheError("downloaded artifact content digest does not match its authenticated grant")
                os.replace(materialized, entry)
            except Exception:
                shutil.rmtree(temporary, ignore_errors=True); raise
            finally:
                if temporary.exists(): shutil.rmtree(temporary, ignore_errors=True)
            self._evict(); return entry / "payload"

    @contextmanager
    def acquire(self, ref: ArtifactRef, delivery: Mapping[str, Any], download: Callable[[Path], Path]):
        """Pin one cached payload while a caller copies/uses it."""
        expected = self._expected(delivery); key = self._key(ref, expected)
        lock = self._lock(key, blocking=True)
        if lock is None: raise ArtifactCacheError("could not acquire artifact cache entry")
        try:
            yield self._materialize_locked(key, self.entries / key, expected, download)
        finally:
            self._unlock(lock)

    def materialize_to(self, ref: ArtifactRef, delivery: Mapping[str, Any], download: Callable[[Path], Path], destination: str | Path) -> Path:
        with self.acquire(ref, delivery, download) as payload:
            manifest = copy_verified_directory(payload, Path(destination), copy_data=_copy_cached_file)
            if manifest.digest_sha256 != self._expected(delivery):
                raise ArtifactCacheError("verified cache copy does not match its authenticated grant")
            return Path(destination)

    def prune(self) -> None:
        """Reclaim expired cache data and restore headroom without invalidating leases."""
        now = time.time()
        for directory, pattern in ((self.entries, _DOWNLOAD_NAME), (self.quarantine, _QUARANTINE_NAME)):
            for path in directory.iterdir():
                match = pattern.fullmatch(path.name)
                if not match or path.is_symlink() or not path.is_dir():
                    continue
                lock = self._lock(match[1], blocking=False)
                if lock is None:
                    continue
                try:
                    if path.exists() and (now - path.stat().st_mtime >= 24 * 60 * 60
                                          or not has_storage_capacity(self.root, minimum_free_bytes=CACHE_FREE_SPACE_TARGET)):
                        shutil.rmtree(path, ignore_errors=True)
                finally:
                    self._unlock(lock)
        self._evict(maintaining=True)

    def _evict(self, *, maintaining: bool = False) -> None:
        candidates = []
        for path in self.entries.iterdir():
            if _CACHE_KEY.fullmatch(path.name) and path.is_dir() and not path.is_symlink():
                try:
                    candidates.append((path.stat().st_mtime, path))
                except FileNotFoundError:
                    continue
        candidates.sort()
        sizes = {path: _tree_size(path) for _, path in candidates}
        total = sum(sizes.values())
        count = len(candidates)
        cutoff = time.time() - CACHE_MAX_IDLE_SECONDS
        for last_used, path in candidates:
            pressure = maintaining and not has_storage_capacity(self.root, minimum_free_bytes=CACHE_FREE_SPACE_TARGET)
            over_budget = count > self.max_entries or total > self.max_bytes
            expired = maintaining and last_used < cutoff
            if not (pressure or over_budget or expired):
                break
            lock = self._lock(path.name, blocking=False)
            if lock is None: continue
            try:
                # A concurrent hit refreshes the entry before releasing its lock.
                if path.exists() and (pressure or over_budget or path.stat().st_mtime < cutoff):
                    shutil.rmtree(path, ignore_errors=True)
                if not path.exists():
                    count -= 1
                    total -= sizes[path]
            finally:
                self._unlock(lock)


def _tree_size(path: Path) -> int:
    total = 0
    for directory, _, files in os.walk(path):
        for name in files:
            try:
                total += (Path(directory) / name).stat(follow_symlinks=False).st_size
            except FileNotFoundError:
                continue
    return total
