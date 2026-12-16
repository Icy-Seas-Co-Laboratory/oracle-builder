"""Worker-local reuse of immutable raw embeddings across classifier fits."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import warnings
from typing import Any, Iterator, Mapping

from .cache import open_embedding_cache
from oracle_builder._file_lock import acquire_exclusive_file_lock, release_file_lock


SPLITS = ('train', 'validation', 'test')


def _complete_split(root: Path, split: str) -> bool:
    try:
        cache = open_embedding_cache(root / split / 'fused_embedding')
        count = 0
        for row in cache.iter_records():
            if row.get('label') is None or not row.get('sample_id'):
                return False
            count += 1
        return count == cache.shape[0] and cache.manifest['representation'] == 'fused_embedding'
    except (OSError, ValueError, KeyError, RuntimeError, EOFError):
        return False


def _complete(root: Path) -> bool:
    return all(_complete_split(root, split) for split in SPLITS)


@contextmanager
def reusable_representation_cache(
    run_dir: str | Path, cache_root: str | Path | None, identity: Mapping[str, Any],
) -> Iterator[None]:
    """Reuse and retain independently completed splits, including after a failed fit.

    Identity must contain the sealed source model, dataset fingerprint and exact
    split assignments. Only raw embeddings are shared; fitted preprocessing and
    classifiers always belong to their own output artifact.
    """
    if cache_root is None:
        yield
        return
    root = Path(cache_root)
    root.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest()
    cached = root / key
    local = Path(run_dir) / 'intermediates' / 'representations'
    with (root / f'{key}.lock').open('a') as lock:
        acquire_exclusive_file_lock(lock)
        warm = _complete(cached)
        consumer_path = Path(run_dir) / 'artifact.json'
        consumer = json.loads(consumer_path.read_text()) if consumer_path.is_file() else {}
        for split in SPLITS:
            if not _complete_split(cached, split):
                continue
            destination = local / split
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(cached / split, destination)
            manifest_path = destination / 'fused_embedding' / 'manifest.json'
            manifest = json.loads(manifest_path.read_text())
            manifest.setdefault('provenance', {})['cache_reuse'] = {
                'cache_key': key,
                'consumer_artifact_id': consumer.get('artifact_id'),
                'consumer_run_id': consumer.get('run_id'),
                'identity': dict(identity),
            }
            manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
        if warm:
            # Complete immutable caches allow parallel downstream fits.
            try:
                os.utime(cached, None)
            except OSError:
                pass  # A copied cache hit remains usable without refreshing its age.
            release_file_lock(lock)
            yield
            return
        try:
            yield
        finally:
            # A classifier failure or a later split failure must not discard
            # successfully exported raw embeddings. Incomplete splits have no
            # manifest and are never published or offered for reuse.
            for split in SPLITS:
                if _complete_split(cached, split) or not _complete_split(local, split):
                    continue
                temporary = None
                try:
                    temporary = Path(tempfile.mkdtemp(prefix=f'.{key}-', dir=root))
                    shutil.copytree(local / split, temporary, dirs_exist_ok=True)
                    cached.mkdir(exist_ok=True)
                    target = cached / split
                    if target.exists():
                        shutil.rmtree(target)
                    temporary.replace(target)
                    os.utime(cached, None)
                except OSError as exc:
                    # An optional cache must neither fail a completed fit nor
                    # replace the original training failure with a cache error.
                    warnings.warn(f'Could not retain {split} post-hoc embeddings: {exc}', RuntimeWarning)
                finally:
                    if temporary is not None and temporary.exists():
                        shutil.rmtree(temporary, ignore_errors=True)
