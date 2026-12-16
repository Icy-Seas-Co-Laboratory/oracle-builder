from __future__ import annotations

from oracle_builder.worker.cache import WorkerArtifactCache, ArtifactCacheError
from oracle_data_contracts.artifacts import ArtifactRef, directory_content_digest
import os
import threading
import time
import pytest


def test_cache_validates_every_reuse_and_quarantines_corruption(tmp_path):
    source = tmp_path / "source"; (source / "payload").mkdir(parents=True); (source / "payload" / "data").write_text("ok")
    digest = directory_content_digest(source / "payload")
    cache = WorkerArtifactCache(tmp_path / "cache")
    calls = 0
    def download(destination):
        nonlocal calls; calls += 1
        root = destination / "artifact"; root.mkdir(); (root / "payload").mkdir(); (root / "payload" / "data").write_text("ok"); return root
    ref = ArtifactRef("dataset", "data", fingerprint_sha256="a" * 64)
    first = cache.materialize(ref, {"content_manifest_sha256": digest}, download)
    assert first.joinpath("data").read_text() == "ok"
    assert cache.materialize(ref, {"content_manifest_sha256": digest}, download) == first
    assert calls == 1
    first.joinpath("data").write_text("tampered")
    import pytest
    with pytest.raises(ArtifactCacheError, match="quarantined"):
        cache.materialize(ref, {"content_manifest_sha256": digest}, download)
    cache.materialize(ref, {"content_manifest_sha256": digest}, download)
    assert calls == 2 and any(cache.quarantine.iterdir())


def test_cache_quarantines_a_symlinked_payload_before_retrying(tmp_path):
    source = tmp_path / "source"; (source / "payload").mkdir(parents=True); (source / "payload" / "data").write_text("ok")
    digest = directory_content_digest(source / "payload")
    cache = WorkerArtifactCache(tmp_path / "cache")
    ref = ArtifactRef("dataset", "data")

    def download(destination):
        root = destination / "artifact"; root.mkdir(); (root / "payload").mkdir(); (root / "payload" / "data").write_text("ok")
        return root

    payload = cache.materialize(ref, {"content_manifest_sha256": digest}, download)
    payload.joinpath("data").unlink()
    payload.joinpath("data").symlink_to(source / "payload" / "data")
    with pytest.raises(ArtifactCacheError, match="quarantined"):
        cache.materialize(ref, {"content_manifest_sha256": digest}, download)
    assert any(cache.quarantine.iterdir())
    assert cache.materialize(ref, {"content_manifest_sha256": digest}, download).joinpath("data").read_text() == "ok"


def test_cache_rejects_missing_or_bad_grant_digest(tmp_path):
    cache = WorkerArtifactCache(tmp_path / "cache")
    ref = ArtifactRef("dataset", "data")
    try:
        cache.materialize(ref, {}, lambda path: path)
    except ArtifactCacheError as exc:
        assert "pinned" in str(exc)
    else:
        raise AssertionError("missing digest accepted")


def test_cache_pins_entry_during_copy(tmp_path):
    source = tmp_path / "source"; (source / "payload").mkdir(parents=True); (source / "payload" / "data").write_text("ok")
    digest = directory_content_digest(source / "payload"); cache = WorkerArtifactCache(tmp_path / "cache", max_entries=1)
    ref = ArtifactRef("dataset", "data")
    def download(destination):
        root = destination / "artifact"; root.mkdir(); (root / "payload").mkdir(); (root / "payload" / "data").write_text("ok"); return root
    destination = tmp_path / "scratch"
    assert cache.materialize_to(ref, {"content_manifest_sha256": digest}, download, destination) == destination
    assert destination.joinpath("data").read_text() == "ok"
    destination.joinpath("data").write_text("changed inside the lease")
    assert cache.materialize(ref, {"content_manifest_sha256": digest}, download).joinpath("data").read_text() == "ok"


def test_eviction_skips_an_entry_held_by_another_thread(tmp_path):
    cache = WorkerArtifactCache(tmp_path / "cache", max_entries=1)
    def make(name, text):
        root = tmp_path / name; (root / "payload").mkdir(parents=True); (root / "payload" / "data").write_text(text)
        digest = directory_content_digest(root / "payload"); ref = ArtifactRef("dataset", name)
        def download(destination):
            artifact = destination / "artifact"; artifact.mkdir(); (artifact / "payload").mkdir(); (artifact / "payload" / "data").write_text(text); return artifact
        return ref, digest, download
    first, first_digest, first_download = make("one", "one"); second, second_digest, second_download = make("two", "two")
    cache.materialize(first, {"content_manifest_sha256": first_digest}, first_download)
    entered = threading.Event(); release = threading.Event()
    def hold():
        with cache.acquire(first, {"content_manifest_sha256": first_digest}, first_download):
            entered.set(); release.wait(2)
    thread = threading.Thread(target=hold); thread.start(); assert entered.wait(1)
    cache.materialize(second, {"content_manifest_sha256": second_digest}, second_download)
    assert cache.materialize(first, {"content_manifest_sha256": first_digest}, first_download).is_dir()
    release.set(); thread.join(2)


def test_cache_limits_total_bytes_even_below_entry_count_limit(tmp_path):
    cache = WorkerArtifactCache(tmp_path / "cache", max_entries=32, max_bytes=5)

    def materialize(name):
        source = tmp_path / name
        (source / "payload").mkdir(parents=True)
        (source / "payload" / "data").write_text(name)
        digest = directory_content_digest(source / "payload")

        def download(destination):
            artifact = destination / "artifact"
            (artifact / "payload").mkdir(parents=True)
            (artifact / "payload" / "data").write_text(name)
            return artifact

        return cache.materialize(ArtifactRef("dataset", name),
                                 {"content_manifest_sha256": digest}, download)

    first = materialize("one")
    second = materialize("two")
    assert not first.exists()
    assert second.joinpath("data").read_text() == "two"


def test_maintenance_reclaims_cold_entries_and_abandoned_downloads(tmp_path, monkeypatch):
    cache = WorkerArtifactCache(tmp_path / "cache")
    monkeypatch.setattr("oracle_builder.worker.cache.has_storage_capacity", lambda *args, **kwargs: False)
    pinned = cache.entries / ("a" * 64)
    cold = cache.entries / ("b" * 64)
    abandoned = cache.entries / f".{'c' * 64}.1.tmp"
    for path in (pinned, cold, abandoned):
        path.mkdir()
    stale = time.time() - 8 * 24 * 60 * 60
    os.utime(cold, (stale, stale))
    lock = cache._lock(pinned.name, blocking=True)
    assert lock is not None
    try:
        cache.prune()
        assert pinned.is_dir()
        assert not cold.exists()
        assert not abandoned.exists()
    finally:
        cache._unlock(lock)


def test_embedding_cache_maintenance_respects_active_fits(tmp_path, monkeypatch):
    from oracle_builder._file_lock import acquire_exclusive_file_lock
    from oracle_builder.worker.cache import prune_representation_cache

    pinned, cold = (tmp_path / (key * 64) for key in ("a", "b"))
    for path in (pinned, cold):
        path.mkdir()
    unrelated = tmp_path / "recovery"
    unrelated.mkdir()
    monkeypatch.setattr("oracle_builder.worker.cache.has_storage_capacity", lambda *args, **kwargs: False)

    with (tmp_path / f"{pinned.name}.lock").open("a") as lock:
        assert acquire_exclusive_file_lock(lock)
        prune_representation_cache(tmp_path, minimum_free_bytes=4 * 1024**3, max_idle_seconds=7 * 86400)

    assert pinned.is_dir()
    assert not cold.exists()
    assert unrelated.is_dir()
