import json

import numpy as np
import pytest

from oracle_builder.posthoc.cache import (
    export_embedding_cache,
    export_embedding_caches_stream,
    open_embedding_cache,
)


def test_cache_round_trip_is_memmapped_and_preserves_provenance(tmp_path):
    values = np.arange(24, dtype=np.float32).reshape(6, 4)
    cache = export_embedding_cache(
        tmp_path / "cache", values,
        records=[{"sample_id": f"s{i}", "split": "test"} for i in range(6)],
        representation="image_embedding", provenance={"run_id": "run-42", "model_hash": "abc"},
        prefer_parquet=False,
    )
    assert isinstance(cache.embeddings, np.memmap)
    assert np.array_equal(cache.embeddings, values)
    assert cache.manifest["provenance"]["run_id"] == "run-42"
    assert cache.records()[3]["sample_id"] == "s3"
    assert [chunk.shape for _, chunk in cache.iter_batches(4)] == [(4, 4), (2, 4)]
    reopened = open_embedding_cache(tmp_path / "cache")
    assert reopened.shape == (6, 4)


def test_cache_rejects_mismatched_records_and_existing_target(tmp_path):
    values = np.ones((2, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="records"):
        export_embedding_cache(tmp_path / "cache", values, records=[{}])
    export_embedding_cache(tmp_path / "cache", values)
    with pytest.raises(FileExistsError):
        export_embedding_cache(tmp_path / "cache", values)


def test_cache_manifest_detects_tampered_embedding(tmp_path):
    cache = export_embedding_cache(tmp_path / "cache", np.ones((2, 2), dtype=np.float32))
    manifest_path = cache.path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["shape"] = [2, 3]
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="does not match"):
        open_embedding_cache(cache.path)


def _representation_destinations(tmp_path):
    return {
        "image_embedding": tmp_path / "image_embedding",
        "fused_embedding": tmp_path / "fused_embedding",
    }


def _representation_batch(positions, *, image_width=2, fused_width=3):
    count = len(positions)
    return (
        {
            "image_embedding": np.ones((count, image_width), dtype="float32"),
            "fused_embedding": np.ones((count, fused_width), dtype="float32"),
        },
        positions,
        [{"sample_id": f"sample-{position}"} for position in positions],
    )


@pytest.mark.parametrize(
    ("batches", "count", "error"),
    [
        (
            [_representation_batch([0]), _representation_batch([2])],
            2,
            "ordered and contiguous",
        ),
        (
            [_representation_batch([0, 1])],
            3,
            "did not produce every declared cache position",
        ),
    ],
)
def test_multi_cache_stream_rejects_invalid_positions_without_manifests(
    tmp_path, batches, count, error
):
    with pytest.raises(ValueError, match=error):
        export_embedding_caches_stream(
            _representation_destinations(tmp_path), batches, count=count
        )

    assert not list(tmp_path.rglob("manifest.json"))


def test_multi_cache_stream_rejects_missing_representation_without_manifest(tmp_path):
    batches = [
        (
            {"image_embedding": np.ones((1, 2), dtype="float32")},
            [0],
            [{"sample_id": "sample-0"}],
        )
    ]

    with pytest.raises(ValueError, match="missing representations"):
        export_embedding_caches_stream(
            _representation_destinations(tmp_path), batches, count=1
        )

    assert not list(tmp_path.rglob("manifest.json"))


def test_multi_cache_stream_rejects_dimension_drift_without_manifest(tmp_path):
    batches = [
        _representation_batch([0]),
        _representation_batch([1], image_width=4),
    ]

    with pytest.raises(ValueError, match="dimensions are inconsistent"):
        export_embedding_caches_stream(
            _representation_destinations(tmp_path), batches, count=2
        )

    assert not list(tmp_path.rglob("manifest.json"))
