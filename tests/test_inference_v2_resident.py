from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
import uuid
from pathlib import Path

import numpy as np
import pytest

from oracle_builder.inference.contracts import (
    InferenceItem,
    InferenceResult,
    InferenceResultSet,
    ModelReference,
)
from oracle_builder.inference.resident import (
    ResidentArtifactChangedError,
    ResidentRuntimeCapacityError,
    _PredictionLane,
    ResidentInferenceRuntime,
)


def _identity(task: str = "classification") -> tuple[str, str, str]:
    return str(uuid.uuid4()), str(uuid.uuid4()), "a" * 64


def _artifact(
    root: Path, *, artifact_id: str, run_id: str, fingerprint: str, task: str = "classification"
) -> Path:
    root.mkdir()
    (root / "artifact.json").write_text(
        json.dumps(
            {
                "artifact_id": artifact_id,
                "run_id": run_id,
                "fingerprint_sha256": fingerprint,
                "model": {"task": task, "architecture": "test-model"},
            }
        ),
        encoding="utf-8",
    )
    return root


class _FakeBundle:
    def __init__(self, *, artifact_id: str, run_id: str, fingerprint: str, task: str = "classification"):
        self.model_reference = ModelReference(
            artifact_id=artifact_id,
            run_id=run_id,
            task=task,
            architecture="test-model",
            artifact_fingerprint=fingerprint,
        )
        self.execution_diagnostics = {"accelerator": "cpu"}
        self.batch_sizes: list[int] = []
        self.config = {"data": {"input_shape": [4, 4, 1]}, "training": {}}

    def warm_for_serving(self, batch_sizes):
        return getattr(self, "warm_report", {"resolved_max_batch_size": max(batch_sizes), "warmup": []})

    def predict_batch(self, items):
        self.batch_sizes.append(len(items))
        result_set = InferenceResultSet(model=self.model_reference)
        result_set.parameters["batch_diagnostics"] = {
            "item_count": len(items),
            "prepared_item_count": len(items),
            "scalar_compatibility_fallback_count": 1,
            "phase_timings_ms": {
                "prepare": 1.0,
                "model": 2.0,
                "evidence": 3.0,
                "unbounded_extra": 4.0,
            },
            "ignored": "not propagated",
        }
        for sequence, item in enumerate(items):
            result_set.append(
                InferenceResult(
                    request_id=item.request_id,
                    item_id=item.item_id,
                    model=self.model_reference,
                    output={"type": self.model_reference.task},
                    input_sha256=item.input_sha256,
                    result_set_id=result_set.result_set_id,
                    sequence_number=sequence,
                )
            )
        return result_set.complete()

    def predict(self, item):
        result_set = self.predict_batch([item])
        return result_set.results[0]


def test_resident_prepares_next_batch_while_gpu_is_busy():
    artifact_id, run_id, fingerprint = _identity()
    first_gpu = threading.Event()
    second_prepared = threading.Event()
    release_first = threading.Event()
    forwarded = []

    class PreparedBundle(_FakeBundle):
        can_split_classification_batch = True

        def prepare_classification_batch(self, items):
            if items[0] is second:
                second_prepared.set()

            def forward():
                if items[0] is first:
                    first_gpu.set()
                    assert release_first.wait(timeout=5)
                forwarded.append(items[0].item_id)
                return lambda: self.predict_batch(items)

            return forward

    bundle = PreparedBundle(artifact_id=artifact_id, run_id=run_id, fingerprint=fingerprint)
    lane = _PredictionLane(bundle, max_batch_size=1, max_wait_ms=0, queue_capacity=2, postprocess_workers=2)
    first, second, overflow = [InferenceItem.from_array(np.ones((2, 2), dtype="uint8")) for _ in range(3)]
    try:
        with ThreadPoolExecutor(2) as callers:
            one = callers.submit(lane.submit, [first])
            two = None
            try:
                assert first_gpu.wait(timeout=5)
                two = callers.submit(lane.submit, [second])
                assert second_prepared.wait(timeout=5)
                assert not forwarded
                with pytest.raises(ResidentRuntimeCapacityError):
                    lane.submit([overflow])
            finally:
                release_first.set()
            assert one.result(timeout=5).results[0].item_id == first.item_id
            assert two.result(timeout=5).results[0].item_id == second.item_id
            assert forwarded == [first.item_id, second.item_id]
    finally:
        lane.close()


def test_one_evidence_thread_keeps_all_eight_request_credits():
    artifact_id, run_id, fingerprint = _identity()
    all_forwarded = threading.Event()
    finishing = threading.Event()
    release = threading.Event()
    forwards = 0
    evidence_threads = set()

    class PreparedBundle(_FakeBundle):
        can_split_classification_batch = True

        def prepare_classification_batch(self, items):
            def forward():
                nonlocal forwards
                forwards += 1
                if forwards == 8:
                    all_forwarded.set()

                def finish():
                    evidence_threads.add(threading.get_ident())
                    finishing.set()
                    assert release.wait(timeout=5)
                    return self.predict_batch(items)

                return finish

            return forward

    bundle = PreparedBundle(artifact_id=artifact_id, run_id=run_id, fingerprint=fingerprint)
    lane = _PredictionLane(
        bundle, max_batch_size=1, max_wait_ms=0, queue_capacity=8, postprocess_workers=1,
        request_capacity=8,
    )
    items = [InferenceItem.from_array(np.ones((2, 2), dtype="uint8")) for _ in range(9)]
    try:
        with ThreadPoolExecutor(8) as callers:
            futures = [callers.submit(lane.submit, [item]) for item in items[:8]]
            try:
                assert all_forwarded.wait(timeout=5)
                assert finishing.wait(timeout=5)
                assert lane.diagnostics()["request_capacity"] == 8
                assert lane.diagnostics()["postprocess_workers"] == 1
                with pytest.raises(ResidentRuntimeCapacityError):
                    lane.submit([items[8]])
            finally:
                release.set()
            for future, item in zip(futures, items[:8], strict=True):
                assert future.result(timeout=5).results[0].item_id == item.item_id
            assert len(evidence_threads) == 1
    finally:
        lane.close()


def test_resident_lane_overlaps_gpu_and_eight_cpu_batches():
    artifact_id, run_id, fingerprint = _identity()
    release = threading.Event()
    all_postprocessing = threading.Barrier(9)
    forward_threads = set()
    postprocess_threads = set()

    class SplitBundle(_FakeBundle):
        can_split_classification_batch = True

        def forward_classification_batch(self, items):
            forward_threads.add(threading.current_thread().name)

            def finish():
                postprocess_threads.add(threading.current_thread().name)
                all_postprocessing.wait(timeout=5)
                assert release.wait(timeout=5)
                return self.predict_batch(items)

            return finish

    bundle = SplitBundle(artifact_id=artifact_id, run_id=run_id, fingerprint=fingerprint)
    lane = _PredictionLane(bundle, max_batch_size=1, max_wait_ms=0,
                           queue_capacity=8, postprocess_workers=8)
    items = [InferenceItem.from_array(np.ones((2, 2), dtype="uint8")) for _ in range(9)]
    try:
        with ThreadPoolExecutor(8) as callers:
            futures = [callers.submit(lane.submit, [item]) for item in items[:8]]
            try:
                # All eight CPU tasks have started while no earlier task was allowed to finish.
                all_postprocessing.wait(timeout=5)
                assert len(forward_threads) == 1
                assert len(postprocess_threads) == 8
                assert forward_threads.isdisjoint(postprocess_threads)
                with pytest.raises(ResidentRuntimeCapacityError, match="batch capacity"):
                    lane.submit(items[8:])
            finally:
                release.set()
            assert [future.result(timeout=5).results[0].item_id for future in futures] == [
                item.item_id for item in items[:8]
            ]
    finally:
        lane.close()


def test_resident_runtime_warms_and_resolves_immutable_aliases(tmp_path: Path):
    artifact_id, run_id, fingerprint = _identity()
    path = _artifact(tmp_path / "model", artifact_id=artifact_id, run_id=run_id, fingerprint=fingerprint)
    bundle = _FakeBundle(artifact_id=artifact_id, run_id=run_id, fingerprint=fingerprint)

    def validator(_):
        return {"valid": True, "lifecycle": "sealed", "status": "complete", "fingerprint_sha256": fingerprint}

    runtime = ResidentInferenceRuntime(loader=lambda _: bundle, validator=validator)
    try:
        model = runtime.register(path)
        assert model.artifact_fingerprint == fingerprint
        warmed = runtime.warm(fingerprint)
        assert warmed["state"] == "ready"
        result = runtime.predict(artifact_id, [InferenceItem.from_array(np.ones((2, 2), dtype="uint8"))])
        assert result.counts["succeeded"] == 1
        assert result.parameters["batch_diagnostics"] == {
            "item_count": 1,
            "prepared_item_count": 1,
            "scalar_compatibility_fallback_count": 1,
            "phase_timings_ms": {
                "prepare": 1.0,
                "model": 2.0,
                "evidence": 3.0,
            },
            "scope": "resident_request_batch",
        }
        row = runtime.describe()[0]
        assert row["task"] == "classification"
        assert row["runtime"]["mode"] == "classification_microbatch"
        assert row["runtime"]["max_batch_size"] == 1024
    finally:
        runtime.close()


def test_resident_runtime_uses_calibrated_batch_limit(tmp_path: Path):
    artifact_id, run_id, fingerprint = _identity()
    path = _artifact(tmp_path / "calibrated", artifact_id=artifact_id, run_id=run_id, fingerprint=fingerprint)
    bundle = _FakeBundle(artifact_id=artifact_id, run_id=run_id, fingerprint=fingerprint)
    bundle.warm_report = {
        "strata": {"small": {"resolved_max_batch_size": 16}, "large": {"resolved_max_batch_size": 8}}
    }
    runtime = ResidentInferenceRuntime(
        loader=lambda _: bundle,
        validator=lambda _: {"valid": True, "lifecycle": "sealed", "status": "complete", "fingerprint_sha256": fingerprint},
        classification_max_batch_size=64,
    )
    try:
        runtime.register(path)
        runtime.warm(fingerprint)
        assert runtime.describe()[0]["runtime"]["max_batch_size"] == 8
        with pytest.raises(ValueError, match="8-item limit"):
            runtime.predict(fingerprint, [InferenceItem.from_array(np.ones((2, 2), dtype="uint8")) for _ in range(9)])
    finally:
        runtime.close()


def test_resident_runtime_microbatches_concurrent_classification_requests(tmp_path: Path):
    artifact_id, run_id, fingerprint = _identity()
    path = _artifact(tmp_path / "model", artifact_id=artifact_id, run_id=run_id, fingerprint=fingerprint)
    bundle = _FakeBundle(artifact_id=artifact_id, run_id=run_id, fingerprint=fingerprint)
    runtime = ResidentInferenceRuntime(
        loader=lambda _: bundle,
        validator=lambda _: {"valid": True, "lifecycle": "sealed", "status": "complete", "fingerprint_sha256": fingerprint},
        classification_max_batch_size=4,
        classification_max_wait_ms=50,
    )
    runtime.register(path)
    barrier = threading.Barrier(3)
    results = []

    def predict(value: int):
        barrier.wait()
        results.append(runtime.predict(fingerprint, [InferenceItem.from_array(np.full((2, 2), value, dtype="uint8"))]))

    first = threading.Thread(target=predict, args=(1,))
    second = threading.Thread(target=predict, args=(2,))
    first.start()
    second.start()
    barrier.wait()
    first.join(timeout=2)
    second.join(timeout=2)
    try:
        assert bundle.batch_sizes == [2]
        assert len(results) == 2
        assert all(value.counts["succeeded"] == 1 for value in results)
        assert all(
            value.parameters["batch_diagnostics"]["scope"]
            == "shared_resident_batch"
            for value in results
        )
        assert all(
            value.parameters["batch_diagnostics"]["item_count"] == 2
            for value in results
        )
    finally:
        runtime.close()


def test_resident_runtime_revalidates_artifact_before_loading(tmp_path: Path):
    artifact_id, run_id, fingerprint = _identity()
    path = _artifact(tmp_path / "model", artifact_id=artifact_id, run_id=run_id, fingerprint=fingerprint)
    valid = {"value": True}

    def validator(_):
        return {
            "valid": valid["value"],
            "lifecycle": "sealed",
            "status": "complete",
            "fingerprint_sha256": fingerprint,
            "errors": ["contents changed"] if not valid["value"] else [],
        }

    runtime = ResidentInferenceRuntime(
        loader=lambda _: _FakeBundle(artifact_id=artifact_id, run_id=run_id, fingerprint=fingerprint),
        validator=validator,
    )
    try:
        runtime.register(path)
        valid["value"] = False
        with pytest.raises(ResidentArtifactChangedError, match="verification failed"):
            runtime.warm(fingerprint)
    finally:
        runtime.close()


def test_resident_runtime_keeps_mask_refinement_requests_item_oriented(tmp_path: Path):
    artifact_id, run_id, fingerprint = _identity("segmentation")
    path = _artifact(
        tmp_path / "model", artifact_id=artifact_id, run_id=run_id,
        fingerprint=fingerprint, task="segmentation",
    )
    bundle = _FakeBundle(
        artifact_id=artifact_id, run_id=run_id, fingerprint=fingerprint, task="segmentation"
    )
    runtime = ResidentInferenceRuntime(
        loader=lambda _: bundle,
        validator=lambda _: {"valid": True, "lifecycle": "sealed", "status": "complete", "fingerprint_sha256": fingerprint},
        classification_max_wait_ms=50,
    )
    runtime.register(path)
    first = threading.Thread(
        target=lambda: runtime.predict(fingerprint, [InferenceItem.from_array(np.ones((2, 2)))])
    )
    second = threading.Thread(
        target=lambda: runtime.predict(fingerprint, [InferenceItem.from_array(np.ones((2, 2)))])
    )
    first.start()
    second.start()
    first.join(timeout=2)
    second.join(timeout=2)
    try:
        # One invocation is warmup.  The two requests must remain separate,
        # preserving the bundle's own variable-size tile expansion semantics.
        assert bundle.batch_sizes == [1, 1, 1]
        row = runtime.describe()[0]
        assert row["runtime"]["mode"] == "segmentation_item"
    finally:
        runtime.close()


def test_resident_runtime_warms_candidate_distance_model_with_mask(tmp_path: Path):
    artifact_id, run_id, fingerprint = _identity("segmentation")
    path = _artifact(
        tmp_path / "distance", artifact_id=artifact_id, run_id=run_id,
        fingerprint=fingerprint, task="segmentation",
    )
    bundle = _FakeBundle(
        artifact_id=artifact_id, run_id=run_id, fingerprint=fingerprint, task="segmentation"
    )
    bundle.config = {
        "data": {"input_shape": [4, 4, 3], "candidate_distance": "geodesic"},
        "evaluation": {"segmentation_target_mode": "validated_mask"},
    }
    observed = []
    original_predict = bundle.predict

    def predict(item):
        observed.append(item)
        return original_predict(item)

    bundle.predict = predict
    runtime = ResidentInferenceRuntime(
        loader=lambda _: bundle,
        validator=lambda _: {"valid": True, "lifecycle": "sealed", "status": "complete", "fingerprint_sha256": fingerprint},
    )
    try:
        runtime.register(path)
        warmed = runtime.warm(fingerprint)
        assert "candidate_mask" in observed[0].inputs
        assert warmed["capabilities"]["required_inputs"] == ["image", "candidate_mask"]
        assert warmed["capabilities"]["target_mode"] == "validated_mask"
    finally:
        runtime.close()


def test_resident_runtime_warms_single_channel_segmentation_without_candidate(tmp_path: Path):
    artifact_id, run_id, fingerprint = _identity("segmentation")
    path = _artifact(
        tmp_path / "single_channel", artifact_id=artifact_id, run_id=run_id,
        fingerprint=fingerprint, task="segmentation",
    )
    bundle = _FakeBundle(
        artifact_id=artifact_id, run_id=run_id, fingerprint=fingerprint, task="segmentation"
    )
    bundle.config["data"]["candidate_distance"] = "none"
    observed = []
    original_predict = bundle.predict

    def predict(item):
        observed.append(item)
        return original_predict(item)

    bundle.predict = predict
    runtime = ResidentInferenceRuntime(
        loader=lambda _: bundle,
        validator=lambda _: {"valid": True, "lifecycle": "sealed", "status": "complete", "fingerprint_sha256": fingerprint},
    )
    try:
        runtime.register(path)
        warmed = runtime.warm(fingerprint)
        assert set(observed[0].inputs) == {"image"}
        assert warmed["capabilities"]["required_inputs"] == ["image"]
    finally:
        runtime.close()


def test_resident_reload_reuses_verified_batch_profile_with_fresh_probe(tmp_path: Path):
    from oracle_builder.inference.batch_profile import ResidentBatchProfile

    artifact_id, run_id, fingerprint = _identity()
    model = _artifact(tmp_path / "model", artifact_id=artifact_id, run_id=run_id, fingerprint=fingerprint)
    device = {"gpu_model": "Test GPU", "driver_version": "1", "tensorflow_version": "2",
              "vram_total_bytes": 10_000, "vram_free_bytes": 9_000}
    attempted = []
    resolved_sizes = iter([16, 8])

    def load(_):
        bundle = _FakeBundle(artifact_id=artifact_id, run_id=run_id, fingerprint=fingerprint)

        def warm(sizes):
            attempted.append(sizes)
            return {"resolved_max_batch_size": next(resolved_sizes)}

        bundle.warm_for_serving = warm
        return bundle

    def run(device_info):
        profile = ResidentBatchProfile(tmp_path / "profiles", fingerprint=fingerprint, device=device_info,
                                       runtime_version="test-version", read_peak_bytes=lambda: 6_000)
        runtime = ResidentInferenceRuntime(
            loader=load, batch_profile=profile, classification_max_batch_size=64,
            validator=lambda _: {"valid": True, "lifecycle": "sealed", "status": "complete", "fingerprint_sha256": fingerprint},
        )
        try:
            runtime.register(model)
            runtime.warm(fingerprint)
            return runtime.describe()[0]["runtime"]["max_batch_size"]
        finally:
            runtime.close()

    assert run(device) == 16
    assert run(device | {"vram_free_bytes": 4_000}) == 8
    assert attempted == [(1, 64), (1, 9)]
    assert ResidentBatchProfile(tmp_path / "profiles", fingerprint="b" * 64, device=device,
                                runtime_version="test-version", read_peak_bytes=lambda: 6_000).candidate(64) is None


def test_worker_reloads_on_same_session_with_fresh_runtime_directory(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from oracle_builder.worker import resident_session, supervisor

    commands = iter([
        {"type": "start", "model_ref": {"artifact_id": "first"}, "lease_id": "first",
         "lease_token": "lease", "gpu_id": "GPU-test"},
        {"type": "unload"},
        {"type": "start", "model_ref": {"artifact_id": "second"}, "lease_id": "second",
         "lease_token": "lease", "gpu_id": "GPU-test"},
        {"type": "stop"},
    ])
    events, roots = [], []

    class WorkerSocket:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def recv(self, **_):
            return json.dumps(next(commands))

        def send(self, value):
            events.append(json.loads(value)["type"])

    def start(root, _path, ref, _token, _gpu, batch_cache, batch_capacity, **kwargs):
        assert batch_capacity == 1
        assert kwargs["resident_environment"]["ORACLE_RESIDENT_BATCH_CAPACITY"] == "1"
        assert batch_cache == tmp_path / "resident-batch-profiles"
        assert batch_capacity == 1
        assert root.is_dir() and all(not path.exists() for path in roots)
        roots.append(root)
        events.append("start:" + ref["artifact_id"])
        return SimpleNamespace(poll=lambda: 0)

    monkeypatch.setattr(resident_session, "connect", lambda *_, **__: WorkerSocket())
    monkeypatch.setattr(resident_session, "_start_runtime", start)
    monkeypatch.setattr(resident_session, "_runtime_port", lambda *_: 9999)
    monkeypatch.setattr(supervisor, "terminate_process_group", lambda _: events.append("terminated"))
    runtime = SimpleNamespace(
        client=SimpleNamespace(base_url="https://control.test"),
        scratch_root=tmp_path,
        _materialize_ref=lambda *_, **kwargs: kwargs["destination"],
    )
    worker = SimpleNamespace(worker_id="worker", worker_token="token")
    assert resident_session.offer_resident_session(runtime, worker)
    assert events == ["start:first", "ready", "terminated", "stopped",
                      "start:second", "ready", "terminated", "stopped"]


def test_worker_chunks_request_across_local_calibrated_batches(tmp_path: Path):
    artifact_id, run_id, fingerprint = _identity()
    path = _artifact(tmp_path / "model", artifact_id=artifact_id, run_id=run_id, fingerprint=fingerprint)
    bundle = _FakeBundle(artifact_id=artifact_id, run_id=run_id, fingerprint=fingerprint)
    bundle.warm_report = {"resolved_max_batch_size": 2}
    runtime = ResidentInferenceRuntime(
        loader=lambda _: bundle, allow_request_chunking=True,
        validator=lambda _: {"valid": True, "lifecycle": "sealed", "status": "complete", "fingerprint_sha256": fingerprint},
    )
    try:
        runtime.register(path)
        items = [InferenceItem.from_array(np.ones((2, 2), dtype="uint8")) for _ in range(5)]
        result = runtime.predict(artifact_id, items)
        assert bundle.batch_sizes == [2, 2, 1]
        assert result.counts["succeeded"] == 5
        assert result.parameters["resident_chunk_count"] == 3
        assert [row.item_id for row in result.results] == [item.item_id for item in items]
        assert [row.sequence_number for row in result.results] == list(range(5))
        assert all(row.result_set_id == result.result_set_id for row in result.results)
    finally:
        runtime.close()



def test_resident_batch_profile_rechecks_capacity_when_vram_is_freed(tmp_path: Path):
    from oracle_builder.inference.batch_profile import ResidentBatchProfile

    device = {"gpu_model": "Test GPU", "driver_version": "1", "tensorflow_version": "2",
              "vram_total_bytes": 10_000, "vram_free_bytes": 4_000}
    options = {"fingerprint": "a" * 64, "runtime_version": "test", "read_peak_bytes": lambda: 3_000}
    ResidentBatchProfile(tmp_path, device=device, **options).record(8)
    assert ResidentBatchProfile(tmp_path, device=device, **options).candidate(64) == 8
    more_memory = device | {"vram_free_bytes": 9_000}
    assert ResidentBatchProfile(tmp_path, device=more_memory, **options).candidate(64) == 16
