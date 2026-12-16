from oracle_data_contracts.batch_memory import (
    MAX_BATCH_MEMORY_OBSERVATIONS,
    batch_memory_candidate,
    merge_batch_memory,
)


GIB = 2**30
DEVICE = {
    "gpu_model": "Small GPU",
    "driver_version": "580.196.07",
    "tensorflow_version": "2.21.0",
    "vram_total_bytes": 8 * GIB,
    "vram_free_bytes": 6 * GIB,
}


def test_measured_candidates_prefer_matching_device_and_respect_current_free_memory():
    history = [
        {**DEVICE, "batch_size": 16, "peak_bytes": 3 * GIB},
        {**DEVICE, "batch_size": 24, "peak_bytes": 5 * GIB},
        {**DEVICE, "gpu_model": "Large GPU", "batch_size": 32, "peak_bytes": 4 * GIB},
    ]
    assert batch_memory_candidate(history, DEVICE, minimum=1, maximum=63, target_fraction=0.8) == 16
    roomy = {**DEVICE, "vram_free_bytes": 7 * GIB}
    assert batch_memory_candidate(history, roomy, minimum=1, maximum=63, target_fraction=0.8) == 24
    different_runtime = {**DEVICE, "tensorflow_version": "2.18.1"}
    assert batch_memory_candidate(history, different_runtime, minimum=1, maximum=63, target_fraction=0.8) is None


def test_memory_history_is_bounded_and_preserves_the_conservative_peak():
    high = {**DEVICE, "batch_size": 8, "peak_bytes": 4 * GIB}
    low = {**DEVICE, "batch_size": 8, "peak_bytes": 3 * GIB, "vram_free_bytes": 5 * GIB}
    assert merge_batch_memory([high], [low, {**high, "peak_bytes": False}]) == [high]
    many = [{**high, "batch_size": batch} for batch in range(1, 100)]
    assert len(merge_batch_memory(many)) == MAX_BATCH_MEMORY_OBSERVATIONS
    assert merge_batch_memory(many)[-1]["batch_size"] == 99


def test_worker_gpu_telemetry_uses_the_pinned_uuid_and_skips_ambiguous_devices(monkeypatch):
    from types import SimpleNamespace

    from oracle_builder.worker.gpu_memory import worker_gpu_memory

    queries = []

    def probe(command, **kwargs):
        queries.append(command)
        row = "Small GPU, 580.196.07, 8192, 6144\n"
        return SimpleNamespace(stdout=row if "-i" in command else row * 2)

    monkeypatch.setattr("oracle_builder.worker.gpu_memory.subprocess.run", probe)
    monkeypatch.setattr("oracle_builder.worker.gpu_memory.version", lambda name: "2.21.0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-example")
    assert worker_gpu_memory() == DEVICE
    assert queries[0][1:3] == ["-i", "GPU-example"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-one,GPU-two")
    assert worker_gpu_memory() is None
    assert len(queries) == 1
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert worker_gpu_memory() is None
