from __future__ import annotations

import pytest


def test_profile_is_explicit_and_round_trips_to_child_environment():
    from oracle_builder.worker.resident_profile import resident_worker_profile

    profile = resident_worker_profile({
        "resident_gpu_slots": 1,
        "resident_vram_limit_mib": 1650,
        "resident_batch_size": 32,
        "resident_batch_capacity": 2,
        "resident_cpu_affinity": "1,3",
    })

    assert profile.capabilities() == {
        "resident_gpu_slots": 1,
        "resident_vram_limit_mib": 1650,
        "resident_batch_size": 32,
        "resident_batch_capacity": 2,
        "resident_cpu_affinity": "1,3",
    }
    assert profile.environment()["ORACLE_RESIDENT_CPU_AFFINITY"] == "1,3"
    assert resident_worker_profile(environ=profile.environment()) == profile


@pytest.mark.parametrize("values", [
    {"resident_batch_capacity": "0"},
    {"resident_batch_capacity": "9"},
    {"resident_vram_limit_mib": "nope"},
    {"resident_cpu_affinity": "2,2"},
    {"resident_cpu_affinity": "-1"},
])
def test_profile_rejects_invalid_resource_bounds(values):
    from oracle_builder.worker.resident_profile import resident_worker_profile

    with pytest.raises(ValueError):
        resident_worker_profile(values)


def test_profile_capabilities_override_host_environment():
    from oracle_builder.worker.resident_profile import resident_worker_profile

    profile = resident_worker_profile(
        {"resident_batch_capacity": 2},
        environ={"ORACLE_RESIDENT_BATCH_CAPACITY": "4", "ORACLE_RESIDENT_BATCH_SIZE": "64"},
    )
    assert profile.batch_capacity == 2
    assert profile.batch_size == 64


def test_gpu_telemetry_respects_resident_logical_memory_limit(monkeypatch):
    from types import SimpleNamespace
    from oracle_builder.worker.gpu_memory import worker_gpu_memory

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-example")
    monkeypatch.setenv("ORACLE_RESIDENT_VRAM_LIMIT_MIB", "1650")
    monkeypatch.setattr("oracle_builder.worker.gpu_memory.subprocess.run", lambda *_, **__: SimpleNamespace(
        stdout="Small GPU, 580.196.07, 8192, 6144\n",
    ))
    monkeypatch.setattr("oracle_builder.worker.gpu_memory.version", lambda _: "2.21.0")

    device = worker_gpu_memory()
    assert device is not None
    assert device["vram_total_bytes"] == 1650 * 2**20
    assert device["vram_free_bytes"] == 1650 * 2**20


def test_cli_advertises_and_exports_resident_profile(monkeypatch, tmp_path):
    from oracle_builder.worker import cli

    captured = {}
    for key in (
        "ORACLE_RESIDENT_GPU_SLOTS", "ORACLE_RESIDENT_VRAM_LIMIT_MIB",
        "ORACLE_RESIDENT_BATCH_SIZE", "ORACLE_RESIDENT_BATCH_CAPACITY",
        "ORACLE_RESIDENT_CPU_AFFINITY",
    ):
        monkeypatch.delenv(key, raising=False)

    class Loop:
        def __init__(self, *_args, **kwargs):
            captured.update(kwargs)

        def run(self, **_kwargs):
            return 0

    monkeypatch.setattr(cli, "PullWorkerLoop", Loop)
    cli.main([
        "--orchestrator-url", "https://control.example", "--pool-id", "pool",
        "--credentials-file", str(tmp_path / "credentials.json"), "--scratch-root", str(tmp_path / "scratch"),
        "--executor", "infer", "--capability", "gpu_ids=GPU-test",
        "--capability", "resident_vram_limit_mib=1650",
        "--capability", "resident_batch_size=32",
        "--capability", "resident_batch_capacity=2",
        "--capability", "resident_cpu_affinity=1,3",
    ])

    capabilities = captured["capabilities"]
    assert capabilities["resident_inference_v1"] is True
    assert capabilities["resident_vram_limit_mib"] == 1650
    assert capabilities["resident_batch_size"] == 32
    assert capabilities["resident_batch_capacity"] == 2
    assert capabilities["resident_cpu_affinity"] == "1,3"
    assert captured["runtime"].resident_profile.environment()["ORACLE_RESIDENT_VRAM_LIMIT_MIB"] == "1650"


def test_resident_process_can_become_ready_after_the_old_startup_deadline(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from oracle_builder.worker import resident_session

    elapsed = iter([0, 120])
    monkeypatch.setattr(resident_session.time, "monotonic", lambda: next(elapsed))
    (tmp_path / "port").write_text("8111")
    process = SimpleNamespace(poll=lambda: None)
    client = SimpleNamespace(get=lambda *_args, **_kwargs: SimpleNamespace(status_code=200))

    assert resident_session._runtime_port(tmp_path, process, client) == 8111
