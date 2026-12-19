import pytest

from oracle_builder.inference.layout import resident_worker_plan

GPU = "GPU-75e16a00-7608-82ba-bcab-a921fa4b16cb"


def test_worker_plan_keeps_one_physical_uuid_and_distinct_core_budgets():
    plans = resident_worker_plan(
        gpu_id=GPU, gpu_memory_mib=8192, worker_memory_mib=1678,
        batch_size=32, in_flight=9, cpu_groups=[(1, 3), (5, 7), (9, 11), (13, 15)],
    )
    assert [plan["slot"] for plan in plans] == [0, 1, 2, 3]
    assert [plan["capabilities"]["resident_batch_capacity"] for plan in plans] == [3, 2, 2, 2]
    assert all(plan["capabilities"]["gpu_ids"] == GPU for plan in plans)
    assert all(plan["capabilities"]["resident_gpu_slots"] == 4 for plan in plans)
    assert plans[1]["capabilities"]["resident_cpu_affinity"] == "5,7"


@pytest.mark.parametrize("gpu,memory,groups", [
    ("0", 1678, [(1,), (3,)]),
    (GPU, 4096, [(1,), (3,)]),
    (GPU, 1678, [(1,), (1,)]),
])
def test_worker_plan_rejects_unusable_layouts(gpu, memory, groups):
    with pytest.raises(ValueError):
        resident_worker_plan(
            gpu_id=gpu, gpu_memory_mib=8192, worker_memory_mib=memory,
            batch_size=32, in_flight=4, cpu_groups=groups,
        )
