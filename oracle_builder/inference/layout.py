"""Build per-process resident worker capabilities from an observed GPU layout."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from collections.abc import Sequence
import re

from oracle_builder.inference import RESIDENT_MAX_BATCHES

_GPU_UUID = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.I)


@dataclass(frozen=True)
class ResidentWorkerPlan:
    slot: int
    cpu_ids: tuple[int, ...]
    capabilities: dict[str, int | str]


def resident_worker_plan(
    *, gpu_id: str, gpu_memory_mib: int, worker_memory_mib: int, batch_size: int,
    in_flight: int, cpu_groups: Sequence[Sequence[int]],
) -> list[dict]:
    """Convert a measured layout into real CPU and GPU constraints for each worker."""
    workers = len(cpu_groups)
    if not _GPU_UUID.fullmatch(gpu_id):
        raise ValueError("A resident GPU layout requires a physical NVIDIA UUID.")
    if not 1 <= workers <= RESIDENT_MAX_BATCHES:
        raise ValueError("The resident process count must be between 1 and 8.")
    if worker_memory_mib < 1 or workers * worker_memory_mib >= gpu_memory_mib:
        raise ValueError("The per-process memory limits must leave room for CUDA contexts.")
    if not 1 <= batch_size <= 1024 or not workers <= in_flight <= workers * RESIDENT_MAX_BATCHES:
        raise ValueError("Batch size or total in-flight requests is outside the resident limits.")
    cores = [cpu for group in cpu_groups for cpu in group]
    if any(not group for group in cpu_groups) or len(set(cores)) != len(cores) or min(cores) < 0:
        raise ValueError("The layout requires disjoint, non-empty CPU groups.")
    per_worker, extra_credits = divmod(in_flight, workers)
    return [
        asdict(ResidentWorkerPlan(
            slot=slot,
            cpu_ids=tuple(group),
            capabilities={
                "gpu_ids": gpu_id,
                "cpu_capacity": len(group),
                "resident_gpu_slots": workers,
                "resident_vram_limit_mib": worker_memory_mib,
                "resident_batch_size": batch_size,
                "resident_batch_capacity": per_worker + int(slot < extra_credits),
                "resident_cpu_affinity": ",".join(map(str, group)),
            },
        ))
        for slot, group in enumerate(cpu_groups)
    ]
