"""Explicit resource bounds for one resident inference worker process.

The coordinator may run several worker *processes* against a physical GPU.
Each process receives an independent profile, so TensorFlow, admission, and
CPU placement remain bounded without relying on a host-wide heuristic.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Mapping

from oracle_builder.inference import RESIDENT_MAX_BATCHES


@dataclass(frozen=True)
class ResidentWorkerProfile:
    """The serving bounds for one registered resident worker instance."""

    gpu_slots: int = 1
    vram_limit_mib: int | None = None
    batch_size: int | None = None
    batch_capacity: int = 1
    cpu_affinity: tuple[int, ...] = ()

    def capabilities(self) -> dict[str, int | str]:
        """Stable, scheduler-visible limits.  Affinity is host-local metadata."""
        result = {
            "resident_gpu_slots": self.gpu_slots,
            "resident_batch_capacity": self.batch_capacity,
        }
        if self.vram_limit_mib is not None:
            result["resident_vram_limit_mib"] = self.vram_limit_mib
        if self.batch_size is not None:
            result["resident_batch_size"] = self.batch_size
        if self.cpu_affinity:
            result["resident_cpu_affinity"] = ",".join(str(cpu) for cpu in self.cpu_affinity)
        return result

    def environment(self) -> dict[str, str]:
        result = {
            "ORACLE_RESIDENT_GPU_SLOTS": str(self.gpu_slots),
            "ORACLE_RESIDENT_BATCH_CAPACITY": str(self.batch_capacity),
        }
        if self.vram_limit_mib is not None:
            result["ORACLE_RESIDENT_VRAM_LIMIT_MIB"] = str(self.vram_limit_mib)
        if self.batch_size is not None:
            result["ORACLE_RESIDENT_BATCH_SIZE"] = str(self.batch_size)
        if self.cpu_affinity:
            result["ORACLE_RESIDENT_CPU_AFFINITY"] = ",".join(str(cpu) for cpu in self.cpu_affinity)
        return result


def _positive(value: object, name: str, *, maximum: int | None = None) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    try:
        parsed = int(str(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if parsed < 1 or (maximum is not None and parsed > maximum):
        suffix = f" no greater than {maximum}" if maximum is not None else ""
        raise ValueError(f"{name} must be a positive integer{suffix}")
    return parsed


def _affinity(value: object | None) -> tuple[int, ...]:
    if value is None or str(value).strip() == "":
        return ()
    try:
        values = tuple(int(piece.strip()) for piece in str(value).split(","))
    except ValueError as exc:
        raise ValueError("resident_cpu_affinity must be comma-separated CPU IDs") from exc
    if not values or any(cpu < 0 for cpu in values) or len(set(values)) != len(values):
        raise ValueError("resident_cpu_affinity must contain unique non-negative CPU IDs")
    return values


def resident_worker_profile(
    capabilities: Mapping[str, object] | None = None, *, environ: Mapping[str, str] | None = None,
) -> ResidentWorkerProfile:
    """Read a profile from worker capabilities with environment fallbacks.

    Capabilities deliberately win.  This makes a persisted worker deployment
    self-describing while preserving environment-only launches used by older
    systemd and Docker installations.
    """
    values = capabilities or {}
    environment = os.environ if environ is None else environ

    def get(key: str, env_key: str) -> object | None:
        return values[key] if key in values else environment.get(env_key)

    slots = get("resident_gpu_slots", "ORACLE_RESIDENT_GPU_SLOTS")
    capacity = get("resident_batch_capacity", "ORACLE_RESIDENT_BATCH_CAPACITY")
    vram = get("resident_vram_limit_mib", "ORACLE_RESIDENT_VRAM_LIMIT_MIB")
    batch = get("resident_batch_size", "ORACLE_RESIDENT_BATCH_SIZE")
    affinity = get("resident_cpu_affinity", "ORACLE_RESIDENT_CPU_AFFINITY")
    advertised_cpus = values.get("cpu_capacity", 1)
    default_capacity = min(advertised_cpus, RESIDENT_MAX_BATCHES) if type(advertised_cpus) is int and advertised_cpus > 0 else 1
    return ResidentWorkerProfile(
        gpu_slots=1 if slots is None else _positive(slots, "resident_gpu_slots", maximum=RESIDENT_MAX_BATCHES),
        batch_capacity=default_capacity if capacity is None else _positive(
            capacity, "resident_batch_capacity", maximum=RESIDENT_MAX_BATCHES,
        ),
        vram_limit_mib=None if vram is None else _positive(vram, "resident_vram_limit_mib"),
        batch_size=None if batch is None else _positive(batch, "resident_batch_size"),
        cpu_affinity=_affinity(affinity),
    )


def apply_cpu_affinity(profile: ResidentWorkerProfile) -> None:
    """Pin only the resident child process when the host supports affinity."""
    if not profile.cpu_affinity:
        return
    if not hasattr(os, "sched_setaffinity"):
        raise RuntimeError("resident_cpu_affinity requires Linux CPU affinity support")
    os.sched_setaffinity(0, profile.cpu_affinity)
