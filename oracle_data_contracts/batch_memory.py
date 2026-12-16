"""Bounded GPU memory measurements for a sealed training lineage."""

from __future__ import annotations

from typing import Any


MAX_BATCH_MEMORY_OBSERVATIONS = 32
_DEVICE_FIELDS = ("gpu_model", "driver_version", "tensorflow_version", "vram_total_bytes")


def merge_batch_memory(*groups: object) -> list[dict[str, Any]]:
    """Retain the latest device/batch pairs and their highest measured peaks."""
    observations: dict[tuple, dict[str, Any]] = {}
    for group in groups:
        if not isinstance(group, list):
            continue
        for row in group[-MAX_BATCH_MEMORY_OBSERVATIONS:]:
            if not isinstance(row, dict):
                continue
            labels = [row.get(field) for field in _DEVICE_FIELDS[:3]]
            total, free, batch, peak = (
                row.get(field) for field in ("vram_total_bytes", "vram_free_bytes", "batch_size", "peak_bytes")
            )
            if not all(isinstance(label, str) and 0 < len(label) <= 120 and label.isprintable() for label in labels):
                continue
            if not all(type(value) is int and 0 < value < 2**63 for value in (total, free, batch, peak)):
                continue
            if free > total or peak > total:
                continue
            key = (*labels, total, batch)
            prior = observations.pop(key, None)
            observations[key] = prior if prior and prior["peak_bytes"] > peak else {
                **{field: row[field] for field in _DEVICE_FIELDS},
                "vram_free_bytes": free,
                "batch_size": batch,
                "peak_bytes": peak,
            }
    return list(observations.values())[-MAX_BATCH_MEMORY_OBSERVATIONS:]


def batch_memory_candidate(
    observations: object, device: dict[str, Any], *, minimum: int,
    maximum: int, target_fraction: float,
) -> int | None:
    """Use measured memory as a hint for one probe, never as admission evidence."""
    budget = int(min(device["vram_free_bytes"], device["vram_total_bytes"]) * target_fraction)
    candidates = [
        row for row in merge_batch_memory(observations)
        if row["tensorflow_version"] == device["tensorflow_version"]
    ]
    same_device = [row for row in candidates if all(row[field] == device[field] for field in _DEVICE_FIELDS)]
    for group in (same_device, candidates):
        fitting = [
            row["batch_size"] for row in group
            if minimum <= row["batch_size"] <= maximum and row["peak_bytes"] <= budget
        ]
        if fitting:
            return max(fitting)
    if not candidates:
        return None
    # A large-batch measurement can seed a smaller trial, but fixed model
    # allocations and kernel choices make proportional scaling only an estimate.
    anchor = min(same_device or candidates, key=lambda row: abs(row["batch_size"] - maximum))
    estimate = anchor["batch_size"] * budget // anchor["peak_bytes"]
    return max(minimum, min(maximum, estimate))
