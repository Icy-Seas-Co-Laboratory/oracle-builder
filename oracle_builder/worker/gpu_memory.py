"""Optional NVIDIA memory telemetry for a worker pinned to one GPU."""

from __future__ import annotations

import csv
from importlib.metadata import PackageNotFoundError, version
import os
import subprocess


def worker_gpu_memory() -> dict[str, str | int] | None:
    selector = os.environ.get("CUDA_VISIBLE_DEVICES")
    device_args = []
    if selector is not None:
        if selector.startswith("GPU-") and "," not in selector:
            device_args = ["-i", selector]
        elif selector.isdecimal():
            if os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID":
                device_args = ["-i", selector]
            elif selector != "0":
                return None
        else:
            return None
    try:
        output = subprocess.run(
            ["nvidia-smi", *device_args, "--query-gpu=name,driver_version,memory.total,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=3, stdin=subprocess.DEVNULL,
        )
        rows = list(csv.reader(output.stdout.splitlines(), skipinitialspace=True))
        if len(rows) != 1 or len(rows[0]) != 4:
            return None
        model, driver, total, free = rows[0]
        total_bytes, free_bytes = int(total) * 2**20, int(free) * 2**20
        # A resident process can intentionally expose only a logical slice of
        # a shared GPU.  Batch calibration must use that slice rather than
        # host-wide free VRAM, otherwise concurrent residents over-admit.
        configured_limit = os.environ.get("ORACLE_RESIDENT_VRAM_LIMIT_MIB")
        if configured_limit is not None:
            try:
                limit_bytes = int(configured_limit) * 2**20
            except ValueError:
                return None
            if limit_bytes < 1:
                return None
            total_bytes = min(total_bytes, limit_bytes)
            free_bytes = min(free_bytes, limit_bytes)
        if not 0 < free_bytes <= total_bytes:
            return None
        return {
            "gpu_model": model,
            "driver_version": driver,
            "tensorflow_version": version("tensorflow"),
            "vram_total_bytes": total_bytes,
            "vram_free_bytes": free_bytes,
        }
    except (OSError, ValueError, subprocess.SubprocessError, PackageNotFoundError):
        # CPU, Metal, and ambiguous GPU assignments use bounded probing directly.
        return None
