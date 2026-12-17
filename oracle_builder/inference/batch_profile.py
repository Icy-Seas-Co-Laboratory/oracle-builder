"""Advisory resident batch calibration for one immutable artifact and GPU runtime."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Callable

from oracle_data_contracts.batch_memory import batch_memory_candidate, merge_batch_memory


class ResidentBatchProfile:
    def __init__(
        self, directory: Path, *, fingerprint: str, device: dict[str, Any],
        runtime_version: str, read_peak_bytes: Callable[[], int | None],
    ):
        identity = {
            "schema": 1,
            "fingerprint": fingerprint,
            "runtime_version": runtime_version,
            "device": {key: value for key, value in device.items() if key != "vram_free_bytes"},
        }
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        self.path = directory / f"{key}.json"
        self.device = device
        self.read_peak_bytes = read_peak_bytes
        try:
            with self.path.open("rb") as stream:
                self.observations = merge_batch_memory(json.loads(stream.read(32 * 1024)))
        except (OSError, ValueError):
            self.observations = []

    def candidate(self, maximum: int) -> int | None:
        hint = batch_memory_candidate(
            self.observations, self.device, minimum=1, maximum=maximum, target_fraction=0.9,
        )
        if hint is None:
            return None
        anchor = max(self.observations, key=lambda row: row["batch_size"])
        free = self.device["vram_free_bytes"]
        if free >= anchor["vram_free_bytes"] * 1.25:
            # Recover capacity if another process freed substantial memory.
            # Extrapolate by at most one doubling, then verify on the GPU.
            batch = anchor["batch_size"]
            budget = int(free * 0.9)
            estimate = min(maximum, 2 * batch, batch * budget // anchor["peak_bytes"])
            return max(hint, estimate)
        return hint

    def record(self, batch_size: int) -> None:
        peak = self.read_peak_bytes()
        if peak is None:
            return
        self.observations = merge_batch_memory(self.observations, [
            {**self.device, "batch_size": batch_size, "peak_bytes": peak},
        ])
        temporary: Path | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False, mode="w", encoding="utf-8") as stream:
                temporary = Path(stream.name)
                json.dump(self.observations, stream)
            os.replace(temporary, self.path)
        except OSError:
            # The profile only skips failed probes; serving does not require it.
            pass
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
