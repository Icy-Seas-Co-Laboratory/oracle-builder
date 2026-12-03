from __future__ import annotations

import gc
import math
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, Iterator

import numpy as np


def posthoc_batch_size(config: dict[str, Any]) -> int:
    """Treat the export setting as an upper bound, independent of training tuning."""
    requested = int(config.get("output", {}).get("intermediate_artifacts", {}).get("batch_size", 32))
    training = int(config.get("data", {}).get("batch_size", 32))
    if requested < 1 or training < 1:
        raise ValueError("embedding export and training batch sizes must be positive")
    return min(requested, training, 32)


class AdaptiveInference:
    """Retry only an uncommitted inference slice and retain the smaller limit.

    The predictor must return host arrays: conversion/synchronization belongs
    inside the attempt so asynchronous allocation failures are caught too.
    No optimizer or model state is reset. A single CPU attempt at batch one
    provides a bounded last resort when GPU inference cannot fit one example.
    """

    def __init__(self, batch_size: int, *, on_retry: Callable[[dict[str, Any]], None] | None = None):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.initial_batch_size = batch_size
        self.batch_size = batch_size
        self.device: str | None = None
        self.retries = 0
        self.on_retry = on_retry

    def summary(self) -> dict[str, Any]:
        return {"initial_batch_size": self.initial_batch_size, "batch_size": self.batch_size,
                "device": self.device or "default", "oom_retries": self.retries}

    def batches(self, inputs: Any, predict: Callable[[Any], Any]) -> Iterator[tuple[slice, Any]]:
        import tensorflow as tf

        count = len(tf.nest.flatten(inputs)[0])
        offset = 0
        while offset < count:
            size = min(self.batch_size, count - offset)
            selection = slice(offset, offset + size)
            try:
                with tf.device(self.device) if self.device else nullcontext():
                    values = predict(tf.nest.map_structure(lambda value: value[selection], inputs))
            except (tf.errors.ResourceExhaustedError, MemoryError) as exc:
                # ResourceExhaustedError can also mean disk/quota exhaustion;
                # reducing a batch must never hide those failures.
                message = str(exc).lower()
                if not isinstance(exc, MemoryError) and not any(marker in message for marker in (
                    "oom", "out of memory", "failed to allocate", "unable to allocate",
                    "could not allocate", "memory allocation", "resource exhausted: memory",
                )):
                    raise
                if self.device is not None:
                    raise RuntimeError(
                        "Post-hoc inference exhausted memory at batch size 1 on CPU after GPU backoff. "
                        "Completed split caches are retained on this worker; retry on a worker with more memory."
                    ) from exc
                previous = size
                if size > 1:
                    self.batch_size = max(1, size // 2)
                else:
                    self.batch_size = 1
                    self.device = "/CPU:0"
                self.retries += 1
                retry = {**self.summary(), "failed_batch_size": previous, "batch_offset": offset}
            else:
                yield selection, values
                del values
                offset += size
                continue
            # Leave the except scope before retrying, releasing the traceback
            # and its references to failed activations. clear_session would
            # invalidate live models and is deliberately unnecessary here.
            gc.collect()
            if self.on_retry is not None:
                self.on_retry(retry)


@dataclass(frozen=True)
class InferenceBatchPlan:
    batch_size: int
    mode: str
    initial_candidate: int
    attempts: tuple[int, ...]
    memory_budget_mb: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_size": self.batch_size,
            "mode": self.mode,
            "initial_candidate": self.initial_candidate,
            "attempts": list(self.attempts),
            "memory_budget_mb": self.memory_budget_mb,
        }


def _power_of_two_at_most(value: int) -> int:
    if value <= 1:
        return 1
    return 2 ** int(math.floor(math.log2(value)))


def _activation_factor(config: dict[str, Any]) -> int:
    architecture = str(config.get("run", {}).get("model", "")).lower()
    if "efficientnet" in architecture or "densenet" in architecture:
        return 72
    if "resnet" in architecture:
        return 56
    if "unet" in architecture:
        return 80
    return 32


def estimate_inference_batch_size(config: dict[str, Any]) -> int:
    settings = config.get("inference", {})
    minimum = max(1, int(settings.get("minimum_batch_size", 1)))
    maximum = max(minimum, int(settings.get("maximum_batch_size", 64)))
    memory_budget_mb = max(64, int(settings.get("memory_budget_mb", 512)))
    sample_values = int(np.prod(config["data"]["input_shape"]))
    estimated_sample_bytes = max(
        sample_values * 4 * _activation_factor(config),
        1,
    )
    candidate = int(memory_budget_mb * 1024 * 1024 / estimated_sample_bytes)
    return max(minimum, min(maximum, _power_of_two_at_most(candidate)))


def resolve_inference_batch_size(
    model,
    config: dict[str, Any],
    *,
    announce: Callable[[str], None] | None = print,
) -> InferenceBatchPlan:
    """Resolve and verify a bounded inference batch without retaining data."""
    settings = config.get("inference", {})
    requested = settings.get("batch_size", "auto")
    minimum = max(1, int(settings.get("minimum_batch_size", 1)))
    maximum = max(minimum, int(settings.get("maximum_batch_size", 64)))
    memory_budget_mb = max(64, int(settings.get("memory_budget_mb", 512)))
    if isinstance(requested, str) and requested.lower() == "auto":
        mode = "auto"
        candidate = estimate_inference_batch_size(config)
        # The training batch has already been verified on this worker. Start
        # no higher when probing post-training inference memory.
        training_batch = config.get("data", {}).get("batch_size")
        if isinstance(training_batch, int) and not isinstance(training_batch, bool) and training_batch > 0:
            candidate = min(candidate, max(minimum, training_batch))
    else:
        mode = "fixed"
        candidate = int(requested)
        if candidate < 1:
            raise ValueError("inference.batch_size must be 'auto' or a positive integer")
        candidate = min(candidate, maximum)
    initial = candidate
    attempts: list[int] = []
    while True:
        attempts.append(candidate)
        try:
            sample = np.zeros(
                (candidate, *config["data"]["input_shape"]),
                dtype="float32",
            )
            model_inputs: Any = sample
            model_config = config.get("model", {})
            metadata_specs = model_config.get(
                "auxiliary_features_fitted",
                model_config.get("auxiliary_features", []),
            )
            if metadata_specs:
                metadata = np.zeros(
                    (candidate, len(metadata_specs)),
                    dtype="float32",
                )
                model_inputs = {"image": sample, "metadata": metadata}
            model(model_inputs, training=False)
            break
        except Exception as exc:
            try:
                import tensorflow as tf

                is_oom = isinstance(exc, tf.errors.ResourceExhaustedError)
            except ImportError:  # pragma: no cover
                is_oom = False
            if not is_oom or candidate <= minimum:
                raise
            candidate = max(minimum, candidate // 2)
            if announce is not None:
                announce(
                    "Inference batch probe exhausted device memory; "
                    f"retrying with batch size {candidate}."
                )
    plan = InferenceBatchPlan(
        batch_size=candidate,
        mode=mode,
        initial_candidate=initial,
        attempts=tuple(attempts),
        memory_budget_mb=memory_budget_mb,
    )
    if announce is not None:
        announce(
            f"Inference batch size: {plan.batch_size} "
            f"({plan.mode}, verified with a forward pass; "
            f"memory budget {plan.memory_budget_mb} MiB)."
        )
    return plan
