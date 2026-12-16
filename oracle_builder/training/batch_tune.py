"""Bounded, isolated training-batch calibration for a sealed run config.

This module is deliberately a short-lived process: TensorFlow can retain GPU
allocations after an OOM, so trying several batch sizes inside the compute API
process would make its later admission decisions less trustworthy.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import multiprocessing
from pathlib import Path
from typing import Any


_RESULT_PREFIX = "ORACLE_BATCH_TUNE_RESULT="


class BatchMemoryExhausted(RuntimeError):
    """The smallest candidate exceeded the device's available memory."""


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate a safe Oracle Builder training batch size.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--maximum", required=True, type=int)
    parser.add_argument("--minimum", type=int, default=1)
    parser.add_argument("--safety-factor", type=float, default=0.8)
    parser.add_argument("--vram-total-mib", type=int)
    parser.add_argument("--target-vram-min", type=float, default=0.30)
    parser.add_argument("--target-vram-max", type=float, default=0.80)
    return parser.parse_args()


def _is_memory_error(error: BaseException) -> bool:
    # TensorFlow's ResourceExhaustedError often says only "failed to allocate
    # memory". Its class name is not included in str(error).
    message = " ".join([*(cls.__name__ for cls in type(error).__mro__), str(error)]).lower()
    return any(token in message for token in (
        "resourceexhausted", "memoryerror", "out of memory", "oom",
        "cuda_error_out_of_memory", "failed to allocate memory",
    ))


def _first_tensor(value: Any):
    import tensorflow as tf

    tensors = tf.nest.flatten(value)
    if not tensors:
        raise ValueError("The model did not produce a tensor output")
    return tf.cast(tensors[0], tf.float32)


def _probe_child(config: dict[str, Any], input_path: str, batch_size: int, connection) -> None:
    try:
        from oracle_builder.training.distribution import gpu_lease_scope
        with gpu_lease_scope():
            result = _probe_batch(config, input_path, batch_size)
        connection.send({"result": result})
    except Exception as error:
        connection.send({"error": f"{type(error).__name__}: {error}", "memory_error": _is_memory_error(error)})
    finally:
        connection.close()


def _probe(config: dict[str, Any], input_path: str, batch_size: int) -> dict[str, Any]:
    # A new spawned process per candidate releases all TensorFlow/CUDA state,
    # including retained allocations after failed forward/backward passes.
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_probe_child, args=(config, input_path, batch_size, sender))
    process.start()
    sender.close()
    try:
        if not receiver.poll(180):
            raise TimeoutError(f"Batch {batch_size} probe exceeded its 3-minute limit")
        try:
            report = receiver.recv()
        except EOFError as error:
            process.join(timeout=5)
            raise RuntimeError(f"Batch {batch_size} probe exited without a result (status {process.exitcode})") from error
        process.join(timeout=10)
        if "error" in report:
            exception = MemoryError if report["memory_error"] else RuntimeError
            raise exception(report["error"])
        return report["result"]
    finally:
        if process.is_alive():
            process.terminate()
        process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join()
        receiver.close()


def _probe_batch(config: dict[str, Any], input_path: str, batch_size: int) -> dict[str, Any]:
    """Run one genuine forward/backward pass without updating model weights."""
    import tensorflow as tf

    from oracle_builder.data.sqlite_dataset import make_tf_datasets
    from oracle_builder.registry import get_model_builder
    from oracle_builder.training.distribution import select_distribution_strategy

    candidate = copy.deepcopy(config)
    candidate.setdefault("data", {})["batch_size"] = batch_size
    datasets, _records = make_tf_datasets(input_path, candidate)
    batch = next(iter(datasets["train"]))
    inputs = batch[0] if isinstance(batch, tuple) else batch
    first_input = _first_tensor(inputs)
    observed = int(tf.shape(first_input)[0].numpy())
    strategy, _distribution = select_distribution_strategy(candidate)
    with strategy.scope():
        model = get_model_builder(candidate["run"]["model"])(candidate)
        with tf.GradientTape() as tape:
            outputs = model(inputs, training=True)
            # A scalar over model output intentionally exercises activations
            # and gradients without mutating optimizer state or model weights.
            loss = tf.reduce_mean(_first_tensor(outputs))
        gradients = tape.gradient(loss, model.trainable_variables)
    materialized = [tf.reduce_sum(gradient) for gradient in gradients if gradient is not None]
    if materialized:
        tf.add_n(materialized).numpy()
    memory: dict[str, Any] | None = None
    try:
        # Peak allocator usage is available on supported TensorFlow GPU
        # backends. Each probe runs in a fresh process, so this is scoped to
        # the candidate rather than accumulated across earlier attempts.
        allocator = tf.config.experimental.get_memory_info("GPU:0")
        memory = {
            "peak_bytes": int(allocator.get("peak", 0)),
            "current_bytes": int(allocator.get("current", 0)),
            "source": "tensorflow_allocator",
        }
    except Exception:
        # Metal and older TensorFlow builds do not always expose allocator
        # counters. The caller then falls back to OOM-bound calibration.
        memory = None
    del model, datasets, batch, inputs, gradients, materialized, strategy
    tf.keras.backend.clear_session()
    gc.collect()
    return {"status": "dataset_limit" if observed < batch_size else "passed", "observed_batch_size": observed, **({"memory": memory} if memory else {})}


def tune(
    config_path: str | Path,
    input_path: str | Path,
    *,
    minimum: int = 1,
    maximum: int = 256,
    safety_factor: float = 0.8,
    vram_total_mib: int | None = None,
    target_vram_min: float = 0.30,
    target_vram_max: float = 0.80,
) -> dict[str, Any]:
    if minimum < 1 or maximum < minimum:
        raise ValueError("Batch calibration bounds must be positive and ordered")
    if not 0 < safety_factor <= 1:
        raise ValueError("Batch calibration safety factor must be in (0, 1]")
    if vram_total_mib is not None and vram_total_mib < 1:
        raise ValueError("vram_total_mib must be positive when supplied")
    if not 0 < target_vram_min <= target_vram_max <= 1:
        raise ValueError("VRAM target bounds must be ordered fractions in (0, 1]")
    from oracle_builder.config import resolve_config

    # Resolution gives the probe exactly the V2 configuration that training
    # would execute, including server-derived dataset facts and runtime aliases.
    config = resolve_config(config_path, input_path, Path(config_path).parent / ".batch-tune")
    attempts: list[dict[str, Any]] = []
    largest = 0
    candidate = minimum
    failure_ceiling: int | None = None
    selected: int | None = None
    selected_memory: dict[str, Any] | None = None
    largest_under_target: int | None = None
    largest_under_target_memory: dict[str, Any] | None = None
    total_vram_bytes = vram_total_mib * 1024 * 1024 if vram_total_mib else None
    while candidate <= maximum:
        try:
            result = _probe(config, str(input_path), candidate)
        except Exception as error:
            if not _is_memory_error(error):
                raise RuntimeError(f"Batch probe failed before memory admission: {type(error).__name__}: {error}") from error
            attempts.append({"batch_size": candidate, "status": "out_of_memory"})
            failure_ceiling = candidate
            break
        attempts.append({"batch_size": candidate, **result})
        largest = max(largest, int(result["observed_batch_size"]))
        if result["status"] == "dataset_limit":
            break
        memory = result.get("memory") if isinstance(result.get("memory"), dict) else None
        peak = memory.get("peak_bytes") if memory else None
        if total_vram_bytes and isinstance(peak, int) and peak > 0:
            fraction = peak / total_vram_bytes
            attempts[-1]["vram_fraction"] = fraction
            if fraction <= target_vram_max:
                largest_under_target = candidate
                largest_under_target_memory = memory
            if target_vram_min <= fraction <= target_vram_max:
                selected, selected_memory = candidate, memory
                break
            if fraction > target_vram_max:
                # A power-of-two sequence can jump straight past the desired
                # band.  Keep the highest previous candidate below the ceiling
                # rather than reverting to a potentially unsafe OOM-bound
                # result.  If even batch one exceeds it, it is the only
                # verified choice and remains the conservative selection.
                selected = largest_under_target or candidate
                selected_memory = largest_under_target_memory or memory
                break
        candidate *= 2

    if largest < 1:
        if failure_ceiling is not None:
            raise BatchMemoryExhausted("The smallest requested batch did not fit in GPU memory")
        raise RuntimeError("No batch size completed a forward/backward probe")
    if selected is not None:
        return {
            "ready": True,
            "probe_kind": "representative_forward_backward",
            "tuning_strategy": "vram_target_power_of_two",
            "recommended_batch_size": selected,
            "largest_verified_batch_size": largest,
            "target_vram_fraction": {"minimum": target_vram_min, "maximum": target_vram_max},
            "vram_total_mib": vram_total_mib,
            "selected_peak_memory_mib": selected_memory["peak_bytes"] / (1024 * 1024) if selected_memory else None,
            "attempts": attempts,
        }
    if failure_ceiling is not None and largest + minimum < failure_ceiling:
        low, high = largest + minimum, failure_ceiling - minimum
        while low <= high:
            candidate = ((low + high) // 2 // minimum) * minimum
            try:
                result = _probe(config, str(input_path), candidate)
            except Exception as error:
                if not _is_memory_error(error):
                    raise RuntimeError(f"Batch probe failed before memory admission: {type(error).__name__}: {error}") from error
                attempts.append({"batch_size": candidate, "status": "out_of_memory"})
                high = candidate - minimum
                continue
            attempts.append({"batch_size": candidate, **result})
            largest = max(largest, int(result["observed_batch_size"]))
            low = candidate + minimum

    recommended = max(minimum, min(largest, (int(largest * safety_factor) // minimum) * minimum))
    if recommended != largest:
        # Verify the conservative value too; the evidence must cover the batch
        # size we actually seal, not only a larger neighbouring candidate.
        try:
            result = _probe(config, str(input_path), recommended)
        except Exception as error:
            if not _is_memory_error(error):
                raise RuntimeError(f"Recommended batch probe failed: {type(error).__name__}: {error}") from error
            recommended = largest
            result = {"status": "fallback_to_largest"}
        attempts.append({"batch_size": recommended, **result})
    return {
        "ready": True,
        "probe_kind": "representative_forward_backward",
        "tuning_strategy": "oom_boundary_fallback",
        "recommended_batch_size": recommended,
        "largest_verified_batch_size": largest,
        "safety_factor": safety_factor,
        "attempts": attempts,
    }


def main() -> int:
    args = _arguments()
    try:
        result = tune(
            args.config, args.input,
            minimum=args.minimum, maximum=args.maximum,
            safety_factor=args.safety_factor,
            vram_total_mib=args.vram_total_mib,
            target_vram_min=args.target_vram_min,
            target_vram_max=args.target_vram_max,
        )
    except Exception as error:
        result = {"ready": False, "reasons": [f"{type(error).__name__}: {error}"]}
        if isinstance(error, BatchMemoryExhausted):
            result["failure_code"] = "batch_memory_exhausted"
    print(_RESULT_PREFIX + json.dumps(result, sort_keys=True), flush=True)
    return 0 if result["ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
