"""Measure resident inference layouts on one isolated NVIDIA GPU."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path
from statistics import mean, median
import subprocess
from threading import Thread
from time import perf_counter

from oracle_builder.inference import RESIDENT_MAX_BATCHES
from oracle_builder.inference.layout import resident_worker_plan


def _positive(value: str) -> int:
    try:
        count = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a positive integer") from exc
    if count < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return count


def _counts(value: str) -> tuple[int, ...]:
    return tuple(dict.fromkeys(_positive(item) for item in value.split(",")))


def _physical_cpus(gpu: str) -> list[int]:
    if not hasattr(os, "sched_getaffinity"):
        raise ValueError("The inference assay requires Linux CPU affinity and nvidia-smi.")
    bus = _gpu_query(gpu, "--query-gpu=pci.bus_id", "--format=csv,noheader").lower()
    bus = bus[-12:]  # NVIDIA uses an eight-digit PCI domain, while sysfs uses four.
    local_file = Path("/sys/bus/pci/devices") / bus / "local_cpulist"
    local_cpus: set[int] = set()
    if local_file.is_file():
        for item in local_file.read_text().strip().split(","):
            first, _, last = item.partition("-")
            local_cpus.update(range(int(first), int(last or first) + 1))
    representatives: dict[str, int] = {}
    for cpu in sorted(os.sched_getaffinity(0), key=lambda cpu: (cpu not in local_cpus, cpu)):
        siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        key = siblings.read_text().strip() if siblings.exists() else str(cpu)
        representatives.setdefault(key, cpu)
    return list(representatives.values())


def _split(total: int, workers: int) -> list[int]:
    quotient, remainder = divmod(total, workers)
    return [quotient + (i < remainder) for i in range(workers)]


def _cpu_groups(cpus: list[int], workers: int) -> list[list[int]]:
    groups = iter(cpus)
    return [list(itertools.islice(groups, width)) for width in _split(len(cpus), workers)]


def _gpu_query(selector: str, *arguments: str) -> str:
    return subprocess.check_output(["nvidia-smi", "-i", selector, *arguments], text=True, timeout=10).strip()


def _worker(pipe, artifact: str, fixture: str, cpus: list[int], memory_mib: int) -> None:
    """Load the resident model once and accept independent measured trials."""
    try:
        os.sched_setaffinity(0, cpus)
        for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[key] = "1"
        import tensorflow as tf

        tf.config.threading.set_intra_op_parallelism_threads(min(2, len(cpus)))
        tf.config.threading.set_inter_op_parallelism_threads(min(2, len(cpus)))
        devices = tf.config.list_physical_devices("GPU")
        if len(devices) != 1:
            raise ValueError("The assay worker must see exactly one GPU.")
        tf.config.set_logical_device_configuration(
            devices[0], [tf.config.LogicalDeviceConfiguration(memory_limit=memory_mib)]
        )
        from oracle_data_contracts.inference_v2 import encode_v2_inference_request
        from oracle_builder.inference.bundle import InferenceBundle
        from oracle_builder.inference.resident import _PredictionLane
        from oracle_builder.inference.transport_v2 import (
            decode_v2_inference_request, encode_v2_inference_result_set, project_v2_result_set,
        )
        from oracle_builder.inference.image_contract_v2 import capabilities_for_artifact

        bundle = InferenceBundle.load(Path(artifact))
        source = decode_v2_inference_request(Path(fixture).read_bytes())
        if bundle.model_reference.task != "classification" or source.task != "classification":
            raise ValueError("The assay requires a classification artifact and a classification request.")
        if not source.items:
            raise ValueError("The assay request has no ROI inputs.")
        options = source.response_options
        capabilities = capabilities_for_artifact(artifact, bundle.model_reference.task)
        supported = frozenset(capabilities["possible_outputs"])
        defaults = frozenset(capabilities["default_outputs"])
        if not bundle.can_split_classification_batch:
            raise ValueError("The assay requires a non-stratified resident classification model.")
        pipe.send({"cohort_items": len(source.items)})
        warm_sizes: set[int] = set()
        while (trial := pipe.recv()) is not None:
            batch, credits, batches, offset = trial
            if batch > len(source.items):
                pipe.send({"error": f"The fixture has fewer than {batch} ROIs."})
                continue
            if batch not in warm_sizes:
                warm = bundle.warm_for_serving((batch,))
                resolved = warm.get("resolved_max_batch_size", batch)
                if resolved != batch:
                    pipe.send({"error": f"GPU warmup resolved to batch size {resolved}."})
                    continue
                warm_sizes.add(batch)
            payloads = [
                encode_v2_inference_request(replace(
                    source, items=source.items[offset:offset + batch],
                ), compresslevel=1)
                for offset in range(0, len(source.items) - batch + 1, batch)
            ]
            lane = _PredictionLane(
                bundle, max_batch_size=batch, max_wait_ms=0,
                queue_capacity=credits, request_capacity=credits, postprocess_workers=1,
            )
            try:
                def predict(index: int) -> tuple[float, dict[str, float]]:
                    started = perf_counter()
                    request = decode_v2_inference_request(payloads[index % len(payloads)])
                    decoded_at = perf_counter()
                    result = lane.submit(request.items)
                    if len(result.results) != batch or any(
                        row.status != "ok" or row.item_id != item.item_id or row.input_sha256 != item.input_sha256
                        for row, item in zip(result.results, request.items, strict=True)
                    ):
                        raise ValueError("A measured request failed or its ROI identity changed.")
                    packed_at = perf_counter()
                    projected = project_v2_result_set(
                        result, options, request.task, supported_outputs=supported, default_outputs=defaults,
                    )
                    encode_v2_inference_result_set(projected, evidence_format=options.evidence_format)
                    finished = perf_counter()
                    phases = result.parameters["batch_diagnostics"]["phase_timings_ms"]
                    return (finished - started) * 1000, {
                        **phases, "decode": (decoded_at - started) * 1000,
                        "pack": (finished - packed_at) * 1000,
                    }

                predict(0)
                pipe.send({"ready": True})
                if pipe.recv() == "start":
                    with ThreadPoolExecutor(max_workers=credits) as requests:
                        pipe.send({"timings": list(requests.map(predict, range(offset, offset + batches)))})
            finally:
                lane.close()
    except EOFError:
        pass
    except Exception as exc:
        pipe.send({"error": f"{type(exc).__name__}: {exc}"})
    finally:
        pipe.close()


class _DeviceSamples:
    def __init__(self, gpu: str):
        self.samples: list[tuple[float, int, int]] = []
        self.process = subprocess.Popen([
            "nvidia-smi", "-i", gpu, "--query-gpu=memory.used,utilization.gpu",
            "--format=csv,noheader,nounits", "--loop-ms=200",
        ], stdout=subprocess.PIPE, text=True)
        self.thread = Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            try:
                memory, utilization = map(int, line.split(","))
            except ValueError:
                continue
            self.samples.append((perf_counter(), memory, utilization))

    def close(self) -> None:
        self.process.terminate()
        self.process.wait(timeout=5)
        self.thread.join(timeout=5)
        if self.process.stdout is not None:
            self.process.stdout.close()


def _receive(pipe, timeout: float) -> dict:
    if not pipe.poll(timeout):
        raise TimeoutError("An assay worker exceeded the trial timeout.")
    return pipe.recv()


def _emit(result: dict) -> None:
    print(json.dumps(result, sort_keys=True), flush=True)


def _run_group(args, gpu: str, cpus: list[int], workers: int, memory: int) -> list[dict]:
    context = mp.get_context("spawn")
    children = []
    completed = []
    per_worker_mib = memory // workers
    try:
        for affinity in _cpu_groups(cpus, workers):
            connection, child_connection = context.Pipe()
            child = context.Process(target=_worker, args=(
                child_connection, str(args.artifact), str(args.request), affinity, per_worker_mib,
            ))
            child.start()
            child_connection.close()
            children.append((connection, child))
            state = _receive(connection, args.timeout)
            if "error" in state:
                raise ValueError(state["error"])
        for batch, credits in itertools.product(args.batch_sizes, args.in_flight):
            base = {
                "cpu_affinity_by_worker": _cpu_groups(cpus, workers),
                "cores": len(cpus), "workers": workers, "batch_size": batch, "in_flight": credits,
                "worker_memory_mib": per_worker_mib,
            }
            total_batches = args.items // batch
            per_worker_credits = _split(credits, workers)
            if total_batches < workers or min(per_worker_credits) < 1 or max(per_worker_credits) > RESIDENT_MAX_BATCHES:
                _emit({**base, "status": "skipped", "reason": "The ROI or request budget cannot fill this layout."})
                continue
            trials = []
            for repeat_no in range(args.repeats):
                statuses = []
                offset = 0
                for (connection, _), credit, batches in zip(children, per_worker_credits, _split(total_batches, workers), strict=True):
                    connection.send((batch, credit, batches, offset))
                    offset += batches
                    statuses.append(_receive(connection, args.timeout))
                if not all(state.get("ready") for state in statuses):
                    for (connection, _), status in zip(children, statuses, strict=True):
                        if status.get("ready"):
                            connection.send("skip")
                    errors = [status["error"] for status in statuses if "error" in status]
                    _emit({**base, "status": "skipped", "reason": "; ".join(errors)})
                    break

                monitor = _DeviceSamples(gpu)
                try:
                    started = perf_counter()
                    for connection, _ in children:
                        connection.send("start")
                    rows = []
                    for connection, _ in children:
                        response = _receive(connection, max(0, args.timeout - (perf_counter() - started)))
                        if "error" in response:
                            raise ValueError(response["error"])
                        rows.extend(response["timings"])
                    finished = perf_counter()
                finally:
                    monitor.close()
                if len(rows) != total_batches:
                    raise ValueError("The assay did not receive all measured batches.")
                samples = [(memory_used, utilization) for at, memory_used, utilization in monitor.samples
                           if started <= at <= finished]
                latencies = sorted(value for value, _ in rows)
                trial = {
                    **base, "status": "ok", "repeat": repeat_no + 1, "rois": total_batches * batch,
                    "roi_per_second": total_batches * batch / (finished - started),
                    "p90_request_ms": latencies[int(.9 * (len(latencies) - 1))],
                    "median_phase_ms": {key: median(phases[key] for _, phases in rows) for key in rows[0][1]},
                    "peak_device_mib": max((used for used, _ in samples), default=None),
                    "mean_gpu_utilization": mean(util for _, util in samples) if samples else None,
                }
                trials.append(trial)
                _emit(trial)
            if len(trials) == args.repeats:
                rate = median(trial["roi_per_second"] for trial in trials)
                peak = [trial["peak_device_mib"] for trial in trials if trial["peak_device_mib"] is not None]
                completed.append({
                    **base, "median_roi_per_second": rate, "roi_per_second_per_core": rate / len(cpus),
                    "median_p90_request_ms": median(trial["p90_request_ms"] for trial in trials),
                    "peak_device_mib": max(peak) if peak else None,
                })
    except (EOFError, OSError, ValueError) as exc:
        _emit({"status": "failed", "workers": workers, "cores": len(cpus), "reason": str(exc)})
    finally:
        for connection, child in children:
            if child.is_alive():
                try:
                    connection.send(None)
                except OSError:
                    pass
            connection.close()
        for _, child in children:
            child.join(3)
            if child.is_alive():
                child.kill()
                child.join()
            child.close()
    return completed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True, help="Extracted, sealed Oracle run artifact")
    parser.add_argument("--request", type=Path, required=True, help="Representative V2 classification request NPZ")
    parser.add_argument("--gpu", required=True, help="NVIDIA GPU UUID or index (the device must be idle)")
    parser.add_argument("--cores", type=_counts, default=(8,), help="Comma-separated physical CPU budgets")
    parser.add_argument("--workers", type=_counts, default=(1, 2, 4))
    parser.add_argument("--batch-sizes", type=_counts, default=(32, 64, 128))
    parser.add_argument("--in-flight", type=_counts, default=(4, 8), help="Total requests across all resident processes")
    parser.add_argument("--items", type=_positive, default=4096, help="Approximate number of ROI evaluations per trial")
    parser.add_argument("--repeats", type=_positive, default=2)
    parser.add_argument("--timeout", type=_positive, default=180, help="Maximum seconds for a warmup or measured trial")
    parser.add_argument("--gpu-memory-mib", type=_positive, help="Combined TensorFlow memory cap (default 82%% of GPU memory)")
    args = parser.parse_args(argv)
    if max(args.batch_sizes) > 1024:
        parser.error("--batch-sizes cannot exceed the 1,024-ROI V2 request limit.")
    try:
        gpu, name, capacity, used = (part.strip() for part in _gpu_query(
            args.gpu, "--query-gpu=uuid,name,memory.total,memory.used", "--format=csv,noheader,nounits",
        ).split(","))
        if _gpu_query(gpu, "--query-compute-apps=pid", "--format=csv,noheader,nounits"):
            raise ValueError("The selected GPU already has a compute process.")
        cpus = _physical_cpus(gpu)
        if max(args.cores) > len(cpus):
            raise ValueError(f"At most {len(cpus)} physical CPU cores are available to this process.")
        memory = args.gpu_memory_mib or int(int(capacity) * .82)
        if memory >= int(capacity) - int(used):
            raise ValueError("The memory cap must leave room for CUDA contexts.")
        if not args.artifact.is_dir() or not args.request.is_file():
            raise ValueError("--artifact must be an extracted directory and --request an NPZ file.")
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        parser.error(str(exc))
    from oracle_builder.artifacts import validate_run_artifact

    artifact = validate_run_artifact(args.artifact)
    if not artifact.get("valid") or artifact.get("lifecycle") != "sealed" or artifact.get("status") != "complete":
        parser.error("--artifact must be a verified, sealed and complete model run.")
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    _emit({"status": "device", "gpu": gpu, "name": name, "gpu_capacity_mib": int(capacity),
           "tf_budget_mib": memory, "artifact_fingerprint": artifact.get("fingerprint_sha256"),
           "artifact": str(args.artifact), "fixture": str(args.request)})
    completed = [
        result for cores, workers in itertools.product(args.cores, args.workers)
        if workers <= cores
        for result in _run_group(args, gpu, cpus[:cores], workers, memory)
    ]
    if not completed:
        parser.exit(1, "No assay layout completed all repetitions.\n")
    def recommended(rows: list[dict]) -> dict:
        fastest = max(row["median_roi_per_second"] for row in rows)
        # Small timing differences should not add whole CUDA processes.
        competitive = [row for row in rows if row["median_roi_per_second"] >= .97 * fastest]
        best = min(competitive, key=lambda row: (row["workers"], row["cores"],
                                                -row["median_roi_per_second"]))
        return {**best, "worker_plan": resident_worker_plan(
            gpu_id=gpu, gpu_memory_mib=int(capacity),
            worker_memory_mib=best["worker_memory_mib"], batch_size=best["batch_size"],
            in_flight=best["in_flight"], cpu_groups=best["cpu_affinity_by_worker"],
        )}

    _emit({"status": "recommendation", "gpu": gpu, "artifact_fingerprint": artifact.get("fingerprint_sha256"),
           "best": recommended(completed),
           "best_by_cpu_budget": {cores: recommended([row for row in completed if row["cores"] == cores])
                                  for cores in sorted({row["cores"] for row in completed})}})



if __name__ == "__main__":
    main()
