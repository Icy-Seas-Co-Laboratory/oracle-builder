from __future__ import annotations

import copy
import time
from collections.abc import AsyncIterable, AsyncIterator, Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from oracle_builder.artifacts import read_run_config, read_run_manifest
from oracle_builder.clustering.evidence import ClusterEvidenceIndex
from oracle_builder.classification.evidence import IdentityEvidenceIndex
from oracle_builder.data.decoders import (
    prepare_classification_input,
)
from oracle_builder.inference.image_contract_v2 import classification_input_capabilities
from oracle_builder.classification.metadata import enabled as auxiliary_features_enabled, vector as auxiliary_feature_vector
from oracle_builder.classification.stratification import stratum_for_array
from oracle_builder.data.sqlite_dataset import prepare_segmentation_input
from oracle_builder.data.tiling import extract_tile, plan_tiles, reassemble_tiles
from oracle_builder.evaluation.segmentation_targets import (
    CANDIDATE_DELTA,
    reconstruct_validated_mask,
    reconstruct_validated_probability,
    segmentation_target_mode,
)
from oracle_builder.inference.contracts import (
    ArrayPayload,
    InferenceItem,
    InferenceResult,
    InferenceResultSet,
    ModelReference,
    new_uuid,
    utc_now,
)
from oracle_builder.inference.executor import (
    ClassificationExecutor,
    EmbeddingExecutor,
    execution_device_diagnostics,
)
from oracle_builder.saving.load_test import load_model_for_run, load_model_from_dir
from oracle_builder.saving.save_model import read_stratification_manifest
from oracle_builder.posthoc.head import load_posthoc_head, posthoc_output


def _labels(config: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {
        int(row["class_index"]): dict(row)
        for row in config.get("neural_labels", config.get("dataset", {}).get("labels", []))
    }


def _stratified_child_config(
    parent: dict[str, Any], entry: dict[str, Any], dimension: int
) -> dict[str, Any]:
    """Resolve the child config stored by a stratified training controller."""
    config = copy.deepcopy(parent)
    supplied = entry.get("config")
    if isinstance(supplied, dict):
        # Controller may store a compact child override rather than a full
        # duplicated run config.  Deep-update the sections it supplies.
        for key, value in supplied.items():
            if isinstance(value, dict) and isinstance(config.get(key), dict):
                config[key].update(copy.deepcopy(value))
            else:
                config[key] = copy.deepcopy(value)
    shape = list(config["data"]["input_shape"])
    shape[:2] = [dimension, dimension]
    config["data"]["input_shape"] = shape
    stratification = config.setdefault("classification", {}).setdefault("stratification", {})
    stratification["_active_dimension"] = dimension
    return config


def _segmentation_outputs(model, batch: np.ndarray, activation: str) -> dict[str, Any]:
    if hasattr(model, "predict_outputs"):
        outputs = model.predict_outputs(batch, verbose=0)
        return {
            "logits": np.asarray(outputs["logits"]),
            "probabilities": np.asarray(outputs["probabilities"]),
            "logits_source": outputs.get("logits_source", "model"),
        }
    try:
        direct = model.predict(batch, verbose=0)
        if isinstance(direct, dict) and {"logits", "probabilities"}.issubset(direct):
            return {
                "logits": np.asarray(direct["logits"]),
                "probabilities": np.asarray(direct["probabilities"]),
                "logits_source": "model",
            }
        from tensorflow import keras

        view = keras.Model(
            model.input,
            {
                "logits": model.get_layer("logits").output,
                "probabilities": model.output,
            },
        )
        outputs = view.predict(batch, verbose=0)
        return {
            "logits": np.asarray(outputs["logits"]),
            "probabilities": np.asarray(outputs["probabilities"]),
            "logits_source": "model",
        }
    except (AttributeError, ValueError):
        probabilities = np.asarray(model.predict(batch, verbose=0))
        clipped = np.clip(probabilities, 1e-7, 1.0 - 1e-7)
        if activation == "sigmoid":
            logits = np.log(clipped) - np.log1p(-clipped)
            source = "derived_inverse_sigmoid"
        else:
            logits = np.log(np.clip(probabilities, 1e-7, 1.0))
            source = "derived_log_probability"
        return {
            "logits": logits.astype("float32"),
            "probabilities": probabilities,
            "logits_source": source,
        }


def _prepare_segmentation_tile(
    raw: np.ndarray, config: dict[str, Any]
) -> np.ndarray:
    prepared = prepare_segmentation_input(
        raw, config["data"]["input_shape"], config
    )
    if config.get("data", {}).get("candidate_sdf", False):
        return np.asarray(prepared, dtype="float32")
    value = np.asarray(prepared)
    if value.ndim == 3 and value.shape[-1] == 2:
        roi = value[..., 0].astype("float32")
        if np.asarray(raw).dtype.kind in {"u", "i"} and roi.max(initial=0) > 1:
            roi /= float(np.iinfo(np.asarray(raw).dtype).max)
        candidate = (value[..., 1] > 0).astype("float32")
        return np.stack([roi, candidate], axis=-1)
    if value.dtype.kind in {"u", "i"} and value.max(initial=0) > 1:
        value = value.astype("float32") / float(np.iinfo(value.dtype).max)
    return value.astype("float32")


class InferenceBundle:
    """A portable preprocessor + neural core + postprocessor inference unit."""

    def __init__(
        self,
        model: Any,
        config: dict[str, Any],
        model_reference: ModelReference,
        *,
        evidence_index: IdentityEvidenceIndex | None = None,
        cluster_index: ClusterEvidenceIndex | None = None,
        strata: dict[int, "InferenceBundle"] | None = None,
        posthoc_head: Any | None = None,
    ):
        self.model = model
        self.config = config
        self.model_reference = model_reference
        self.evidence_index = evidence_index
        self.cluster_index = cluster_index
        self.strata = dict(strata or {})
        self.posthoc_head = posthoc_head
        self._classification_executor = (
            ClassificationExecutor(model, tuple(config["data"]["input_shape"]))
            if model_reference.task in {"classification", "clustering"}
            and model is not None
            else None
        )
        self._embedding_executor = (
            EmbeddingExecutor(model, tuple(config["data"]["input_shape"]))
            if model_reference.task == "embedding"
            else None
        )
        self.execution_diagnostics = (
            self._classification_executor.execution_diagnostics
            if self._classification_executor is not None
            else self._embedding_executor.execution_diagnostics
            if self._embedding_executor is not None
            else execution_device_diagnostics()
        )
        self.runtime_diagnostics: dict[str, Any] = {
            "execution": self.execution_diagnostics,
        }

    @classmethod
    def load(cls, run_dir: str | Path) -> "InferenceBundle":
        run_dir = Path(run_dir).expanduser().resolve()
        config = read_run_config(run_dir)
        manifest = read_run_manifest(run_dir)
        reference = ModelReference(
            artifact_id=manifest["artifact_id"],
            artifact_fingerprint=manifest.get("fingerprint_sha256"),
            run_id=manifest["run_id"],
            task=config["run"]["task"],
            architecture=config["run"]["model"],
        )
        stratification_path = run_dir / "model" / "stratification_manifest.json"
        if stratification_path.exists():
            if reference.task != "classification":
                raise ValueError("Only classification bundles can contain stratified models")
            payload = read_stratification_manifest(run_dir)
            assert payload is not None
            children = payload.get("children", [])
            if not isinstance(children, list) or not children:
                raise ValueError("Stratification manifest has no child models")
            child_bundles: dict[int, InferenceBundle] = {}
            shared_model = (
                load_model_for_run(run_dir, config)
                if payload.get("weight_sharing") == "shared"
                else None
            )
            for entry in children:
                dimension = int(entry["dimension"])
                relative_child_path = Path(str(entry.get("path", f"strata/{dimension}")))
                if relative_child_path.is_absolute() or ".." in relative_child_path.parts:
                    raise ValueError(f"Unsafe stratification child path {relative_child_path}")
                child_path = run_dir / "model" / relative_child_path
                if dimension in child_bundles or (
                    shared_model is None and not child_path.is_dir()
                ):
                    raise ValueError(f"Invalid stratification child {dimension}: {child_path}")
                child_config = _stratified_child_config(config, entry, dimension)
                child_model = shared_model or load_model_from_dir(
                    child_path, child_config
                )
                evidence_path = child_path / "classification_evidence"
                if not evidence_path.exists():
                    evidence_path = child_path / "classification_evidence.npz"
                child_bundles[dimension] = cls(
                    child_model, child_config, reference,
                    evidence_index=IdentityEvidenceIndex.load(evidence_path) if evidence_path.exists() else None,
                )
            return cls(None, config, reference, strata=child_bundles)
        model = load_model_for_run(run_dir, config)
        evidence_path = run_dir / "model" / "classification_evidence"
        if not evidence_path.exists():
            evidence_path = run_dir / "model" / "classification_evidence.npz"
        evidence = (
            IdentityEvidenceIndex.load(evidence_path)
            if evidence_path.exists()
            else None
        )
        cluster_path = run_dir / "model" / "clustering_evidence"
        cluster_index = (
            ClusterEvidenceIndex.load(cluster_path)
            if cluster_path.exists()
            else None
        )
        return cls(
            model,
            config,
            reference,
            evidence_index=evidence,
            cluster_index=cluster_index,
            posthoc_head=load_posthoc_head(run_dir) if reference.task == "classification" else None,
        )

    def predict(
        self,
        item: InferenceItem,
        *,
        result_set_id: str | None = None,
        sequence_number: int | None = None,
    ) -> InferenceResult:
        if self.strata:
            return self._predict_stratified(item, result_set_id=result_set_id, sequence_number=sequence_number)
        resolved_result_set_id = result_set_id or new_uuid()
        started = time.perf_counter()
        received_at = utc_now()
        try:
            output = (
                self._predict_classification(item)
                if self.model_reference.task in {"classification", "clustering"}
                else self._predict_embedding(item)
                if self.model_reference.task == "embedding"
                else self._predict_segmentation(item)
            )
            status = "ok"
            error = None
        except (TypeError, ValueError, KeyError) as exc:
            output = None
            status = "rejected"
            error = {"type": type(exc).__name__, "message": str(exc)}
        except Exception as exc:  # inference streams must return correlated failures
            output = None
            status = "failed"
            error = {"type": type(exc).__name__, "message": str(exc)}
        return InferenceResult(
            request_id=item.request_id,
            item_id=item.item_id,
            source=item.source,
            model=self.model_reference,
            output=output,
            input_sha256=item.input_sha256,
            result_set_id=resolved_result_set_id,
            sequence_number=sequence_number,
            status=status,
            received_at=received_at,
            completed_at=utc_now(),
            duration_ms=(time.perf_counter() - started) * 1000.0,
            error=error,
        )

    def predict_batch(
        self,
        items: Iterable[InferenceItem],
        *,
        source_dataset: dict[str, Any] | None = None,
    ) -> InferenceResultSet:
        """Predict a caller-supplied batch with one classifier forward pass.

        Inputs are independently prepared and outputs remain correlated to the
        original request/item IDs.  Segmentation remains item-oriented because
        each ROI can expand into a variable number of tiles; its batching is a
        separate tile scheduler concern.
        """
        if self.can_split_classification_batch:
            return self.forward_classification_batch(items, source_dataset=source_dataset)()
        if self.strata:
            return self._predict_stratified_batch(list(items), source_dataset=source_dataset)
        result_set = InferenceResultSet(
            model=self.model_reference,
            source_dataset=source_dataset,
            execution=self.execution_diagnostics,
        )
        if self.model_reference.task == "embedding":
            self._predict_embedding_batch(list(items), result_set)
        else:
            for index, item in enumerate(items):
                result_set.append(
                    self.predict(
                        item,
                        result_set_id=result_set.result_set_id,
                        sequence_number=index,
                    )
                )
        return result_set.complete()

    @property
    def can_split_classification_batch(self) -> bool:
        return not self.strata and self.model_reference.task in {"classification", "clustering"}

    def forward_classification_batch(
        self,
        items: Iterable[InferenceItem],
        *,
        source_dataset: dict[str, Any] | None = None,
    ) -> Callable[[], InferenceResultSet]:
        """Run the model and return a CPU-only completion for its NumPy outputs."""
        return self.prepare_classification_batch(items, source_dataset=source_dataset)()

    def prepare_classification_batch(
        self,
        items: Iterable[InferenceItem],
        *,
        source_dataset: dict[str, Any] | None = None,
    ) -> Callable[[], Callable[[], InferenceResultSet]]:
        """Prepare a classification batch on the CPU and return its GPU operation."""
        result_set = InferenceResultSet(
            model=self.model_reference,
            source_dataset=source_dataset,
            execution=self.execution_diagnostics,
        )
        materialized_items = list(items)
        results: list[InferenceResult | None] = [None] * len(materialized_items)
        prepared: list[np.ndarray] = []
        prepared_indices: list[int] = []
        started: dict[int, tuple[float, str]] = {}
        prepare_started = time.perf_counter()
        for index, item in enumerate(materialized_items):
            started[index] = (time.perf_counter(), utc_now())
            try:
                prepared.append(self._prepare_classification(item))
                prepared_indices.append(index)
            except Exception as exc:
                results[index] = self._error_result(
                    item,
                    exc,
                    result_set_id=result_set.result_set_id,
                    sequence_number=index,
                    started=started[index],
                )
        stacked_inputs = None
        stack_error = None
        if prepared:
            try:
                stacked_inputs = self._stack_classification_inputs(prepared)
            except Exception as exc:
                stack_error = exc
        del prepared
        phase_timings_ms = {
            "prepare": (time.perf_counter() - prepare_started) * 1000.0,
            "model": 0.0,
            "evidence": 0.0,
        }
        def forward() -> Callable[[], InferenceResultSet]:
            values = None
            forward_error = stack_error
            if stacked_inputs is not None:
                model_started = time.perf_counter()
                try:
                    values = self._classification_executor.predict(stacked_inputs)
                except Exception as exc:
                    forward_error = exc
                finally:
                    phase_timings_ms["model"] = (time.perf_counter() - model_started) * 1000.0

            def finish() -> InferenceResultSet:
                identity_evidence_diagnostics: dict[str, Any] | None = None
                try:
                    if forward_error is not None:
                        raise forward_error
                    if values is not None:
                        evidence_started = time.perf_counter()
                        cluster_packets = None
                        identity_packets = None
                        try:
                            if values["features"] is not None:
                                embeddings = np.asarray(values["features"], dtype="float32")
                                query_uuids = [
                                    materialized_items[item_index].source.resource_id
                                    if materialized_items[item_index].source is not None
                                    else None
                                    for item_index in prepared_indices
                                ]
                                if (
                                    self.model_reference.task == "classification"
                                    and self.evidence_index is not None
                                ):
                                    identity_evidence_diagnostics = {}
                                    identity_packets = self.evidence_index.packet_batch(
                                        embeddings,
                                        np.asarray(values["probabilities"]),
                                        query_uuids=query_uuids,
                                        k=int(self.config.get("evidence", {}).get("knn_k", 5)),
                                        diagnostics=identity_evidence_diagnostics,
                                    )
                                if self.cluster_index is not None:
                                    cluster_packets = self.cluster_index.packet_many(
                                        embeddings,
                                        query_uuids=query_uuids,
                                        top_k=int(
                                            self.config.get("clustering", {}).get("top_k", 5)
                                        ),
                                    )
                        finally:
                            phase_timings_ms["evidence"] = (
                                time.perf_counter() - evidence_started
                            ) * 1000.0
                        for batch_index, item_index in enumerate(prepared_indices):
                            item = materialized_items[item_index]
                            results[item_index] = self._success_result(
                                item,
                                self._classification_output_from_values(
                                    item,
                                    values,
                                    batch_index,
                                    evidence_packet=(
                                        identity_packets[batch_index]
                                        if identity_packets is not None
                                        else None
                                    ),
                                    cluster_packet=(
                                        cluster_packets[batch_index]
                                        if cluster_packets is not None
                                        else None
                                    ),
                                ),
                                result_set_id=result_set.result_set_id,
                                sequence_number=item_index,
                                started=started[item_index],
                            )
                except Exception as exc:
                    for item_index in prepared_indices:
                        results[item_index] = self._error_result(
                            materialized_items[item_index],
                            exc,
                            result_set_id=result_set.result_set_id,
                            sequence_number=item_index,
                            started=started[item_index],
                        )
                for result in results:
                    assert result is not None
                    result_set.append(result)
                result_set.parameters["batch_diagnostics"] = {
                    "item_count": len(materialized_items),
                    "prepared_item_count": len(prepared_indices),
                    "phase_timings_ms": phase_timings_ms,
                }
                if identity_evidence_diagnostics is not None:
                    result_set.parameters["batch_diagnostics"].update(
                        identity_evidence_diagnostics
                    )
                return result_set.complete()


            return finish

        return forward

    def predict_stream(
        self, items: Iterable[InferenceItem]
    ) -> Iterator[InferenceResult]:
        result_set = InferenceResultSet(model=self.model_reference)
        for index, item in enumerate(items):
            yield self.predict(
                item,
                result_set_id=result_set.result_set_id,
                sequence_number=index,
            )

    async def predict_stream_async(
        self, items: AsyncIterable[InferenceItem]
    ) -> AsyncIterator[InferenceResult]:
        result_set = InferenceResultSet(model=self.model_reference)
        index = 0
        async for item in items:
            yield self.predict(
                item,
                result_set_id=result_set.result_set_id,
                sequence_number=index,
            )
            index += 1

    def _stratum_for_item(self, item: InferenceItem) -> int:
        dimension = stratum_for_array(item.inputs["image"].values, self.config)
        if dimension not in self.strata:
            raise ValueError(
                f"No loaded child model for canonical resolution stratum {dimension}"
            )
        return dimension

    @staticmethod
    def _annotate_stratum(result: InferenceResult, dimension: int) -> InferenceResult:
        if result.output is not None:
            result.output["stratum_dimension"] = dimension
            result.output["routing_mode"] = "canonical"
        return result

    def _predict_stratified(
        self,
        item: InferenceItem,
        *,
        result_set_id: str | None,
        sequence_number: int | None,
    ) -> InferenceResult:
        started = time.perf_counter()
        received_at = utc_now()
        resolved_result_set_id = result_set_id or new_uuid()
        try:
            dimension = self._stratum_for_item(item)
            child = self.strata[dimension]
            result = child.predict(
                item, result_set_id=resolved_result_set_id, sequence_number=sequence_number
            )
            result.model = self.model_reference
            return self._annotate_stratum(result, dimension)
        except (TypeError, ValueError, KeyError) as exc:
            return InferenceResult(
                request_id=item.request_id, item_id=item.item_id, source=item.source,
                model=self.model_reference, output=None, input_sha256=item.input_sha256,
                result_set_id=resolved_result_set_id, sequence_number=sequence_number,
                status="rejected", received_at=received_at, completed_at=utc_now(),
                duration_ms=(time.perf_counter() - started) * 1000.0,
                error={"type": type(exc).__name__, "message": str(exc)},
            )

    def _predict_stratified_batch(
        self,
        items: list[InferenceItem],
        *,
        source_dataset: dict[str, Any] | None,
    ) -> InferenceResultSet:
        result_set = InferenceResultSet(
            model=self.model_reference, source_dataset=source_dataset,
            execution={"stratified": True, "strata": sorted(self.strata)},
        )
        results: list[InferenceResult | None] = [None] * len(items)
        grouped: dict[int, list[tuple[int, InferenceItem]]] = {}
        for index, item in enumerate(items):
            try:
                grouped.setdefault(self._stratum_for_item(item), []).append((index, item))
            except (TypeError, ValueError, KeyError) as exc:
                now = utc_now()
                results[index] = InferenceResult(
                    request_id=item.request_id, item_id=item.item_id, source=item.source,
                    model=self.model_reference, output=None, input_sha256=item.input_sha256,
                    result_set_id=result_set.result_set_id, sequence_number=index,
                    status="rejected", received_at=now, completed_at=now,
                    duration_ms=0.0, error={"type": type(exc).__name__, "message": str(exc)},
                )
        for dimension, rows in grouped.items():
            child_results = self.strata[dimension].predict_batch([item for _, item in rows])
            for (index, _), result in zip(rows, child_results.results, strict=True):
                result.result_set_id = result_set.result_set_id
                result.sequence_number = index
                result.model = self.model_reference
                results[index] = self._annotate_stratum(result, dimension)
        for result in results:
            assert result is not None
            result_set.append(result)
        return result_set.complete()

    def _predict_classification(self, item: InferenceItem) -> dict[str, Any]:
        prepared = self._prepare_classification(item)
        values = self._classification_executor.predict(
            self._stack_classification_inputs([prepared])
        )
        return self._classification_output_from_values(item, values, 0)

    def _predict_embedding(self, item: InferenceItem) -> dict[str, Any]:
        prepared = self._prepare_classification(item)
        values = self._embedding_executor.predict(prepared[None, ...])[0]
        return {
            "type": "embedding",
            "embedding": ArrayPayload(np.asarray(values, dtype="float32")),
            "embedding_normalized": bool(
                self.config.get("model", {}).get("normalize_embeddings", True)
            ),
        }

    def _predict_embedding_batch(
        self, items: list[InferenceItem], result_set: InferenceResultSet
    ) -> None:
        """Prepare and execute representation requests in one model call."""
        results: list[InferenceResult | None] = [None] * len(items)
        prepared: list[np.ndarray] = []
        indices: list[int] = []
        started: dict[int, tuple[float, str]] = {}
        for index, item in enumerate(items):
            started[index] = (time.perf_counter(), utc_now())
            try:
                prepared.append(self._prepare_classification(item))
                indices.append(index)
            except Exception as exc:
                results[index] = self._error_result(
                    item,
                    exc,
                    result_set_id=result_set.result_set_id,
                    sequence_number=index,
                    started=started[index],
                )
        if prepared:
            try:
                values = self._embedding_executor.predict(np.stack(prepared, axis=0))
                for batch_index, item_index in enumerate(indices):
                    item = items[item_index]
                    output = {
                        "type": "embedding",
                        "embedding": ArrayPayload(
                            np.asarray(values[batch_index], dtype="float32")
                        ),
                        "embedding_normalized": bool(
                            self.config.get("model", {}).get(
                                "normalize_embeddings", True
                            )
                        ),
                    }
                    results[item_index] = self._success_result(
                        item,
                        output,
                        result_set_id=result_set.result_set_id,
                        sequence_number=item_index,
                        started=started[item_index],
                    )
            except Exception as exc:
                for item_index in indices:
                    results[item_index] = self._error_result(
                        items[item_index],
                        exc,
                        result_set_id=result_set.result_set_id,
                        sequence_number=item_index,
                        started=started[item_index],
                    )
        for result in results:
            if result is not None:
                result_set.append(result)

    def warm_for_serving(self, batch_sizes: tuple[int, ...] = (1,)) -> dict[str, Any]:
        """Compile and exercise the resident callable without retaining input data."""
        if self.strata:
            reports = {
                str(dimension): child.warm_for_serving(batch_sizes)
                for dimension, child in sorted(self.strata.items())
            }
            self.runtime_diagnostics = {
                "runtime": "stratified_classification",
                "strata": reports,
                "execution": self.execution_diagnostics,
            }
            return self.runtime_diagnostics
        if self.model_reference.task == "embedding" and self._embedding_executor is not None:
            executor = self._embedding_executor
        elif self.model_reference.task in {"classification", "clustering"} and self._classification_executor is not None:
            executor = self._classification_executor
        else:
            self.runtime_diagnostics = {
                "runtime": "segmentation",
                "execution": self.execution_diagnostics,
                "warmup": [],
            }
            return self.runtime_diagnostics
        if self.evidence_index is not None:
            self.evidence_index.warm_search()
        warmup: list[dict[str, Any]] = []
        for requested_size in dict.fromkeys(max(1, int(value)) for value in batch_sizes):
            candidate = requested_size
            while True:
                try:
                    warmup.append(executor.warm(candidate))
                    break
                except Exception as exc:
                    try:
                        import tensorflow as tf
                        is_oom = isinstance(exc, tf.errors.ResourceExhaustedError)
                    except ImportError:  # pragma: no cover
                        is_oom = False
                    if not is_oom or candidate <= 1:
                        raise
                    candidate = max(1, candidate // 2)
        self.runtime_diagnostics = {
            "runtime": executor.runtime,
            "execution": self.execution_diagnostics,
            "warmup": warmup,
            "resolved_max_batch_size": warmup[-1]["batch_size"] if warmup else 1,
        }
        return self.runtime_diagnostics

    def _prepare_classification(self, item: InferenceItem) -> np.ndarray:
        raw = item.inputs["image"].values
        capabilities = classification_input_capabilities(self.config)
        missing = set(capabilities["required_inputs"]) - item.inputs.keys()
        unexpected = item.inputs.keys() - set(capabilities["required_inputs"] + capabilities["optional_inputs"])
        if missing:
            raise ValueError(f"Artifact requires input(s): {', '.join(sorted(missing))}")
        if unexpected:
            raise ValueError(f"Artifact does not accept input(s): {', '.join(sorted(unexpected))}")
        overrides = item.metadata.get("feature_values", {})
        undeclared = overrides.keys() - {spec["name"] for spec in capabilities["auxiliary_inputs"]}
        if undeclared:
            raise ValueError(f"Artifact does not declare feature(s): {', '.join(sorted(undeclared))}")
        promotion = self.config.get("promotion", {})
        embedded_preprocessing = bool(
            promotion.get("preprocessing", {}).get("embedded", False)
        )
        if embedded_preprocessing:
            # The promoted Keras model owns resize/channel/intensity handling.
            # Do not silently apply the dataset pipeline a second time.
            prepared = np.asarray(raw)
            if prepared.ndim == 2:
                prepared = prepared[..., None]
        else:
            prepared = prepare_classification_input(
                raw, self.config["data"]["input_shape"], self.config,
                refined_mask=item.inputs["refined_mask"].values if "refined_mask" in item.inputs else None,
                gradient=item.inputs["gradient"].values if "gradient" in item.inputs else None,
            )
        image = np.asarray(prepared)
        stratification = self.config.get("classification", {}).get("stratification", {})
        conditioning = stratification.get("conditioning", {}) if isinstance(stratification, dict) else {}
        needs_stratum = bool(stratification.get("enabled", False) and conditioning.get("enabled", False))
        if needs_stratum and stratification.get("_active_dimension") is None:
            raise ValueError("Conditioned stratified inference requires an active stratum dimension")
        if auxiliary_features_enabled(self.config) or needs_stratum:
            values = {
                "image": image,
            }
            if auxiliary_features_enabled(self.config):
                values["metadata"] = auxiliary_feature_vector(
                    self.config, item.metadata, np.asarray(raw).shape
                )
            if needs_stratum:
                values["stratum_dimension"] = np.asarray(
                    [int(stratification["_active_dimension"])], dtype="int32"
                )
            return values
        return image

    @staticmethod
    def _stack_classification_inputs(prepared: list[Any]) -> Any:
        if not prepared:
            raise ValueError("Cannot stack an empty classification batch")
        if isinstance(prepared[0], dict):
            return {key: np.stack([value[key] for value in prepared], axis=0) for key in prepared[0]}
        return np.stack(prepared, axis=0)

    def _classification_output_from_values(
        self,
        item: InferenceItem,
        values: dict[str, Any],
        batch_index: int,
        evidence_packet: dict[str, Any] | None = None,
        cluster_packet: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        logits = np.asarray(values["logits"][batch_index], dtype="float32")
        probabilities = np.asarray(
            values["probabilities"][batch_index], dtype="float32"
        )
        features = values["features"]
        embedding = (
            np.asarray(features[batch_index], dtype="float32")
            if features is not None
            else None
        )
        if self.model_reference.task == "clustering":
            if embedding is None:
                raise ValueError("Clustering model does not expose an embedding")
            if self.cluster_index is None:
                raise ValueError("Clustering model is missing its clustering evidence index")
            return {
                "type": "clustering",
                "embedding": ArrayPayload(embedding),
                "embedding_normalized": bool(
                    self.config.get("model", {}).get("normalize_embeddings", True)
                ),
                "evidence": cluster_packet or self.cluster_index.packet(
                    embedding,
                    query_uuid=(item.source.resource_id if item.source is not None else None),
                    top_k=int(self.config.get("clustering", {}).get("top_k", 5)),
                ),
            }
        class_index = int(np.argmax(probabilities))
        labels = _labels(self.config)
        label = labels.get(class_index, {})
        output: dict[str, Any] = {
            "type": "classification",
            "decision": {
                "class_index": class_index,
                "label_id": label.get("label_id"),
                "label_name": label.get("name"),
                "concept_id": label.get("concept_id"),
                "concept_node_id": label.get("concept_node_id"),
                "concept_relationship": label.get("concept_relationship"),
                "abstained": False,
            },
            "logits": [float(value) for value in logits],
            "logits_source": values["logits_source"],
            "probabilities": [
                {
                    "class_index": index,
                    "label_id": labels.get(index, {}).get("label_id"),
                    "label_name": labels.get(index, {}).get("name"),
                    "concept_id": labels.get(index, {}).get("concept_id"),
                    "concept_node_id": labels.get(index, {}).get("concept_node_id"),
                    "concept_relationship": labels.get(index, {}).get("concept_relationship"),
                    "probability": float(probability),
                }
                for index, probability in enumerate(probabilities)
            ],
        }
        if embedding is not None:
            output["embedding"] = ArrayPayload(embedding)
            output["embedding_normalized"] = bool(
                self.config.get("model", {}).get("normalize_embeddings", True)
            )
            if self.evidence_index is not None:
                output["evidence"] = (
                    evidence_packet
                    if evidence_packet is not None
                    else self.evidence_index.packet(
                        embedding,
                        probabilities,
                        query_uuid=(
                            item.source.resource_id if item.source is not None else None
                        ),
                        k=int(self.config.get("evidence", {}).get("knn_k", 5)),
                    )
                )
            if self.cluster_index is not None:
                output["clustering_evidence"] = cluster_packet or self.cluster_index.packet(
                    embedding,
                    query_uuid=(item.source.resource_id if item.source is not None else None),
                    top_k=int(self.config.get("clustering", {}).get("top_k", 5)),
                )
        if self.posthoc_head is not None:
            fused = values.get("fused_embedding")
            if fused is None:
                raise ValueError("Post-hoc head requires the fused embedding output")
            output["posthoc"] = posthoc_output(
                self.posthoc_head, np.asarray(fused[batch_index])
            )
        return output

    def _success_result(
        self,
        item: InferenceItem,
        output: dict[str, Any],
        *,
        result_set_id: str,
        sequence_number: int,
        started: tuple[float, str],
    ) -> InferenceResult:
        return InferenceResult(
            request_id=item.request_id,
            item_id=item.item_id,
            source=item.source,
            model=self.model_reference,
            output=output,
            input_sha256=item.input_sha256,
            result_set_id=result_set_id,
            sequence_number=sequence_number,
            status="ok",
            received_at=started[1],
            completed_at=utc_now(),
            duration_ms=(time.perf_counter() - started[0]) * 1000.0,
        )

    def _error_result(
        self,
        item: InferenceItem,
        exc: Exception,
        *,
        result_set_id: str,
        sequence_number: int,
        started: tuple[float, str],
    ) -> InferenceResult:
        status = "rejected" if isinstance(exc, (TypeError, ValueError, KeyError)) else "failed"
        return InferenceResult(
            request_id=item.request_id,
            item_id=item.item_id,
            source=item.source,
            model=self.model_reference,
            output=None,
            input_sha256=item.input_sha256,
            result_set_id=result_set_id,
            sequence_number=sequence_number,
            status=status,
            received_at=started[1],
            completed_at=utc_now(),
            duration_ms=(time.perf_counter() - started[0]) * 1000.0,
            error={"type": type(exc).__name__, "message": str(exc)},
        )

    def _predict_segmentation(self, item: InferenceItem) -> dict[str, Any]:
        raw = np.asarray(item.inputs["image"].values)
        candidate_payload = item.inputs.get("candidate_mask")
        if candidate_payload is not None:
            candidate = np.asarray(candidate_payload.values)
            if candidate.ndim == 3 and candidate.shape[-1] == 1:
                candidate = candidate[..., 0]
            if raw.shape[:2] != candidate.shape[:2]:
                raise ValueError("image and candidate_mask spatial shapes must match")
            raw = np.stack([raw.squeeze(), candidate], axis=-1)
        tile_h, tile_w = (
            int(value) for value in self.config["data"]["input_shape"][:2]
        )
        tiling = self.config.get("tiling", {})
        should_tile = bool(tiling.get("enabled", False)) and (
            raw.shape[0] > tile_h
            or raw.shape[1] > tile_w
            or not bool(tiling.get("tile_large_rois_only", True))
        )
        if should_tile:
            plans = plan_tiles(
                raw.shape[:2],
                (tile_h, tile_w),
                float(tiling.get("overlap_fraction", 0.5)),
            )
            prepared = np.stack(
                [
                    _prepare_segmentation_tile(
                        extract_tile(raw, plan), self.config
                    )
                    for plan in plans
                ]
            )
        else:
            plans = None
            prepared = _prepare_segmentation_tile(raw, self.config)[None, ...]
        values = _segmentation_outputs(
            self.model,
            prepared,
            self.config.get("model", {}).get("final_activation", "sigmoid"),
        )
        logits = list(np.asarray(values["logits"]))
        probabilities = list(np.asarray(values["probabilities"]))
        if plans is not None:
            blend = tiling.get("blend_mode", "hann")
            logits_value = reassemble_tiles(logits, plans, blend_mode=blend)
            probability = reassemble_tiles(probabilities, plans, blend_mode=blend)
        else:
            logits_value = logits[0]
            probability = probabilities[0]
        threshold = float(
            self.config.get("evaluation", {}).get(
                "segmentation_threshold", 0.5
            )
        )
        binary = probability >= threshold
        target_mode = segmentation_target_mode(self.config)
        output: dict[str, Any] = {
            "type": "mask_refinement",
            "target_mode": target_mode,
            "threshold": {
                "value": threshold,
                "source": "artifact_validation_optimization",
            },
            "logits": ArrayPayload(np.asarray(logits_value, dtype="float32")),
            "logits_source": values["logits_source"],
            "probability_map": ArrayPayload(
                np.asarray(probability, dtype="float32")
            ),
            "mask": ArrayPayload(binary.astype("uint8")),
            "transform": {
                "original_shape": list(item.inputs["image"].values.shape[:2]),
                "tile_shape": [tile_h, tile_w],
                "tile_count": len(plans) if plans is not None else 1,
                "tile_overlap": (
                    float(tiling.get("overlap_fraction", 0.5))
                    if plans is not None
                    else 0.0
                ),
                "reassembly": (
                    tiling.get("blend_mode", "hann")
                    if plans is not None
                    else "none"
                ),
            },
        }
        if target_mode == CANDIDATE_DELTA:
            if candidate_payload is None:
                if raw.ndim != 3 or raw.shape[-1] < 2:
                    raise ValueError(
                        "candidate_delta inference requires candidate_mask"
                    )
                candidate = raw[..., 1]
            # The model emits [H, W, 1] while the candidate is [H, W].
            # Reconstruct in matching spatial dimensions; broadcasting the
            # unsqueezed channel can create [H, W, W] or fail for rectangular
            # ROIs. Preserve raw model outputs in their existing shape above.
            delta_probability = np.asarray(probability)
            delta_mask = np.asarray(binary)
            if delta_probability.ndim == 3 and delta_probability.shape[-1] == 1:
                delta_probability = delta_probability[..., 0]
            if delta_mask.ndim == 3 and delta_mask.shape[-1] == 1:
                delta_mask = delta_mask[..., 0]
            output["reconstructed_probability_map"] = ArrayPayload(
                reconstruct_validated_probability(candidate, delta_probability)
            )
            output["reconstructed_mask"] = ArrayPayload(
                reconstruct_validated_mask(candidate, delta_mask).astype("uint8")
            )
        return output
