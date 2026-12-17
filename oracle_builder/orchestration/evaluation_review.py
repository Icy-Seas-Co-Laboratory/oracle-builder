"""Read sealed classification evaluation rows and package them for ROI review."""

from __future__ import annotations

import csv
import heapq
import json
import math
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from oracle_data_contracts.datasets.subset import subset_classification_dataset
from oracle_data_contracts.datasets.workspace import (
    add_annotation_label,
    add_model_evidence,
    complete_inference_run,
    create_inference_run,
)


@dataclass(frozen=True)
class EvaluationRoi:
    item_id: str
    true_class: int
    predicted_class: int
    confidence: float | None
    split: str | None


def classification_hierarchy(path: Path) -> list[dict[str, Any]]:
    """Read exact taxonomy paths, falling back to explicit class-label parents."""
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
        available = {
            name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if "classification_labels" not in available:
            return []
        labels = {
            label_id: (class_index, name, parent_id)
            for label_id, class_index, name, parent_id in db.execute(
                "SELECT label_id, class_index, name, parent_label_id FROM classification_labels"
            )
        }
        concepts: dict[str, tuple[str, str | None]] = {}
        mappings: dict[str, str] = {}
        if {"taxonomy_concepts", "classification_label_concepts"} <= available:
            concepts = {
                concept_id: (name, parent_id)
                for concept_id, name, parent_id in db.execute(
                    "SELECT concept_id, name, parent_concept_id FROM taxonomy_concepts"
                )
            }
            mappings = dict(db.execute(
                "SELECT label_id, concept_id FROM classification_label_concepts WHERE relationship='exact'"
            ))

    def ancestors(node_id: str, nodes: dict[str, tuple[str, str | None]]) -> list[str]:
        path: list[str] = []
        seen: set[str] = set()
        current: str | None = node_id
        while current is not None:
            if current in seen or current not in nodes:
                return []
            seen.add(current)
            name, current = nodes[current]
            path.append(name)
        return path[::-1]

    class_nodes = {label_id: (name, parent_id) for label_id, (_, name, parent_id) in labels.items()}
    class_parents = {parent_id for _, parent_id in class_nodes.values() if parent_id is not None}
    hierarchy = []
    for label_id, (index, name, _) in sorted(labels.items(), key=lambda entry: entry[1][0]):
        lineage = ancestors(mappings[label_id], concepts) if label_id in mappings else []
        if lineage:
            hierarchy.append({"class_index": index, "name": name, "path": lineage})
            continue
        lineage = ancestors(label_id, class_nodes)
        if len(lineage) > 1 or (lineage and label_id in class_parents):
            hierarchy.append({"class_index": index, "name": name, "path": lineage})
    return hierarchy


def _csv_rois(path: Path, split: str | None = None) -> Iterator[EvaluationRoi]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not {"y_true", "y_pred"}.issubset(reader.fieldnames or ()):
            raise ValueError("Classification ROI results are unavailable for this artifact.")
        for row in reader:
            item_id = row.get("uuid") or row.get("item_id") or row.get("sample_id")
            if not item_id:
                raise ValueError("Evaluation evidence is missing an ROI identifier.")
            confidence = float(row["confidence"]) if row.get("confidence") else None
            if confidence is not None and (not math.isfinite(confidence) or not 0 <= confidence <= 1):
                raise ValueError("Evaluation evidence contains an invalid confidence.")
            row_split = row.get("split") or split
            if split is not None and row_split != split:
                raise ValueError("The saved ROI split disagrees with its evaluation evidence.")
            yield EvaluationRoi(
                item_id, int(row["y_true"]), int(row["y_pred"]), confidence,
                row_split,
            )


def _recorded_split(artifact: dict[str, Any]) -> str | None:
    return (artifact.get("protocol") or {}).get("split")


def _validation_csv(root: Path) -> Path:
    return root / "evaluation" / "validation_sample_metrics.csv"


def _predictions_db(root: Path) -> Path:
    return root / "predictions" / "predictions.sqlite"


def _prediction_set(db: sqlite3.Connection, artifact: dict[str, Any]) -> str | None:
    fingerprint = artifact.get("dataset_fingerprint_sha256")
    if not fingerprint or artifact.get("evaluation_head") != "neural":
        return None
    protocol = artifact.get("protocol") or {}
    if protocol.get("decision_rule") != "argmax":
        return None
    sets = db.execute(
        """SELECT prediction_set FROM prediction_sets
           WHERE dataset_fingerprint_sha256=? AND (artifact_id=? OR artifact_id IS NULL)""",
        (fingerprint, artifact["artifact_id"]),
    ).fetchall()
    return str(sets[0][0]) if len(sets) == 1 else None


def _prediction_rois(root: Path, artifact: dict[str, Any]) -> Iterator[EvaluationRoi]:
    path = _predictions_db(root)
    if not path.is_file():
        raise FileNotFoundError(path)
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
        prediction_set = _prediction_set(db, artifact)
        if prediction_set is None:
            raise ValueError("No saved validation predictions match this model and dataset.")
        for item, actual, predicted, confidence in db.execute(
            """SELECT uuid, y_true_blob, y_pred_blob,
                      json_extract(y_prob_json, '$[' || CAST(y_pred_blob AS INTEGER) || ']')
               FROM predictions WHERE prediction_set=? AND split='validation'
                 AND y_true_encoding='int' AND y_pred_encoding='int' ORDER BY uuid""",
            (prediction_set,),
        ):
            if confidence is not None and (not math.isfinite(confidence) or not 0 <= confidence <= 1):
                raise ValueError("A saved validation prediction contains an invalid confidence.")
            yield EvaluationRoi(str(item), int(actual), int(predicted), confidence, "validation")


def available_evaluation_splits(root: Path, artifact: dict[str, Any]) -> list[str]:
    recorded = _recorded_split(artifact)
    options = ["test"] if recorded == "test" else []
    validation = recorded == "validation" or _validation_csv(root).is_file()
    if not validation and _predictions_db(root).is_file():
        try:
            with closing(_prediction_rois(root, artifact)) as rows:
                validation = next(rows, None) is not None
        except (OSError, sqlite3.Error, ValueError):
            pass
    if validation:
        options.append("validation")
        if recorded == "test" and (root / "evaluation" / "sample_metrics.csv").is_file():
            options.append("combined")
    return options


def evaluation_rois(
    root: Path, *, artifact: dict[str, Any] | None = None, split: str | None = None,
) -> Iterator[EvaluationRoi]:
    recorded = _recorded_split(artifact or {})
    standard = root / "evaluation" / "sample_metrics.csv"
    if split is None or split == recorded:
        yield from _csv_rois(standard, recorded)
        return
    if split not in {"validation", "combined"} or artifact is None:
        raise ValueError("This split is unavailable for the recorded evaluation.")

    seen: set[str] = set()
    if split == "combined":
        if recorded != "test":
            raise ValueError("A combined matrix requires a recorded held-out test split.")
        for roi in _csv_rois(standard, "test"):
            seen.add(roi.item_id)
            yield roi
    validation_file = _validation_csv(root)
    validation = (
        _csv_rois(validation_file, "validation") if validation_file.is_file()
        else _prediction_rois(root, artifact)
    )
    validation_count = 0
    for roi in validation:
        if roi.item_id in seen:
            raise ValueError("Validation and test results contain overlapping ROIs.")
        validation_count += 1
        yield roi
    if validation_count == 0:
        raise ValueError("No labeled validation predictions were recorded.")


def evaluation_matrix(
    root: Path, artifact: dict[str, Any], archived: dict[str, Any], split: str,
) -> dict[str, Any]:
    if split == _recorded_split(artifact):
        return archived
    indices = {label: index for index, label in enumerate(archived["labels"])}
    matrix = [[0] * len(indices) for _ in indices]
    test = [[0] * len(indices) for _ in indices] if split == "combined" else None
    for roi in evaluation_rois(root, artifact=artifact, split=split):
        try:
            row, column = indices[roi.true_class], indices[roi.predicted_class]
        except KeyError as exc:
            raise ValueError("A saved prediction has a class outside the sealed class map.") from exc
        matrix[row][column] += 1
        if test is not None and roi.split == "test":
            test[row][column] += 1
    if test is not None and test != archived["matrix"]:
        raise ValueError("The saved test ROI counts do not match the sealed test matrix.")
    return {**archived, "matrix": matrix}


def evaluation_roi_page(
    root: Path, *, true_class: int | None, predicted_class: int | None,
    mistakes_only: bool, offset: int, limit: int,
    true_classes: list[int] | None = None, predicted_classes: list[int] | None = None,
    artifact: dict[str, Any] | None = None, split: str | None = None,
    sort: str | None = None, descending: bool = False,
) -> dict[str, Any]:
    actual_group = set(true_classes or ())
    predicted_group = set(predicted_classes or ())
    total = 0

    def matches() -> Iterator[EvaluationRoi]:
        nonlocal total
        for roi in evaluation_rois(root, artifact=artifact, split=split):
            if true_class is not None and roi.true_class != true_class:
                continue
            if predicted_class is not None and roi.predicted_class != predicted_class:
                continue
            if actual_group and roi.true_class not in actual_group:
                continue
            if predicted_group and roi.predicted_class not in predicted_group:
                continue
            if mistakes_only and roi.true_class == roi.predicted_class:
                continue
            total += 1
            yield roi

    if sort is None:
        page = [roi for index, roi in enumerate(matches()) if offset <= index < offset + limit]
    else:
        labels: dict[int, str] = {}
        if sort in {"actual", "predicted"}:
            try:
                matrix = json.loads((root / "evaluation" / "confusion_matrix.json").read_text(encoding="utf-8"))
                labels = dict(zip(matrix["labels"], matrix["class_names"], strict=True))
            except (OSError, ValueError, KeyError, TypeError):
                pass
        keys = {
            "roi": lambda roi: roi.item_id,
            "actual": lambda roi: labels.get(roi.true_class, str(roi.true_class)).casefold(),
            "predicted": lambda roi: labels.get(roi.predicted_class, str(roi.predicted_class)).casefold(),
            "confidence": lambda roi: roi.confidence,
            "split": lambda roi: roi.split,
        }
        if sort not in keys:
            raise ValueError("Unknown ROI sort")

        def order(roi: EvaluationRoi):
            value = keys[sort](roi)
            missing = value is None
            return (not missing if descending else missing, value, roi.item_id)

        select = heapq.nlargest if descending else heapq.nsmallest
        page = select(offset + limit, matches(), key=order)[offset:]
    return {"rows": [asdict(roi) for roi in page], "total": total}


def write_review_dataset(
    root: Path, source: Path, output: Path, artifact: dict[str, Any],
    item_ids: list[str], *, split: str | None = None,
) -> None:
    selected = set(item_ids)
    rows: dict[str, EvaluationRoi] = {}
    for roi in evaluation_rois(root, artifact=artifact, split=split):
        if roi.item_id in selected:
            if roi.item_id in rows:
                raise ValueError("The same ROI occurs more than once in this evaluation.")
            rows[roi.item_id] = roi
    if rows.keys() != selected:
        raise ValueError("Some requested ROIs are absent from this evaluation.")

    with (root / "evaluation" / "confusion_matrix.json").open(encoding="utf-8") as stream:
        matrix = json.load(stream)
    labels = dict(zip(matrix["labels"], matrix["class_names"], strict=True))
    if any(roi.predicted_class not in labels or roi.true_class not in labels for roi in rows.values()):
        raise ValueError("The recorded class map does not cover the selected ROIs.")

    fingerprint = artifact.get("dataset_fingerprint_sha256")
    subset_classification_dataset(
        source, output, exact_item_ids=selected, expected_source_fingerprint=fingerprint,
        name=f"{artifact['name']} evaluation review",
    )
    with closing(sqlite3.connect(output)) as db, db:
        db.execute("PRAGMA foreign_keys = ON")
        if db.execute("SELECT 1 FROM assets WHERE payload IS NULL LIMIT 1").fetchone():
            raise ValueError("Some selected ROI images are unavailable as inline assets.")
        provenance = {
            "source": "sealed_evaluation",
            "evaluation_head": artifact["evaluation_head"],
            "split": split or _recorded_split(artifact),
            "source_dataset_id": artifact.get("dataset_id"),
            "source_dataset_fingerprint_sha256": fingerprint,
        }
        run_id = create_inference_run(
            db, name=f"{artifact['name']} evaluation", model_artifact_id=artifact["artifact_id"],
            model_artifact_fingerprint_sha256=artifact.get("fingerprint_sha256"),
            input_contract={"task": "classification"}, parameters=provenance,
        )
        label_ids = {
            index: add_annotation_label(db, str(labels[index]), metadata={"class_index": index})
            for index in sorted({roi.predicted_class for roi in rows.values()})
        }
        for roi in rows.values():
            add_model_evidence(
                db, run_id, roi.item_id, predicted_label_id=label_ids[roi.predicted_class],
                prediction_confidence=roi.confidence,
                packet={**provenance, **asdict(roi), "true_label": labels[roi.true_class],
                        "predicted_label": labels[roi.predicted_class]},
            )
        complete_inference_run(db, run_id)
