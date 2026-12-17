"""Read classification review evidence from a published inference result."""
from __future__ import annotations

from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3


_LABEL_JOIN = """
    FROM predictions p
    LEFT JOIN classification_annotations a
        ON a.item_id=p.uuid AND a.is_current=1 AND a.status='accepted'
    LEFT JOIN classification_labels l ON l.label_id=a.label_id
"""
_SCOPE = "p.prediction_set=? AND p.y_pred_encoding='int'"
_PREDICTED = "CAST(p.y_pred_blob AS INTEGER)"
_CONFIDENCE = (
    "CASE WHEN json_valid(p.y_prob_json)"
    f" THEN json_extract(p.y_prob_json, '$[' || {_PREDICTED} || ']') END"
)


def prediction_set(root: Path) -> str:
    manifest = json.loads((root / "artifact.json").read_text(encoding="utf-8"))
    name = manifest.get("parameters", {}).get("prediction_set")
    if isinstance(name, str) and name:
        return name
    # Older runs could omit the resolved default. A single set is unambiguous.
    with _reader(root / "predictions.sqlite") as db:
        sets = db.execute("SELECT prediction_set FROM prediction_sets LIMIT 2").fetchall()
    if len(sets) == 1:
        return str(sets[0][0])
    raise ValueError("The published result does not identify its prediction set")


@contextmanager
def _reader(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path.name)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.row_factory = sqlite3.Row
        yield db


def _labels(db: sqlite3.Connection, name: str) -> dict[int, str]:
    row = db.execute("SELECT config_json FROM prediction_sets WHERE prediction_set=?", (name,)).fetchone()
    if row is None:
        raise ValueError("The sealed prediction set is missing")
    config = json.loads(row["config_json"])
    if config.get("run", {}).get("task") != "classification":
        raise ValueError("ROI label review is available for classification results")
    return {
        int(label["class_index"]): label["name"]
        for label in config.get("dataset", {}).get("labels", [])
        if label.get("class_index") is not None and label.get("name")
    }


def classification_summary(root: Path) -> dict:
    name = prediction_set(root)
    with _reader(root / "predictions.sqlite") as db:
        labels = _labels(db, name)
        groups = db.execute(
            f"""SELECT l.name AS actual, {_PREDICTED} AS predicted, count(*) AS count
                {_LABEL_JOIN} WHERE {_SCOPE}
                GROUP BY l.name, {_PREDICTED}""", (name,),
        ).fetchall()

    actual_names = {group["actual"] for group in groups if group["actual"] is not None}
    counts: dict[int, int] = {}
    for group in groups:
        index = group["predicted"]
        counts[index] = counts.get(index, 0) + group["count"]

    # Dataset label IDs are local. A shared axis is only meaningful when the
    # observed names resolve unambiguously in the sealed model vocabulary.
    shared = bool(actual_names and actual_names <= set(labels.values())
                  and len(set(labels.values())) == len(labels) and counts.keys() <= labels.keys())
    indices = sorted(labels.keys() | counts.keys(), key=lambda key: (_label_name(labels, key).casefold(), key))
    predicted = [{"id": key, "name": _label_name(labels, key), "count": counts.get(key, 0)} for key in indices]
    actual = [labels[key] for key in indices] if shared else sorted(actual_names, key=lambda value: (value.casefold(), value))
    unlabeled = sum(group["count"] for group in groups if group["actual"] is None)
    if actual_names and unlabeled:
        actual.append(None)
    return {
        "mode": "confusion" if shared else "mapping" if actual_names else "distribution",
        "actual_labels": actual,
        "predicted_labels": predicted,
        "counts": [dict(group) for group in groups],
        "total": sum(counts.values()),
        "unlabeled": unlabeled,
    }


def _label_name(labels: dict[int, str], key: int) -> str:
    return labels.get(key, f"Class {key}")


def classification_page(
    root: Path, *, actual: str | None, unlabeled: bool, predicted: int | None,
    sort: str, descending: bool, offset: int, limit: int,
) -> dict:
    name = prediction_set(root)
    with _reader(root / "predictions.sqlite") as db:
        labels = _labels(db, name)
        db.create_function("model_label", 1, lambda value: _label_name(labels, value), deterministic=True)
        filters = [_SCOPE]
        parameters: list = [name]
        if actual is not None:
            filters.append("l.name=?")
            parameters.append(actual)
        elif unlabeled:
            filters.append("l.name IS NULL")
        if predicted is not None:
            filters.append(f"{_PREDICTED}=?")
            parameters.append(predicted)
        sort_columns = {
            "roi": "p.uuid", "actual": "l.name COLLATE NOCASE",
            "predicted": f"model_label({_PREDICTED}) COLLATE NOCASE",
            "confidence": _CONFIDENCE, "split": "p.split",
        }
        column = sort_columns.get(sort)
        if column is None:
            raise ValueError("Unknown ROI sort")
        direction = "DESC" if descending else "ASC"
        where = " AND ".join(filters)
        total = db.execute(f"SELECT count(*) {_LABEL_JOIN} WHERE {where}", parameters).fetchone()[0]
        rows = db.execute(
            f"""SELECT p.uuid AS item_id, l.name AS actual, {_PREDICTED} AS predicted,
                       {_CONFIDENCE} AS confidence, p.split
                {_LABEL_JOIN} WHERE {where}
                ORDER BY {column} {direction} NULLS LAST, p.uuid LIMIT ? OFFSET ?""",
            [*parameters, limit, offset],
        ).fetchall()
    return {"rows": [dict(row) for row in rows], "total": total}


def contains_prediction(root: Path, item_id: str) -> bool:
    name = prediction_set(root)
    with _reader(root / "predictions.sqlite") as db:
        return db.execute(
            "SELECT 1 FROM predictions WHERE prediction_set=? AND uuid=?", (name, item_id),
        ).fetchone() is not None
