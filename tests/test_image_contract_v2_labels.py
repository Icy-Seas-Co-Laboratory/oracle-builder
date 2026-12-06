from __future__ import annotations

import json
from pathlib import Path

from oracle_builder.inference.image_contract_v2 import capabilities_for_artifact


def _run(root: Path, labels: list[dict]) -> None:
    (root / "config").mkdir(parents=True)
    (root / "model").mkdir()
    (root / "config" / "resolved.json").write_text(json.dumps({
        "data": {"input_shape": [16, 16, 1], "labels": labels}, "training": {},
    }), encoding="utf-8")
    (root / "model" / "model_manifest.json").write_text(json.dumps({"outputs": {"labels": labels}}), encoding="utf-8")


def test_capabilities_expose_only_sealed_class_aware_label_catalogs(tmp_path: Path):
    labels = [{"class_index": 3, "label_id": "label-3", "name": "copepod", "concept_id": "concept-3"}]
    _run(tmp_path, labels)
    (tmp_path / "model" / "clustering_evidence").mkdir()

    classification = capabilities_for_artifact(tmp_path, "classification")
    embedding = capabilities_for_artifact(tmp_path, "embedding")
    clustering = capabilities_for_artifact(tmp_path, "clustering")

    expected = [{"class_index": 3, "label_id": "label-3", "name": "copepod", "concept_id": "concept-3"}]
    assert classification["labels"] == expected
    assert embedding["labels"] == expected
    assert clustering["labels"] == []
