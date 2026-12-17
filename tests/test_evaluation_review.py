import json
import sqlite3
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from oracle_builder.orchestration.api import create_app
from oracle_builder.orchestration.service import Orchestrator
from oracle_data_contracts.datasets.repository import SQLiteDatasetRepository
from oracle_data_contracts.datasets.schema import (
    dataset_fingerprint,
    initialize_database,
    validate_database,
)


def test_classification_review_pages_and_exports_recorded_evidence(tmp_path, monkeypatch):
    source = tmp_path / "source.sqlite"
    with closing(sqlite3.connect(source)) as db, db:
        info = initialize_database(db, "classification")
        repo = SQLiteDatasetRepository(db)
        true_label = repo.add_classification_label(0, "Copepod")
        predicted_label = repo.add_classification_label(1, "Diatom")
        db.executemany(
            """INSERT INTO taxonomy_concepts
                (concept_id,vocabulary_id,vocabulary_version,vocabulary_node_id,name,
                 concept_type,parent_concept_id,created_at)
                VALUES (?, 'taxonomy', '1', ?, ?, 'taxon', ?, '2026-01-01T00:00:00Z')""",
            [
                ("plankton", "plankton", "Plankton", None),
                ("diatom", "diatom", "Diatom", "plankton"),
                ("copepod", "copepod", "Copepod", None),
            ],
        )
        db.executemany(
            "INSERT INTO classification_label_concepts (label_id,concept_id,created_at) "
            "VALUES (?, ?, '2026-01-01T00:00:00Z')",
            [(true_label, "copepod"), (predicted_label, "diatom")],
        )
        asset = repo.add_asset(b"image-bytes", encoding="png", shape=(3, 3, 3))
        missed = repo.add_item(source_key="missed", image_shape=(3, 3, 3))
        correct = repo.add_item(source_key="correct", image_shape=(3, 3, 3))
        validation = repo.add_item(source_key="validation", image_shape=(3, 3, 3))
        for item_id in (missed, correct, validation):
            repo.add_classification_item(item_id=item_id, image_asset_id=asset.asset_id, label_id=true_label)
        db.execute("UPDATE dataset SET lifecycle='frozen', frozen_at='2026-01-01T00:00:00Z'")
        fingerprint = dataset_fingerprint(db)

    artifact_root = tmp_path / "sealed"
    evaluation = artifact_root / "evaluation"
    evaluation.mkdir(parents=True)
    (evaluation / "sample_metrics.csv").write_text(
        "uuid,split,y_true,y_pred,confidence\n"
        f"{missed},test,0,1,0.7\n"
        f"{correct},test,0,0,0.9\n"
    )
    (evaluation / "confusion_matrix.json").write_text(json.dumps(
        {"labels": [0, 1], "class_names": ["Copepod", "Diatom"], "matrix": [[1, 1], [0, 0]]}
    ))
    predictions_path = artifact_root / "predictions" / "predictions.sqlite"
    predictions_path.parent.mkdir()
    with closing(sqlite3.connect(predictions_path)) as db, db:
        db.executescript("""
            CREATE TABLE prediction_sets (prediction_set TEXT, artifact_id TEXT, dataset_fingerprint_sha256 TEXT);
            CREATE TABLE predictions (
                prediction_set TEXT, uuid TEXT, split TEXT, y_true_blob BLOB, y_pred_blob BLOB,
                y_prob_json TEXT, y_true_encoding TEXT, y_pred_encoding TEXT
            );
        """)
        db.execute("INSERT INTO prediction_sets VALUES ('match','model',?)", (fingerprint,))
        db.execute("INSERT INTO prediction_sets VALUES ('unrelated','other',?)", (fingerprint,))
        db.executemany(
            "INSERT INTO predictions VALUES (?, ?, ?, ?, ?, ?, 'int', 'int')",
            [
                ("match", validation, "validation", b"0", b"1", "[0.2,0.8]"),
                ("match", correct, "train", b"0", b"1", "[0.2,0.8]"),
                ("unrelated", correct, "validation", b"0", b"0", "[0.9,0.1]"),
            ],
        )

    orchestrator = Orchestrator(tmp_path / "orchestrator.sqlite", workspace_root=tmp_path)
    artifact = {
        "artifact_id": "model", "name": "Review fixture",
        "manifest": {"summary": {"evaluation": {"decision_rule": "argmax"}}},
        "artifact_type": "model_run", "task": "classification", "path": str(artifact_root),
        "dataset_id": info["dataset_id"], "dataset_fingerprint_sha256": fingerprint,
        "fingerprint_sha256": "a" * 64,
    }
    dataset = {"dataset_id": info["dataset_id"], "fingerprint_sha256": fingerprint, "path": str(source)}
    monkeypatch.setattr(orchestrator, "artifact", lambda _: artifact)
    monkeypatch.setattr(orchestrator, "dataset", lambda _: dataset)
    with TestClient(create_app(orchestrator)) as client:
        evidence = client.get("/v1/artifacts/model/evidence")
        assert evidence.status_code == 200, evidence.text
        assert evidence.json()["classification"]["class_hierarchy"] == [
            {"class_index": 0, "name": "Copepod", "path": ["Copepod"]},
            {"class_index": 1, "name": "Diatom", "path": ["Plankton", "Diatom"]},
        ]
        assert evidence.json()["classification"]["available_splits"] == ["test", "validation", "combined"]
        assert evidence.json()["classification"]["matrix_split"] == "test"
        validation_matrix = client.get("/v1/artifacts/model/evidence", params={"split": "validation"}).json()["classification"]
        assert validation_matrix["matrix_split"] == "validation"
        assert validation_matrix["confusion_matrix"]["matrix"] == [[0, 1], [0, 0]]
        combined = client.get("/v1/artifacts/model/evidence", params={"split": "combined"}).json()["classification"]
        assert combined["confusion_matrix"]["matrix"] == [[1, 2], [0, 0]]
        route = "/v1/artifacts/model/evidence/rois"
        assert client.get(route, params={"split": "validation"}).json()["rows"] == [
            {"item_id": validation, "split": "validation", "true_class": 0,
             "predicted_class": 1, "confidence": 0.8}
        ]
        assert [row["item_id"] for row in client.get(
            route, params={"split": "combined", "predicted_class": 1}
        ).json()["rows"]] == [missed, validation]
        assert client.get(f"{route}.sqlite", params={"split": "validation", "item_id": missed}).status_code == 422
        validation_export = client.get(f"{route}.sqlite", params={"split": "validation", "item_id": validation})
        assert validation_export.status_code == 200, validation_export.text
        validation_output = tmp_path / "validation-review.sqlite"
        validation_output.write_bytes(validation_export.content)
        with closing(sqlite3.connect(validation_output)) as db:
            assert db.execute("SELECT item_id FROM model_evidence").fetchall() == [(validation,)]
            assert json.loads(db.execute("SELECT parameters_json FROM inference_runs").fetchone()[0])["split"] == "validation"
        page = client.get(route, params={"true_class": 0, "predicted_class": 1})
        assert page.status_code == 200, page.text
        assert page.json() == {
            "total": 1, "preview_dataset_id": info["dataset_id"],
            "rows": [{"item_id": missed, "split": "test", "true_class": 0,
                      "predicted_class": 1, "confidence": 0.7}],
        }
        assert client.get(route, params={"offset": 1, "limit": 1}).json()["rows"][0]["item_id"] == correct
        sorted_page = client.get(route, params={"split": "combined", "predicted_class": 1,
                                                 "sort": "confidence", "descending": True, "limit": 1}).json()
        assert sorted_page["total"] == 2
        assert sorted_page["rows"][0]["item_id"] == validation
        group = client.get(route, params={"true_classes": [0], "predicted_classes": [0, 1]})
        assert group.status_code == 200
        assert group.json()["total"] == 2
        group_mistakes = client.get(route, params={
            "true_classes": [0], "predicted_classes": [0, 1], "mistakes_only": True,
        })
        assert [row["item_id"] for row in group_mistakes.json()["rows"]] == [missed]
        assert client.get(f"{route}.sqlite", params={"item_id": "unknown"}).status_code == 422
        exported = client.get(f"{route}.sqlite", params={"item_id": missed})
        assert exported.status_code == 200, exported.text
        assert "oracle-roi-review.sqlite" in exported.headers["Content-Disposition"]

    output = tmp_path / "review.sqlite"
    output.write_bytes(exported.content)
    with closing(sqlite3.connect(output)) as db:
        assert validate_database(db)["valid"]
        assert db.execute("SELECT item_id FROM dataset_items").fetchall() == [(missed,)]
        assert db.execute(
            "SELECT name FROM classification_annotations JOIN classification_labels USING (label_id)"
        ).fetchone() == ("Copepod",)
        assert db.execute(
            "SELECT name, prediction_confidence FROM model_evidence "
            "JOIN annotation_labels ON label_id = predicted_label_id"
        ).fetchone() == ("Diatom", 0.7)
        model, parameters = db.execute("SELECT model_artifact_id, parameters_json FROM inference_runs").fetchone()
        assert model == "model"
        assert json.loads(parameters)["source_dataset_fingerprint_sha256"] == fingerprint

    with closing(sqlite3.connect(source)) as db:
        assert db.execute("SELECT count(*) FROM model_evidence").fetchone() == (0,)


def test_review_export_rejects_source_with_a_different_fingerprint(tmp_path):
    from oracle_builder.orchestration.evaluation_review import write_review_dataset

    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    (evaluation / "sample_metrics.csv").write_text("uuid,y_true,y_pred\nroi,0,0\n")
    (evaluation / "confusion_matrix.json").write_text(json.dumps({"labels": [0], "class_names": ["label"]}))
    with closing(sqlite3.connect(tmp_path / "source.sqlite")) as db, db:
        initialize_database(db, "classification")
    output = tmp_path / "review.sqlite"
    with pytest.raises(ValueError, match="recorded evaluation fingerprint"):
        write_review_dataset(
            tmp_path, tmp_path / "source.sqlite", output,
            {"name": "run", "dataset_fingerprint_sha256": "unrelated"}, ["roi"],
        )
    assert not output.exists()
