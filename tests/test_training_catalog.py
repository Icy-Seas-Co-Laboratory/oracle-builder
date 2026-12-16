from __future__ import annotations

import sqlite3
import time

from oracle_builder.orchestration.training_catalog import scan_training_catalog


def _sqlite_dataset(path, *, name="ISIISNet", frozen=False):
    from oracle_builder.data.sqlite_dataset import create_synthetic_classification

    create_synthetic_classification(path, n=4, shape=(12, 8, 1), classes=2)
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE dataset SET name=?, lifecycle=?", (name, "frozen" if frozen else "working"))
        connection.commit()


def test_catalog_ignores_image_directories_until_explicitly_converted(tmp_path):
    from PIL import Image

    source = tmp_path / "catalog" / "marine" / "copepod"
    source.mkdir(parents=True)
    Image.new("L", (12, 8), color=42).save(source / "one.png")

    assert scan_training_catalog(tmp_path / "catalog")["entries"] == []
    assert (source / "one.png").exists()


def test_catalog_requires_existing_root(tmp_path):
    try:
        scan_training_catalog(tmp_path / "missing")
    except NotADirectoryError:
        pass
    else:
        raise AssertionError("a missing catalog root was accepted")


def test_catalog_scans_oracle_sqlite_datasets_and_derives_a_version_bundle(tmp_path):
    dataset = tmp_path / "datasets" / "ISIISNet.pre-registry-20260807T090213.sqlite"
    _sqlite_dataset(dataset, frozen=True)

    report = scan_training_catalog(dataset.parent)

    assert len(report["entries"]) == 1
    entry = report["entries"][0]
    assert entry["source_type"] == "oracle_sqlite"
    assert entry["status"] == "frozen"
    assert entry["item_count"] == 4
    assert entry["class_count"] == 2
    assert entry["training_set_family"] == "ISIISNet"
    assert entry["training_set_version"] == "pre-registry-20260807T090213"


def test_control_plane_catalog_serves_sqlite_previews_freezes_and_groups_revisions(tmp_path):
    from fastapi.testclient import TestClient

    from oracle_builder.orchestration.api import create_app
    from oracle_builder.orchestration.service import Orchestrator

    source_root = tmp_path / "datasets"
    source_root.mkdir()
    working = source_root / "ISIISNet.pre-registry-20260807T090213.sqlite"
    frozen = source_root / "ISIISNet.registry-20260808T090213.sqlite"
    _sqlite_dataset(working)
    _sqlite_dataset(frozen, frozen=True)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    orchestrator = Orchestrator(tmp_path / "orchestrator.sqlite", workspace_root=workspace, training_catalog_roots=[source_root])

    report = orchestrator.scan_training_catalog()
    working_entry = next(entry for entry in report["entries"] if entry["path"] == str(working))
    assert len(report["registration"]["registered"]) == 1
    assert [dataset["name"] for dataset in orchestrator.datasets()] == ["ISIISNet"]
    catalog_entry = next(entry for entry in orchestrator.training_catalog() if entry["catalog_id"] == working_entry["catalog_id"])
    assert catalog_entry["item_count"] == 4
    assert len(orchestrator.training_catalog_bundles()) == 1
    previews = orchestrator.training_catalog_previews(working_entry["catalog_id"])
    assert previews["items"][0]["preview_url"].startswith("/api/v1/training-catalog/")
    assert orchestrator.training_catalog_preview_image(working_entry["catalog_id"], previews["items"][0]["item_id"]).startswith(b"\xff\xd8")

    with TestClient(create_app(orchestrator)) as client:
        detail = client.get(f"/v1/training-catalog/{working_entry['catalog_id']}")
        assert detail.status_code == 200
        assert detail.json()["classes"][1]["name"] == "1"
        image = client.get(f"/v1/training-catalog/{working_entry['catalog_id']}/previews/{previews['items'][0]['item_id']}")
        assert image.status_code == 200
        frozen_response = client.post(f"/v1/training-catalog/{working_entry['catalog_id']}:freeze")
        assert frozen_response.status_code == 200
        assert frozen_response.json()["entry"]["status"] == "frozen"
        assert len(client.get("/v1/datasets").json()["datasets"]) == 2


def test_training_catalog_freeze_can_be_scheduled_and_reports_completion(tmp_path):
    from fastapi.testclient import TestClient

    from oracle_builder.orchestration.api import create_app
    from oracle_builder.orchestration.service import Orchestrator

    source_root = tmp_path / "datasets"
    source_root.mkdir()
    working = source_root / "working.sqlite"
    _sqlite_dataset(working)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    orchestrator = Orchestrator(tmp_path / "orchestrator.sqlite", workspace_root=workspace, training_catalog_roots=[source_root])
    entry = orchestrator.scan_training_catalog()["entries"][0]

    with TestClient(create_app(orchestrator)) as client:
        response = client.post(f"/v1/training-catalog/{entry['catalog_id']}:freeze/schedule")
        assert response.status_code == 202
        operation_id = response.json()["operation"]["operation_id"]
        for _ in range(100):
            operation = client.get(f"/v1/operations/{operation_id}").json()
            if operation["status"] in {"completed", "failed"}:
                break
            time.sleep(0.05)
        assert operation["status"] == "completed", operation.get("error")
        assert operation["result"]["entry"]["status"] == "frozen"
        assert operation["result"]["dataset"]["lifecycle"] == "frozen"
        assert client.get("/v1/training-catalog").json()["entries"][0]["status"] == "frozen"


def test_uploaded_working_dataset_can_be_registered_and_frozen(tmp_path):
    from fastapi.testclient import TestClient

    from oracle_builder.orchestration.api import create_app
    from oracle_builder.orchestration.service import Orchestrator

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    orchestrator = Orchestrator(tmp_path / "orchestrator.sqlite", workspace_root=workspace)
    uploaded = orchestrator.upload_destination("datasets", "working.sqlite")
    _sqlite_dataset(uploaded)

    with TestClient(create_app(orchestrator)) as client:
        response = client.post("/v1/datasets:ingest", json={"path": str(uploaded)})
        assert response.status_code == 201
        assert response.json()["lifecycle"] == "working"
        report = client.post("/v1/training-catalog:scan", json={}).json()
        entry = next(item for item in report["entries"] if item["path"] == str(uploaded))
        assert entry["status"] == "working"
        frozen = client.post(f"/v1/training-catalog/{entry['catalog_id']}:freeze")
        assert frozen.status_code == 200
        assert frozen.json()["dataset"]["lifecycle"] == "frozen"
        assert client.get("/v1/datasets").json()["datasets"][0]["lifecycle"] == "frozen"


def test_training_catalog_freezes_filtered_copy_and_retains_label_taxonomy(tmp_path):
    from fastapi.testclient import TestClient

    from oracle_builder.orchestration.api import create_app
    from oracle_builder.orchestration.service import Orchestrator
    from oracle_data_contracts.datasets.taxonomy import (
        import_taxonomy_concepts,
        map_classification_label_to_concept,
    )

    source = tmp_path / "source" / "original.sqlite"
    _sqlite_dataset(source)
    taxonomy = tmp_path / "taxonomy.toml"
    taxonomy.write_text("""
[vocabulary]
id = "test-vocabulary"
version = "1"
[[taxonomy.nodes]]
id = "root"
name = "Root"
[[taxonomy.nodes]]
id = "common"
name = "Common"
parent_id = "root"
[[taxonomy.nodes]]
id = "rare"
name = "Rare"
parent_id = "root"
""")
    with sqlite3.connect(source) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        import_taxonomy_concepts(connection, taxonomy)
        map_classification_label_to_concept(connection, "0", "common")
        map_classification_label_to_concept(connection, "1", "rare")
        connection.execute("""
            UPDATE classification_annotations SET status = 'rejected'
            WHERE annotation_id = (
                SELECT a.annotation_id FROM classification_annotations a
                JOIN classification_labels l ON l.label_id = a.label_id
                WHERE l.name = '1' LIMIT 1
            )
        """)
        kept_items = connection.execute("""
            SELECT ci.item_id, ci.image_asset_id FROM classification_items ci
            JOIN classification_annotations ca ON ci.item_id = ca.item_id
            JOIN classification_labels l ON l.label_id = ca.label_id
            WHERE l.name = '0' ORDER BY ci.item_id
        """).fetchall()
        connection.execute(
            "UPDATE classification_items SET image_asset_id = ? WHERE item_id = ?",
            (kept_items[0][1], kept_items[1][0]),
        )
    original_bytes = source.read_bytes()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    orchestrator = Orchestrator(
        tmp_path / "orchestrator.sqlite", workspace_root=workspace,
        training_catalog_roots=[source.parent],
    )
    entry = orchestrator.scan_training_catalog()["entries"][0]

    with TestClient(create_app(orchestrator)) as client:
        endpoint = f"/v1/training-catalog/{entry['catalog_id']}:freeze/schedule"
        assert client.post(endpoint, json={"minimum_class_count": 0}).status_code == 422
        response = client.post(endpoint, json={"minimum_class_count": 2})
        assert response.status_code == 202
        operation_id = response.json()["operation"]["operation_id"]
        for _ in range(100):
            operation = client.get(f"/v1/operations/{operation_id}").json()
            if operation["status"] in {"completed", "failed"}:
                break
            time.sleep(0.05)
        assert operation["status"] == "completed", operation.get("error")
        result = operation["result"]
        assert result["entry"]["catalog_id"] != entry["catalog_id"]
        assert result["entry"]["status"] == "frozen"
        assert result["entry"]["training_set_family"] == entry["training_set_family"]
        assert result["entry"]["training_set_version"].startswith("Min 2 examples")
        assert result["entry"]["classes"] == [{"name": "0", "item_count": 2}]
        assert result["dataset"]["lifecycle"] == "frozen"
        assert client.get(f"/v1/training-catalog/{entry['catalog_id']}").json()["entry"]["status"] == "working"

    with sqlite3.connect(result["entry"]["path"]) as connection:
        assert connection.execute("SELECT class_index, name FROM classification_labels").fetchall() == [(0, "0")]
        assert connection.execute("SELECT count(*) FROM dataset_items").fetchone()[0] == 2
        assert connection.execute("SELECT count(*) FROM assets").fetchone()[0] == 1
        assert connection.execute("""
            SELECT vocabulary_node_id FROM taxonomy_concepts ORDER BY vocabulary_node_id
        """).fetchall() == [("common",), ("root",)]
        assert connection.execute("SELECT count(*) FROM classification_label_concepts").fetchone()[0] == 1
    assert source.read_bytes() == original_bytes
