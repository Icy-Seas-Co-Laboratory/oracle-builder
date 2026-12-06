"""Portable artifact maintenance through the existing leased compute lane."""

from __future__ import annotations

import json
import hashlib
import sqlite3
import uuid
from pathlib import Path
from typing import Any

from oracle_builder import __version__
from oracle_builder.orchestration.work_units import build_work_unit


def upgrade_info(orchestrator: Any, artifact_id: str) -> dict[str, Any]:
    from oracle_builder.artifacts.upgrade import upgrade_info as inspect_upgrade

    artifact = orchestrator.artifact(artifact_id)
    if artifact is None:
        raise KeyError("Model artifact was not found")
    if artifact.get("lifecycle") != "sealed" or artifact.get("status") != "complete":
        raise ValueError("Upgrade requires a sealed, complete model artifact")
    result = inspect_upgrade(artifact["path"])
    return result


def create_upgrade(
    orchestrator: Any,
    artifact_id: str,
    *,
    worker_pool_id: str,
    dataset_id: str | None = None,
    batch_size: int = 32,
    name: str | None = None,
) -> dict[str, Any]:
    info = upgrade_info(orchestrator, artifact_id)
    if not info["upgrade_available"]:
        raise ValueError("Artifact already has the latest version and capabilities")
    artifact = orchestrator.artifact(artifact_id)
    pool = orchestrator.worker_pool(worker_pool_id)
    if pool is None:
        raise KeyError("Worker pool was not found")
    if not pool["enabled"] or "train" not in pool["allowed_actions"]:
        raise ValueError("Artifact upgrades require an enabled training worker pool")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or not 1 <= batch_size <= 65536:
        raise ValueError("batch_size must be between 1 and 65536")
    if name is not None and (not name.strip() or len(name) > 240 or any(ord(c) < 32 or ord(c) == 127 for c in name)):
        raise ValueError("Upgrade name must contain 1 to 240 printable characters")
    model_ref = orchestrator._model_artifact_ref_for_inference(artifact)
    inputs = {"model": model_ref.to_dict()}
    if info["pca_requires_dataset"] or dataset_id is not None:
        from oracle_builder.orchestration.storage import artifact_ref_for_file

        selected_id = dataset_id or info.get("dataset_id")
        dataset = orchestrator.dataset(selected_id) if selected_id else None
        if dataset is None:
            raise ValueError("Register the original frozen training dataset before generating PCA")
        source_dataset = artifact["manifest"].get("dataset", {})
        if dataset.get("lifecycle") != "frozen" or any(
            source_dataset.get(key) != dataset.get(key)
            for key in ("dataset_id", "revision_id", "fingerprint_sha256")
        ):
            raise ValueError("PCA upgrade requires the exact original frozen dataset revision and fingerprint")
        if info["pca_requires_dataset"] and artifact.get("task") == "classification":
            from oracle_builder.artifacts import read_run_config

            if not read_run_config(artifact["path"]).get("_split_manifest", {}).get("assignments"):
                raise ValueError("Historical classification PCA requires the original item-level split manifest")
        input_ref = artifact_ref_for_file(
            "dataset", dataset["dataset_id"], dataset["path"], revision=str(dataset["revision_id"])
        )
        orchestrator.artifact_store.ingest_file(input_ref, dataset["path"])
        orchestrator.record_artifact_replica(input_ref)
        inputs["input"] = input_ref.to_dict()
    identifier = str(uuid.uuid4())
    policy = {"target_version": __version__, "batch_size": batch_size}
    if name is not None:
        policy["name"] = name.strip()
    unit = build_work_unit(
        work_unit_id=identifier,
        attempt_id=str(uuid.uuid4()),
        specification_id=identifier,
        action="train",
        parameters={"artifact_inputs": inputs, "artifact_upgrade": policy},
        resources={},
        require_portable=True,
    )
    orchestrator.enqueue_work_unit_for_pool(pool_id=worker_pool_id, work_unit=unit.to_dict())
    return upgrade_job(orchestrator, identifier)


def upgrade_job(orchestrator: Any, job_id: str) -> dict[str, Any]:
    job = orchestrator.job(job_id)
    if job is None or not (job.get("work_unit") or {}).get("parameters", {}).get("artifact_upgrade"):
        raise KeyError("Artifact upgrade job was not found")
    with orchestrator._connection() as db:
        row = db.execute(
            "SELECT output_ref_json FROM worker_leases WHERE job_id=? AND outcome='completed' "
            "AND output_ref_json IS NOT NULL ORDER BY updated_at DESC LIMIT 1", (job_id,),
        ).fetchone()
    output = json.loads(row[0])["artifact_id"] if row else None
    return {
        "job_id": job_id,
        "status": "indexing" if job["status"] == "completed" else job["status"],
        "source_artifact_id": job["work_unit"]["inputs"]["model"]["artifact_id"],
        "output_artifact_id": output if job["status"] == "indexed" and output and orchestrator.artifact(output) else None,
        "error": job.get("error"),
    }


def validate_upgrade_output(orchestrator: Any, candidate: Path, unit: dict[str, Any]) -> None:
    """Bind a worker's new artifact to the pinned, unchanged trained model."""
    from oracle_data_contracts.artifacts import ArtifactRef
    from oracle_builder.artifacts import read_run_config, read_run_manifest, RUN_ARTIFACT_SCHEMA_NAME, RUN_ARTIFACT_SCHEMA_VERSION
    from oracle_builder.artifacts.upgrade import _pca_status, upgraded_model_card
    from oracle_builder.artifacts.versions import MODEL_BUNDLE_SCHEMA_VERSION
    from oracle_data_contracts.artifacts.standard import MODEL_ARTIFACT_SCHEMA_VERSION, standard_descriptor

    ref = ArtifactRef.from_dict(unit["inputs"]["model"])
    current = orchestrator.artifact(ref.artifact_id)
    if current is None or current.get("fingerprint_sha256") != ref.fingerprint_sha256:
        raise ValueError("Artifact revision changed after this upgrade was queued")
    source_root = orchestrator.artifact_store.resolve(ref)
    source = read_run_manifest(source_root)
    updated = read_run_manifest(candidate)
    updater = updated.get("updated_by") or {}
    if isinstance(updater, list):
        updater = updater[-1] if updater else {}
    if (
        source["artifact_id"] != ref.artifact_id
        or source.get("fingerprint_sha256") != ref.fingerprint_sha256
        or updated["artifact_id"] != source["artifact_id"]
        or updated.get("run_id") != source.get("run_id")
        or updated.get("dataset") != source.get("dataset")
        or updated.get("producer") != source.get("producer")
        or updated.get("model") != source.get("model")
        or updated.get("artifact_type", "model_run") != source.get("artifact_type", "model_run")
        or updated.get("artifact_schema", {}).get("version") != RUN_ARTIFACT_SCHEMA_VERSION
        or updated.get("standard") != standard_descriptor(source.get("artifact_type", "model_run"))
        or updated.get("lineage", {}).get("upgraded_from") != {
            "artifact_id": source["artifact_id"], "fingerprint_sha256": source["fingerprint_sha256"]
        }
        or updated.get("artifact_revision") != source.get("artifact_revision", 1) + 1
        or updater.get("version") != unit["parameters"]["artifact_upgrade"]["target_version"]
    ):
        raise ValueError("Upgraded artifact does not match its pinned training source and target version")
    source_config, updated_config = read_run_config(source_root), read_run_config(candidate)
    identity = updated_config.get("artifact", {})
    if any(identity.get(key) != expected for key, expected in {
        "artifact_id": updated["artifact_id"], "schema_name": RUN_ARTIFACT_SCHEMA_NAME,
        "schema_version": RUN_ARTIFACT_SCHEMA_VERSION,
    }.items()):
        raise ValueError("Artifact upgrade configuration has an inconsistent identity")
    for config in (source_config, updated_config):
        artifact = dict(config.get("artifact", {}))
        for key in ("artifact_id", "schema_name", "schema_version"):
            artifact.pop(key, None)
        config.pop("artifact", None)
        if artifact:
            config["artifact"] = artifact
    if source_config != updated_config:
        raise ValueError("Artifact upgrade must preserve training configuration and split membership")
    source_summary, updated_summary = dict(source.get("summary", {})), dict(updated.get("summary", {}))
    source_summary.pop("embedding_pca", None)
    updated_summary.pop("embedding_pca", None)
    if source_summary != updated_summary:
        raise ValueError("Artifact upgrade must preserve recorded training and evaluation results")
    mutable_fields = {
        "artifact_id", "artifact_revision", "artifact_schema", "standard", "name", "updated_at",
        "updated_by", "upgrade_history", "lineage", "summary", "inventory", "fingerprint_sha256",
        "lifecycle", "capabilities",
    }
    if {k: v for k, v in source.items() if k not in mutable_fields} != {
        k: v for k, v in updated.items() if k not in mutable_fields
    }:
        raise ValueError("Artifact upgrade changed immutable manifest provenance")
    old_lineage, new_lineage = dict(source.get("lineage", {})), dict(updated.get("lineage", {}))
    old_lineage.pop("upgraded_from", None)
    new_lineage.pop("upgraded_from", None)
    if old_lineage != new_lineage or updated.get("upgrade_history", [])[:-1] != source.get("upgrade_history", []):
        raise ValueError("Artifact upgrade must retain its previous lineage and history")
    history = updated.get("upgrade_history", [])
    if not history or history[-1].get("from_fingerprint_sha256") != source["fingerprint_sha256"]:
        raise ValueError("Artifact upgrade history does not identify its source")
    original_updaters = source.get("updated_by", [])
    if isinstance(original_updaters, dict):
        original_updaters = [original_updaters]
    updaters = updated.get("updated_by", [])
    if not isinstance(updaters, list) or len(updaters) != len(original_updaters) + 1 or updaters[:-1] != original_updaters:
        raise ValueError("Artifact upgrade must append to its previous producer history")
    if updated.get("name") != unit["parameters"]["artifact_upgrade"].get("name", source["name"]):
        raise ValueError("Artifact upgrade changed the requested display name")
    card = candidate / "MODEL_CARD.md"
    if card.read_text(encoding="utf-8") != upgraded_model_card(updated, (source_root / "MODEL_CARD.md").read_text(encoding="utf-8")):
        raise ValueError("Artifact upgrade did not preserve the original model card")
    inventory = {row["path"]: row["sha256"] for row in updated.get("inventory", [])}
    mutable = {"README.md", "MODEL_CARD.md", "config/resolved.json", "model/model_manifest.json",
               "model/contract.json", "model/embedding_pca.json"}
    original_paths = {row["path"] for row in source.get("inventory", [])}
    if set(inventory) - original_paths - {"model/embedding_pca.json", "model/embedding_pca.npz"}:
        raise ValueError("Artifact upgrade introduced unsupported scientific assets")
    for row in source.get("inventory", []):
        path = row["path"]
        if path not in mutable and inventory.get(path) != row["sha256"]:
            raise ValueError("Artifact upgrade must preserve original model weight assets and scientific records")
    for relative in ("model/model_manifest.json", "model/contract.json"):
        original_path, new_path = source_root / relative, candidate / relative
        if not new_path.is_file():
            if original_path.is_file():
                raise ValueError("Artifact upgrade deleted a model contract")
            continue
        value = json.loads(new_path.read_text(encoding="utf-8"))
        if relative.endswith("model_manifest.json"):
            if value.get("schema_version") != MODEL_BUNDLE_SCHEMA_VERSION or not value.get("producer"):
                raise ValueError("Artifact upgrade did not migrate the model bundle version and producer")
        elif value.get("schema", {}).get("version") != MODEL_ARTIFACT_SCHEMA_VERSION:
            raise ValueError("Artifact upgrade did not migrate the model contract version")
        if original_path.is_file():
            original = json.loads(original_path.read_text(encoding="utf-8"))
            for record in (original, value):
                for key in ("artifact_id", "run_id", "schema", "schema_version", "producer", "updated_by", "capabilities"):
                    record.pop(key, None)
            if original != value:
                raise ValueError("Artifact upgrade changed the model inference contract")
    task = source.get("model", {}).get("task")
    if task in {"classification", "embedding", "clustering"}:
        status = _pca_status(candidate)
        if status == "missing" or (status == "complete" and "embedding_pca" not in updated.get("capabilities", {})):
            raise ValueError("Artifact upgrade did not publish its required PCA capability")
        expected_caps = dict(source.get("capabilities", {}))
        expected_caps.pop("embedding_pca", None)
        if status == "complete":
            expected_caps["embedding_pca"] = {"version": "1.0.0", "metadata": "model/embedding_pca.json", "path": "model/embedding_pca.npz"}
        if updated.get("capabilities", {}) != expected_caps:
            raise ValueError("Artifact upgrade added unsupported capabilities")
        model_caps = json.loads((candidate / "model/model_manifest.json").read_text(encoding="utf-8")).get("capabilities", {})
        if model_caps != expected_caps:
            raise ValueError("Artifact upgrade model capabilities do not match the run manifest")
        if "input" in unit["inputs"]:
            dataset_root = orchestrator.artifact_store.resolve(ArtifactRef.from_dict(unit["inputs"]["input"]))
            with sqlite3.connect((dataset_root / "payload").resolve().as_uri() + "?mode=ro", uri=True) as db:
                rows = db.execute("""SELECT di.item_id,l.class_index FROM dataset_items di
                    JOIN classification_items ci ON ci.item_id=di.item_id
                    JOIN assets a ON a.asset_id=ci.image_asset_id
                    LEFT JOIN classification_annotations ca ON ca.item_id=di.item_id AND ca.is_current=1
                    LEFT JOIN classification_labels l ON l.label_id=ca.label_id ORDER BY di.item_id""").fetchall()
            assignments = source_config.get("_split_manifest", {}).get("assignments", {})
            ids = [str(item) for item, label in rows if task != "classification" or (label is not None and assignments.get(str(item)) == "train")]
            metadata = json.loads((candidate / "model/embedding_pca.json").read_text(encoding="utf-8"))
            digest = hashlib.sha256()
            for item in sorted(ids):
                digest.update((json.dumps(item) + "\n").encode("utf-8"))
            if metadata.get("sample_count") != len(ids) or metadata.get("sample_ids_sha256") != digest.hexdigest():
                raise ValueError("Artifact upgrade PCA does not cover the pinned training membership")
    elif updated.get("capabilities", {}) != source.get("capabilities", {}):
        raise ValueError("Artifact upgrade added unsupported capabilities")
