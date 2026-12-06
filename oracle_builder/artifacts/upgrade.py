"""Offline, copy-on-write upgrades for sealed Oracle model artifacts."""
from __future__ import annotations

import copy
import json
import shutil
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from oracle_builder import __version__
from oracle_builder.artifacts.run import (
    RUN_ARTIFACT_SCHEMA_VERSION, read_run_config, read_run_manifest,
    seal_run_artifact, validate_run_artifact,
)
from oracle_builder.artifacts.versions import MODEL_BUNDLE_SCHEMA_VERSION
from oracle_data_contracts.artifacts.standard import standard_descriptor


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def upgraded_model_card(manifest: dict[str, Any], original: str) -> str:
    return (
        f"# Upgraded model artifact\n\nArtifact: `{manifest['artifact_id']}`\n\n"
        f"Artifact revision: {manifest['artifact_revision']}\n\n"
        f"Updated with Oracle Builder {__version__}. Original training record and model weights are preserved.\n\n"
        f"## Original model card\n\n{original}"
    )


def _pca_status(root: Path) -> str:
    from oracle_data_contracts.artifacts.pca import pca_status
    return pca_status(root, read_run_manifest(root))


def _dataset_identity(dataset: Path) -> dict[str, Any]:
    from oracle_builder.datasets.schema import dataset_fingerprint, read_dataset_info, validate_database
    uri = dataset.resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        report = validate_database(connection, verify_payload_checksums=True)
        if not report["valid"]:
            raise ValueError("Dataset validation failed: " + "; ".join(report["errors"]))
        info = read_dataset_info(connection)
        return {**info, "fingerprint_sha256": dataset_fingerprint(connection)}


def _require_matching_dataset(path: str | Path | None, expected: dict[str, Any]) -> Path:
    if path is None:
        raise ValueError("PCA backfill requires --dataset matching the original training dataset")
    dataset = Path(path).expanduser().resolve()
    if not dataset.is_file():
        raise FileNotFoundError(dataset)
    actual = _dataset_identity(dataset)
    if actual.get("lifecycle") != "frozen":
        raise ValueError("PCA backfill requires a frozen training dataset")
    for key in ("dataset_id", "revision_id", "fingerprint_sha256"):
        if actual.get(key) != expected.get(key):
            raise ValueError(f"Dataset {key} does not match the original training dataset")
    return dataset


def _backfill_pca(stage: Path, source: Path, config: dict[str, Any], dataset: Path, batch_size: int) -> dict[str, Any]:
    """Fit only a missing serving PCA, never a replacement training split."""
    from oracle_builder.data.sqlite_stream import SQLiteClassificationSource, build_all_classification_index
    from oracle_builder.embedding.pca import embedding_batches, write_embedding_pca
    from oracle_builder.saving.load_test import load_model_for_run

    task = config.get("run", {}).get("task")
    if task not in {"classification", "embedding", "clustering"}:
        raise ValueError(f"PCA is not applicable to task {task!r}")
    if task == "classification":
        from oracle_builder.artifacts import read_split_manifest
        from oracle_builder.embedding.pca import write_classification_pca
        split = read_split_manifest(stage)
        if split.get("policy", {}).get("method") == "unavailable" or not split.get("assignments"):
            raise ValueError("Classification PCA upgrade requires the exact saved split manifest")
        # The attached split assignments are consumed by this helper, including
        # canonical stratification routing; it never regenerates history.
        model = load_model_for_run(source, config)
        return write_classification_pca(model, dataset, config, stage, batch_size=batch_size)
    # Embedding/clustering were trained on all original inputs; an unavailable
    # historical classification split is irrelevant and must not be re-applied.
    config.pop("_split_manifest", None)
    index = build_all_classification_index(dataset, config, labeled_only=False)
    model = load_model_for_run(source, config)
    source = SQLiteClassificationSource(dataset, config)
    try:
        return write_embedding_pca(
            embedding_batches(model, source.indexed_image_dataset(index, batch_size=batch_size, shuffle=False),
                              classifier=task != "embedding", sample_count=len(index)),
            stage, config, [ref.uuid for ref in index.refs], fit_scope="all_training_inputs",
        )
    finally:
        source.close()


def upgrade_info(source: str | Path) -> dict[str, Any]:
    """Read upgrade eligibility without importing TensorFlow or touching data."""
    root = Path(source).expanduser().resolve()
    manifest = read_run_manifest(root)
    task = manifest.get("model", {}).get("task")
    pca_applicable = task in {"classification", "embedding", "clustering"}
    missing = ["embedding_pca"] if pca_applicable and _pca_status(root) == "missing" else []
    updated_by = manifest.get("updated_by")
    current = updated_by.get("version") if isinstance(updated_by, dict) else None
    if isinstance(updated_by, list) and updated_by and isinstance(updated_by[-1], dict):
        current = updated_by[-1].get("version")
    current = current or manifest.get("producer", {}).get("version")
    bundle_version = None
    bundle = root / "model/model_manifest.json"
    if bundle.exists():
        try:
            bundle_version = json.loads(bundle.read_text(encoding="utf-8")).get("schema_version")
        except (OSError, json.JSONDecodeError):
            bundle_version = None
    contract_version = None
    contract = root / "model/contract.json"
    if contract.exists():
        try:
            contract_version = json.loads(contract.read_text(encoding="utf-8")).get("schema", {}).get("version")
        except (OSError, json.JSONDecodeError):
            contract_version = None
    expected_standard = standard_descriptor(manifest.get("artifact_type", "model_run"))
    return {
        "artifact_id": manifest.get("artifact_id"),
        "current_builder_version": current or manifest.get("producer", {}).get("version"),
        "latest_builder_version": __version__,
        "artifact_revision": manifest.get("artifact_revision", 1),
        "upgrade_available": bool(missing or current != __version__ or manifest.get("artifact_schema", {}).get("version") != RUN_ARTIFACT_SCHEMA_VERSION or manifest.get("standard") != expected_standard or bundle_version not in {None, MODEL_BUNDLE_SCHEMA_VERSION} or contract_version not in {None, expected_standard["version"]}),
        "missing_capabilities": missing,
        "dataset_id": manifest.get("dataset", {}).get("dataset_id"),
        "pca_requires_dataset": bool(missing and task in {"classification", "embedding", "clustering"}),
    }


def upgrade_model_artifact(source: str | Path, output: str | Path | None = None, *, dataset: str | Path | None = None, batch_size: int = 32, name: str | None = None) -> dict[str, Any]:
    """Upgrade an artifact revision, optionally replacing its path safely in place."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or not 1 <= batch_size <= 65536:
        raise ValueError("batch_size must be a positive integer")
    source_root = Path(source).expanduser().resolve()
    in_place = output is None
    destination = source_root if in_place else Path(output).expanduser().resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(source_root)
    if not in_place and destination.exists():
        raise FileExistsError(destination)
    if not in_place and (source_root == destination or source_root in destination.parents or destination in source_root.parents):
        raise ValueError("Source and output artifact paths must not overlap")
    report = validate_run_artifact(source_root)
    if not report.get("valid") or report.get("lifecycle") != "sealed" or report.get("status") != "complete":
        raise ValueError("Source must be a valid sealed complete model artifact")
    source_manifest = read_run_manifest(source_root)
    if source_manifest.get("artifact_type", "model_run") not in {"model_run", "model_product"}:
        raise ValueError("Source is not a model artifact")
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{destination.name}.upgrade-", dir=destination.parent))
    try:
        shutil.copytree(source_root, stage, dirs_exist_ok=True)
        copied = validate_run_artifact(stage)
        if not copied.get("valid"):
            raise ValueError("Source artifact changed while its upgrade copy was being prepared")
        config = read_run_config(stage)
        manifest = read_run_manifest(stage)
        artifact_id = source_manifest["artifact_id"]
        config.setdefault("artifact", {})["artifact_id"] = artifact_id
        config["artifact"]["schema_name"] = manifest["artifact_schema"]["name"]
        config["artifact"]["schema_version"] = RUN_ARTIFACT_SCHEMA_VERSION
        task = config.get("run", {}).get("task")
        had_pca = _pca_status(stage) != "missing"
        pca = None
        if not had_pca and task in {"classification", "embedding", "clustering"}:
            data = _require_matching_dataset(dataset, manifest.get("dataset", {}))
            pca = _backfill_pca(stage, source_root, config, data, int(batch_size))
        manifest["artifact_id"] = artifact_id
        if name is not None:
            if not str(name).strip():
                raise ValueError("name cannot be empty")
            manifest["name"] = str(name).strip()
        manifest["artifact_revision"] = int(source_manifest.get("artifact_revision", 1)) + 1
        manifest["artifact_schema"]["version"] = RUN_ARTIFACT_SCHEMA_VERSION
        manifest["standard"] = standard_descriptor(manifest.get("artifact_type", "model_run"))
        updater = {"name": "oracle-builder", "version": __version__, "timestamp": _now()}
        prior_updaters = manifest.get("updated_by", [])
        manifest["updated_by"] = ([prior_updaters] if isinstance(prior_updaters, dict) else list(prior_updaters))
        manifest["updated_by"].append(updater)
        lineage = copy.deepcopy(manifest.get("lineage", {}))
        lineage["upgraded_from"] = {"artifact_id": source_manifest["artifact_id"], "fingerprint_sha256": source_manifest["fingerprint_sha256"]}
        manifest["lineage"] = lineage
        manifest.setdefault("upgrade_history", []).append({"timestamp": _now(), "from_artifact_id": source_manifest["artifact_id"], "from_fingerprint_sha256": source_manifest["fingerprint_sha256"], "from_schema_version": source_manifest.get("artifact_schema", {}).get("version"), "to_schema_version": RUN_ARTIFACT_SCHEMA_VERSION, "updated_by": updater})
        summary = dict(manifest.get("summary", {}))
        if pca is not None:
            summary["embedding_pca"] = pca
        manifest["summary"] = summary
        manifest["lifecycle"] = "working"
        manifest["inventory"] = []
        manifest["fingerprint_sha256"] = None
        manifest["updated_at"] = _now()
        if had_pca:
            pca_metadata = stage / "model/embedding_pca.json"
            value = json.loads(pca_metadata.read_text(encoding="utf-8"))
            value.setdefault("origin_artifact_id", source_manifest["artifact_id"])
            value.setdefault("origin_run_id", source_manifest["run_id"])
            value["artifact_id"] = artifact_id
            pca_metadata.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            manifest["summary"]["embedding_pca"] = value
        # ``read_run_config`` attaches this runtime-only protocol for PCA;
        # resolved config must remain portable and not duplicate assignments.
        config.pop("_split_manifest", None)
        (stage / "config/resolved.json").write_text(json.dumps(config, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
        (stage / "artifact.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
        card = stage / "MODEL_CARD.md"
        card.write_text(upgraded_model_card(manifest, card.read_text(encoding="utf-8")), encoding="utf-8")
        model_manifest = stage / "model/model_manifest.json"
        if model_manifest.exists():
            model = json.loads(model_manifest.read_text(encoding="utf-8"))
            model["artifact_id"] = artifact_id
            model["run_id"] = manifest["run_id"]
            model.setdefault("producer", copy.deepcopy(source_manifest.get("producer", {})))
            model["updated_by"] = updater
            if model.get("schema_name") == "oracle_builder_inference_bundle":
                model["schema_version"] = MODEL_BUNDLE_SCHEMA_VERSION
            model_manifest.write_text(json.dumps(model, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
        contract = stage / "model/contract.json"
        if contract.exists():
            value = json.loads(contract.read_text(encoding="utf-8"))
            value["artifact_id"] = artifact_id
            value["run_id"] = manifest["run_id"]
            value["schema"] = {"name": "oracle_model_contract", "version": manifest["standard"]["version"]}
            contract.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
        sealed = seal_run_artifact(stage)
        checked = validate_run_artifact(stage)
        if not checked.get("valid"):
            raise ValueError("Upgraded artifact did not validate: " + "; ".join(checked["errors"]))
        backup = None
        if in_place:
            old_revision = source_manifest.get("artifact_revision", 1)
            old_fingerprint = source_manifest["fingerprint_sha256"]
            backup = source_root.with_name(f"{source_root.name}.revision-{old_revision}-{old_fingerprint[:12]}.backup")
            if backup.exists():
                raise FileExistsError(f"Refusing to overwrite prior artifact revision backup: {backup}")
            source_root.replace(backup)
            try:
                stage.replace(source_root)
            except Exception:
                backup.replace(source_root)
                raise
        else:
            stage.replace(destination)
        return {"artifact_id": sealed["artifact_id"], "run_id": sealed["run_id"], "output": str(destination), "fingerprint_sha256": sealed["fingerprint_sha256"], "previous_fingerprint_sha256": source_manifest["fingerprint_sha256"], "artifact_revision": sealed.get("artifact_revision"), "backup": str(backup) if backup else None, "embedding_pca": pca or manifest.get("summary", {}).get("embedding_pca")}
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise
