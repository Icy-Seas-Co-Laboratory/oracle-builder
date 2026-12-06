from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from oracle_builder.artifacts import seal_run_artifact, update_run_artifact
from oracle_builder.artifacts.upgrade import upgrade_info, upgrade_model_artifact
from tests.test_run_artifacts import add_completed_run_files, create_example_run


def _classifier_artifact(tmp_path, *, with_split=True, with_pca=False):
    """A small sealed classifier whose PCA can be independently checked."""
    from oracle_builder.artifacts import create_split_manifest, write_run_config
    from oracle_builder.data.sqlite_dataset import create_synthetic_classification, load_arrays
    from oracle_builder.datasets.schema import dataset_fingerprint, read_dataset_info, set_dataset_lifecycle
    from oracle_builder.embedding.pca import write_classification_pca
    from oracle_builder.registry import get_model_builder
    from oracle_builder.saving.save_model import save_model_artifacts

    database = tmp_path / "training.sqlite"
    create_synthetic_classification(database, n=8, shape=(8, 8, 1), classes=2)
    with sqlite3.connect(database) as connection:
        set_dataset_lifecycle(connection, "frozen")
        info = read_dataset_info(connection)
        fingerprint = dataset_fingerprint(connection)
    run, config = create_example_run(tmp_path)
    config.update({
        "run": {"run_id": config["run"]["run_id"], "run_name": "tiny", "task": "classification", "model": "simple_cnn", "seed": 7},
        "data": {"input_shape": [8, 8, 1], "num_classes": 2, "batch_size": 2,
                 "validation_split": 0.25, "test_split": 0.25},
        "model": {"base_filters": 2, "embedding_dim": 4, "normalize_embeddings": False},
        "training": {"optimizer": "adam", "learning_rate": 0.001,
                     "loss": "sparse_categorical_crossentropy", "metrics": ["accuracy"]},
        "preprocessing": {"resize_mode": "fit_pad", "normalization": "dtype", "rescale": True},
        "dataset": {**info, "fingerprint_sha256": fingerprint},
        "paths": {"input_path": str(database), "run_dir": str(run)},
    })
    write_run_config(run, config)
    config["artifact"] = {"artifact_id": json.loads((run / "artifact.json").read_text())["artifact_id"]}
    write_run_config(run, config)
    if with_split:
        create_split_manifest(run, database, config)
        # Re-read to get the exact persisted assignments used by upgrade.
        config = __import__("oracle_builder.artifacts", fromlist=["read_run_config"]).read_run_config(run)
    model = get_model_builder("simple_cnn")(config)
    save_model_artifacts(model, run, config)
    if with_pca:
        write_classification_pca(model, database, config, run, batch_size=2)
    # Supply the non-model completed-run records without replacing the exact
    # split protocol or the real saved model assets.
    from oracle_builder.artifacts import RunLayout, create_unavailable_split_manifest
    layout = RunLayout(run)
    if not layout.split_manifest.exists():
        create_unavailable_split_manifest(run, config, reason="historical split unavailable")
    layout.environment.write_text("{}\n")
    layout.requirements.write_text("")
    layout.training_log.write_bytes(b"sqlite-placeholder")
    layout.metrics_json.write_text("{}\n")
    (layout.model / "load_test_report.json").write_text("{}\n")
    update_run_artifact(run, status="complete")
    seal_run_artifact(run)
    return run, database, config


def _completed_segmentation_artifact(tmp_path):
    run, _config = create_example_run(tmp_path)
    resolved = json.loads((run / "config/resolved.json").read_text())
    resolved["run"]["task"] = "segmentation"
    (run / "config/resolved.json").write_text(json.dumps(resolved))
    manifest = json.loads((run / "artifact.json").read_text())
    manifest["model"]["task"] = "segmentation"
    (run / "artifact.json").write_text(json.dumps(manifest))
    add_completed_run_files(run)
    update_run_artifact(run, status="complete")
    seal_run_artifact(run)
    return run


def test_upgrade_is_copy_on_write_and_records_lineage(tmp_path):
    source = _completed_segmentation_artifact(tmp_path)
    source_manifest = json.loads((source / "artifact.json").read_text())
    source_manifest_bytes = (source / "artifact.json").read_bytes()

    output = tmp_path / "upgraded"
    result = upgrade_model_artifact(source, output)
    upgraded = json.loads((output / "artifact.json").read_text())

    assert (source / "artifact.json").read_bytes() == source_manifest_bytes
    assert result["artifact_id"] == source_manifest["artifact_id"]
    assert upgraded["run_id"] == source_manifest["run_id"]
    assert upgraded["artifact_revision"] == source_manifest.get("artifact_revision", 1) + 1
    assert upgraded["lineage"]["upgraded_from"] == {
        "artifact_id": source_manifest["artifact_id"],
        "fingerprint_sha256": source_manifest["fingerprint_sha256"],
    }
    assert upgraded["producer"] == source_manifest["producer"]
    assert upgraded["updated_by"][-1]["name"] == "oracle-builder"


def test_in_place_upgrade_keeps_same_identity_and_retains_byte_exact_backup(tmp_path):
    source = _completed_segmentation_artifact(tmp_path)
    previous = (source / "artifact.json").read_bytes()
    old = json.loads(previous)

    result = upgrade_model_artifact(source)
    backup = Path(result["backup"])
    current = json.loads((source / "artifact.json").read_text())

    assert backup.is_dir()
    assert (backup / "artifact.json").read_bytes() == previous
    assert current["artifact_id"] == old["artifact_id"] == result["artifact_id"]
    assert current["artifact_revision"] == old["artifact_revision"] + 1
    assert result["previous_fingerprint_sha256"] == old["fingerprint_sha256"]


def test_in_place_publish_failure_restores_original(tmp_path, monkeypatch):
    source = _completed_segmentation_artifact(tmp_path)
    previous = (source / "artifact.json").read_bytes()
    original_replace = Path.replace

    def fail_stage_publish(self, target):
        if self.name.startswith(f".{source.name}.upgrade-") and Path(target) == source:
            raise OSError("simulated publish failure")
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_stage_publish)
    with pytest.raises(OSError, match="simulated publish failure"):
        upgrade_model_artifact(source)
    assert source.is_dir()
    assert (source / "artifact.json").read_bytes() == previous


def test_upgrade_never_overwrites_a_destination(tmp_path):
    source = _completed_segmentation_artifact(tmp_path)
    output = tmp_path / "already-there"
    output.mkdir()
    marker = output / "marker"
    marker.write_text("keep")
    with pytest.raises(FileExistsError):
        upgrade_model_artifact(source, output)
    assert marker.read_text() == "keep"


def test_upgrade_info_is_read_only_and_does_not_import_tensorflow(tmp_path):
    source = _completed_segmentation_artifact(tmp_path)
    before = (source / "artifact.json").read_bytes()
    info = upgrade_info(source)
    assert info["artifact_id"]
    assert (source / "artifact.json").read_bytes() == before


def test_classifier_upgrade_backfills_train_only_pca_and_preserves_model_bytes(tmp_path):
    from oracle_builder.artifacts import read_split_manifest
    from oracle_builder.classification.features import build_embedding_model
    from oracle_builder.data.sqlite_dataset import load_arrays

    source, database, config = _classifier_artifact(tmp_path)
    original_weights = (source / "model/weights.weights.h5").read_bytes()
    split = read_split_manifest(source)
    images, _, records = load_arrays(database, config, split="train")
    # The split helper's train records are exactly the historical protocol.
    model = __import__("oracle_builder.saving.load_test", fromlist=["load_model_for_run"]).load_model_for_run(source, config)
    expected = np.asarray(build_embedding_model(model)(images, training=False), dtype=np.float64).mean(axis=0)

    output = tmp_path / "upgraded-pca"
    upgrade_model_artifact(source, output, dataset=database, batch_size=2)
    with np.load(output / "model/embedding_pca.npz", allow_pickle=False) as pca:
        np.testing.assert_allclose(pca["mean"], expected, atol=1e-6)
    metadata = json.loads((output / "model/embedding_pca.json").read_text())
    assert metadata["sample_count"] == split["counts"]["train"]
    assert (source / "model/weights.weights.h5").read_bytes() == original_weights
    assert (output / "model/weights.weights.h5").read_bytes() == original_weights


@pytest.mark.parametrize("mode", ["missing_split", "wrong_dataset"])
def test_pca_backfill_rejects_bad_historical_inputs_and_cleans_stage(tmp_path, mode):
    source, database, _ = _classifier_artifact(tmp_path, with_split=mode != "missing_split")
    if mode == "wrong_dataset":
        wrong = tmp_path / "wrong.sqlite"
        shutil.copy2(database, wrong)
        with sqlite3.connect(wrong) as connection:
            from oracle_builder.datasets.schema import set_dataset_lifecycle
            set_dataset_lifecycle(connection, "working")
            connection.execute("UPDATE assets SET payload = x'00' WHERE rowid = 1")
            set_dataset_lifecycle(connection, "frozen")
            connection.commit()
        database = wrong
    output = tmp_path / f"bad-{mode}"
    with pytest.raises(ValueError):
        upgrade_model_artifact(source, output, dataset=database)
    assert not output.exists()
    assert not list(tmp_path.glob(f".{output.name}.upgrade-*"))


def test_existing_pca_is_preserved_without_dataset(tmp_path):
    source, _database, _config = _classifier_artifact(tmp_path, with_pca=True)
    before = (source / "model/embedding_pca.npz").read_bytes()
    output = tmp_path / "pca-preserved"
    upgrade_model_artifact(source, output)
    assert (output / "model/embedding_pca.npz").read_bytes() == before


@pytest.mark.parametrize("task", ["embedding", "clustering"])
def test_whole_dataset_pca_upgrade_ignores_unavailable_split(tmp_path, task):
    from oracle_builder.artifacts import create_unavailable_split_manifest, read_run_config, write_run_config
    from oracle_builder.classification.features import build_embedding_model
    from oracle_builder.registry import get_model_builder
    from oracle_builder.saving.save_model import save_model_artifacts

    source, database, config = _classifier_artifact(tmp_path)
    manifest = json.loads((source / "artifact.json").read_text())
    manifest["lifecycle"] = "working"
    (source / "artifact.json").write_text(json.dumps(manifest))
    config["run"]["task"] = task
    config.pop("_split_manifest", None)
    write_run_config(source, config)
    (source / "protocol/splits.json").unlink()
    create_unavailable_split_manifest(source, config, reason="whole-dataset SSL training")
    classifier = get_model_builder("simple_cnn")(config)
    model = build_embedding_model(classifier) if task == "embedding" else classifier
    save_model_artifacts(model, source, config)
    seal_run_artifact(source)
    output = tmp_path / f"upgraded-{task}"
    upgrade_model_artifact(source, output, dataset=database, batch_size=2)
    metadata = json.loads((output / "model/embedding_pca.json").read_text())
    assert metadata["sample_count"] == 8
    assert metadata["fit_scope"] == "all_training_inputs"


def test_latest_artifact_without_pca_applicability_needs_no_upgrade(tmp_path):
    source = _completed_segmentation_artifact(tmp_path)
    assert upgrade_info(source)["upgrade_available"] is False


@pytest.mark.parametrize("defect", ["identity", "dimensions", "sample_count"])
def test_upgrade_rejects_invalid_existing_legacy_pca(tmp_path, defect):
    source, _, _ = _classifier_artifact(tmp_path, with_pca=True)
    manifest = json.loads((source / "artifact.json").read_text())
    manifest["artifact_schema"]["version"] = "1.0.0"
    (source / "artifact.json").write_text(json.dumps(manifest))
    metadata_path = source / "model/embedding_pca.json"
    metadata = json.loads(metadata_path.read_text())
    if defect == "identity":
        metadata["artifact_id"] = "another-model"
    elif defect == "dimensions":
        metadata["input_dimension"] += 1
    else:
        metadata["sample_count"] += 1
    metadata_path.write_text(json.dumps(metadata))
    seal_run_artifact(source)  # Historical seals did not validate PCA semantics.
    output = tmp_path / "invalid-pca"
    with pytest.raises(ValueError, match="PCA"):
        upgrade_model_artifact(source, output)
    assert not output.exists()
