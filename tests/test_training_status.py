import io
import json

from oracle_builder.training.callbacks import build_callbacks
from oracle_builder.training.status import RichTrainingStatusCallback, _sparkline, _trend


def test_resource_snapshot_is_sampled_and_warns_once(monkeypatch, capsys):
    import oracle_builder.training.status as status

    clock = [0.0]
    samples = []
    monkeypatch.setattr(status.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(status, "process_resource_snapshot", lambda: samples.append(1) or {
        "open_files": 90, "open_files_soft_limit": 100, "threads": 4,
    })
    callback = RichTrainingStatusCallback(phase="test", display="off")
    assert callback._status_snapshot()["resources"]["open_files"] == 90
    callback._status_snapshot()
    assert len(samples) == 1
    clock[0] = 31
    callback._status_snapshot()
    assert len(samples) == 2
    assert capsys.readouterr().err.count("open descriptors") == 1


def test_text_status_emits_one_compact_line_per_epoch_without_batch_noise():
    stream = io.StringIO()
    callback = RichTrainingStatusCallback(
        phase="SSL · BYOL", epochs=2, display="text", stream=stream
    )
    callback.set_params({"steps": 3})
    callback.on_train_begin()
    callback.on_epoch_begin(0)
    callback.on_train_batch_end(0, {"loss": 2.0, "variance_loss": 1.0})
    callback.on_train_batch_end(1, {"loss": 1.0, "variance_loss": 0.5})
    callback.on_epoch_end(0, {"loss": 1.0, "val_loss": 1.2, "accuracy": 0.8})
    callback.on_train_end()

    output = stream.getvalue()
    assert output.count("\n") == 2
    assert "epoch 1/2 started" in output
    assert "epoch 1/2 completed" in output
    assert "loss=1" in output
    assert "val_loss=1.2" in output
    assert "variance_loss" not in output


def test_supervised_callback_factory_uses_rich_status_by_default(tmp_path):
    callbacks = build_callbacks(
        {
            "training": {"epochs": 3},
            "recovery": {"enabled": False},
        },
        tmp_path,
        tmp_path / "training.sqlite",
        "run-1",
    )

    status = next(item for item in callbacks if isinstance(item, RichTrainingStatusCallback))
    assert status.phase == "Supervised training"
    assert status.epochs == 3
    assert status.display == "rich"


def test_status_retains_validation_metrics_and_metric_history_between_epochs():
    callback = RichTrainingStatusCallback(phase="Classification", epochs=3, display="off")
    callback.set_params({"steps": 2})
    callback.on_train_begin()
    callback.on_epoch_begin(0)
    callback.on_epoch_end(0, {"loss": 1.0, "val_loss": 1.2, "accuracy": 0.7, "val_accuracy": 0.6})
    callback.on_epoch_begin(1)
    callback.on_train_batch_end(0, {"loss": 0.8, "accuracy": 0.8})

    assert callback._metrics["val_loss"] == 1.2
    assert callback._metrics["val_accuracy"] == 0.6
    assert "loss" not in callback._metrics
    assert callback._history["loss"] == [1.0]


def test_status_tracks_epoch_progress_without_recording_batch_events():
    callback = RichTrainingStatusCallback(phase="Classification", epochs=1, display="off")
    callback.set_params({"steps": 100})
    callback.on_epoch_begin(0)
    for batch in range(100):
        callback.on_train_batch_end(batch, {"loss": 1})

    snapshot = callback._status_snapshot()
    assert snapshot["progress"]["completed_batches"] == 100
    assert [event["message"] for event in snapshot["events"]] == ["Training epoch started"]
    assert snapshot["history"] == []


def test_sparkline_and_direction_make_static_and_changing_metrics_visible():
    assert _sparkline([0.5, 0.5, 0.5]) == "▅▅▅"
    assert _trend([0.5, 0.5]) == "→"
    assert _trend([0.5, 0.6]) == "↗"
    assert _trend([0.6, 0.5]) == "↘"


def test_rich_board_displays_completed_epoch_and_validation_metrics():
    callback = RichTrainingStatusCallback(phase="SSL", epochs=1, display="off")
    callback._latest_validation = {"val_loss": 1.3, "val_accuracy": 0.6}
    callback._last_completed_epoch_metrics = {"loss": 1.1, "val_loss": 1.3}

    board = callback._board()
    metrics = board.renderable.renderables[2]

    assert len(metrics.rows) == 2
    assert metrics.row_styles == ["", "on grey15"]


def test_status_exposes_post_epoch_analysis_progress():
    callback = RichTrainingStatusCallback(phase="Classification", epochs=1, display="off")
    callback.begin_post_epoch_analysis("train", total_batches=20)
    callback.update_post_epoch_analysis(5)

    assert "Post-epoch analysis" in callback._external_summary()
    assert "5/20 batches" in callback._external_summary()

    callback.end_post_epoch_analysis()
    assert callback._external_summary() is None


def test_status_writes_versioned_atomic_web_snapshot_with_epoch_metrics_only(tmp_path):
    status_path = tmp_path / "training-status.json"
    callback = RichTrainingStatusCallback(
        phase="Classification",
        epochs=2,
        display="off",
        status_path=status_path,
        status_interval_seconds=0,
    )
    callback.set_params({"steps": 4, "epochs": 2})
    callback.on_train_begin()
    callback.on_epoch_begin(0)
    callback.on_train_batch_end(0, {"loss": 1.2, "accuracy": 0.6})
    callback.begin_post_epoch_analysis("validation", total_batches=3)

    snapshot = json.loads(status_path.read_text())
    assert snapshot["schema_version"] == 1
    assert snapshot["phase"] == "Classification"
    assert snapshot["phase_id"] == "supervised"
    assert snapshot["progress"] == {
        "epoch": 1,
        "total_epochs": 2,
        "completed_epochs": None,
        "completed_batches": 1,
        "total_batches": 4,
    }
    assert "current_batch" not in snapshot["metrics"]
    assert "current_epoch_history" not in snapshot["metrics"]
    assert snapshot["metrics"]["validation"] == {}
    assert snapshot["external_analysis"]["phase"] == "rich metrics: validation"
    callback.on_epoch_end(0, {"loss": 1.0, "val_loss": 1.1})
    completed = json.loads(status_path.read_text())
    assert completed["metrics"]["last_completed_epoch"] == {"loss": 1.0, "val_loss": 1.1}
    assert completed["metrics"]["last_completed_epoch"]["val_loss"] == 1.1
    assert completed["metrics"]["history"]["loss"] == [1.0]


def test_ssl_status_exposes_machine_phase_and_method(tmp_path):
    path = tmp_path / "training-status.json"
    callback = RichTrainingStatusCallback(phase="SSL · SIMCLR", phase_id="self_supervised", method="simclr", display="off", status_path=path)
    callback.on_train_begin()
    payload = json.loads(path.read_text())
    assert payload["phase_id"] == "self_supervised"
    assert payload["method"] == "simclr"



def test_status_publishes_the_sealed_dashboard_watchlist(tmp_path):
    status_path = tmp_path / "training-status.json"
    callback = RichTrainingStatusCallback(
        phase="Classification",
        display="off",
        status_path=status_path,
        monitoring={"target_enabled": True, "target_metric": "val_macro_f1", "target_value": 0.9},
    )
    callback.on_train_begin()

    assert json.loads(status_path.read_text())["watchlist"] == {
        "target_enabled": True,
        "target_metric": "val_macro_f1",
        "target_value": 0.9,
    }


def test_resumed_epoch_preserves_its_number_and_timing():
    callback = RichTrainingStatusCallback(phase="Classification", epochs=10, display="off")
    callback.set_params({"steps": 5})
    callback.on_train_begin()
    callback.on_epoch_begin(7)
    callback.on_train_batch_end(0, {"loss": 5.0})
    callback.on_epoch_end(7, {"loss": 2.0})
    callback.on_epoch_begin(8)
    snapshot = callback._status_snapshot()
    assert snapshot["progress"]["completed_epochs"] == 8
    assert snapshot["timing"]["completed_epoch_count"] == 1
    assert snapshot["history"] == [{"epoch": 8, "loss": 2.0,
                                    "epoch_seconds": snapshot["timing"]["completed_epoch_seconds"]}]
    assert snapshot["timing"]["mean_epoch_seconds"] == snapshot["timing"]["completed_epoch_seconds"]
