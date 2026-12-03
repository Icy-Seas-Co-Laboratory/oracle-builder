from __future__ import annotations

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from oracle_builder.inference.batching import AdaptiveInference, posthoc_batch_size


def _oom():
    return tf.errors.ResourceExhaustedError(None, None, "OOM when allocating tensor on GPU")


def test_posthoc_start_is_bounded_by_export_training_and_default():
    assert posthoc_batch_size({}) == 32
    assert posthoc_batch_size({"data": {"batch_size": 8}}) == 8
    assert posthoc_batch_size({"output": {"intermediate_artifacts": {"batch_size": 4}}}) == 4
    assert posthoc_batch_size({"data": {"batch_size": 256}, "output": {"intermediate_artifacts": {"batch_size": 256}}}) == 32
    with pytest.raises(ValueError):
        posthoc_batch_size({"data": {"batch_size": 0}})


def test_late_oom_retries_uncommitted_rows_in_order_and_retains_reduced_size():
    retries = []
    inference = AdaptiveInference(8, on_retry=retries.append)
    calls = []

    def predict(inputs):
        images, metadata = inputs["image"], inputs["metadata"]
        calls.append((int(images[0, 0]), len(images)))
        if images[0, 0] >= 8 and len(images) > 2:
            raise _oom()
        np.testing.assert_array_equal(metadata, images + 100)
        return images.copy()

    images = np.arange(19).reshape(-1, 1)
    outputs = list(inference.batches({"image": images, "metadata": images + 100}, predict))
    np.testing.assert_array_equal(np.concatenate([values for _, values in outputs]), images)
    assert [(part.start, part.stop) for part, _ in outputs] == [(0, 8), (8, 10), (10, 12), (12, 14), (14, 16), (16, 18), (18, 19)]
    assert calls[:4] == [(0, 8), (8, 8), (8, 4), (8, 2)]
    assert [row["batch_size"] for row in retries] == [4, 2]
    assert all(row["batch_offset"] == 8 for row in retries)
    calls.clear()
    list(inference.batches({"image": images[:5], "metadata": images[:5] + 100}, predict))
    assert [count for _, count in calls] == [2, 2, 1]


def test_cpu_fallback_is_retained_for_later_batches():
    inference = AdaptiveInference(2)
    devices = []

    def predict(values):
        devices.append(inference.device)
        if inference.device is None:
            raise _oom()
        return np.asarray(tf.identity(values))

    values = np.arange(3)
    outputs = list(inference.batches(values, predict))
    np.testing.assert_array_equal(np.concatenate([value for _, value in outputs]), values)
    assert devices == [None, None, "/CPU:0", "/CPU:0", "/CPU:0"]
    assert inference.summary() == {"initial_batch_size": 2, "batch_size": 1, "device": "/CPU:0", "oom_retries": 2}


def test_host_array_allocation_failure_also_reduces_the_batch():
    inference = AdaptiveInference(4)

    def predict(values):
        if len(values) > 2:
            raise MemoryError("unable to allocate host output")
        return values.copy()

    values = np.arange(5)
    outputs = list(inference.batches(values, predict))
    np.testing.assert_array_equal(np.concatenate([value for _, value in outputs]), values)
    assert inference.batch_size == 2
    assert inference.retries == 1


def test_persistent_oom_has_a_bounded_actionable_failure():
    inference = AdaptiveInference(4)
    calls = []

    def predict(values):
        calls.append((len(values), inference.device))
        raise _oom()

    with pytest.raises(RuntimeError, match="batch size 1 on CPU.*Completed split caches"):
        list(inference.batches(np.arange(4), predict))
    assert calls == [(4, None), (2, None), (1, None), (1, "/CPU:0")]


@pytest.mark.parametrize("failure", [ValueError("bad data"), tf.errors.ResourceExhaustedError(None, None, "disk quota exhausted")])
def test_unrelated_failures_propagate_without_retry(failure):
    inference = AdaptiveInference(8)

    def predict(values):
        raise failure

    with pytest.raises(type(failure)) as caught:
        list(inference.batches(np.arange(8), predict))
    assert caught.value is failure
    assert inference.retries == 0
