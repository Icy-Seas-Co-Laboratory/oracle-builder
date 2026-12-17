import numpy as np
import pytest

from oracle_builder.data import channels
from oracle_builder.data.channels import derive_channels_numpy, resolve_channel_names


def test_registry_has_stable_explicit_channel_order():
    settings = {"channels": ["intensity", "gx", "foreground_mask", "foreground_distance"]}
    assert resolve_channel_names(settings) == settings["channels"]
    image = np.zeros((9, 9), dtype="float32")
    image[2:7, 2:7] = 1
    output = derive_channels_numpy(image, settings)
    assert output.shape == (9, 9, 4)
    assert output[4, 4, 2] == 1
    assert output[4, 4, 3] > output[2, 2, 3]


def test_registry_supports_new_derivatives_and_provided_foreground_mask():
    image = np.zeros((11, 11), dtype="float32")
    image[:, 5:] = 1
    mask = np.zeros_like(image); mask[3:8, 3:8] = 1
    settings = {"derived_channels": {"gx": True, "gy": True, "gaussian_blur": True, "laplacian": True, "foreground_mask": True, "foreground_distance": True}}
    output = derive_channels_numpy(image, settings, foreground_mask=mask)
    assert output.shape[-1] == 7
    assert np.array_equal(output[..., 5], mask)
    assert np.all((output >= 0) & (output <= 1))


def test_numpy_selective_channels_match_full_derivation(monkeypatch):
    image = np.random.default_rng(0).random((8, 11), dtype=np.float32)
    mask = image > 0.7
    settings = {"channels": ["foreground_mask", "intensity", "gradient_magnitude"]}
    all_names = channels.CHANNEL_ORDER
    full = derive_channels_numpy(image, {"channels": all_names}, foreground_mask=mask)
    indices = [all_names.index(name) for name in settings["channels"]]

    def unused(*args, **kwargs):
        pytest.fail("Computed an unrequested channel")

    for name in ("_blur_numpy", "_laplacian_numpy", "_foreground_distance_numpy", "_signed_feature"):
        monkeypatch.setattr(channels, name, unused)
    selected = derive_channels_numpy(image, settings, foreground_mask=mask)
    np.testing.assert_array_equal(selected, full[..., indices])

    monkeypatch.setattr(channels.np, "gradient", unused)
    expected = np.stack((mask, image, image), axis=-1)
    supplied = derive_channels_numpy(image, settings, foreground_mask=mask, gradient_magnitude=image)
    np.testing.assert_array_equal(supplied, expected)


def test_tensor_selective_channels_match_full_derivation(monkeypatch):
    tf = pytest.importorskip("tensorflow")
    image = tf.constant(np.random.default_rng(0).random((2, 8, 11, 1), dtype=np.float32))
    names = ["foreground_mask", "intensity", "gradient_magnitude"]
    all_names = channels.CHANNEL_ORDER
    full = channels.derive_channels_tensor(image, {"channels": all_names}).numpy()

    def unused(*args, **kwargs):
        pytest.fail("Computed an unrequested channel")

    monkeypatch.setattr(channels, "_gaussian_blur_tensor", unused)
    monkeypatch.setattr(channels, "_signed_tensor", unused)
    monkeypatch.setattr(tf, "numpy_function", unused)
    selected = channels.derive_channels_tensor(image, {"channels": names}).numpy()
    np.testing.assert_array_equal(selected, full[..., [all_names.index(name) for name in names]])


def test_tensor_derivation_operates_after_augmentation_and_matches_contract():
    tf = pytest.importorskip("tensorflow")
    from oracle_builder.data.channels import derive_channels_tensor
    settings = {"channels": ["intensity", "gradient_magnitude", "gx", "gy", "local_contrast"]}
    image = tf.constant(np.pad(np.ones((1, 4, 4, 1), np.float32), ((0, 0), (2, 2), (2, 2), (0, 0))))
    output = derive_channels_tensor(image, settings).numpy()
    assert output.shape == (1, 8, 8, 5)
    assert output[..., 1].max() > 0
