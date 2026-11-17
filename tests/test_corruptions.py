import numpy as np
import pytest

from src.corruptions.corruptions import CORRUPTIONS, condition_list, corrupt


@pytest.fixture
def images():
    rng = np.random.default_rng(0)
    return rng.integers(40, 216, (6, 32, 32, 3), dtype=np.uint8)


@pytest.mark.parametrize("name", CORRUPTIONS)
@pytest.mark.parametrize("sev", [1, 3, 5])
def test_shape_dtype_and_determinism(images, name, sev):
    a = corrupt(images, name, sev, seed=7)
    b = corrupt(images, name, sev, seed=7)
    assert a.shape == images.shape and a.dtype == np.uint8
    assert np.array_equal(a, b)
    assert not np.array_equal(a, images)


@pytest.mark.parametrize("name", CORRUPTIONS)
def test_severity_increases_distortion(images, name):
    d = [np.abs(corrupt(images, name, s, seed=1).astype(float) - images).mean() for s in (1, 5)]
    assert d[1] > d[0]


def test_low_light_darkens(images):
    assert corrupt(images, "low_light", 5, 0).mean() < images.mean() * 0.5


def test_contrast_reduces_std(images):
    assert corrupt(images, "contrast", 5, 0).std() < images.std()


def test_occlusion_fraction(images):
    out = corrupt(images, "occlusion", 3, 0)
    changed = (out != images).any(axis=-1).mean()
    assert 0.2 < changed <= 0.31  # ~30% area; a few pixels may already equal 128


def test_clean_is_identity_copy(images):
    out = corrupt(images, "clean", 0, 0)
    assert np.array_equal(out, images) and out is not images


def test_input_not_modified(images):
    before = images.copy()
    corrupt(images, "occlusion", 5, 0)
    assert np.array_equal(images, before)


def test_invalid_inputs():
    x = np.zeros((1, 32, 32, 3), np.uint8)
    with pytest.raises(ValueError):
        corrupt(x, "snow", 1, 0)
    with pytest.raises(ValueError):
        corrupt(x, "gaussian_noise", 6, 0)
    with pytest.raises(ValueError):
        corrupt(x.astype(np.float32), "contrast", 1, 0)


def test_condition_list():
    conds = condition_list(["a", "b"], [1, 3])
    assert conds[0] == ("clean", 0) and len(conds) == 5
