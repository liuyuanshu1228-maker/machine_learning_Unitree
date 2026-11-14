import numpy as np
import pytest
import torch

from src.data.partition import (check_disjoint, load_partitions, save_partitions,
                                stratified_partition, subsample)
from src.data.transforms import augment, channel_stats, to_tensor


@pytest.fixture
def labels():
    return np.repeat(np.arange(10), 100)  # 1,000 samples, 100 per class


def test_partitions_disjoint_and_sized(labels):
    sizes = {"train": 600, "val": 100, "sched_train": 100, "sched_val": 100}
    parts = stratified_partition(labels, sizes, seed=0)
    check_disjoint(parts)
    for k, n in sizes.items():
        assert len(parts[k]) == n
        assert np.all(np.bincount(labels[parts[k]], minlength=10) == n // 10)


def test_partitions_deterministic(labels):
    sizes = {"a": 500, "b": 200}
    p1 = stratified_partition(labels, sizes, seed=3)
    p2 = stratified_partition(labels, sizes, seed=3)
    p3 = stratified_partition(labels, sizes, seed=4)
    assert all(np.array_equal(p1[k], p2[k]) for k in sizes)
    assert not np.array_equal(p1["a"], p3["a"])


def test_overlap_detected():
    with pytest.raises(AssertionError):
        check_disjoint({"a": np.array([1, 2, 3]), "b": np.array([3, 4])})


def test_too_large_partition_rejected(labels):
    with pytest.raises(ValueError):
        stratified_partition(labels, {"a": 1010}, seed=0)


def test_partition_roundtrip(tmp_path, labels):
    parts = stratified_partition(labels, {"a": 100}, seed=0)
    save_partitions(parts, tmp_path / "p.json")
    assert np.array_equal(load_partitions(tmp_path / "p.json")["a"], parts["a"])


def test_subsample_is_subset(labels):
    idx = np.arange(1000)
    sub = subsample(idx, labels, 200, seed=0)
    assert len(sub) == 200 and set(sub) <= set(idx)


def test_normalisation_and_augment_shapes():
    x = np.random.default_rng(0).integers(0, 256, (8, 32, 32, 3), dtype=np.uint8)
    mean, std = channel_stats(x)
    t = to_tensor(x, mean, std)
    assert t.shape == (8, 3, 32, 32)
    assert abs(float(t.mean())) < 0.1
    g = torch.Generator().manual_seed(0)
    a = augment(t, g)
    assert a.shape == t.shape
    # same seed -> identical augmentation (needed for exact training resumption)
    b = augment(t, torch.Generator().manual_seed(0))
    assert torch.equal(a, b)
