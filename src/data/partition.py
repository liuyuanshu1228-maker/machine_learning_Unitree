"""Deterministic, stratified, disjoint data partitions (leakage control)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TRAIN_SIDE = ("train", "val", "sched_train", "sched_val")


def stratified_partition(labels: np.ndarray, sizes: dict[str, int], seed: int) -> dict[str, np.ndarray]:
    """Split indices of ``labels`` into disjoint, class-stratified partitions.

    Each partition receives ``size // n_classes`` samples per class (sizes must be
    divisible by the number of classes). Order of ``sizes`` is the allocation order.
    """
    labels = np.asarray(labels)
    classes = np.unique(labels)
    k = len(classes)
    for name, n in sizes.items():
        if n % k:
            raise ValueError(f"size of {name} ({n}) must be divisible by {k} classes")
    rng = np.random.default_rng(seed)
    per_class = {c: rng.permutation(np.flatnonzero(labels == c)) for c in classes}
    cursor = {c: 0 for c in classes}
    out: dict[str, np.ndarray] = {}
    for name, n in sizes.items():
        take = n // k
        parts = []
        for c in classes:
            idx = per_class[c][cursor[c]: cursor[c] + take]
            if len(idx) < take:
                raise ValueError(f"not enough samples of class {c} for partition {name}")
            parts.append(idx)
            cursor[c] += take
        out[name] = np.sort(np.concatenate(parts))
    return out


def subsample(idx: np.ndarray, labels: np.ndarray, n: int | None, seed: int) -> np.ndarray:
    """Stratified subsample of ``idx`` (used by smoke mode); ``None`` keeps all."""
    if n is None or n >= len(idx):
        return idx
    sub = stratified_partition(labels[idx], {"s": n - n % len(np.unique(labels[idx]))}, seed)["s"]
    return idx[sub]


def check_disjoint(parts: dict[str, np.ndarray]) -> None:
    names = list(parts)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = np.intersect1d(parts[a], parts[b])
            if len(inter):
                raise AssertionError(f"partitions {a} and {b} overlap in {len(inter)} indices")


def save_partitions(parts: dict[str, np.ndarray], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({k: v.tolist() for k, v in parts.items()}))


def load_partitions(path: str | Path) -> dict[str, np.ndarray]:
    return {k: np.asarray(v, dtype=np.int64) for k, v in json.loads(Path(path).read_text()).items()}
