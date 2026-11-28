"""Leakage-prevention checks: what the selector can see at runtime and how data is split."""
import numpy as np

from src.data.partition import stratified_partition
from src.pipeline import feature_matrix
from src.scheduler.dataset import _split_seed
from src.scheduler.features import ALL_FEATURES, probe_features
from src.utils.config import load_config


def _rows(y, correct):
    rng = np.random.default_rng(0)
    n = len(y)
    return {"env": rng.random((n, 3)).astype(np.float32), "probe": rng.random((n, 3)).astype(np.float32),
            "y": y, "correct": correct, "deadline": np.full(n, 2.0), "threads": np.full(n, 4)}


def test_features_do_not_depend_on_labels_or_correctness():
    y = np.arange(20) % 10
    a = feature_matrix(_rows(y, np.zeros((20, 3))))
    b = feature_matrix(_rows((y + 3) % 10, np.ones((20, 3))))
    assert np.array_equal(a, b)
    assert a.shape[1] == len(ALL_FEATURES)


def test_probe_features_use_only_light_logits():
    # features are a function of the light model's logits alone
    lg = np.random.default_rng(1).normal(size=(5, 10)).astype(np.float32)
    assert np.allclose(probe_features(lg), probe_features(lg.copy()))


def test_train_side_partitions_are_disjoint_on_cifar_sized_labels():
    cfg = load_config("quick")
    y = np.repeat(np.arange(10), 5000)
    parts = stratified_partition(y, cfg["data"]["partition_sizes"], cfg["seeds"]["partition_seed"])
    seen = set()
    for idx in parts.values():
        s = set(idx.tolist())
        assert not (seen & s)
        seen |= s
    assert len(parts["sched_train"]) == 4000 and len(parts["sched_val"]) == 1000


def test_corruption_streams_differ_between_partitions():
    cfg = load_config("quick")
    seeds = {_split_seed(cfg, s) for s in ("sched_train", "sched_val", "test")}
    assert len(seeds) == 3


def test_selector_and_baseline_tuning_never_reference_test_split():
    """Static check: tuning code paths only build sched_* records."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    sel = (root / "scripts" / "train_selector.py").read_text()
    assert '"test"' not in sel
    ev = (root / "scripts" / "evaluate_system.py").read_text()
    tune_block = ev.split('if args.stage == "tune":')[1].split("return")[0]
    assert '"sched_val"' in tune_block and '"test"' not in tune_block
