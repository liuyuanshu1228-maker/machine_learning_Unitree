"""Verify the CIFAR-10 archive, build leakage-safe partitions and train-only statistics.

Usage: python scripts/prepare_data.py --mode quick
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.cifar import load_cifar10  # noqa: E402
from src.data.partition import (check_disjoint, save_partitions, stratified_partition,  # noqa: E402
                                subsample)
from src.data.transforms import channel_stats  # noqa: E402
from src.utils.common import p  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="quick")
    cfg = load_config(ap.parse_args().mode)
    raw = load_cifar10(p(cfg, "data_dir"), cfg["data"]["archive_md5"])
    seed = cfg["seeds"]["partition_seed"]
    parts = stratified_partition(raw["y_train"], cfg["data"]["partition_sizes"], seed)
    parts["train"] = subsample(parts["train"], raw["y_train"], cfg["data"]["train_subset"], seed)
    test_idx = np.arange(len(raw["y_test"]))
    parts["test"] = subsample(test_idx, raw["y_test"], cfg["data"]["test_subset"], seed)
    check_disjoint({k: v for k, v in parts.items() if k != "test"})  # test is a separate source
    out = p(cfg, "results_dir")
    save_partitions(parts, out / "partitions.json")
    mean, std = channel_stats(raw["x_train"][parts["train"]])
    (out / "data_stats.json").write_text(json.dumps(
        {"mean": mean.tolist(), "std": std.tolist(), "computed_on": "train partition only",
         "sizes": {k: int(len(v)) for k, v in parts.items()}}, indent=2))
    print({k: len(v) for k, v in parts.items()}, "mean", mean.round(4), "std", std.round(4))


if __name__ == "__main__":
    main()
