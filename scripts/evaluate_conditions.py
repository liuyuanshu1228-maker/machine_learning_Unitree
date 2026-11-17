"""Day 03: per-sample predictions of every model under every corruption condition.

For each partition in {sched_train, sched_val, test} and each condition (clean + 5 types
x 5 severities), saves float16 logits of all three models to
artifacts/<mode>/preds/<split>/<condition>.npz. Resumable: finished files are skipped,
and the script stops cleanly before --max-seconds.

Corruption seeds differ per partition so that test corruptions are not identical draws
to the ones the selector was trained on.

Usage: python scripts/evaluate_conditions.py --mode quick --max-seconds 150
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.corruptions.corruptions import condition_list, condition_name, corrupt  # noqa: E402
from src.models.zoo import TIERS  # noqa: E402
from src.training.trainer import predict_logits  # noqa: E402
from src.utils.common import load_split_data, load_trained_models, p  # noqa: E402
from src.utils.config import load_config  # noqa: E402

SPLITS = {"sched_train": 0, "sched_val": 1, "test": 2}


def split_seed(cfg: dict, split: str) -> int:
    return cfg["corruptions"]["seed"] + 1000 * SPLITS[split]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="quick")
    ap.add_argument("--max-seconds", type=float, default=150.0)
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_config(args.mode)
    torch.set_num_threads(cfg["training"]["num_threads"])
    d = load_split_data(cfg)
    models = load_trained_models(cfg)
    c = cfg["corruptions"]
    conds = condition_list(c["types"], c["severities"])
    root = p(cfg, "artifacts_dir") / "preds"
    todo = [(s, n, sev) for s in SPLITS for (n, sev) in conds
            if not (root / s / f"{condition_name(n, sev)}.npz").exists()]
    done = 0
    for split, name, sev in todo:
        if time.time() - t0 > args.max_seconds:
            break
        xc = corrupt(d[f"x_{split}"], name, sev, split_seed(cfg, split))
        out = {"y": d[f"y_{split}"], "idx": d[f"idx_{split}"]}
        for tier in TIERS:
            out[f"logits_{tier}"] = predict_logits(models[tier], xc, d["mean"], d["std"]).astype(np.float16)
        f = root / split / f"{condition_name(name, sev)}.npz"
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f.with_suffix(".tmp.npz"), **out)
        f.with_suffix(".tmp.npz").replace(f)
        done += 1
    remaining = len(todo) - done
    print(f"evaluated {done} (split, condition) pairs; remaining {remaining}; {time.time() - t0:.0f}s")
    print("status=" + ("done" if remaining == 0 else "paused"))


if __name__ == "__main__":
    main()
