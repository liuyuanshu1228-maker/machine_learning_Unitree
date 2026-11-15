"""Train one perception model tier, resumably, within a wall-clock budget per call.

Usage (repeat until it prints status=done):
    python scripts/train.py --mode quick --tier light --max-seconds 150
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.zoo import build_model  # noqa: E402
from src.training.trainer import export_best, train_chunk  # noqa: E402
from src.utils.common import load_split_data, p  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="quick")
    ap.add_argument("--tier", required=True, choices=["light", "medium", "heavy"])
    ap.add_argument("--max-seconds", type=float, default=150.0)
    args = ap.parse_args()
    cfg = load_config(args.mode)
    torch.set_num_threads(cfg["training"]["num_threads"])
    seed = cfg["seeds"]["train_seed"]
    set_seed(seed)
    d = load_split_data(cfg)
    data = {"x_train": d["x_train"], "y_train": d["y_train"], "x_val": d["x_val"],
            "y_val": d["y_val"], "mean": d["mean"], "std": d["std"]}
    model = build_model(cfg["models"][args.tier])
    art = p(cfg, "artifacts_dir")
    res = train_chunk(model, data, cfg["training"], cfg["training"]["epochs"][args.tier], seed,
                      art / "checkpoints" / f"{args.tier}.ckpt", args.max_seconds)
    last = res["history"][-1] if res["history"] else None
    print(f"tier={args.tier} status={res['status']} epoch={res['epoch']} batch={res['batch']} last={json.dumps(last)}")
    if res["status"] == "done":
        meta = export_best(art / "checkpoints" / f"{args.tier}.ckpt", model,
                           art / "models" / f"{args.tier}.pt",
                           p(cfg, "results_dir") / "training" / f"{args.tier}_history.json")
        print(f"exported best epoch {meta['best_epoch']} val_acc={meta['best_val_acc']:.4f} "
              f"train_wall_s={meta['train_wall_seconds']:.0f}")


if __name__ == "__main__":
    main()
