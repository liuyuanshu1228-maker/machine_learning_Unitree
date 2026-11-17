"""Day 03: measure batch-1 latency of each model under each CPU thread budget.

Real hardware measurements. Saves raw samples (artifacts/<mode>/latency/<tier>_t<T>.npy)
and a summary (results/<mode>/benchmark/latency_summary.csv).

Usage: python scripts/benchmark_latency.py --mode quick
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.benchmarking.latency import measure_model_latency, summarise  # noqa: E402
from src.data.transforms import to_tensor  # noqa: E402
from src.models.zoo import TIERS  # noqa: E402
from src.utils.common import load_split_data, load_trained_models, p  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="quick")
    cfg = load_config(ap.parse_args().mode)
    b = cfg["benchmark"]
    d = load_split_data(cfg)
    models = load_trained_models(cfg)
    # Real test images as inputs (latency of a dense CNN should not depend on content;
    # using real images avoids any special-casing of random/zero inputs).
    x = to_tensor(d["x_test"][:256], d["mean"], d["std"])
    out_dir = p(cfg, "artifacts_dir") / "latency"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    # Interleave thread settings and tiers to spread slow drifts (thermal, background load)
    # across conditions instead of confounding them with one tier.
    for rep in range(2):
        for t in b["thread_settings"]:
            for tier in TIERS:
                lat = measure_model_latency(models[tier], x, threads=t, warmup=b["warmup"],
                                            repeats=b["repeats"] // 2)
                f = out_dir / f"{tier}_t{t}.npy"
                prev = np.load(f) if (rep == 1 and f.exists()) else np.empty(0)
                np.save(f, np.concatenate([prev, lat]))
    for t in b["thread_settings"]:
        for tier in TIERS:
            s = summarise(np.load(out_dir / f"{tier}_t{t}.npy"))
            rows.append({"tier": tier, "threads": t, **s})
    df = pd.DataFrame(rows)
    res = p(cfg, "results_dir") / "benchmark"
    res.mkdir(parents=True, exist_ok=True)
    df.to_csv(res / "latency_summary.csv", index=False)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
