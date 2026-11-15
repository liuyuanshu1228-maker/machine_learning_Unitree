"""Day 02: evaluate trained perception models on the clean test partition.

Outputs (results/<mode>/baselines/): model_metrics.csv, confusion_<tier>.json,
reliability_<tier>.json; figures: training curves, confusion matrices, reliability,
complexity vs accuracy, accuracy vs latency (4 threads).

Usage: python scripts/evaluate_models.py --mode quick
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.plotting import TIER_COLORS, plt, save, setup  # noqa: E402
from src.benchmarking.latency import measure_model_latency, summarise  # noqa: E402
from src.data.cifar import CLASSES  # noqa: E402
from src.data.transforms import to_tensor  # noqa: E402
from src.evaluation.metrics import classification_report, reliability_curve, softmax  # noqa: E402
from src.models.zoo import TIERS, count_parameters, serialized_size_bytes  # noqa: E402
from src.training.trainer import predict_logits  # noqa: E402
from src.utils.common import load_split_data, load_trained_models, p  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="quick")
    cfg = load_config(ap.parse_args().mode)
    setup()
    d = load_split_data(cfg)
    models = load_trained_models(cfg)
    res_dir = p(cfg, "results_dir") / "baselines"
    fig_dir = p(cfg, "figures_dir") / "day02"
    res_dir.mkdir(parents=True, exist_ok=True)
    bench = cfg["benchmark"]
    lat_inputs = to_tensor(d["x_test"][:200], d["mean"], d["std"])
    rows = []
    for tier in TIERS:
        torch.set_num_threads(cfg["training"]["num_threads"])
        logits = predict_logits(models[tier], d["x_test"], d["mean"], d["std"])
        rep = classification_report(logits, d["y_test"])
        hist = json.loads((p(cfg, "results_dir") / "training" / f"{tier}_history.json").read_text())
        lat = summarise(measure_model_latency(models[tier], lat_inputs, threads=4,
                                              warmup=bench["warmup"], repeats=bench["repeats"]))
        rows.append({
            "tier": tier, "arch": cfg["models"][tier]["arch"], "width": cfg["models"][tier]["width"],
            "params": count_parameters(models[tier]),
            "size_mb": serialized_size_bytes(models[tier]) / 1e6,
            **{k: v for k, v in rep.items() if k != "confusion"},
            "best_epoch": hist["best_epoch"], "best_val_acc": hist["best_val_acc"],
            "train_wall_s": hist["train_wall_seconds"],
            "latency_median_ms_t4": lat["median_ms"], "latency_p95_ms_t4": lat["p95_ms"],
        })
        (res_dir / f"confusion_{tier}.json").write_text(json.dumps(rep["confusion"]))
        rel = reliability_curve(softmax(logits), d["y_test"])
        (res_dir / f"reliability_{tier}.json").write_text(json.dumps(rel))
    df = pd.DataFrame(rows)
    df.to_csv(res_dir / "model_metrics.csv", index=False)
    print(df.drop(columns=["arch"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # --- training curves
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for tier in TIERS:
        h = json.loads((p(cfg, "results_dir") / "training" / f"{tier}_history.json").read_text())["history"]
        ep = [r["epoch"] for r in h]
        c = TIER_COLORS[tier]
        axes[0].plot(ep, [r["train_loss"] for r in h], "--", color=c, label=f"{tier} train")
        axes[0].plot(ep, [r["val_loss"] for r in h], "-", color=c, label=f"{tier} val")
        axes[1].plot(ep, [r["train_acc"] for r in h], "--", color=c)
        axes[1].plot(ep, [r["val_acc"] for r in h], "-", color=c, label=tier)
    axes[0].set(xlabel="epoch", ylabel="cross-entropy", title="Loss (dashed: train, augmented)")
    axes[1].set(xlabel="epoch", ylabel="accuracy", title="Accuracy (solid: validation)")
    axes[0].legend(ncol=1, fontsize=7)
    save(fig, fig_dir / "training_curves.png")

    # --- confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, tier in zip(axes, TIERS):
        cm = np.array(json.loads((res_dir / f"confusion_{tier}.json").read_text()), dtype=float)
        cm = cm / cm.sum(1, keepdims=True)
        ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(10), CLASSES, rotation=90, fontsize=6)
        ax.set_yticks(range(10), CLASSES, fontsize=6)
        ax.set_title(f"{tier} (row-normalised)")
        ax.grid(False)
    save(fig, fig_dir / "confusion_matrices.png")

    # --- reliability diagrams
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    for tier in TIERS:
        rel = json.loads((res_dir / f"reliability_{tier}.json").read_text())
        conf = [r[0] for r in rel if r[2] > 0]
        acc = [r[1] for r in rel if r[2] > 0]
        ece = df.loc[df.tier == tier, "ece"].item()
        ax.plot(conf, acc, "o-", ms=3, color=TIER_COLORS[tier], label=f"{tier} (ECE {ece:.3f})")
    ax.set(xlabel="mean confidence", ylabel="accuracy", title="Reliability (clean test)")
    ax.legend()
    save(fig, fig_dir / "reliability_clean.png")

    # --- complexity and latency vs accuracy
    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    for _, r in df.iterrows():
        c = TIER_COLORS[r.tier]
        axes[0].scatter(r.params / 1e6, r.accuracy, color=c, s=40)
        axes[0].annotate(r.tier, (r.params / 1e6, r.accuracy), xytext=(4, -10), textcoords="offset points")
        axes[1].errorbar(r.latency_median_ms_t4, r.accuracy, fmt="o", color=c,
                         xerr=[[0], [r.latency_p95_ms_t4 - r.latency_median_ms_t4]])
        axes[1].annotate(r.tier, (r.latency_median_ms_t4, r.accuracy), xytext=(4, -10), textcoords="offset points")
    axes[0].set(xscale="log", xlabel="parameters (M, log)", ylabel="clean test accuracy", title="Complexity vs accuracy")
    axes[1].set(xlabel="batch-1 latency, 4 threads (ms; bar to P95)", ylabel="clean test accuracy",
                title="Latency vs accuracy")
    save(fig, fig_dir / "complexity_latency_vs_accuracy.png")


if __name__ == "__main__":
    main()
