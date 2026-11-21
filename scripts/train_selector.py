"""Day 04: build selector training data, train and compare selector variants.

Uses ONLY sched_train (fitting) and sched_val (early stopping / model choice).
The test partition is not touched here.

Outputs
  artifacts/<mode>/selector/  trained models + standardiser
  results/<mode>/scheduler/   overheads.json, dataset_summary.json, arch_comparison.csv,
                              selector_val_decisions.csv, chosen.json
  figures/<mode>/day04/       training curves, calibration of p_hat, utility comparison

Usage: python scripts/train_selector.py --mode quick
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.plotting import TIER_COLORS, plt, save, setup  # noqa: E402
from src.evaluation.metrics import expected_calibration_error  # noqa: E402
from src.evaluation.system_eval import Overheads, draw_latencies, end_to_end, score, summarise  # noqa: E402
from src.models.zoo import TIERS  # noqa: E402
from src.pipeline import (budgets, feature_matrix, latency_samples, measure_overheads,  # noqa: E402
                          seen_conditions, selector_latency_model, true_latency)
from src.scheduler.dataset import build_records, expand_budgets  # noqa: E402
from src.scheduler.features import ALL_FEATURES, Standardiser  # noqa: E402
from src.scheduler.selector import MLP, DecomposedSelector, DirectSelector, predict, train_mlp  # noqa: E402
from src.scheduler.utility import realised_utility  # noqa: E402
from src.utils.common import load_split_data, p  # noqa: E402
from src.utils.config import load_config  # noqa: E402

ARCHS = {"linear": [], "mlp32": [32], "mlp64x2": [64, 64], "mlp128x3": [128, 128, 128]}
CORR_IDX = list(range(6))            # env + confidence features (budget-independent)
DIRECT_IDX = list(range(9))          # + deadline, threads, probe latency


class Paused(Exception):
    pass


def fit_or_load(path: Path, model, t0: float, max_seconds: float, **kw) -> dict:
    """Train ``model`` (or load it if ``path`` exists) and return its history. Lets the
    script resume across short command windows without retraining finished models."""
    hpath = path.with_suffix(".json")
    if path.exists() and hpath.exists():
        model.load_state_dict(torch.load(path))
        return json.loads(hpath.read_text())
    if time.time() - t0 > max_seconds:
        raise Paused
    h = train_mlp(model, **kw)
    torch.save(model.state_dict(), path)
    hpath.write_text(json.dumps(h))
    return h


def binary_ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    return expected_calibration_error(np.stack([1 - p, p], 1), y.astype(int), bins)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="quick")
    ap.add_argument("--max-seconds", type=float, default=140.0)
    args = ap.parse_args()
    cfg = load_config(args.mode)
    t0 = time.time()
    try:
        run(cfg, t0, args.max_seconds)
        print("status=done")
    except Paused:
        print("status=paused (re-run to continue)")


def run(cfg: dict, t0: float, max_seconds: float) -> None:
    setup()
    torch.set_num_threads(cfg["training"]["num_threads"])
    s = cfg["selector"]
    u = cfg["utility"]
    lam, mu = u["lambda_cost"], u["mu_late"]
    art, res = p(cfg, "artifacts_dir"), p(cfg, "results_dir") / "scheduler"
    figd = p(cfg, "figures_dir") / "day04"
    res.mkdir(parents=True, exist_ok=True)
    (art / "selector").mkdir(parents=True, exist_ok=True)
    d = load_split_data(cfg)

    # ---- measured overheads (real timings on this machine)
    if (res / "overheads.json").exists():
        ov = json.loads((res / "overheads.json").read_text())
    else:
        ov = measure_overheads(cfg, d["x_sched_val"][:200], repeats=cfg["benchmark"]["repeats"])
        (res / "overheads.json").write_text(json.dumps(ov, indent=2))
    ovh = Overheads({int(k): v for k, v in ov["probe_decision_ms"].items()},
                    {int(k): v for k, v in ov["stats_ms"].items()})
    print("overheads", ov)

    # ---- records (seen conditions only)
    conds = seen_conditions(cfg)
    rec_tr = build_records(cfg, "sched_train", conds, d, art)
    rec_va = build_records(cfg, "sched_val", conds, d, art)
    xtr, xva = feature_matrix(rec_tr), feature_matrix(rec_va)
    std_corr = Standardiser().fit(xtr[:, CORR_IDX])
    ztr, zva = std_corr(xtr[:, CORR_IDX]), std_corr(xva[:, CORR_IDX])
    ytr, yva = rec_tr["correct"], rec_va["correct"]
    summary = {"conditions": [c for c in sorted(set(rec_tr["cond"]))],
               "n_sched_train_rows": int(len(ytr)), "n_sched_val_rows": int(len(yva)),
               "base_rates_sched_train": dict(zip(TIERS, ytr.mean(0).round(4).tolist())),
               "note": "targets = measured correctness of each model; features = runtime-available only"}
    (res / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)

    # ---- (1) correctness-model architecture comparison (decomposed selector)
    rows, curves = [], {}
    for name, hidden in ARCHS.items():
        for seed in cfg["seeds"]["selector_seeds"]:
            m = MLP(len(CORR_IDX), hidden, 3, dropout=s["dropout"] if hidden else 0.0)
            h = fit_or_load(art / "selector" / f"corr_{name}_s{seed}.pt", m, t0, max_seconds,
                            x_tr=ztr, y_tr=ytr, x_va=zva, y_va=yva, loss="bce", lr=s["lr"],
                            weight_decay=s["weight_decay"], epochs=s["epochs"],
                            batch_size=s["batch_size"], patience=s["patience"], seed=seed)
            pv = predict(m, zva, sigmoid=True)
            r = {"arch": name, "seed": seed, "val_bce": h["best_val_loss"], "epochs_run": h["epochs_run"],
                 "params": sum(q.numel() for q in m.parameters())}
            for k, tier in enumerate(TIERS):
                r[f"auroc_{tier}"] = roc_auc_score(yva[:, k], pv[:, k])
                r[f"ece_{tier}"] = binary_ece(pv[:, k], yva[:, k])
            rows.append(r)
            curves[(name, seed)] = h["history"]
    arch = pd.DataFrame(rows)
    arch.to_csv(res / "arch_comparison.csv", index=False)
    agg = arch.groupby("arch")[["val_bce", "auroc_light", "auroc_medium", "auroc_heavy",
                                "ece_light", "ece_medium", "ece_heavy"]].agg(["mean", "std"])
    print(agg.round(4).to_string())
    best_arch = arch.groupby("arch").val_bce.mean().idxmin()

    # ---- (2) direct utility-regression selector (needs budgets + latency draws)
    seen_b = budgets(cfg)
    rng = np.random.default_rng(0)
    tl = true_latency(cfg)
    rtr = expand_budgets(rec_tr, seen_b, rng, per_record=3)
    rva = expand_budgets(rec_va, seen_b, rng, per_record=3)

    def utility_targets(rows, seed):
        lat = draw_latencies(rows, tl, seed)
        tgt = np.empty((len(rows["y"]), 3), np.float32)
        for k in range(3):
            e2e = end_to_end(np.full(len(rows["y"]), k), "probe", lat, rows["threads"], ovh)
            tgt[:, k] = realised_utility(rows["correct"][:, k], e2e, rows["deadline"], lam, mu)
        return tgt, lat[:, 0]

    ttr, pl_tr = utility_targets(rtr, 1)
    tva, pl_va = utility_targets(rva, 2)
    xdtr, xdva = feature_matrix(rtr, pl_tr), feature_matrix(rva, pl_va)
    std_dir = Standardiser().fit(xdtr)
    direct_rows = []
    for seed in cfg["seeds"]["selector_seeds"]:
        m = MLP(9, ARCHS[best_arch], 3, dropout=s["dropout"] if ARCHS[best_arch] else 0.0)
        h = fit_or_load(art / "selector" / f"direct_{best_arch}_s{seed}.pt", m, t0, max_seconds,
                        x_tr=std_dir(xdtr), y_tr=ttr, x_va=std_dir(xdva), y_va=tva, loss="mse",
                        lr=s["lr"], weight_decay=s["weight_decay"], epochs=s["epochs"],
                        batch_size=s["batch_size"], patience=s["patience"], seed=seed)
        direct_rows.append({"seed": seed, "val_mse": h["best_val_loss"], "epochs_run": h["epochs_run"]})
        curves[("direct", seed)] = h["history"]
    print(pd.DataFrame(direct_rows).describe().round(4))

    # ---- (3) decision quality on sched_val, all seen budgets (validation only)
    full_va = expand_budgets(rec_va, seen_b)
    dec_rows = []
    lm = selector_latency_model(cfg, {"probe_decision_ms": ovh.probe_decision_ms})
    for seed in cfg["seeds"]["selector_seeds"]:
        lat = draw_latencies(full_va, tl, 100 + seed)
        probe_lat = lat[:, 0]
        n = len(full_va["y"])
        for k, tier in enumerate(TIERS):
            ch = np.full(n, k)
            dec_rows.append({"strategy": f"static_{tier}", "seed": seed,
                             **summarise(score(full_va, ch, end_to_end(ch, "static", lat, full_va["threads"], ovh), lam, mu))})
        z = std_corr(feature_matrix(full_va)[:, CORR_IDX])
        m = MLP(6, ARCHS[best_arch], 3, s["dropout"] if ARCHS[best_arch] else 0.0)
        m.load_state_dict(torch.load(art / "selector" / f"corr_{best_arch}_s{seed}.pt"))
        sel = DecomposedSelector(m, list(range(6)), lm, lam, mu)
        ch, _ = sel.decide(z, full_va["deadline"], full_va["threads"], probe_lat)
        dec_rows.append({"strategy": "F_learned", "seed": seed,
                         **summarise(score(full_va, ch, end_to_end(ch, "probe", lat, full_va["threads"], ovh), lam, mu))})
        md = MLP(9, ARCHS[best_arch], 3, s["dropout"] if ARCHS[best_arch] else 0.0)
        md.load_state_dict(torch.load(art / "selector" / f"direct_{best_arch}_s{seed}.pt"))
        ch, _ = DirectSelector(md, list(range(9))).decide(std_dir(feature_matrix(full_va, probe_lat)))
        dec_rows.append({"strategy": "F_direct", "seed": seed,
                         **summarise(score(full_va, ch, end_to_end(ch, "probe", lat, full_va["threads"], ovh), lam, mu))})
    dec = pd.DataFrame(dec_rows)
    dec.to_csv(res / "selector_val_decisions.csv", index=False)
    dagg = dec.groupby("strategy")[["utility", "deadline_aware_acc", "violation_rate", "mean_latency_ms",
                                    "frac_light", "frac_medium", "frac_heavy"]].agg(["mean", "std"])
    print(dagg.round(4).to_string())
    chosen = {"correctness_arch": best_arch, "hidden": ARCHS[best_arch],
              "standardiser_corr": std_corr.state(), "standardiser_direct": std_dir.state(),
              "feature_names": ALL_FEATURES, "corr_feature_idx": CORR_IDX,
              "selection_rule": "lowest mean sched_val BCE over seeds"}
    (res / "chosen.json").write_text(json.dumps(chosen, indent=2))

    # ---- figures
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for name in ARCHS:
        h = curves[(name, cfg["seeds"]["selector_seeds"][0])]
        axes[0].plot([r["epoch"] for r in h], [r["val_loss"] for r in h], label=f"{name} val")
        axes[0].plot([r["epoch"] for r in h], [r["train_loss"] for r in h], ":", color=axes[0].lines[-1].get_color())
    axes[0].set(xlabel="epoch", ylabel="BCE (3 heads, mean)", title="Correctness model (dotted: train)")
    axes[0].legend(fontsize=7)
    h = curves[("direct", cfg["seeds"]["selector_seeds"][0])]
    axes[1].plot([r["epoch"] for r in h], [r["train_loss"] for r in h], ":", label="train")
    axes[1].plot([r["epoch"] for r in h], [r["val_loss"] for r in h], label="val")
    axes[1].set(xlabel="epoch", ylabel="MSE", title=f"Direct utility regression ({best_arch})")
    axes[1].legend()
    save(fig, figd / "selector_training_curves.png")

    m = MLP(6, ARCHS[best_arch], 3, s["dropout"] if ARCHS[best_arch] else 0.0)
    m.load_state_dict(torch.load(art / "selector" / f"corr_{best_arch}_s{cfg['seeds']['selector_seeds'][0]}.pt"))
    pv = predict(m, zva, sigmoid=True)
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    edges = np.linspace(0, 1, 11)
    for k, tier in enumerate(TIERS):
        b = np.clip(np.digitize(pv[:, k], edges) - 1, 0, 9)
        xs = [pv[b == i, k].mean() for i in range(10) if (b == i).sum() > 20]
        ys = [yva[b == i, k].mean() for i in range(10) if (b == i).sum() > 20]
        ax.plot(xs, ys, "o-", ms=3, color=TIER_COLORS[tier], label=tier)
    ax.set(xlabel="predicted P(correct)", ylabel="observed accuracy", title=f"Selector calibration (sched_val, {best_arch})")
    ax.legend()
    save(fig, figd / "selector_calibration.png")

    fig, ax = plt.subplots(figsize=(5, 3))
    order = ["static_light", "static_medium", "static_heavy", "F_direct", "F_learned"]
    mm = dec.groupby("strategy").utility.agg(["mean", "std"]).loc[order]
    ax.bar(range(len(order)), mm["mean"], yerr=mm["std"], color=["#4C72B0", "#DD8452", "#55A868", "#C9A0A0", "#C44E52"])
    ax.set_xticks(range(len(order)), order, rotation=20)
    ax.set(ylabel="mean utility", title="Validation utility, seen budgets (mean ± sd over seeds)")
    save(fig, figd / "selector_val_utility.png")


if __name__ == "__main__":
    main()
