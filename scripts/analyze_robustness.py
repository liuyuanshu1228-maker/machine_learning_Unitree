"""Day 03: robustness, calibration and deadline analysis of the *static* models.

Inputs: artifacts/<mode>/preds (evaluate_conditions.py) and artifacts/<mode>/latency
(benchmark_latency.py). Outputs: results/<mode>/robustness/*.csv and figures/<mode>/day03/.

Deadline-aware accuracy of a static model m with thread budget T and deadline D is
    P(correct AND L <= D) = acc_m * F_{m,T}(D)
because batch-1 latency of a fixed CNN does not depend on the input (independence
assumption, checked on Day 05 against end-to-end timings).

Usage: python scripts/analyze_robustness.py --mode quick
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.plotting import TIER_COLORS, plt, save, setup  # noqa: E402
from src.benchmarking.latency import EmpiricalLatency  # noqa: E402
from src.corruptions.corruptions import condition_list, condition_name  # noqa: E402
from src.evaluation.metrics import (expected_calibration_error, nll,  # noqa: E402
                                    predictive_entropy, softmax)
from src.models.zoo import TIERS  # noqa: E402
from src.utils.common import p  # noqa: E402
from src.utils.config import load_config  # noqa: E402

DEADLINE_GRID = np.round(np.geomspace(0.5, 40, 40), 3)


def condition_metrics(cfg: dict, split: str = "test") -> pd.DataFrame:
    c = cfg["corruptions"]
    rows = []
    for name, sev in condition_list(c["types"], c["severities"]):
        z = np.load(p(cfg, "artifacts_dir") / "preds" / split / f"{condition_name(name, sev)}.npz")
        y = z["y"]
        for tier in TIERS:
            pr = softmax(z[f"logits_{tier}"].astype(np.float32))
            rows.append({"split": split, "condition": condition_name(name, sev), "corruption": name,
                         "severity": sev, "tier": tier,
                         "accuracy": float((pr.argmax(1) == y).mean()),
                         "ece": expected_calibration_error(pr, y), "nll": nll(pr, y),
                         "mean_confidence": float(pr.max(1).mean()),
                         "mean_entropy": float(predictive_entropy(pr).mean())})
    return pd.DataFrame(rows)


def load_latency(cfg: dict) -> dict[tuple[str, int], EmpiricalLatency]:
    out = {}
    for t in cfg["benchmark"]["thread_settings"]:
        for tier in TIERS:
            out[(tier, t)] = EmpiricalLatency(np.load(p(cfg, "artifacts_dir") / "latency" / f"{tier}_t{t}.npy"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="quick")
    cfg = load_config(ap.parse_args().mode)
    setup()
    res = p(cfg, "results_dir") / "robustness"
    res.mkdir(parents=True, exist_ok=True)
    fig_dir = p(cfg, "figures_dir") / "day03"
    cm = condition_metrics(cfg, "test")
    cm.to_csv(res / "condition_metrics_test.csv", index=False)
    lat = load_latency(cfg)
    c = cfg["corruptions"]

    # ---- summary tables printed for the log
    clean = cm[cm.corruption == "clean"].set_index("tier")
    print("clean:\n", clean[["accuracy", "ece", "mean_confidence", "mean_entropy"]].round(4))
    piv = cm[cm.corruption != "clean"].pivot_table(index=["corruption", "severity"], columns="tier",
                                                   values="accuracy")[list(TIERS)]
    print(piv.round(3).to_string())
    mean_corr = cm[cm.corruption != "clean"].groupby("tier")[["accuracy", "ece"]].mean()
    print("mean over all corrupted conditions:\n", mean_corr.round(4))

    # ---- static deadline metrics
    rows = []
    for t in cfg["benchmark"]["thread_settings"]:
        for tier in TIERS:
            F = lat[(tier, t)].cdf(DEADLINE_GRID)
            acc_clean = clean.loc[tier, "accuracy"]
            acc_corr = mean_corr.loc[tier, "accuracy"]
            for D, f in zip(DEADLINE_GRID, F):
                rows.append({"tier": tier, "threads": t, "deadline_ms": D, "violation_rate": 1 - f,
                             "deadline_aware_acc_clean": acc_clean * f,
                             "deadline_aware_acc_corrupted_mean": acc_corr * f})
    sd = pd.DataFrame(rows)
    sd.to_csv(res / "static_deadline_metrics.csv", index=False)

    # ---- figures
    types = c["types"]
    fig, axes = plt.subplots(1, len(types), figsize=(2.6 * len(types), 2.6), sharey=True)
    for ax, ctype in zip(axes, types):
        for tier in TIERS:
            sub = cm[(cm.corruption == ctype) & (cm.tier == tier)].sort_values("severity")
            ax.plot([0] + sub.severity.tolist(), [clean.loc[tier, "accuracy"]] + sub.accuracy.tolist(),
                    "o-", ms=3, color=TIER_COLORS[tier], label=tier)
        ax.set(title=ctype, xlabel="severity (0 = clean)")
    axes[0].set_ylabel("test accuracy")
    axes[0].legend()
    save(fig, fig_dir / "accuracy_vs_severity.png")

    fig, axes = plt.subplots(3, len(types), figsize=(2.6 * len(types), 6.6), sharex=True)
    for j, ctype in enumerate(types):
        for tier in TIERS:
            sub = cm[(cm.corruption == ctype) & (cm.tier == tier)].sort_values("severity")
            xs = [0] + sub.severity.tolist()
            for i, col in enumerate(["mean_confidence", "mean_entropy", "ece"]):
                axes[i, j].plot(xs, [clean.loc[tier, col]] + sub[col].tolist(), "o-", ms=3,
                                color=TIER_COLORS[tier], label=tier)
        axes[0, j].set_title(ctype)
        axes[2, j].set_xlabel("severity")
    for i, lab in enumerate(["mean confidence", "mean entropy (nats)", "ECE"]):
        axes[i, 0].set_ylabel(lab)
    axes[0, 0].legend()
    save(fig, fig_dir / "confidence_entropy_ece_vs_severity.png")

    fig, ax = plt.subplots(figsize=(6, 3))
    ts = cfg["benchmark"]["thread_settings"]
    pos, data, cols = [], [], []
    for i, t in enumerate(ts):
        for k, tier in enumerate(TIERS):
            pos.append(i * 4 + k)
            data.append(lat[(tier, t)].samples)
            cols.append(TIER_COLORS[tier])
    bp = ax.boxplot(data, positions=pos, widths=0.8, showfliers=False, patch_artist=True)
    for patch, col in zip(bp["boxes"], cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.7)
    ax.set_xticks([i * 4 + 1 for i in range(len(ts))], [f"{t} thread(s)" for t in ts])
    ax.set(yscale="log", ylabel="batch-1 latency (ms, log)", title="Measured latency by thread budget")
    for tier in TIERS:
        ax.plot([], [], "s", color=TIER_COLORS[tier], label=tier)
    ax.legend()
    save(fig, fig_dir / "latency_by_threads.png")

    seen_t = cfg["benchmark"]["seen_threads"]
    fig, axes = plt.subplots(1, len(seen_t), figsize=(3.2 * len(seen_t), 2.8), sharey=True)
    for ax, t in zip(axes, seen_t):
        for tier in TIERS:
            s = sd[(sd.tier == tier) & (sd.threads == t)]
            ax.plot(s.deadline_ms, s.deadline_aware_acc_clean, "-", color=TIER_COLORS[tier], label=f"{tier} clean")
            ax.plot(s.deadline_ms, s.deadline_aware_acc_corrupted_mean, "--", color=TIER_COLORS[tier])
        ax.set(xscale="log", title=f"{t} thread(s)", xlabel="deadline D (ms, log)")
    axes[0].set_ylabel("P(correct and on time)")
    axes[0].legend(title="dashed: mean over corruptions", title_fontsize=7)
    save(fig, fig_dir / "deadline_aware_accuracy_static.png")

    fig, ax = plt.subplots(figsize=(3.8, 3))
    for tier in TIERS:
        s = cm[(cm.tier == tier) & (cm.corruption != "clean")]
        ax.scatter(s.mean_confidence, s.accuracy, s=10, color=TIER_COLORS[tier], label=tier, alpha=0.8)
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set(xlabel="mean confidence", ylabel="accuracy", title="Over-confidence under corruption",
           xlim=(0.2, 1), ylim=(0.1, 1))
    ax.legend()
    save(fig, fig_dir / "confidence_vs_accuracy_corrupted.png")


if __name__ == "__main__":
    main()
