"""Day 06: generalisation to unseen corruption types, severities and budgets (RQ4, H5).

Nothing is retrained or retuned: selector, tau and rule thresholds are those fitted on
sched_train / sched_val with seen conditions and budgets.

Usage: python scripts/analyze_generalisation.py --mode quick
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.experiments import ScenarioCache, mean_sd, run_strategies, scenarios, selector_quality  # noqa: E402
from src.analysis.plotting import STRATEGY_COLORS, TIER_COLORS, plt, save, setup  # noqa: E402
from src.evaluation.runner import ALL, StrategyRunner, load_full_overheads, load_tuned  # noqa: E402
from src.models.zoo import TIERS  # noqa: E402
from src.pipeline import true_latency  # noqa: E402
from src.utils.common import load_split_data, p  # noqa: E402
from src.utils.config import load_config  # noqa: E402

STRATS = ALL + ["F_direct"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="quick")
    cfg = load_config(ap.parse_args().mode)
    setup()
    res = p(cfg, "results_dir") / "generalisation"
    res.mkdir(parents=True, exist_ok=True)
    figd = p(cfg, "figures_dir") / "day06"
    d = load_split_data(cfg)
    cache = ScenarioCache(cfg, d, p(cfg, "artifacts_dir"))
    tl, ov = true_latency(cfg), load_full_overheads(cfg)
    tuned = load_tuned(p(cfg, "results_dir") / "system" / "tuned_baselines.json")
    seeds = cfg["seeds"]["selector_seeds"]
    frames, qual = [], []
    t0 = time.time()
    part = res / "parts"
    part.mkdir(exist_ok=True)
    for name, (conds, bud) in scenarios(cfg).items():
        f1, f2 = part / f"{name}_strategies.csv", part / f"{name}_quality.csv"
        if not f1.exists():
            if time.time() - t0 > 90:
                print("status=paused (re-run to continue)")
                return
            rec = cache.records(conds)
            df = run_strategies(cfg, rec, bud, STRATS, seeds, tl, tuned, ov)
            df.insert(0, "scenario", name)
            q = []
            for seed in seeds:
                ph = StrategyRunner(cfg, seed=seed, tuned=tuned, overheads=ov).p_hat(rec)
                q.append({"scenario": name, "seed": seed, **selector_quality(ph, rec["correct"])})
            df.to_csv(f1, index=False)
            pd.DataFrame(q).to_csv(f2, index=False)
            print(name, f"done {time.time() - t0:.0f}s", flush=True)
        frames.append(pd.read_csv(f1))
        qual += pd.read_csv(f2).to_dict("records")
    allr = pd.concat(frames)
    allr.to_csv(res / "strategy_by_scenario_seed.csv", index=False)
    summ = mean_sd(allr, ["scenario", "strategy"], ["utility", "deadline_aware_acc", "violation_rate",
                                                     "mean_latency_ms", "frac_light", "frac_medium", "frac_heavy"])
    summ.to_csv(res / "strategy_by_scenario.csv", index=False)
    q = pd.DataFrame(qual)
    q.to_csv(res / "selector_quality_by_scenario_seed.csv", index=False)
    qm = q.groupby("scenario").mean(numeric_only=True).drop(columns="seed")
    qm.to_csv(res / "selector_quality_by_scenario.csv")

    # regret vs oracle and margin over best static / best non-learned deployable
    piv = allr.pivot_table(index=["scenario", "seed"], columns="strategy", values="utility")
    piv["best_static"] = piv[["A_light", "B_medium", "C_heavy"]].max(1)
    piv["best_nonlearned"] = piv[["A_light", "B_medium", "C_heavy", "D_confidence", "E_rules"]].max(1)
    piv["F_minus_best_static"] = piv["F_learned"] - piv["best_static"]
    piv["F_minus_best_nonlearned"] = piv["F_learned"] - piv["best_nonlearned"]
    piv["F_regret_to_oracle"] = piv["G_oracle"] - piv["F_learned"]
    piv["Fdirect_minus_F"] = piv["F_direct"] - piv["F_learned"]
    marg = piv[["F_minus_best_static", "F_minus_best_nonlearned", "F_regret_to_oracle", "Fdirect_minus_F"]]
    marg = marg.groupby("scenario").agg(["mean", "std"])
    marg.columns = [f"{a}_{b}" for a, b in marg.columns]
    marg.to_csv(res / "learned_margins_by_scenario.csv")
    pd.set_option("display.width", 220)
    print(summ.pivot(index="scenario", columns="strategy", values="utility_mean").round(4).to_string())
    print(marg.round(4).to_string())
    print(qm[[c for c in qm.columns if c.startswith(("auroc", "ece"))]].round(3).to_string())

    order = list(scenarios(cfg))
    fig, ax = plt.subplots(figsize=(10, 3.4))
    w = 0.8 / len(STRATS)
    for i, s in enumerate(STRATS):
        v = summ[summ.strategy == s].set_index("scenario").loc[order]
        ax.bar(np.arange(len(order)) + i * w, v.utility_mean, w, yerr=v.utility_std,
               color=STRATEGY_COLORS.get(s, "#C9A0A0"), label=s)
    ax.set_xticks(np.arange(len(order)) + 0.4, [o.replace("_", "\n") for o in order], fontsize=7)
    ax.axhline(0, color="k", lw=0.6)
    ax.set(ylabel="mean utility", title="Generalisation: no retraining or retuning on any scenario")
    ax.legend(fontsize=6, ncol=4)
    save(fig, figd / "generalisation_utility.png")

    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for k, tier in enumerate(TIERS):
        axes[0].plot(range(len(order)), qm.loc[order, f"auroc_{tier}"], "o-", color=TIER_COLORS[tier], label=tier)
        axes[1].plot(range(len(order)), qm.loc[order, f"ece_{tier}"], "o-", color=TIER_COLORS[tier], label=tier)
    for ax, lab in zip(axes, ["AUROC of P(correct)", "ECE of P(correct)"]):
        ax.set_xticks(range(len(order)), [o.replace("_", "\n") for o in order], fontsize=6)
        ax.set(ylabel=lab)
    axes[0].legend()
    axes[0].set_title("Selector correctness estimates under shift")
    save(fig, figd / "selector_quality_under_shift.png")


if __name__ == "__main__":
    main()
