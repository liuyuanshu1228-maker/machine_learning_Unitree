"""Day 05: closed-loop navigation simulation driven by real per-sample predictions.

Perception outcomes come from the TEST partition predictions (seen conditions); latency
from the measured distributions plus full-path decision overheads. Every strategy sees the
same worlds, zone conditions and image draws (common random numbers).

Usage: python scripts/run_simulation.py --mode quick
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.plotting import STRATEGY_COLORS, plain_log_x, plt, save, setup  # noqa: E402
from src.evaluation.runner import ALL, PATHS, StrategyRunner, load_full_overheads, load_tuned  # noqa: E402
from src.models.zoo import TIERS  # noqa: E402
from src.pipeline import seen_conditions, true_latency  # noqa: E402
from src.scheduler.dataset import build_records, expand_budgets  # noqa: E402
from src.simulation.gridworld import (HAZARD_CLASSES, Perception, make_world,  # noqa: E402
                                      run_episode)
from src.utils.common import load_split_data, p  # noqa: E402
from src.utils.config import load_config  # noqa: E402

ENV_CONDITIONS = ["clean", "low_light_s1", "contrast_s3", "gaussian_noise_s1", "motion_blur_s1"]
SIM_BUDGETS = [(t, d) for t in (1, 2, 4) for d in (2.0, 4.0, 8.0)]
GRID, DENSITY, EPISODES, SEEDS = 10, 0.25, 100, (0, 1, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="quick")
    cfg = load_config(ap.parse_args().mode)
    setup()
    t_start = time.time()
    res = p(cfg, "results_dir") / "simulation"
    res.mkdir(parents=True, exist_ok=True)
    d = load_split_data(cfg)
    art = p(cfg, "artifacts_dir")
    conds = [c for c in seen_conditions(cfg) if (c[0] if c[0] == "clean" else f"{c[0]}_s{c[1]}") in ENV_CONDITIONS]
    rec = build_records(cfg, "test", conds, d, art)
    is_haz = np.isin(rec["y"], HAZARD_CLASSES)
    pred_group = np.isin(rec["pred"], HAZARD_CLASSES)
    group_correct = pred_group == is_haz[:, None]
    pools = {(c, h): np.flatnonzero((rec["cond"] == c) & (is_haz == h)) for c in ENV_CONDITIONS for h in (True, False)}
    tl = true_latency(cfg)
    full_ov = load_full_overheads(cfg)
    tuned = load_tuned(p(cfg, "results_dir") / "system" / "tuned_baselines.json")
    rows_out = []
    for seed in SEEDS:
        runner = StrategyRunner(cfg, seed=seed, tuned=tuned, lat_seed=seed, overheads=full_ov)
        ph = runner.p_hat(rec)
        wrng = np.random.default_rng(1000 + seed)
        worlds = [make_world(GRID, DENSITY, wrng) for _ in range(EPISODES)]
        zones = [list(wrng.choice(ENV_CONDITIONS, 4)) for _ in range(EPISODES)]
        for T, D in SIM_BUDGETS:
            # decision tables: deployable decisions depend only on (record, budget)
            rows = expand_budgets(rec, [(T, D)])
            med_probe = np.full(len(rec["y"]), float(np.median(tl[("light", T)].samples)))
            lat_med = np.column_stack([med_probe] * 3)
            tables = runner.decide(rows, lat_med, [s for s in ALL if s != "G_oracle"], p_hat=ph)
            for strat in ALL:
                ov_probe = runner.ov.probe_decision_ms[T]
                ov_stats = runner.ov.stats_ms[T]

                def pick(r, rng, strat=strat):
                    draws = np.array([tl[(tier, T)].sample(1, rng)[0] for tier in TIERS])
                    if strat == "G_oracle":   # hindsight: cheapest model correct and on time
                        ok = [k for k in range(3) if group_correct[r, k] and draws[k] <= D]
                        k = ok[0] if ok else 0
                        return k, float(draws[k])
                    k = int(tables[strat][r])
                    path = PATHS[strat]
                    if path == "static":
                        return k, float(draws[k])
                    if path == "stats":
                        return k, float(ov_stats + draws[k])
                    return k, float(draws[0] + ov_probe + (draws[k] if k else 0.0))

                perc = Perception(pools, pred_group, pick)
                for e in range(EPISODES):
                    rng = np.random.default_rng([seed, e, int(T), int(D * 10)])
                    r = run_episode(worlds[e], zones[e], perc, D, rng)
                    rows_out.append({"strategy": strat, "seed": seed, "threads": T, "deadline": D,
                                     "episode": e, **asdict(r)})
        print(f"seed {seed} done, {time.time() - t_start:.0f}s", flush=True)
    df = pd.DataFrame(rows_out)
    df.to_csv(res / "episodes.csv.gz", index=False)
    agg = df.groupby(["strategy", "threads", "deadline"]).agg(
        success=("success", "mean"), collision=("collision", "mean"), timeout=("timeout", "mean"),
        stuck=("stuck", "mean"), moves=("moves", "mean"), time_ms=("time_ms", "mean"),
        coverage=("coverage", "mean"), decision_latency_ms=("mean_decision_latency_ms", "mean"),
        deadline_misses=("deadline_misses", "mean"), false_hazards=("false_hazards", "mean")).reset_index()
    agg.to_csv(res / "summary_by_budget.csv", index=False)
    seedwise = df.groupby(["strategy", "seed"])[["success", "collision", "timeout", "stuck"]].mean().reset_index()
    overall = seedwise.groupby("strategy").agg(["mean", "std"]).drop(columns="seed")
    overall.columns = [f"{a}_{b}" for a, b in overall.columns]
    succ = df[df.success]
    overall["moves_if_success"] = succ.groupby("strategy").moves.mean()
    overall["time_ms_if_success"] = succ.groupby("strategy").time_ms.mean()
    overall["decision_latency_ms"] = df.groupby("strategy").mean_decision_latency_ms.mean()
    overall["coverage"] = df.groupby("strategy").coverage.mean()
    overall = overall.loc[ALL]
    overall.to_csv(res / "summary_overall.csv")
    print(overall.round(3).to_string())

    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
    for ax, T in zip(axes, (1, 2, 4)):
        for s in ALL:
            sub = agg[(agg.strategy == s) & (agg.threads == T)]
            ax.plot(sub.deadline, sub.success, "o-" if s != "G_oracle" else "o:", ms=3,
                    color=STRATEGY_COLORS[s], label=s)
        plain_log_x(ax, [2, 4, 8])
        ax.set(title=f"{T} thread(s)", xlabel="control period / deadline (ms)")
    axes[0].set_ylabel("navigation success rate")
    axes[-1].legend(fontsize=6)
    save(fig, p(cfg, "figures_dir") / "day05" / "simulation_success_by_budget.png")

    fig, ax = plt.subplots(figsize=(6.5, 3))
    x = np.arange(len(ALL))
    o = overall
    ax.bar(x - 0.2, o.success_mean, 0.4, yerr=o.success_std, label="success", color="#55A868")
    ax.bar(x + 0.2, o.collision_mean, 0.4, yerr=o.collision_std, label="collision", color="#C44E52")
    ax.set_xticks(x, ALL, rotation=30, ha="right")
    ax.set(ylabel="rate (all budgets)", title="Closed-loop simulation outcomes (3 seeds x 100 episodes x 9 budgets)")
    ax.legend()
    save(fig, p(cfg, "figures_dir") / "day05" / "simulation_outcomes.png")


if __name__ == "__main__":
    main()
