"""Day 05: system-level comparison of strategies A-G on the TEST partition.

Seen conditions x seen budgets (T in {1,2,4}, D in {1,2,4,8} ms). Tunable baselines are
fitted on sched_val first. 5 seeds = 5 selector initialisations x 5 latency-draw streams.

Stages (each fits in one short command window; outputs are cached):
  --stage tune      fit tau and rule thresholds on sched_val
  --stage overheads time the COMPLETE per-sample decision path of each adaptive strategy
                    (features, selector MLP, latency-model lookup, argmax / rules), excluding
                    model forward passes; used as the primary overhead from Day 05 on
  --stage evaluate  run all strategies on test, all seeds
  --stage validate  time the REAL end-to-end adaptive pipeline on a subset and compare
                    with the simulated latency used above
  --stage report    tables, paired bootstrap, figures

Usage: python scripts/evaluate_system.py --mode quick --stage tune|evaluate|validate|report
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.plotting import STRATEGY_COLORS, TIER_COLORS, plt, save, setup  # noqa: E402
from src.data.transforms import to_tensor  # noqa: E402
from src.evaluation.runner import ALL, StrategyRunner, load_full_overheads, load_tuned, save_tuned  # noqa: E402
from src.evaluation.system_eval import breakdown, draw_latencies, summarise  # noqa: E402
from src.models.zoo import TIERS  # noqa: E402
from src.pipeline import budgets, seen_conditions, true_latency  # noqa: E402
from src.scheduler.dataset import build_records, expand_budgets  # noqa: E402
from src.scheduler.features import image_stats, probe_features  # noqa: E402
from src.utils.common import load_split_data, load_trained_models, p  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def paired_bootstrap(diff_per_image: np.ndarray, n_boot: int = 1000, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = len(diff_per_image)
    boots = np.array([diff_per_image[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    return float(diff_per_image.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="quick")
    ap.add_argument("--stage", required=True, choices=["tune", "overheads", "evaluate", "validate", "report"])
    args = ap.parse_args()
    cfg = load_config(args.mode)
    setup()
    torch.set_num_threads(cfg["training"]["num_threads"])
    res = p(cfg, "results_dir") / "system"
    res.mkdir(parents=True, exist_ok=True)
    art = p(cfg, "artifacts_dir")
    figd = p(cfg, "figures_dir") / "day05"
    seeds = cfg["seeds"]["selector_seeds"]
    tl = true_latency(cfg)
    seen_b = budgets(cfg)

    if args.stage == "tune":
        d = load_split_data(cfg)
        val = expand_budgets(build_records(cfg, "sched_val", seen_conditions(cfg), d, art), seen_b)
        t = StrategyRunner(cfg, seed=seeds[0], overheads=load_full_overheads(cfg)).tune(val, tl)
        save_tuned(t, res / "tuned_baselines.json")
        print("tau", t["tau"], "rules", t["rules"], "rule val utility", round(t["rules_val_utility"], 4))
        return

    if args.stage == "overheads":
        from src.baselines.strategies import rule_based, static_fit_probability
        from src.benchmarking.latency import num_threads, time_callable
        from src.scheduler.utility import expected_utility
        d = load_split_data(cfg)
        models = load_trained_models(cfg)
        tuned = load_tuned(res / "tuned_baselines.json")
        runner = StrategyRunner(cfg, seed=seeds[0], tuned=tuned)
        x_u8 = d["x_test"][:300]
        with torch.no_grad():
            lg = models["light"](to_tensor(x_u8, d["mean"], d["std"])).numpy()
        out = {"probe_decision_ms": {}, "stats_ms": {},
               "method": "median of 300 single-sample calls of the full decision path, model forwards excluded"}
        for T in cfg["benchmark"]["thread_settings"]:
            D = 4.0

            def probe_path(i):
                row = {"env": image_stats(x_u8[i:i + 1]), "probe": probe_features(lg[i:i + 1]), "y": np.zeros(1, int)}
                ph = runner.p_hat(row)
                q, m = runner.lat.stats(np.array([D]), np.array([T]), np.array([0.3]))
                return int(expected_utility(ph, q, m, D, runner.lam, runner.mu).argmax())

            def stats_path(i):
                env = image_stats(x_u8[i:i + 1])
                fit = static_fit_probability(np.array([D]), np.array([T]), runner.ov.stats_ms,
                                             runner.samples_seen, runner.seen)
                return rule_based(env, fit, tuned["rules"])

            with num_threads(T):
                out["probe_decision_ms"][T] = float(np.median(time_callable(probe_path, 300, 20, 300)))
                out["stats_ms"][T] = float(np.median(time_callable(stats_path, 300, 20, 300)))
        (res / "overheads_full_path.json").write_text(json.dumps(out, indent=2))
        print(json.dumps(out, indent=2))
        return

    full_ov = load_full_overheads(cfg)

    if args.stage == "evaluate":
        d = load_split_data(cfg)
        rec = build_records(cfg, "test", seen_conditions(cfg), d, art)
        rows = expand_budgets(rec, seen_b)
        tuned = load_tuned(res / "tuned_baselines.json")
        overall, per_budget, per_type, per_img = [], [], [], {}
        for seed in seeds:
            t0 = time.time()
            runner = StrategyRunner(cfg, seed=seed, tuned=tuned, lat_seed=seed, overheads=full_ov)
            lat = draw_latencies(rows, tl, 20_000 + seed)
            # p_hat does not depend on the budget: compute once per record, then expand
            ph = np.repeat(runner.p_hat(rec), len(seen_b), axis=0)
            scored = runner.evaluate(rows, lat, ALL, p_hat=ph)
            for k, sc in scored.items():
                overall.append({"strategy": k, "seed": seed, **summarise(sc)})
                b = breakdown(sc, rows, ["threads", "deadline"])
                b.insert(0, "seed", seed)
                b.insert(0, "strategy", k)
                per_budget.append(b)
                b = breakdown(sc, rows, ["ctype"])
                b.insert(0, "seed", seed)
                b.insert(0, "strategy", k)
                per_type.append(b)
                # per-image mean utility (images are the independent units for the bootstrap)
                img_key = rows["sample"]
                per_img[(k, seed)] = np.bincount(img_key, weights=sc["utility"]) / np.bincount(img_key)
            print(f"seed {seed} done in {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(overall).to_csv(res / "strategy_overall.csv", index=False)
        pd.concat(per_budget).to_csv(res / "strategy_by_budget.csv", index=False)
        pd.concat(per_type).to_csv(res / "strategy_by_corruption.csv", index=False)
        np.savez(art / "system_per_image_utility.npz", **{f"{k}|{s}": v for (k, s), v in per_img.items()})
        print(pd.DataFrame(overall).groupby("strategy")[["utility", "deadline_aware_acc", "violation_rate",
                                                          "mean_latency_ms"]].mean().round(4))
        return

    if args.stage == "validate":
        # Real end-to-end timing of the adaptive pipeline (probe -> features -> MLP -> model)
        d = load_split_data(cfg)
        models = load_trained_models(cfg)
        tuned = load_tuned(res / "tuned_baselines.json")
        runner = StrategyRunner(cfg, seed=seeds[0], tuned=tuned, overheads=full_ov)
        x_u8 = d["x_test"][:300]
        x = to_tensor(x_u8, d["mean"], d["std"])
        out = []
        for T in cfg["benchmark"]["seen_threads"]:
            torch.set_num_threads(T)
            for D in cfg["benchmark"]["deadlines_ms"]:
                real, chosen = [], []
                for i in range(len(x)):
                    t0 = time.perf_counter_ns()
                    with torch.no_grad():
                        lg = models["light"](x[i:i + 1]).numpy()
                    t1 = time.perf_counter_ns()
                    env = image_stats(x_u8[i:i + 1])
                    pr = probe_features(lg)
                    row = {"env": env, "probe": pr, "y": np.zeros(1, int)}
                    with torch.no_grad():
                        ph = runner.p_hat(row)
                    q, m = runner.lat.stats(np.array([D]), np.array([T]), np.array([(t1 - t0) / 1e6]))
                    from src.scheduler.utility import expected_utility
                    k = int(expected_utility(ph, q, m, D, runner.lam, runner.mu).argmax())
                    if k > 0:
                        with torch.no_grad():
                            models[TIERS[k]](x[i:i + 1])
                    real.append((time.perf_counter_ns() - t0) / 1e6)
                    chosen.append(k)
                real = np.array(real[20:])  # first calls warm up caches
                chosen = np.array(chosen[20:])
                sim = []
                rng = np.random.default_rng(0)
                for k in chosen:
                    base = tl[("light", T)].sample(1, rng)[0] + runner.ov.probe_decision_ms[T]
                    sim.append(base + (tl[(TIERS[k], T)].sample(1, rng)[0] if k else 0.0))
                sim = np.array(sim)
                out.append({"threads": T, "deadline": D, "n": len(real),
                            "real_median_ms": float(np.median(real)), "sim_median_ms": float(np.median(sim)),
                            "real_p95_ms": float(np.percentile(real, 95)), "sim_p95_ms": float(np.percentile(sim, 95)),
                            "real_violation": float((real > D).mean()), "sim_violation": float((sim > D).mean()),
                            "frac_escalated": float((chosen > 0).mean())})
        df = pd.DataFrame(out)
        df.to_csv(res / "latency_model_validation.csv", index=False)
        print(df.round(3).to_string(index=False))
        return

    # ---------------- report
    ov = pd.read_csv(res / "strategy_overall.csv")
    agg = ov.groupby("strategy").agg(["mean", "std"])
    cols = ["utility", "deadline_aware_acc", "accuracy_ignoring_deadline", "violation_rate",
            "mean_latency_ms", "p95_latency_ms", "frac_light", "frac_medium", "frac_heavy"]
    tab = agg[cols].loc[ALL]
    tab.columns = [f"{a}_{b}" for a, b in tab.columns]
    tab.to_csv(res / "strategy_table.csv")
    print(tab[[c for c in tab.columns if c.endswith("mean")]].round(4).to_string())

    z = np.load(art / "system_per_image_utility.npz")
    boot = []
    for other in ["A_light", "B_medium", "C_heavy", "D_confidence", "E_rules"]:
        for seed in seeds:
            diff = z[f"F_learned|{seed}"] - z[f"{other}|{seed}"]
            m, lo, hi = paired_bootstrap(diff, seed=seed)
            boot.append({"comparison": f"F_learned - {other}", "seed": seed, "mean_diff": m, "ci95_lo": lo, "ci95_hi": hi})
    bt = pd.DataFrame(boot)
    bt.to_csv(res / "paired_bootstrap.csv", index=False)
    print(bt.groupby("comparison")[["mean_diff", "ci95_lo", "ci95_hi"]].mean().round(4))

    # seed-level summary with 95% t-interval
    from scipy import stats
    rows = []
    for k in ALL:
        v = ov[ov.strategy == k].utility.values
        h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
        rows.append({"strategy": k, "utility_mean": v.mean(), "utility_sd": v.std(ddof=1), "t95_halfwidth": h, "n_seeds": len(v)})
    pd.DataFrame(rows).to_csv(res / "utility_seed_ci.csv", index=False)

    # figures
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    for ax, metric, lab in [(axes[0], "utility", "mean utility"), (axes[1], "deadline_aware_acc", "deadline-aware accuracy")]:
        m = agg[metric]["mean"].loc[ALL]
        s = agg[metric]["std"].loc[ALL]
        ax.bar(range(len(ALL)), m, yerr=s, color=[STRATEGY_COLORS[k] for k in ALL])
        ax.set_xticks(range(len(ALL)), ALL, rotation=30, ha="right")
        ax.set(ylabel=lab)
        ax.axhline(0, color="k", lw=0.6)
    axes[0].set_title("Test, seen conditions and budgets (G = non-deployable)")
    save(fig, figd / "strategy_comparison.png")

    pb = pd.read_csv(res / "strategy_by_budget.csv").groupby(["strategy", "threads", "deadline"]).mean(numeric_only=True).reset_index()
    ts = cfg["benchmark"]["seen_threads"]
    fig, axes = plt.subplots(1, len(ts), figsize=(3.3 * len(ts), 2.9), sharey=True)
    for ax, T in zip(axes, ts):
        for k in ALL:
            s = pb[(pb.strategy == k) & (pb.threads == T)]
            ax.plot(s.deadline, s.deadline_aware_acc, "o-" if k != "G_oracle" else "o:", ms=3,
                    color=STRATEGY_COLORS[k], label=k)
        ax.set(xscale="log", xticks=cfg["benchmark"]["deadlines_ms"], title=f"{T} thread(s)", xlabel="deadline (ms)")
        ax.set_xticklabels([str(v) for v in cfg["benchmark"]["deadlines_ms"]])
    axes[0].set_ylabel("deadline-aware accuracy")
    axes[-1].legend(fontsize=6)
    save(fig, figd / "deadline_aware_accuracy_by_budget.png")

    f = pb[pb.strategy == "F_learned"]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    labels = [f"T{int(r.threads)} D{r.deadline:g}" for r in f.itertuples()]
    bottom = np.zeros(len(f))
    for tier in TIERS:
        v = f[f"frac_{tier}"].values
        ax.bar(range(len(f)), v, bottom=bottom, color=TIER_COLORS[tier], label=tier)
        bottom += v
    ax.set_xticks(range(len(f)), labels, rotation=60, fontsize=7)
    ax.set(ylabel="fraction of decisions", title="Learned selector: model selection frequency by budget")
    ax.legend(fontsize=7)
    save(fig, figd / "selection_frequency.png")

    pt = pd.read_csv(res / "strategy_by_corruption.csv").groupby(["strategy", "ctype"]).mean(numeric_only=True).reset_index()
    types = sorted(pt.ctype.unique())
    fig, ax = plt.subplots(figsize=(7, 3))
    w = 0.8 / len(ALL)
    for i, k in enumerate(ALL):
        s = pt[pt.strategy == k].set_index("ctype").loc[types]
        ax.bar(np.arange(len(types)) + i * w, s.utility, width=w, color=STRATEGY_COLORS[k], label=k)
    ax.set_xticks(np.arange(len(types)) + 0.4, types)
    ax.set(ylabel="mean utility", title="Utility by environmental condition (test, seen budgets)")
    ax.legend(fontsize=6, ncol=4)
    save(fig, figd / "utility_by_condition.png")


if __name__ == "__main__":
    main()
