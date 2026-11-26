"""Day 06: ablations and sensitivity analyses of the learned selector (test, seen settings).

Everything that is *chosen* (architecture, tau, thresholds) was chosen on sched_val. The
test-set sweeps below are reported as sensitivity curves, never used to pick a value.

Parts (cached under results/<mode>/ablations/parts; re-run until status=done):
  features      retrain the correctness MLP without env / without confidence features
  budget        selector ignores the thread budget (pooled latency model)
  penalties     decisions with lambda = mu = 0 (scored with the default utility)
  arch          decision utility of every Day 04 architecture
  datasize      retrain with 10 / 25 / 50 / 100 % of sched_train images (3 seeds)
  weighting     lambda x mu grid; tau re-tuned on sched_val per setting
  tau           confidence-threshold sensitivity on sched_val and on test
  deadline      fine deadline sweep at each seen thread budget

Usage: python scripts/analyze_ablations.py --mode quick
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

from src.analysis.experiments import ScenarioCache, mean_sd, run_strategies  # noqa: E402
from src.analysis.plotting import STRATEGY_COLORS, plain_log_x, plt, save, setup  # noqa: E402
from src.baselines.strategies import confidence_cascade, tune_tau  # noqa: E402
from src.evaluation.runner import StrategyRunner, load_full_overheads, load_tuned  # noqa: E402
from src.evaluation.system_eval import draw_latencies, end_to_end, score, summarise  # noqa: E402
from src.pipeline import budgets, feature_matrix, seen_conditions, true_latency  # noqa: E402
from src.scheduler.dataset import build_records, expand_budgets  # noqa: E402
from src.scheduler.features import Standardiser  # noqa: E402
from src.scheduler.selector import MLP, DecomposedSelector, predict, train_mlp  # noqa: E402
from src.utils.common import load_split_data, p  # noqa: E402
from src.utils.config import load_config  # noqa: E402

FEATURE_SETS = {"all": [0, 1, 2, 3, 4, 5], "no_env": [3, 4, 5], "no_confidence": [0, 1, 2]}
ARCHS = {"linear": [], "mlp32": [32], "mlp64x2": [64, 64], "mlp128x3": [128, 128, 128]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="quick")
    ap.add_argument("--max-seconds", type=float, default=100)
    args = ap.parse_args()
    cfg = load_config(args.mode)
    setup()
    torch.set_num_threads(cfg["training"]["num_threads"])
    t0 = time.time()
    res = p(cfg, "results_dir") / "ablations"
    parts = res / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    art = p(cfg, "artifacts_dir")
    figd = p(cfg, "figures_dir") / "day06"
    d = load_split_data(cfg)
    tl, ov = true_latency(cfg), load_full_overheads(cfg)
    tuned = load_tuned(p(cfg, "results_dir") / "system" / "tuned_baselines.json")
    seeds = cfg["seeds"]["selector_seeds"]
    chosen = json.loads((p(cfg, "results_dir") / "scheduler" / "chosen.json").read_text())
    s = cfg["selector"]
    lam, mu = cfg["utility"]["lambda_cost"], cfg["utility"]["mu_late"]
    seen_b = budgets(cfg)
    conds = seen_conditions(cfg)
    rec = ScenarioCache(cfg, d, art).records(conds)
    rows = expand_budgets(rec, seen_b)
    rec_tr = build_records(cfg, "sched_train", conds, d, art)
    rec_va = build_records(cfg, "sched_val", conds, d, art)
    xtr, xva, xte = feature_matrix(rec_tr)[:, :6], feature_matrix(rec_va)[:, :6], feature_matrix(rec)[:, :6]

    def todo(name):
        f = parts / f"{name}.csv"
        if f.exists():
            return None
        if time.time() - t0 > args.max_seconds:
            print("status=paused (re-run to continue)")
            sys.exit(0)
        return f

    def eval_selector_with(ph_rec: np.ndarray, seed: int, lam_d=lam, mu_d=mu, use_threads=True) -> dict:
        runner = StrategyRunner(cfg, seed=seed, tuned=tuned, lat_seed=seed, overheads=ov)
        lat = draw_latencies(rows, tl, 30_000 + seed)
        sel = DecomposedSelector(None, [], runner.lat, lam_d, mu_d, use_threads=use_threads)
        ch, _ = sel.decide(None, rows["deadline"], rows["threads"], lat[:, 0],
                           p_correct=np.repeat(ph_rec, len(seen_b), axis=0))
        return summarise(score(rows, ch, end_to_end(ch, "probe", lat, rows["threads"], runner.ov), lam, mu))

    def train_corr(idx, hidden, seed, tr_mask=None):
        mask = np.ones(len(xtr), bool) if tr_mask is None else tr_mask
        std = Standardiser().fit(xtr[mask][:, idx])
        m = MLP(len(idx), hidden, 3, s["dropout"] if hidden else 0.0)
        train_mlp(m, std(xtr[mask][:, idx]), rec_tr["correct"][mask], std(xva[:, idx]), rec_va["correct"],
                  "bce", s["lr"], s["weight_decay"], s["epochs"], s["batch_size"], s["patience"], seed)
        return predict(m, std(xte[:, idx]), sigmoid=True)

    # ---- features
    for fs in ("no_env", "no_confidence"):
        if (parts / f"features_{fs}.csv").exists():
            continue
        for seed in seeds:
            f = todo(f"features_{fs}_s{seed}")
            if f:
                ph = train_corr(FEATURE_SETS[fs], chosen["hidden"], seed)
                pd.DataFrame([{"ablation": fs, "seed": seed, **eval_selector_with(ph, seed)}]).to_csv(f, index=False)
        pd.concat([pd.read_csv(parts / f"features_{fs}_s{sd}.csv") for sd in seeds]).to_csv(
            parts / f"features_{fs}.csv", index=False)

    # ---- full model reference, budget-unaware, no penalties
    f = todo("budget_penalties")
    if f:
        out = []
        for seed in seeds:
            ph = StrategyRunner(cfg, seed=seed, tuned=tuned, overheads=ov).p_hat(rec)
            out.append({"ablation": "full_selector", "seed": seed, **eval_selector_with(ph, seed)})
            out.append({"ablation": "no_budget_awareness", "seed": seed, **eval_selector_with(ph, seed, use_threads=False)})
            out.append({"ablation": "no_latency_penalties", "seed": seed, **eval_selector_with(ph, seed, 0.0, 0.0)})
        pd.DataFrame(out).to_csv(f, index=False)

    # ---- architectures (Day 04 models)
    f = todo("arch")
    if f:
        out = []
        for name, hidden in ARCHS.items():
            for seed in seeds:
                m = MLP(6, hidden, 3, s["dropout"] if hidden else 0.0)
                m.load_state_dict(torch.load(art / "selector" / f"corr_{name}_s{seed}.pt"))
                std = Standardiser(np.asarray(chosen["standardiser_corr"]["mean"], np.float32),
                                   np.asarray(chosen["standardiser_corr"]["std"], np.float32))
                ph = predict(m, std(xte), sigmoid=True)
                out.append({"arch": name, "seed": seed, **eval_selector_with(ph, seed)})
        pd.DataFrame(out).to_csv(f, index=False)

    # ---- training-set size (fraction of sched_train IMAGES; all their conditions kept)
    n_img = int(rec_tr["sample"].max()) + 1
    for frac in (0.1, 0.25, 0.5, 1.0):
        for seed in seeds[:3]:
            f = todo(f"datasize_{frac}_s{seed}")
            if f:
                keep = np.random.default_rng(seed).permutation(n_img)[: int(frac * n_img)]
                ph = train_corr(FEATURE_SETS["all"], chosen["hidden"], seed, np.isin(rec_tr["sample"], keep))
                pd.DataFrame([{"fraction": frac, "n_images": len(keep), "seed": seed,
                               **eval_selector_with(ph, seed)}]).to_csv(f, index=False)

    # ---- utility weighting (tau re-tuned on sched_val per setting; rules kept fixed)
    f = todo("weighting")
    if f:
        out = []
        val_rows = expand_budgets(rec_va, seen_b)
        for lw in (0.0, 0.1, 0.3):
            for mw in (0.0, 0.2, 1.0):
                r0 = StrategyRunner(cfg, seed=seeds[0], overheads=ov, lam=lw, mu=mw)
                vlat = draw_latencies(val_rows, tl, 10_000)

                def u_tau(t):
                    c = confidence_cascade(val_rows["probe"][:, 0], t, val_rows["deadline"], val_rows["threads"], vlat[:, 0], r0.lat)
                    e = end_to_end(c, "probe", vlat, val_rows["threads"], r0.ov)
                    return score(val_rows, c, e, lw, mw)["utility"].mean()

                tau, _ = tune_tau(u_tau)
                tw = {**tuned, "tau": tau}
                df = run_strategies(cfg, rec, seen_b, ["A_light", "B_medium", "C_heavy", "D_confidence", "E_rules",
                                                       "F_learned", "G_oracle"], seeds[:3], tl, tw, ov,
                                    runner_kwargs={"lam": lw, "mu": mw})
                df["lambda"], df["mu"], df["tau"] = lw, mw, tau
                out.append(df)
        pd.concat(out).to_csv(f, index=False)

    # ---- tau sensitivity (val curve used for choice; test curve shown only)
    f = todo("tau")
    if f:
        out = []
        for split, rr in (("sched_val", rec_va), ("test", rec)):
            rws = expand_budgets(rr, seen_b)
            r0 = StrategyRunner(cfg, seed=seeds[0], overheads=ov)
            lat = draw_latencies(rws, tl, 40_000)
            for t in np.round(np.linspace(0.3, 1.0, 15), 3):
                c = confidence_cascade(rws["probe"][:, 0], t, rws["deadline"], rws["threads"], lat[:, 0], r0.lat)
                out.append({"split": split, "tau": t, **summarise(score(rws, c, end_to_end(c, "probe", lat, rws["threads"], r0.ov), lam, mu))})
        pd.DataFrame(out).to_csv(f, index=False)

    # ---- fine deadline sweep
    f = todo("deadline")
    if f:
        dl = [0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0, 16.0]
        df = run_strategies(cfg, rec, [(t, dd) for t in cfg["benchmark"]["seen_threads"] for dd in dl],
                            ["A_light", "B_medium", "C_heavy", "E_rules", "F_learned", "G_oracle"], seeds[:2],
                            tl, tuned, ov, group_by=["threads", "deadline"])
        df.to_csv(f, index=False)

    # ================= summaries and figures
    feat = pd.concat([pd.read_csv(parts / "features_no_env.csv"), pd.read_csv(parts / "features_no_confidence.csv"),
                      pd.read_csv(parts / "budget_penalties.csv")])
    abl = mean_sd(feat, ["ablation"], ["utility", "deadline_aware_acc", "violation_rate", "mean_latency_ms", "frac_light"])
    sys_tab = pd.read_csv(p(cfg, "results_dir") / "system" / "strategy_overall.csv")
    static_best = sys_tab[sys_tab.strategy.isin(["A_light", "B_medium", "C_heavy"])].groupby("strategy").utility.mean().max()
    extra = pd.DataFrame([{"ablation": "no_adaptive_selection (best static)", "utility_mean": static_best}])
    abl = pd.concat([abl, extra], ignore_index=True)
    abl.to_csv(res / "ablation_summary.csv", index=False)
    arch = mean_sd(pd.read_csv(parts / "arch.csv"), ["arch"], ["utility", "deadline_aware_acc"])
    arch.to_csv(res / "arch_decision_utility.csv", index=False)
    ds = mean_sd(pd.concat([pd.read_csv(parts / f"datasize_{fr}_s{sd}.csv") for fr in (0.1, 0.25, 0.5, 1.0)
                            for sd in seeds[:3]]), ["fraction", "n_images"], ["utility", "deadline_aware_acc"])
    ds.to_csv(res / "datasize_summary.csv", index=False)
    wt = pd.read_csv(parts / "weighting.csv")
    wts = mean_sd(wt, ["lambda", "mu", "strategy"], ["utility", "deadline_aware_acc", "mean_latency_ms"])
    wts.to_csv(res / "weighting_summary.csv", index=False)
    tau = pd.read_csv(parts / "tau.csv")
    dl = pd.read_csv(parts / "deadline.csv").groupby(["strategy", "threads", "deadline"]).mean(numeric_only=True).reset_index()
    dl.to_csv(res / "deadline_sweep.csv", index=False)
    pd.set_option("display.width", 200)
    print(abl.round(4).to_string(index=False))
    print(arch.round(4).to_string(index=False))
    print(ds.round(4).to_string(index=False))
    w = wts.pivot_table(index=["lambda", "mu"], columns="strategy", values="utility_mean")
    print(w.round(4).to_string())

    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    order = ["full_selector", "no_env", "no_confidence", "no_budget_awareness", "no_latency_penalties",
             "no_adaptive_selection (best static)"]
    a = abl.set_index("ablation").loc[order]
    axes[0].barh(range(len(order)), a.utility_mean, xerr=a.utility_std.fillna(0), color="#C44E52")
    axes[0].set_yticks(range(len(order)), order, fontsize=7)
    axes[0].invert_yaxis()
    axes[0].set(xlabel="mean utility (test)", title="Ablations", xlim=(a.utility_mean.min() - 0.02, a.utility_mean.max() + 0.01))
    axes[1].errorbar(ds.n_images, ds.utility_mean, yerr=ds.utility_std, fmt="o-", color="#C44E52")
    axes[1].axhline(static_best, ls="--", color="#4C72B0", label="best static")
    axes[1].set(xscale="log", xlabel="sched_train images used", ylabel="mean utility", title="Training-set size")
    axes[1].legend()
    for split, ls in (("sched_val", "-"), ("test", "--")):
        t = tau[tau.split == split]
        axes[2].plot(t.tau, t.utility, ls, color="#8172B3", label=split)
    axes[2].axvline(tuned["tau"], color="k", lw=0.8, ls=":", label=f"chosen tau={tuned['tau']}")
    axes[2].set(xlabel="confidence threshold tau", ylabel="utility (cascade D)", title="Threshold sensitivity")
    axes[2].legend(fontsize=7)
    save(fig, figd / "ablations_datasize_tau.png")

    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
    for ax, T in zip(axes, cfg["benchmark"]["seen_threads"]):
        for st in ["A_light", "B_medium", "C_heavy", "E_rules", "F_learned", "G_oracle"]:
            q = dl[(dl.strategy == st) & (dl.threads == T)]
            ax.plot(q.deadline, q.utility, "-" if st != "G_oracle" else ":", color=STRATEGY_COLORS[st], label=st)
        plain_log_x(ax, [1, 2, 4, 8, 16])
        ax.set(title=f"{T} thread(s)", xlabel="deadline (ms)", ylim=(-0.6, 0.5))
    axes[0].set_ylabel("mean utility")
    axes[-1].legend(fontsize=6)
    save(fig, figd / "utility_vs_deadline_sweep.png")

    fig, ax = plt.subplots(figsize=(6, 3))
    combos = list(w.index)
    for st in ["A_light", "B_medium", "D_confidence", "E_rules", "F_learned"]:
        ax.plot(range(len(combos)), w[st].values, "o-", ms=3, color=STRATEGY_COLORS[st], label=st)
    ax.set_xticks(range(len(combos)), [f"λ={a:g}\nμ={b:g}" for a, b in combos], fontsize=6)
    ax.set(ylabel="mean utility (test)", title="Utility weighting sensitivity")
    ax.legend(fontsize=6)
    save(fig, figd / "utility_weighting.png")
    print("status=done")


if __name__ == "__main__":
    main()
