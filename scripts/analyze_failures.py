"""Day 06: failure analysis, accuracy-efficiency Pareto frontier and statistical summary.

Usage: python scripts/analyze_failures.py --mode quick
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.experiments import ScenarioCache  # noqa: E402
from src.analysis.plotting import STRATEGY_COLORS, plt, save, setup  # noqa: E402
from src.baselines.strategies import confidence_cascade  # noqa: E402
from src.corruptions.corruptions import condition_list, condition_name, corrupt  # noqa: E402
from src.data.cifar import CLASSES  # noqa: E402
from src.evaluation.metrics import softmax  # noqa: E402
from src.evaluation.runner import ALL, PATHS, StrategyRunner, load_full_overheads, load_tuned  # noqa: E402
from src.evaluation.system_eval import draw_latencies, end_to_end, score, summarise  # noqa: E402
from src.models.zoo import TIERS  # noqa: E402
from src.pipeline import budgets, seen_conditions, true_latency  # noqa: E402
from src.scheduler.dataset import expand_budgets  # noqa: E402
from src.scheduler.selector import DecomposedSelector  # noqa: E402
from src.utils.common import load_split_data, p  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def pareto_front(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Indices of points not dominated (lower x and higher y are better), sorted by x."""
    order = np.argsort(x)
    front, best = [], -np.inf
    for i in order:
        if y[i] > best:
            front.append(i)
            best = y[i]
    return np.array(front)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="quick")
    cfg = load_config(ap.parse_args().mode)
    setup()
    res = p(cfg, "results_dir") / "failures"
    res.mkdir(parents=True, exist_ok=True)
    figd = p(cfg, "figures_dir") / "day06"
    art = p(cfg, "artifacts_dir")
    d = load_split_data(cfg)
    c = cfg["corruptions"]
    lam, mu = cfg["utility"]["lambda_cost"], cfg["utility"]["mu_late"]

    # ---- 1. confident errors of each perception model, by corruption type (test)
    rows = []
    for name, sev in condition_list(c["types"], c["severities"]):
        z = np.load(art / "preds" / "test" / f"{condition_name(name, sev)}.npz")
        for tier in TIERS:
            pr = softmax(z[f"logits_{tier}"].astype(np.float32))
            wrong = pr.argmax(1) != z["y"]
            conf = pr.max(1)
            rows.append({"corruption": name, "severity": sev, "tier": tier, "error_rate": wrong.mean(),
                         "confident_error_rate": (wrong & (conf >= 0.9)).mean(),
                         "share_of_errors_confident": (wrong & (conf >= 0.9)).sum() / max(wrong.sum(), 1)})
    ce = pd.DataFrame(rows)
    ce.to_csv(res / "confident_errors.csv", index=False)
    cet = ce.groupby(["corruption", "tier"])[["error_rate", "confident_error_rate", "share_of_errors_confident"]].mean()
    print(cet.unstack("tier").round(3).to_string())

    # ---- 2. visual examples: heavy model confidently wrong
    picks = [("gaussian_noise", 3), ("motion_blur", 3), ("contrast", 4), ("occlusion", 4)]
    fig, axes = plt.subplots(len(picks), 4, figsize=(7.5, 8.2))
    for r, (name, sev) in enumerate(picks):
        z = np.load(art / "preds" / "test" / f"{condition_name(name, sev)}.npz")
        ph = softmax(z["logits_heavy"].astype(np.float32))
        pl = softmax(z["logits_light"].astype(np.float32))
        bad = np.flatnonzero((ph.argmax(1) != z["y"]) & (ph.max(1) >= 0.9))[:4]
        imgs = corrupt(d["x_test"][bad], name, sev, cfg["corruptions"]["seed"] + 2000)
        for j, (i, im) in enumerate(zip(bad, imgs)):
            ax = axes[r, j]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.set_title(f"true {CLASSES[z['y'][i]]}\nheavy {CLASSES[ph[i].argmax()]} ({ph[i].max():.2f})\n"
                         f"light {CLASSES[pl[i].argmax()]} ({pl[i].max():.2f})", fontsize=6)
        axes[r, 0].set_ylabel(f"{name} s{sev}", fontsize=7)
    fig.suptitle("Heavy model confidently wrong (confidence >= 0.9), test images", fontsize=9)
    save(fig, figd / "failure_examples_confident_errors.png")
    # ensure the corruption seed used for display matches evaluate_conditions.py
    assert cfg["corruptions"]["seed"] + 2000 == cfg["corruptions"]["seed"] + 1000 * 2

    # ---- 3. decision-level failure taxonomy of the learned selector (test, seen settings, seed 0)
    tl, ov = true_latency(cfg), load_full_overheads(cfg)
    tuned = load_tuned(p(cfg, "results_dir") / "system" / "tuned_baselines.json")
    seed = cfg["seeds"]["selector_seeds"][0]
    runner = StrategyRunner(cfg, seed=seed, tuned=tuned, lat_seed=seed, overheads=ov)
    cache = ScenarioCache(cfg, d, art)
    seen_b = budgets(cfg)
    rec = cache.records(seen_conditions(cfg))
    rws = expand_budgets(rec, seen_b)
    lat = draw_latencies(rws, tl, 50_000)
    ph = np.repeat(runner.p_hat(rec), len(seen_b), axis=0)
    ch = runner.decide(rws, lat, ["F_learned"], p_hat=ph)["F_learned"]
    e2e = end_to_end(ch, "probe", lat, rws["threads"], runner.ov)
    sc = score(rws, ch, e2e, lam, mu)
    light_ok = rws["correct"][:, 0] == 1
    esc = ch > 0
    # what an escalation to each model would have delivered (correct and on time)
    ovh = np.vectorize(runner.ov.probe_decision_ms.get)(rws["threads"])
    alt_ok = np.stack([rws["correct"][:, k] * ((lat[:, 0] + ovh + (lat[:, k] if k else 0)) <= rws["deadline"])
                       for k in range(3)], 1)
    tax = pd.DataFrame({
        "ctype": rws["ctype"], "threads": rws["threads"], "deadline": rws["deadline"],
        "unnecessary_escalation": esc & light_ok,
        "harmful_escalation": esc & light_ok & (sc["correct"] == 0),
        "missed_escalation": (~esc) & (~light_ok) & (alt_ok[:, 1:].max(1) == 1),
        "deadline_failure": ~sc["on_time"],
        "escalated": esc,
    })
    tsum = tax.groupby("ctype")[["escalated", "unnecessary_escalation", "harmful_escalation",
                                 "missed_escalation", "deadline_failure"]].mean()
    tsum.loc["ALL"] = tax[tsum.columns].mean()
    tsum.to_csv(res / "selector_failure_taxonomy_by_condition.csv")
    tb = tax.groupby(["threads", "deadline"])[["escalated", "unnecessary_escalation", "missed_escalation",
                                                "deadline_failure"]].mean()
    tb.to_csv(res / "selector_failure_taxonomy_by_budget.csv")
    print(tsum.round(4).to_string())
    print(tb.round(4).to_string())

    # ---- 4. where static policies beat the learned selector (mean over seeds)
    out = []
    pb = pd.read_csv(p(cfg, "results_dir") / "system" / "strategy_by_budget.csv")
    pbm = pb.groupby(["strategy", "threads", "deadline"]).utility.mean().unstack("strategy")
    for (t, dl), r in pbm.iterrows():
        best = r[["A_light", "B_medium", "C_heavy"]].idxmax()
        out.append({"slice": f"budget T={t} D={dl}", "best_static": best, "best_static_utility": r[best],
                    "F_learned": r["F_learned"], "F_minus_best_static": r["F_learned"] - r[best]})
    pc = pd.read_csv(p(cfg, "results_dir") / "system" / "strategy_by_corruption.csv")
    pcm = pc.groupby(["strategy", "ctype"]).utility.mean().unstack("strategy")
    for ct, r in pcm.iterrows():
        best = r[["A_light", "B_medium", "C_heavy"]].idxmax()
        out.append({"slice": f"condition {ct}", "best_static": best, "best_static_utility": r[best],
                    "F_learned": r["F_learned"], "F_minus_best_static": r["F_learned"] - r[best]})
    gm = pd.read_csv(p(cfg, "results_dir") / "generalisation" / "strategy_by_scenario.csv")
    gmm = gm.pivot(index="scenario", columns="strategy", values="utility_mean")
    for sc_name, r in gmm.iterrows():
        best = r[["A_light", "B_medium", "C_heavy"]].idxmax()
        out.append({"slice": f"scenario {sc_name}", "best_static": best, "best_static_utility": r[best],
                    "F_learned": r["F_learned"], "F_minus_best_static": r["F_learned"] - r[best]})
    sb = pd.DataFrame(out)
    sb.to_csv(res / "static_vs_learned.csv", index=False)
    print(sb.round(4).to_string(index=False))

    # ---- 5. accuracy-efficiency Pareto frontier (seed 0, test, seen settings)
    pts = []
    for k in ["A_light", "B_medium", "C_heavy", "E_rules", "G_oracle"]:
        chk = runner.decide(rws, lat, [k])[k]
        s = summarise(score(rws, chk, end_to_end(chk, PATHS[k], lat, rws["threads"], runner.ov), lam, mu))
        pts.append({"family": k, "param": "", **s})
    for tau in np.round(np.linspace(0.3, 1.0, 8), 2):
        chk = confidence_cascade(rws["probe"][:, 0], tau, rws["deadline"], rws["threads"], lat[:, 0], runner.lat)
        s = summarise(score(rws, chk, end_to_end(chk, "probe", lat, rws["threads"], runner.ov), lam, mu))
        pts.append({"family": "D_confidence", "param": f"tau={tau}", **s})
    for lw in (0.0, 0.05, 0.1, 0.2, 0.4, 0.8):
        sel = DecomposedSelector(None, [], runner.lat, lw, mu)
        chk, _ = sel.decide(None, rws["deadline"], rws["threads"], lat[:, 0], p_correct=ph)
        s = summarise(score(rws, chk, end_to_end(chk, "probe", lat, rws["threads"], runner.ov), lam, mu))
        pts.append({"family": "F_learned", "param": f"lambda={lw}", **s})
    pp = pd.DataFrame(pts)
    dep = pp[pp.family != "G_oracle"].reset_index(drop=True)
    fr = pareto_front(dep.mean_latency_ms.values, dep.deadline_aware_acc.values)
    dep["on_pareto_front"] = False
    dep.loc[fr, "on_pareto_front"] = True
    pd.concat([dep, pp[pp.family == "G_oracle"]]).to_csv(res / "pareto_points.csv", index=False)
    print(dep[["family", "param", "mean_latency_ms", "deadline_aware_acc", "on_pareto_front"]].round(4).to_string(index=False))
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    for fam in dep.family.unique():
        q = dep[dep.family == fam]
        ax.plot(q.mean_latency_ms, q.deadline_aware_acc, "o-" if len(q) > 1 else "o", ms=4,
                color=STRATEGY_COLORS[fam], label=fam)
    f_ = dep.loc[fr].sort_values("mean_latency_ms")
    ax.plot(f_.mean_latency_ms, f_.deadline_aware_acc, "k--", lw=0.8, label="Pareto front (deployable)")
    o = pp[pp.family == "G_oracle"].iloc[0]
    ax.plot(o.mean_latency_ms, o.deadline_aware_acc, "*", ms=9, color="#7f7f7f", label="G_oracle (not deployable)")
    ax.set(xlabel="mean end-to-end latency (ms)", ylabel="deadline-aware accuracy",
           title="Accuracy-efficiency trade-off (test, seen settings)")
    ax.legend(fontsize=6)
    save(fig, figd / "pareto_frontier.png")


if __name__ == "__main__":
    main()
