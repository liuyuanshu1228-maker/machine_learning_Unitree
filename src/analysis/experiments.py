"""Shared helpers for Day 06 analyses: build test scenarios and evaluate strategies on them."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.corruptions.corruptions import condition_list
from src.evaluation.metrics import expected_calibration_error
from src.evaluation.runner import StrategyRunner
from src.evaluation.system_eval import draw_latencies, summarise
from src.models.zoo import TIERS
from src.pipeline import budgets
from src.scheduler.dataset import build_records, expand_budgets


def scenarios(cfg: dict) -> dict[str, tuple[list, list]]:
    """name -> (conditions, budgets). Only the first is in-distribution."""
    c, b = cfg["corruptions"], cfg["benchmark"]
    seen_c = condition_list(c["seen_types"], c["seen_severities"])
    unseen_sev = [(t, s) for t in c["seen_types"] for s in c["severities"] if s not in c["seen_severities"]]
    unseen_type = [(t, s) for t in c["types"] if t not in c["seen_types"] for s in c["severities"]]
    unseen_t = [t for t in b["thread_settings"] if t not in b["seen_threads"]]
    seen_b = budgets(cfg)
    return {
        "in_distribution": (seen_c, seen_b),
        "unseen_severity": (unseen_sev, seen_b),
        "unseen_corruption_type": (unseen_type, seen_b),
        "unseen_threads": (seen_c, budgets(cfg, unseen_t, "deadlines_ms")),
        "unseen_deadlines": (seen_c, budgets(cfg, "seen_threads", "unseen_deadlines_ms")),
        "unseen_threads_and_deadlines": (seen_c, budgets(cfg, unseen_t, "unseen_deadlines_ms")),
    }


class ScenarioCache:
    """Caches test records per condition set (building them recomputes image statistics)."""

    def __init__(self, cfg, data, artifacts_dir):
        self.cfg, self.data, self.art, self._c = cfg, data, artifacts_dir, {}

    def records(self, conds):
        key = tuple(conds)
        if key not in self._c:
            self._c[key] = build_records(self.cfg, "test", list(conds), self.data, self.art)
        return self._c[key]


def run_strategies(cfg, rec, bud, strategies, seeds, true_lat, tuned, overheads,
                   runner_kwargs: dict | None = None, lat_seed_base: int = 30_000,
                   group_by: list[str] | None = None) -> pd.DataFrame:
    rows = expand_budgets(rec, bud)
    out = []
    for seed in seeds:
        runner = StrategyRunner(cfg, seed=seed, tuned=tuned, lat_seed=seed, overheads=overheads,
                                **(runner_kwargs or {}))
        lat = draw_latencies(rows, true_lat, lat_seed_base + seed)
        ph = None
        if "F_learned" in strategies:
            ph = np.repeat(runner.p_hat(rec), len(bud), axis=0)
        scored = runner.evaluate(rows, lat, strategies, p_hat=ph)
        for k, sc in scored.items():
            if group_by:
                keys = pd.DataFrame({g: rows[g] for g in group_by})
                for vals, idx in keys.groupby(group_by).indices.items():
                    m = np.zeros(len(keys), bool)
                    m[idx] = True
                    vals = vals if isinstance(vals, tuple) else (vals,)
                    out.append({"strategy": k, "seed": seed, **dict(zip(group_by, vals)), **summarise(sc, m)})
            else:
                out.append({"strategy": k, "seed": seed, **summarise(sc)})
    return pd.DataFrame(out)


def selector_quality(p_hat: np.ndarray, correct: np.ndarray) -> dict:
    """AUROC and ECE of each correctness head."""
    out = {}
    for k, tier in enumerate(TIERS):
        y = correct[:, k].astype(int)
        out[f"auroc_{tier}"] = float(roc_auc_score(y, p_hat[:, k])) if 0 < y.mean() < 1 else np.nan
        out[f"ece_{tier}"] = expected_calibration_error(np.stack([1 - p_hat[:, k], p_hat[:, k]], 1), y)
        out[f"mean_p_{tier}"] = float(p_hat[:, k].mean())
        out[f"acc_{tier}"] = float(y.mean())
    return out


def mean_sd(df: pd.DataFrame, by: list[str], cols: list[str]) -> pd.DataFrame:
    g = df.groupby(by)[cols].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    return g.reset_index()
