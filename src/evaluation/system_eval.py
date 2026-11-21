"""System-level (deadline-aware) evaluation of model-selection strategies.

Each evaluated row is (record, thread budget T, deadline D). Latency of every model is
drawn from the *measured* distribution for (model, T) with a seeded RNG (common random
numbers: every strategy sees the same draws), and overheads measured on the same machine
are added. A strategy is described by
    choice   (N,) index into TIERS of the model whose answer is used
    path     "static"  : run only the chosen model
             "probe"   : run light probe (+ features + selector), then the chosen model if not light
             "stats"   : compute cheap image statistics, then run the chosen model
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.benchmarking.latency import EmpiricalLatency
from src.models.zoo import TIERS
from src.scheduler.utility import realised_utility


@dataclass
class Overheads:
    """Measured per-sample overheads (ms) by thread budget."""
    probe_decision_ms: dict[int, float]   # probe features + standardise + selector MLP
    stats_ms: dict[int, float]            # image statistics only (rule-based strategy)


def draw_latencies(rows: dict, true_lat: dict[tuple[str, int], EmpiricalLatency], seed: int) -> np.ndarray:
    """(N, 3) latency draw for each model under each row's thread budget."""
    rng = np.random.default_rng(seed)
    n = len(rows["y"])
    out = np.empty((n, len(TIERS)))
    for t in np.unique(rows["threads"]):
        sel = rows["threads"] == t
        for k, tier in enumerate(TIERS):
            out[sel, k] = true_lat[(tier, int(t))].sample(int(sel.sum()), rng)
    return out


def end_to_end(choice: np.ndarray, path: str, lat: np.ndarray, threads: np.ndarray, ov: Overheads) -> np.ndarray:
    chosen = lat[np.arange(len(choice)), choice]
    if path == "static":
        return chosen
    if path == "probe":
        o = np.vectorize(ov.probe_decision_ms.get)(threads)
        return lat[:, 0] + o + np.where(choice == 0, 0.0, chosen)
    if path == "stats":
        return np.vectorize(ov.stats_ms.get)(threads) + chosen
    raise ValueError(path)


def score(rows: dict, choice: np.ndarray, latency: np.ndarray, lam: float, mu: float) -> dict[str, np.ndarray]:
    correct = rows["correct"][np.arange(len(choice)), choice]
    on_time = latency <= rows["deadline"]
    return {"correct": correct, "on_time": on_time, "latency": latency,
            "utility": realised_utility(correct, latency, rows["deadline"], lam, mu),
            "choice": choice}


def summarise(per_row: dict[str, np.ndarray], mask: np.ndarray | None = None) -> dict:
    m = np.ones(len(per_row["utility"]), bool) if mask is None else mask
    ch = per_row["choice"][m]
    out = {
        "utility": float(per_row["utility"][m].mean()),
        "deadline_aware_acc": float((per_row["correct"][m] * per_row["on_time"][m]).mean()),
        "accuracy_ignoring_deadline": float(per_row["correct"][m].mean()),
        "violation_rate": float(1 - per_row["on_time"][m].mean()),
        "mean_latency_ms": float(per_row["latency"][m].mean()),
        "p95_latency_ms": float(np.percentile(per_row["latency"][m], 95)),
    }
    for k, tier in enumerate(TIERS):
        out[f"frac_{tier}"] = float((ch == k).mean())
    return out


def breakdown(per_row: dict, rows: dict, by: list[str]) -> pd.DataFrame:
    keys = pd.DataFrame({b: rows[b] for b in by})
    recs = []
    for vals, idx in keys.groupby(by).indices.items():
        mask = np.zeros(len(keys), bool)
        mask[idx] = True
        vals = vals if isinstance(vals, tuple) else (vals,)
        recs.append({**dict(zip(by, vals)), **summarise(per_row, mask)})
    return pd.DataFrame(recs)
