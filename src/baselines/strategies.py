"""Non-learned model-selection strategies (A-E) and the offline oracle (G).

All tunable thresholds are fitted on ``sched_val`` only (see ``tune_*``).
"""
from __future__ import annotations

import itertools

import numpy as np

from src.models.zoo import TIERS
from src.scheduler.latency_model import SelectorLatencyModel
from src.scheduler.utility import realised_utility

LIGHT, MEDIUM, HEAVY = 0, 1, 2


def static_choice(n: int, tier: str) -> np.ndarray:
    """A / B / C: always the same model."""
    return np.full(n, TIERS.index(tier))


def confidence_cascade(maxprob: np.ndarray, tau: float, deadline, threads, probe_lat,
                       lat: SelectorLatencyModel, min_on_time: float = 0.95) -> np.ndarray:
    """D: keep the light probe's answer if its max softmax probability >= tau; otherwise
    escalate to the most accurate model whose end-to-end on-time probability is at least
    ``min_on_time`` (heavy, then medium); if neither fits, keep the light answer."""
    q, _ = lat.stats(deadline, threads, probe_lat)
    choice = np.full(len(maxprob), LIGHT)
    esc = maxprob < tau
    choice[esc & (q[:, MEDIUM] >= min_on_time)] = MEDIUM
    choice[esc & (q[:, HEAVY] >= min_on_time)] = HEAVY
    return choice


def static_fit_probability(deadline, threads, stats_ms: dict[int, float],
                           samples: dict[tuple[str, int], np.ndarray], seen: list[int]) -> np.ndarray:
    """(N,3) P(stats overhead + model latency <= D) using seen-budget distributions.
    Unseen thread budgets are mapped to the nearest seen budget in log space."""
    deadline = np.asarray(deadline, float)
    threads = np.asarray(threads)
    seen_arr = np.asarray(sorted(seen))
    mapped = seen_arr[np.abs(np.log2(threads[:, None]) - np.log2(seen_arr[None])).argmin(1)]
    q = np.empty((len(deadline), len(TIERS)))
    for t in seen_arr:
        sel = mapped == t
        for k, tier in enumerate(TIERS):
            s = np.sort(samples[(tier, int(t))] + stats_ms[int(t)])
            q[sel, k] = np.searchsorted(s, deadline[sel], side="right") / len(s)
    return q


def rule_based(env: np.ndarray, fit_prob: np.ndarray, thr: dict, min_on_time: float = 0.95) -> np.ndarray:
    """E: hand-designed rules.

    * an image is "degraded" if it is dark, low-contrast or blurry/noisy (sharpness far
      from the clean range), using thresholds on the cheap image statistics;
    * degraded images get ``thr["degraded_action"]`` and other images get
      ``thr["normal_action"]`` (model indices), each falling back to the largest cheaper
      model that fits the deadline (P(on time) >= ``min_on_time``), and finally to light.
    """
    bright, contr, sharp = env[:, 0], env[:, 1], env[:, 2]
    degraded = ((bright < thr["bright"]) | (contr < thr["contrast"])
                | (sharp < thr["sharp_lo"]) | (sharp > thr["sharp_hi"]))
    fits = fit_prob >= min_on_time
    fits[:, LIGHT] = True
    target = np.where(degraded, int(thr.get("degraded_action", HEAVY)), int(thr.get("normal_action", MEDIUM)))
    choice = np.full(len(env), LIGHT)
    for k in (MEDIUM, HEAVY):  # largest model <= target that fits
        choice[(target >= k) & fits[:, k]] = k
    return choice


def oracle(correct: np.ndarray, lat: np.ndarray, deadline, lam: float, mu: float) -> np.ndarray:
    """G (NOT deployable): with hindsight of correctness and of the realised latency of
    every model, run the single model with the highest realised utility."""
    u = np.stack([realised_utility(correct[:, k], lat[:, k], deadline, lam, mu) for k in range(len(TIERS))], 1)
    return u.argmax(1)


def tune_tau(evaluate, grid=None) -> tuple[float, dict]:
    """Pick the confidence threshold maximising ``evaluate(tau) -> mean utility``."""
    grid = np.round(np.linspace(0.3, 1.0, 36), 3) if grid is None else grid
    scores = {float(t): float(evaluate(t)) for t in grid}
    best = max(scores, key=scores.get)
    return best, scores


def tune_rules(env_clean: np.ndarray, evaluate) -> tuple[dict, float]:
    """Grid-search rule thresholds (quantiles of the *clean* sched_val image statistics, so
    they mean "unusually dark / flat / blurry / noisy") and the action for degraded and
    normal images."""
    qs = [0.0, 0.05, 0.1, 0.2]
    best, best_u = None, -np.inf
    for qb, qc, ql, qh in itertools.product(qs, qs, qs, qs):
        base = {"bright": np.quantile(env_clean[:, 0], qb) if qb else -np.inf,
                "contrast": np.quantile(env_clean[:, 1], qc) if qc else -np.inf,
                "sharp_lo": np.quantile(env_clean[:, 2], ql) if ql else -np.inf,
                "sharp_hi": np.quantile(env_clean[:, 2], 1 - qh) if qh else np.inf}
        for da in (LIGHT, MEDIUM, HEAVY):
            for na in (MEDIUM, HEAVY):
                thr = {**base, "degraded_action": da, "normal_action": na}
                u = evaluate(thr)
                if u > best_u:
                    best, best_u = thr, u
    return {k: float(v) for k, v in best.items()}, float(best_u)
