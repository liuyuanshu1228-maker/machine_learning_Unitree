"""Glue shared by the Day 04-06 scripts: budgets, latency models, overheads, features."""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from src.benchmarking.latency import EmpiricalLatency, num_threads, time_callable
from src.corruptions.corruptions import condition_list
from src.models.zoo import TIERS
from src.scheduler.features import Standardiser, budget_features, image_stats, probe_features
from src.scheduler.latency_model import SelectorLatencyModel
from src.scheduler.selector import MLP
from src.utils.common import p


def latency_samples(cfg: dict, threads=None) -> dict[tuple[str, int], np.ndarray]:
    ts = cfg["benchmark"]["thread_settings"] if threads is None else threads
    return {(tier, t): np.load(p(cfg, "artifacts_dir") / "latency" / f"{tier}_t{t}.npy")
            for t in ts for tier in TIERS}


def true_latency(cfg: dict) -> dict[tuple[str, int], EmpiricalLatency]:
    return {k: EmpiricalLatency(v) for k, v in latency_samples(cfg).items()}


def budgets(cfg: dict, threads_key: str = "seen_threads", deadlines_key: str = "deadlines_ms"):
    b = cfg["benchmark"]
    ts = b[threads_key] if isinstance(threads_key, str) else threads_key
    ds = b[deadlines_key] if isinstance(deadlines_key, str) else deadlines_key
    if ds is None:
        raise ValueError("deadlines are not set in the config (set on Day 03)")
    return [(int(t), float(d)) for t in ts for d in ds]


def seen_conditions(cfg: dict):
    c = cfg["corruptions"]
    return condition_list(c["seen_types"], c["seen_severities"])


def load_overheads(cfg: dict) -> dict:
    d = json.loads((p(cfg, "results_dir") / "scheduler" / "overheads.json").read_text())
    return {k: {int(t): v for t, v in d[k].items()} for k in ("probe_decision_ms", "stats_ms")}


def selector_latency_model(cfg: dict, overheads: dict, seed: int = 0) -> SelectorLatencyModel:
    seen = cfg["benchmark"]["seen_threads"]
    return SelectorLatencyModel(latency_samples(cfg, seen), seen, overheads["probe_decision_ms"], seed=seed)


def feature_matrix(rows: dict, probe_latency: np.ndarray | None = None) -> np.ndarray:
    """Raw (unstandardised) 9-column matrix in ``ALL_FEATURES`` order."""
    cols = [rows["env"], rows["probe"]]
    if "deadline" in rows:
        pl = np.ones(len(rows["y"])) if probe_latency is None else probe_latency
        cols.append(budget_features(rows["deadline"], rows["threads"], pl))
    else:
        cols.append(np.zeros((len(rows["y"]), 3), np.float32))
    return np.concatenate(cols, 1).astype(np.float32)


def measure_overheads(cfg: dict, x_u8: np.ndarray, repeats: int = 300) -> dict:
    """Measured per-sample cost of (a) image statistics and (b) the full probe-side decision
    work excluding the probe forward pass (image stats + probe features + standardise + MLP)."""
    mlp = MLP(6, cfg["selector"]["hidden"], 3).eval()
    zs = Standardiser(np.zeros(6, np.float32), np.ones(6, np.float32))
    logits = np.random.default_rng(0).normal(size=(len(x_u8), 10)).astype(np.float32)
    out = {"probe_decision_ms": {}, "stats_ms": {}}

    def decision(i):
        f = np.concatenate([image_stats(x_u8[i:i + 1]), probe_features(logits[i:i + 1])], 1)
        with torch.no_grad():
            mlp(torch.from_numpy(zs(f)))

    for t in cfg["benchmark"]["thread_settings"]:
        with num_threads(t):
            out["stats_ms"][t] = float(np.median(time_callable(lambda i: image_stats(x_u8[i:i + 1]),
                                                               len(x_u8), 20, repeats)))
            out["probe_decision_ms"][t] = float(np.median(time_callable(decision, len(x_u8), 20, repeats)))
    out["measured_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return out
