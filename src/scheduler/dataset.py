"""Per-sample records for selector training and system evaluation.

A record = one image under one environmental condition, with
    env   (N,3)  image statistics of the corrupted image (runtime-available)
    probe (N,3)  light-model max-prob / entropy / margin (runtime-available)
    correct (N,3) whether light / medium / heavy is correct (measured; TARGET only)
    pred  (N,3)  predicted class of each model, y (N,), condition name (N,)
Ground truth and medium/heavy outputs are used only as training targets and for scoring.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.corruptions.corruptions import condition_name, corrupt
from src.models.zoo import TIERS
from src.scheduler.features import image_stats, probe_features


def _split_seed(cfg: dict, split: str) -> int:
    # must match scripts/evaluate_conditions.py
    return cfg["corruptions"]["seed"] + 1000 * {"sched_train": 0, "sched_val": 1, "test": 2}[split]


def build_records(cfg: dict, split: str, conditions: list[tuple[str, int]], data: dict,
                  artifacts_dir: Path) -> dict[str, np.ndarray]:
    parts = {k: [] for k in ("env", "probe", "correct", "pred", "y", "cond", "ctype", "sev", "sample")}
    for name, sev in conditions:
        cname = condition_name(name, sev)
        z = np.load(artifacts_dir / "preds" / split / f"{cname}.npz")
        cache = artifacts_dir / "env_stats" / split / f"{cname}.npy"
        if cache.exists():
            env = np.load(cache)
        else:
            env = image_stats(corrupt(data[f"x_{split}"], name, sev, _split_seed(cfg, split)))
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, env)
        y = z["y"]
        logits = {t: z[f"logits_{t}"].astype(np.float32) for t in TIERS}
        pred = np.stack([logits[t].argmax(1) for t in TIERS], 1)
        parts["env"].append(env)
        parts["probe"].append(probe_features(logits["light"]))
        parts["pred"].append(pred)
        parts["correct"].append((pred == y[:, None]).astype(np.float32))
        parts["y"].append(y)
        parts["cond"].append(np.full(len(y), cname))
        parts["ctype"].append(np.full(len(y), name))
        parts["sev"].append(np.full(len(y), sev))
        parts["sample"].append(np.arange(len(y)))
    return {k: np.concatenate(v) for k, v in parts.items()}


def expand_budgets(rec: dict, budgets: list[tuple[int, float]], rng: np.random.Generator | None = None,
                   per_record: int | None = None) -> dict:
    """Cross records with budgets (T, D). With ``per_record=k`` each record gets k randomly
    chosen budgets instead of all of them (used to keep selector training sets small)."""
    n, b = len(rec["y"]), len(budgets)
    if per_record is None:
        ri = np.repeat(np.arange(n), b)
        bi = np.tile(np.arange(b), n)
    else:
        ri = np.repeat(np.arange(n), per_record)
        bi = rng.integers(0, b, n * per_record)
    out = {k: v[ri] for k, v in rec.items()}
    bud = np.asarray(budgets, float)
    out["threads"] = bud[bi, 0].astype(int)
    out["deadline"] = bud[bi, 1]
    return out
