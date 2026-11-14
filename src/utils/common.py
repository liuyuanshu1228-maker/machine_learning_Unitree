"""Shared helpers for scripts: paths, data/partition loading, trained-model loading."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.data.cifar import load_cifar10
from src.data.partition import load_partitions
from src.models.zoo import TIERS, build_model

ROOT = Path(__file__).resolve().parents[2]


def p(cfg: dict, key: str) -> Path:
    """Absolute path for a ``paths`` entry, namespaced by mode for generated outputs."""
    base = ROOT / cfg["paths"][key]
    return base if key == "data_dir" else base / cfg["mode"]


def load_split_data(cfg: dict) -> dict:
    """Return raw arrays for every partition plus train-only normalisation stats."""
    raw = load_cifar10(p(cfg, "data_dir"), cfg["data"]["archive_md5"])
    parts = load_partitions(p(cfg, "results_dir") / "partitions.json")
    stats = json.loads((p(cfg, "results_dir") / "data_stats.json").read_text())
    out = {"mean": np.asarray(stats["mean"], np.float32), "std": np.asarray(stats["std"], np.float32)}
    for name, idx in parts.items():
        src_x, src_y = (raw["x_test"], raw["y_test"]) if name == "test" else (raw["x_train"], raw["y_train"])
        out[f"x_{name}"], out[f"y_{name}"], out[f"idx_{name}"] = src_x[idx], src_y[idx], idx
    return out


def load_trained_models(cfg: dict) -> dict[str, torch.nn.Module]:
    models = {}
    for tier in TIERS:
        m = build_model(cfg["models"][tier])
        m.load_state_dict(torch.load(p(cfg, "artifacts_dir") / "models" / f"{tier}.pt", weights_only=True))
        models[tier] = m.eval()
    return models
