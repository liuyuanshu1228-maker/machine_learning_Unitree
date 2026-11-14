"""Configuration loading: base.yaml deep-merged with a mode file, then validated."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
VALID_MODES = ("smoke", "quick", "full")


class ConfigError(ValueError):
    """Raised when a configuration is missing keys or has invalid values."""


def deep_merge(base: dict, override: dict) -> dict:
    """Return a new dict where ``override`` is recursively merged into ``base``."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def validate(cfg: dict[str, Any]) -> None:
    required = ["mode", "paths", "seeds", "data", "models", "training",
                "corruptions", "benchmark", "utility", "selector"]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ConfigError(f"missing top-level keys: {missing}")
    if cfg["mode"] not in VALID_MODES:
        raise ConfigError(f"mode must be one of {VALID_MODES}, got {cfg['mode']!r}")
    sizes = cfg["data"]["partition_sizes"]
    if sum(sizes.values()) > 50000:
        raise ConfigError("partition sizes exceed the 50,000 CIFAR-10 training images")
    if any(v <= 0 for v in sizes.values()):
        raise ConfigError("partition sizes must be positive")
    if set(cfg["models"]) != {"light", "medium", "heavy"}:
        raise ConfigError("models must define exactly light, medium and heavy")
    for tier, ep in cfg["training"]["epochs"].items():
        if tier not in cfg["models"] or int(ep) < 1:
            raise ConfigError(f"invalid epochs entry {tier}: {ep}")
    c = cfg["corruptions"]
    if not set(c["seen_types"]) <= set(c["types"]):
        raise ConfigError("seen corruption types must be a subset of types")
    if not set(c["seen_severities"]) <= set(c["severities"]):
        raise ConfigError("seen severities must be a subset of severities")
    u = cfg["utility"]
    if u["lambda_cost"] < 0 or u["mu_late"] < 0:
        raise ConfigError("utility penalties must be non-negative")
    if not set(cfg["benchmark"]["seen_threads"]) <= set(cfg["benchmark"]["thread_settings"]):
        raise ConfigError("seen_threads must be a subset of thread_settings")


def load_config(mode: str = "quick", config_dir: Path | str | None = None) -> dict[str, Any]:
    """Load ``base.yaml`` merged with ``<mode>.yaml`` and validate the result."""
    d = Path(config_dir) if config_dir else CONFIG_DIR
    base = yaml.safe_load((d / "base.yaml").read_text())
    mode_file = d / f"{mode}.yaml"
    if not mode_file.exists():
        raise ConfigError(f"no config file for mode {mode!r} in {d}")
    cfg = deep_merge(base, yaml.safe_load(mode_file.read_text()) or {})
    validate(cfg)
    return cfg
