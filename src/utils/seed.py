"""Seeding of every random source used in the project."""
from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # tests of pure-NumPy parts do not need torch
        pass


def rng(seed: int) -> np.random.Generator:
    """Independent NumPy generator; prefer this over global state in library code."""
    return np.random.default_rng(seed)
