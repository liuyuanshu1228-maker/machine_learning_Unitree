"""Batch-1 CPU latency measurement under controlled thread budgets.

These are REAL hardware measurements on the execution machine. Deadlines, by contrast,
are imposed constraints (see METHODOLOGY.md, section 7).
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Callable

import numpy as np
import torch


@contextmanager
def num_threads(n: int):
    prev = torch.get_num_threads()
    torch.set_num_threads(n)
    try:
        yield
    finally:
        torch.set_num_threads(prev)


def time_callable(fn: Callable[[int], object], n_items: int, warmup: int, repeats: int) -> np.ndarray:
    """Call ``fn(i)`` (cycling over ``n_items`` inputs) and return per-call times in ms."""
    for i in range(warmup):
        fn(i % n_items)
    out = np.empty(repeats, dtype=np.float64)
    for r in range(repeats):
        t0 = time.perf_counter_ns()
        fn(r % n_items)
        out[r] = (time.perf_counter_ns() - t0) / 1e6
    return out


@torch.no_grad()
def measure_model_latency(model: torch.nn.Module, inputs: torch.Tensor, threads: int,
                          warmup: int = 20, repeats: int = 300) -> np.ndarray:
    """Batch-1 forward latency (ms) of ``model`` over the rows of ``inputs`` (N,C,H,W)."""
    model.eval()
    with num_threads(threads):
        return time_callable(lambda i: model(inputs[i:i + 1]), len(inputs), warmup, repeats)


def summarise(lat_ms: np.ndarray) -> dict:
    return {"median_ms": float(np.median(lat_ms)), "p95_ms": float(np.percentile(lat_ms, 95)),
            "mean_ms": float(lat_ms.mean()), "std_ms": float(lat_ms.std()),
            "min_ms": float(lat_ms.min()), "max_ms": float(lat_ms.max()), "n": int(len(lat_ms))}


class EmpiricalLatency:
    """Empirical latency distribution used to (a) sample per-sample latencies in system
    evaluation and (b) compute P(L <= D) and E[L] for the expected-utility selector."""

    def __init__(self, samples_ms: np.ndarray):
        self.samples = np.sort(np.asarray(samples_ms, dtype=np.float64))

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.choice(self.samples, size=n, replace=True)

    def cdf(self, t_ms) -> np.ndarray:
        """P(L <= t), vectorised over ``t_ms``."""
        return np.searchsorted(self.samples, np.asarray(t_ms, dtype=np.float64), side="right") / len(self.samples)

    def mean(self) -> float:
        return float(self.samples.mean())
