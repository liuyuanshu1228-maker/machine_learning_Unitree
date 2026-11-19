"""Runtime features for the adaptive selector.

Only quantities available at decision time are used: the raw image, the output of the
light probe model (which is always executed), the deadline and thread budget, and the
measured latency of the probe. No ground truth and no output of an unexecuted model.
"""
from __future__ import annotations

import cv2
import numpy as np

from src.evaluation.metrics import predictive_entropy, softmax

ENV_FEATURES = ["brightness", "contrast", "log_sharpness"]
CONF_FEATURES = ["probe_maxprob", "probe_entropy", "probe_margin"]
BUDGET_FEATURES = ["log_deadline", "log2_threads", "log_probe_latency"]
ALL_FEATURES = ENV_FEATURES + CONF_FEATURES + BUDGET_FEATURES


def image_stats(x_u8: np.ndarray) -> np.ndarray:
    """(N, 3): mean grey brightness, RMS contrast (both in [0, 1]) and log(1 + Laplacian variance)."""
    out = np.empty((len(x_u8), 3), dtype=np.float32)
    for i, img in enumerate(x_u8):
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        out[i, 0] = g.mean() / 255.0
        out[i, 1] = g.std() / 255.0
        out[i, 2] = np.log1p(cv2.Laplacian(g, cv2.CV_32F).var())
    return out


def probe_features(logits_light: np.ndarray) -> np.ndarray:
    """(N, 3): max softmax probability, predictive entropy, top-1 minus top-2 probability."""
    p = softmax(logits_light.astype(np.float32))
    s = np.sort(p, axis=1)
    return np.stack([s[:, -1], predictive_entropy(p), s[:, -1] - s[:, -2]], axis=1).astype(np.float32)


def budget_features(deadline_ms, threads, probe_latency_ms) -> np.ndarray:
    d = np.broadcast_arrays(np.asarray(deadline_ms, float), np.asarray(threads, float),
                            np.asarray(probe_latency_ms, float))
    return np.stack([np.log(d[0]), np.log2(d[1]), np.log(d[2])], axis=1).astype(np.float32)


class Standardiser:
    """Z-score using statistics of the selector's training set only."""

    def __init__(self, mean: np.ndarray | None = None, std: np.ndarray | None = None):
        self.mean, self.std = mean, std

    def fit(self, x: np.ndarray) -> "Standardiser":
        self.mean = x.mean(0)
        self.std = x.std(0) + 1e-6
        return self

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)

    def state(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}
