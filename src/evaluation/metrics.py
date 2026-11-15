"""Classification, calibration and uncertainty metrics (NumPy, model-agnostic)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def predictive_entropy(probs: np.ndarray) -> np.ndarray:
    """H(p) = -sum_k p_k log p_k (nats); 0 = certain, log(K) = uniform."""
    p = np.clip(probs, 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=1)


def nll(probs: np.ndarray, y: np.ndarray) -> float:
    """Mean cross-entropy / negative log-likelihood of the true class."""
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)).mean())


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """ECE with equal-width confidence bins (Guo et al., 2017).

    ECE = sum_b (|B_b| / n) * |acc(B_b) - conf(B_b)|
    """
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def reliability_curve(probs: np.ndarray, y: np.ndarray, n_bins: int = 15):
    """Per-bin (mean confidence, accuracy, count) for reliability diagrams."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        rows.append((float(conf[m].mean()) if m.any() else np.nan,
                     float(correct[m].mean()) if m.any() else np.nan, int(m.sum())))
    return rows


def classification_report(logits: np.ndarray, y: np.ndarray, num_classes: int = 10) -> dict:
    probs = softmax(logits)
    pred = probs.argmax(axis=1)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return {
        "accuracy": float((pred == y).mean()),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f),
        "nll": nll(probs, y),
        "ece": expected_calibration_error(probs, y),
        "mean_confidence": float(probs.max(axis=1).mean()),
        "mean_entropy": float(predictive_entropy(probs).mean()),
        "confusion": confusion_matrix(y, pred, labels=list(range(num_classes))).tolist(),
    }
