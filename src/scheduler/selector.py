"""Learned adaptive model selector.

Primary variant ("decomposed", F):
    an MLP estimates p_m = P(model m correct | env + confidence features) for the three
    models (three sigmoid heads, binary cross-entropy). The decision maximises
    E[U_m] = p_m * P(L_m <= D) - lambda E[L_m]/D - mu P(L_m > D), with the latency terms
    from ``SelectorLatencyModel``.

Alternative variant ("direct", F-direct):
    an MLP regresses the realised utility of each decision from all features, including
    deadline, thread budget and probe latency (mean-squared error). It must learn the
    latency/deadline interaction itself.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.scheduler.latency_model import SelectorLatencyModel
from src.scheduler.utility import expected_utility


class MLP(nn.Module):
    """Fully connected network; ``hidden=[]`` gives a linear model (logistic regression)."""

    def __init__(self, in_dim: int, hidden: list[int], out_dim: int = 3, dropout: float = 0.0):
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_mlp(model: nn.Module, x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, y_va: np.ndarray,
              loss: str = "bce", lr: float = 1e-3, weight_decay: float = 1e-4, epochs: int = 60,
              batch_size: int = 256, patience: int = 10, seed: int = 0) -> dict:
    """Mini-batch Adam with early stopping on validation loss. Returns the history."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    xt, yt = torch.from_numpy(x_tr).float(), torch.from_numpy(y_tr).float()
    xv, yv = torch.from_numpy(x_va).float(), torch.from_numpy(y_va).float()
    lossf = (lambda o, t: F.binary_cross_entropy_with_logits(o, t)) if loss == "bce" else F.mse_loss
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, bad, hist = float("inf"), None, 0, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xt), generator=g)
        tot = 0.0
        for i in range(0, len(xt), batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            l = lossf(model(xt[idx]), yt[idx])
            l.backward()
            opt.step()
            tot += float(l.detach()) * len(idx)
        model.eval()
        with torch.no_grad():
            vl = float(lossf(model(xv), yv))
        hist.append({"epoch": ep + 1, "train_loss": tot / len(xt), "val_loss": vl})
        if vl < best - 1e-5:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return {"history": hist, "best_val_loss": best, "epochs_run": len(hist)}


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray, sigmoid: bool) -> np.ndarray:
    model.eval()
    out = model(torch.from_numpy(x).float())
    return (torch.sigmoid(out) if sigmoid else out).numpy()


class DecomposedSelector:
    """F: learned correctness probabilities + empirical latency model + expected utility."""

    def __init__(self, model: nn.Module, feature_idx: list[int], latency: SelectorLatencyModel,
                 lam: float, mu: float, use_threads: bool = True):
        self.model, self.idx, self.lat = model, feature_idx, latency
        self.lam, self.mu, self.use_threads = lam, mu, use_threads

    def p_correct(self, z_feats: np.ndarray) -> np.ndarray:
        return predict(self.model, z_feats[:, self.idx], sigmoid=True)

    def decide(self, z_feats: np.ndarray, deadline_ms, threads, probe_latency_ms,
               p_correct: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return (decision index per row, expected-utility matrix (N, 3))."""
        p = self.p_correct(z_feats) if p_correct is None else p_correct
        q, m = self.lat.stats(deadline_ms, threads, probe_latency_ms, use_threads=self.use_threads)
        eu = expected_utility(p, q, m, np.asarray(deadline_ms, float)[:, None], self.lam, self.mu)
        return eu.argmax(1), eu


class DirectSelector:
    """F-direct: regress utilities directly from all features (incl. budget)."""

    def __init__(self, model: nn.Module, feature_idx: list[int]):
        self.model, self.idx = model, feature_idx

    def decide(self, z_feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u = predict(self.model, z_feats[:, self.idx], sigmoid=False)
        return u.argmax(1), u
