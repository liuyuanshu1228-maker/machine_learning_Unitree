"""The selector's own model of end-to-end latency for each decision.

Decisions (indices into ``TIERS``):
    0 light : probe + overhead                (reuse the probe's prediction)
    1 medium: probe + overhead + medium model
    2 heavy : probe + overhead + heavy model

The selector only knows latency distributions measured for the *seen* thread budgets.
For an unseen budget it infers the closest seen budget from the probe latency it has just
observed ("recent measured inference latency"), which is how a deployed system would
detect a changed load without being told.
"""
from __future__ import annotations

import numpy as np

from src.benchmarking.latency import EmpiricalLatency
from src.models.zoo import TIERS


class SelectorLatencyModel:
    def __init__(self, samples: dict[tuple[str, int], np.ndarray], seen_threads: list[int],
                 overhead_ms: dict[int, float], n_mc: int = 2000, seed: int = 0):
        self.seen = sorted(seen_threads)
        self.overhead = {t: float(overhead_ms[t]) for t in self.seen}
        self.probe_median = {t: float(np.median(samples[("light", t)])) for t in self.seen}
        rng = np.random.default_rng(seed)
        # Monte-Carlo samples of end-to-end latency per (decision, threads), built from
        # independent draws of the probe and of the selected model.
        self.e2e: dict[tuple[int, int], EmpiricalLatency] = {}
        for t in self.seen:
            probe = rng.choice(samples[("light", t)], n_mc)
            for k, tier in enumerate(TIERS):
                extra = 0.0 if tier == "light" else rng.choice(samples[(tier, t)], n_mc)
                self.e2e[(k, t)] = EmpiricalLatency(probe + self.overhead[t] + extra)

    def resolve_threads(self, threads, probe_latency_ms) -> np.ndarray:
        """Known seen budget -> itself; otherwise nearest seen budget by probe latency."""
        threads = np.asarray(threads)
        out = threads.copy()
        unseen = ~np.isin(threads, self.seen)
        if unseen.any():
            meds = np.array([self.probe_median[t] for t in self.seen])
            pl = np.asarray(probe_latency_ms, float)[unseen]
            out[unseen] = np.asarray(self.seen)[np.abs(np.log(pl[:, None]) - np.log(meds[None])).argmin(1)]
        return out

    def stats(self, deadline_ms, threads, probe_latency_ms, use_threads: bool = True):
        """Return (P(on time), E[latency]) arrays of shape (N, 3).

        ``use_threads=False`` (ablation) pools the distributions over all seen budgets,
        i.e. a selector that ignores the computational budget.
        """
        D = np.asarray(deadline_ms, float)
        n = len(D)
        q = np.empty((n, len(TIERS)))
        m = np.empty((n, len(TIERS)))
        if not use_threads:
            for k in range(len(TIERS)):
                pooled = EmpiricalLatency(np.concatenate([self.e2e[(k, t)].samples for t in self.seen]))
                q[:, k] = pooled.cdf(D)
                m[:, k] = pooled.mean()
            return q, m
        tr = self.resolve_threads(np.broadcast_to(threads, D.shape), np.broadcast_to(probe_latency_ms, D.shape))
        for t in self.seen:
            sel = tr == t
            if sel.any():
                for k in range(len(TIERS)):
                    q[sel, k] = self.e2e[(k, t)].cdf(D[sel])
                    m[sel, k] = self.e2e[(k, t)].mean()
        return q, m
