"""System-level utility and its expectation under an empirical latency model.

Realised utility of answering sample i with end-to-end latency L_i before deadline D:

    U_i = 1[correct_i and L_i <= D] - lambda * L_i / D - mu * 1[L_i > D]

* the first term rewards a correct answer only if it is on time (a late answer is useless
  to the controller);
* lambda * L / D charges for compute (an energy / contention proxy), relative to the budget;
* mu adds a penalty for missing the deadline beyond losing the answer (the controller had
  to fall back to a safe action).

Expected utility of choosing model m, with p_m = P(m correct | features):

    E[U_m] = p_m * P(L_m <= D) - lambda * E[L_m] / D - mu * P(L_m > D)

which assumes correctness is independent of latency (true for fixed CNNs on a CPU,
whose runtime does not depend on image content).
"""
from __future__ import annotations

import numpy as np


def realised_utility(correct, latency_ms, deadline_ms, lam: float, mu: float) -> np.ndarray:
    correct = np.asarray(correct, dtype=float)
    lat = np.asarray(latency_ms, dtype=float)
    D = np.asarray(deadline_ms, dtype=float)
    on_time = lat <= D
    return correct * on_time - lam * lat / D - mu * (~on_time)


def expected_utility(p_correct, p_on_time, mean_latency_ms, deadline_ms, lam: float, mu: float) -> np.ndarray:
    p = np.asarray(p_correct, dtype=float)
    q = np.asarray(p_on_time, dtype=float)
    return p * q - lam * np.asarray(mean_latency_ms, float) / np.asarray(deadline_ms, float) - mu * (1 - q)
