import numpy as np
import pytest

from src.scheduler.dataset import expand_budgets
from src.scheduler.features import (ALL_FEATURES, Standardiser, budget_features, image_stats,
                                    probe_features)
from src.scheduler.latency_model import SelectorLatencyModel
from src.scheduler.selector import MLP, DecomposedSelector, predict, train_mlp
from src.scheduler.utility import expected_utility, realised_utility


def _samples():
    rng = np.random.default_rng(0)
    s = {}
    for t, f in [(1, 3.0), (2, 1.7), (4, 1.0)]:
        s[("light", t)] = rng.normal(0.5 * f, 0.02, 200).clip(0.01)
        s[("medium", t)] = rng.normal(2.0 * f, 0.05, 200).clip(0.01)
        s[("heavy", t)] = rng.normal(5.0 * f, 0.1, 200).clip(0.01)
    return s


# ---------------- utility
def test_realised_utility_cases():
    u = realised_utility([1, 1, 0], [1.0, 3.0, 1.0], 2.0, lam=0.1, mu=0.2)
    assert u[0] == pytest.approx(1 - 0.1 * 0.5)          # correct, on time
    assert u[1] == pytest.approx(0 - 0.1 * 1.5 - 0.2)    # correct but late -> no credit
    assert u[2] == pytest.approx(-0.05)                  # wrong, on time


def test_expected_utility_matches_monte_carlo():
    rng = np.random.default_rng(1)
    lat = rng.exponential(2.0, 200_000)
    corr = rng.random(200_000) < 0.7
    D = 2.5
    mc = realised_utility(corr, lat, D, 0.1, 0.2).mean()
    ana = expected_utility(0.7, (lat <= D).mean(), lat.mean(), D, 0.1, 0.2)
    assert abs(mc - ana) < 0.01


def test_no_penalties_reduces_to_deadline_aware_accuracy():
    u = realised_utility([1, 0, 1], [1, 1, 5], 2.0, 0.0, 0.0)
    assert list(u) == [1, 0, 0]


# ---------------- features (runtime availability)
def test_feature_shapes_and_ranges():
    x = np.random.default_rng(0).integers(0, 256, (5, 32, 32, 3), dtype=np.uint8)
    s = image_stats(x)
    assert s.shape == (5, 3) and np.all((s[:, :2] >= 0) & (s[:, :2] <= 1))
    p = probe_features(np.random.default_rng(1).normal(size=(5, 10)))
    assert p.shape == (5, 3) and np.all(p[:, 2] <= p[:, 0])
    b = budget_features([2.0] * 5, [4] * 5, [0.5] * 5)
    assert b.shape == (5, 3) and np.allclose(b[:, 1], 2.0)
    assert len(ALL_FEATURES) == 9


def test_dark_image_has_low_brightness():
    dark = np.full((1, 32, 32, 3), 10, np.uint8)
    bright = np.full((1, 32, 32, 3), 240, np.uint8)
    assert image_stats(dark)[0, 0] < image_stats(bright)[0, 0]


def test_standardiser_uses_fit_statistics_only():
    tr = np.array([[0.0], [2.0]])
    z = Standardiser().fit(tr)
    assert np.allclose(z(np.array([[1.0]])), 0.0)


# ---------------- budgets / latency model
def test_expand_budgets_full_and_sampled():
    rec = {"y": np.arange(4), "env": np.zeros((4, 3))}
    full = expand_budgets(rec, [(1, 2.0), (4, 8.0)])
    assert len(full["y"]) == 8 and set(full["threads"]) == {1, 4}
    part = expand_budgets(rec, [(1, 2.0), (4, 8.0)], np.random.default_rng(0), per_record=1)
    assert len(part["y"]) == 4


def test_latency_model_ordering_and_unseen_budget_mapping():
    s = _samples()
    lm = SelectorLatencyModel(s, [1, 4], overhead_ms={1: 0.1, 4: 0.1})
    q, m = lm.stats(np.array([4.0]), np.array([4]), np.array([0.5]))
    assert m[0, 0] < m[0, 1] < m[0, 2]
    assert q[0, 0] >= q[0, 2]
    # unseen budget T=2 with a probe latency typical of T=1 maps to T=1
    assert lm.resolve_threads(np.array([2]), np.array([1.5]))[0] == 1
    assert lm.resolve_threads(np.array([2]), np.array([0.5]))[0] == 4


# ---------------- selector
def test_mlp_learns_simple_rule():
    import torch

    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 2)).astype(np.float32)
    y = np.stack([(x[:, 0] > 0), (x[:, 1] > 0), np.ones(2000, bool)], 1).astype(np.float32)
    torch.manual_seed(0)  # initialisation must not depend on which tests ran before
    m = MLP(2, [16], 3)
    res = train_mlp(m, x[:1500], y[:1500], x[1500:], y[1500:], lr=1e-2, epochs=60, patience=10)
    pred = predict(m, x[1500:], sigmoid=True) > 0.5
    assert res["best_val_loss"] < 0.45
    assert (pred == (y[1500:] > 0.5)).mean() > 0.95


def test_decomposed_selector_respects_deadline():
    s = _samples()
    lm = SelectorLatencyModel(s, [1, 2, 4], overhead_ms={1: 0.1, 2: 0.1, 4: 0.1})
    sel = DecomposedSelector(model=None, feature_idx=[], latency=lm, lam=0.1, mu=0.2)
    p = np.array([[0.5, 0.7, 0.95], [0.5, 0.7, 0.95]])
    # generous deadline -> heavy is worth it; tight deadline -> light
    choice, _ = sel.decide(None, np.array([40.0, 1.0]), np.array([4, 4]), np.array([0.5, 0.5]), p_correct=p)
    assert choice[0] == 2 and choice[1] == 0
