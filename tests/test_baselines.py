import numpy as np

from src.baselines.strategies import (confidence_cascade, oracle, rule_based, static_choice,
                                      static_fit_probability)
from src.evaluation.system_eval import Overheads, end_to_end, score, summarise
from src.scheduler.latency_model import SelectorLatencyModel
from tests.test_scheduler import _samples


def test_static_choice():
    assert list(static_choice(3, "heavy")) == [2, 2, 2]


def test_confidence_cascade_escalates_only_low_confidence():
    lm = SelectorLatencyModel(_samples(), [1, 2, 4], {1: 0.1, 2: 0.1, 4: 0.1})
    c = confidence_cascade(np.array([0.95, 0.4, 0.4]), 0.8, np.array([40.0, 40.0, 1.0]),
                           np.array([4, 4, 4]), np.array([0.5] * 3), lm)
    assert list(c) == [0, 2, 0]  # confident -> light; unsure + time -> heavy; unsure, no time -> light


def test_rule_based_uses_degradation_and_fit():
    env = np.array([[0.05, 0.2, 5.0], [0.5, 0.2, 5.0]])
    fit = np.array([[1, 1, 1], [1, 1, 1]], float)
    thr = {"bright": 0.1, "contrast": 0.0, "sharp_lo": 0.0, "sharp_hi": 99,
           "degraded_action": 2, "normal_action": 1}
    assert list(rule_based(env, fit, thr)) == [2, 1]
    assert list(rule_based(env, np.array([[1, 0, 0], [1, 0, 0]], float), thr)) == [0, 0]
    # degraded image routed to light; heavy target falls back to medium if heavy does not fit
    assert list(rule_based(env, fit, {**thr, "degraded_action": 0})) == [0, 1]
    assert list(rule_based(env, np.array([[1, 1, 0], [1, 1, 0]], float), thr)) == [1, 1]


def test_static_fit_probability_monotone_in_deadline():
    q = static_fit_probability(np.array([1.0, 100.0]), np.array([4, 4]), {1: 0.0, 2: 0.0, 4: 0.0},
                               _samples(), [1, 2, 4])
    assert np.all(q[1] >= q[0]) and q[1, 2] == 1.0


def test_oracle_dominates_static():
    rng = np.random.default_rng(0)
    corr = (rng.random((500, 3)) < [0.6, 0.75, 0.85]).astype(float)
    lat = rng.exponential([0.5, 2.0, 4.0], (500, 3))
    D = np.full(500, 3.0)
    o = oracle(corr, lat, D, 0.1, 0.2)
    rows = {"correct": corr, "deadline": D, "y": np.zeros(500)}
    u_o = summarise(score(rows, o, lat[np.arange(500), o], 0.1, 0.2))["utility"]
    for k in range(3):
        ck = np.full(500, k)
        assert u_o >= summarise(score(rows, ck, lat[:, k], 0.1, 0.2))["utility"]


def test_end_to_end_latency_paths():
    lat = np.array([[1.0, 2.0, 4.0]] * 3)
    ov = Overheads(probe_decision_ms={4: 0.5}, stats_ms={4: 0.1})
    ch = np.array([0, 1, 2])
    th = np.array([4, 4, 4])
    assert list(end_to_end(ch, "static", lat, th, ov)) == [1.0, 2.0, 4.0]
    assert list(end_to_end(ch, "probe", lat, th, ov)) == [1.5, 3.5, 5.5]
    assert list(end_to_end(ch, "stats", lat, th, ov)) == [1.1, 2.1, 4.1]
