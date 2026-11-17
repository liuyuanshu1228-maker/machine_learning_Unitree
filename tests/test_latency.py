import time

import numpy as np
import torch

from src.benchmarking.latency import (EmpiricalLatency, measure_model_latency, num_threads,
                                      summarise, time_callable)
from src.models.zoo import SmallCNN


def test_time_callable_measures_sleep():
    t = time_callable(lambda i: time.sleep(0.002), n_items=3, warmup=1, repeats=5)
    assert t.shape == (5,) and np.all(t >= 1.5)


def test_measure_model_latency_positive_and_threads_restored():
    before = torch.get_num_threads()
    lat = measure_model_latency(SmallCNN(8), torch.randn(4, 3, 32, 32), threads=1, warmup=2, repeats=10)
    assert len(lat) == 10 and np.all(lat > 0)
    assert torch.get_num_threads() == before


def test_num_threads_context():
    with num_threads(1):
        assert torch.get_num_threads() == 1


def test_summary_percentiles():
    s = summarise(np.arange(1, 101, dtype=float))
    assert s["median_ms"] == 50.5 and abs(s["p95_ms"] - 95.05) < 1e-9


def test_empirical_latency_cdf_and_sampling():
    d = EmpiricalLatency(np.array([1.0, 2.0, 3.0, 4.0]))
    assert d.cdf(2.5) == 0.5 and d.cdf(0.0) == 0.0 and d.cdf(10) == 1.0
    assert d.mean() == 2.5
    s = d.sample(1000, np.random.default_rng(0))
    assert set(np.unique(s)) <= {1.0, 2.0, 3.0, 4.0}
