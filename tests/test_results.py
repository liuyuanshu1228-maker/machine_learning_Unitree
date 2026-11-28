"""Result-generation helpers: summaries, breakdowns, bootstrap and Pareto front."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from src.evaluation.system_eval import breakdown, score, summarise

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _toy():
    rows = {"correct": np.array([[1, 1, 1], [0, 1, 1], [0, 0, 1], [1, 0, 0]], float),
            "deadline": np.array([2.0, 2.0, 4.0, 4.0]), "threads": np.array([1, 1, 4, 4]),
            "y": np.zeros(4), "ctype": np.array(["clean", "clean", "noise", "noise"])}
    choice = np.array([0, 1, 2, 0])
    lat = np.array([0.5, 1.5, 5.0, 0.5])
    return rows, choice, lat


def test_summary_metrics_consistent():
    rows, ch, lat = _toy()
    s = summarise(score(rows, ch, lat, 0.0, 0.0))
    # correct & on time: rows 0, 1, 3 -> 0.75 ; row 2 correct but late
    assert s["deadline_aware_acc"] == pytest.approx(0.75)
    assert s["accuracy_ignoring_deadline"] == pytest.approx(1.0)
    assert s["violation_rate"] == pytest.approx(0.25)
    assert s["utility"] == pytest.approx(0.75)  # lambda = mu = 0
    assert s["frac_light"] + s["frac_medium"] + s["frac_heavy"] == pytest.approx(1.0)


def test_breakdown_partitions_rows():
    rows, ch, lat = _toy()
    b = breakdown(score(rows, ch, lat, 0.1, 0.2), rows, ["ctype"])
    assert set(b.ctype) == {"clean", "noise"}
    assert b.set_index("ctype").loc["clean", "deadline_aware_acc"] == pytest.approx(1.0)


def test_paired_bootstrap_contains_mean():
    mod = _load_script("evaluate_system")
    diff = np.random.default_rng(0).normal(0.1, 1.0, 2000)
    m, lo, hi = mod.paired_bootstrap(diff, n_boot=300)
    assert lo < m < hi and lo > 0.0


def test_pareto_front():
    mod = _load_script("analyze_failures")
    x = np.array([1.0, 2.0, 3.0, 2.5])
    y = np.array([0.5, 0.7, 0.6, 0.8])
    assert list(mod.pareto_front(x, y)) == [0, 1, 3]
