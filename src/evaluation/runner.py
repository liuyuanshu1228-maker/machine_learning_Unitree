"""Builds every strategy (A-G) from saved artefacts and applies it to budget-expanded rows.

Tuned quantities (confidence threshold tau, rule thresholds) are fitted on sched_val
with ``tune`` and saved; the selector weights come from Day 04. Nothing here reads the
test partition's labels except the oracle and the scoring functions.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.baselines.strategies import (confidence_cascade, oracle, rule_based, static_choice,
                                      static_fit_probability, tune_rules, tune_tau)
from src.evaluation.system_eval import Overheads, draw_latencies, end_to_end, score
from src.pipeline import feature_matrix, latency_samples, load_overheads, selector_latency_model
from src.scheduler.features import Standardiser
from src.scheduler.selector import MLP, DecomposedSelector, DirectSelector, predict

DEPLOYABLE = ["A_light", "B_medium", "C_heavy", "D_confidence", "E_rules", "F_learned"]
ALL = DEPLOYABLE + ["G_oracle"]
PATHS = {"A_light": "static", "B_medium": "static", "C_heavy": "static", "D_confidence": "probe",
         "E_rules": "stats", "F_learned": "probe", "F_direct": "probe", "G_oracle": "static"}


class StrategyRunner:
    def __init__(self, cfg: dict, seed: int = 0, lam: float | None = None, mu: float | None = None,
                 tuned: dict | None = None, selector_variant: str = "full", lat_seed: int = 0,
                 overheads: dict | None = None):
        self.cfg = cfg
        u = cfg["utility"]
        self.lam = u["lambda_cost"] if lam is None else lam
        self.mu = u["mu_late"] if mu is None else mu
        from src.utils.common import p
        res = p(cfg, "results_dir") / "scheduler"
        art = p(cfg, "artifacts_dir") / "selector"
        # ``overheads``: full decision-path timings (Day 05); default: Day 04 isolated timings
        ov = load_overheads(cfg) if overheads is None else overheads
        self.ov = Overheads(ov["probe_decision_ms"], ov["stats_ms"])
        self.lat = selector_latency_model(cfg, ov, seed=lat_seed)
        self.seen = cfg["benchmark"]["seen_threads"]
        self.samples_seen = latency_samples(cfg, self.seen)
        ch = json.loads((res / "chosen.json").read_text())
        hid = ch["hidden"]
        drop = cfg["selector"]["dropout"] if hid else 0.0
        self.std_corr = Standardiser(np.asarray(ch["standardiser_corr"]["mean"], np.float32),
                                     np.asarray(ch["standardiser_corr"]["std"], np.float32))
        self.std_dir = Standardiser(np.asarray(ch["standardiser_direct"]["mean"], np.float32),
                                    np.asarray(ch["standardiser_direct"]["std"], np.float32))
        self.corr = MLP(6, hid, 3, drop)
        self.corr.load_state_dict(torch.load(art / f"corr_{ch['correctness_arch']}_s{seed}.pt"))
        self.direct = MLP(9, hid, 3, drop)
        self.direct.load_state_dict(torch.load(art / f"direct_{ch['correctness_arch']}_s{seed}.pt"))
        self.variant = selector_variant
        self.tuned = tuned

    # ------------------------------------------------------------------ helpers
    def p_hat(self, rows: dict) -> np.ndarray:
        return predict(self.corr, self.std_corr(feature_matrix(rows)[:, :6]), sigmoid=True)

    def decide(self, rows: dict, lat: np.ndarray, which=ALL, p_hat: np.ndarray | None = None) -> dict:
        n = len(rows["y"])
        D, T, probe = rows["deadline"], rows["threads"], lat[:, 0]
        out = {}
        for name in which:
            if name == "A_light":
                c = static_choice(n, "light")
            elif name == "B_medium":
                c = static_choice(n, "medium")
            elif name == "C_heavy":
                c = static_choice(n, "heavy")
            elif name == "D_confidence":
                c = confidence_cascade(rows["probe"][:, 0], self.tuned["tau"], D, T, probe, self.lat)
            elif name == "E_rules":
                fit = static_fit_probability(D, T, self.ov.stats_ms, self.samples_seen, self.seen)
                c = rule_based(rows["env"], fit, self.tuned["rules"])
            elif name == "F_learned":
                ph = self.p_hat(rows) if p_hat is None else p_hat
                sel = DecomposedSelector(None, [], self.lat, self.lam, self.mu,
                                         use_threads=self.variant != "no_budget")
                c, _ = sel.decide(None, D, T, probe, p_correct=ph)
            elif name == "F_direct":
                z = self.std_dir(feature_matrix(rows, probe))
                c, _ = DirectSelector(self.direct, list(range(9))).decide(z)
            elif name == "G_oracle":
                c = oracle(rows["correct"], lat, D, self.lam, self.mu)
            else:
                raise ValueError(name)
            out[name] = c
        return out

    def evaluate(self, rows: dict, lat: np.ndarray, which=ALL, p_hat=None) -> dict:
        choices = self.decide(rows, lat, which, p_hat)
        return {k: score(rows, c, end_to_end(c, PATHS[k], lat, rows["threads"], self.ov), self.lam, self.mu)
                for k, c in choices.items()}

    # ------------------------------------------------------------------ tuning (sched_val only)
    def tune(self, val_rows: dict, true_lat, seed: int = 0) -> dict:
        lat = draw_latencies(val_rows, true_lat, 10_000 + seed)
        n = len(val_rows["y"])
        D, T, probe = val_rows["deadline"], val_rows["threads"], lat[:, 0]

        def u_of(choice, path):
            e2e = end_to_end(choice, path, lat, T, self.ov)
            return score(val_rows, choice, e2e, self.lam, self.mu)["utility"].mean()

        tau, tau_scores = tune_tau(lambda t: u_of(confidence_cascade(val_rows["probe"][:, 0], t, D, T, probe, self.lat), "probe"))
        fit = static_fit_probability(D, T, self.ov.stats_ms, self.samples_seen, self.seen)
        clean = val_rows["cond"] == "clean"
        rules, rule_u = tune_rules(val_rows["env"][clean], lambda thr: u_of(rule_based(val_rows["env"], fit, thr), "stats"))
        self.tuned = {"tau": tau, "tau_scores": tau_scores, "rules": rules, "rules_val_utility": rule_u, "n_val_rows": n}
        return self.tuned


def save_tuned(t: dict, path: Path) -> None:
    path.write_text(json.dumps(t, indent=2))


def load_tuned(path: Path) -> dict:
    return json.loads(path.read_text())


def load_full_overheads(cfg: dict) -> dict | None:
    """Full decision-path overheads measured on Day 05 (None if not measured yet)."""
    from src.utils.common import p
    f = p(cfg, "results_dir") / "system" / "overheads_full_path.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return {k: {int(t): v for t, v in d[k].items()} for k in ("probe_decision_ms", "stats_ms")}
