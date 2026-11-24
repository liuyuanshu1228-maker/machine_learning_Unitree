"""Shared publication-style plotting settings and helpers."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TIER_COLORS = {"light": "#4C72B0", "medium": "#DD8452", "heavy": "#55A868"}
STRATEGY_COLORS = {
    "A_light": "#4C72B0", "B_medium": "#DD8452", "C_heavy": "#55A868",
    "D_confidence": "#8172B3", "E_rules": "#937860", "F_learned": "#C44E52", "G_oracle": "#7f7f7f",
}


def setup() -> None:
    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 10,
        "axes.labelsize": 9, "legend.fontsize": 8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "savefig.bbox": "tight",
    })


def save(fig, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plain_log_x(ax, ticks) -> None:
    """Log-scaled x axis labelled only at ``ticks`` (no minor-tick labels)."""
    from matplotlib.ticker import NullFormatter
    ax.set_xscale("log")
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
