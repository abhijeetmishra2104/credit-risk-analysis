"""Shared matplotlib style for the notebooks' report figures.

Thin marks, recessive grid and axes, one fixed categorical order, a single-hue
sequential map and a blue-grey-red diverging map with a neutral midpoint.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

FIGURES = Path(__file__).resolve().parents[2] / "reports" / "figures"

# Categorical slots, assigned in this order and never cycled.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
PRIMARY = SERIES[0]
REFERENCE = "#8a8a8a"  # neutral reference lines (overall rate, diagonal)
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"

SEQUENTIAL = LinearSegmentedColormap.from_list("seq_blue", ["#eef5fd", "#257de0", "#0b3d7a"])
DIVERGING = LinearSegmentedColormap.from_list("div_blue_red", ["#257de0", "#f0f0f0", "#ec4647"])


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "axes.prop_cycle": mpl.cycler(color=SERIES),
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "lines.linewidth": 2,
            "lines.markersize": 5,
            "legend.frameon": False,
            "text.color": TEXT,
        }
    )


def save(fig: plt.Figure, name: str) -> Path:
    """Save to reports/figures/<name>.png and return the path."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path)
    return path
