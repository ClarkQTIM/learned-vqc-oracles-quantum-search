"""
src/utils/plot_style.py

Shared matplotlib style for all project plots.
Import and call apply_style() before any plt.subplots() call.

Usage:
    from src.utils.plot_style import apply_style, COLORS, POLICY_COLORS
    apply_style()
    fig, ax = plt.subplots(...)
"""

import matplotlib.pyplot as plt
import matplotlib as mpl

# ---------------------------------------------------------------------------
# Colour palette  (works on white background)
# ---------------------------------------------------------------------------

COLORS = {
    # regimes
    "steady_uptrend"    : "#2ca02c",
    "staircase_uptrend" : "#17becf",
    "steady_downtrend"  : "#d62728",
    "accel_downtrend"   : "#8c1a1a",
    "oscillating_clean" : "#9467bd",
    "oscillating_noisy" : "#5c3d8f",
    "random_walk_light" : "#7f7f7f",
    "random_walk_dark"  : "#404040",
    "mixed_1"           : "#e67e22",
    "mixed_2"           : "#a04000",

    # splits
    "train"  : "#1f77b4",
    "val"    : "#ff7f0e",
    "test"   : "#2ca02c",

    # general
    "highlight" : "#e74c3c",
    "neutral"   : "#7f7f7f",
}

# Per-policy colours for portfolio sim
POLICY_COLORS = {
    "random"    : "#7f7f7f",
    "argmax"    : "#e67e22",
    "grover"    : "#2ca02c",
    "dh_fixed"  : "#d62728",
    "dh_zero"   : "#1f77b4",
    "dh_random" : "#9467bd",
}

# Per-policy line styles
POLICY_LS = {
    "random"    : ":",
    "argmax"    : "-",
    "grover"    : "-",
    "dh_fixed"  : "--",
    "dh_zero"   : "--",
    "dh_random" : "--",
}


# ---------------------------------------------------------------------------
# Style application
# ---------------------------------------------------------------------------

def apply_style():
    """
    Apply a clean white-background style to all subsequent matplotlib figures.
    Call once at the top of any script that produces plots.
    """
    plt.rcParams.update({
        # Background
        "figure.facecolor"  : "white",
        "axes.facecolor"    : "white",

        # Grid
        "axes.grid"         : True,
        "grid.color"        : "#e0e0e0",
        "grid.linewidth"    : 0.8,
        "grid.linestyle"    : "-",

        # Spines
        "axes.spines.top"   : False,
        "axes.spines.right" : False,
        "axes.edgecolor"    : "#444444",
        "axes.linewidth"    : 0.8,

        # Ticks
        "xtick.color"       : "#444444",
        "ytick.color"       : "#444444",
        "xtick.labelsize"   : 9,
        "ytick.labelsize"   : 9,

        # Labels and titles
        "axes.labelcolor"   : "#222222",
        "axes.labelsize"    : 10,
        "axes.titlesize"    : 11,
        "axes.titleweight"  : "bold",
        "axes.titlepad"     : 8,

        # Legend
        "legend.framealpha" : 0.9,
        "legend.edgecolor"  : "#cccccc",
        "legend.fontsize"   : 9,

        # Figure
        "figure.dpi"        : 100,
        "savefig.dpi"       : 150,
        "savefig.bbox"      : "tight",
        "savefig.facecolor" : "white",

        # Lines
        "lines.linewidth"   : 1.8,
        "lines.markersize"  : 5,
    })