"""
src/utils/plot_oracle_efficiency.py

Regenerate the oracle efficiency scatter plot from a saved summary.json.
No simulation rerun needed.

Run from project root:
    python src/utils/plot_oracle_efficiency.py
    python src/utils/plot_oracle_efficiency.py \
        --summary results/syn/combined/summary.json \
        --out     results/syn/combined/oracle_efficiency.png
"""

import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.plot_style import apply_style

# ---------------------------------------------------------------------------
# Policy visual spec
# ---------------------------------------------------------------------------
# Each policy key maps to (color, marker, family_label)
# Colors within a family vary by shade; marker encodes family.

POLICY_VISUAL = {
    # ── Random ──────────────────────────────────────────────
    "random"      : ("#7f7f7f", "X",  "Random"),

    # ── Argmax ──────────────────────────────────────────────
    "argmax"      : ("#e67e22", "*",  "Argmax"),

    # ── Grover — circles, green family ──────────────────────
    "grover_kG1"  : ("#1a7a1a", "o",  "Grover"),
    "grover_kG2"  : ("#52b052", "o",  "Grover"),
    "grover_kG3"  : ("#96d496", "o",  "Grover"),

    # ── DH fixed — squares, color family by k_DH, marker by k_G_inner
    # k_DH=1: orange-brown family
    # k_DH=2: crimson family
    # k_DH=3: magenta/purple family
    # k_G_inner encoded by marker: s=1, p=2, h=3
    "dh_f_1_1"   : ("#b35900", "s",  "DH fixed"),   # k_DH=1 orange, k_G=1 square
    "dh_f_1_2"   : ("#cc7a00", "p",  "DH fixed"),   # k_DH=1 orange, k_G=2 pentagon
    "dh_f_1_3"   : ("#e69900", "h",  "DH fixed"),   # k_DH=1 orange, k_G=3 hexagon
    "dh_f_2_1"   : ("#8b0000", "s",  "DH fixed"),   # k_DH=2 crimson, k_G=1 square
    "dh_f_2_2"   : ("#b22222", "p",  "DH fixed"),   # k_DH=2 crimson, k_G=2 pentagon
    "dh_f_2_3"   : ("#dc143c", "h",  "DH fixed"),   # k_DH=2 crimson, k_G=3 hexagon
    "dh_f_3_1"   : ("#6a0dad", "s",  "DH fixed"),   # k_DH=3 purple, k_G=1 square
    "dh_f_3_2"   : ("#9b30d9", "p",  "DH fixed"),   # k_DH=3 purple, k_G=2 pentagon
    "dh_f_3_3"   : ("#c875f5", "h",  "DH fixed"),   # k_DH=3 purple, k_G=3 hexagon

    # ── DH zero — diamonds, blue family ────────────────────
    "dh_zero_1"   : ("#1f77b4", "D",  "DH adaptive"),
    "dh_zero_2"   : ("#5599cc", "D",  "DH adaptive"),
    "dh_zero_3"   : ("#88bbee", "D",  "DH adaptive"),
    # ── DH random — diamonds, purple family ─────────────────
    "dh_random_1" : ("#7b2d8b", "D",  "DH adaptive"),
    "dh_random_2" : ("#9467bd", "D",  "DH adaptive"),
    "dh_random_3" : ("#c2a0d8", "D",  "DH adaptive"),
}

# Human-readable label for each policy (used in legend)
POLICY_LABEL = {
    "random"      : "Random",
    "argmax"      : "Argmax",
    "grover_kG1"  : r"Grover $k_G=1$",
    "grover_kG2"  : r"Grover $k_G=2$",
    "grover_kG3"  : r"Grover $k_G=3$",
    "dh_f_1_1"   : r"DH fixed $k_{DH}=1, k_G=1$",
    "dh_f_1_2"   : r"DH fixed $k_{DH}=1, k_G=2$",
    "dh_f_1_3"   : r"DH fixed $k_{DH}=1, k_G=3$",
    "dh_f_2_1"   : r"DH fixed $k_{DH}=2, k_G=1$",
    "dh_f_2_2"   : r"DH fixed $k_{DH}=2, k_G=2$",
    "dh_f_2_3"   : r"DH fixed $k_{DH}=2, k_G=3$",
    "dh_f_3_1"   : r"DH fixed $k_{DH}=3, k_G=1$",
    "dh_f_3_2"   : r"DH fixed $k_{DH}=3, k_G=2$",
    "dh_f_3_3"   : r"DH fixed $k_{DH}=3, k_G=3$",
    "dh_zero_1"   : r"DH zero $k_{DH}=1$",
    "dh_zero_2"   : r"DH zero $k_{DH}=2$",
    "dh_zero_3"   : r"DH zero $k_{DH}=3$",
    "dh_random_1" : r"DH random $k_{DH}=1$",
    "dh_random_2" : r"DH random $k_{DH}=2$",
    "dh_random_3" : r"DH random $k_{DH}=3$",
}

# Draw order — families together so legend groups naturally
DRAW_ORDER = [
    "random",
    "grover_kG1", "grover_kG2", "grover_kG3",
    "dh_f_1_1", "dh_f_1_2", "dh_f_1_3",
    "dh_f_2_1", "dh_f_2_2", "dh_f_2_3",
    "dh_f_3_1", "dh_f_3_2", "dh_f_3_3",
    "dh_zero_1", "dh_zero_2", "dh_zero_3",
    "dh_random_1", "dh_random_2", "dh_random_3",
    # dh_zero and dh_random are duplicates of dh_zero_3/dh_random_3 — skip
    "argmax",
]

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def plot(summary: dict, out_path: Path):
    apply_style()
    fig, ax = plt.subplots(figsize=(14, 9))

    plotted = []   # (handle, label) for legend

    for key in DRAW_ORDER:
        if key not in summary:
            continue
        s = summary[key]

        color, marker, _ = POLICY_VISUAL.get(
            key, ("#333333", "o", "Other"))
        label = POLICY_LABEL.get(key, key)

        x    = s["mean_oracle_calls"]
        y    = s["final_gain_mean"]
        yerr = s["final_gain_std"]

        ms = 14 if marker == "*" else 11 if marker == "X" else 10

        eb = ax.errorbar(
            x, y, yerr=yerr,
            fmt=marker,
            color=color,
            markersize=ms,
            markeredgecolor="white",
            markeredgewidth=0.6,
            capsize=4,
            capthick=1.2,
            elinewidth=1.2,
            zorder=3,
        )

        # Proxy for legend
        handle = mlines.Line2D(
            [], [],
            color=color,
            marker=marker,
            markersize=ms * 0.8,
            markeredgecolor="white",
            markeredgewidth=0.5,
            linestyle="None",
            label=label,
        )
        plotted.append(handle)

    # Pareto frontier annotation line (faint)
    pareto_keys = ["random", "grover_kG1", "grover_kG2",
                   "dh_zero_3", "dh_random_3", "argmax"]
    px, py = [], []
    for k in pareto_keys:
        if k in summary:
            px.append(summary[k]["mean_oracle_calls"])
            py.append(summary[k]["final_gain_mean"])
    ax.plot(px, py, color="#aaaaaa", lw=1.0, ls="--",
            zorder=1, label="_nolegend_")

    ax.axhline(0, color="#cccccc", lw=0.8, ls="--", zorder=0)

    ax.set_xlabel("Mean oracle calls per decision", fontsize=15)
    ax.set_ylabel("Final cumulative gain  (mean ± std)", fontsize=15)

    # Two-column legend, grouped by family with separators
    legend_handles = []
    prev_family = None
    for h in plotted:
        key = [k for k, v in POLICY_LABEL.items() if v == h.get_label()]
        family = POLICY_VISUAL.get(key[0] if key else "", ("", "", "Other"))[2]
        if prev_family and family != prev_family:
            # Invisible separator
            legend_handles.append(
                mlines.Line2D([], [], color="none",
                              label=" ", linestyle="None"))
        legend_handles.append(h)
        prev_family = family

    ax.legend(
        handles=legend_handles,
        loc="lower right",
        fontsize=11,
        ncol=2,
        framealpha=0.92,
        edgecolor="#cccccc",
        handlelength=1.2,
        columnspacing=1.0,
    )

    ax.tick_params(labelsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved → {out_path}")


# ---------------------------------------------------------------------------
# Trajectory plot (reads saved trajectory.csv files)
# ---------------------------------------------------------------------------

def plot_trajectories(results_dir: Path, out_path: Path):
    apply_style()
    fig, ax = plt.subplots(figsize=(14, 7))

    for key in DRAW_ORDER:
        traj_path = results_dir / key / "trajectory.csv"
        if not traj_path.exists():
            continue

        import pandas as pd
        df = pd.read_csv(traj_path)
        color, marker, _ = POLICY_VISUAL.get(key, ("#333333", "o", "Other"))
        label = POLICY_LABEL.get(key, key)

        ts   = df["timestep"].values
        mean = df["mean_cum_gain"].values
        std  = df["std_cum_gain"].values

        lw = 2.5 if key in ("argmax", "random") else 1.8
        ls = ":" if key == "random" else              "-" if key.startswith("grover") or key == "argmax" else "--"

        ax.plot(ts, mean, color=color, lw=lw, ls=ls, label=label, zorder=3)
        ax.fill_between(ts, mean - std, mean + std,
                        color=color, alpha=0.07)

    ax.axhline(0, color="#cccccc", lw=0.8, ls="--", zorder=0)
    ax.set_xlabel("Timestep  (test set)", fontsize=15)
    ax.set_ylabel("Mean cumulative gain", fontsize=15)
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=11, ncol=2, loc="upper left",
              framealpha=0.92, edgecolor="#cccccc")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved → {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=str,
                        default="results/syn/combined/summary.json")
    parser.add_argument("--out",     type=str,
                        default="results/syn/combined/oracle_efficiency.png")
    args = parser.parse_args()

    summary_path = PROJECT_ROOT / args.summary
    out_path     = PROJECT_ROOT / args.out

    with open(summary_path) as f:
        summary = json.load(f)

    print(f"Loaded {len(summary)} policies from {summary_path}")
    plot(summary, out_path)

    # Also regenerate trajectory plot
    results_dir  = summary_path.parent.parent   # results/syn/
    traj_out     = summary_path.parent / "all_trajectories.png"
    plot_trajectories(results_dir, traj_out)


if __name__ == "__main__":
    main()