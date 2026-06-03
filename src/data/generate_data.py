"""
src/data/generate_assets.py

Generates synthetic asset price series with distinct behavioral regimes,
saves them to data/assets.csv (with labels), data/metadata.json,
and produces one plot per asset in data/plots/.

Run from the project root:
    python src/data/generate_assets.py
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.plot_style import apply_style, COLORS

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SEED = 42
T = 500                  # total timesteps
WINDOW = 10               # look-back window for VQC input (p_{t-4} ... p_t)
TRAIN_END = 300          # t < 300  → train
VAL_END = 400            # 300 ≤ t < 400 → val
# TEST: 400 ≤ t < 500

ASSET_CONFIGS = [
    # (name,                  regime,                  params)
    #
    # Uptrends: steady smooth climb vs. staircase (climb → consolidate → climb)
    ("asset_0",  "steady_uptrend",       {"p_up": 0.80}),
    ("asset_1",  "staircase_uptrend",    {"phases": [(0,80,0.90),(80,140,0.52),(140,230,0.90),
                                                     (230,290,0.52),(290,390,0.90),(390,440,0.52),
                                                     (440,500,0.90)]}),
    # Downtrends: steady decline vs. accelerating "falling knife"
    ("asset_2",  "steady_downtrend",     {"p_up": 0.20}),
    ("asset_3",  "accel_downtrend",      {"phases": [(0,150,0.40),(150,320,0.24),(320,500,0.08)]}),

    ("asset_4",  "oscillating",          {"noise": 0.05}),
    ("asset_5",  "oscillating",          {"noise": 0.18}),
    ("asset_6",  "random_walk",          {"p_up": 0.50}),
    ("asset_7",  "random_walk",          {"p_up": 0.50}),
    ("asset_8",  "mixed_regime",         {"phases": [(0,200,0.75),(200,350,0.25),(350,500,0.50)]}),
    ("asset_9",  "mixed_regime",         {"phases": [(0,150,0.20),(150,350,0.75),(350,500,0.50)]}),
]

# One explicit color per asset (used in the combined plot)
ASSET_COLORS = [
    "#2ecc71",  # asset_0  steady uptrend       — bright green
    "#1abc9c",  # asset_1  staircase uptrend     — teal
    "#e74c3c",  # asset_2  steady downtrend      — red
    "#c0392b",  # asset_3  accelerating down     — dark crimson
    "#a29bfe",  # asset_4  clean oscillating     — lavender
    "#6c5ce7",  # asset_5  noisy oscillating     — deep violet
    "#999999",  # asset_6  random walk           — medium gray
    "#636e72",  # asset_7  random walk           — dark gray
    "#e67e22",  # asset_8  mixed regime          — orange
    "#d35400",  # asset_9  mixed regime          — burnt orange
]

# ---------------------------------------------------------------------------
# Regime generators
# ---------------------------------------------------------------------------

def gen_strong_trend(T, p_up, rng):
    steps = rng.choice([1, -1], size=T, p=[p_up, 1 - p_up])
    return steps


def gen_oscillating(T, noise, rng):
    """Near-perfect alternation with occasional flips controlled by noise."""
    steps = np.empty(T, dtype=int)
    direction = 1
    for t in range(T):
        if rng.random() < noise:
            steps[t] = -direction     # noise flip
        else:
            steps[t] = direction
        direction = -direction        # perfect alternation baseline
    return steps


def gen_random_walk(T, p_up, rng):
    return rng.choice([1, -1], size=T, p=[p_up, 1 - p_up])


def gen_mixed_regime(T, phases, rng):
    steps = np.empty(T, dtype=int)
    for (start, end, p_up) in phases:
        length = end - start
        steps[start:end] = rng.choice([1, -1], size=length, p=[p_up, 1 - p_up])
    return steps


def generate_steps(name, regime, params, rng):
    if regime in ("steady_uptrend", "steady_downtrend"):
        return gen_strong_trend(T, params["p_up"], rng)
    elif regime in ("staircase_uptrend", "accel_downtrend", "mixed_regime"):
        # All phase-based regimes share the same generator
        return gen_mixed_regime(T, params["phases"], rng)
    elif regime == "oscillating":
        return gen_oscillating(T, params["noise"], rng)
    elif regime == "random_walk":
        return gen_random_walk(T, params["p_up"], rng)
    else:
        raise ValueError(f"Unknown regime: {regime}")

# ---------------------------------------------------------------------------
# Build dataset
# ---------------------------------------------------------------------------

def build_dataset(rng):
    """
    Returns a DataFrame with columns:
        t, asset_0 ... asset_9        (cumulative price)
        label_0 ... label_9           (1 if price rises next step, else 0)
        split                         (train / val / test)
    """
    price_data = {}
    label_data = {}

    for (name, regime, params) in ASSET_CONFIGS:
        steps = generate_steps(name, regime, params, rng)

        # Cumulative price starting at 0
        prices = np.concatenate([[0], np.cumsum(steps)])  # length T+1
        price_data[name] = prices[:T]                      # t = 0 … T-1

        # Label at time t: will price rise at t+1?
        # steps[t] = price[t+1] - price[t], so label = 1 if steps[t] == 1
        labels = (steps == 1).astype(int)                  # length T
        label_data[f"label_{name.split('_')[1]}"] = labels

    df = pd.DataFrame({"t": np.arange(T)})
    for name, prices in price_data.items():
        df[name] = prices
    for col, labels in label_data.items():
        df[col] = labels

    # Split column
    conditions = [df["t"] < TRAIN_END, df["t"] < VAL_END]
    choices = ["train", "val"]
    df["split"] = np.select(conditions, choices, default="test")

    return df

# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

REGIME_COLORS = {
    "steady_uptrend":    "#2ecc71",
    "staircase_uptrend": "#1abc9c",
    "steady_downtrend":  "#e74c3c",
    "accel_downtrend":   "#c0392b",
    "oscillating":       "#a29bfe",
    "random_walk":       "#95a5a6",
    "mixed_regime":      "#e67e22",
}

SPLIT_SHADING = {
    "train": (COLORS["train"], 0.08),
    "val":   (COLORS["val"],   0.12),
    "test":  (COLORS["test"],  0.10),
}

# Human-readable labels for the combined plot legend
REGIME_LABELS = {
    "steady_uptrend":    "Steady Uptrend",
    "staircase_uptrend": "Staircase Uptrend",
    "steady_downtrend":  "Steady Downtrend",
    "accel_downtrend":   "Accelerating Downtrend",
    "oscillating":       "Oscillating",
    "random_walk":       "Random Walk",
    "mixed_regime":      "Mixed Regime",
}


def plot_asset(df, asset_idx, regime, output_dir):
    name = f"asset_{asset_idx}"
    label_col = f"label_{asset_idx}"
    color = ASSET_COLORS[asset_idx]

    fig, axes = plt.subplots(
        2, 1, figsize=(12, 6),
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08},
        sharex=True
    )
    # --- Train / val / test shading ---
    for split, (shade_color, alpha) in SPLIT_SHADING.items():
        mask = df["split"] == split
        if mask.any():
            t_start = df.loc[mask, "t"].iloc[0]
            t_end = df.loc[mask, "t"].iloc[-1] + 1
            for ax in axes:
                ax.axvspan(t_start, t_end, color=shade_color, alpha=alpha, zorder=0)

    # --- Price series ---
    ax_price = axes[0]
    ax_price.plot(df["t"], df[name], color=color, linewidth=1.4, zorder=2)
    ax_price.axhline(0, color="#aaaaaa", linewidth=0.8, linestyle="--", zorder=1)
    ax_price.set_ylabel("Cumulative Price")
    ax_price.set_title(f"{name}  ·  {REGIME_LABELS[regime]}")

    # --- Binary label bar ---
    ax_label = axes[1]
    label_colors = [color if v == 1 else "#dddddd" for v in df[label_col]]
    ax_label.bar(df["t"], df[label_col], color=label_colors, width=1.0, zorder=2)
    ax_label.set_yticks([0, 1])
    ax_label.set_yticklabels(["↓", "↑"], fontsize=9)
    ax_label.set_ylabel("Label")
    ax_label.set_xlabel("Timestep  t")

    # --- Legend ---
    legend_patches = [
        mpatches.Patch(color=SPLIT_SHADING["train"][0], alpha=0.5, label=f"Train  (t < {TRAIN_END})"),
        mpatches.Patch(color=SPLIT_SHADING["val"][0],   alpha=0.5, label=f"Val    ({TRAIN_END} – {VAL_END})"),
        mpatches.Patch(color=SPLIT_SHADING["test"][0],  alpha=0.5, label=f"Test   ({VAL_END} – {T})"),
    ]
    ax_price.legend(handles=legend_patches, loc="upper left", fontsize=8)

    out_path = output_dir / f"{name}.png"
    plt.savefig(out_path)
    plt.close(fig)
    print(f"  Saved plot -> {out_path}")


def plot_all_assets(df, output_dir):
    """Single figure with all 10 price series overlaid, color-coded by asset."""
    fig, ax = plt.subplots(figsize=(14, 7))
    # --- Train / val / test shading ---
    for split, (shade_color, alpha) in SPLIT_SHADING.items():
        mask = df["split"] == split
        if mask.any():
            t_start = df.loc[mask, "t"].iloc[0]
            t_end = df.loc[mask, "t"].iloc[-1] + 1
            ax.axvspan(t_start, t_end, color=shade_color, alpha=alpha, zorder=0)

    # --- All price series ---
    for idx, (name, regime, _) in enumerate(ASSET_CONFIGS):
        col = f"asset_{idx}"
        label = f"Asset {idx}: {REGIME_LABELS[regime]}"
        ax.plot(df["t"], df[col],
                color=ASSET_COLORS[idx],
                linewidth=1.3,
                alpha=0.85,
                label=label,
                zorder=2)

    ax.axhline(0, color="#aaaaaa", linewidth=0.8, linestyle="--", zorder=1)

    ax.set_xlabel("Timestep  t", fontsize=14)
    ax.set_ylabel("Cumulative Price", fontsize=14)
    # ax.set_title("All Assets — Cumulative Price Trajectories", fontsize=14)

    # --- Split legend entries ---
    split_patches = [
        mpatches.Patch(color=SPLIT_SHADING["train"][0], alpha=0.5, label=f"Train  (t < {TRAIN_END})"),
        mpatches.Patch(color=SPLIT_SHADING["val"][0],   alpha=0.5, label=f"Val    ({TRAIN_END}–{VAL_END})"),
        mpatches.Patch(color=SPLIT_SHADING["test"][0],  alpha=0.5, label=f"Test   ({VAL_END}–{T})"),
    ]

    # Two-column legend: asset lines on the left, split shading on the right
    asset_legend = ax.legend(loc="upper left", fontsize=7.5, ncol=1)
    ax.add_artist(asset_legend)
    ax.legend(handles=split_patches, loc="lower right", fontsize=8)

    out_path = output_dir / "all_assets.png"
    plt.savefig(out_path)
    plt.close(fig)
    print(f"  Saved combined plot -> {out_path}")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    apply_style()
    project_root = Path(__file__).resolve().parents[2]
    data_dir = project_root / "data"
    plots_dir = data_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    print("Generating synthetic asset dataset...")
    df = build_dataset(rng)

    # --- Save CSV ---
    csv_path = data_dir / "assets.csv"
    df.to_csv(csv_path, index=False)
    print(f"  Saved CSV  → {csv_path}  ({len(df)} rows)")

    # --- Save metadata ---
    metadata = {
        "seed": SEED,
        "T": T,
        "window": WINDOW,
        "splits": {
            "train": [0, TRAIN_END],
            "val":   [TRAIN_END, VAL_END],
            "test":  [VAL_END, T],
        },
        "assets": [
            {"name": name, "regime": regime, "params": params}
            for (name, regime, params) in ASSET_CONFIGS
        ],
    }
    meta_path = data_dir / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"  Saved meta → {meta_path}")

    # --- Plot each asset ---
    print("Generating per-asset plots...")
    for idx, (name, regime, _) in enumerate(ASSET_CONFIGS):
        plot_asset(df, idx, regime, plots_dir)

    # --- Combined plot ---
    print("Generating combined plot...")
    plot_all_assets(df, plots_dir)

    print("\nDone. Summary:")
    print(f"  Assets     : {len(ASSET_CONFIGS)}")
    print(f"  Timesteps  : {T}  (train={TRAIN_END}, val={VAL_END - TRAIN_END}, test={T - VAL_END})")
    print(f"  CSV        : {csv_path}")
    print(f"  Plots      : {plots_dir}/")


if __name__ == "__main__":
    main()