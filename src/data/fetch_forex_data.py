"""
src/data/fetch_forex_data.py

Fetches daily forex data for 10 currency pairs (2022-2024),
normalises to cumulative-return format matching assets.csv schema,
saves CSV + metadata + plots.

Asset universe — mirrors synthetic regime structure:
  Strong trends  : USD/ARS, USD/TRY  (EM currency collapse)
  Moderate trends: USD/RUB, USD/JPY  (sanctions / carry trade)
  Oscillating    : USD/CHF, EUR/USD  (stable majors)
  Mixed/noisy    : USD/BRL, USD/ZAR, USD/CNY, GBP/USD

Outputs
-------
data/forex/
    assets_forex.csv
    metadata_forex.json
    plots/
        asset_N_TICKER.png   per-pair price + label
        all_assets_forex.png combined overlay

Run from project root:
    python src/data/fetch_forex_data.py

Requires:
    pip install yfinance --break-system-packages
"""

import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

try:
    import yfinance as yf
except ImportError:
    print("ERROR: pip install yfinance --break-system-packages")
    sys.exit(1)

from src.utils.plot_style import apply_style, COLORS

apply_style()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

START = "2022-01-01"
END   = "2024-12-31"

# (ticker, display_name, regime)
ASSETS = [
    ("USDARS=X", "USD/ARS", "strong_trend"),
    ("USDTRY=X", "USD/TRY", "strong_trend"),
    ("USDRUB=X", "USD/RUB", "moderate_trend"),
    ("USDJPY=X", "USD/JPY", "moderate_trend"),
    ("USDCHF=X", "USD/CHF", "oscillating"),
    ("EURUSD=X", "EUR/USD", "oscillating"),
    ("USDBRL=X", "USD/BRL", "mixed_noisy"),
    ("USDZAR=X", "USD/ZAR", "mixed_noisy"),
    ("USDCNY=X", "USD/CNY", "mixed_noisy"),
    ("GBPUSD=X", "GBP/USD", "mixed_noisy"),
]

TRAIN_FRAC = 0.60
VAL_FRAC   = 0.20

REGIME_COLORS = {
    "strong_trend"   : "#d62728",
    "moderate_trend" : "#e67e22",
    "oscillating"    : "#2ca02c",
    "mixed_noisy"    : "#7f7f7f",
}

SPLIT_SHADING = {
    "train" : (COLORS["train"], 0.10),
    "val"   : (COLORS["val"],   0.12),
    "test"  : (COLORS["test"],  0.10),
}

# ---------------------------------------------------------------------------
# Fetch
# ---------------------------------------------------------------------------

def fetch_prices() -> pd.DataFrame:
    tickers = [a[0] for a in ASSETS]
    print(f"  Fetching {len(tickers)} pairs: {', '.join(tickers)}")
    print(f"  Window: {START} → {END}")

    raw = yf.download(
        tickers, start=START, end=END,
        interval="1d", auto_adjust=True, progress=False,
    )

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"][tickers]
    else:
        prices = raw[["Close"]]
        prices.columns = tickers

    prices = prices.dropna()
    print(f"  Trading days: {len(prices)}")
    return prices

# ---------------------------------------------------------------------------
# Build dataset
# ---------------------------------------------------------------------------

def assign_splits(T: int) -> list:
    train_end = int(T * TRAIN_FRAC)
    val_end   = int(T * (TRAIN_FRAC + VAL_FRAC))
    return ["train" if t < train_end
            else "val" if t < val_end
            else "test"
            for t in range(T)]


def build_dataset(prices: pd.DataFrame) -> pd.DataFrame:
    T      = len(prices)
    splits = assign_splits(T)
    rows   = []

    # Pre-compute ±1 step series for each asset so np.diff gives
    # exactly ±1 in WindowDataset — matching the synthetic data schema.
    step_series = {}
    for idx, (ticker, _, _) in enumerate(ASSETS):
        series = prices[ticker].values
        steps  = np.sign(np.diff(series)).astype(int)  # (T-1,) of ±1
        # Cumulative sum of ±1 steps, starting at 0
        cum = np.concatenate([[0], np.cumsum(steps)])   # (T,)
        step_series[idx] = (cum, steps)

    for t in range(T):
        row = {"t": t, "split": splits[t]}
        for idx in range(len(ASSETS)):
            cum, steps = step_series[idx]
            row[f"asset_{idx}"] = int(cum[t])
            # Label: will price rise tomorrow?
            if t < T - 1:
                row[f"label_{idx}"] = int(steps[t] == 1)
            else:
                row[f"label_{idx}"] = 0
        rows.append(row)

    return pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_asset(df, asset_idx, ticker, name, regime, output_dir):
    col       = f"asset_{asset_idx}"
    label_col = f"label_{asset_idx}"
    color     = REGIME_COLORS.get(regime, "#333333")

    fig, axes = plt.subplots(
        2, 1, figsize=(12, 5),
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08},
        sharex=True
    )

    T         = len(df)
    train_end = (df["split"] == "train").sum()
    val_end   = train_end + (df["split"] == "val").sum()

    for ax in axes:
        ax.axvspan(0,         train_end, color=COLORS["train"], alpha=0.08)
        ax.axvspan(train_end, val_end,   color=COLORS["val"],   alpha=0.10)
        ax.axvspan(val_end,   T,         color=COLORS["test"],  alpha=0.08)

    axes[0].plot(df["t"], df[col], color=color, lw=1.6)
    axes[0].axhline(0, color="#aaaaaa", lw=0.8, ls="--")
    axes[0].set_ylabel("Cumulative return (%)")
    axes[0].set_title(
        f"asset_{asset_idx}  ·  {ticker}  ({name})  "
        f"·  {regime.replace('_', ' ').title()}"
    )

    bar_colors = [color if v == 1 else "#cccccc" for v in df[label_col]]
    axes[1].bar(df["t"], df[label_col], color=bar_colors, width=1.0)
    axes[1].set_yticks([0, 1])
    axes[1].set_yticklabels(["↓", "↑"], fontsize=9)
    axes[1].set_ylabel("Label")
    axes[1].set_xlabel("Trading day  t")

    legend_patches = [
        mpatches.Patch(color=COLORS["train"], alpha=0.5,
                       label=f"Train (t<{train_end})"),
        mpatches.Patch(color=COLORS["val"],   alpha=0.5,
                       label=f"Val ({train_end}–{val_end})"),
        mpatches.Patch(color=COLORS["test"],  alpha=0.5,
                       label=f"Test ({val_end}–{T})"),
    ]
    axes[0].legend(handles=legend_patches, loc="upper left", fontsize=8)

    out = output_dir / f"asset_{asset_idx}_{ticker.replace('=X','')}.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved → {out.name}")


def plot_all_assets(df, output_dir):
    fig, ax = plt.subplots(figsize=(14, 6))

    T         = len(df)
    train_end = (df["split"] == "train").sum()
    val_end   = train_end + (df["split"] == "val").sum()

    ax.axvspan(0,         train_end, color=COLORS["train"], alpha=0.08,
               label="Train")
    ax.axvspan(train_end, val_end,   color=COLORS["val"],   alpha=0.10,
               label="Val")
    ax.axvspan(val_end,   T,         color=COLORS["test"],  alpha=0.08,
               label="Test")

    for idx, (ticker, name, regime) in enumerate(ASSETS):
        color = REGIME_COLORS.get(regime, "#333333")
        ax.plot(df["t"], df[f"asset_{idx}"],
                color=color, lw=1.4, alpha=0.85,
                label=f"Asset {idx}: {ticker}  ({regime.replace('_',' ')})")

    ax.axhline(0, color="#aaaaaa", lw=0.8, ls="--")
    ax.set_xlabel("Trading day  t", fontsize=11)
    ax.set_ylabel("Cumulative return (%)", fontsize=11)
    ax.set_title(
        f"Forex Dataset  ·  {START} to {END}  ·  Daily",
        fontsize=12
    )
    ax.legend(fontsize=7.5, ncol=2, loc="upper left")

    out = output_dir / "all_assets_forex.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved → {out.name}")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    out_dir   = PROJECT_ROOT / "data" / "forex"
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Forex Data Fetch  (2022–2024, daily)")
    print("=" * 60)

    print("\nFetching from Yahoo Finance...")
    prices = fetch_prices()

    print("\nBuilding dataset...")
    df = build_dataset(prices)
    T  = len(df)

    train_n = (df["split"] == "train").sum()
    val_n   = (df["split"] == "val").sum()
    test_n  = (df["split"] == "test").sum()

    print(f"  Total bars : {T}")
    print(f"  Train      : {train_n}  ({train_n/T*100:.0f}%)")
    print(f"  Val        : {val_n}    ({val_n/T*100:.0f}%)")
    print(f"  Test       : {test_n}   ({test_n/T*100:.0f}%)")

    csv_path = out_dir / "assets_forex.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n  Saved CSV  → {csv_path}")

    metadata = {
        "source"   : "Yahoo Finance (yfinance)",
        "start"    : START,
        "end"      : END,
        "interval" : "1d",
        "T"        : T,
        "splits"   : {
            "train" : [0, int(train_n)],
            "val"   : [int(train_n), int(train_n + val_n)],
            "test"  : [int(train_n + val_n), T],
        },
        "assets" : [
            {"index": i, "ticker": t, "name": n, "regime": r}
            for i, (t, n, r) in enumerate(ASSETS)
        ],
    }
    meta_path = out_dir / "metadata_forex.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"  Saved meta → {meta_path}")

    print("\nGenerating plots...")
    for idx, (ticker, name, regime) in enumerate(ASSETS):
        plot_asset(df, idx, ticker, name, regime, plots_dir)

    plot_all_assets(df, plots_dir)

    print("\nLabel statistics (fraction of up-days):")
    print(f"  {'Idx':<5} {'Ticker':<12} {'Regime':<16} "
          f"{'Train↑%':>8}  {'Val↑%':>7}  {'Test↑%':>7}  {'Overall↑%':>10}")
    print(f"  {'-'*65}")
    for idx, (ticker, name, regime) in enumerate(ASSETS):
        tr = df[df["split"]=="train"][f"label_{idx}"].mean()*100
        vl = df[df["split"]=="val"  ][f"label_{idx}"].mean()*100
        te = df[df["split"]=="test" ][f"label_{idx}"].mean()*100
        ov = df[f"label_{idx}"].mean()*100
        print(f"  {idx:<5} {ticker:<12} {regime:<16} "
              f"{tr:>7.1f}%  {vl:>6.1f}%  {te:>6.1f}%  {ov:>9.1f}%")

    print(f"\nDone.")
    print(f"\nTo run the full pipeline:")
    print(f"  python src/model/train.py \\")
    print(f"      --csv data/forex/assets_forex.csv \\")
    print(f"      --save_dir results/forex/training")
    print(f"  python src/calibration/budget_sweep.py \\")
    print(f"      --csv data/forex/assets_forex.csv \\")
    print(f"      --model results/forex/training/best_model.pth \\")
    print(f"      --save_dir results/forex/calibration")
    print(f"  python src/simulation/portfolio_sim.py \\")
    print(f"      --csv data/forex/assets_forex.csv \\")
    print(f"      --model results/forex/training/best_model.pth \\")
    print(f"      --cal results/forex/calibration/calibration.json \\")
    print(f"      --results_dir results/forex")


if __name__ == "__main__":
    main()