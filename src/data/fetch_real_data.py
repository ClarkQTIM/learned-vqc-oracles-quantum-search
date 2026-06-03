"""
src/data/fetch_real_data.py

Fetches real market data for the 2026 Iran War event study.
(Operation Epic Fury, Feb 28 2026 — US/Israel strikes on Iran)

Asset universe — clear directional separation:
  Winners  (defense/energy):  LMT, XOM, CVX, RTX, GLD
  Losers   (airlines/travel): DAL, UAL, ABNB, MAR
  Mixed    (broad market):    JPM

Outputs
-------
data/real/
    assets_real.csv         same schema as assets.csv
    metadata_real.json      tickers, event window, split boundaries
    plots/
        asset_0.png ... asset_9.png   per-asset price + label
        all_assets.png                combined overlay

Run from project root:
    python src/data/fetch_real_data.py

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
    print("ERROR: yfinance not installed.")
    print("Run: pip install yfinance --break-system-packages")
    sys.exit(1)

from src.utils.plot_style import apply_style, COLORS

apply_style()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

EVENT_START = "2026-03-01"
EVENT_END   = "2026-03-22"
INTERVAL    = "1h"

# (ticker, display_name, regime)
ASSETS = [
    ("LMT",  "Lockheed Martin",  "defense_winner"),
    ("XOM",  "ExxonMobil",       "energy_winner"),
    ("CVX",  "Chevron",          "energy_winner"),
    ("RTX",  "Raytheon",         "defense_winner"),
    ("GLD",  "Gold ETF",         "safe_haven"),
    ("DAL",  "Delta Airlines",   "travel_loser"),
    ("UAL",  "United Airlines",  "travel_loser"),
    ("ABNB", "Airbnb",           "travel_loser"),
    ("MAR",  "Marriott",         "travel_loser"),
    ("JPM",  "JP Morgan",        "broad_market"),
]

# Chronological split fractions
TRAIN_FRAC = 0.60
VAL_FRAC   = 0.20
# TEST_FRAC  = 0.20  (remainder)

# Colour per regime
REGIME_COLORS = {
    "defense_winner" : "#2ca02c",
    "energy_winner"  : "#17becf",
    "safe_haven"     : "#9467bd",
    "travel_loser"   : "#d62728",
    "broad_market"   : "#7f7f7f",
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
    """
    Download adjusted closing prices for all tickers.
    Returns a DataFrame indexed by date with one column per ticker.
    """
    tickers = [a[0] for a in ASSETS]
    print(f"  Fetching {len(tickers)} tickers: {', '.join(tickers)}")
    print(f"  Window: {EVENT_START} → {EVENT_END}")

    raw = yf.download(
        tickers,
        start=EVENT_START,
        end=EVENT_END,
        interval=INTERVAL,
        auto_adjust=True,
        progress=False,
    )

    # yfinance returns MultiIndex columns — grab Close
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"][tickers]
    else:
        prices = raw[["Close"]]
        prices.columns = tickers

    # Drop any days where any ticker has NaN (e.g. holidays)
    prices = prices.dropna()
    print(f"  Hourly bars fetched : {len(prices)}")

    return prices


# ---------------------------------------------------------------------------
# Build dataset
# ---------------------------------------------------------------------------

def build_dataset(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Convert price DataFrame to the assets.csv schema:
        t, asset_0..9, label_0..9, split
    Prices are normalised to start at 0 (cumulative return from day 1).
    """
    T      = len(prices)
    splits = assign_splits(T)

    rows = []
    for t in range(T):
        row = {"t": t, "split": splits[t]}
        for idx, (ticker, _, _) in enumerate(ASSETS):
            # Normalised price: cumulative sum of +1/-1 steps
            # Same schema as synthetic — price starts at 0
            price_series = prices[ticker].values
            # Use raw price for label, normalised index for CSV
            row[f"asset_{idx}"] = float(
                price_series[t] / price_series[0] * 100 - 100
            )
            # Label: will price rise tomorrow?
            if t < T - 1:
                row[f"label_{idx}"] = int(
                    price_series[t + 1] > price_series[t])
            else:
                row[f"label_{idx}"] = 0   # last day — no label
        rows.append(row)

    return pd.DataFrame(rows)


def assign_splits(T: int) -> list:
    """Assign 'train'/'val'/'test' chronologically."""
    train_end = int(T * TRAIN_FRAC)
    val_end   = int(T * (TRAIN_FRAC + VAL_FRAC))
    splits    = []
    for t in range(T):
        if t < train_end:
            splits.append("train")
        elif t < val_end:
            splits.append("val")
        else:
            splits.append("test")
    return splits


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_asset(df: pd.DataFrame, asset_idx: int,
               ticker: str, name: str, regime: str,
               output_dir: Path):
    col       = f"asset_{asset_idx}"
    label_col = f"label_{asset_idx}"
    color     = REGIME_COLORS.get(regime, "#333333")

    fig, axes = plt.subplots(
        2, 1, figsize=(12, 5),
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08},
        sharex=True
    )

    T = len(df)
    train_end = (df["split"] == "train").sum()
    val_end   = train_end + (df["split"] == "val").sum()

    for ax in axes:
        ax.axvspan(0,         train_end, color=COLORS["train"], alpha=0.08)
        ax.axvspan(train_end, val_end,   color=COLORS["val"],   alpha=0.10)
        ax.axvspan(val_end,   T,         color=COLORS["test"],  alpha=0.08)

    # Price
    ax_price = axes[0]
    ax_price.plot(df["t"], df[col], color=color, lw=1.6)
    ax_price.axhline(0, color="#aaaaaa", lw=0.8, ls="--")
    ax_price.set_ylabel("Cumulative return (%)")
    ax_price.set_title(
        f"asset_{asset_idx}  ·  {ticker}  ({name})  ·  {regime.replace('_', ' ').title()}"
    )

    # Label bar
    ax_label = axes[1]
    bar_colors = [color if v == 1 else "#cccccc"
                  for v in df[label_col]]
    ax_label.bar(df["t"], df[label_col],
                 color=bar_colors, width=1.0)
    ax_label.set_yticks([0, 1])
    ax_label.set_yticklabels(["↓", "↑"], fontsize=9)
    ax_label.set_ylabel("Label")
    ax_label.set_xlabel("Hour  t")

    # Legend
    legend_patches = [
        mpatches.Patch(color=COLORS["train"], alpha=0.5,
                       label=f"Train (t<{train_end})"),
        mpatches.Patch(color=COLORS["val"],   alpha=0.5,
                       label=f"Val ({train_end}-{val_end})"),
        mpatches.Patch(color=COLORS["test"],  alpha=0.5,
                       label=f"Test ({val_end}-{T})"),
    ]
    ax_price.legend(handles=legend_patches, loc="upper left",
                    fontsize=8)

    out_path = output_dir / f"asset_{asset_idx}_{ticker}.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved → {out_path.name}")


def plot_all_assets(df: pd.DataFrame, prices: pd.DataFrame,
                    output_dir: Path):
    fig, ax = plt.subplots(figsize=(14, 6))

    T = len(df)
    train_end = (df["split"] == "train").sum()
    val_end   = train_end + (df["split"] == "val").sum()

    ax.axvspan(0,         train_end, color=COLORS["train"], alpha=0.08,
               label=f"Train")
    ax.axvspan(train_end, val_end,   color=COLORS["val"],   alpha=0.10,
               label=f"Val")
    ax.axvspan(val_end,   T,         color=COLORS["test"],  alpha=0.08,
               label=f"Test")

    for idx, (ticker, name, regime) in enumerate(ASSETS):
        color = REGIME_COLORS.get(regime, "#333333")
        ax.plot(df["t"], df[f"asset_{idx}"],
                color=color, lw=1.4, alpha=0.85,
                label=f"asset_{idx}  {ticker}  ({regime.replace('_',' ')})")

    ax.axhline(0, color="#aaaaaa", lw=0.8, ls="--")
    ax.set_xlabel("Hour  t", fontsize=11)
    ax.set_ylabel("Cumulative return (%)", fontsize=11)
    ax.set_title(
        f"2026 Iran War Event Study  ·  {EVENT_START} to {EVENT_END}  "
        f"·  All Assets  (hourly, shock window)",
        fontsize=12
    )
    ax.legend(fontsize=7.5, ncol=2, loc="upper left")

    out_path = output_dir / "all_assets_real.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved → {out_path.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    out_dir   = PROJECT_ROOT / "data" / "real"
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Real Data Fetch — 2026 Iran War Event Study")
    print("=" * 60)

    # Fetch
    print("\nFetching prices from Yahoo Finance...")
    prices = fetch_prices()

    # Build dataset
    print("\nBuilding dataset...")
    df = build_dataset(prices)
    T  = len(df)

    train_n = (df["split"] == "train").sum()
    val_n   = (df["split"] == "val").sum()
    test_n  = (df["split"] == "test").sum()

    print(f"  Total bars : {T}  (hourly)")
    print(f"  Train      : {train_n}  ({train_n/T*100:.0f}%)")
    print(f"  Val        : {val_n}    ({val_n/T*100:.0f}%)")
    print(f"  Test       : {test_n}   ({test_n/T*100:.0f}%)")

    # Save CSV
    csv_path = out_dir / "assets_real.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n  Saved CSV  → {csv_path}")

    # Save metadata
    metadata = {
        "event"       : "2026 Iran War (Operation Epic Fury)",
        "start"       : EVENT_START,
        "end"         : EVENT_END,
        "T"           : T,
        "splits"      : {
            "train" : [0, int(train_n)],
            "val"   : [int(train_n), int(train_n + val_n)],
            "test"  : [int(train_n + val_n), T],
        },
        "assets" : [
            {"index": i, "ticker": t, "name": n, "regime": r}
            for i, (t, n, r) in enumerate(ASSETS)
        ],
    }
    meta_path = out_dir / "metadata_real.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"  Saved meta → {meta_path}")

    # Per-asset plots
    print("\nGenerating per-asset plots...")
    for idx, (ticker, name, regime) in enumerate(ASSETS):
        plot_asset(df, idx, ticker, name, regime, plots_dir)

    # Combined plot
    print("\nGenerating combined plot...")
    plot_all_assets(df, prices, plots_dir)

    # Quick label stats
    print("\nLabel statistics (fraction of up-days per asset):")
    print(f"  {'Idx':<5} {'Ticker':<6} {'Regime':<20} "
          f"{'Train↑%':>8}  {'Val↑%':>7}  {'Test↑%':>7}")
    print(f"  {'-'*55}")
    for idx, (ticker, name, regime) in enumerate(ASSETS):
        for split in ["train", "val", "test"]:
            mask = df["split"] == split
        tr = df[df["split"]=="train"][f"label_{idx}"].mean()*100
        vl = df[df["split"]=="val"  ][f"label_{idx}"].mean()*100
        te = df[df["split"]=="test" ][f"label_{idx}"].mean()*100
        print(f"  {idx:<5} {ticker:<6} {regime:<20} "
              f"{tr:>7.1f}%  {vl:>6.1f}%  {te:>6.1f}%")

    print("\nDone.")
    print(f"  CSV     : {csv_path}")
    print(f"  Plots   : {plots_dir}/")
    print(f"\nTo run the full pipeline on real data:")
    print(f"  python src/calibration/budget_sweep.py "
          f"--csv data/real/assets_real.csv")
    print(f"  python src/simulation/portfolio_sim.py "
          f"--csv data/real/assets_real.csv")


if __name__ == "__main__":
    main()