"""
src/model/check_per_asset.py

Break down test_predictions.csv by asset to see where the model
is succeeding and where it's struggling.

Run from project root:
    python src/model/check_per_asset.py
"""

import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_auc_score

import argparse
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.plot_style import apply_style

# ---------------------------------------------------------------------------
# Config — must match generate_assets.py
# ---------------------------------------------------------------------------

ASSET_CONFIGS = [
    ("asset_0",  "Steady Uptrend"),
    ("asset_1",  "Staircase Uptrend"),
    ("asset_2",  "Steady Downtrend"),
    ("asset_3",  "Accelerating Downtrend"),
    ("asset_4",  "Clean Oscillating"),
    ("asset_5",  "Noisy Oscillating"),
    ("asset_6",  "Random Walk"),
    ("asset_7",  "Random Walk"),
    ("asset_8",  "Mixed Regime"),
    ("asset_9",  "Mixed Regime"),
]

ASSET_COLORS = [
    "#2ecc71", "#1abc9c",   # uptrends
    "#e74c3c", "#c0392b",   # downtrends
    "#a29bfe", "#6c5ce7",   # oscillating
    "#999999", "#444444",   # random walks
    "#e67e22", "#d35400",   # mixed
]

# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=str,
                        default="results/syn/training/test_predictions.csv")
    parser.add_argument("--save_dir",    type=str,
                        default="results/syn/training")
    args = parser.parse_args()

    apply_style()
    pred_path = PROJECT_ROOT / args.predictions
    out_dir   = PROJECT_ROOT / args.save_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if not pred_path.exists():
        print(f"ERROR: {pred_path} not found. Run train.py first.")
        sys.exit(1)

    df        = pd.read_csv(pred_path)
    n_total   = len(df)
    n_assets  = len(ASSET_CONFIGS)
    per_asset = n_total // n_assets

    print(f"Total test windows : {n_total}")
    print(f"Assets             : {n_assets}")
    print(f"Windows per asset  : {per_asset}")
    print()

    # ── Per-asset metrics ──────────────────────────────────────────────────
    results = []

    header = f"{'Asset':<10}  {'Regime':<28}  {'Acc':>7}  {'AUC':>7}  "  \
             f"{'Label=1 %':>10}  {'Pred=1 %':>10}  {'Mean score':>11}"
    print(header)
    print("-" * len(header))

    for i, (name, regime) in enumerate(ASSET_CONFIGS):
        chunk = df.iloc[i * per_asset : (i + 1) * per_asset]

        labels = chunk["true_label"].values
        preds  = chunk["predicted"].values
        scores = chunk["score_up"].values

        acc        = (labels == preds).mean() * 100
        label_rate = labels.mean() * 100
        pred_rate  = preds.mean() * 100
        mean_score = scores.mean()

        try:
            auc = roc_auc_score(labels, scores)
        except ValueError:
            auc = float("nan")

        print(f"{name:<10}  {regime:<28}  {acc:>6.1f}%  {auc:>7.4f}  "
              f"{label_rate:>9.1f}%  {pred_rate:>9.1f}%  {mean_score:>11.4f}")

        results.append({
            "asset"      : name,
            "regime"     : regime,
            "accuracy"   : round(acc, 2),
            "auc"        : round(auc, 4),
            "label_rate" : round(label_rate, 2),
            "pred_rate"  : round(pred_rate, 2),
            "mean_score" : round(mean_score, 4),
        })

    # Overall
    overall_acc = (df["true_label"] == df["predicted"]).mean() * 100
    overall_auc = roc_auc_score(df["true_label"], df["score_up"])
    print("-" * len(header))
    print(f"{'OVERALL':<10}  {'':<28}  {overall_acc:>6.1f}%  {overall_auc:>7.4f}")

    # ── Save JSON ──────────────────────────────────────────────────────────
    out_json = out_dir / "per_asset_metrics.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {out_json}")

    # ── Plot ───────────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    names  = [r["asset"] for r in results]
    accs   = [r["accuracy"] for r in results]
    aucs   = [r["auc"] for r in results]
    x      = np.arange(len(names))

    # Accuracy bars
    bars1 = ax1.bar(x, accs, color=ASSET_COLORS, width=0.6, zorder=2)
    ax1.axhline(50,          color="#d62728", linewidth=1,
                linestyle="--", label="Random (50%)")
    ax1.axhline(overall_acc, color="#1f77b4", linewidth=1,
                linestyle="--", label=f"Overall ({overall_acc:.1f}%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 100)
    ax1.set_title("Per-Asset Accuracy")
    ax1.legend(fontsize=8)


    # Add value labels on bars
    for bar, val in zip(bars1, accs):
        ax1.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 1,
                 f"{val:.0f}%", ha="center", va="bottom",
                 color="#333333", fontsize=7.5)

    # AUC bars
    bars2 = ax2.bar(x, aucs, color=ASSET_COLORS, width=0.6, zorder=2)
    ax2.axhline(0.5,         color="#d62728", linewidth=1,
                linestyle="--", label="Random (0.5)")
    ax2.axhline(overall_auc, color="#1f77b4", linewidth=1,
                linestyle="--", label=f"Overall ({overall_auc:.3f})")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax2.set_ylabel("ROC-AUC")
    ax2.set_ylim(0, 1.0)
    ax2.set_title("Per-Asset AUC")
    ax2.legend(fontsize=8)


    for bar, val in zip(bars2, aucs):
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.01,
                 f"{val:.3f}", ha="center", va="bottom",
                 color="#333333", fontsize=7.5)

    # Regime annotations under x-axis
    regimes_short = [r["regime"].replace(" ", "\n") for r in results]
    for ax in (ax1, ax2):
        ax.set_xticklabels(
            [f"{n}\n{r}" for n, r in zip(names, regimes_short)],
            rotation=0, ha="center", fontsize=6.5
        )

    fig.suptitle("Per-Asset Model Performance on Test Split", fontsize=13, y=1.02)
    fig.tight_layout()

    out_plot = out_dir / "per_asset_accuracy.png"
    fig.savefig(out_plot)
    plt.close(fig)
    print(f"Saved → {out_plot}")


if __name__ == "__main__":
    main()