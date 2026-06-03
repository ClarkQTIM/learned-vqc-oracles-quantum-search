"""
src/simulation/portfolio_sim.py

Runs all policies on the held-out test set.

Policies
--------
  Random              0 calls    floor
  Argmax             10 calls    ceiling
  Grover_kG1          1 call     τ*₁ calibrated for k_G=1
  Grover_kG2          2 calls    τ*₂ calibrated for k_G=2
  Grover_kG3          3 calls    τ*₃ calibrated for k_G=3
  DH_fixed_kG1    k_DH calls    fixed k_G=1 inner
  DH_fixed_kG2    k_DH calls    fixed k_G=2 inner
  DH_fixed_kG3    k_DH calls    fixed k_G=3 inner
  DH_zero         k_DH calls    k_G=0 each round
  DH_random      ~2*k_DH calls  Boyer et al.

Run from project root:
    python src/simulation/portfolio_sim.py
    python src/simulation/portfolio_sim.py \
        --csv data/real/assets_real.csv \
        --model results/real/training/best_model.pth \
        --cal results/real/calibration/calibration.json \
        --results_dir results/real
"""

import sys
import json
import argparse
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.model.vqc import VQC, N_QUBITS
from src.oracles.threshold_oracle import ThresholdOracle
from src.oracles.score_oracle import ScoreOracle
from src.utils.plot_style import apply_style
from src.policies.policies import (
    RandomPolicy, ArgmaxPolicy, GroverPolicy,
    DurrHoyerFixedPolicy, DurrHoyerZeroPolicy, DurrHoyerRandomPolicy,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WINDOW   = 10
N_ASSETS = 10
N_TRIALS = 50

# Colors per policy group
_C = {
    "random"    : "#7f7f7f",
    "argmax"    : "#e67e22",
    "grover1"   : "#2ca02c",
    "grover2"   : "#98df8a",
    "grover3"   : "#17becf",
    # DH fixed: rows = k_DH (1,2,3), cols = k_G_inner (1,2,3)
    "dhf_1_1"  : "#d62728",
    "dhf_1_2"  : "#e07070",
    "dhf_1_3"  : "#e8a0a0",
    "dhf_2_1"  : "#8b0000",
    "dhf_2_2"  : "#c04040",
    "dhf_2_3"  : "#e377c2",
    "dhf_3_1"  : "#6b0000",
    "dhf_3_2"  : "#a02060",
    "dhf_3_3"  : "#c060a0",
    "dhzero"   : "#1f77b4",
    "dhrandom" : "#9467bd",
}

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_test_data(csv_path: Path):
    df = pd.read_csv(csv_path)
    df = df[df["split"] == "test"].reset_index(drop=True)

    asset_prices = [df[f"asset_{i}"].values.astype(np.float32)
                    for i in range(N_ASSETS)]
    asset_labels = [df[f"label_{i}"].values.astype(np.int32)
                    for i in range(N_ASSETS)]

    windows_by_t, labels_by_t = [], []
    for t in range(WINDOW - 1, len(df)):
        w_list, l_list = [], []
        for a in range(N_ASSETS):
            pw        = asset_prices[a][t - (WINDOW - 1) : t + 1]
            returns   = np.diff(pw)
            last_sign = np.array([np.sign(returns[-1])], dtype=np.float32)
            w_list.append(np.concatenate([returns, last_sign]))
            l_list.append(int(asset_labels[a][t]))
        windows_by_t.append(
            torch.tensor(np.stack(w_list), dtype=torch.float32))
        labels_by_t.append(np.array(l_list, dtype=np.int32))

    return windows_by_t, labels_by_t

# ---------------------------------------------------------------------------
# Trial runner
# ---------------------------------------------------------------------------

def run_trial(policy, windows_by_t, labels_by_t):
    rewards, oracle_calls, selected = [], [], []
    for t_idx, windows in enumerate(windows_by_t):
        result = policy.select(windows)
        idx    = result["selected_idx"]
        reward = 1 if labels_by_t[t_idx][idx] == 1 else -1
        rewards.append(reward)
        oracle_calls.append(result["oracle_calls"])
        selected.append(idx)
    return rewards, oracle_calls, selected


def run_policy(policy_fn, windows_by_t, labels_by_t,
               n_trials, seed=0):
    T = len(windows_by_t)
    all_rewards      = np.zeros((n_trials, T), dtype=np.int32)
    all_oracle_calls = np.zeros((n_trials, T), dtype=np.int32)
    all_selected     = np.zeros((n_trials, T), dtype=np.int32)

    for trial in tqdm(range(n_trials), desc="    trials", leave=False):
        policy = policy_fn(seed + trial)
        r, c, s = run_trial(policy, windows_by_t, labels_by_t)
        all_rewards[trial]      = r
        all_oracle_calls[trial] = c
        all_selected[trial]     = s

    cum_gains = np.cumsum(all_rewards, axis=1)
    return {
        "rewards"          : all_rewards,
        "oracle_calls"     : all_oracle_calls,
        "cum_gains"        : cum_gains,
        "mean_cum_gain"    : cum_gains.mean(axis=0),
        "std_cum_gain"     : cum_gains.std(axis=0),
        "final_gain_mean"  : float(cum_gains[:, -1].mean()),
        "final_gain_std"   : float(cum_gains[:, -1].std()),
        "mean_reward"      : float(all_rewards.mean()),
        "mean_oracle_calls": float(all_oracle_calls.mean()),
        "accuracy"         : float((all_rewards == 1).mean() * 100),
    }

# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_all_trajectories(all_results, policy_meta, out_path):
    fig, ax = plt.subplots(figsize=(14, 6))
    T  = list(all_results.values())[0]["mean_cum_gain"].shape[0]
    ts = np.arange(T)

    for key, results in all_results.items():
        meta = policy_meta[key]
        ax.plot(ts, results["mean_cum_gain"],
                color=meta["color"], lw=meta.get("lw", 1.8),
                ls=meta.get("ls", "-"), label=meta["label"], zorder=3)
        ax.fill_between(ts,
                        results["mean_cum_gain"] - results["std_cum_gain"],
                        results["mean_cum_gain"] + results["std_cum_gain"],
                        color=meta["color"], alpha=0.07)

    ax.axhline(0, color="#aaaaaa", lw=0.8, ls="--")
    ax.set_xlabel("Timestep  (test set)", fontsize=11)
    ax.set_ylabel("Mean cumulative gain", fontsize=11)
    ax.set_title("All Policies — Cumulative Gain on Test Set", fontsize=13)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved -> {out_path}")


def plot_oracle_efficiency(all_results, policy_meta, out_path):
    fig, ax = plt.subplots(figsize=(9, 6))

    for key, results in all_results.items():
        meta = policy_meta[key]
        x    = results["mean_oracle_calls"]
        y    = results["final_gain_mean"]
        yerr = results["final_gain_std"]
        ax.errorbar(x, y, yerr=yerr, fmt="o",
                    color=meta["color"], markersize=9,
                    capsize=4, label=meta["label"], zorder=3)
        ax.annotate(meta["label"], (x, y),
                    textcoords="offset points",
                    xytext=(7, 3), color=meta["color"], fontsize=8)

    ax.axhline(0, color="#aaaaaa", lw=0.8, ls="--")
    ax.set_xlabel("Mean oracle calls per decision", fontsize=11)
    ax.set_ylabel("Final cumulative gain  (mean ± std)", fontsize=11)
    ax.set_title("Oracle Efficiency vs Decision Quality", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved -> {out_path}")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",         type=str,
                        default="data/assets.csv")
    parser.add_argument("--model",       type=str,
                        default="results/syn/training/best_model.pth")
    parser.add_argument("--cal",         type=str,
                        default="results/syn/calibration/calibration.json")
    parser.add_argument("--results_dir", type=str,
                        default="results/syn")
    args = parser.parse_args()

    csv_path     = PROJECT_ROOT / args.csv
    model_path   = PROJECT_ROOT / args.model
    cal_path     = PROJECT_ROOT / args.cal
    results_dir  = PROJECT_ROOT / args.results_dir
    combined_dir = results_dir / "combined"
    combined_dir.mkdir(parents=True, exist_ok=True)

    apply_style()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("Portfolio Simulation")
    print("=" * 60)
    print(f"  CSV        : {csv_path}")
    print(f"  Model      : {model_path}")
    print(f"  Cal        : {cal_path}")
    print(f"  Results    : {results_dir}")
    print(f"  N_TRIALS   : {N_TRIALS}")
    print(f"  Device     : {device}")

    # Load calibration
    with open(cal_path) as f:
        cal = json.load(f)

    # Support both old (tau_star) and new (tau_stars) calibration format
    if "tau_stars" in cal:
        tau_stars = {int(k): v for k, v in cal["tau_stars"].items()}
    else:
        tau_stars = {1: cal["tau_star"], 2: cal["tau_star"],
                     3: cal["tau_star"]}

    K_DH_STAR = min(cal["k_DH_star"], 10)

    print(f"\n  Calibration:")
    for k_G, tau in tau_stars.items():
        print(f"    τ*(k_G={k_G}) = {tau:.3f}")
    print(f"    k_DH*        = {K_DH_STAR}")

    # Load model
    model = VQC()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device).eval()
    print(f"\n  Model loaded  ({model.num_parameters()} parameters)")

    # Load test data
    print("\nLoading test data...")
    windows_by_t, labels_by_t = load_test_data(csv_path)
    print(f"  Test timesteps: {len(windows_by_t)}")

    # Policy meta — label, color, linestyle, linewidth
    policy_meta = {
        "random"        : {"label": "Random",              "color": _C["random"],   "ls": ":", "lw": 1.5},
        "argmax"        : {"label": "Argmax",               "color": _C["argmax"],   "ls": "-", "lw": 2.5},
        "grover_kG1"    : {"label": "Grover $k_G=1$",       "color": _C["grover1"],  "ls": "-", "lw": 2.0},
        "grover_kG2"    : {"label": "Grover $k_G=2$",       "color": _C["grover2"],  "ls": "-", "lw": 2.0},
        "grover_kG3"    : {"label": "Grover $k_G=3$",       "color": _C["grover3"],  "ls": "-", "lw": 2.0},
        "dh_f_1_1"      : {"label": "DH $k_{DH}=1,k_G=1$", "color": _C["dhf_1_1"], "ls": "--","lw": 1.5},
        "dh_f_1_2"      : {"label": "DH $k_{DH}=1,k_G=2$", "color": _C["dhf_1_2"], "ls": "--","lw": 1.5},
        "dh_f_1_3"      : {"label": "DH $k_{DH}=1,k_G=3$", "color": _C["dhf_1_3"], "ls": "--","lw": 1.5},
        "dh_f_2_1"      : {"label": "DH $k_{DH}=2,k_G=1$", "color": _C["dhf_2_1"], "ls": "--","lw": 1.5},
        "dh_f_2_2"      : {"label": "DH $k_{DH}=2,k_G=2$", "color": _C["dhf_2_2"], "ls": "--","lw": 1.5},
        "dh_f_2_3"      : {"label": "DH $k_{DH}=2,k_G=3$", "color": _C["dhf_2_3"], "ls": "--","lw": 1.5},
        "dh_f_3_1"      : {"label": "DH $k_{DH}=3,k_G=1$", "color": _C["dhf_3_1"], "ls": "--","lw": 1.5},
        "dh_f_3_2"      : {"label": "DH $k_{DH}=3,k_G=2$", "color": _C["dhf_3_2"], "ls": "--","lw": 1.5},
        "dh_f_3_3"      : {"label": "DH $k_{DH}=3,k_G=3$", "color": _C["dhf_3_3"], "ls": "--","lw": 1.5},
        "dh_zero_1"     : {"label": "DH zero $k_{DH}=1$",    "color": "#1f77b4",      "ls": "--","lw": 1.8},
        "dh_zero_2"     : {"label": "DH zero $k_{DH}=2$",    "color": "#5599cc",      "ls": "--","lw": 1.8},
        "dh_zero_3"     : {"label": "DH zero $k_{DH}=3$",    "color": "#88bbee",      "ls": "--","lw": 1.8},
        "dh_random_1"   : {"label": "DH random $k_{DH}=1$",  "color": "#7b2d8b",      "ls": "--","lw": 1.8},
        "dh_random_2"   : {"label": "DH random $k_{DH}=2$",  "color": "#9467bd",      "ls": "--","lw": 1.8},
        "dh_random_3"   : {"label": "DH random $k_{DH}=3$",  "color": "#c2a0d8",      "ls": "--","lw": 1.8},
    }

    # Policy factories
    policy_factories = {
        "random": lambda s:
            RandomPolicy(n_assets=N_ASSETS, seed=s),

        "argmax": lambda s:
            ArgmaxPolicy(ScoreOracle(model, device=device)),

        "grover_kG1": lambda s:
            GroverPolicy(ThresholdOracle(model, tau=tau_stars[1], device=device),
                         k_G=1, seed=s),
        "grover_kG2": lambda s:
            GroverPolicy(ThresholdOracle(model, tau=tau_stars[2], device=device),
                         k_G=2, seed=s),
        "grover_kG3": lambda s:
            GroverPolicy(ThresholdOracle(model, tau=tau_stars[3], device=device),
                         k_G=3, seed=s),
    }
    # Add all 9 DH fixed combinations: k_DH in {1,2,3} x k_G_inner in {1,2,3}
    for k_dh in [1, 2, 3]:
        for k_gi in [1, 2, 3]:
            key = f"dh_f_{k_dh}_{k_gi}"
            policy_factories[key] = (
                lambda s, kd=k_dh, kg=k_gi:
                    DurrHoyerFixedPolicy(ScoreOracle(model, device=device),
                                         k_DH=kd, k_G_inner=kg, seed=s)
            )
    for k_dh in [1, 2, 3]:
        policy_factories[f"dh_zero_{k_dh}"] = (
            lambda s, kd=k_dh: DurrHoyerZeroPolicy(
                ScoreOracle(model, device=device), k_DH=kd, seed=s))
        policy_factories[f"dh_random_{k_dh}"] = (
            lambda s, kd=k_dh: DurrHoyerRandomPolicy(
                ScoreOracle(model, device=device), k_DH=kd, seed=s))

    # Only run the new dh_zero/dh_random variants
    NEW_KEYS = [f"dh_zero_{k}" for k in [1,2,3]] +                [f"dh_random_{k}" for k in [1,2,3]]
    policy_factories = {k: v for k, v in policy_factories.items()
                        if k in NEW_KEYS}

    # Load existing summary to merge into
    existing_summary_path = combined_dir / "summary.json"
    if existing_summary_path.exists():
        with open(existing_summary_path) as f:
            existing_summary = json.load(f)
    else:
        existing_summary = {}

    all_results = {}
    summary     = dict(existing_summary)   # start with existing

    for key, factory in policy_factories.items():
        meta = policy_meta[key]
        print(f"\n  Running {meta['label']}...")

        out_dir = results_dir / key
        out_dir.mkdir(parents=True, exist_ok=True)

        results = run_policy(factory, windows_by_t, labels_by_t,
                              n_trials=N_TRIALS, seed=42)
        all_results[key] = results

        # Save trajectory CSV
        T = results["mean_cum_gain"].shape[0]
        pd.DataFrame({
            "timestep"        : np.arange(T),
            "mean_cum_gain"   : results["mean_cum_gain"],
            "std_cum_gain"    : results["std_cum_gain"],
            "mean_reward"     : results["rewards"].mean(axis=0),
            "mean_oracle_calls": results["oracle_calls"].mean(axis=0),
        }).to_csv(out_dir / "trajectory.csv", index=False)

        print(f"    Final gain : {results['final_gain_mean']:+.1f} "
              f"± {results['final_gain_std']:.1f}")
        print(f"    Accuracy   : {results['accuracy']:.1f}%")
        print(f"    Oracle/step: {results['mean_oracle_calls']:.2f}")

        summary[key] = {
            "label"            : meta["label"],
            "final_gain_mean"  : round(results["final_gain_mean"], 2),
            "final_gain_std"   : round(results["final_gain_std"], 2),
            "accuracy"         : round(results["accuracy"], 2),
            "mean_oracle_calls": round(results["mean_oracle_calls"], 3),
            "mean_reward"      : round(results["mean_reward"], 4),
        }

    # Combined plots
    print("\nGenerating combined plots...")
    plot_all_trajectories(all_results, policy_meta,
                          combined_dir / "all_trajectories.png")
    plot_oracle_efficiency(all_results, policy_meta,
                           combined_dir / "oracle_efficiency.png")

    # Summary
    print(f"\n{'='*65}")
    print("RESULTS SUMMARY")
    print(f"{'='*65}")
    hdr = (f"{'Policy':<18} {'Final gain':>12} {'Accuracy':>10} "
           f"{'Oracle/step':>13}")
    print(hdr)
    print("-" * len(hdr))
    for key, s in summary.items():
        print(f"{s['label']:<18} "
              f"{s['final_gain_mean']:>+8.1f} ± {s['final_gain_std']:<4.1f} "
              f"{s['accuracy']:>9.1f}% "
              f"{s['mean_oracle_calls']:>13.2f}")

    with open(combined_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Saved → {combined_dir / 'summary.json'}")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    main()