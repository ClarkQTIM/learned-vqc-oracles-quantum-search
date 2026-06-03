"""
src/calibration/budget_sweep.py

Calibrates τ* for k_G=1,2,3, plus k_DH* on the val set.

Speed design: VQC called exactly ONCE upfront. All sweeps are pure numpy.

For each k_G in {1, 2, 3}, finds the τ* that maximises val cumulative gain.
This gives three (τ*, k_G) operating points for comparison in portfolio_sim.

Outputs
-------
results/calibration/
    val_scores.npy
    tau_sweep_kG{1,2,3}.csv
    k_dh_sweep.csv
    sweep_plots.png
    calibration.json   τ*_1, τ*_2, τ*_3, k_DH*

Run from project root:
    python src/calibration/budget_sweep.py
    python src/calibration/budget_sweep.py --csv data/real/assets_real.csv \
        --model results/real/training/best_model.pth \
        --save_dir results/real/calibration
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
from src.search.grover import grover_success_prob
from src.utils.plot_style import apply_style

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WINDOW    = 10
N_ASSETS  = 10
N_TRIALS  = 10
K_G_LIST  = [1, 2, 3]   # sweep τ for each of these k_G values

TAU_VALUES  = np.round(np.linspace(0.30, 0.95, 26), 3)
K_DH_VALUES = list(range(1, 4))   # k_DH * k_G_inner must stay < N=10

# ---------------------------------------------------------------------------
# Load val data and score once
# ---------------------------------------------------------------------------

def load_and_score_val(csv_path, model, device):
    df = pd.read_csv(csv_path)
    df = df[df["split"] == "val"].reset_index(drop=True)

    asset_prices = [df[f"asset_{i}"].values.astype(np.float32)
                    for i in range(N_ASSETS)]
    asset_labels = [df[f"label_{i}"].values.astype(np.int32)
                    for i in range(N_ASSETS)]

    n_rows     = len(df)
    timesteps  = list(range(WINDOW - 1, n_rows))
    T          = len(timesteps)
    all_windows  = []
    labels_matrix = np.zeros((T, N_ASSETS), dtype=np.int32)

    for t_idx, t in enumerate(timesteps):
        t_windows = []
        for a in range(N_ASSETS):
            pw        = asset_prices[a][t - (WINDOW - 1) : t + 1]
            returns   = np.diff(pw)
            last_sign = np.array([np.sign(returns[-1])], dtype=np.float32)
            t_windows.append(np.concatenate([returns, last_sign]))
            labels_matrix[t_idx, a] = asset_labels[a][t]
        all_windows.append(t_windows)

    print(f"  Scoring {T} x {N_ASSETS} = {T * N_ASSETS} windows...")
    scores_matrix = np.zeros((T, N_ASSETS), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for t_idx, t_windows in enumerate(
                tqdm(all_windows, desc="  Scoring val")):
            batch = torch.tensor(np.stack(t_windows),
                                  dtype=torch.float32).to(device)
            scores_matrix[t_idx] = model(batch).cpu().numpy()

    return scores_matrix, labels_matrix

# ---------------------------------------------------------------------------
# Simulation helpers
# ---------------------------------------------------------------------------

def step_reward(idx, labels_row):
    return 1 if labels_row[idx] == 1 else -1


def sim_grover(scores_row, tau, k_G, rng):
    N      = len(scores_row)
    passed = scores_row >= tau
    M      = int(passed.sum())
    if M == 0:
        return int(rng.choice(N)), 0.0
    if M == N:
        return int(rng.choice(N)), 1.0
    p     = grover_success_prob(k_G, M, N)
    p_idx = np.where(passed)[0]
    f_idx = np.where(~passed)[0]
    return (int(rng.choice(p_idx)) if rng.random() < p
            else int(rng.choice(f_idx))), p


def sim_dh(scores_row, k_DH, k_G_inner, rng):
    N   = len(scores_row)
    cur = int(rng.choice(N))
    for _ in range(k_DH):
        passed = scores_row > scores_row[cur]
        M      = int(passed.sum())
        # No early stopping — always run full k_DH budget
        # (black-box oracle faithfulness: cannot know M=0 for free)
        if M == 0:
            p = 0.0
        else:
            p = grover_success_prob(k_G_inner, M, N)
        if rng.random() < p:
            cur = int(rng.choice(np.where(passed)[0]))
    return cur


def run_trials(scores_matrix, labels_matrix, policy_fn, n_trials, seed):
    T = scores_matrix.shape[0]
    gains = []
    for trial in range(n_trials):
        rng = np.random.default_rng(seed + trial)
        G   = sum(step_reward(policy_fn(scores_matrix[t], rng),
                               labels_matrix[t])
                  for t in range(T))
        gains.append(G)
    return float(np.mean(gains)), float(np.std(gains))

# ---------------------------------------------------------------------------
# Sweeps
# ---------------------------------------------------------------------------

def sweep_tau(scores_matrix, labels_matrix, k_G, seed=42):
    print(f"\n── τ sweep  (k_G={k_G}) ──────────────────────────────────")
    rows = []
    for tau in tqdm(TAU_VALUES, desc=f"  τ (k_G={k_G})"):
        def policy(s, rng, tau=tau):
            idx, _ = sim_grover(s, tau, k_G, rng)
            return idx
        mean_g, std_g = run_trials(scores_matrix, labels_matrix,
                                    policy, N_TRIALS, seed)
        mean_M = float((scores_matrix >= tau).sum(axis=1).mean())
        rows.append({"tau": float(tau), "gain": mean_g,
                     "gain_std": std_g, "mean_M": mean_M})
        tqdm.write(f"  τ={tau:.3f}  gain={mean_g:+.1f}±{std_g:.1f}"
                   f"  M={mean_M:.1f}")
    return pd.DataFrame(rows)


def sweep_k_dh(scores_matrix, labels_matrix, k_G_inner=1, seed=42):
    T = scores_matrix.shape[0]
    argmax_G = sum(step_reward(int(np.argmax(scores_matrix[t])),
                                labels_matrix[t]) for t in range(T))
    print(f"\n── k_DH sweep  (k_G_inner={k_G_inner}) ─────────────────────")
    print(f"  Argmax baseline: {argmax_G:+d}")
    rows = []
    for k_DH in tqdm(K_DH_VALUES, desc="  k_DH"):
        am_list = []
        def policy(s, rng, k_DH=k_DH):
            idx = sim_dh(s, k_DH, k_G_inner, rng)
            am_list.append(idx == int(np.argmax(s)))
            return idx
        mean_g, std_g = run_trials(scores_matrix, labels_matrix,
                                    policy, N_TRIALS, seed)
        rows.append({"k_DH": k_DH, "gain": mean_g, "gain_std": std_g,
                     "oracle_calls": k_DH * k_G_inner,
                     "p_argmax": float(np.mean(am_list)),
                     "argmax_gain": float(argmax_G)})
        tqdm.write(f"  k_DH={k_DH:>2}  gain={mean_g:+.1f}  "
                   f"p_argmax={np.mean(am_list):.3f}")
    return pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_sweeps(tau_dfs, tau_stars, df_dh, k_DH_star, out_path):
    apply_style()
    n_kg   = len(K_G_LIST)
    fig, axes = plt.subplots(1, n_kg + 1, figsize=(5 * (n_kg + 1), 5))

    colors = {1: "#2ca02c", 2: "#1f77b4", 3: "#9467bd"}

    for i, k_G in enumerate(K_G_LIST):
        ax  = axes[i]
        df  = tau_dfs[k_G]
        tau = tau_stars[k_G]
        c   = colors[k_G]

        ax.plot(df["tau"], df["gain"],
                color=c, lw=2, marker="o", ms=4, zorder=2)
        ax.fill_between(df["tau"],
                        df["gain"] - df["gain_std"],
                        df["gain"] + df["gain_std"],
                        color=c, alpha=0.15)
        ax.axvline(tau, color="#ff7f0e", lw=1.5, ls="--",
                   label=f"τ* = {tau:.3f}")
        ax.axvline(0.5, color="#999999", lw=1, ls=":", label="τ = 0.5")
        ax.set_xlabel("τ")
        ax.set_ylabel("Mean cumulative gain")
        ax.set_title(f"τ Sweep  (k_G={k_G})")
        ax.legend(fontsize=9)

    # k_DH sweep
    ax = axes[-1]
    ax.plot(df_dh["k_DH"], df_dh["gain"],
            color="#9467bd", lw=2, marker="o", ms=5, label="DH fixed")
    ax.fill_between(df_dh["k_DH"],
                    df_dh["gain"] - df_dh["gain_std"],
                    df_dh["gain"] + df_dh["gain_std"],
                    color="#9467bd", alpha=0.15)
    ax.axhline(df_dh["argmax_gain"].iloc[0],
               color="#d62728", lw=1.5, ls="--",
               label=f"Argmax ({df_dh['argmax_gain'].iloc[0]:+.0f})")
    ax.axvline(k_DH_star, color="#ff7f0e", lw=1.5, ls="--",
               label=f"k_DH* = {k_DH_star}")
    ax.set_xlabel("k_DH")
    ax.set_ylabel("Mean cumulative gain")
    ax.set_title("k_DH Sweep  (Dürr–Høyer, k_G=1)")
    ax.legend(fontsize=9)
    ax.set_xticks(df_dh["k_DH"])

    fig.suptitle("Val-Set Calibration Sweeps", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Plot saved → {out_path}")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",      type=str,
                        default="data/assets.csv")
    parser.add_argument("--model",    type=str,
                        default="results/syn/training/best_model.pth")
    parser.add_argument("--save_dir", type=str,
                        default="results/syn/calibration")
    args = parser.parse_args()

    csv_path   = PROJECT_ROOT / args.csv
    model_path = PROJECT_ROOT / args.model
    out_dir    = PROJECT_ROOT / args.save_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("Budget Sweep — Val Set Calibration")
    print("=" * 60)
    print(f"  CSV      : {csv_path}")
    print(f"  Model    : {model_path}")
    print(f"  Save dir : {out_dir}")
    print(f"  k_G list : {K_G_LIST}")
    print(f"  N_TRIALS : {N_TRIALS}")

    model = VQC()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device).eval()
    print(f"\n  Loaded model  ({model.num_parameters()} parameters)")

    print("\nPre-computing val scores...")
    scores_matrix, labels_matrix = load_and_score_val(csv_path, model, device)
    T, N = scores_matrix.shape
    print(f"  Shape  : {scores_matrix.shape}")
    print(f"  Range  : [{scores_matrix.min():.4f}, {scores_matrix.max():.4f}]")
    print(f"  Mean   : {scores_matrix.mean():.4f} ± {scores_matrix.std():.4f}")
    np.save(out_dir / "val_scores.npy",  scores_matrix)
    np.save(out_dir / "val_labels.npy",  labels_matrix)
    print("\nAll sweeps are pure numpy — no further VQC calls.\n")

    # τ sweep for each k_G
    tau_dfs   = {}
    tau_stars = {}
    for k_G in K_G_LIST:
        df = sweep_tau(scores_matrix, labels_matrix, k_G=k_G)
        tau_star = float(df.loc[df["gain"].idxmax(), "tau"])
        mean_M   = float(df.loc[df["gain"].idxmax(), "mean_M"])
        tau_dfs[k_G]   = df
        tau_stars[k_G] = tau_star
        df.to_csv(out_dir / f"tau_sweep_kG{k_G}.csv", index=False)
        print(f"\n  k_G={k_G}: τ* = {tau_star:.3f}  mean_M = {mean_M:.1f}")

    # k_DH sweep using k_G=1 inner budget
    df_dh     = sweep_k_dh(scores_matrix, labels_matrix, k_G_inner=1)
    k_DH_star = int(df_dh.loc[df_dh["gain"].idxmax(), "k_DH"])
    df_dh.to_csv(out_dir / "k_dh_sweep.csv", index=False)

    plot_sweeps(tau_dfs, tau_stars, df_dh, k_DH_star,
                out_dir / "sweep_plots.png")

    calibration = {
        "tau_stars"  : {str(k): tau_stars[k] for k in K_G_LIST},
        "tau_star"   : tau_stars[1],   # default for backward compat
        "k_G_star"   : 1,
        "k_DH_star"  : k_DH_star,
        "k_G_inner"  : 1,
        "notes": {
            "argmax_gain" : float(df_dh["argmax_gain"].iloc[0]),
            "T_val"       : int(T),
            "N_assets"    : int(N),
            "N_trials"    : N_TRIALS,
            "tau_mean_M"  : {str(k): float(
                tau_dfs[k].loc[tau_dfs[k]["gain"].idxmax(), "mean_M"])
                for k in K_G_LIST},
        }
    }
    with open(out_dir / "calibration.json", "w") as f:
        json.dump(calibration, f, indent=2)

    print(f"\n{'='*60}")
    for k_G in K_G_LIST:
        print(f"  τ*(k_G={k_G}) = {tau_stars[k_G]:.3f}")
    print(f"  k_DH*       = {k_DH_star}")
    print(f"  Saved  → {out_dir / 'calibration.json'}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()