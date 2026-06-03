"""
src/calibration/grover_analysis.py

Theoretical vs empirical validation of Grover search on real val scores.

Answers the question: "do we understand WHY our (τ*, k_G*) parameters work?"

Three analyses:
  1. (τ, k_G) grid — theoretical P(success) vs empirical P(success)
     Shows where over-rotation kicks in and where the sweet spot is.

  2. M distribution at τ* — what M actually looks like across val timesteps.
     Confirms τ* is achieving the M≈2-3 regime k_G=1 needs.

  3. P(success) vs M curve — theoretical sin² curve overlaid with
     empirical points from the val score matrix.
     Directly validates the simulation against theory.

Outputs
-------
results/calibration/
    grover_analysis.txt       full printed output
    grover_analysis.png       3-panel figure

Run from project root:
    python src/calibration/grover_analysis.py
"""

import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.search.grover import grover_success_prob

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

N          = 10
N_TRIALS   = 500    # Monte Carlo reps for empirical P(success)

TAU_GRID   = np.round(np.arange(0.30, 0.96, 0.05), 2)
K_G_GRID   = [0, 1, 2, 3, 4]

# ---------------------------------------------------------------------------
# Tee
# ---------------------------------------------------------------------------

class Tee:
    def __init__(self, path):
        self.file   = open(path, "w")
        self.stdout = sys.stdout
    def write(self, msg):
        self.stdout.write(msg)
        self.file.write(msg)
    def flush(self):
        self.stdout.flush()
        self.file.flush()
    def __enter__(self):
        sys.stdout = self
        return self
    def __exit__(self, *args):
        sys.stdout = self.stdout
        self.file.close()

# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

def load(cal_dir):
    sp = cal_dir / "val_scores.npy"
    lp = cal_dir / "val_labels.npy"
    if not sp.exists():
        print("ERROR: val_scores.npy not found. Run budget_sweep.py first.")
        sys.exit(1)
    return np.load(sp), np.load(lp)


def load_calibration(cal_dir):
    p = cal_dir / "calibration.json"
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return {"tau_star": 0.69, "k_G_star": 1}

# ---------------------------------------------------------------------------
# Empirical P(success) for a given (τ, k_G) over all val timesteps
# ---------------------------------------------------------------------------

def empirical_p_success(scores_matrix, tau, k_G, n_trials=N_TRIALS, seed=42):
    """
    For each trial, run Grover at every timestep and record whether the
    selected asset was in the passing set.  Average over trials.
    """
    T = scores_matrix.shape[0]
    successes = []

    for trial in range(n_trials):
        rng   = np.random.default_rng(seed + trial)
        trial_successes = []

        for t in range(T):
            s      = scores_matrix[t]
            passed = s >= tau
            M      = int(passed.sum())

            if M == 0 or M == N:
                # Edge cases — skip from P(success) calculation
                continue

            p     = grover_success_prob(k_G, M, N)
            p_idx = np.where(passed)[0]
            f_idx = np.where(~passed)[0]
            sel   = (int(rng.choice(p_idx)) if rng.random() < p
                     else int(rng.choice(f_idx)))
            trial_successes.append(bool(passed[sel]))

        if trial_successes:
            successes.append(np.mean(trial_successes))

    return float(np.mean(successes)) if successes else float("nan")


def mean_M_at_tau(scores_matrix, tau):
    """Mean number of passing assets across all val timesteps."""
    return float((scores_matrix >= tau).sum(axis=1).mean())


def M_distribution(scores_matrix, tau):
    """Return array of M values (one per timestep)."""
    return (scores_matrix >= tau).sum(axis=1)

# ---------------------------------------------------------------------------
# Analysis 1 — (τ, k_G) grid
# ---------------------------------------------------------------------------

def analysis_grid(scores_matrix, cal):
    tau_star = cal["tau_star"]
    k_G_star = cal["k_G_star"]

    print("=" * 72)
    print("ANALYSIS 1 — (τ, k_G) GRID")
    print("Theoretical vs empirical P(success), mean M per τ")
    print("=" * 72)

    # Header
    header = f"{'τ':>6}  {'mean_M':>7}  " + "".join(
        f"  k_G={k}  {'theory':>7} {'empir':>7}" for k in K_G_GRID
    )
    print(header)
    print("-" * len(header))

    grid_results = []

    for tau in TAU_GRID:
        mean_M = mean_M_at_tau(scores_matrix, tau)
        row    = {"tau": float(tau), "mean_M": mean_M, "k_G_results": {}}

        line = f"{tau:>6.2f}  {mean_M:>7.2f}"

        for k_G in K_G_GRID:
            # Theoretical P(success) — use mean M as representative
            M_int    = int(round(mean_M))
            M_clamped = max(1, min(M_int, N - 1))
            p_theory  = grover_success_prob(k_G, M_clamped, N)

            # Empirical
            p_emp = empirical_p_success(scores_matrix, tau, k_G)

            row["k_G_results"][k_G] = {
                "p_theory": p_theory, "p_empirical": p_emp
            }
            line += f"  k_G={k_G}  {p_theory:>7.4f} {p_emp:>7.4f}"

        grid_results.append(row)

        # Mark calibrated point
        marker = "  ← τ*, k_G*" if (
            abs(tau - tau_star) < 0.03 and k_G_star in K_G_GRID
        ) else ""
        print(line + marker)

    return grid_results


# ---------------------------------------------------------------------------
# Analysis 2 — M distribution at τ*
# ---------------------------------------------------------------------------

def analysis_M_distribution(scores_matrix, cal):
    tau_star = cal["tau_star"]
    k_G_star = cal["k_G_star"]

    M_vals = M_distribution(scores_matrix, tau_star)
    T      = len(M_vals)

    print(f"\n{'='*72}")
    print(f"ANALYSIS 2 — M DISTRIBUTION AT τ*={tau_star:.3f}")
    print(f"{'='*72}")
    print(f"  Timesteps : {T}")
    print(f"  Min M     : {M_vals.min()}")
    print(f"  Max M     : {M_vals.max()}")
    print(f"  Mean M    : {M_vals.mean():.2f}")
    print(f"  Std M     : {M_vals.std():.2f}")
    print(f"\n  Optimal M for k_G=1: 2–3  (M/N ≈ 0.25)")
    print(f"  Optimal M for k_G=2: 1–2  (M/N ≈ 0.10)")

    print(f"\n  M frequency table:")
    print(f"  {'M':>4}  {'Count':>6}  {'Fraction':>9}  "
          f"{'P(success|k_G=1)':>18}  {'P(success|k_G=2)':>18}")
    print(f"  {'-'*62}")

    for m in range(0, N + 1):
        count = int((M_vals == m).sum())
        if count == 0:
            continue
        frac = count / T
        p1   = grover_success_prob(1, m, N) if 0 < m < N else (0.0 if m==0 else 1.0)
        p2   = grover_success_prob(2, m, N) if 0 < m < N else (0.0 if m==0 else 1.0)
        flag = "  ← sweet spot" if 2 <= m <= 3 else ""
        print(f"  {m:>4}  {count:>6}  {frac:>9.3f}  "
              f"{p1:>18.4f}  {p2:>18.4f}{flag}")

    return M_vals


# ---------------------------------------------------------------------------
# Analysis 3 — P(success) vs M curve
# ---------------------------------------------------------------------------

def analysis_p_vs_M(scores_matrix):
    print(f"\n{'='*72}")
    print("ANALYSIS 3 — P(success) vs M  (theory vs empirical per M value)")
    print(f"{'='*72}")
    print(f"  {'M':>4}  {'k_G':>5}  "
          f"{'P_theory':>10}  {'P_empirical':>12}  {'Δ':>8}  {'status'}")
    print(f"  {'-'*56}")

    results = []
    for k_G in [1, 2]:
        for m in range(1, N):
            p_theory = grover_success_prob(k_G, m, N)

            # Find τ values that produce mean_M ≈ m on val data
            # Use percentile-based τ to get exactly m passing assets
            # at as many timesteps as possible
            p_emp_list = []
            for t in range(scores_matrix.shape[0]):
                row    = scores_matrix[t]
                sorted_desc = np.sort(row)[::-1]
                if m <= len(sorted_desc):
                    # Set τ just below the m-th highest score
                    tau_t = sorted_desc[m - 1] - 1e-6
                    passed = (row >= tau_t).sum()
                    if passed == m:
                        p_emp_list.append(None)   # placeholder, filled below

            # Empirical: for each timestep, sort scores, use exact top-m
            successes = []
            rng = np.random.default_rng(42)
            for _ in range(N_TRIALS):
                for t in range(scores_matrix.shape[0]):
                    row        = scores_matrix[t]
                    top_m_idx  = np.argsort(row)[::-1][:m]
                    # Grover with these m as "passing"
                    p          = grover_success_prob(k_G, m, N)
                    if rng.random() < p:
                        sel = int(rng.choice(top_m_idx))
                        successes.append(1)
                    else:
                        remaining = [i for i in range(N) if i not in top_m_idx]
                        sel = int(rng.choice(remaining)) if remaining else int(rng.choice(N))
                        successes.append(0)

            p_emp = float(np.mean(successes))
            delta = p_emp - p_theory
            status = ("✓ match" if abs(delta) < 0.05
                      else "⚠ mismatch" if abs(delta) < 0.15
                      else "✗ large diff")

            print(f"  {m:>4}  {k_G:>5}  "
                  f"{p_theory:>10.4f}  {p_emp:>12.4f}  "
                  f"{delta:>+8.4f}  {status}")
            results.append({"M": m, "k_G": k_G,
                            "p_theory": p_theory, "p_empirical": p_emp})
        print()

    return results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot(grid_results, M_vals, p_vs_M_results, tau_star, k_G_star, out_path, scores_matrix=None):
    from src.utils.plot_style import apply_style
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    colors_kG = {0: "#636e72", 1: "#2ecc71", 2: "#4a90d9",
                 3: "#e67e22", 4: "#e74c3c"}

    # ── Panel 1: P(success) vs τ for each k_G ────────────────────
    ax = axes[0]
    taus = [r["tau"] for r in grid_results]
    for k_G in K_G_GRID:
        p_emp    = [r["k_G_results"][k_G]["p_empirical"] for r in grid_results]
        p_theory = [r["k_G_results"][k_G]["p_theory"]   for r in grid_results]
        c = colors_kG[k_G]
        ax.plot(taus, p_emp, color=c, lw=2, marker="o", ms=4,
                label=f"k_G={k_G} (emp)")
        ax.plot(taus, p_theory, color=c, lw=1, ls="--", alpha=0.5)

    ax.axvline(tau_star, color="#ff7f0e", lw=1.5, ls="--",
               label=f"τ*={tau_star:.3f}")
    ax.set_xlabel("τ", fontsize=10)
    ax.set_ylabel("P(success)", fontsize=10)
    ax.set_title("P(success) vs τ\n(solid=empirical, dashed=theory)",
                 fontsize=10)
    ax.legend(fontsize=7, ncol=2)
    ax.set_ylim(0, 1.05)
    

    # ── Panel 2: Theory vs empirical P(success) vs M ─────────────
    ax = axes[1]
    M_range = np.linspace(0.01, N - 0.01, 200)

    for k_G in [1, 2]:
        c = colors_kG[k_G]
        # Theory curve
        p_curve = [grover_success_prob(k_G, int(round(m)), N)
                   for m in M_range]
        ax.plot(M_range, p_curve, color=c, lw=2, alpha=0.6,
                label=f"k_G={k_G} theory")

        # Empirical points
        emp_data = [r for r in p_vs_M_results if r["k_G"] == k_G]
        ax.scatter([r["M"] for r in emp_data],
                   [r["p_empirical"] for r in emp_data],
                   color=c, s=50, zorder=3,
                   label=f"k_G={k_G} empirical")

    ax.axvspan(1.5, 3.5, color="#2ca02c", alpha=0.08,
               label="Sweet spot")
    if scores_matrix is not None:
        mean_M = mean_M_at_tau(scores_matrix, tau_star)
        ax.axvline(int(round(mean_M)), color="#ff7f0e", lw=1.5,
                   ls="--", label=f"mean M at τ* ({mean_M:.1f})")
    ax.set_xlabel("M  (marked items)", fontsize=10)
    ax.set_ylabel("P(success)", fontsize=10)
    ax.set_title("P(success) vs M\n(theory curve vs empirical points)",
                 fontsize=10)
    ax.legend(fontsize=7, ncol=2)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(range(N + 1))
    

    fig.suptitle("Grover Analysis — Theoretical vs Empirical Validation",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"\n  Plot saved → {out_path}")


# ---------------------------------------------------------------------------
# Combined M-distribution + P(success) plot across k_G values
# ---------------------------------------------------------------------------
def plot_combined_M_distribution(scores, cal, out_path):
    """M distribution at τ*(k_G) for k_G = 1, 2, 3 — single panel."""
    from src.utils.plot_style import apply_style
    apply_style()

    K_G_LIST = [1, 2, 3]
    colors   = {1: "#2ca02c", 2: "#1f77b4", 3: "#9467bd"}

    N = scores.shape[1]
    def M_optimal(k):
        theta = np.pi / (2 * (2*k + 1))
        return N * np.sin(theta)**2

    if "tau_stars" in cal:
        tau_stars = {int(k): v for k, v in cal["tau_stars"].items()}
    else:
        tau_stars = {k: cal["tau_star"] for k in K_G_LIST}

    fig, ax = plt.subplots(1, 1, figsize=(8, 4))

    x      = np.arange(N + 1)
    width  = 0.25
    offset = {1: -width, 2: 0, 3: width}

    for k_G in K_G_LIST:
        tau    = tau_stars[k_G]
        M_vals = (scores >= tau).sum(axis=1)
        counts = np.bincount(M_vals, minlength=N + 1)
        ax.bar(x + offset[k_G], counts, width=width,
               color=colors[k_G], alpha=0.85,
               label=rf"$k_G={k_G}$  ($\tau^*={tau:.3f}$)",
               zorder=2)

    for k_G in K_G_LIST:
        M_opt = M_optimal(k_G)
        ax.axvspan(max(0, M_opt - 1) - 0.4, M_opt + 1 + 0.4,
                   color=colors[k_G], alpha=0.18,
                   label=rf"Optimal $M$ ($k_G={k_G}$): $\approx{M_opt:.1f}$")

    ax.set_xlabel(r"$M$  (assets passing $\tau^*$)")
    ax.set_ylabel("Timestep count")
    ax.legend(fontsize=8, ncol=2)
    ax.set_xticks(range(N + 1))

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Combined M-distribution plot -> {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cal_dir", type=str,
                        default="results/syn/calibration")
    args = parser.parse_args()

    cal_dir = PROJECT_ROOT / args.cal_dir
    scores, labels = load(cal_dir)
    cal            = load_calibration(cal_dir)

    if "tau_stars" in cal:
        tau_stars = {int(k): v for k, v in cal["tau_stars"].items()}
        print(f"Multi-k_G calibration detected:")
        for k, tau in tau_stars.items():
            print(f"  τ*(k_G={k}) = {tau:.3f}")
    else:
        tau_star = cal["tau_star"]
        k_G_star = cal["k_G_star"]
        print(f"Calibrated params: τ*={tau_star:.3f}  k_G*={k_G_star}")

    print(f"Val scores: {scores.shape}\n")

    # Analysis 1 — (τ, k_G) grid
    grid_results = analysis_grid(scores, cal)

    # Analysis 2 — M distribution (use tau_star or tau_stars[1])
    M_vals = analysis_M_distribution(scores, cal)

    # Analysis 3 — P(success) vs M
    p_vs_M = analysis_p_vs_M(scores)

    # Standard three-panel plot
    plot(grid_results, M_vals, p_vs_M,
         cal["tau_star"], cal["k_G_star"],
         cal_dir / "grover_analysis.png",
         scores_matrix=scores)

    # Combined M-distribution plot (new)
    plot_combined_M_distribution(scores, cal,
        cal_dir / "grover_combined_M.png")


if __name__ == "__main__":
    out_path = Path(
        str(PROJECT_ROOT / "results" / "syn" / "calibration"
            / "grover_analysis.txt")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Tee(str(out_path)):
        main()
    print(f"\nSaved → {out_path}")