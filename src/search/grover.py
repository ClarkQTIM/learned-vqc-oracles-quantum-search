"""
src/search/grover.py

Budgeted Grover threshold search (classical simulation).

Real Grover's algorithm works by preparing a uniform superposition over all N
candidates, applying k_G rounds of oracle + diffusion (amplitude amplification),
then measuring.  After k_G iterations with M marked items out of N, the
probability of measuring a marked item is:

    P(success | k_G, M, N) = sin²((2·k_G + 1) · arcsin(√(M/N)))

We simulate this outcome distribution classically:
  1. Score all N windows with the frozen VQC to determine M and which assets
     pass τ.  (Simulation overhead — not counted as oracle calls.)
  2. Compute P(success) from the formula above.
  3. Draw a Bernoulli sample:
       - success  → return a uniformly random passing asset
       - failure  → return a uniformly random failing asset
  4. Report oracle_calls = k_G  (what real quantum hardware would use).

Note on M/N ≈ 0.7 with τ=0.5:
  When most assets pass the threshold, Grover needs very few iterations —
  the initial superposition already has high overlap with marked states.
  The efficiency gain is more dramatic when τ is high and M is small.
  This is a finding worth reporting.

Run standalone to visualise P(success) vs k_G:
    python src/search/grover.py
"""

import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.model.vqc import VQC, N_QUBITS
from src.oracles.threshold_oracle import ThresholdOracle


# ---------------------------------------------------------------------------
# Core simulation
# ---------------------------------------------------------------------------

def grover_success_prob(k_G: int, M: int, N: int) -> float:
    """
    Theoretical Grover success probability after k_G iterations.

    Args:
        k_G : number of amplification iterations (search budget)
        M   : number of marked (passing) candidates
        N   : total number of candidates

    Returns:
        float in [0, 1]
    """
    if M == 0:
        return 0.0
    if M == N:
        return 1.0
    theta = np.arcsin(np.sqrt(M / N))
    return float(np.sin((2 * k_G + 1) * theta) ** 2)


def simulate_grover(
    scores:  np.ndarray,
    passed:  np.ndarray,
    k_G:     int,
    rng:     np.random.Generator,
) -> tuple[int, int, float]:
    """
    Simulate one Grover threshold search at a single timestep.

    Args:
        scores : (N,) float  — VQC scores for all N candidates
        passed : (N,) bool   — which candidates clear τ
        k_G    : int         — amplification budget (oracle calls)
        rng    : numpy Generator for reproducibility

    Returns:
        selected_idx  : int    — index of chosen asset (0..N-1)
        oracle_calls  : int    — always k_G
        p_success     : float  — theoretical success probability
    """
    N = len(scores)
    M = int(passed.sum())

    passing_indices = np.where(passed)[0]
    failing_indices = np.where(~passed)[0]

    # Edge cases
    if M == 0:
        # Nothing passes — fall back to highest-scoring asset
        return int(np.argmax(scores)), k_G, 0.0

    if M == N:
        # Everything passes — uniform sample (Grover has nothing to amplify)
        return int(rng.choice(N)), k_G, 1.0

    p_success = grover_success_prob(k_G, M, N)

    if rng.random() < p_success:
        selected = int(rng.choice(passing_indices))
    else:
        # Measurement lands on a failing state — pick randomly from those
        selected = int(rng.choice(failing_indices))

    return selected, k_G, p_success


# ---------------------------------------------------------------------------
# Wrapper class
# ---------------------------------------------------------------------------

class BudgetedGrover:
    """
    Stateful wrapper around simulate_grover for use in the portfolio sim.

    Maintains a random state and exposes a clean per-timestep interface.

    Parameters
    ----------
    oracle : ThresholdOracle
        Frozen VQC oracle.  Used to score all candidates (simulation step).
    k_G    : int
        Fixed amplification budget per decision.
    seed   : int
        RNG seed for reproducibility.
    """

    def __init__(self, oracle: ThresholdOracle, k_G: int = 1, seed: int = 0):
        self.oracle = oracle
        self.k_G    = k_G
        self.rng    = np.random.default_rng(seed)

    def select(self, windows: torch.Tensor) -> dict:
        """
        Select one asset from N candidates using budgeted Grover search.

        Args:
            windows : (N, 5) normalised price windows for current timestep

        Returns:
            dict with keys:
                selected_idx  : int    chosen asset index
                oracle_calls  : int    k_G
                p_success     : float  theoretical Grover success probability
                scores        : ndarray (N,) all VQC scores
                passed        : ndarray (N,) bool — which cleared τ
                M             : int    number of passing candidates
        """
        self.oracle.reset()
        passed, scores = self.oracle.query_all(windows)     # simulation step
        # Reset again — oracle calls for simulation don't count toward budget
        self.oracle.reset()

        selected_idx, oracle_calls, p_success = simulate_grover(
            scores, passed, self.k_G, self.rng
        )

        return {
            "selected_idx" : selected_idx,
            "oracle_calls" : oracle_calls,
            "p_success"    : p_success,
            "scores"       : scores,
            "passed"       : passed,
            "M"            : int(passed.sum()),
        }


# ---------------------------------------------------------------------------
# Standalone — plot P(success) vs k_G for several M values
# ---------------------------------------------------------------------------

def main():
    N      = 10
    k_vals = np.arange(0, 8)

    print("Grover success probability  P(success | k_G, M, N=10)")
    print(f"{'k_G':>5}  " + "  ".join(f"M={m:>2}" for m in range(1, N)))
    print("-" * 70)
    for k in k_vals:
        row = "  ".join(f"{grover_success_prob(k, m, N):>6.3f}" for m in range(1, N))
        print(f"{k:>5}  {row}")

    # Plot
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#0f1117")
    ax.tick_params(colors="#aaaaaa")
    ax.spines[:].set_color("#2a2a3a")

    cmap = plt.cm.plasma
    for m in range(1, N):
        probs = [grover_success_prob(k, m, N) for k in k_vals]
        color = cmap((m - 1) / (N - 1))
        ax.plot(k_vals, probs, marker="o", color=color,
                linewidth=1.8, markersize=5, label=f"M={m}")

    ax.axhline(0.5, color="#444455", linewidth=0.8, linestyle="--")
    ax.set_xlabel("k_G  (amplification budget)", color="#aaaaaa", fontsize=11)
    ax.set_ylabel("P(success)", color="#aaaaaa", fontsize=11)
    ax.set_title("Grover Success Probability vs Budget  (N=10)",
                 color="white", fontsize=13, fontweight="bold")
    ax.legend(facecolor="#1a1a2e", edgecolor="#2a2a3a",
              labelcolor="white", fontsize=8, ncol=3)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(k_vals)

    out = PROJECT_ROOT / "data" / "plots" / "grover_success_prob.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\nPlot saved → {out}")


if __name__ == "__main__":
    main()