"""
src/search/durr_hoyer.py

Budgeted Dürr–Høyer maximum-finding (classical simulation).

Three k_G modes for the inner Grover search:

  'fixed'  — always use k_G_inner (original behaviour, breaks at large M)
  'zero'   — always use k_G=0, i.e. just measure immediately P(success)=M/N
  'random' — draw k_G ~ Uniform{0,1,...,ceil(√N)} each round
             guaranteed E[P(success)] ≥ 1/4 for any M, without knowing M
             (Boyer et al. 1998 — the theoretically motivated prescription)

Oracle calls:
  fixed  : k_DH × k_G_inner
  zero   : k_DH × 1          (one measurement per round)
  random : k_DH × E[k_G]     where E[k_G] = ceil(√N)/2

Run standalone to compare the three modes:
    python src/search/durr_hoyer.py
"""

import sys
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.model.vqc import VQC, N_QUBITS
from src.oracles.score_oracle import ScoreOracle
from src.search.grover import grover_success_prob


def k_max(N: int) -> int:
    """Boyer et al. upper bound: ceil(sqrt(N))."""
    return math.ceil(math.sqrt(N))


# ---------------------------------------------------------------------------
# Core simulation
# ---------------------------------------------------------------------------

def simulate_durr_hoyer(
    scores:    np.ndarray,
    k_DH:      int,
    rng:       np.random.Generator,
    k_G_inner: int = 1,
    k_G_mode:  str = "fixed",
) -> tuple[int, int]:
    """
    Simulate one Dürr-Hoyer maximum-finding pass at a single timestep.

    Args:
        scores    : (N,) float
        k_DH      : int   improvement rounds
        rng       : numpy Generator
        k_G_inner : int   inner Grover budget (mode='fixed' only)
        k_G_mode  : str   'fixed' | 'zero' | 'random'

    Returns:
        selected_idx : int
        oracle_calls : int
    """
    N           = len(scores)
    K_MAX       = k_max(N)
    total_calls = 0

    current_idx   = int(rng.choice(N))
    current_score = scores[current_idx]

    for _ in range(k_DH):
        passed = scores > current_score
        M      = int(passed.sum())

        if k_G_mode == "zero":
            k_G = 0
        elif k_G_mode == "random":
            k_G = int(rng.integers(0, K_MAX + 1))
        else:
            k_G = k_G_inner

        # Always accumulate oracle calls — algorithm cannot know M=0
        # without spending search effort (black-box oracle faithfulness)
        total_calls += max(k_G, 1)

        if M == 0:
            # No improving candidate exists; p_success=0, keep current
            p_success = 0.0
        else:
            p_success = M / N if k_G == 0 else grover_success_prob(k_G, M, N)

        if rng.random() < p_success:
            current_idx   = int(rng.choice(np.where(passed)[0]))
            current_score = scores[current_idx]

    return current_idx, total_calls


# ---------------------------------------------------------------------------
# Wrapper class
# ---------------------------------------------------------------------------

class BudgetedDurrHoyer:
    """
    Stateful wrapper around simulate_durr_hoyer for the portfolio sim.

    Parameters
    ----------
    oracle    : ScoreOracle
    k_DH      : int    improvement rounds
    k_G_inner : int    inner Grover budget (mode='fixed' only)
    k_G_mode  : str    'fixed' | 'zero' | 'random'
    seed      : int
    """

    def __init__(self, oracle: ScoreOracle,
                 k_DH: int = 3, k_G_inner: int = 1,
                 k_G_mode: str = "fixed", seed: int = 0):
        self.oracle    = oracle
        self.k_DH      = k_DH
        self.k_G_inner = k_G_inner
        self.k_G_mode  = k_G_mode
        self.rng       = np.random.default_rng(seed)

    def select(self, windows: torch.Tensor) -> dict:
        self.oracle.reset()
        scores = self.oracle.score_all(windows)
        self.oracle.reset()

        selected_idx, oracle_calls = simulate_durr_hoyer(
            scores, self.k_DH, self.rng,
            k_G_inner=self.k_G_inner,
            k_G_mode=self.k_G_mode,
        )

        argmax_idx = int(np.argmax(scores))

        return {
            "selected_idx" : selected_idx,
            "oracle_calls" : oracle_calls,
            "scores"       : scores,
            "argmax_idx"   : argmax_idx,
            "is_argmax"    : selected_idx == argmax_idx,
            "k_G_mode"     : self.k_G_mode,
        }


# ---------------------------------------------------------------------------
# Standalone — compare three modes
# ---------------------------------------------------------------------------

def main():
    N        = 10
    k_DH_max = 10
    N_TRIALS = 2000
    rng      = np.random.default_rng(42)

    modes = [
        ("fixed",  1, "#e74c3c"),
        ("zero",   0, "#4a90d9"),
        ("random", 0, "#2ecc71"),
    ]

    print("Durr-Hoyer mode comparison")
    print(f"  N={N}  k_DH range=1..{k_DH_max}  trials={N_TRIALS}\n")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor("#0f1117")
    for ax in axes:
        ax.set_facecolor("#0f1117")
        ax.tick_params(colors="#aaaaaa")
        ax.spines[:].set_color("#2a2a3a")

    k_DH_range = np.arange(1, k_DH_max + 1)

    for mode, k_G_inner, color in modes:
        p_vals, c_vals = [], []
        print(f"  Mode: {mode}")
        print(f"  {'k_DH':>6}  {'P(argmax)':>10}  {'Mean calls':>12}")
        print(f"  {'-'*32}")

        for k_DH in k_DH_range:
            hits, calls = [], []
            for _ in range(N_TRIALS):
                s   = rng.random(N)
                sel, c = simulate_durr_hoyer(
                    s, k_DH, rng,
                    k_G_inner=k_G_inner,
                    k_G_mode=mode,
                )
                hits.append(sel == int(np.argmax(s)))
                calls.append(c)
            p  = np.mean(hits)
            mc = np.mean(calls)
            p_vals.append(p)
            c_vals.append(mc)
            print(f"  {k_DH:>6}  {p:>10.3f}  {mc:>12.1f}")
        print()

        axes[0].plot(k_DH_range, p_vals, color=color, lw=2,
                     marker="o", ms=5, label=f"DH_{mode}")
        axes[1].plot(c_vals, p_vals, color=color, lw=2,
                     marker="o", ms=5, label=f"DH_{mode}")

    for ax in axes:
        ax.axhline(1/N, color="#636e72", lw=1, ls="--", label="Random")
        ax.axhline(1.0, color="#f5a623", lw=1, ls="--", label="Argmax")
        ax.set_ylim(0, 1.05)
        ax.legend(facecolor="#1a1a2e", edgecolor="#2a2a3a",
                  labelcolor="white", fontsize=9)
        ax.yaxis.grid(True, color="#2a2a3a")

    axes[0].set_xlabel("k_DH (rounds)", color="#aaaaaa")
    axes[0].set_ylabel("P(selects argmax)", color="#aaaaaa")
    axes[0].set_title("Convergence vs Rounds",
                      color="white", fontweight="bold")
    axes[1].set_xlabel("Mean oracle calls", color="#aaaaaa")
    axes[1].set_ylabel("P(selects argmax)", color="#aaaaaa")
    axes[1].set_title("Quality vs Oracle Cost",
                      color="white", fontweight="bold")

    fig.suptitle(
        "Durr-Hoyer Mode Comparison  (fixed / zero / random k_G)",
        color="white", fontsize=13, fontweight="bold", y=1.02
    )
    fig.tight_layout()

    out = PROJECT_ROOT / "data" / "plots" / "durr_hoyer_modes.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Plot saved -> {out}")


if __name__ == "__main__":
    main()