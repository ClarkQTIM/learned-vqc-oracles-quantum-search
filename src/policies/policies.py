"""
src/policies/policies.py

All six decision policies in one place.

Each policy exposes a single method:
    select(windows: Tensor) -> dict
        windows : (N, 10) normalised feature windows for current timestep
        returns : dict always containing at minimum
                    selected_idx  : int   chosen asset (0..N-1)
                    oracle_calls  : int   oracle queries used this decision

Policy              Oracle calls / step   Description
───────────────────────────────────────────────────────────────────────────
RandomPolicy        0                     Uniform random baseline
ArgmaxPolicy        N (always 10)         Score all, pick highest  <- ceiling
GroverPolicy        k_G*=1                Threshold search, "good enough"
DurrHoyerFixedPolicy  k_DH * k_G_inner   Fixed k_G=1 always (breaks at large M)
DurrHoyerZeroPolicy   k_DH * 1           k_G=0: just measure, P=M/N per round
DurrHoyerRandomPolicy k_DH * E[k_G]      k_G ~ Uniform{0..ceil(sqrt(N))},
                                          Boyer et al. prescription,
                                          E[P(success)] >= 1/4 for any M
"""

import sys
import numpy as np
import torch
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.oracles.threshold_oracle import ThresholdOracle
from src.oracles.score_oracle import ScoreOracle
from src.search.grover import BudgetedGrover
from src.search.durr_hoyer import BudgetedDurrHoyer


# ---------------------------------------------------------------------------
# 1. Random baseline
# ---------------------------------------------------------------------------

class RandomPolicy:
    """
    Select one asset uniformly at random.
    Zero oracle calls. Performance floor.
    """

    def __init__(self, n_assets: int = 10, seed: int = 0):
        self.n_assets = n_assets
        self.rng      = np.random.default_rng(seed)

    def select(self, windows: torch.Tensor) -> dict:
        return {
            "selected_idx" : int(self.rng.choice(self.n_assets)),
            "oracle_calls" : 0,
        }


# ---------------------------------------------------------------------------
# 2. Classical argmax  (performance ceiling)
# ---------------------------------------------------------------------------

class ArgmaxPolicy:
    """
    Score all N candidates, pick the highest.
    Always N oracle calls. Performance ceiling.
    """

    def __init__(self, oracle: ScoreOracle):
        self.oracle = oracle

    def select(self, windows: torch.Tensor) -> dict:
        self.oracle.reset()
        scores       = self.oracle.score_all(windows)
        oracle_calls = self.oracle.call_count
        return {
            "selected_idx" : int(np.argmax(scores)),
            "oracle_calls" : oracle_calls,
            "scores"       : scores,
        }


# ---------------------------------------------------------------------------
# 3. Grover threshold policy
# ---------------------------------------------------------------------------

class GroverPolicy:
    """
    Find any candidate whose VQC score >= tau using amplitude amplification.
    Oracle cost = k_G per decision.

    tau and k_G are calibrated on the val set so that M(tau) places
    the algorithm in the k_G=1 sweet spot (M/N ~ 0.25).

    Parameters
    ----------
    oracle : ThresholdOracle   frozen VQC oracle with tau baked in
    k_G    : int               amplification budget (default 1)
    seed   : int
    """

    def __init__(self, oracle: ThresholdOracle, k_G: int = 1, seed: int = 0):
        self.search = BudgetedGrover(oracle, k_G=k_G, seed=seed)

    def select(self, windows: torch.Tensor) -> dict:
        return self.search.select(windows)


# ---------------------------------------------------------------------------
# 4. Dürr-Høyer: fixed k_G
# ---------------------------------------------------------------------------

class DurrHoyerFixedPolicy:
    """
    Iterative Grover improvement with fixed k_G_inner=1 every round.
    Breaks when M is large (early rounds) due to over-rotation.
    Included as the naive baseline for DH comparison.

    Oracle cost per decision: k_DH * k_G_inner
    """

    def __init__(self, oracle: ScoreOracle,
                 k_DH: int = 5, k_G_inner: int = 1, seed: int = 0):
        self.search = BudgetedDurrHoyer(
            oracle, k_DH=k_DH, k_G_inner=k_G_inner,
            k_G_mode="fixed", seed=seed,
        )

    def select(self, windows: torch.Tensor) -> dict:
        return self.search.select(windows)


# ---------------------------------------------------------------------------
# 5. Dürr-Høyer: zero k_G
# ---------------------------------------------------------------------------

class DurrHoyerZeroPolicy:
    """
    Iterative improvement with k_G=0 every round — just measure directly.
    P(success) = M/N per round. Simple, no over-rotation risk.
    Works well in early rounds when M is large.

    Oracle cost per decision: k_DH * 1
    """

    def __init__(self, oracle: ScoreOracle,
                 k_DH: int = 5, seed: int = 0):
        self.search = BudgetedDurrHoyer(
            oracle, k_DH=k_DH, k_G_inner=0,
            k_G_mode="zero", seed=seed,
        )

    def select(self, windows: torch.Tensor) -> dict:
        return self.search.select(windows)


# ---------------------------------------------------------------------------
# 6. Dürr-Høyer: random k_G  (Boyer et al. prescription)
# ---------------------------------------------------------------------------

class DurrHoyerRandomPolicy:
    """
    Iterative improvement with k_G drawn uniformly from
    {0, 1, ..., ceil(sqrt(N))} each round.

    Boyer et al. (1998) prove this gives E[P(success)] >= 1/4 for any
    value of M, without needing to know M. This is the theoretically
    motivated prescription for DH in a real quantum setting.

    Oracle cost per decision: k_DH * E[k_G]  where E[k_G] = ceil(sqrt(N))/2
    For N=10: E[k_G] = ceil(sqrt(10))/2 = 4/2 = 2  -> ~2*k_DH calls
    """

    def __init__(self, oracle: ScoreOracle,
                 k_DH: int = 5, seed: int = 0):
        self.search = BudgetedDurrHoyer(
            oracle, k_DH=k_DH, k_G_inner=0,
            k_G_mode="random", seed=seed,
        )

    def select(self, windows: torch.Tensor) -> dict:
        return self.search.select(windows)