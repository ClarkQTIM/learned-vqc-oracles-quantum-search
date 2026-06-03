"""
src/oracles/score_oracle.py

Score (comparison) oracle for Dürr–Høyer minimum/maximum finding.

Answers the Boolean question used inside each Dürr–Høyer improvement step:
    f(x_j | x_i*) = 1  if  p_θ(x_j) > p_θ(x_i*),  else 0

i.e. "does candidate j beat the current best i*?"

Dürr–Høyer works by:
  1. Picking a random initial candidate i* from the N assets.
  2. Running Grover search (with the ThresholdOracle set to i*'s score) to
     find a j that beats i*.
  3. If found, promoting j → i*.  Repeating for kDH improvement rounds.

This oracle tracks call count separately from the ThresholdOracle so we can
report Grover calls and comparison calls independently if needed, though in
practice Dürr–Høyer reuses the ThresholdOracle internally (the "threshold"
just moves up each round).  The ScoreOracle's job is the score() primitive
that underlies both.

Run standalone to verify against a saved model:
    python src/oracles/score_oracle.py
"""

import sys
import torch
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.model.vqc import VQC, N_QUBITS


class ScoreOracle:
    """
    Scoring oracle wrapping a frozen VQC.

    Provides two primitives:
      - score(x)           → raw P(|1⟩) for one window
      - compare(x_i, x_j) → True if j scores strictly higher than i

    Both increment the oracle call counter so efficiency is tracked
    consistently with ThresholdOracle.

    Parameters
    ----------
    model  : VQC
        Frozen (eval-mode) VQC instance.
    device : torch.device
    """

    def __init__(self, model: VQC,
                 device: torch.device = torch.device("cpu")):
        self.model  = model
        self.model.eval()
        self.device = device
        self._calls = 0

    # ------------------------------------------------------------------
    # Core primitives
    # ------------------------------------------------------------------

    def score(self, x: torch.Tensor) -> float:
        """
        Score a single asset window.

        Args:
            x : (5,)  normalised price window

        Returns:
            float  P(|1⟩) ∈ [0, 1]
        """
        self._calls += 1
        x = x.to(self.device).unsqueeze(0)       # → (1, 5)
        with torch.no_grad():
            return self.model(x).item()

    def compare(self, x_i: torch.Tensor, x_j: torch.Tensor) -> bool:
        """
        Return True if candidate j strictly beats current best i.

        Counts as 1 oracle call (we score both but that's an implementation
        detail — conceptually it's one comparison query).

        Args:
            x_i : (5,)  window for current best asset i*
            x_j : (5,)  window for challenger asset j

        Returns:
            bool  True if score(x_j) > score(x_i)
        """
        self._calls += 1
        windows = torch.stack([x_i, x_j]).to(self.device)   # (2, 5)
        with torch.no_grad():
            scores = self.model(windows).cpu().numpy()        # (2,)
        return bool(scores[1] > scores[0])

    def score_all(self, windows: torch.Tensor) -> np.ndarray:
        """
        Score all N candidate windows.  Counts as N oracle calls.

        Args:
            windows : (N, 5)

        Returns:
            scores : (N,) float array
        """
        n = windows.shape[0]
        self._calls += n
        windows = windows.to(self.device)
        with torch.no_grad():
            return self.model(windows).cpu().numpy()

    # ------------------------------------------------------------------
    # Call counter helpers
    # ------------------------------------------------------------------

    def reset(self):
        """Reset oracle call counter — call at the start of each timestep."""
        self._calls = 0

    @property
    def call_count(self) -> int:
        return self._calls


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------

def main():
    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = PROJECT_ROOT / "results" / "training" / "best_model.pth"

    print("ScoreOracle — standalone test")
    print(f"  device = {device}")

    # Load model
    model = VQC()
    if model_path.exists():
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"  Loaded weights from {model_path}")
    else:
        print(f"  ⚠  No saved model found at {model_path} — using random weights")
    model.to(device).eval()

    oracle = ScoreOracle(model, device=device)

    # Simulate one timestep: 10 assets
    torch.manual_seed(0)
    N       = 10
    windows = torch.rand(N, N_QUBITS)

    # Score all candidates
    print(f"\nScoring all {N} assets:")
    oracle.reset()
    scores = oracle.score_all(windows)
    best_idx = int(np.argmax(scores))
    for i, s in enumerate(scores):
        marker = "← best" if i == best_idx else ""
        print(f"  asset_{i}  score={s:.4f}  {marker}")
    print(f"  Oracle calls (score_all): {oracle.call_count}")

    # Comparison queries — simulate Dürr–Høyer improvement steps
    print(f"\nComparison queries (simulated Dürr–Høyer rounds):")
    oracle.reset()
    current_best = int(np.random.randint(N))
    print(f"  Initial best: asset_{current_best}  "
          f"(score={scores[current_best]:.4f})")

    for round_idx in range(5):
        challenger = int(np.random.randint(N))
        improved   = oracle.compare(windows[current_best], windows[challenger])
        if improved:
            current_best = challenger
            status = f"→ new best: asset_{current_best}"
        else:
            status = "  no improvement"
        print(f"  Round {round_idx + 1}: challenged with asset_{challenger}"
              f"  (score={scores[challenger]:.4f})  {status}")

    print(f"\n  Final best:     asset_{current_best}  "
          f"(score={scores[current_best]:.4f})")
    print(f"  True argmax:    asset_{best_idx}  "
          f"(score={scores[best_idx]:.4f})")
    print(f"  Oracle calls:   {oracle.call_count}")
    print(f"  Classical cost: {N}  (argmax always scores all {N})")


if __name__ == "__main__":
    main()