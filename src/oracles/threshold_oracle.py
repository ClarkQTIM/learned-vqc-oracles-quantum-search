"""
src/oracles/threshold_oracle.py

Threshold oracle for Grover search.

For each candidate asset at a given timestep, answers the Boolean question:
    f_τ(x_i) = 1  if  p_θ(x_i) ≥ τ,  else 0

where p_θ(x_i) is the frozen VQC's confidence that asset i will rise.

In a real quantum implementation this would be a phase-flip unitary.
Here we simulate it classically, but we track oracle call count explicitly
so the efficiency comparison with classical argmax is meaningful.

Run standalone to verify against a saved model:
    python src/oracles/threshold_oracle.py
"""

import sys
import torch
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.model.vqc import VQC, N_QUBITS


class ThresholdOracle:
    """
    Boolean threshold oracle wrapping a frozen VQC.

    Each call to query() scores one asset window and increments the
    oracle call counter. Reset the counter at the start of each
    timestep so per-decision call counts are tracked cleanly.

    Parameters
    ----------
    model : VQC
        Frozen (eval-mode) VQC instance.
    tau : float
        Acceptance threshold.  Default 0.5 = VQC decision boundary.
    device : torch.device
    """

    def __init__(self, model: VQC, tau: float = 0.5,
                 device: torch.device = torch.device("cpu")):
        self.model  = model
        self.model.eval()
        self.tau    = tau
        self.device = device
        self._calls = 0          # oracle call counter

    # ------------------------------------------------------------------
    # Core query
    # ------------------------------------------------------------------

    def query(self, x: torch.Tensor) -> tuple[bool, float]:
        """
        Query the oracle for a single asset window.

        Args:
            x : (5,)  normalised price window

        Returns:
            (passes, score)
                passes : True  if score ≥ τ
                score  : raw P(|1⟩) from the VQC  ∈ [0, 1]
        """
        self._calls += 1
        x = x.to(self.device).unsqueeze(0)          # → (1, 5)
        with torch.no_grad():
            score = self.model(x).item()             # scalar
        return score >= self.tau, score

    # ------------------------------------------------------------------
    # Batch convenience — scores all N candidates in one pass
    # (counts as N oracle calls, same as querying one at a time)
    # ------------------------------------------------------------------

    def query_all(self, windows: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """
        Query all N candidate windows at the current timestep.

        Args:
            windows : (N, 5)  normalised price windows for all assets

        Returns:
            passed : (N,) bool array  — True where score ≥ τ
            scores : (N,) float array — raw VQC scores
        """
        n = windows.shape[0]
        self._calls += n
        windows = windows.to(self.device)
        with torch.no_grad():
            scores = self.model(windows).cpu().numpy()   # (N,)
        passed = scores >= self.tau
        return passed, scores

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
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = PROJECT_ROOT / "results" / "training" / "best_model.pth"

    print("ThresholdOracle — standalone test")
    print(f"  τ      = 0.5")
    print(f"  device = {device}")

    # Load model
    model = VQC()
    if model_path.exists():
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"  Loaded weights from {model_path}")
    else:
        print(f"  ⚠  No saved model found at {model_path} — using random weights")
    model.to(device).eval()

    oracle = ThresholdOracle(model, tau=0.5, device=device)

    # Simulate one timestep: 10 assets, 5-feature windows
    torch.manual_seed(0)
    N       = 10
    windows = torch.rand(N, N_QUBITS)   # stand-in for real normalised windows

    print(f"\nQuerying {N} assets individually:")
    oracle.reset()
    for i in range(N):
        passes, score = oracle.query(windows[i])
        marker = "✓" if passes else "✗"
        print(f"  asset_{i}  score={score:.4f}  {marker}")
    print(f"  Oracle calls (individual): {oracle.call_count}")

    print(f"\nQuerying {N} assets via query_all:")
    oracle.reset()
    passed, scores = oracle.query_all(windows)
    for i in range(N):
        marker = "✓" if passed[i] else "✗"
        print(f"  asset_{i}  score={scores[i]:.4f}  {marker}")
    print(f"  Oracle calls (batch):      {oracle.call_count}")
    print(f"  Candidates passing τ=0.5:  {passed.sum()} / {N}")


if __name__ == "__main__":
    main()