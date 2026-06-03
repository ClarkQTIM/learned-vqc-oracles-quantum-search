"""
src/model/vqc.py

Variational Quantum Circuit (VQC) for asset score prediction.

Architecture:
  - 10 qubits, one per input feature (9 returns + last_sign)
  - Angle embedding via RX gates on each qubit
  - num_layers of: RX + RY rotations → ring CNOT entanglement
  - Ring entanglement: 0→1→2→3→4→0 ensures all qubits are entangled
  - Output: qml.expval(PauliZ(0)) mapped to [0, 1] as confidence score

Run standalone to save a circuit diagram:
    python src/model/vqc.py
"""

import sys
import numpy as np
import torch
import torch.nn as nn
import pennylane as qml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.plot_style import apply_style

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

N_QUBITS = 10
NUM_LAYERS = 4

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------

dev = qml.device("default.qubit", wires=N_QUBITS)

# ---------------------------------------------------------------------------
# Circuit definition
# ---------------------------------------------------------------------------

@qml.qnode(dev, interface="torch")
def vqc_circuit(x, weights):
    """
    Args:
        x       : (5,)                  input feature vector (one window)
        weights : (NUM_LAYERS, N_QUBITS, 2)  trainable angles [RX, RY] per qubit per layer

    Returns:
        float : expectation value of PauliZ on qubit 0, in [-1, 1]
                convert to score via  score = (1 - expval) / 2  → [0, 1]
    """
    # ── Encoding layer ───────────────────────────────────────────────────
    # Each feature encodes as an RX rotation on its own qubit.
    # Angle embedding is lightweight and preserves the ordinal structure of
    # price differences well.
    for q in range(N_QUBITS):
        qml.RX(x[q], wires=q)

    # ── Variational layers ────────────────────────────────────────────────
    for layer in range(NUM_LAYERS):
        # --- Single-qubit rotations: RX then RY ---
        # Having both gives the optimizer full SU(2) coverage per qubit
        # without needing a third gate.
        for q in range(N_QUBITS):
            qml.RX(weights[layer, q, 0], wires=q)
            qml.RY(weights[layer, q, 1], wires=q)

        # --- Entanglement: ring of CNOTs ─────────────────────────────────
        # 0→1→2→...→9→0
        # After one full ring pass every qubit has been both control and
        # target, so the full 10-qubit state is entangled.
        for q in range(N_QUBITS):
            qml.CNOT(wires=[q, (q + 1) % N_QUBITS])

    # ── Measurement ───────────────────────────────────────────────────────
    # Returns [P(|0⟩), P(|1⟩)] for qubit 0.
    # P(|1⟩) is used as the confidence score for upward price movement.
    return qml.probs(wires=0)


# ---------------------------------------------------------------------------
# Trainable wrapper
# ---------------------------------------------------------------------------

class VQC(nn.Module):
    """
    Thin nn.Module wrapper around vqc_circuit.

    Parameters
    ----------
    num_layers : int
        Number of variational layers (default: NUM_LAYERS).
    """

    def __init__(self, num_layers: int = NUM_LAYERS):
        super().__init__()
        self.num_layers = num_layers
        self.n_qubits = N_QUBITS

        # Shape: (num_layers, n_qubits, 2)  — axis-2: [RX angle, RY angle]
        # Initialise near zero so early gradient signal is clean.
        self.weights = nn.Parameter(
            torch.rand(num_layers, N_QUBITS, 2) * 0.1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (batch, 10)  normalised feature windows

        Returns:
            scores : (batch,)  P(|1⟩) values in [0, 1] — confidence of upward move
        """
        scores = []
        for i in range(x.shape[0]):
            probs = vqc_circuit(x[i], self.weights)   # [P(|0⟩), P(|1⟩)]  float64
            scores.append(probs[1].float())            # cast → float32 to match labels
        return torch.stack(scores)

    def num_parameters(self) -> int:
        return self.weights.numel()


# ---------------------------------------------------------------------------
# Diagram rendering
# ---------------------------------------------------------------------------

def save_circuit_diagram(output_path: Path):
    """
    Render vqc_circuit with dummy inputs and save to output_path.
    Uses qml.draw_mpl for a matplotlib figure.
    """
    dummy_x = np.zeros(N_QUBITS)
    dummy_w = np.zeros((NUM_LAYERS, N_QUBITS, 2))

    fig, ax = qml.draw_mpl(
        vqc_circuit,
        decimals=None,
        style="black_white",
    )(dummy_x, dummy_w)

    # fig.suptitle(
    #     f"VQC  ·  {N_QUBITS} qubits  ·  {NUM_LAYERS} layers  "
    #     f"·  {NUM_LAYERS * N_QUBITS * 2} parameters",
    #     fontsize=11, y=1.02
    # )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved circuit diagram → {output_path}")


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------

def main():
    apply_style()
    project_root = Path(__file__).resolve().parents[2]
    diagram_path = project_root / "data" / "plots" / "vqc_circuit.png"

    print(f"VQC configuration")
    print(f"  Qubits      : {N_QUBITS}")
    print(f"  Layers      : {NUM_LAYERS}")
    print(f"  Parameters  : {NUM_LAYERS * N_QUBITS * 2}  "
          f"({NUM_LAYERS} layers × {N_QUBITS} qubits × 2 angles)")
    print(f"  Entanglement: ring CNOT  (0→1→...→9→0 per layer)")
    print(f"  Output      : probs(qubit 0) → [P(|0⟩), P(|1⟩)],  score = P(|1⟩)")

    # Quick sanity check — forward pass on a random batch
    model = VQC()
    dummy_batch = torch.rand(3, N_QUBITS)
    with torch.no_grad():
        scores = model(dummy_batch)
    print(f"\nSanity check (batch of 3 random windows):")
    for i, s in enumerate(scores):
        print(f"  sample {i}: score = {s.item():.4f}")

    # Save diagram
    print("\nRendering circuit diagram...")
    save_circuit_diagram(diagram_path)
    print("\nDone.")


if __name__ == "__main__":
    main()