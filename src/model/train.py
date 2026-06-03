"""
src/model/train.py

Training script for the VQC asset score predictor.

Loads assets.csv, builds sliding windows per asset, trains the VQC with
binary cross-entropy, tracks metrics, and saves the best model.

Run from the project root:
    python src/model/train.py
    python src/model/train.py --epochs 30 --lr 0.05 --layers 3
"""

import sys
import json
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Path bootstrap — lets us import from src/ regardless of working directory
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.model.vqc import VQC, N_QUBITS
from src.utils.plot_style import apply_style

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

WINDOW = 10  # must match generate_assets.py

class WindowDataset(Dataset):
    """
    Flattened sliding-window dataset built from assets.csv.

    For each asset i and each timestep t in the requested split,
    produces:
        x : (10,)  returns-based feature window (9 returns + last_sign)
        y : float  binary label  (1 = price rises at t+1)

    All (asset, timestep) pairs are pooled into a single flat list,
    so the DataLoader can shuffle freely within a split without ever
    crossing the temporal boundary between splits.
    """

    def __init__(self, csv_path: Path, split: str):
        """
        Args:
            csv_path : path to data/assets.csv
            split    : one of 'train', 'val', 'test'
        """
        df = pd.read_csv(csv_path)
        df = df[df["split"] == split].reset_index(drop=True)

        asset_cols  = [c for c in df.columns if c.startswith("asset_")]
        label_cols  = [c for c in df.columns if c.startswith("label_")]
        n_assets    = len(asset_cols)

        self.samples: list[tuple[np.ndarray, float]] = []

        for a_idx in range(n_assets):
            prices = df[f"asset_{a_idx}"].values.astype(np.float32)
            labels = df[f"label_{a_idx}"].values.astype(np.float32)

            # We need WINDOW-1 previous steps to form the first full window.
            # The split dataframe starts at the split boundary, but the price
            # series was already trimmed to the split rows only.  We therefore
            # skip the first WINDOW-1 rows so every window is fully within
            # the split.
            for t in range(WINDOW - 1, len(prices)):
                window = prices[t - (WINDOW - 1) : t + 1]   # shape (10,)
                label  = labels[t]

                # Returns-based features: 9 step-by-step differences.
                # Each return is +1 or -1 by construction (synthetic data),
                # so the feature vector is already in [-1, 1] and maps
                # cleanly onto RX rotation angles without further scaling.
                # This directly encodes the directional signal the label
                # is derived from, rather than cumulative price levels.
                returns = np.diff(window)                     # shape (9,)

                # Pad to 10 features so the 10-qubit circuit stays unchanged.
                # The 10th feature is the sign of the most recent return,
                # giving the circuit a clean "current direction" signal.
                last_sign = np.array([np.sign(returns[-1])], dtype=np.float32)
                features  = np.concatenate([returns, last_sign])  # shape (10,)

                self.samples.append((features, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, y = self.samples[idx]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


def make_loaders(csv_path: Path, batch_size: int):
    """Return (train_loader, val_loader, test_loader)."""
    train_ds = WindowDataset(csv_path, "train")
    val_ds   = WindowDataset(csv_path, "val")
    test_ds  = WindowDataset(csv_path, "test")

    print(f"  Train windows : {len(train_ds)}")
    print(f"  Val   windows : {len(val_ds)}")
    print(f"  Test  windows : {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader

# ---------------------------------------------------------------------------
# Gradient check
# ---------------------------------------------------------------------------

def gradient_check(model: VQC, loader: DataLoader,
                   criterion: nn.Module, device: torch.device):
    """
    Run one forward + backward pass on a single mini-batch and report:
      - gradient norm for each parameter tensor
      - whether any gradient is None (disconnected from graph)
      - whether any gradient is identically zero (vanishing signal)

    Call this once before the main training loop to verify that gradients
    are flowing through the quantum circuit correctly.
    """
    print("\n── Gradient check ──────────────────────────────────────────")
    model.train()
    x, y = next(iter(loader))
    x, y = x.to(device), y.to(device)

    model.zero_grad()
    preds = model(x)
    loss  = criterion(preds, y)
    loss.backward()

    print(f"  Loss on first batch : {loss.item():.6f}")
    print(f"  {'Parameter':<20}  {'Shape':<25}  {'Grad norm':>12}  {'Status'}")
    print(f"  {'-'*20}  {'-'*25}  {'-'*12}  {'-'*15}")

    all_ok = True
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.grad is None:
            status = "⚠  NO GRADIENT"
            norm   = "—"
            all_ok = False
        elif param.grad.abs().max().item() < 1e-12:
            status = "⚠  ZERO GRAD"
            norm   = f"{param.grad.norm().item():.2e}"
            all_ok = False
        else:
            status = "✓"
            norm   = f"{param.grad.norm().item():.6f}"

        print(f"  {name:<20}  {str(tuple(param.shape)):<25}  {norm:>12}  {status}")

    if all_ok:
        print("  → All gradients healthy.")
    else:
        print("  → WARNING: some parameters have missing or zero gradients.")
    print("────────────────────────────────────────────────────────────\n")

# ---------------------------------------------------------------------------
# Train / validate
# ---------------------------------------------------------------------------

def train_epoch(model: VQC, loader: DataLoader,
                optimizer: torch.optim.Optimizer,
                criterion: nn.Module, device: torch.device):
    model.train()
    total_loss = 0.0
    all_labels, all_preds = [], []

    for x, y in tqdm(loader, desc="  train", leave=False):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        scores = model(x)
        loss   = criterion(scores, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = (scores.detach() >= 0.5).float()
        all_labels.extend(y.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())

    avg_loss = total_loss / len(loader)
    acc      = accuracy_score(all_labels, all_preds) * 100
    return avg_loss, acc


def validate(model: VQC, loader: DataLoader,
             criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    all_labels, all_preds, all_scores = [], [], []

    with torch.no_grad():
        for x, y in tqdm(loader, desc="  val  ", leave=False):
            x, y   = x.to(device), y.to(device)
            scores = model(x)
            loss   = criterion(scores, y)

            total_loss += loss.item()
            preds = (scores >= 0.5).float()
            all_labels.extend(y.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_scores.extend(scores.cpu().numpy())

    avg_loss = total_loss / len(loader)
    acc      = accuracy_score(all_labels, all_preds) * 100

    # AUC — guard against degenerate splits where only one class appears
    try:
        auc = roc_auc_score(all_labels, all_scores)
    except ValueError:
        auc = float("nan")

    return avg_loss, acc, auc

# ---------------------------------------------------------------------------
# Test + save predictions
# ---------------------------------------------------------------------------

def test_and_save(model: VQC, loader: DataLoader,
                  device: torch.device, save_path: Path):
    """
    Run inference on the test set, save predictions to CSV, and
    return a metrics dict.
    """
    model.eval()
    rows = []

    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(
                tqdm(loader, desc="  test ", leave=False)):
            x, y   = x.to(device), y.to(device)
            scores = model(x)
            preds  = (scores >= 0.5).float()

            for i in range(x.shape[0]):
                rows.append({
                    "true_label" : int(y[i].item()),
                    "predicted"  : int(preds[i].item()),
                    "score_up"   : round(scores[i].item(), 6),
                })

    df = pd.DataFrame(rows)
    df.to_csv(save_path, index=False)
    print(f"  Predictions saved → {save_path}")

    all_labels = df["true_label"].values
    all_preds  = df["predicted"].values
    all_scores = df["score_up"].values

    acc = accuracy_score(all_labels, all_preds) * 100
    try:
        auc = roc_auc_score(all_labels, all_scores)
    except ValueError:
        auc = float("nan")

    return {"test_accuracy": round(acc, 4), "test_auc": round(auc, 6)}

# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_curves(train_losses, val_losses, val_accs, save_path: Path):
    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(train_losses) + 1)

    ax1.plot(epochs, train_losses, color="#1f77b4", linewidth=2, label="Train")
    ax1.plot(epochs, val_losses,   color="#ff7f0e", linewidth=2, label="Val")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BCE Loss")
    ax1.legend()

    ax2.plot(epochs, val_accs, color="#2ca02c", linewidth=2)
    ax2.set_title("Val Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(0, 100)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  Training curves -> {save_path}")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train VQC asset scorer")
    parser.add_argument("--epochs",     type=int,   default=20,
                        help="Max training epochs (default: 20)")
    parser.add_argument("--lr",         type=float, default=0.01,
                        help="Learning rate for VQC weights (default: 0.01)")
    parser.add_argument("--batch_size", type=int,   default=32,
                        help="Mini-batch size (default: 32)")
    parser.add_argument("--layers",     type=int,   default=4,
                        help="Number of VQC layers (default: 4)")
    parser.add_argument("--patience",   type=int,   default=8,
                        help="Early-stopping patience in epochs (default: 8)")
    parser.add_argument("--csv",        type=str,   default="data/assets.csv",
                        help="Path to assets CSV (default: data/assets.csv)")
    parser.add_argument("--save_dir",   type=str,   default="results/syn/training",
                        help="Output directory (default: results/syn/training)")
    args = parser.parse_args()

    save_dir = PROJECT_ROOT / args.save_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    csv_path = PROJECT_ROOT / args.csv

    print("=" * 60)
    print("VQC Training")
    print("=" * 60)
    print(f"  Device     : {device}")
    print(f"  CSV        : {csv_path}")
    print(f"  Epochs     : {args.epochs}")
    print(f"  LR         : {args.lr}")
    print(f"  Batch size : {args.batch_size}")
    print(f"  VQC layers : {args.layers}")
    print(f"  Patience   : {args.patience}")
    print(f"  Save dir   : {save_dir}")

    # ── Data ──────────────────────────────────────────────────────────────
    print("\nBuilding datasets...")
    train_loader, val_loader, test_loader = make_loaders(csv_path, args.batch_size)

    # ── Model + loss + optimiser ──────────────────────────────────────────
    model     = VQC(num_layers=args.layers).to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print(f"\nModel : VQC  |  parameters : {model.num_parameters()}")

    # ── Gradient check ────────────────────────────────────────────────────
    gradient_check(model, train_loader, criterion, device)

    # ── Training loop ─────────────────────────────────────────────────────
    print("Training...\n")
    train_losses, val_losses, val_accs = [], [], []
    best_val_loss    = float("inf")
    best_model_state = None
    epochs_no_improve = 0

    log_rows = []

    for epoch in range(1, args.epochs + 1):
        print(f"Epoch {epoch:>3}/{args.epochs}")

        train_loss, train_acc           = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss,   val_acc,   val_auc  = validate(model, val_loader, criterion, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print(f"  train  loss={train_loss:.4f}  acc={train_acc:.1f}%")
        print(f"  val    loss={val_loss:.4f}  acc={val_acc:.1f}%  auc={val_auc:.4f}")

        log_rows.append({
            "epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_acc": val_acc, "val_auc": val_auc,
        })

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss    = val_loss
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
            print("  ✓ new best — model saved")
        else:
            epochs_no_improve += 1
            print(f"  no improvement ({epochs_no_improve}/{args.patience})")
            if epochs_no_improve >= args.patience:
                print(f"\n  Early stopping at epoch {epoch}.")
                break

        print()

    # ── Restore best weights ──────────────────────────────────────────────
    model.load_state_dict(best_model_state)
    model_path = save_dir / "best_model.pth"
    torch.save(best_model_state, model_path)
    print(f"Best model saved → {model_path}")

    # ── Training curves ───────────────────────────────────────────────────
    plot_curves(train_losses, val_losses, val_accs,
                save_dir / "training_curves.png")

    # ── Epoch log ─────────────────────────────────────────────────────────
    pd.DataFrame(log_rows).to_csv(save_dir / "epoch_log.csv", index=False)

    # ── Test evaluation ───────────────────────────────────────────────────
    print("\nEvaluating on test split...")
    test_metrics = test_and_save(model, test_loader, device,
                                 save_dir / "test_predictions.csv")
    print(f"  Test accuracy : {test_metrics['test_accuracy']:.2f}%")
    print(f"  Test AUC      : {test_metrics['test_auc']:.4f}")

    # ── Save config + metrics ─────────────────────────────────────────────
    summary = {
        "epochs_trained" : len(train_losses),
        "best_val_loss"  : round(best_val_loss, 6),
        "final_train_loss": round(train_losses[-1], 6),
        **test_metrics,
        "config": vars(args),
    }
    with open(save_dir / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Metrics saved  → {save_dir / 'metrics.json'}")

    print("\n✓ Done.\n")


if __name__ == "__main__":
    main()