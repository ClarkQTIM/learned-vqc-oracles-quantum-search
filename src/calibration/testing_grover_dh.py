"""
src/calibration/testing_grover_dh.py

Step-by-step diagnostic for Grover and Dürr–Høyer on real val scores.

Loads the pre-computed val_scores.npy from budget_sweep.py and walks
through a handful of timesteps explicitly, showing:

  Grover:
    - Which assets pass τ
    - Which asset was selected on each of k repeated runs
    - Confirmation that selected asset is always from the passing set
      (or a failing one on an unsuccessful amplification)

  Dürr–Høyer:
    - Starting candidate
    - Each improvement round: threshold, M, p_success, outcome
    - Whether final answer matches argmax

Run from project root:
    python src/calibration/testing_grover_dh.py
"""

import sys
import numpy as np


class Tee:
    """Write to both stdout and a file simultaneously."""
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
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.search.grover import grover_success_prob

# ---------------------------------------------------------------------------
# Load pre-computed scores
# ---------------------------------------------------------------------------

def load_scores(cal_dir: Path):
    scores_path = cal_dir / "val_scores.npy"
    labels_path = cal_dir / "val_labels.npy"

    if not scores_path.exists():
        print(f"ERROR: {scores_path} not found.")
        print("Run budget_sweep.py first to generate val_scores.npy")
        sys.exit(1)

    scores = np.load(scores_path)   # (T, N)
    labels = np.load(labels_path)   # (T, N)
    return scores, labels


# ---------------------------------------------------------------------------
# Grover diagnostic
# ---------------------------------------------------------------------------

def demo_grover(scores_row: np.ndarray, labels_row: np.ndarray,
                tau: float, k_G: int,
                n_runs: int, rng: np.random.Generator,
                t_idx: int):
    """
    Run Grover n_runs times on a single timestep and print each outcome.
    """
    N      = len(scores_row)
    passed = scores_row >= tau
    M      = int(passed.sum())

    print(f"\n  Timestep t={t_idx}  |  τ={tau:.3f}  |  k_G={k_G}")
    print(f"  {'Asset':<10} {'Score':>8}  {'≥τ?':>5}  {'True label':>11}")
    print(f"  {'-'*42}")
    for i in range(N):
        marker = "  ✓" if passed[i] else "  ✗"
        print(f"  asset_{i:<4} {scores_row[i]:>8.4f} {marker:>5}  "
              f"{'↑' if labels_row[i]==1 else '↓':>11}")

    p_success = grover_success_prob(k_G, M, N) if 0 < M < N else (0.0 if M==0 else 1.0)
    print(f"\n  M={M}/{N} assets pass τ  |  "
          f"P(success | k_G={k_G}, M={M}, N={N}) = {p_success:.4f}")

    passing_indices = np.where(passed)[0]
    failing_indices = np.where(~passed)[0]

    print(f"\n  Running Grover {n_runs} times:")
    print(f"  {'Run':<5} {'Selected':>10} {'Score':>8} "
          f"{'In passing set?':>16} {'Reward':>8}")
    print(f"  {'-'*52}")

    for run in range(1, n_runs + 1):
        if M == 0:
            selected = int(rng.choice(N))
            outcome  = "fallback (M=0)"
        elif M == N:
            selected = int(rng.choice(N))
            outcome  = "all pass"
        else:
            if rng.random() < p_success:
                selected = int(rng.choice(passing_indices))
                outcome  = "✓ success"
            else:
                selected = int(rng.choice(failing_indices))
                outcome  = "✗ failure"

        in_passing = "yes ✓" if passed[selected] else "NO ✗"
        reward     = "+1" if labels_row[selected] == 1 else "-1"
        print(f"  {run:<5} asset_{selected:<4} "
              f"{scores_row[selected]:>8.4f} "
              f"{in_passing:>16} {reward:>8}  {outcome}")

    argmax_idx = int(np.argmax(scores_row))
    print(f"\n  True argmax: asset_{argmax_idx} "
          f"(score={scores_row[argmax_idx]:.4f}, "
          f"reward={'↑' if labels_row[argmax_idx]==1 else '↓'})")


# ---------------------------------------------------------------------------
# Dürr–Høyer diagnostic
# ---------------------------------------------------------------------------

def demo_dh(scores_row: np.ndarray, labels_row: np.ndarray,
            k_DH: int, k_G_inner: int,
            rng: np.random.Generator, t_idx: int):
    """
    Run one Dürr–Høyer pass on a single timestep, printing every round.
    """
    N = len(scores_row)

    print(f"\n  Timestep t={t_idx}  |  k_DH={k_DH}  |  k_G_inner={k_G_inner}")
    print(f"  All scores: " +
          "  ".join(f"asset_{i}={scores_row[i]:.3f}" for i in range(N)))

    argmax_idx   = int(np.argmax(scores_row))
    current_idx  = int(rng.choice(N))
    print(f"\n  Start : asset_{current_idx} "
          f"(score={scores_row[current_idx]:.4f})")
    print(f"  Argmax: asset_{argmax_idx} "
          f"(score={scores_row[argmax_idx]:.4f})\n")

    print(f"  {'Round':<6} {'Threshold':>10} {'M beating it':>13} "
          f"{'P(success)':>11} {'Outcome':<30} {'Current best'}")
    print(f"  {'-'*80}")

    for rnd in range(1, k_DH + 1):
        current_score = scores_row[current_idx]
        passed        = scores_row > current_score
        M             = int(passed.sum())

        if M == 0:
            print(f"  {rnd:<6} {current_score:>10.4f} {M:>13} "
                  f"{'—':>11} {'at maximum, stopping':<30} "
                  f"asset_{current_idx} ✓")
            break

        p_success = grover_success_prob(k_G_inner, M, N)

        if rng.random() < p_success:
            passing_indices = np.where(passed)[0]
            new_idx         = int(rng.choice(passing_indices))
            outcome = f"success → asset_{new_idx} " \
                      f"(score={scores_row[new_idx]:.4f})"
            current_idx = new_idx
        else:
            outcome = "Grover failed — kept current"

        is_argmax = " ← ARGMAX" if current_idx == argmax_idx else ""
        print(f"  {rnd:<6} {current_score:>10.4f} {M:>13} "
              f"{p_success:>11.4f} {outcome:<30} "
              f"asset_{current_idx}{is_argmax}")

    final_score  = scores_row[current_idx]
    final_reward = "+1" if labels_row[current_idx] == 1 else "-1"
    is_argmax    = current_idx == argmax_idx

    print(f"\n  Final : asset_{current_idx} "
          f"(score={final_score:.4f}, reward={final_reward}, "
          f"{'= argmax ✓' if is_argmax else '≠ argmax'})")
    print(f"  Oracle calls: {k_DH} × {k_G_inner} = {k_DH * k_G_inner}  "
          f"(argmax would cost {N})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    cal_dir    = PROJECT_ROOT / "results" / "calibration"
    scores, labels = load_scores(cal_dir)
    T, N       = scores.shape

    # Load calibrated params if available, else use sensible defaults
    cal_json = cal_dir / "calibration.json"
    if cal_json.exists():
        import json
        with open(cal_json) as f:
            cal = json.load(f)
        TAU      = cal["tau_star"]
        K_G      = cal["k_G_star"]
        K_DH     = min(cal["k_DH_star"], 10)   # cap at 10 for readability
        K_G_INNER = cal["k_G_inner"]
    else:
        TAU, K_G, K_DH, K_G_INNER = 0.69, 1, 5, 1

    rng = np.random.default_rng(42)

    # Pick a few representative timesteps to demo
    # Use first, middle, and one near end
    demo_timesteps = [0, T // 2, T - 1]

    # ── Grover demo ───────────────────────────────────────────────────────
    print("=" * 70)
    print("GROVER DIAGNOSTIC")
    print(f"τ={TAU:.3f}  k_G={K_G}  running 8 times per timestep")
    print("=" * 70)

    for t_idx in demo_timesteps:
        demo_grover(scores[t_idx], labels[t_idx],
                    tau=TAU, k_G=K_G, n_runs=8,
                    rng=np.random.default_rng(42 + t_idx),
                    t_idx=t_idx)

    # ── Dürr–Høyer demo ───────────────────────────────────────────────────
    print("\n\n" + "=" * 70)
    print("DÜRR–HØYER DIAGNOSTIC")
    print(f"k_DH={K_DH}  k_G_inner={K_G_INNER}  oracle calls per decision = "
          f"{K_DH * K_G_INNER}  (argmax = {N})")
    print("=" * 70)

    for t_idx in demo_timesteps:
        demo_dh(scores[t_idx], labels[t_idx],
                k_DH=K_DH, k_G_inner=K_G_INNER,
                rng=np.random.default_rng(99 + t_idx),
                t_idx=t_idx)

    # ── Quick aggregate sanity check ──────────────────────────────────────
    print("\n\n" + "=" * 70)
    print("AGGREGATE SANITY CHECK  (all val timesteps, 100 trials each)")
    print("=" * 70)

    n_sanity = 100

    # Grover: what fraction of selections are in the passing set?
    grover_in_passing = []
    grover_rewards    = []
    argmax_rewards    = []

    for trial in range(n_sanity):
        rng_t = np.random.default_rng(trial)
        in_p, rews, am_rews = [], [], []
        for t in range(T):
            s = scores[t]
            passed   = s >= TAU
            M        = int(passed.sum())
            p_idx    = np.where(passed)[0]
            f_idx    = np.where(~passed)[0]

            if M == 0:
                sel = int(rng_t.choice(N))
            elif M == N:
                sel = int(rng_t.choice(N))
            else:
                p = grover_success_prob(K_G, M, N)
                sel = (int(rng_t.choice(p_idx)) if rng_t.random() < p
                       else int(rng_t.choice(f_idx)))

            in_p.append(bool(passed[sel]))
            rews.append(1 if labels[t][sel] == 1 else -1)
            am_rews.append(1 if labels[t][int(np.argmax(s))] == 1 else -1)

        grover_in_passing.append(np.mean(in_p))
        grover_rewards.append(np.mean(rews))
        argmax_rewards.append(np.mean(am_rews))

    print(f"\n  Grover (τ={TAU:.3f}, k_G={K_G}):")
    print(f"    Fraction of selections in passing set : "
          f"{np.mean(grover_in_passing):.3f} ± {np.std(grover_in_passing):.3f}")
    print(f"    Mean per-step reward                  : "
          f"{np.mean(grover_rewards):+.4f} ± {np.std(grover_rewards):.4f}")

    print(f"\n  Argmax (always N={N} calls):")
    print(f"    Mean per-step reward                  : "
          f"{np.mean(argmax_rewards):+.4f} ± {np.std(argmax_rewards):.4f}")

    print(f"\n  Random (0 calls):")
    random_rewards = []
    for trial in range(n_sanity):
        rng_t = np.random.default_rng(200 + trial)
        rews  = [1 if labels[t][int(rng_t.choice(N))] == 1 else -1
                 for t in range(T)]
        random_rewards.append(np.mean(rews))
    print(f"    Mean per-step reward                  : "
          f"{np.mean(random_rewards):+.4f} ± {np.std(random_rewards):.4f}")


if __name__ == "__main__":
    out_path = PROJECT_ROOT / "results" / "calibration" / "grover_dh_diagnostic.txt"
    with Tee(out_path):
        main()
    print(f"\nSaved diagnostic output -> {out_path}")