# Learned VQC Oracles for Grover and Dürr--Høyer Quantum Search

## Overview

This project investigates the use of learned variational quantum circuit (VQC) models as statistical oracles for quantum search algorithms.

Traditional Grover search assumes access to a fixed Boolean oracle. In this project, we instead train a VQC to assign scores to candidate financial time-series assets, then convert those scores into Grover-compatible marked sets through thresholding.

The central idea is:

\[
s_\theta(x_i) \rightarrow f_\tau(x_i)=\mathbf{1}[s_\theta(x_i)\ge \tau]
\]

where \(s_\theta(x_i)\) is the learned VQC score and \(f_\tau(x_i)\) is the induced Boolean oracle.

The project focuses on understanding how learned score distributions, threshold calibration, and marked-set size affect Grover amplification and adaptive Dürr--Høyer maximum finding.

## Motivation

Grover search depends on the number of marked states \(M\) among \(N\) candidates:

\[
\sin^2(\theta)=\frac{M}{N}
\]

Since the threshold \(\tau\) determines \(M\),

\[
\tau \rightarrow M(\tau) \rightarrow \theta(\tau)
\]

the learned oracle’s score distribution directly shapes the quantum search dynamics.

This project therefore studies a broader question:

> How does the statistical structure of a learned oracle influence amplitude amplification?

## Project Summary

The project uses synthetic and real/forex-style financial time-series data as a controlled testbed. A VQC model is trained to score candidate assets based on short time-series windows. These learned scores are then used to construct threshold oracles for Grover search and adaptive maximum-finding procedures.

The work compares:

- random selection,
- exhaustive classical argmax search,
- threshold-based Grover search,
- Dürr--Høyer-style adaptive maximum finding.

The goal is not to claim practical quantum advantage, but to study how learned statistical oracles interact with quantum search procedures.

## Key Results

The main findings were:

- Learned VQC scores can be converted into meaningful Grover-compatible search oracles.
- Threshold choice controls the induced marked-set size \(M\), which governs Grover amplification behavior.
- Shallow Grover search, especially \(k_G=2\), achieved near-argmax decision quality with fewer oracle calls than exhaustive search.
- Deeper Grover amplification became unstable when the induced marked-set size did not match the theoretical optimum.
- In Dürr--Høyer experiments, increasing the outer refinement budget improved performance more consistently than increasing inner Grover depth.
- Adaptive and randomized amplification strategies were generally more robust than fixed-depth amplification.

The central conclusion is:

> The statistical structure of a learned oracle determines the dynamical behavior of amplitude amplification.

## Repository Structure

```text
.
├── data/
│   ├── assets.csv
│   ├── metadata.json
│   ├── forex/
│   │   ├── assets_forex.csv
│   │   └── metadata_forex.json
│   ├── real/
│   │   ├── assets_real.csv
│   │   └── metadata_real.json
│   └── plots/
│       ├── all_assets.png
│       ├── asset_*.png
│       └── vqc_circuit.png
│
├── src/
│   ├── data/
│   │   ├── generate_data.py
│   │   ├── fetch_real_data.py
│   │   ├── fetch_forex_data.py
│   │   ├── check_real_data.py
│   │   └── check_forex.py
│   │
│   ├── model/
│   │   ├── train.py
│   │   ├── vqc.py
│   │   └── check_per_asset.py
│   │
│   ├── oracles/
│   │   ├── score_oracle.py
│   │   └── threshold_oracle.py
│   │
│   ├── search/
│   │   ├── grover.py
│   │   └── durr_hoyer.py
│   │
│   ├── calibration/
│   │   ├── grover_analysis.py
│   │   ├── budget_sweep.py
│   │   └── testing_grover_dh.py
│   │
│   ├── policies/
│   │   └── policies.py
│   │
│   ├── simulation/
│   │   └── portfolio_sim.py
│   │
│   └── utils/
│       ├── plot_oracle_efficiencies.py
│       └── plot_style.py
│
├── create_dir_structure.sh
├── ideas_for_continuation.md
└── UC_Denver_Spring_2026_ELEC_5679_Quantum_Algorithms_Final_Project.pdf
```

## Main Components

### Data Generation and Loading

Located in:

```text
src/data/
```

This includes scripts for generating synthetic candidate assets and loading real or forex-style time-series data.

### VQC Model

Located in:

```text
src/model/
```

The VQC model is trained to assign scores to candidate time-series windows. These scores are later used as learned oracle values.

### Oracle Construction

Located in:

```text
src/oracles/
```

The project separates raw score oracles from thresholded Boolean oracles.

The thresholded oracle has the form:

\[
f_\tau(x_i)=
\begin{cases}
1 & s_\theta(x_i)\ge \tau \\
0 & \text{otherwise}
\end{cases}
\]

### Quantum Search

Located in:

```text
src/search/
```

This includes Grover search and Dürr--Høyer-style adaptive maximum-finding routines.

### Calibration and Analysis

Located in:

```text
src/calibration/
```

These scripts analyze how Grover depth, oracle threshold, marked-set size, and search budget affect performance.

### Simulation

Located in:

```text
src/simulation/
```

This includes portfolio-style simulations used to compare candidate selection strategies.

## Final Report

The full project writeup is included in the repository:

```text
UC_Denver_Spring_2026_ELEC_5679_Quantum_Algorithms_Final_Project.pdf
```

## Future Directions

Possible extensions include:

- improved adaptive Dürr--Høyer scheduling,
- learned-oracle geometry analysis,
- probabilistic models of marked-set size \(M\),
- search-aware VQC training objectives,
- soft or score-weighted quantum oracles,
- medical imaging search applications such as biopsy-site selection.

## Citation / Context

This project was completed as the final project for:

```text
UC Denver Spring 2026
ELEC 5679: Quantum Algorithms
```