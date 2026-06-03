#!/bin/bash

BASE="/scratch90/chris_/qc2026_final_proj"

mkdir -p $BASE/src/data
mkdir -p $BASE/src/model
mkdir -p $BASE/src/oracles
mkdir -p $BASE/src/search
mkdir -p $BASE/src/policies
mkdir -p $BASE/src/calibration
mkdir -p $BASE/src/simulation
mkdir -p $BASE/src/experiments

mkdir -p $BASE/data

mkdir -p $BASE/results/random
mkdir -p $BASE/results/argmax
mkdir -p $BASE/results/grover
mkdir -p $BASE/results/durr_hoyer
mkdir -p $BASE/results/combined

# Drop empty __init__.py files so src subdirs are importable as packages
for dir in src/data src/model src/oracles src/search src/policies src/calibration src/simulation src/experiments; do
    touch $BASE/$dir/__init__.py
done

echo "Directory structure created at $BASE"