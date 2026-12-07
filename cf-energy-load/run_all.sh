#!/usr/bin/env bash
# Full pipeline on the laptop. Safe to interrupt: training resumes from its checkpoints when rerun.
set -e
cd "$(dirname "$0")"
unset PYTHONPATH                     # keep a sourced ROS 2 workspace out of this environment
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
. .venv/bin/activate
python scripts/benchmark.py 64 256 512
python scripts/p1_single_drone.py
python scripts/p2_pair.py
python scripts/p3_flight.py
python scripts/tune_rules.py --n 128 --grid full
python scripts/evaluate.py --quick          # rules only: look at results/summary.md before training
for seed in 0 1; do
  for mode in residual_curv residual_volt scratch; do
    python scripts/train.py --mode $mode --seed $seed --steps 10e6
  done
done
python scripts/evaluate.py
python scripts/plots.py
