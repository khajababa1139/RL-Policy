#!/usr/bin/env bash
# The whole delivery study: checks -> tune the classical managers -> train six policies -> evaluate -> figures.
# Safe to stop (Ctrl-C) and start again: finished steps are skipped and training resumes from the last checkpoint.
#   ITERS=600 WS=3000 ./run_delivery.sh         ITERS = PPO updates per run, WS = warm-start steps (0 = from scratch)
set -e
cd "$(dirname "$0")"
unset PYTHONPATH; export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
. .venv/bin/activate
ITERS=${ITERS:-600}; WS=${WS:-3000}
mkdir -p results/delivery runs
[ -f results/delivery/d1_checks.json ] || python scripts/d1_checks.py 2>&1 | tee results/delivery/checks.log
[ -f results/delivery/scripted_tuned.json ] || python scripts/tune_scripted.py 2>&1 | tee results/delivery/tune.log
run() { name=$1; shift; python scripts/train_capnet.py --name "$name" --iters "$ITERS" --warm-start "$WS" --resume "$@" 2>&1 | tee -a "runs/$name.log"; }
run full                                    # CAP-Net: belief filter + thrust forecast, symmetric network
run blind    --battery-obs none             # battery-blind, robust by randomisation only (the CrazyMARL way)
run voltage  --battery-obs voltage          # raw filtered voltage and present headroom
run belief   --battery-obs belief           # belief filter, no forecast
run history  --battery-obs history          # voltage + 8 s of voltage / power history, no model
run full_mlp --arch mlp                     # same inputs as "full", plain network
# evaluation: classical managers, the six trained policies, and "full" as it was right after the warm start (imitation only)
mkdir -p runs/full_imitation_only && cp runs/full/warm_policy.npz runs/full_imitation_only/best_policy.npz 2>/dev/null || true
POL="classical"; for n in full blind voltage belief history full_mlp full_imitation_only; do [ -f runs/$n/best_policy.npz ] && POL="$POL runs/$n/best_policy.npz"; done
python scripts/eval_delivery.py --policies $POL 2>&1 | tee results/delivery/eval.log
python scripts/plots_delivery.py
echo "Done. Send back: results/delivery/summary.md, results/delivery/*.png, runs/*/log.csv"
