#!/usr/bin/env bash
# The whole delivery study: checks -> tune the classical managers -> train six policies -> evaluate -> figures.
# Safe to stop (Ctrl-C) and start again: finished steps are skipped and training resumes from the last checkpoint.
#
# Where the simulation runs is read from results/delivery/backend.json (written by scripts/bench_backends.py):
#   GPU (MJX): the six runs train one after another, each with the whole GPU; tuning and evaluation use all CPU threads.
#   CPU:       three runs train side by side, CPU threads split between them.
#   ITERS=600 WS=3000 ./run_delivery.sh     ITERS = PPO updates per run, WS = warm-start steps (0 = from scratch)
set -e
cd "$(dirname "$0")"
unset PYTHONPATH; export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1      # no hidden thread pools fighting MuJoCo
. .venv/bin/activate
mkdir -p results/delivery runs
[ -f results/delivery/backend.json ] || python scripts/bench_backends.py
BACKEND=$(python -c "import json; print(json.load(open('results/delivery/backend.json'))['backend'])")
ITERS=${ITERS:-600}; WS=${WS:-3000}; NCPU=$(nproc)
if [ "$BACKEND" = "mjx" ]; then PARALLEL=${PARALLEL:-1}; else PARALLEL=${PARALLEL:-3}; fi
THREADS=${THREADS:-$(( NCPU / PARALLEL > 0 ? NCPU / PARALLEL : 1 ))}
echo "simulation backend: $BACKEND | $PARALLEL training run(s) at a time | $NCPU CPU threads"
[ -f results/delivery/d1_checks.json ] || python scripts/d1_checks.py 2>&1 | tee results/delivery/checks.log
[ -f results/delivery/scripted_tuned.json ] || python scripts/tune_scripted.py --threads "$NCPU" 2>&1 | tee results/delivery/tune.log

RUNS=(
  "full"                                    # CAP-Net: belief filter + thrust forecast, symmetric network
  "blind    --battery-obs none"             # battery-blind, robust by randomisation only (the CrazyMARL way)
  "voltage  --battery-obs voltage"          # raw filtered voltage and present headroom
  "belief   --battery-obs belief"           # belief filter, no forecast
  "history  --battery-obs history"          # voltage + 8 s of voltage / power history, no model
  "full_mlp --arch mlp"                     # same inputs as "full", plain network
)
run() { set -- $1; name=$1; shift
        python scripts/train_capnet.py --name "$name" --backend auto --iters "$ITERS" --warm-start "$WS" --threads "$THREADS" --resume "$@" >> "runs/$name.log" 2>&1 \
          && echo "finished $name" || echo "FAILED $name (see runs/$name.log)"; }
for spec in "${RUNS[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$PARALLEL" ]; do sleep 20; done
  name=${spec%% *}; echo "started $name  (follow: tail -f runs/$name.log)"
  run "$spec" &
  sleep 5
done
wait

# evaluation on the CPU reference simulator (C MuJoCo): classical managers, the six trained policies,
# and "full" as it was right after the warm start (imitation only)
mkdir -p runs/full_imitation_only && cp runs/full/warm_policy.npz runs/full_imitation_only/best_policy.npz 2>/dev/null || true
POL="classical"; for n in full blind voltage belief history full_mlp full_imitation_only; do [ -f runs/$n/best_policy.npz ] && POL="$POL runs/$n/best_policy.npz"; done
python scripts/eval_delivery.py --threads "$NCPU" --policies $POL 2>&1 | tee results/delivery/eval.log
python scripts/plots_delivery.py
echo "Done. Send back: results/delivery/summary.md, results/delivery/*.png, runs/*/log.csv, results/delivery/backend.json"
