#!/usr/bin/env bash
# One-time setup on the training machine (Linux, Python 3.10 or newer, NVIDIA GPU).
#   ./hpc_setup.sh              CUDA 13 builds (default)        CUDA=12 ./hpc_setup.sh    CUDA 12 builds
set -e
cd "$(dirname "$0")"
unset PYTHONPATH                                  # keep ROS (if sourced) out of this environment
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
CUDA=${CUDA:-13}
python3 -m venv .venv || { echo "python3-venv is missing: sudo apt install python3-venv"; exit 1; }
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-train.txt
pip install "mujoco-mjx==3.17.0" "jax[cuda${CUDA}]==0.12.1" || echo "GPU build of JAX did not install; the CPU backend still works"
python - <<'PY'
import mujoco, torch
print("mujoco", mujoco.__version__, "| torch", torch.__version__, "| torch sees GPU:", torch.cuda.is_available())
try:
    import jax; print("jax", jax.__version__, "| jax devices:", jax.devices())
except Exception as e:
    print("jax problem:", e)
PY
python -m pytest -q tests
python scripts/bench_backends.py
echo
echo "If 'torch sees GPU: False' or the jax devices list shows only CpuDevice: the installed builds do not match the driver."
echo "Run nvidia-smi for the CUDA version, then  CUDA=12 ./hpc_setup.sh  (or 13)."
echo "Next:  ./run_delivery.sh      (inside tmux or screen; it runs for many hours and can be stopped and restarted)"
