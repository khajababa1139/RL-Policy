#!/usr/bin/env bash
# One-time setup on the training machine (Linux, Python 3.10 or newer, NVIDIA GPU optional).
set -e
cd "$(dirname "$0")"
unset PYTHONPATH                                  # keep ROS (if sourced) out of this environment
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python3 -m venv .venv || { echo "python3-venv is missing: sudo apt install python3-venv"; exit 1; }
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-train.txt
python -c "import mujoco, torch; print('mujoco', mujoco.__version__, '| torch', torch.__version__, '| CUDA', torch.cuda.is_available())"
python -m pytest -q tests
python scripts/bench_delivery.py
echo
echo "If 'CUDA False' is printed on a machine with an NVIDIA GPU, the installed PyTorch build does not match the driver:"
echo "run nvidia-smi, then install the matching build from https://pytorch.org/get-started/locally/ inside .venv."
echo "Training also works on the CPU (the physics is on the CPU either way); only the network updates get slower."
echo "Next:  ./run_delivery.sh      (inside tmux or screen, it runs for many hours and can be stopped and restarted)"
