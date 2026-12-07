#!/usr/bin/env bash
# One-time setup on Ubuntu 22.04 (Python 3.10). No GPU or CUDA is needed for this stage.
set -e
cd "$(dirname "$0")"
# A sourced ROS 2 workspace puts its Python packages on PYTHONPATH, and pytest then tries to load
# ROS's launch_testing plugin, which fails. Keep ROS out of this project's environment.
unset PYTHONPATH
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python3 -m venv .venv || { echo "python3-venv is missing: sudo apt install python3-venv"; exit 1; }
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -c "import mujoco; print('mujoco', mujoco.__version__)"
python -m pytest -q tests
echo
echo "Setup finished. Activate the environment with:  source .venv/bin/activate"
