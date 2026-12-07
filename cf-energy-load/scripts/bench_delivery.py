"""How fast is this machine on the delivery simulation, and how long will a training run take?
    python scripts/bench_delivery.py [--envs 2048] [--threads N]"""
import sys, os, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from cfload.delivery import DeliveryEnv
from cfload.ppo_torch import DEFAULTS

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--envs", type=int, default=DEFAULTS["n_envs"]); ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--steps", type=int, default=30)
    a = ap.parse_args()
    env = DeliveryEnv(a.envs, seed=0, nthread=a.threads); rng = np.random.default_rng(0)
    for _ in range(3): env.step(0.3 * rng.standard_normal((a.envs, env.n_act)))
    t0 = time.time()
    for _ in range(a.steps): env.step(0.3 * rng.standard_normal((a.envs, env.n_act)))
    sps = a.envs * a.steps / (time.time() - t0)
    total = DEFAULTS["n_envs"] * DEFAULTS["horizon"] * DEFAULTS["iters"]
    print(f"{a.envs} environments: {sps:,.0f} policy steps/s  ({sps * env.pdiv:,.0f} physics steps/s)")
    print(f"one default training run = {total / 1e6:.0f} M policy steps = about {total / sps / 3600 * 1.1:.1f} h on this machine (network updates add ~10 %)")
    try:
        import torch
        print("PyTorch", torch.__version__, "| CUDA available:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "networks will run on the CPU")
    except Exception as e:
        print("PyTorch problem:", e)
