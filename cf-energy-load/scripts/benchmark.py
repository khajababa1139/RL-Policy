"""Throughput of the vectorised environment. Run:  python scripts/benchmark.py [n_envs ...]"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from cfload.env import PairEnv

if __name__ == "__main__":
    sizes = [int(a) for a in sys.argv[1:]] or [16, 64, 128, 256]
    print(f"cpu threads available: {os.cpu_count()}")
    for n in sizes:
        env = PairEnv(n, seed=0)
        env.step(np.full(n, 0.5), np.full(n, 0.7))
        t0 = time.time(); k = 10
        for _ in range(k):
            env.step(np.full(n, 0.5), np.full(n, 0.7))
        dt = time.time() - t0
        mgr = k * n / dt
        print(f"n={n:5d}: {mgr:8.0f} manager steps/s  ({mgr * env.mdiv:10.0f} physics steps/s)  "
              f"-> 10 M manager steps in {1e7 / mgr / 3600:5.1f} h")
