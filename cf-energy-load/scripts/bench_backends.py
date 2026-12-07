"""Measure this machine and choose where the simulation runs.

    python scripts/bench_backends.py                 # measures CPU MuJoCo and (if JAX sees a GPU) MJX at several sizes
    python scripts/bench_backends.py --force mjx     # choose the GPU backend whatever the CPU figure is
    python scripts/bench_backends.py --hours 4       # allow up to 4 h per training run when choosing the GPU batch size

Writes results/delivery/backend.json, which scripts/train_capnet.py --backend auto and run_delivery.sh read.
"""
import sys, os, time, json, argparse, gc
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from cfload.ppo_torch import DEFAULTS

ITERS, T = DEFAULTS["iters"], DEFAULTS["horizon"]


def rate(env, steps, warm=3):
    rng = np.random.default_rng(0)
    for _ in range(warm): env.step(0.3 * rng.standard_normal((env.n, env.n_act)))
    t0 = time.time()
    for _ in range(steps): env.step(0.3 * rng.standard_normal((env.n, env.n_act)))
    return env.n * steps / (time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", choices=("cpu", "mjx"), default=None); ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--sizes", type=int, nargs="+", default=[4096, 8192, 16384, 32768]); ap.add_argument("--cpu-envs", type=int, default=2048)
    a = ap.parse_args()
    out = dict(cpu={}, mjx={}); ncpu = os.cpu_count() or 1
    from cfload.delivery import DeliveryEnv
    for th in sorted({ncpu, max(1, ncpu // 3)}, reverse=True):
        out["cpu"][th] = rate(DeliveryEnv(a.cpu_envs, seed=0, nthread=th), 20)
        print(f"CPU MuJoCo, {a.cpu_envs} environments, {th:2d} threads: {out['cpu'][th]:9,.0f} policy steps/s", flush=True)
    par = min(3, ncpu); cpu_total = max(out["cpu"][ncpu], par * out["cpu"][max(1, ncpu // 3)] if ncpu >= 6 else 0)
    print(f"CPU, {par} training runs side by side: about {cpu_total:,.0f} policy steps/s in total")
    gpu = False
    try:
        from cfload.mjx_env import MjxDeliveryEnv, on_gpu
        import jax
        gpu = on_gpu(); print("JAX devices:", jax.devices())
    except Exception as e:
        print("MJX not available:", repr(e)[:200])
    if gpu or a.force == "mjx":
        for n in a.sizes:
            try:
                t0 = time.time(); env = MjxDeliveryEnv(n, seed=0); r = rate(env, 10); out["mjx"][n] = r
                print(f"GPU MJX, {n:6d} environments: {r:9,.0f} policy steps/s   (build + compile {time.time() - t0 - n * 10 / r:.0f} s)", flush=True)
                del env; gc.collect()
            except Exception as e:
                print(f"GPU MJX, {n} environments: failed ({repr(e)[:160]})"); break
    else:
        print("JAX sees no GPU, so MJX is not measured. Install the GPU build:  pip install 'jax[cuda13]==0.12.1'  (or cuda12), then run this again.")
    best = max(out["mjx"].values()) if out["mjx"] else 0.0
    backend = a.force or ("mjx" if best > cpu_total else "cpu")
    res = dict(backend=backend, cpu_steps_per_s=out["cpu"], cpu_parallel_total=cpu_total, mjx_steps_per_s=out["mjx"])
    if backend == "mjx" and out["mjx"]:
        hours = {n: ITERS * n * T / r / 3600 for n, r in out["mjx"].items()}
        ok = [n for n in hours if hours[n] <= a.hours]
        res["envs"] = max(ok) if ok else min(hours)             # the largest batch that still fits the time budget
        res["hours_per_run"] = hours[res["envs"]]
        print(f"\nchosen: GPU (MJX), {res['envs']} environments: {ITERS} updates = {ITERS * res['envs'] * T / 1e6:,.0f} M steps = about {res['hours_per_run']:.1f} h per run, "
              f"{6 * res['hours_per_run']:.0f} h for the six runs one after another")
    else:
        res["envs"] = DEFAULTS["n_envs"]; h = ITERS * res["envs"] * T / max(cpu_total, 1) / 3600
        print(f"\nchosen: CPU, {res['envs']} environments, {par} runs at a time: about {6 * h:.0f} h for the six runs")
    os.makedirs("results/delivery", exist_ok=True)
    json.dump(res, open("results/delivery/backend.json", "w"), indent=1)
    print("wrote results/delivery/backend.json")
