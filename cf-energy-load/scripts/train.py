"""Phase 6: train an RL load manager with PPO.
Run:  python scripts/train.py --mode residual_curv --seed 0
Modes: scratch | residual_volt | residual_curv.  Checkpoints every few updates; rerun the same command to resume."""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cfload import params, managers, ppo

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="residual_curv", choices=["scratch", "residual_volt", "residual_curv"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=float, default=10e6, help="manager steps (10 Hz)")
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--horizon", type=int, default=128)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    c = params.load()
    tuned = json.load(open("results/tuned.json")) if os.path.exists("results/tuned.json") else {}
    base = None
    if a.mode == "residual_volt":
        base = dict(managers.DEFAULTS["volt"]); base.update(tuned.get("volt", {}))
    if a.mode == "residual_curv":
        base = dict(managers.DEFAULTS["volt_curv"]); base.update(tuned.get("volt_curv", {}))
    out = a.out or f"results/policies/{a.mode}_seed{a.seed}.pkl"
    print(f"training {a.mode} seed {a.seed}: {int(a.steps):,} manager steps, {a.envs} envs, base rule {base}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    logf = open(out.replace(".pkl", ".log"), "a")
    def log(s):
        print(s, flush=True)
        logf.write(s + "\n"); logf.flush()
    ppo.train(a.mode, steps=int(a.steps), n_envs=a.envs, horizon=a.horizon, seed=a.seed, out=out, base=base, cfg=c,
              nthread=a.threads, log=log)
    print("saved", out)
