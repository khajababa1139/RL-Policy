"""Train one delivery policy.

    python scripts/train_capnet.py --name full                              # CAP-Net, belief + forecast
    python scripts/train_capnet.py --name blind    --battery-obs none       # battery-blind (CrazyMARL-style robustness only)
    python scripts/train_capnet.py --name voltage  --battery-obs voltage    # raw filtered voltage only
    python scripts/train_capnet.py --name history  --battery-obs history    # voltage + 8 s voltage/power history
    python scripts/train_capnet.py --name belief   --battery-obs belief     # belief filter without the forecast
    python scripts/train_capnet.py --name full_mlp --arch mlp               # same inputs, plain network
    add --warm-start 3000 to start from an imitation of the classical manager;  --resume continues a stopped run
"""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cfload.ppo_torch import train, DEFAULTS, export_numpy
from cfload.team import BATTERY_OBS

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--battery-obs", default="forecast", choices=BATTERY_OBS)
    ap.add_argument("--arch", default="equiv", choices=("equiv", "mlp"))
    ap.add_argument("--iters", type=int, default=DEFAULTS["iters"])
    ap.add_argument("--envs", type=int, default=DEFAULTS["n_envs"])
    ap.add_argument("--horizon", type=int, default=DEFAULTS["horizon"])
    ap.add_argument("--warm-start", type=int, default=0, help="policy steps of classical-manager data to imitate first (0 = from scratch)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--lr", type=float, default=None, help="default 3e-4 from scratch, 1e-4 after a warm start")
    ap.add_argument("--minibatches", type=int, default=DEFAULTS["minibatches"])
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    out = os.path.join("runs", a.name)
    train(out, battery_obs=a.battery_obs, arch=a.arch, iters=a.iters, n_envs=a.envs, horizon=a.horizon, warm_start=a.warm_start,
          log_std0=-2.3 if a.warm_start else DEFAULTS["log_std0"], seed=a.seed, nthread=a.threads, device=a.device,
          lr=a.lr if a.lr is not None else (1e-4 if a.warm_start else DEFAULTS["lr"]), kl_stop=0.015 if a.warm_start else DEFAULTS["kl_stop"],
          clip=0.1 if a.warm_start else DEFAULTS["clip"],
          minibatches=a.minibatches, resume=a.resume)
    for ck in ("ckpt.pt", "best.pt", "warm.pt"):
        if os.path.exists(os.path.join(out, ck)):
            export_numpy(os.path.join(out, ck), os.path.join(out, ck.replace(".pt", "_policy.npz")))
    print("saved", out)
