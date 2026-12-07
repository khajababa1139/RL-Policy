"""Watch one flight in the MuJoCo viewer (needs a display).
Run:  python scripts/view.py --manager volt_curv --kind aged_soc --wind 0
Managers: eq | soc | volt | volt_curv | path/to/policy.pkl"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import mujoco, mujoco.viewer
from cfload import params, managers, ppo
from cfload.env import PairEnv, sample_scenarios

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manager", default="volt_curv"); ap.add_argument("--kind", default="aged_soc")
    ap.add_argument("--wind", type=float, default=0.0); ap.add_argument("--payload", type=float, default=None)
    ap.add_argument("--speedup", type=float, default=1.0)
    a = ap.parse_args()
    c = params.load()
    tuned = json.load(open("results/tuned.json")) if os.path.exists("results/tuned.json") else {}
    pol = ppo.load_policy(a.manager, c) if a.manager.endswith(".pkl") else managers.build(a.manager, c, tuned)
    env = PairEnv(1, seed=0, cfg=c, nthread=1, sampler=lambda k, rng: sample_scenarios(k, rng, c, a.kind, a.wind, a.payload))
    data = mujoco.MjData(env.sim.model)
    o = env.obs()
    with mujoco.viewer.launch_passive(env.sim.models[0], data) as v:
        v.cam.distance = 4.5; v.cam.elevation = -25; v.cam.lookat[:] = [0, 0, 0.9]
        while v.is_running():
            t0 = time.time()
            o, r, d, info = env.step(*pol(o, env), auto_reset=False)
            env.sim.to_data(0, data); v.sync()
            if int(env.t[0] * 10) % 10 == 0:
                print(f"t={env.t[0]:6.1f} s  share={env.s[0]:.2f}  speed={env.vref[0]:.2f} m/s  V={env.Vf[0].round(2)}  "
                      f"charge={env.soc[0].round(2)}  dist={env.dist[0]:.1f} m", flush=True)
            if d[0]:
                print("ended:", "crash" if info["crash"][0] else "landed (thrust limit)" if info["nohr"][0] else "landed (low battery)")
                time.sleep(2); break
            time.sleep(max(0.0, env.dt_mgr / a.speedup - (time.time() - t0)))
