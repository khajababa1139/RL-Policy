"""Watch one delivery mission in the MuJoCo viewer (needs a display).
    python scripts/view_delivery.py --policy classical --kind aged --wind 3
    python scripts/view_delivery.py --policy runs/full/best_policy.npz --kind aged_soc
Policies: classical | equal | path/to/policy.npz        Kinds: matched | soc | aged | aged_soc | random"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import mujoco, mujoco.viewer
from cfload import params
from cfload.delivery import DeliveryEnv, sample_delivery
from cfload.scripted import Scripted
from cfload.capnet import NumpyPolicy
from cfload.ppo_torch import scripted_from_file

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="classical"); ap.add_argument("--kind", default="aged")
    ap.add_argument("--wind", type=float, default=0.0); ap.add_argument("--speedup", type=float, default=1.0); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    c = params.load_delivery()
    if a.policy.endswith(".npz"):
        pol = NumpyPolicy(a.policy); bo = pol.battery_obs
    else:
        pol = scripted_from_file() if a.policy == "classical" else Scripted(share="equal"); bo = "forecast"
    env = DeliveryEnv(1, seed=a.seed, cfg=c, nthread=1, battery_obs=bo,
                      sampler=lambda k, rng: sample_delivery(k, rng, c, a.kind, None if a.kind == "random" else a.wind))
    data = mujoco.MjData(env.sim.models[0]); gid = env.sim.models[0].body("goal").mocapid[0]
    o = env.obs(); i = 0
    with mujoco.viewer.launch_passive(env.sim.models[0], data) as v:
        v.cam.distance = 4.5; v.cam.elevation = -25; v.cam.lookat[:] = [0, 0, 0.5]
        while v.is_running():
            t0 = time.time()
            o, r, d, info = env.step(pol(o, env), auto_reset=False)
            env.sim.to_data(0, data); data.mocap_pos[gid, :2] = env.goal[0]; mujoco.mj_forward(env.sim.models[0], data); v.sync()
            if i % 12 == 0:
                tm = env.team
                print(f"t={env.t[0]:6.1f} s  deliveries={env.trips[0]:2d}  V={env.Vf[0].round(2)}  charge={env.soc[0].round(2)} (estimate {tm.belief.z[0].round(2)})  "
                      f"cable angles={np.rad2deg(tm.beta[0]).round(0)} deg  thrust margin={env.hr[0].round(2)} N", flush=True)
            i += 1
            if d[0]:
                print("mission ended:", [k for k in ("stopped", "safe_end", "fail_air", "crash", "timeout") if info[k][0]][0], f"after {env.trips[0]} deliveries")
                time.sleep(2); break
            time.sleep(max(0.0, env.dt_p / a.speedup - (time.time() - t0)))
