"""Fly an exported policy in the simulator THROUGH the ground-station code path, and check that the ground-station
core produces exactly the set-points the simulator's own copy produces from the same measurements.

    python deploy/sim_in_the_loop.py runs/full/best_policy.npz [--kind aged] [--wind 3.0]
"""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from cfload import params
from cfload.delivery import DeliveryEnv, sample_delivery
from deploy.core import GroundStationCore


def fly(policy_path, kind="matched", wind=0.0, seed=0, max_steps=6000, verbose=True):
    c = params.load_delivery()
    env = DeliveryEnv(1, seed=seed, cfg=c, sampler=lambda k, rng: sample_delivery(k, rng, c, kind, wind))
    core = GroundStationCore(policy_path, c)
    env.team.battery_obs = core.policy.battery_obs
    core.reset(env.p[0], env.pL[0], env.Vt[0])
    worst = [0.0]

    def tap(dt, pLm, vLm, grounded, p_sp, v_sp, a_sp):            # called by the simulator at every set-point tick
        p, v, a = core.setpoint_tick(dt, pLm[0], vLm[0], grounded[0])
        worst[0] = max(worst[0], np.abs(p - p_sp[0]).max(), np.abs(v - v_sp[0]).max(), np.abs(a - a_sp[0]).max())
    env.tap = tap
    m = {k: v[0] for k, v in env.m.items()}
    for i in range(max_steps):
        a, dbg = core.policy_tick(m)
        o, r, d, info = env.step(a[None], auto_reset=False)
        m = {k: v[0] for k, v in env.m.items()}
        if verbose and i % 125 == 0:
            print(f"t {env.t[0]:6.1f} s  deliveries {env.trips[0]:2d}  payload {env.pL[0].round(2)}  V {env.Vf[0].round(2)}  "
                  f"charge est {dbg['soc_est'].round(2)} true {env.soc[0].round(2)}  cable angles {dbg['cable_angle_deg'].round(0)}")
        if d[0]:
            end = [k for k in ("stopped", "safe_end", "fail_air", "crash", "timeout") if info[k][0]][0]
            if verbose: print(f"mission ended: {end} after {env.t[0]:.0f} s, {env.trips[0]} deliveries")
            return dict(end=end, deliveries=int(env.trips[0]), mismatch=worst[0])
    return dict(end="running", deliveries=int(env.trips[0]), mismatch=worst[0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("policy"); ap.add_argument("--kind", default="matched"); ap.add_argument("--wind", type=float, default=0.0)
    a = ap.parse_args()
    r = fly(a.policy, a.kind, a.wind)
    print(f"largest difference between ground-station and simulator set-points: {r['mismatch']:.2e}  ({'OK' if r['mismatch'] < 1e-9 else 'MISMATCH'})")
