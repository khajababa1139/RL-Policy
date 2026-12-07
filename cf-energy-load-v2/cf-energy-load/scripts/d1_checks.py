"""Delivery simulation checks with a scripted manager (no learning involved).
Run:  python scripts/d1_checks.py [--fast]"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from cfload import params
from cfload.delivery import DeliveryEnv, sample_delivery, rollout_delivery
from cfload.scripted import Scripted
from cfload.team import static_share


def one_leg(c, n=4, wind=0.0):
    """Pick up, cross the pit, set down: time, accuracy, touchdown speed."""
    env = DeliveryEnv(n, seed=1, cfg=c, sampler=lambda k, rng: sample_delivery(k, rng, c, "matched", wind))
    pol = Scripted(share="equal"); o = env.obs()
    t_del = np.full(n, np.nan); err = np.full(n, np.nan); vtd = np.zeros(n); ok = np.ones(n, bool)
    for i in range(700):
        goal = env.goal.copy(); g_prev = env.g_prev.copy(); vz = env.vL[:, 2].copy()
        o, r, d, info = env.step(pol(o, env), auto_reset=False)
        td = (env.pL[:, 2] < env.zg) & ~g_prev & env.armed
        vtd = np.where(td, np.maximum(vtd, -vz), vtd)
        new = info["delivered"] & np.isnan(t_del)
        t_del[new] = env.t[new]; err[new] = np.linalg.norm(env.pL[new, :2] - goal[new], axis=1)
        ok &= ~info["crash"] & ~info["fail_air"]
        if not np.isnan(t_del).any(): break
    return dict(delivered=int((~np.isnan(t_del)).sum()), of=n, leg_time_s=float(np.nanmean(t_del)), set_down_error_cm=float(np.nanmean(err) * 100),
                touchdown_speed=float(vtd.mean()), no_failure=bool(ok.all()))


def share_from_angles(c):
    """Hover with the load at fixed cable angles: measured tension share against the static formula."""
    out = {}
    for b0, b1 in ((30, 30), (20, 35), (20, 45), (40, 20)):
        env = DeliveryEnv(1, seed=0, cfg=c, sampler=lambda k, rng: sample_delivery(k, rng, c, "matched", 0.0))
        beta = np.deg2rad([[b0, b1]]); meas = []
        for i in range(300):
            v = np.array([[0, 0, 0.3 if env.pL[0, 2] < 0.3 else 0.0]])
            env.step(env.team.encode(v, np.zeros(1), beta, np.zeros(1, bool)), auto_reset=False)
            if i > 230: meas.append(env.tensions()[1][0])
        out[f"{b0}/{b1}"] = dict(expected=float(static_share(beta)[0]), measured=float(np.nanmean(meas)),
                                 heights=env.p[0, :, 2].round(3).tolist(), separation=float(np.linalg.norm(env.p[0, 0, :2] - env.p[0, 1, :2])))
    return out


def belief_accuracy(c, n=32):
    """Belief filter against the true (hidden) pack state on random packs while flying legs."""
    env = DeliveryEnv(n, seed=5, cfg=c); pol = Scripted(share="voltage"); o = env.obs(); rows = {}
    for i in range(1, 501):
        o, r, d, info = env.step(pol(o, env), auto_reset=True)
        if i in (25, 125, 250, 500):
            rows[f"{i * env.dt_p:.0f}s"] = dict(zip(("soc_abs_err", "r_abs_err_ohm"), np.round(env.belief_error(), 4).tolist()))
    return rows


def full_missions(c, n=8):
    out = {}
    for kind in ("matched", "aged"):
        for share in ("equal", "voltage"):
            r = rollout_delivery(Scripted(share=share), kind, 0.0, n=n, seed=3, cfg=c)
            out[f"{kind}/{share}"] = dict(deliveries=float(r["trips"].mean()), flight_s=float(r["t"].mean()), stopped=float(r["stopped"].mean()),
                                          safe_end=float(r["safe_end"].mean()), fail_air=float(r["fail_air"].mean()), crash=float(r["crash"].mean()),
                                          v_min=float(r["vmin"].mean()))
    return out


if __name__ == "__main__":
    c = params.load_delivery(); t0 = time.time(); out = {}
    out["one_leg"] = one_leg(c); print("one leg, no wind:", out["one_leg"], flush=True)
    out["one_leg_wind4"] = one_leg(c, wind=4.0); print("one leg, 4 m/s jet:", out["one_leg_wind4"], flush=True)
    out["share"] = share_from_angles(c)
    for k, v in out["share"].items(): print("cable angles", k, v, flush=True)
    out["belief"] = belief_accuracy(c); print("belief filter:", out["belief"], flush=True)
    if "--fast" not in sys.argv:
        out["missions"] = full_missions(c)
        for k, v in out["missions"].items(): print(k, {a: round(b, 2) for a, b in v.items()}, flush=True)
    os.makedirs("results/delivery", exist_ok=True)
    json.dump(out, open("results/delivery/d1_checks.json", "w"), indent=1)
    print(f"done in {time.time() - t0:.0f} s")
