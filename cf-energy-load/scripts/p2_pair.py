"""Phase 2 checks for the two-drone + payload system. Run:  python scripts/p2_pair.py [--fast]"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from cfload import params, battery
from cfload.env import PairEnv, sample_scenarios, rollout

HOVER = {"manager.v_min": 0.0}


def make(c, n=1, kind="matched", wind=0.0, payload=None, seed=0):
    return PairEnv(n, seed=seed, sampler=lambda k, rng: sample_scenarios(k, rng, c, kind, wind, payload), cfg=c)


def hover(c, push=True):
    env = make(c)
    e = []; done_any = False
    for i in range(120):
        if push and i == 40:
            env.sim.qvel[:, 12:15] += np.array([0.6, 0.4, 0.0])      # shove the payload
        o, r, d, info = env.step(np.full(1, 0.5), np.zeros(1), auto_reset=False)
        done_any |= bool(d[0])
        e.append(float(np.linalg.norm(env.eL[0])))
    e = np.array(e)
    return dict(rms_before_push_cm=float(np.sqrt(np.mean(e[20:40] ** 2)) * 100), peak_after_push_cm=float(e[40:].max() * 100),
                rms_last_3s_cm=float(np.sqrt(np.mean(e[-30:] ** 2)) * 100), terminated=done_any)


def share_test(c, shares=(0.3, 0.5, 0.7)):
    out = {}
    for s in shares:
        env = make(c)
        meas = []
        for i in range(100):
            env.step(np.full(1, s), np.zeros(1), auto_reset=False)
            if i >= 70:
                meas.append(env.tensions()[1][0])
        out[str(s)] = dict(measured=float(np.mean(meas)), thrust=env.fm[0].sum(-1).round(3).tolist(),
                           height=env.p[0, :, 2].round(3).tolist())
    return out


def figure_eight(c, speeds=(0.6, 0.8, 1.0, 1.2), T=40.0):
    out = {}
    for v in speeds:
        env = make(c)
        e = []; ended = None
        for i in range(int(T / env.dt_mgr)):
            o, r, d, info = env.step(np.full(1, 0.5), np.full(1, v), auto_reset=False)
            if i * env.dt_mgr > 6:
                e.append(float(np.linalg.norm(env.eL[0])))
            if d[0]:
                ended = "crash" if info["crash"][0] else "landed"; break
        out[str(v)] = dict(rms_cm=float(np.sqrt(np.mean(np.square(e))) * 100) if e else None,
                           max_cm=float(np.max(e) * 100) if e else None, ended=ended, sat_s=float(env.sat_time[0]))
    return out


def payload_sweep(c, masses=(0.030, 0.040, 0.050, 0.060)):
    """Hover with equal share until the supervisor lands the team; thrust margin at full and 50 % charge."""
    out = {}
    eq = lambda o, env: (np.full(env.n, 0.5), np.zeros(env.n))
    for m in masses:
        res = rollout(eq, "matched", 0.0, payload=m, n=1, cfg=c)
        row = dict(hover_min=float(res["t"][0] / 60), soc_end=float(res["soc_end"][0].min()), crash=bool(res["crash"][0]),
                   ended_by_thrust_limit=bool(res["nohr"][0]))
        for z in (1.0, 0.5):
            c2 = params.load(**HOVER); env = PairEnv(1, cfg=c2, sampler=lambda k, rng: dict(
                sample_scenarios(k, rng, c2, "matched", 0.0, m), z0=np.full((k, 2), z)))
            for _ in range(20):
                env.step(np.full(1, 0.5), np.zeros(1), auto_reset=False)
            Tmax = 4 * battery.f_motor_max(env.Vt[0], c2); need = env.fm[0].sum(-1)
            row[f"margin_pct_soc{int(z*100)}"] = float(((Tmax - need) / Tmax).min() * 100)
            row[f"voltage_soc{int(z*100)}"] = float(env.Vt[0].min())
        out[f"{int(round(m*1000))}g"] = row
    return out


if __name__ == "__main__":
    c = params.load(**HOVER)
    t0 = time.time(); out = {}
    out["hover"] = hover(c); print("hover", out["hover"], flush=True)
    out["share"] = share_test(c); print("share", out["share"], flush=True)
    out["figure_eight"] = figure_eight(c); print("figure_eight", out["figure_eight"], flush=True)
    if "--fast" not in sys.argv:
        out["payload_sweep"] = payload_sweep(c)
        for k, v in out["payload_sweep"].items():
            print(k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in v.items()}, flush=True)
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/p2_pair.json", "w"), indent=1)
    print(f"done in {time.time() - t0:.0f} s -> results/p2_pair.json")
