"""Phase 1 checks for the single drone. Run:  python scripts/p1_single_drone.py [--fast]"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from cfload import params, path as pth
from cfload.single import SingleDrone, G


def hover_power(c):
    d = SingleDrone(1, c)
    for _ in range(1500):
        d.step(np.array([[0, 0, 1.0]]))
    m = params.drone_mass(c)
    P_formula = c["power"]["p0"] + 4 * c["power"]["k_motor"] * (m * G / 4) ** 1.5
    return dict(thrust=float(d.fm.sum()), weight=m * G, power=float(d.P[0]), power_formula=P_formula,
                current=float(d.I[0]), voltage=float(d.V[0]), z_err=float(abs(d.p[0, 2] - 1.0)))


def endurance(c, stride=1):
    """Hover until the filtered loaded voltage reaches the cut-off."""
    d = SingleDrone(1, c)
    ref = np.array([[0, 0, 1.0]])
    while d.Vf[0] > c["battery"]["v_cut"] and d.soc[0] > c["battery"]["soc_min"] and d.t < 1500 and d.p[0, 2] > 0.5:
        d.step(ref)
    return dict(minutes=d.t / 60, soc_end=float(d.soc[0]), v_end=float(d.Vf[0]))


def step_response(c):
    d = SingleDrone(1, c)
    for _ in range(500):
        d.step(np.array([[0, 0, 1.0]]))
    tgt = np.array([[0.5, 0, 1.0]]); xs = []
    for _ in range(2000):
        d.step(tgt); xs.append(d.p[0, 0])
    xs = np.array(xs); t = np.arange(len(xs)) * d.dt
    outside = np.abs(xs - 0.5) > 0.025
    settle = float(t[np.nonzero(outside)[0][-1]] + d.dt) if outside.any() else 0.0
    return dict(settle_s=settle, overshoot_pct=float(max(xs.max() - 0.5, 0) / 0.5 * 100))


def figure_eight(c, speed=0.8, T=30.0):
    d = SingleDrone(1, c)
    th = 0.0; err = []
    r, d1, d2 = pth.ref(np.array([th]), c)
    d.sim.qpos[:, 0:3] = r
    v = 0.0
    for i in range(int(T / d.dt)):
        v = min(speed, v + 0.5 * d.dt)
        r, d1, d2 = pth.ref(np.array([th]), c)
        thd = v / np.linalg.norm(d1, axis=-1)
        d.step(r, d1 * thd[:, None], d2 * (thd ** 2)[:, None])
        th += float(thd[0]) * d.dt
        if i * d.dt > 5:
            err.append(np.linalg.norm(d.p[0] - r[0]))
    return dict(rms_cm=float(np.sqrt(np.mean(np.square(err))) * 100), max_cm=float(np.max(err) * 100))


if __name__ == "__main__":
    c = params.load()
    out = {}
    t0 = time.time()
    out["hover_47g"] = hover_power(c)
    out["step"] = step_response(c)
    out["figure_eight_0.8"] = figure_eight(c)
    if "--fast" not in sys.argv:
        c37 = params.load(**{"drone.marker_mass": 1e-6, "drone.marker_inertia": [1e-9, 1e-9, 1e-9]})
        out["endurance_37g_single_pack"] = endurance(c37)
        out["endurance_47g"] = endurance(c)
    for k, v in out.items():
        print(k, {a: round(b, 3) for a, b in v.items()})
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/p1_single_drone.json", "w"), indent=1)
    print(f"done in {time.time() - t0:.0f} s -> results/p1_single_drone.json")
