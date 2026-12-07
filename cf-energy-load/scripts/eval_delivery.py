"""Compare policies on identical missions (same packs, payload, wind, start and goal for every policy).

    python scripts/eval_delivery.py --policies classical runs/full/best_policy.npz runs/blind/best_policy.npz
    python scripts/eval_delivery.py --policies classical --quick

"classical" adds the tuned classical managers (run scripts/tune_scripted.py first; otherwise defaults are used).
A mission = repeated delivery legs on one charge until the team stops or a pack gives out.
Writes results/delivery/eval.json and results/delivery/summary.md.
"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from cfload import params
from cfload.delivery import rollout_delivery, KINDS
from cfload.scripted import Scripted
from cfload.capnet import NumpyPolicy

KIND_LABEL = dict(matched="matched packs", soc="one pack at 70 % charge", aged="one aged pack", aged_soc="aged pack full, healthy at 75 %",
                  random="training distribution")
CLASSICAL = dict(equal=("Classical: equal share", dict(share="equal", stop_margin=0.12)),
                 voltage_simple=("Classical: voltage share, voltage stop", dict(share="voltage", stop="voltage", v_stop=3.25)),
                 voltage=("Classical: voltage share, forecast stop", dict(share="voltage", stop_margin=0.12)))


def build(specs):
    out = []
    tuned = json.load(open("results/delivery/scripted_tuned.json")) if os.path.exists("results/delivery/scripted_tuned.json") else {}
    for s in specs:
        if s == "classical":
            for k, (label, p) in CLASSICAL.items():
                p = tuned[k]["params"] if k in tuned else p
                out.append(dict(key=k, label=label + ("" if k in tuned else " (untuned)"), make=lambda p=p: Scripted(**p), battery_obs="forecast", classical=True))
        else:
            pol = NumpyPolicy(s)
            name = os.path.basename(os.path.dirname(os.path.abspath(s))) or s
            out.append(dict(key=name, label=f"Learned: {name} ({pol.arch}, battery input: {pol.battery_obs})", make=lambda pol=pol: pol,
                            battery_obs=pol.battery_obs, classical=False))
    return out


def boot(d, rng, n=4000):
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", nargs="+", default=["classical"])
    ap.add_argument("--missions", type=int, default=64); ap.add_argument("--winds", type=float, nargs="+", default=[0.0, 3.0])
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    if a.quick: a.missions = 8
    c = params.load_delivery(); pols = build(a.policies); rng = np.random.default_rng(0)
    conds = [(k, w) for k in KINDS for w in a.winds] + [("random", None)]
    R = {}; t0 = time.time()
    for ci, (kind, w) in enumerate(conds):
        for p in pols:
            r = rollout_delivery(p["make"](), kind, w, n=a.missions, seed=500 + ci, cfg=c, nthread=a.threads, battery_obs=p["battery_obs"])
            R[(p["key"], kind, w)] = dict(trips=r["trips"].astype(float), ret=r["ret"], fail=(r["fail_air"] | r["crash"]).astype(float),
                                          stopped=r["stopped"].astype(float), vmin=r["vmin"], sat=r["sat_time"], t=r["t"])
            x = R[(p["key"], kind, w)]
            print(f"{kind:9s} wind {'mix' if w is None else w:>3}  {p['label'][:52]:52s} deliveries {x['trips'].mean():5.1f}  failed missions {x['fail'].mean():.2f}  return {x['ret'].mean():7.1f}  [{time.time() - t0:.0f} s]", flush=True)
    # reference = the classical manager with the highest return on the training distribution
    cl = [p for p in pols if p["classical"]]
    ref = max(cl, key=lambda p: R[(p["key"], "random", None)]["ret"].mean()) if cl else pols[0]
    L = ["# Delivery study: simulated results", "",
         f"MuJoCo simulation, {a.missions} missions per row, identical missions for every policy. Battery, thrust and wind parameters are assumed "
         "values (see docs/METHOD_v2_delivery.md), not measurements. One mission = one charge.", "",
         f"Reference for the differences: **{ref['label']}** (highest return among the classical managers on the training distribution).", ""]
    J = {}
    for kind, w in conds:
        L += [f"## {KIND_LABEL[kind]}" + ("" if w is None else f", wind {w:g} m/s" if w > 0 else ", no wind"), "",
              "| Policy | Deliveries per charge | Failed missions | Stopped by own decision | Lowest voltage (V) | Time at thrust limit (s) | Deliveries vs reference (95 % interval) |",
              "|---|---|---|---|---|---|---|"]
        for p in pols:
            x = R[(p["key"], kind, w)]; rx = R[(ref["key"], kind, w)]
            m, lo, hi = boot(x["trips"] - rx["trips"], rng)
            diff = "reference" if p is ref else f"{m:+.1f} ({lo:+.1f} to {hi:+.1f})"
            L.append(f"| {p['label']} | {x['trips'].mean():.1f} | {100 * x['fail'].mean():.0f} % | {100 * x['stopped'].mean():.0f} % | {x['vmin'].mean():.2f} | {x['sat'].mean():.1f} | {diff} |")
            J[f"{p['key']}|{kind}|{w}"] = dict(deliveries=float(x["trips"].mean()), failed=float(x["fail"].mean()), stopped=float(x["stopped"].mean()),
                                              ret=float(x["ret"].mean()), vmin=float(x["vmin"].mean()), sat_time=float(x["sat"].mean()),
                                              mission_s=float(x["t"].mean()), diff_deliveries=[m, lo, hi])
        L.append("")
    L += ["A failed mission is one that ended with a pack or thrust limit reached while the load was in the air, or with a crash.",
          "A difference counts only if its interval excludes zero."]
    os.makedirs("results/delivery", exist_ok=True)
    open("results/delivery/summary.md", "w").write("\n".join(L) + "\n")
    json.dump(dict(reference=ref["key"], missions=a.missions, results=J), open("results/delivery/eval.json", "w"), indent=1)
    print("wrote results/delivery/summary.md")
