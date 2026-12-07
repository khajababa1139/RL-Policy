"""Tune the classical (non-learning) managers on the training distribution, so that the learned policies are compared
with the best classical managers and not with untuned ones.

    python scripts/tune_scripted.py                 # 24 candidates per family, 256 missions each
    python scripts/tune_scripted.py --quick         # small search for a laptop / a test

Families:  equal           equal load share, stop from the belief forecast
           voltage_simple  share follows the voltage difference, stop on a voltage threshold (no battery model)
           voltage         share follows the voltage difference, stop and flying speed from the belief forecast
Writes results/delivery/scripted_tuned.json (used by evaluation and by --warm-start).
"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from cfload import params
from cfload.delivery import rollout_delivery
from cfload.scripted import Scripted


def draw(family, rng):
    p = dict(v_cruise=float(rng.choice([0.7, 0.9, 1.1, 1.3])), v_up=float(rng.choice([0.25, 0.4, 0.55])),
             h_cruise=float(rng.choice([0.20, 0.30])), a_dec=float(rng.choice([0.5, 0.7, 1.0])))
    if family == "equal":
        p.update(share="equal", stop="forecast", stop_margin=float(rng.uniform(0.08, 0.24)))
    elif family == "voltage_simple":
        p.update(share="voltage", K=float(rng.choice([0.5, 1.0, 1.5, 2.5])), stop="voltage", v_stop=float(rng.uniform(3.10, 3.40)))
    else:
        p.update(share="voltage", K=float(rng.choice([0.5, 1.0, 1.5, 2.5])), stop="forecast", stop_margin=float(rng.uniform(0.08, 0.24)),
                 m_ref=float(rng.choice([0.0, 0.15, 0.25, 0.35])), beta_lo_deg=float(rng.choice([18.0, 20.0, 25.0])))
    return p


def score(p, n, seed, c, nthread):
    r = rollout_delivery(Scripted(**p), "random", None, n=n, seed=seed, cfg=c, nthread=nthread)
    return dict(ret=float(r["ret"].mean()), deliveries=float(r["trips"].mean()), failures=float((r["fail_air"] | r["crash"]).mean()),
                stopped=float(r["stopped"].mean()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--candidates", type=int, default=24)
    ap.add_argument("--missions", type=int, default=256); ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    if a.quick: a.candidates, a.missions = 4, 24
    c = params.load_delivery(); rng = np.random.default_rng(0); out = {}
    for fam in ("equal", "voltage_simple", "voltage"):
        best = None; t0 = time.time()
        for i in range(a.candidates):
            p = draw(fam, rng); s = score(p, a.missions, 1000, c, a.threads)       # same missions for every candidate
            if best is None or s["ret"] > best["score"]["ret"]:
                best = dict(params=p, score=s)
            print(f"{fam:15s} {i + 1:3d}/{a.candidates}  return {s['ret']:7.1f}  deliveries {s['deliveries']:5.2f}  failures {s['failures']:.2f}   best so far {best['score']['ret']:7.1f}", flush=True)
        best["check"] = score(best["params"], a.missions, 2000, c, a.threads)      # fresh missions: the number to quote
        best["candidates"] = a.candidates; best["missions"] = a.missions
        out[fam] = best
        print(f"== {fam}: {best['params']}\n   on fresh missions: {best['check']}   [{time.time() - t0:.0f} s]", flush=True)
    os.makedirs("results/delivery", exist_ok=True)
    json.dump(out, open("results/delivery/scripted_tuned.json", "w"), indent=1)
    print("wrote results/delivery/scripted_tuned.json")
