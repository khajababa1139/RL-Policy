"""Phase 4: tune the rule-based managers on the training distribution (same objective as the RL policy).
Run:  python scripts/tune_rules.py [--n 128] [--grid full|coarse|quick]
Writes results/tuned.json, which evaluate.py and train.py pick up."""
import sys, os, json, time, itertools, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from cfload import params, managers
from cfload.env import rollout

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=128); ap.add_argument("--grid", default="full", choices=["full", "coarse", "quick"])
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    c = params.load(); t0 = time.time()
    def score(pol):
        r = rollout(pol, "random", None, n=a.n, seed=a.seed, cfg=c)
        return float(r["ret"].mean()), float(r["dist"].mean()), float(r["crash"].mean())
    G = {"full": dict(eq=(0.4, 0.5, 0.6, 0.7, 0.8, 0.9), K_soc=(0.25, 0.5, 1.0), K_volt=(0.5, 1.0, 2.0), v0=(0.6, 0.7, 0.8),
                      v_hi=(0.9, 1.1, 1.3), a_lat=(1.0, 1.5, 2.0, 3.0), lo=(0.6, 0.8, 1.0)),
         "coarse": dict(eq=(0.6, 0.7, 0.8), K_soc=(0.5, 1.0), K_volt=(0.5, 1.0, 2.0), v0=(0.7,),
                        v_hi=(0.9, 1.1), a_lat=(1.0, 1.5, 2.0), lo=(0.7, 1.0)),
         "quick": dict(eq=(0.7,), K_soc=(0.5,), K_volt=(1.0,), v0=(0.7,), v_hi=(1.1,), a_lat=(1.5,), lo=(0.8,))}[a.grid]
    grids = {
        "eq": [dict(v0=v) for v in G["eq"]],
        "soc": [dict(K=K, v0=v) for K, v in itertools.product(G["K_soc"], G["v0"])],
        "volt": [dict(K=K, v0=v) for K, v in itertools.product(G["K_volt"], G["v0"])],
    }
    tuned = {}; log = {}
    for name in ("eq", "soc", "volt"):
        best = None
        for p in grids[name]:
            sc = score(managers.build(name, c, {name: p}))
            log[f"{name} {p}"] = sc; print(name, p, np.round(sc, 2), flush=True)
            if best is None or sc[0] > best[0]:
                best = (sc[0], p)
        tuned[name] = best[1]
    K = tuned["volt"]["K"]; best = None
    grid = [dict(K=K, v_hi=vh, a_lat=al, lo=lo, knee=0.4) for vh in G["v_hi"] for al in G["a_lat"] for lo in G["lo"]]
    for p in grid:
        sc = score(managers.build("volt_curv", c, {"volt_curv": p}))
        log[f"volt_curv {p}"] = sc; print("volt_curv", p, np.round(sc, 2), flush=True)
        if best is None or sc[0] > best[0]:
            best = (sc[0], p)
    tuned["volt_curv"] = best[1]
    os.makedirs("results", exist_ok=True)
    tuned["_info"] = dict(grid=a.grid, flights_per_candidate=a.n, seed=a.seed)
    json.dump(tuned, open("results/tuned.json", "w"), indent=1)
    json.dump(log, open("results/tune_log.json", "w"), indent=1)
    print("tuned:", tuned, f"({time.time() - t0:.0f} s)")
