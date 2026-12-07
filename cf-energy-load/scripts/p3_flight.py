"""Phase 3: full flights to the low-battery landing, with and without the wind wall.
Run:  python scripts/p3_flight.py"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from cfload import params, managers
from cfload.env import rollout

if __name__ == "__main__":
    c = params.load(); out = {}; t0 = time.time()
    for W in (0.0, 4.0):
        r = rollout(managers.eq(0.8), "matched", W, n=4, seed=3, cfg=c)
        out[f"wind_{W}"] = dict(flight_min=float(r["t"].mean() / 60), dist_m=float(r["dist"].mean()),
                                err_mean_cm=float(r["err_mean"].mean() * 100), err_max_cm=float(r["err_max"].mean() * 100),
                                soc_end=r["soc_end"].mean(0).round(3).tolist(), crashes=int(r["crash"].sum()),
                                ended_by_thrust_limit=int(r["nohr"].sum()))
        print(f"wind {W} m/s:", out[f"wind_{W}"], flush=True)
    json.dump(out, open("results/p3_flight.json", "w"), indent=1)
    print(f"done in {time.time() - t0:.0f} s")
