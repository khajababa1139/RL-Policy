"""Phase 7: compare every manager on identical scenarios.
Run:  python scripts/evaluate.py            (full: about 40 flights per scenario)
      python scripts/evaluate.py --quick    (8 flights per scenario, rules + any trained policies)
Writes results/eval.json, results/summary.md and one flight trace per manager."""
import sys, os, json, glob, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from cfload import params, managers, ppo
from cfload.env import rollout

KINDS = [("matched", "Matched packs (both new, full)"), ("soc", "One pack starts at 70 %"),
         ("aged", "One aged pack"), ("aged_soc", "Aged pack full, healthy pack at 75 %")]


def summ(r):
    return dict(dist=float(r["dist"].mean()), dist_sd=float(r["dist"].std()), t=float(r["t"].mean()), ret=float(r["ret"].mean()),
                err=float(r["err_mean"].mean() * 100), err_max=float(r["err_max"].mean() * 100), crash=float(r["crash"].mean()),
                thrust_limited=float(r["nohr"].mean()), soc_lo=float(r["soc_end"].min(1).mean()), soc_hi=float(r["soc_end"].max(1).mean()),
                wh_per_km=float((r["energy"].sum(1) / 3600 / np.maximum(r["dist"], 1e-6) * 1000).mean()))


def boot(d, rng, k=4000):
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(k)]
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40); ap.add_argument("--n-random", type=int, default=160)
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--no-sweeps", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.n, a.n_random = 8, 32
    c = params.load(); t0 = time.time()
    tuned = json.load(open("results/tuned.json")) if os.path.exists("results/tuned.json") else {}
    P = {managers.LABELS[k]: managers.build(k, c, tuned) for k in ("eq", "soc", "volt", "volt_curv")}
    rules = list(P); learned = []
    for f in sorted(glob.glob("results/policies/*.pkl")):
        name = "RL " + os.path.basename(f)[:-4]
        P[name] = ppo.load_policy(f, c); learned.append(name)
    print("managers:", list(P), "| tuned rule parameters:", tuned or "defaults (run scripts/tune_rules.py first)", flush=True)
    out = dict(config=dict(payload=c["payload"]["mass"], n=a.n, n_random=a.n_random, tuned=tuned), fixed={}, random={}, wind={}, payload={},
               rules=rules, learned=learned)
    m0 = c["payload"]["mass"]
    for name, pol in P.items():
        for kind, _ in KINDS:
            for W in (0.0, 4.0):
                out["fixed"][f"{name}|{kind}|{W}"] = s = summ(rollout(pol, kind, W, n=a.n, seed=5, cfg=c))
                print(f"{name:32s} {kind:9s} wind {W}: {s['dist']:6.1f} m  {s['t']:5.0f} s  err {s['err']:.1f} cm  crash {s['crash']:.2f}", flush=True)
    # held-out sample of the training distribution, paired across managers
    paired = {}
    for name, pol in P.items():
        r = rollout(pol, "random", None, n=a.n_random, seed=777, cfg=c)
        paired[name] = r["ret"]; out["random"][name] = summ(r)
    best_rule = max(rules, key=lambda k: paired[k].mean())
    rng = np.random.default_rng(0)
    for name in P:
        out["random"][name]["vs_best_rule"] = boot(paired[name] - paired[best_rule], rng)
    out["best_rule"] = best_rule
    if not a.no_sweeps:
        sweep = [best_rule, managers.LABELS["eq"], managers.LABELS["volt"]] + learned
        for name in dict.fromkeys(sweep):
            for W in (0.0, 1.5, 3.0, 4.5, 6.0):
                out["wind"][f"{name}|{W}"] = summ(rollout(P[name], "aged_soc", W, n=max(a.n // 2, 4), seed=9, cfg=c))
            for m in (0.020, 0.030, 0.040):
                out["payload"][f"{name}|{m}"] = summ(rollout(P[name], "aged", 0.0, payload=m, n=max(a.n // 2, 4), seed=9, cfg=c))
            print("sweeps done:", name, flush=True)
    for name, pol in P.items():           # one recorded mismatched flight per manager
        r = rollout(pol, "aged_soc", 0.0, n=2, seed=21, record=0, cfg=c)
        fn = "results/trace_" + name.lower().replace(" ", "_").replace("+", "and") + ".csv"
        np.savetxt(fn, r["trace"], delimiter=",", header=",".join(r["trace_cols"]), comments="")
    json.dump(out, open("results/eval.json", "w"), indent=1)

    # ---- summary
    L = ["# Simulated comparison of load managers", "",
         f"All numbers are **simulated** (MuJoCo). Payload {m0*1000:.0f} g, {a.n} flights per scenario, same scenarios and seeds for every manager.",
         "Assumed parameters (pack resistance, thrust vs voltage, power curve, marker-pack mass, wind-wall geometry) are listed in config/default.yaml.", ""]
    for W in (0.0, 4.0):
        L += [f"## Distance carried per charge (m), wind wall {W:.0f} m/s", "", "| Manager | " + " | ".join(t for _, t in KINDS) + " |", "|---|" + "---|" * len(KINDS)]
        for name in P:
            L.append(f"| {name} | " + " | ".join(f"{out['fixed'][f'{name}|{k}|{W}']['dist']:.0f}" for k, _ in KINDS) + " |")
        L.append("")
    L += ["## Flight time (s) / mean payload error (cm) / flights ended by the thrust limit, no wind", "",
          "| Manager | " + " | ".join(t for _, t in KINDS) + " |", "|---|" + "---|" * len(KINDS)]
    for name in P:
        cells = []
        for k, _ in KINDS:
            s = out["fixed"][f"{name}|{k}|0.0"]
            cells.append(f"{s['t']:.0f} / {s['err']:.1f} / {s['thrust_limited']*100:.0f} %")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L += ["", f"## Held-out training distribution ({a.n_random} paired flights; score = metres minus tracking penalty)", "",
          f"| Manager | Score | Distance (m) | Crash rate | Difference vs best rule ({best_rule}), 95 % interval |", "|---|---|---|---|---|"]
    for name in P:
        s = out["random"][name]; d = s["vs_best_rule"]
        L.append(f"| {name} | {s['ret']:.1f} | {s['dist']:.1f} | {s['crash']*100:.1f} % | {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}] |")
    L += ["", "## Verdict", ""]
    if learned:
        b = max(learned, key=lambda k: out["random"][k]["ret"]); d = out["random"][b]["vs_best_rule"]
        if d[1] > 0:
            L.append(f"The best learned manager ({b}) beats the best rule ({best_rule}) by {d[0]:.2f} [{d[1]:.2f}, {d[2]:.2f}] on the held-out set.")
        elif d[2] < 0:
            L.append(f"The best learned manager ({b}) is worse than the best rule ({best_rule}): {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}].")
        else:
            L.append(f"The best learned manager ({b}) and the best rule ({best_rule}) cannot be separated: {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}].")
    else:
        L.append("No trained policies found in results/policies/ - rules only. Train with scripts/train.py, then rerun this script.")
    open("results/summary.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L)); print(f"\ndone in {time.time() - t0:.0f} s -> results/eval.json, results/summary.md")
