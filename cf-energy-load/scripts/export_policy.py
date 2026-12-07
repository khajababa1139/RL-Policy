"""Export the actor of a training checkpoint as a NumPy policy file for evaluation and for the ground station.
    python scripts/export_policy.py runs/full/ckpt.pt            -> runs/full/ckpt_policy.npz"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cfload.ppo_torch import export_numpy

if __name__ == "__main__":
    for ck in sys.argv[1:]:
        out = ck.replace(".pt", "_policy.npz")
        _, c = export_numpy(ck, out)
        print(f"{ck} -> {out}   (network: {c['arch']}, battery input: {c['battery_obs']})")
