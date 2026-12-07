"""Figures for the delivery study.  Run:  python scripts/plots_delivery.py
    results/delivery/fig_training.png      learning curves of every run in runs/
    results/delivery/fig_deliveries.png    deliveries per charge, every policy, every condition (needs eval_delivery.py first)"""
import sys, os, json, glob, csv
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b5b5b5",
                     "xtick.color": "#666666", "ytick.color": "#191919", "text.color": "#191919"})
INK2, GRID, BLUE, ORANGE = "#666666", "#e6e6e6", "#257de0", "#f47230"
COLS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#7a5cd6"]          # fixed order, one colour per run
KINDS = [("matched", "Matched packs"), ("soc", "One pack at 70 % charge"), ("aged", "One aged pack"), ("aged_soc", "Aged pack full, healthy at 75 %")]


def smooth(y, k=9):
    y = np.asarray(y, float)
    return np.convolve(np.pad(y, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid") if len(y) >= k else y


if __name__ == "__main__":
    os.makedirs("results/delivery", exist_ok=True)
    logs = sorted(glob.glob("runs/*/log.csv"))[:len(COLS)]
    if logs:
        fig, axes = plt.subplots(2, 1, figsize=(7.4, 6.6), sharex=True)
        for f, col in zip(logs, COLS):
            rows = list(csv.DictReader(open(f))); x = np.array([float(r["steps"]) for r in rows]) / 1e6
            name = os.path.basename(os.path.dirname(f))
            for ax, key in zip(axes, ("del_per_min", "fail_per_min")):
                ax.plot(x, smooth([float(r[key]) for r in rows]), color=col, lw=2, label=name)
        axes[0].set_title("Deliveries per minute of simulated flight (training, with exploration noise)", loc="left", fontsize=11.5, fontweight="bold")
        axes[1].set_title("Failed missions per minute of simulated flight", loc="left", fontsize=11.5, fontweight="bold")
        for ax in axes:
            ax.set_ylim(0, None); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
        axes[1].set_xlabel("Policy steps (millions)", color=INK2)
        if len(logs) > 1: axes[0].legend(frameon=False, fontsize=10, ncol=3, loc="lower right")
        fig.tight_layout(); fig.savefig("results/delivery/fig_training.png", dpi=160, facecolor="white"); plt.close(fig)
        print("wrote results/delivery/fig_training.png")
    if os.path.exists("results/delivery/eval.json"):
        E = json.load(open("results/delivery/eval.json")); R = E["results"]
        names = list(dict.fromkeys(k.split("|")[0] for k in R)); winds = sorted({k.split("|")[2] for k in R if k.split("|")[1] != "random"}, key=float)
        learned = [n for n in names if os.path.isdir(os.path.join("runs", n))]
        xmax = max(v["deliveries"] for v in R.values()) * 1.75 + 1e-9      # room on the right for the value labels
        fig, axes = plt.subplots(len(KINDS), len(winds), figsize=(5.2 * len(winds), 1.4 + 0.36 * len(names) * len(KINDS)), sharex=True, squeeze=False)
        for i, (k, title) in enumerate(KINDS):
            for j, w in enumerate(winds):
                ax = axes[i, j]; y = np.arange(len(names))[::-1]
                v = [R[f"{n}|{k}|{w}"]["deliveries"] for n in names]; fl = [R[f"{n}|{k}|{w}"]["failed"] for n in names]
                ax.barh(y, v, height=0.62, color=[ORANGE if n in learned else BLUE for n in names], edgecolor="white", linewidth=2, zorder=2)
                for yi, a, f in zip(y, v, fl):
                    ax.text(xmax * 0.995, yi, f"{a:.1f}   {100 * f:.0f} % failed", va="center", ha="right", fontsize=9.5)
                ax.set_yticks(y); ax.set_yticklabels(names if j == 0 else []); ax.tick_params(axis="y", length=0)
                ax.set_xlim(0, xmax); ax.xaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
                ax.set_title(f"{title}, {'no wind' if float(w) == 0 else f'wind {float(w):g} m/s'}", loc="left", fontsize=11, fontweight="bold", pad=5)
        for ax in axes[-1]: ax.set_xlabel("Deliveries per charge", color=INK2)
        fig.legend(handles=[Patch(color=BLUE, label="Classical manager"), Patch(color=ORANGE, label="Learned policy")], loc="upper left",
                   bbox_to_anchor=(0.01, 0.955), frameon=False, ncol=2, fontsize=10.5)
        fig.suptitle("Simulated deliveries per charge\nMuJoCo, assumed battery and thrust parameters", x=0.01, ha="left", fontsize=12.5, fontweight="bold", y=0.995)
        fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig("results/delivery/fig_deliveries.png", dpi=160, facecolor="white"); plt.close(fig)
        print("wrote results/delivery/fig_deliveries.png")
