"""Figures from results/eval.json and the recorded traces. Run:  python scripts/plots.py"""
import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b5b5b5",
                     "xtick.color": "#666666", "ytick.color": "#191919", "text.color": "#191919"})
INK, INK2, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
KINDS = [("matched", "Matched packs (both new, full)"), ("soc", "One pack starts at 70 %"),
         ("aged", "One aged pack"), ("aged_soc", "Aged pack full, healthy pack at 75 %")]

if __name__ == "__main__":
    R = json.load(open("results/eval.json")); names = R["rules"] + R["learned"]
    xmax = max(v["dist"] for v in R["fixed"].values()) * 1.25
    fig, axes = plt.subplots(4, 1, figsize=(7.2, 2.2 + 0.42 * len(names) * 4), sharex=True)
    for ax, (k, title) in zip(axes, KINDS):
        y = np.arange(len(names))[::-1]
        v0 = [R["fixed"][f"{m}|{k}|0.0"]["dist"] for m in names]; v4 = [R["fixed"][f"{m}|{k}|4.0"]["dist"] for m in names]
        ax.barh(y, v0, height=0.62, color=[BLUE if m in R["rules"] else ORANGE for m in names], edgecolor="white", linewidth=2, zorder=2)
        ax.scatter(v4, y, s=42, color=INK, edgecolor="white", linewidth=1.5, zorder=3)
        for yi, a in zip(y, v0):
            ax.text(xmax * 0.995, yi, f"{a:.0f} m", va="center", ha="right", fontsize=10.5)
        ax.set_yticks(y); ax.set_yticklabels(names); ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, xmax); ax.xaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=6)
    axes[-1].set_xlabel("Payload distance carried per charge (m)", color=INK2)
    fig.legend(handles=[Patch(color=BLUE, label="Rule-based manager")] + ([Patch(color=ORANGE, label="Learned manager (PPO)")] if R["learned"] else []) + [
                        Line2D([], [], marker="o", color="none", markerfacecolor=INK, markeredgecolor="white", markersize=8, label="Same flights with 4 m/s wind wall")],
               loc="upper left", bbox_to_anchor=(0.02, 0.955), frameon=False, fontsize=10.5)
    fig.suptitle(f"Simulated distance per charge (MuJoCo)\n{R['config']['payload']*1000:.0f} g load, two Crazyflie 2.1 Brushless, one 350 mAh flight pack each",
                 x=0.02, ha="left", fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.89)); fig.savefig("results/fig_distance_per_charge.png", dpi=160, facecolor="white"); plt.close(fig)

    if R["wind"]:
        cols = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#7a5cd6"]
        ms = list(dict.fromkeys(k.split("|")[0] for k in R["wind"]))
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        ws = [0.0, 1.5, 3.0, 4.5, 6.0]
        for m, col in zip(ms, cols):
            ax.plot(ws, [R["wind"][f"{m}|{w}"]["dist"] for w in ws], color=col, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=m)
        ax.set_ylim(0, None); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
        ax.set_xlabel("Wind-wall jet speed (m/s)", color=INK2); ax.set_ylabel("Distance per charge (m)", color=INK2)
        ax.set_title("Simulated: effect of the wind wall\n(aged pack full, healthy pack at 75 %)", loc="left", fontsize=12, fontweight="bold")
        ax.legend(frameon=False, fontsize=10)
        fig.tight_layout(); fig.savefig("results/fig_wind_sweep.png", dpi=160, facecolor="white"); plt.close(fig)

    for f in sorted(glob.glob("results/trace_*.csv")):
        d = np.genfromtxt(f, delimiter=",", names=True)
        fig, ax = plt.subplots(3, 1, figsize=(7.2, 6.6), sharex=True)
        ax[0].plot(d["t"], d["V0"], color=BLUE, lw=2, label="drone 0"); ax[0].plot(d["t"], d["V1"], color=ORANGE, lw=2, label="drone 1")
        ax[0].axhline(3.0, color=INK2, lw=1, ls="--"); ax[0].set_ylabel("Loaded voltage (V)", color=INK2); ax[0].legend(frameon=False, ncol=2)
        ax[1].plot(d["t"], d["share_cmd"], color=INK, lw=2, label="commanded"); ax[1].plot(d["t"], d["share_meas"], color="#00b894", lw=1.2, label="measured from cable tension")
        ax[1].set_ylabel("Load share of drone 0", color=INK2); ax[1].set_ylim(0.15, 0.85); ax[1].legend(frameon=False, ncol=2)
        ax[2].plot(d["t"], d["speed"], color=INK, lw=1.5); ax[2].set_ylabel("Path speed (m/s)", color=INK2); ax[2].set_xlabel("Time (s)", color=INK2)
        for x in ax: x.yaxis.grid(True, color=GRID); x.set_axisbelow(True)
        title = os.path.basename(f)[6:-4].replace("_", " ")
        ax[0].set_title(f"Simulated flight, aged pack full vs healthy pack at 75 %: {title}", loc="left", fontsize=11.5, fontweight="bold")
        fig.tight_layout(); fig.savefig(f.replace(".csv", ".png"), dpi=140, facecolor="white"); plt.close(fig)
    print("figures written to results/")
