"""2.4 vs 5.8 GHz presence comparison, 2x2 panels: figures/presence_2_4_vs_5_8.png

    python figures/make_presence_2_4_vs_5_8.py

All recordings re-run with the current detection code (reprocess.py).
Written with AI assistance (Claude).
"""
import os
import sys

import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import reprocess as rp

R = "recordings/"
bands = {
    "2.4 GHz": {"ref": R + "20261020_153953_Empty_BATHROOM",
                "room": {"moving": R + "20261020_153613_Moving_5_meters_in_front", "still": R + "20261020_153537_Still_5_meters_in_front"},
                "next": {"moving": R + "20261020_153832_Moving_5_meters_in_front_BATHROOM", "still": R + "20261020_153755_Still_5_meters_in_front_BATHROOM"}},
    "5.8 GHz": {"ref": R + "20261020_191754_learn_empty",
                "room": {"moving": R + "20261020_191241_Moving_5m_I_front", "still": R + "20261020_191327_Still_5m_I_front"},
                "next": {"moving": R + "20261020_191440_Moving_bathroom", "still": R + "20261020_192041_Still_bathroom"}},
}
COL = {"moving": "#2a78d6", "still": "#eb6834", "empty": "#898781"}
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED})
fig, axs = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True, sharey=True)
print(f"{'band':8s} {'place':10s} {'condition':8s} {'PRESENT':>8s} {'median dB':>10s}")
for row, (band, cfg) in enumerate(bands.items()):
    ref = rp.learn([cfg["ref"]])
    for col, (place, title) in enumerate([("room", "same room"), ("next", "next room (through the wall)")]):
        ax = axs[row, col]
        for cond, folder in [("empty", cfg["ref"]), ("moving", cfg[place]["moving"]), ("still", cfg[place]["still"])]:
            r = rp.run(rp.per_buffer(folder), ref["noise_limit"], ref["presence_median"], ref["presence_limit"])
            s = rp.summary(cond, r)
            t = r["t"] - r["t"][0]
            ax.plot(t, r["pres_db"], color=COL[cond], lw=2, label=f"{cond}  (PRESENT {s['present']:.0%})")
            print(f"{band:8s} {place:10s} {cond:8s} {s['present']:8.0%} {s['pres_db_median']:+9.1f}")
        ax.axhline(7, color=INK2, ls="--", lw=1)
        ax.text(29.8, 6.2, "limit +7 dB", ha="right", va="top", fontsize=8, color=INK2)
        ax.set_title(f"{band}, {title}", loc="left", color=INK)
        ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=8, loc="upper right")
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for side in ("top", "right"): ax.spines[side].set_visible(False)
for ax in axs[:, 0]: ax.set_ylabel("still-presence energy\n(dB above empty)")
for ax in axs[1, :]: ax.set_xlabel("time in recording (s)")
axs[0, 0].set_xlim(10, 30); axs[0, 0].set_ylim(-10, 46)
fig.text(0.01, 0.005, "Same detection code and settings for both bands; reference = the empty recording of the same session "
         "(apartment empty), shown as 'empty' in both panels. First 10 s of each recording = warm-up, not shown.",
         fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.025, 1, 1))
fig.savefig("figures/presence_2_4_vs_5_8.png", dpi=150)
print("saved figures/presence_2_4_vs_5_8.png")
