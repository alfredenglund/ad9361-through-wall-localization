"""Still presence for the five 2.4 GHz recordings, one panel each: figures/presence_2_4GHz.png

    python figures/make_presence_2_4GHz.py

Plots the still-presence value and the PRESENT/EMPTY decision that trx.py saved live in each
recording's data.csv (i.e. what the system showed at the time, not reprocessed).
Written with AI assistance (Claude).
"""
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RECS = [("20261020_153537_Still_5_meters_in_front", "Same room, standing still"),
        ("20261020_153613_Moving_5_meters_in_front", "Same room, moving"),
        ("20261020_153755_Still_5_meters_in_front_BATHROOM", "Through the wall (bathroom), standing still"),
        ("20261020_153832_Moving_5_meters_in_front_BATHROOM", "Through the wall (bathroom), moving"),
        ("20261020_153953_Empty_BATHROOM", "Empty")]
BLUE, INK, INK2, MUTED, GRID = "#2a78d6", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, axs = plt.subplots(len(RECS), 1, figsize=(9, 10), sharex=True, sharey=True)
for ax, (folder, title) in zip(axs, RECS):
    rows = list(csv.DictReader(open(os.path.join("recordings", folder, "data.csv"))))
    t = np.array([float(r["t"]) for r in rows])
    db = np.array([float(r["presence_db"]) for r in rows])
    badge = np.array([r["presence"] for r in rows])
    present = np.mean(np.isin(badge, ["MOVING", "STILL"]))
    ax.plot(t, db, color=BLUE, lw=1.6)
    ax.axhline(7.0, color=INK2, ls="--", lw=1)
    ax.set_title(f"{title}   -   reported {'PRESENT' if present > 0.5 else 'EMPTY'} "
                 f"{max(present, 1 - present):.0%} of the time", loc="left", fontsize=10, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axs[0].text(30, 7.6, "limit +7 dB", ha="right", va="bottom", fontsize=8, color=INK2)
axs[len(RECS) // 2].set_ylabel("still-presence energy, dB above empty room")
axs[-1].set_xlabel("time (s)")
axs[0].set_xlim(0, 30)
fig.tight_layout()
fig.savefig("figures/presence_2_4GHz.png", dpi=150)
print("saved figures/presence_2_4GHz.png")
