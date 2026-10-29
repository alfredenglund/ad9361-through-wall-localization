"""Band occupancy at 2.4 and 5.8 GHz side by side: figures/band_survey_2_4_vs_5_8.png

    python figures/make_band_survey.py

Uses the newest survey/survey_2.4_*.csv and survey/survey_5.8_*.csv (made by survey.py).
Written with AI assistance (Claude).
"""
import csv
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load(f):
    rows = list(csv.DictReader(open(f)))
    return {k: np.array([float(r[k]) for r in rows]) for k in ["mhz", "floor_db", "smoothed_db", "peak_db"]}


s24 = load(sorted(glob.glob("survey/survey_2.4_*.csv"))[-1])
s58 = load(sorted(glob.glob("survey/survey_5.8_*.csv"))[-1])
BLUE, ORANGE, INK, INK2, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, s, title, lo in [(a1, s24, "2.4 GHz band", 2480), (a2, s58, "5.8 GHz band", 5800)]:
    ax.plot(s["mhz"], s["peak_db"], color=ORANGE, lw=1, alpha=0.8, label="peak")
    ax.plot(s["mhz"], s["floor_db"], color=BLUE, lw=1.6, label="noise floor (median)")
    ax.axvline(lo, color=INK2, ls="--", lw=1)
    ax.text(lo, 75, f" LO {lo} MHz", color=INK2, fontsize=8, va="top", ha="right" if lo == 2480 else "left")
    span = s["floor_db"].max() - s["floor_db"].min()
    ax.set_title(f"{title}: floor varies {span:.1f} dB", loc="left", color=INK)
    ax.set_xlabel("frequency (MHz)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
a1.set_ylabel("received level, transmitter off (dB, uncalibrated)")
a1.legend(frameon=False, fontsize=8, loc="upper left")
a1.set_ylim(30, 80)
fig.tight_layout()
fig.savefig("figures/band_survey_2_4_vs_5_8.png", dpi=150)
print("saved figures/band_survey_2_4_vs_5_8.png")
