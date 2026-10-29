"""Direction results as a table image for the presentation/report: figures/direction_table.png

    python figures/make_direction_table.py

All numbers are computed from the recordings with the current detection code (reprocess.py).
The true direction is assumed to be straight ahead (0 deg): every recording was "5 m in front".
Written with AI assistance (Claude).
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")       # the Windows terminal needs this for the degree sign
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import reprocess as rp

R = "recordings/"
BANDS = [  # (band, empty reference of that session, [(location, recording folders)])
    ("2.4 GHz", R + "20261020_153953_Empty_BATHROOM", [
        ("same room", [R + "20261020_123819_Moving_5m_in_front", R + "20261020_153613_Moving_5_meters_in_front"]),
        ("behind wall", [R + "20261020_153832_Moving_5_meters_in_front_BATHROOM"])]),
    ("5.8 GHz", R + "20261020_191754_learn_empty", [
        ("same room", [R + "20261020_191241_Moving_5m_I_front"]),
        ("behind wall", [R + "20261020_191440_Moving_bathroom"])]),
]
MINUS = "−"                               # a proper minus sign instead of a hyphen
NEWLINE = "\n"


def deg(x):
    return f"{x:+.0f}°".replace("-", MINUS)


def direction_stats(folder, ref):
    b = rp.per_buffer(folder)
    r = rp.run(b, ref["noise_limit"], ref["presence_median"], ref["presence_limit"])
    d = r["direction"]
    ok = ~np.isnan(d)
    return {"estimate": float(np.median(d[ok])) if ok.any() else np.nan,
            "p25": float(np.percentile(d[ok], 25)) if ok.any() else np.nan,
            "p75": float(np.percentile(d[ok], 75)) if ok.any() else np.nan,
            "shown": float(np.mean(ok)),
            "votes_per_s": float(r["votes"].sum() / (b["t"][-1] - b["t"][0]))}


rows = []
for band, refpath, places in BANDS:
    ref = rp.learn([refpath])
    for place, folders in places:
        s = [direction_stats(f, ref) for f in folders]
        rows.append([band, place,
                     " / ".join(deg(x["estimate"]) for x in s),
                     NEWLINE.join(f"{deg(x['p25'])} to {deg(x['p75'])}" for x in s),   # one line per recording
                     " / ".join(f"{x['shown']:.0%}" for x in s),
                     " / ".join(f"{x['votes_per_s']:.1f}" for x in s)])

header = ["Band", "Location", "Estimated direction" + NEWLINE + "(true ≈ 0°)", "Spread" + NEWLINE + "(middle 50 %)",
          "Direction shown" + NEWLINE + "while walking", "Votes" + NEWLINE + "per second"]
print(" | ".join(h.replace(NEWLINE, " ") for h in header))
for row in rows:
    print(" | ".join(c.replace(NEWLINE, " / ") for c in row))

# --- draw ---
INK, INK2, BAND_BG = "#0b0b0b", "#52514e", "#f2f1ec"
fig, ax = plt.subplots(figsize=(11, 3.2))
ax.axis("off")
table = ax.table(cellText=rows, colLabels=header, loc="center", cellLoc="center", colLoc="center",
                 colWidths=[0.12, 0.14, 0.2, 0.2, 0.18, 0.14])
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2.4)
for c in range(len(header)):                   # the row with two recordings needs room for two lines
    table[1, c].set_height(table[1, c].get_height() * 1.6)
for (r, c), cell in table.get_celld().items():
    cell.set_linewidth(0)
    if r == 0:                                 # header with a rule underneath
        cell.set_text_props(weight="bold", color=INK, fontsize=10)
        cell.set_facecolor("white")
        cell.visible_edges = "B"
        cell.set_edgecolor(INK2)
        cell.set_linewidth(1.2)
    else:
        cell.set_text_props(color=INK)
        cell.set_facecolor(BAND_BG if rows[r - 1][0] == "2.4 GHz" else "white")
        if c == 0 and r % 2 == 0:              # band name only on the first row of each band
            cell.get_text().set_text("")
ax.set_title("Direction of a walking person, 5 m in front of the antennas", loc="left",
             fontsize=12, color=INK, pad=4)
fig.text(0.01, 0.02, "One 30 s recording per cell (two at 2.4 GHz in the same room). Same detection code for both bands."
         + NEWLINE + "At 5.8 GHz the antennas are 1.16 wavelengths apart, beyond the unambiguous limit.",
         fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig("figures/direction_table.png", dpi=200)
print("saved figures/direction_table.png")
