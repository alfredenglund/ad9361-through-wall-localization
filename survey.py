"""Find the quietest frequency in a band by measuring it, with our own transmitter OFF.

    python survey.py 2.4        2400-2484 MHz
    python survey.py 5.8        5725-5875 MHz
    python survey.py 5150 5350  any range in MHz

Steps the LO across the band, records the ambient noise floor at each step, smooths over 3 MHz
(neighbouring steps that differ by 0.2 dB are a tie, not a winner) and stays 2 MHz clear of the
band edges. Prints the quietest slots and saves survey/survey_<band>_<stamp>.png and .csv.
Use the result as the LO in calibrate.py (python calibrate.py full <MHz>) and in trx.py.
Don't run it while trx.py or calibrate.py are using the board.
"""
import csv
import os
import sys
import time

import numpy as np
import adi
import matplotlib.pyplot as plt

URI = "usb:5.1.5"            # same board as trx.py / calibrate.py
FS = 2000000
STEP_MHZ = 1.0
SMOOTH_MHZ = 3.0
GUARD_MHZ = 2.0
RANGES = {"2.4": (2400.0, 2484.0), "5.8": (5725.0, 5875.0)}

if len(sys.argv) == 2 and sys.argv[1] in RANGES:
    label = sys.argv[1]
    start_mhz, stop_mhz = RANGES[label]
elif len(sys.argv) == 3:
    start_mhz, stop_mhz = float(sys.argv[1]), float(sys.argv[2])
    label = f"{start_mhz:.0f}-{stop_mhz:.0f}"
else:
    sys.exit(__doc__)

sdr = adi.ad9361(uri=URI)
sdr.sample_rate = FS
sdr.rx_rf_bandwidth = 600000          # same analog filter as the detector
sdr.rx_enabled_channels = [0, 1]
sdr.gain_control_mode_chan0 = sdr.gain_control_mode_chan1 = "manual"
sdr.rx_hardwaregain_chan0 = sdr.rx_hardwaregain_chan1 = 40
sdr.tx_hardwaregain_chan0 = -89       # transmitter as quiet as it goes (nothing is transmitted anyway)
sdr.rx_buffer_size = 16384            # short buffers: we only want the floor, not phase

freqs = np.arange(start_mhz, stop_mhz + STEP_MHZ / 2, STEP_MHZ)
floors, peaks = [], []
win = np.hanning(16384)
print(f"Surveying {start_mhz:.0f}-{stop_mhz:.0f} MHz in {STEP_MHZ:.0f} MHz steps, TX off ({len(freqs)} points)")
for i, f_mhz in enumerate(freqs):
    sdr.rx_lo = int(f_mhz * 1e6)
    time.sleep(0.05)
    for _ in range(2):                 # let the receiver settle after retuning
        sdr.rx()
    b0, b1 = sdr.rx()
    mag = (np.abs(np.fft.fft(b0 * win)) + np.abs(np.fft.fft(b1 * win))) / 2   # both receivers
    floors.append(20 * np.log10(np.median(mag) + 1e-12))
    peaks.append(20 * np.log10(mag.max() + 1e-12))
    print(f"  {f_mhz:7.0f} MHz  floor {floors[-1]:6.1f} dB  ({i + 1}/{len(freqs)})", end="\r", flush=True)
print()
sdr.rx_destroy_buffer()

floors, peaks = np.array(floors), np.array(peaks)
k = max(1, int(round(SMOOTH_MHZ / STEP_MHZ)))
smoothed = np.convolve(floors, np.ones(k) / k, mode="same")
inside = (freqs >= start_mhz + GUARD_MHZ) & (freqs <= stop_mhz - GUARD_MHZ)
ranked = np.argsort(np.where(inside, smoothed, np.inf))

print(f"\nQuietest slots (smoothed over {SMOOTH_MHZ:.0f} MHz, {GUARD_MHZ:.0f} MHz clear of the edges):")
for i in ranked[:5]:
    print(f"  {freqs[i]:7.0f} MHz   smoothed {smoothed[i]:6.1f} dB   floor {floors[i]:6.1f} dB   peak {peaks[i]:6.1f} dB")
best = freqs[ranked[0]]
print(f"\nBusiest to quietest: {floors.max() - floors.min():.1f} dB across the band")
print(f"Suggested LO: {best:.0f} MHz   ->   python calibrate.py full {best:.0f}")

os.makedirs("survey", exist_ok=True)
stamp = time.strftime("%Y%m%d_%H%M%S")
base = os.path.join("survey", f"survey_{label}_{stamp}")
with open(base + ".csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["mhz", "floor_db", "smoothed_db", "peak_db"])
    w.writerows(zip(freqs, floors, smoothed, peaks))

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(freqs, floors, color="#2a78d6", alpha=0.4, lw=1, label="noise floor")
ax.plot(freqs, smoothed, color="#2a78d6", lw=2, label=f"smoothed ({SMOOTH_MHZ:.0f} MHz)")
ax.plot(freqs, peaks, color="#eb6834", alpha=0.6, lw=1, label="peak")
ax.axvline(best, color="#52514e", ls="--", lw=1.2, label=f"quietest: {best:.0f} MHz")
ax.set_xlabel("frequency (MHz)"); ax.set_ylabel("ambient level (dB, uncalibrated)")
ax.set_title(f"Band occupancy {label}, transmitter off", loc="left")
ax.legend(frameon=False, fontsize=8); ax.grid(alpha=0.3)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout(); fig.savefig(base + ".png", dpi=150)
print(f"Saved {base}.csv and .png")
