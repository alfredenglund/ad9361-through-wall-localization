"""Report-ready numbers from one or more calibration recordings (made by calibrate.py).

    python analyze.py calibration/calib_20261018_181607
    python analyze.py calibration/calib_A calibration/calib_B      # compare setups / bands

Works from h.npz (every buffer's h0/h1), so it can be re-run on old recordings whenever the
method changes. Prints three tables per recording and saves analysis.png in its folder:

  1. Movement   (per buffer, 0.5 s): CSI ratio spread = the value trx.py compares with MOVE_THRESHOLD
  2. Channels   which signal separates movement best: ratio vs ch0 vs ch1 vs average (d')
  3. Breathing  (20 s windows): energy of the drift-removed ratio in 0.15-0.6 Hz, empty vs person
"""
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

QUIET = ("empty", "empty2", "still_2m", "still_5m", "other_still")   # nobody moving
MOVING = ("walking", "walking_slow", "other_moving")                 # somebody moving
BREATH_WINDOW = 20.0      # s, long enough to contain several breaths
BREATH_STEP = 2.0         # s, windows slide by this much
HIGHPASS_HALF = 5.0       # s, +/- moving average removed first (slow drift)
BAND = (0.15, 0.6)        # Hz, breathing band


def load(folder):
    d = np.load(os.path.join(folder, "h.npz"))
    meta = json.load(open(os.path.join(folder, "meta.json")))
    rec = d["stage"] == "record"
    return {"h0": d["h0"][rec], "h1": d["h1"][rec], "t": d["t"][rec], "step": d["step"][rec]}, meta


def per_buffer(run):
    """Movement values per buffer: ratio (= trx.py CSI_spread), and each channel alone."""
    r = run["h1"] / run["h0"]
    mti = lambda x: x.std(axis=1) / np.abs(x.mean(axis=1))
    return {"ratio": mti(r), "ch0": mti(run["h0"]), "ch1": mti(run["h1"])}


def dprime(quiet, moving):
    a, b = 20 * np.log10(quiet), 20 * np.log10(moving)
    return (np.median(b) - np.median(a)) / np.sqrt((a.var() + b.var()) / 2)


def breath_windows(t, z):
    """Complex per-buffer series -> breathing-band energy for every 20 s window."""
    z = z / abs(z.mean())
    out = []
    for a in np.arange(t[0], t[-1] - BREATH_WINDOW + 0.01, BREATH_STEP):
        m = (t >= a) & (t < a + BREATH_WINDOW)
        tw, zw = t[m], z[m]
        fs = (len(tw) - 1) / (tw[-1] - tw[0])
        tu = np.arange(tw[0], tw[-1], 1 / fs)                         # even time grid
        zu = np.interp(tu, tw, zw.real) + 1j * np.interp(tu, tw, zw.imag)
        local = np.array([zu[(tu >= ti - HIGHPASS_HALF) & (tu <= ti + HIGHPASS_HALF)].mean() for ti in tu])
        y = (zu - local) * np.hanning(len(tu))                        # drift removed, windowed
        P = np.abs(np.fft.fft(y)) ** 2
        f = np.abs(np.fft.fftfreq(len(y), 1 / fs))
        out.append(P[(f >= BAND[0]) & (f <= BAND[1])].sum())
    return np.array(out)


def analyse(folder):
    run, meta = load(folder)
    steps = list(dict.fromkeys(run["step"]))
    mv = per_buffer(run)
    lo = meta["lo_hz"] / 1e9
    print(f"\n=== {os.path.basename(folder.rstrip('/\\'))}   LO {lo:.3f} GHz   steps: {', '.join(steps)}")
    res = {"name": os.path.basename(folder.rstrip("/\\")), "lo": lo}

    # 1. Movement
    quiet = [s for s in steps if s in QUIET]
    moving = [s for s in steps if s in MOVING]
    empty_med = np.median(np.concatenate([mv["ratio"][run["step"] == s] for s in steps if s.startswith("empty")])) \
        if any(s.startswith("empty") for s in steps) else np.nan
    print("\n1. Movement value per buffer (CSI ratio spread)")
    print(f"   {'step':13s} {'median':>8s} {'p10':>8s} {'p90':>8s} {'x empty':>8s}")
    for s in steps:
        v = mv["ratio"][run["step"] == s]
        print(f"   {s:13s} {np.median(v):8.4f} {np.percentile(v, 10):8.4f} {np.percentile(v, 90):8.4f} "
              f"{np.median(v) / empty_med:8.1f}")
    if quiet and moving:
        q = np.concatenate([mv["ratio"][run["step"] == s] for s in quiet])
        thr = np.percentile(q, 95)
        print(f"   threshold at 5% false alarms (quiet p95): {thr:.4f}")
        for s in moving:
            v = mv["ratio"][run["step"] == s]
            print(f"     {s:13s} detected {np.mean(v > thr):5.0%}")
        res["move_thr"] = thr
        res["move_det"] = {s: float(np.mean(mv["ratio"][run["step"] == s] > thr)) for s in moving}

        # 2. Channels
        print("\n2. Which signal separates movement best (d', higher = better)")
        for s in moving:
            row = f"   {s:13s}"
            for sig in ["ratio", "ch0", "ch1"]:
                qq = np.concatenate([mv[sig][run["step"] == x] for x in quiet])
                row += f"  {sig} {dprime(qq, mv[sig][run['step'] == s]):4.2f}"
            avg = (mv["ch0"] + mv["ch1"]) / 2
            qq = np.concatenate([avg[run["step"] == x] for x in quiet])
            row += f"  avg {dprime(qq, avg[run['step'] == s]):4.2f}"
            print(row)
            res.setdefault("dprime", {})[s] = float(dprime(
                np.concatenate([mv["ratio"][run["step"] == x] for x in quiet]), mv["ratio"][run["step"] == s]))

    # 3. Breathing (empty vs person standing still), ratio of the per-buffer means
    z_all = run["h1"].mean(axis=1) / run["h0"].mean(axis=1)
    bw = {}
    for s in steps:
        m = run["step"] == s
        if s in QUIET and run["t"][m][-1] - run["t"][m][0] >= BREATH_WINDOW:
            bw[s] = breath_windows(run["t"][m], z_all[m])
    empties = [s for s in bw if s.startswith("empty")]
    if empties:
        e = np.concatenate([bw[s] for s in empties])
        ref = np.median(e)
        print(f"\n3. Breathing-band energy, {BREATH_WINDOW:.0f} s windows (dB vs median empty)")
        print(f"   {'step':13s} {'windows':>7s} {'min':>6s} {'median':>7s} {'max':>6s}   gap to loudest empty")
        for s, v in bw.items():
            db = 10 * np.log10(v / ref)
            gap = "" if s.startswith("empty") else f"{10 * np.log10(v.min() / e.max()):+6.1f} dB" + \
                ("   (separable)" if v.min() > e.max() else "   (overlaps)")
            print(f"   {s:13s} {len(v):7d} {db.min():+6.1f} {np.median(db):+7.1f} {db.max():+6.1f}   {gap}")
        res["breath_gap"] = {s: float(10 * np.log10(v.min() / e.max())) for s, v in bw.items()
                             if not s.startswith("empty")}
        print("   note: windows overlap (slide 2 s), so they are not independent samples")

    # Figure: movement per step (left), breathing energy per step (right)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, s in enumerate(steps):
        v = mv["ratio"][run["step"] == s]
        a1.plot(np.full(len(v), i) + np.random.uniform(-0.15, 0.15, len(v)), v, ".", color="#2a78d6", ms=4)
    if "move_thr" in res:
        a1.axhline(res["move_thr"], color="#52514e", ls="--", lw=1, label=f"5% false-alarm threshold {res['move_thr']:.4f}")
        a1.legend(frameon=False, fontsize=8)
    a1.set_yscale("log"); a1.set_xticks(range(len(steps)), steps, rotation=30, ha="right")
    a1.set_ylabel("CSI ratio spread"); a1.set_title(f"Movement, per 0.5 s buffer ({lo:.2f} GHz)", loc="left")
    if empties:
        keys = list(bw)
        for i, s in enumerate(keys):
            db = 10 * np.log10(bw[s] / ref)
            a2.plot(np.full(len(db), i) + np.random.uniform(-0.15, 0.15, len(db)), db, "o", ms=5,
                    color="#898781" if s.startswith("empty") else "#eb6834")
        a2.axhline(10 * np.log10(e.max() / ref), color="#52514e", ls="--", lw=1, label="loudest empty window")
        a2.legend(frameon=False, fontsize=8)
        a2.set_xticks(range(len(keys)), keys, rotation=30, ha="right")
        a2.set_ylabel("dB vs median empty"); a2.set_title(f"Breathing-band energy, {BREATH_WINDOW:.0f} s windows", loc="left")
    for a in (a1, a2):
        a.grid(axis="y", alpha=0.3)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.tight_layout()
    png = os.path.join(folder, "analysis.png")
    fig.savefig(png, dpi=150)
    plt.close(fig)
    print(f"\n   figure: {png}")
    return res


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    results = [analyse(f) for f in sys.argv[1:]]
    if len(results) > 1:
        print("\n=== Comparison")
        for r in results:
            line = f"   {r['name']:24s} {r['lo']:.2f} GHz"
            if "move_thr" in r:
                line += f"  move thr {r['move_thr']:.4f}"
            if "dprime" in r and "other_moving" in r["dprime"]:
                line += f"  wall-move d' {r['dprime']['other_moving']:.2f}"
            if "breath_gap" in r and "other_still" in r["breath_gap"]:
                line += f"  wall-breath gap {r['breath_gap']['other_still']:+.1f} dB"
            print(line)
