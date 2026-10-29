"""Re-run saved recordings through the CURRENT detection code (detection.py), offline.

    python reprocess.py --ref recordings/<learn empty folder> recordings/<a> recordings/<b> ...

The empty-room reference is re-learned from the --ref recording with today's logic, and every
recording is then evaluated with exactly the same settings and functions as the live program (they
are imported from detection.py, which trx.py also uses). This makes recordings made with older
versions of the program comparable, e.g. 2.4 GHz vs 5.8 GHz.

Differences from the live program: each recording starts with no history, so the first
PRES_WINDOW seconds (still-presence warm-up) are left out of the decision statistics.

Written with AI assistance (Claude).
"""
import argparse
import json
import os

import numpy as np

# The settings and functions of the live program (trx.py uses the same module)
from detection import (DIR_WINDOW, EMPTY_MARGIN, MIN_AGREEMENT, MIN_COHERENCE, MOVE_MEDIAN, NOISE_RATIO,
                       PRES_DECIDE, PRES_MARGIN_DB, PRES_SHARE, PRES_WINDOW, presence_energy, vote_peak)


def per_buffer(folder):
    """Recompute the per-buffer quantities from h.npz, exactly as trx.py's loop does."""
    z = np.load(os.path.join(folder, "h.npz"))
    h0, h1, t = z["h0"].astype(complex), z["h1"].astype(complex), z["t"]
    v0 = h0 - h0.mean(axis=1, keepdims=True)
    v1 = h1 - h1.mean(axis=1, keepdims=True)
    c = np.mean(v1 * np.conj(v0), axis=1)
    power0, power1 = np.mean(np.abs(v0) ** 2, axis=1), np.mean(np.abs(v1) ** 2, axis=1)
    noise0 = np.mean(np.abs(np.diff(h0, axis=1)) ** 2, axis=1) / 2
    noise1 = np.mean(np.abs(np.diff(h1, axis=1)) ** 2, axis=1) / 2
    return {"t": t,
            "nr": np.sqrt((power0 + power1) / (noise0 + noise1)),
            "angle": np.degrees(np.arcsin(np.clip(np.angle(c) / np.pi, -1, 1))),
            "coherence": np.abs(c) / np.sqrt(power0 * power1),
            "strength": np.abs(c) / (np.abs(h0.mean(axis=1)) * np.abs(h1.mean(axis=1))),
            "z": h1.mean(axis=1) / h0.mean(axis=1)}


def med5(nr):
    return np.array([np.median(nr[max(0, i - MOVE_MEDIAN + 1):i + 1]) for i in range(len(nr))])


def run(b, noise_limit, presence_median, presence_limit):
    """trx.py's loop, offline: per-buffer decisions."""
    t, nr = b["t"], b["nr"]
    m5 = med5(nr)
    out = {"moving_f": [], "presence": [], "pres_db": [], "direction": [], "votes": []}
    zs, pres_e, dir_votes = [], [], []
    for k in range(len(t)):
        now = t[k]
        moving_f = k >= MOVE_MEDIAN - 1 and m5[k] > noise_limit
        lone = nr[k] > noise_limit and not moving_f
        zs.append(zs[-1] if (lone and zs) else b["z"][k])
        e = presence_energy(t[:k + 1], np.array(zs))
        if e is not None:
            pres_e.append((now, e))
        recent_e = np.array([x for (te, x) in pres_e if te >= now - PRES_DECIDE])
        share = float(np.mean(recent_e > presence_limit)) if len(recent_e) else 0.0
        if moving_f:
            p = "MOVING"
        elif len(recent_e) and share >= PRES_SHARE:
            p = "STILL"
        else:
            p = "EMPTY"
        # direction
        voted = nr[k] > noise_limit and b["coherence"][k] >= MIN_COHERENCE
        if voted:
            dir_votes.append((now, b["angle"][k], b["strength"][k] * b["coherence"][k]))
        recent = [(a, w) for (tv, a, w) in dir_votes if tv >= now - DIR_WINDOW]
        direction = np.nan
        if len(recent) >= 3:
            peak, agree = vote_peak(np.array([a for a, _ in recent]), np.array([w for _, w in recent]))
            if agree >= MIN_AGREEMENT:
                direction = peak
        out["moving_f"].append(moving_f); out["presence"].append(p)
        out["pres_db"].append(10 * np.log10(e / presence_median) if e else np.nan)
        out["direction"].append(direction); out["votes"].append(voted)
    out = {k: np.array(v) for k, v in out.items()}
    out["t"] = t
    return out


def learn(folders):
    """Re-learn the empty-room reference from one or more empty recordings (pooled), with trx.py's
    current logic: movement limit from the median-of-5 values, still presence from the median energy."""
    bs = [per_buffer(f) for f in folders]
    m5s = [med5(b["nr"]) for b in bs]
    noise_limit = float(max(NOISE_RATIO, EMPTY_MARGIN * np.percentile(np.concatenate(m5s), 99)))
    energies = []
    for b, m5 in zip(bs, m5s):
        zs = []
        for k in range(len(b["t"])):
            moving_f = k >= MOVE_MEDIAN - 1 and m5[k] > noise_limit
            lone = b["nr"][k] > noise_limit and not moving_f
            zs.append(zs[-1] if (lone and zs) else b["z"][k])
            if b["t"][k] - PRES_WINDOW >= b["t"][0]:
                e = presence_energy(b["t"][:k + 1], np.array(zs))
                if e is not None:
                    energies.append(e)
    med = float(np.median(energies))
    return {"noise_limit": noise_limit, "presence_median": med,
            "presence_limit": med * 10 ** (PRES_MARGIN_DB / 10), "from": list(folders)}


def summary(name, r):
    after = r["t"] >= r["t"][0] + PRES_WINDOW                 # skip the still-presence warm-up
    p = r["presence"][after]
    d = r["direction"]
    return {"name": name,
            "present": float(np.mean(p != "EMPTY")) if len(p) else np.nan,
            "moving": float(np.mean(p == "MOVING")) if len(p) else np.nan,
            "still": float(np.mean(p == "STILL")) if len(p) else np.nan,
            "pres_db_median": float(np.nanmedian(r["pres_db"])) if np.any(~np.isnan(r["pres_db"])) else np.nan,
            "direction_median": float(np.nanmedian(d)) if np.any(~np.isnan(d)) else np.nan,
            "direction_share": float(np.mean(~np.isnan(d))),
            "decision_seconds": float(r["t"][after][-1] - r["t"][after][0]) if after.sum() > 1 else 0.0}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, nargs="+", help="empty recording(s) to learn the reference from (pooled)")
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--json", help="write the results to this file")
    args = ap.parse_args()

    ref = learn(args.ref)
    print(f"reference from {len(args.ref)} empty recording(s): movement limit {ref['noise_limit']:.2f}, "
          f"still-presence limit +{PRES_MARGIN_DB:.0f} dB over {ref['presence_median']:.3e}")
    print(f"\n{'recording':46s} {'PRESENT':>8s} {'moving':>7s} {'still':>6s} {'still-pres':>10s} "
          f"{'direction':>10s} {'decided over':>12s}")
    rows = []
    for f in args.folders:
        name = json.load(open(os.path.join(f, "meta.json")))["name"]
        s = summary(name, run(per_buffer(f), ref["noise_limit"], ref["presence_median"], ref["presence_limit"]))
        rows.append(s)
        dirtxt = f"{s['direction_median']:+.0f} deg" if not np.isnan(s["direction_median"]) else "-"
        print(f"{name:46s} {s['present']:8.0%} {s['moving']:7.0%} {s['still']:6.0%} {s['pres_db_median']:+9.1f}dB "
              f"{dirtxt:>10s} {s['decision_seconds']:10.0f} s")
    if args.json:
        json.dump({"reference": ref, "results": rows}, open(args.json, "w"), indent=2)
