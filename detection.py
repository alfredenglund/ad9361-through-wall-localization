"""Decisions over time for trx.py: is someone present (moving or still), and in which direction?

trx.py computes, for every buffer, the movement and direction quantities of that buffer alone.
This module combines them over time:

    direction    weighted vote over the last DIR_WINDOW seconds (robust against reflections)
    movement     median of the last MOVE_MEDIAN buffers above the limit (single spikes ignored)
    still        breathing-band energy of the CSI ratio over PRES_WINDOW seconds, compared with
                 the empty room; present if most of the last PRES_DECIDE seconds are above it
    Learn empty  records the empty room and sets the limits from it (saved in empty_ref.json)

Written with AI assistance (Claude).
"""
import json
import os
import time
from collections import deque

import numpy as np

# Direction: weighted vote over recent buffers (robust against reflections)
DIR_WINDOW = 2.0             # seconds of votes used for one direction estimate
MIN_COHERENCE = 0.5          # 1 = one clear source, 0 = mix of reflections/noise; below this a buffer doesn't vote
MIN_AGREEMENT = 0.6          # share of the vote weight that must lie within +/-20 deg of the winner

# Empty-room reference
NOISE_RATIO = 1.5            # default movement limit (x the buffer's own noise) until "Learn empty" has run
EMPTY_REF_FILE = "empty_ref.json"   # the learned empty-room reference, reused after a restart
EMPTY_MARGIN = 1.15          # learned limit = 99th percentile of the empty room x this margin

# Presence = someone here, moving OR still (breathing, small movements)
MOVE_MEDIAN = 5              # movement = median of the last 5 buffers above the limit (single spikes ignored)
PRES_WINDOW = 10.0           # s, window for the still-presence energy
PRES_DRIFT = 2.5             # s, +/- local mean removed inside the window (slow drift out)
PRES_BAND = (0.15, 0.6)      # Hz, breathing and small body movements
PRES_MARGIN_DB = 7.0         # still present if the energy is this far above the empty room's median
PRES_DECIDE = 30.0           # s, decide over the windows of the last 30 s ...
PRES_SHARE = 0.5             # ... present if at least this share of them is above the limit


def presence_energy(t, z):
    """Breathing-band energy of the CSI ratio over the last PRES_WINDOW seconds (None until enough data).
    Drift is removed first (local mean), then the energy between PRES_BAND[0] and PRES_BAND[1] Hz is summed."""
    m = t >= t[-1] - PRES_WINDOW
    tw, zw = t[m], z[m]
    if len(tw) < 20 or tw[-1] - tw[0] < 0.9 * PRES_WINDOW:
        return None
    zw = zw / abs(zw.mean())
    hp = zw - np.array([zw[np.abs(tw - ti) <= PRES_DRIFT].mean() for ti in tw])
    fs = (len(tw) - 1) / (tw[-1] - tw[0])
    P = np.abs(np.fft.fft(hp * np.hanning(len(hp)))) ** 2 / len(hp)
    f = np.abs(np.fft.fftfreq(len(hp), 1 / fs))
    return float(P[(f >= PRES_BAND[0]) & (f <= PRES_BAND[1])].sum())


def vote_peak(angles, weights):
    """Weighted vote: every vote a bump of ~10 deg; returns (peak angle, share of weight within 20 deg)."""
    grid = np.arange(-90, 91)
    votes = (weights[:, None] * np.exp(-0.5 * ((grid[None, :] - angles[:, None]) / 10) ** 2)).sum(axis=0)
    peak = float(grid[np.argmax(votes)])
    return peak, float(weights[np.abs(angles - peak) <= 20].sum() / weights.sum())


class Detector:
    """Call update() once per buffer with that buffer's quantities from trx.py."""

    def __init__(self, settings_key):
        self.key = settings_key                    # the reference only applies to the setup it was learned with
        self.noise_limit = NOISE_RATIO             # movement limit (direction votes and the movement decision)
        self.presence_median = None                # still-presence energy of the empty room (median)
        self.presence_limit = None                 # still present above this; None = not learned yet
        self.empty_ref = None                      # the learned reference (dict), None = using the default
        self.dir_votes = deque(maxlen=200)         # (time, angle, weight) for buffers that passed the checks
        self.recent_angles = []                    # the votes of the last DIR_WINDOW seconds (for the page)
        self.last_direction, self.last_direction_time = None, None   # held when no new direction is found
        self.direction_live = False
        self.nr_hist = deque(maxlen=MOVE_MEDIAN)   # last noise ratios, for the median-of-5 movement decision
        self.pres_t = deque(maxlen=1000)           # one CSI-ratio value per buffer (~2 min), never cleared
        self.pres_z = deque(maxlen=1000)
        self.pres_e = deque(maxlen=1000)           # (time, energy) of the still-presence windows
        self.learn = {"state": "idle", "start_at": 0.0, "duration": 60.0, "t0": 0.0, "values": [], "pres": []}
        self._load_reference()

    # --- empty-room reference ---
    def _load_reference(self):
        """Reuse the last reference if the setup hasn't changed."""
        if not os.path.exists(EMPTY_REF_FILE):
            return
        try:
            ref = json.load(open(EMPTY_REF_FILE))
            if all(ref.get(k) == v for k, v in self.key.items()):
                self.empty_ref, self.noise_limit = ref, ref["noise_limit"]
                self.presence_median, self.presence_limit = ref.get("presence_median"), ref.get("presence_limit")
                print(f"using empty reference from {ref['learned_at']}: movement limit {self.noise_limit:.2f}")
            else:
                print("empty reference was learned with other settings: ignored, press 'Learn empty'")
        except (ValueError, KeyError):
            pass

    @property
    def busy(self):
        return self.learn["state"] != "idle"

    def learn_start(self, q, rec):
        """Page button: learn the empty room after a delay (time to leave the apartment)."""
        if self.busy or rec.busy:
            return
        def num(key, default):
            try:
                return max(0.0, float(q.get(key, default)))
            except ValueError:
                return default
        delay, duration = num("delay", 30.0), max(PRES_WINDOW + 5, num("duration", 60.0))
        self.learn.update(state="waiting", start_at=time.time() + delay, duration=duration, values=[])
        # the empty room is also saved as a normal recording (raw data included), so it can be re-analysed
        rec.start("learn empty", delay, duration)

    def learn_cancel(self, rec):
        if self.learn["state"] in ("waiting", "learning"):
            rec.stop()                             # keeps what was recorded, but nothing is learned from it
        self.learn["state"] = "idle"

    def recording_saved(self, folder):
        """trx.py calls this when a recording has been saved; if it was "Learn empty", learn from it now."""
        if folder and self.learn["state"] == "learning":
            self._learn_finish(folder)
            self.learn["state"] = "idle"

    def _learn_finish(self, folder):
        """Set the movement limit from what the empty room produced, and save it."""
        v = np.array(self.learn["values"])
        ref = {**self.key, "learned_at": time.strftime("%Y-%m-%d %H:%M:%S"), "recording": folder,
               "buffers": int(len(v)), "empty_median": float(np.median(v)),
               "empty_p99": float(np.percentile(v, 99)),
               "noise_limit": float(max(NOISE_RATIO, EMPTY_MARGIN * np.percentile(v, 99)))}
        pres = np.array(self.learn["pres"])
        if len(pres) >= 5:                         # median, not p99: a neighbour passing by doesn't spoil it
            ref.update(presence_median=float(np.median(pres)), presence_windows=int(len(pres)),
                       presence_margin_db=PRES_MARGIN_DB,
                       presence_limit=float(np.median(pres) * 10 ** (PRES_MARGIN_DB / 10)))
        else:
            print(f"learning was too short for still presence (needs > {PRES_WINDOW:.0f} s)")
        self.empty_ref, self.noise_limit = ref, ref["noise_limit"]
        self.presence_median, self.presence_limit = ref.get("presence_median"), ref.get("presence_limit")
        json.dump(ref, open(EMPTY_REF_FILE, "w"), indent=2)
        print(f"learned empty room: median {ref['empty_median']:.2f}, p99 {ref['empty_p99']:.2f}"
              f" -> movement limit {self.noise_limit:.2f}")

    # --- once per buffer ---
    def update(self, now, noise_ratio, angle, coherence, strength, z):
        """Combine this buffer's quantities with the history. Returns the decisions for this buffer
        (plain values, so they can go straight into a recording's data.csv)."""
        # Direction: only buffers with movement and one clear source vote, weighted by strength x coherence
        moving = noise_ratio > self.noise_limit
        voted = bool(moving and coherence >= MIN_COHERENCE)
        weight = float(strength * coherence) if voted else 0.0
        if voted:
            self.dir_votes.append((now, float(angle), weight))
        # The direction is the PEAK of the votes (an average would land between the person and a
        # reflection), and only trusted if most of the weight agrees with it.
        recent = [(a, w) for (tv, a, w) in self.dir_votes if tv >= now - DIR_WINDOW]
        self.recent_angles = [a for a, _ in recent]
        direction, agreement = None, 0.0
        if len(recent) >= 3:
            peak, agreement = vote_peak(np.array([a for a, _ in recent]), np.array([w for _, w in recent]))
            if agreement >= MIN_AGREEMENT:
                direction = peak
        self.direction_live = direction is not None
        if direction is not None:                  # remember it: the pin stays here until a new one is found
            self.last_direction, self.last_direction_time = direction, now

        # Movement: median of the last MOVE_MEDIAN buffers above the limit, so one spike is ignored
        self.nr_hist.append(noise_ratio)
        moving_filtered = bool(len(self.nr_hist) == MOVE_MEDIAN and np.median(self.nr_hist) > self.noise_limit)

        # Still: breathing-band energy of the CSI ratio over the last PRES_WINDOW seconds.
        # A lone buffer far above the limit while the median isn't = a short burst of interference, not a
        # person: keep it out of the still-presence signal (repeat the previous value, so the timing stays even)
        lone_spike = noise_ratio > self.noise_limit and not moving_filtered
        self.pres_t.append(now)
        self.pres_z.append(self.pres_z[-1] if (lone_spike and len(self.pres_z)) else z)
        energy = presence_energy(np.array(self.pres_t), np.array(self.pres_z))
        if energy is not None:
            self.pres_e.append((now, energy))
        recent_e = np.array([e for (te, e) in self.pres_e if te >= now - PRES_DECIDE])
        still_share = (float(np.mean(recent_e > self.presence_limit))
                       if (self.presence_limit and len(recent_e)) else 0.0)
        pres_db = (float(10 * np.log10(energy / self.presence_median))
                   if (energy and self.presence_median) else None)
        if self.presence_limit is None:
            presence = "NO_REF"
        elif moving_filtered:
            presence = "MOVING"
        elif len(recent_e) and still_share >= PRES_SHARE:
            presence = "STILL"
        else:
            presence = "EMPTY"

        # Learn empty (started from the page; it runs as a recording called "learn empty")
        if self.learn["state"] == "waiting" and time.time() >= self.learn["start_at"]:
            self.learn.update(state="learning", t0=now, values=[], pres=[])
            print("learning the empty room")
        if self.learn["state"] == "learning":
            # learn on the same median-of-5 values the movement decision uses, so lone spikes don't raise the limit
            self.learn["values"].append(float(np.median(self.nr_hist)))
            if energy is not None and now - PRES_WINDOW >= self.learn["t0"]:
                self.learn["pres"].append(energy)

        return {"moving": bool(moving),
                "voted": voted,
                "weight": weight,
                "direction": direction if direction is not None else float("nan"),   # live voted direction
                "agreement": float(agreement),
                "n_votes": len(recent),
                "moving_filtered": moving_filtered,                                  # median-of-5 decision
                "presence_energy": energy if energy is not None else float("nan"),
                "presence_db": pres_db if pres_db is not None else float("nan"),     # vs empty median
                "still_share": still_share,
                "presence": presence}                                                # MOVING/STILL/EMPTY/NO_REF

    # --- for the page and for recordings ---
    def learn_status(self, now, noise_ratio):
        l, ref = self.learn, self.empty_ref
        return {"state": l["state"], "countdown": max(0.0, l["start_at"] - time.time()),
                "elapsed": (now - l["t0"]) if l["state"] == "learning" else 0.0,
                "duration": l["duration"], "noise_limit": self.noise_limit,
                "learned_at": ref["learned_at"] if ref else None,
                "empty_median": ref["empty_median"] if ref else None,
                "now": noise_ratio}

    def settings(self):
        """Stored in every recording's meta.json."""
        return {"dir_window": DIR_WINDOW, "noise_limit": self.noise_limit, "empty_ref": self.empty_ref,
                "min_coherence": MIN_COHERENCE, "min_agreement": MIN_AGREEMENT,
                "presence": {"move_median": MOVE_MEDIAN, "window_s": PRES_WINDOW, "drift_s": PRES_DRIFT,
                             "band_hz": PRES_BAND, "margin_db": PRES_MARGIN_DB, "decide_s": PRES_DECIDE,
                             "share": PRES_SHARE, "limit": self.presence_limit,
                             "empty_median": self.presence_median}}
