import json
import os
import time
from collections import deque

import numpy as np
import adi
import recorder
import web_ui

URI = "usb:5.1.5"            # board serial ...1f105137; changes with the USB port, rescan if "No device found"
FS  = 2000000              # sample rate, 2 MSPS
N   = 1024                   # tone length in samples
BIN = 102                    # cycles per N samples -> 102*FS/N = 199.2 kHz
MOVE_THRESHOLD = 0.006       # from calibration 2026-10-18: catches walking and through-wall movement
TX_GAIN = 0                  # dB, 0 = maximum transmit power (was -10). Lower it again if the receiver clips
CLIP_LEVEL = 1900            # the ADC is 12-bit (max ~2047); samples above this mean the receiver is overloaded

# Direction: weighted vote over recent buffers (robust against reflections)
DIR_WINDOW = 2.0             # seconds of votes used for one direction estimate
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
MIN_COHERENCE = 0.5          # 1 = one clear source, 0 = mix of reflections/noise; below this a buffer doesn't vote
MIN_AGREEMENT = 0.6          # share of the vote weight that must lie within +/-20 deg of the winner

# 1. connect, and read something back to prove communication works
sdr = adi.ad9361(uri=URI)
print("connected:", sdr.sample_rate, sdr.rx_lo)

# 2. configure
sdr.sample_rate = FS
sdr.rx_lo = sdr.tx_lo = 5800000000
sdr.rx_rf_bandwidth = sdr.tx_rf_bandwidth = 600000
sdr.rx_enabled_channels = [0,1]
sdr.tx_enabled_channels = [0]

sdr.gain_control_mode_chan0 = "manual"
sdr.rx_hardwaregain_chan0 = 40
sdr.tx_hardwaregain_chan0 = TX_GAIN
sdr.gain_control_mode_chan1 = "manual"
sdr.rx_hardwaregain_chan1 = 40
sdr.tx_hardwaregain_chan1 = -10

 # At sample rate FS = 2000000 it will take about half a second to fill
 # the buffer for the receiver. Providing enough data to find a human.
sdr.rx_buffer_size = 2**18

# Build the tone and transmit it on repeat
n = np.arange(N)
sdr.tx_cyclic_buffer = True

# Transmit a 199.2 kHz tone (102 turns per 1024 samples); the board loops it forever
sdr.tx(np.exp(2j * np.pi * BIN * n / N) * 2**14)

mixer = np.exp(-2j * np.pi * BIN * n / N)

#Warm up
for _ in range(4): sdr.rx()

WINDOW = 30                           # seconds of history shown
times = deque(maxlen=200)             # time axis (every buffer)
values = deque(maxlen=200)            # movement value per buffer (variation / own noise), for the graph
nr_hist = deque(maxlen=MOVE_MEDIAN)   # last noise ratios, for the median-of-5 movement decision
pres_t = deque(maxlen=1000)           # one CSI-ratio value per buffer (~2 min), never cleared
pres_z = deque(maxlen=1000)
pres_e = deque(maxlen=1000)           # (time, energy) of the still-presence windows
breath_values = deque(maxlen=200)     # complex mean ratio per buffer, only while listening
dir_votes = deque(maxlen=200)         # (time, angle, weight) for buffers that passed the direction checks
last_direction, last_direction_time = None, None   # the pin stays here when no new direction is found
BREATH_SMOOTH = 1.0           # s, average over this (breathing is 3-5 s per breath, buffer noise is much faster)
BREATH_DRIFT = 5.0            # s, +/- local mean removed = slow drift out, breathing stays
BREATH_MIN_RANGE = 0.02       # the breathing graph shows at least +/- this, so noise isn't blown up to full size
breath_axis = None            # direction of the breathing wobble, kept between updates so the curve doesn't flip

# --- Learn empty: record the empty room for a while, then put the movement limit just above it ---
learn = {"state": "idle", "start_at": 0.0, "duration": 60.0, "t0": 0.0, "values": [], "pres": []}
noise_limit = NOISE_RATIO              # movement limit (direction votes and the movement decision)
presence_median = None                 # still-presence energy of the empty room (median)
presence_limit = None                  # still present above this; None = not learned yet
empty_ref = None                       # the learned reference (dict), None = using the default


def settings_key():
    """The reference only applies to the setup it was learned with."""
    return {"lo_hz": int(sdr.rx_lo), "tx_gain": TX_GAIN, "rx_buffer": int(sdr.rx_buffer_size)}


if os.path.exists(EMPTY_REF_FILE):     # reuse the last reference if the setup hasn't changed
    try:
        _ref = json.load(open(EMPTY_REF_FILE))
        if all(_ref.get(k) == v for k, v in settings_key().items()):
            empty_ref, noise_limit = _ref, _ref["noise_limit"]
            presence_median, presence_limit = _ref.get("presence_median"), _ref.get("presence_limit")
            print(f"using empty reference from {_ref['learned_at']}: movement limit {noise_limit:.2f}")
        else:
            print("empty reference was learned with other settings: ignored, press 'Learn empty'")
    except (ValueError, KeyError):
        pass


def learn_start(q):
    """Page button: learn the empty room after a delay (time to leave the apartment)."""
    if learn["state"] != "idle" or rec.busy:
        return
    def num(key, default):
        try:
            return max(0.0, float(q.get(key, default)))
        except ValueError:
            return default
    delay, duration = num("delay", 30.0), max(PRES_WINDOW + 5, num("duration", 60.0))
    learn.update(state="waiting", start_at=time.time() + delay, duration=duration, values=[])
    # the empty room is also saved as a normal recording (raw data included), so it can be re-analysed
    rec.start("learn empty", delay, duration)


def learn_cancel():
    if learn["state"] in ("waiting", "learning"):
        rec.stop()                                   # keeps what was recorded, but nothing is learned from it
    learn["state"] = "idle"


def learn_finish(folder):
    """Set the movement limit from what the empty room produced, and save it."""
    global noise_limit, empty_ref, presence_median, presence_limit
    v = np.array(learn["values"])
    empty_ref = {**settings_key(), "learned_at": time.strftime("%Y-%m-%d %H:%M:%S"), "recording": folder,
                 "buffers": int(len(v)), "empty_median": float(np.median(v)),
                 "empty_p99": float(np.percentile(v, 99)),
                 "noise_limit": float(max(NOISE_RATIO, EMPTY_MARGIN * np.percentile(v, 99)))}
    noise_limit = empty_ref["noise_limit"]
    pres = np.array(learn["pres"])
    if len(pres) >= 5:                   # median, not p99: a neighbour passing by doesn't spoil it
        empty_ref.update(presence_median=float(np.median(pres)), presence_windows=int(len(pres)),
                         presence_margin_db=PRES_MARGIN_DB,
                         presence_limit=float(np.median(pres) * 10 ** (PRES_MARGIN_DB / 10)))
    else:
        print(f"learning was too short for still presence (needs > {PRES_WINDOW:.0f} s)")
    presence_median, presence_limit = empty_ref.get("presence_median"), empty_ref.get("presence_limit")
    json.dump(empty_ref, open(EMPTY_REF_FILE, "w"), indent=2)
    print(f"learned empty room: median {empty_ref['empty_median']:.2f}, p99 {empty_ref['empty_p99']:.2f}"
          f" -> movement limit {noise_limit:.2f}")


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


# Web page (web_ui.py): shows what this dict contains. Updated every buffer in the loop.
# Open the printed address on a phone on the same WiFi.
web = {"state": "detect_movement", "move_t": [], "move_y": [], "breath_t": [], "breath_y": [],
       "threshold": MOVE_THRESHOLD}


def recording_settings():
    """Stored in every recording's meta.json: how this program was set up when it was made."""
    return {"lo_hz": int(sdr.rx_lo), "fs": FS, "n": N, "tone_bin": BIN, "rx_buffer": int(sdr.rx_buffer_size),
            "tx_gain": TX_GAIN, "rx_gain": 40, "dir_window": DIR_WINDOW, "noise_limit": noise_limit,
            "empty_ref": empty_ref, "min_coherence": MIN_COHERENCE, "min_agreement": MIN_AGREEMENT,
            "presence": {"move_median": MOVE_MEDIAN, "window_s": PRES_WINDOW, "drift_s": PRES_DRIFT,
                         "band_hz": PRES_BAND, "margin_db": PRES_MARGIN_DB, "decide_s": PRES_DECIDE,
                         "share": PRES_SHARE, "limit": presence_limit, "empty_median": presence_median}}


# Recordings (recorder.py): started/stopped from the page, saved to recordings/<time>_<name>/
rec = recorder.Recorder(sdr, settings=recording_settings, vote_peak=vote_peak, script=__file__,
                        tone={"bin": BIN, "length": N, "amplitude": 2**14, "hz": BIN * FS / N},
                        blocked=lambda: learn["state"] != "idle")

web_ui.start(lambda: web, actions={"/rec_start": rec.page_start, "/rec_stop": rec.page_stop,
                                   "/learn_start": learn_start, "/learn_cancel": learn_cancel})

start = time.time()

state_movement = "detect_movement"
state_breathing = "detect_breathing"
current_state = state_movement

try:
    while True:
        #Receive
        t_rx0 = time.time()
        buffer0, buffer1 = sdr.rx()
        t_rx1 = time.time()

        chunks0 = buffer0.reshape(-1, N)      # -1 = "work out the number of chunks"; N = 1024 per chunk
        chunks1 = buffer1.reshape(-1, N)


        # Same tone spinning backwards, size 1: multiplying by it removes the spin.
        # Then get the average of the complex numbers
        h0 = (chunks0 * mixer).mean(axis=1)
        h1 = (chunks1 * mixer).mean(axis=1)

        # MTI on the ratio, within this buffer: std of a complex array = rms of |x - mean|,
        # so this is rms(varying) / |static|
        CSI_ratio = h1 / h0
        CSI_ratio_mean = CSI_ratio.mean()
        CSI_spread = CSI_ratio.std() / abs(CSI_ratio_mean)

        # Movement history is kept always: we need it to know when movement starts/stops
        now = time.time() - start
        times.append(now)

        #Direction: phase difference between the antennas, using only what changes
        v0 = h0 - h0.mean()                      # moving part, channel 0
        v1 = h1 - h1.mean()                      # moving part, channel 1
        c = np.mean(v1 * np.conj(v0))            # conj multiply subtracts the phases; mean weights strong chunks
        delta_phi = np.angle(c)                  # radians
        angle = np.degrees(np.arcsin(np.clip(delta_phi / np.pi, -1, 1)))   # needs antennas lambda/2 apart

        # Check 1: is there movement at all? Compare with this buffer's own white noise
        # (chunk-to-chunk differences), so it works for any buffer size, no calibration.
        power0, power1 = np.mean(np.abs(v0) ** 2), np.mean(np.abs(v1) ** 2)
        noise0 = np.mean(np.abs(np.diff(h0)) ** 2) / 2
        noise1 = np.mean(np.abs(np.diff(h1)) ** 2) / 2
        noise_ratio_now = float(np.sqrt((power0 + power1) / (noise0 + noise1)))
        moving = noise_ratio_now > noise_limit               # learned from the empty room, or the default
        # Check 2: coherence, one clear source (1) or a mix of reflections (0)
        coherence = abs(c) / np.sqrt(power0 * power1)
        # Strength of the moving part, relative to the static signal (independent of gain)
        strength = abs(c) / (abs(h0.mean()) * abs(h1.mean()))
        voted = bool(moving and coherence >= MIN_COHERENCE)
        if voted:
            dir_votes.append((now, float(angle), float(strength * coherence)))

        # Weighted vote over the last DIR_WINDOW seconds: every vote is a bump of width ~10 deg,
        # scaled by its weight; the direction is the PEAK (an average would land between
        # the person and a reflection). Only trusted if most of the weight agrees with the peak.
        recent = [(a, w) for (tv, a, w) in dir_votes if tv >= now - DIR_WINDOW]
        direction, agreement = None, 0.0
        if len(recent) >= 3:
            peak, agreement = vote_peak(np.array([a for a, _ in recent]), np.array([w for _, w in recent]))
            if agreement >= MIN_AGREEMENT:
                direction = peak
        if direction is not None:                # remember it: the pin stays here until a new one is found
            last_direction, last_direction_time = direction, now

        # --- Presence: moving OR still ---
        # Movement: median of the last MOVE_MEDIAN buffers above the limit, so one spike is ignored
        nr_hist.append(noise_ratio_now)
        values.append(noise_ratio_now)
        moving_filtered = bool(len(nr_hist) == MOVE_MEDIAN and np.median(nr_hist) > noise_limit)
        # Still: breathing-band energy of the CSI ratio over the last PRES_WINDOW seconds
        # A lone buffer far above the limit while the median isn't = a short burst of interference, not a
        # person: keep it out of the still-presence signal (repeat the previous value, so the timing stays even)
        lone_spike = noise_ratio_now > noise_limit and not moving_filtered
        z_now = complex(h1.mean() / h0.mean())
        pres_t.append(now); pres_z.append(pres_z[-1] if (lone_spike and len(pres_z)) else z_now)
        energy = presence_energy(np.array(pres_t), np.array(pres_z))
        if energy is not None:
            pres_e.append((now, energy))
        recent_e = np.array([e for (te, e) in pres_e if te >= now - PRES_DECIDE])
        still_share = float(np.mean(recent_e > presence_limit)) if (presence_limit and len(recent_e)) else 0.0
        pres_db = float(10 * np.log10(energy / presence_median)) if (energy and presence_median) else None
        if presence_limit is None:
            presence = "NO_REF"
        elif moving_filtered:
            presence = "MOVING"
        elif len(recent_e) and still_share >= PRES_SHARE:
            presence = "STILL"
        else:
            presence = "EMPTY"

        # State machine (which graph the page shows): movement graph while moving, breathing graph otherwise
        if current_state == state_movement:
            if not moving_filtered:
                current_state = state_breathing
                breath_values.clear()                # old history is full of walking: start fresh
                breath_axis = None
        elif current_state == state_breathing:
            breath_values.append(CSI_ratio_mean)
            if moving_filtered:
                current_state = state_movement

        # Overload check: a clipped receiver distorts the phase, which ruins direction and movement
        clipping = bool(max(np.abs(buffer0).max(), np.abs(buffer1).max()) > CLIP_LEVEL)

        # --- Learn empty (controlled from the page; it runs as a recording called "learn empty") ---
        wall = time.time()
        if learn["state"] == "waiting" and wall >= learn["start_at"]:
            learn.update(state="learning", t0=now, values=[], pres=[])
            print("learning the empty room")
        if learn["state"] == "learning":
            # learn on the same median-of-5 values the movement decision uses, so lone spikes don't raise the limit
            learn["values"].append(float(np.median(nr_hist)))
            if energy is not None and now - PRES_WINDOW >= learn["t0"]:
                learn["pres"].append(energy)

        # --- Recording (recorder.py): this buffer's measurements, if a recording is running ---
        saved = rec.step(now, buffer0, buffer1, h0, h1, t_rx=(t_rx0, t_rx1), row=lambda: {
            "mu_ratio": float(CSI_spread),                                  # movement on the CSI ratio
            "mu_ch0": float(h0.std() / abs(h0.mean())),                     # movement, receiver 0 alone
            "mu_ch1": float(h1.std() / abs(h1.mean())),                     # movement, receiver 1 alone
            "noise_ratio": noise_ratio_now,                                 # vs own noise (gate: noise_limit)
            "moving": bool(moving),
            "coherence": float(coherence),
            "angle": float(angle),                                          # this buffer, from the antennas
            "delta_phi_deg": float(np.degrees(delta_phi)),
            "voted": voted,
            "weight": float(strength * coherence) if voted else 0.0,
            "direction": direction if direction is not None else float("nan"),   # live voted direction
            "agreement": float(agreement),
            "n_votes": len(recent),
            "clipping": clipping,
            "moving_filtered": moving_filtered,                            # median-of-5 decision
            "presence_energy": energy if energy is not None else float("nan"),
            "presence_db": pres_db if pres_db is not None else float("nan"),   # vs empty median
            "still_share": still_share,
            "presence": presence,                                          # MOVING / STILL / EMPTY / NO_REF
        })
        if saved and learn["state"] == "learning":            # that was "Learn empty": learn from it now
            learn_finish(saved)
            learn["state"] = "idle"


        # Breathing curve over the visible window, no angles and no unwrap:
        # 1. subtract the mean -> only the change is left (MTI across buffers)
        # 2. the change wobbles back and forth along one direction in the complex plane;
        #    find that direction (angle of mean(d^2) / 2 is the main axis of the scatter)
        # 3. measure each point along that direction -> one real, signed value per buffer
        breath_t_out, breath_y_out = [], []
        if len(breath_values) >= 3:
            z = np.array(breath_values)
            # breath_values are the last len(breath_values) buffers (cleared on every state switch),
            # so their times are the last len(breath_values) entries of `times`
            t_breath = np.array(list(times)[-len(breath_values):])
            z = z / abs(z.mean())
            # 1. smooth over BREATH_SMOOTH s: buffer-to-buffer noise out, breathing (slow) stays
            z = np.array([z[np.abs(t_breath - ti) <= BREATH_SMOOTH / 2].mean() for ti in t_breath])
            # 2. remove slow drift: subtract the local mean over +/- BREATH_DRIFT s
            d = z - np.array([z[np.abs(t_breath - ti) <= BREATH_DRIFT].mean() for ti in t_breath])
            # 3. direction of the wobble; keep it pointing the same way as last update, so the curve doesn't flip
            axis = np.exp(1j * np.angle(np.mean(d ** 2)) / 2)
            if breath_axis is not None and np.real(axis * np.conj(breath_axis)) < 0:
                axis = -axis
            breath_axis = axis
            breath = np.real(d * np.conj(axis))
            breath_t_out = [float(x) for x in t_breath]
            breath_y_out = [float(b) for b in breath]

        # Fresh snapshot for the web page (plain floats/lists so it converts to JSON)
        web = {
            "state": current_state,
            "move_t": [float(x) for x in times],
            "move_y": [float(v) for v in values],
            "breath_t": breath_t_out,
            "breath_y": breath_y_out,
            "breath_min": BREATH_MIN_RANGE,
            "threshold": noise_limit,                         # dashed line on the movement graph
            "presence": presence, "pres_db": pres_db, "pres_margin": PRES_MARGIN_DB, "still_share": still_share,
            # direction: the last voted peak (held when nothing new is found), and whether it's live
            "angle": last_direction,
            "angle_live": direction is not None,
            "angle_age": None if last_direction_time is None else float(now - last_direction_time),
            "clipping": clipping,
            "angle_hist": [a for a, _ in recent],             # the individual votes (dots)
            "agreement": agreement,                           # share of the vote weight behind the peak
            "n_votes": len(recent),
            "delta_phi": float(np.degrees(delta_phi)),   # raw phase difference, for checking
            "learn": {"state": learn["state"], "countdown": max(0.0, learn["start_at"] - time.time()),
                      "elapsed": (now - learn["t0"]) if learn["state"] == "learning" else 0.0,
                      "duration": learn["duration"], "noise_limit": noise_limit,
                      "learned_at": empty_ref["learned_at"] if empty_ref else None,
                      "empty_median": empty_ref["empty_median"] if empty_ref else None,
                      "now": noise_ratio_now},
            "rec": rec.status(now),
        }

except KeyboardInterrupt:
    print("Stopped by user")
finally:
    sdr.tx_destroy_buffer()
