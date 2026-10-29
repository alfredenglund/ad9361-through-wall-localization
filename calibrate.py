"""Guided calibration: the phone tells you where to go, rx data is recorded per step,
and at the end each situation is summarised with suggested detection thresholds.

This script TRANSMITS ITSELF (TX1 on the same board as the two receivers). Do NOT run tx.py
at the same time: two transmitters on one frequency interfere and look like constant movement.

    python calibrate.py [full|long|breath|empty|other] [2.4|5.8|<LO in MHz>]
    and open the printed address on your phone.  Example:  python calibrate.py full 5.8

Everything is saved so it can be reprocessed later with any new metric:
    calibration/calib_<stamp>.csv            one row per buffer: summary numbers (incl. waiting periods)
    calibration/calib_<stamp>_summary.json   per-step statistics and suggested thresholds
    calibration/calib_<stamp>/meta.json      radio settings, steps, versions, tone
    calibration/calib_<stamp>/h.npz          full per-chunk h0 and h1 (1024 each) for EVERY buffer
    calibration/calib_<stamp>/raw/NNNNNN.npy raw IQ of both channels (int16, lossless) for every
                                             settle/record buffer: shape (2 channels, 1048576, 2 = I/Q)
"""
import csv
import json
import os
import sys
import time

import numpy as np
import adi
import iio

import phone_view

URI = "usb:5.1.5"            # board serial ...1f105137; changes with the USB port, rescan if "No device found"
FS  = 2000000                # sample rate, 2 MSPS
N   = 1024                   # tone length in samples
BIN = 102                    # cycles per N samples -> 102*FS/N = 199.2 kHz
BANDS = {"2.4": 2480000000, "5.8": 5785000000}   # 5785 MHz: inside the 5725-5875 MHz ISM band, clear of its edges
_band = sys.argv[2] if len(sys.argv) > 2 else "2.4"
LO = BANDS[_band] if _band in BANDS else int(float(_band) * 1e6)   # "5.8", or any LO in MHz: 5800
RX_GAIN = 40
TX_GAIN = -10
RX_BUF = 1048576
WIN3 = 3.0                   # seconds per window for the breathing spread
SAVE_RAW = True              # raw IQ for every settle/record buffer: ~8 MB per buffer, ~15 MB/s while recording

# (key, what to do, seconds to get into position after pressing the button, seconds recorded)
# Key prefixes are the categories: empty_*, still_* / walking_* (same room), other_* (another room, through a wall)
STEP_SETS = {
    # Everything:  python3 calibrate.py
    "full": [
        ("empty",         "Leave. Go behind the metal door and close it.",                                        20, 30),
        ("still_2m",      "Stand completely still about 2 m in front of the receivers. Arms down, breathe normally.", 10, 30),
        ("still_5m",      "Stand completely still about 5 m in front of the receivers. Arms down, breathe normally.", 10, 30),
        ("walking",       "Walk around the room at a normal pace.",                                                5, 20),
        ("walking_slow",  "Walk slowly, small steps.",                                                             5, 20),
        ("other_still",   "Other room: go into the bathroom, close the door. Stand completely still, breathe normally.", 20, 30),
        ("other_moving",  "Other room: stay in the bathroom, move around normally.",                               5, 20),
        ("empty2",        "Leave again. Behind the door, close it.",                                              20, 30),
    ],
    # Only breathing in the other room, standing (sitting anchors the body and moves less):  python3 calibrate.py breath
    # Long recordings for the empty-vs-person decision (needs 20 s windows):  python calibrate.py long
    "long": [
        ("empty",         "Leave. Go behind the metal door and close it.",                                        20, 180),
        ("other_still",   "Other room: go into the bathroom, close the door. STAND completely still, breathe normally.", 20, 120),
        ("still_5m",      "Stand completely still about 5 m in front of the receivers. Arms down, breathe normally.", 10, 120),
        ("empty2",        "Leave again. Behind the door, close it.",                                              20, 120),
    ],
    "breath": [
        ("other_still",   "Other room: go into the bathroom, close the door. STAND completely still (don't sit), breathe normally.", 20, 30),
    ],
    # Just an empty-apartment reference, to pair with a run that had none:  python3 calibrate.py empty
    "empty": [
        ("empty",         "Leave. Go behind the metal door and close it.",                                        20, 30),
    ],
    # Just the other room:  python3 calibrate.py other
    "other": [
        ("empty",         "Leave. Go behind the metal door and close it.",                                        20, 30),
        ("other_still",   "Other room: go into the bathroom, close the door. Stand completely still, breathe normally.", 20, 30),
        ("other_moving",  "Other room: stay in the bathroom, move around normally.",                               5, 20),
        ("empty2",        "Leave again. Behind the door, close it.",                                              20, 30),
    ],
}
STEPS = STEP_SETS[sys.argv[1] if len(sys.argv) > 1 else "full"]

# --- Radio: same setup as trx.py ---
sdr = adi.ad9361(uri=URI)
sdr.sample_rate = FS
sdr.rx_lo = sdr.tx_lo = LO
sdr.rx_rf_bandwidth = sdr.tx_rf_bandwidth = 600000
sdr.rx_enabled_channels = [0, 1]
sdr.tx_enabled_channels = [0]   # TX1 on this same board, like trx.py
sdr.gain_control_mode_chan0 = sdr.gain_control_mode_chan1 = "manual"
sdr.rx_hardwaregain_chan0 = sdr.rx_hardwaregain_chan1 = RX_GAIN
sdr.tx_hardwaregain_chan0 = TX_GAIN
sdr.rx_buffer_size = RX_BUF
n = np.arange(N)
tone = np.exp(2j * np.pi * BIN * n / N) * 2**14
sdr.tx_cyclic_buffer = True
sdr.tx(tone)
mixer = np.exp(-2j * np.pi * BIN * n / N)
for _ in range(4):
    _b0, _b1 = sdr.rx()
# The ADC delivers whole numbers; then int16 storage is lossless. If not, fall back to complex64.
RAW_INT16 = bool(np.all(_b0.real == np.round(_b0.real)) and np.abs(_b0).max() < 32767)


def read_temp():
    """AD9361 die temperature in deg C, to check slow drift against temperature later. NaN if unavailable."""
    try:
        return float(sdr._ctx.find_device("ad9361-phy").find_channel("temp0").attrs["input"].value) / 1000
    except Exception:
        return float("nan")


def measure():
    """One buffer -> everything: the raw samples, the full per-chunk h0/h1, and the summary numbers.
    Same maths as trx.py."""
    t_rx0 = time.time()
    b0, b1 = sdr.rx()
    t_rx1 = time.time()
    h0 = (b0.reshape(1024, 1024) * mixer).mean(axis=1)
    h1 = (b1.reshape(1024, 1024) * mixer).mean(axis=1)
    r = h1 / h0
    return {
        "b0": b0, "b1": b1, "h0": h0, "h1": h1,
        "t_rx0": t_rx0, "t_rx1": t_rx1,          # when rx() started/returned: shows the gaps between buffers
        # The detector's movement value, identical to CSI_spread in trx.py: rms(r - mean) / |mean|
        "presence": r.std() / abs(r.mean()),
        # The earlier formula (spread of the deviation SIZES), kept only for comparison
        "presence_old": np.abs(r - r.mean()).std() / abs(r.mean()),
        # Per-channel MTI, for comparing "ch0 / ch1 / ratio" on the same data
        "mti0": h0.std() / abs(h0.mean()),
        "mti1": h1.std() / abs(h1.mean()),
        "r": r.mean(), "amp0": np.abs(h0).mean(), "amp1": np.abs(h1).mean(),
        "old0": np.unwrap(np.angle(h0)).std(), "old1": np.unwrap(np.angle(h1)).std(),
        "m0": h0.mean(), "m1": h1.mean(),
        "temp": read_temp(),
    }


def save_raw(path, b0, b1):
    """Raw IQ of both channels as int16 (the ADC's own integer values, so nothing is lost).
    Shape (2 channels, n samples, 2 = I/Q). Load with: x = np.load(path); ch0 = x[0,:,0] + 1j*x[0,:,1]"""
    raw = np.empty((2, len(b0), 2), np.int16 if RAW_INT16 else np.float32)
    for ch, b in enumerate((b0, b1)):
        raw[ch, :, 0] = b.real
        raw[ch, :, 1] = b.imag
    np.save(path, raw)


def window_spreads(t, phase):
    """Spread inside 3 s windows, straight line removed so slow drift doesn't count."""
    spreads = []
    for t0 in np.arange(t[0], t[-1] - WIN3, 1.0):
        m = (t >= t0) & (t < t0 + WIN3)
        if m.sum() >= 4:
            y = phase[m] - np.polyval(np.polyfit(t[m], phase[m], 1), t[m])
            spreads.append(y.std())
    return np.array(spreads)


def analyse(rows):
    """Summarise one step's recorded buffers."""
    t = np.array([row["t"] for row in rows])
    p = np.array([row["presence"] for row in rows])
    old = np.array([row["old_spread"] for row in rows])
    phase = np.unwrap(np.angle(np.array([row["r"] for row in rows])))

    spreads = window_spreads(t, phase)
    # "direct 3 s": the same 3 s spread on each channel's own phase, averaged over the two channels
    direct = (window_spreads(t, np.unwrap(np.angle(np.array([row["h0"] for row in rows]))))
              + window_spreads(t, np.unwrap(np.angle(np.array([row["h1"] for row in rows]))))) / 2

    # Breathing: resample to an even grid, compare 0.1-0.5 Hz (breathing) with the band just above (noise)
    fs = (len(t) - 1) / (t[-1] - t[0])
    tu = np.arange(t[0], t[-1], 1 / fs)
    y = np.interp(tu, t, phase)
    y -= np.polyval(np.polyfit(tu, y, 1), tu)
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
    f = np.fft.rfftfreq(len(y), 1 / fs)
    breath = (f >= 0.1) & (f <= 0.5)
    noise = (f >= 0.6) & (f <= 0.9 * fs / 2)
    ratio = spec[breath].mean() / spec[noise].mean() if noise.any() else float("nan")

    return {
        "presence_med": float(np.median(p)),
        "presence_p10": float(np.percentile(p, 10)),
        "presence_p90": float(np.percentile(p, 90)),
        "presence_old_med": float(np.median([row["presence_old"] for row in rows])),
        "mti0_med": float(np.median([row["mti0"] for row in rows])),
        "mti1_med": float(np.median([row["mti1"] for row in rows])),
        "temp_start": float(rows[0]["temp"]),
        "temp_end": float(rows[-1]["temp"]),
        "old_phase_med": float(np.median(old)),       # original single-board measure, mean of both channels
        "old_phase_p90": float(np.percentile(old, 90)),
        "old_phase_all": old.tolist(),
        "spread3_med": float(np.median(spreads)) if len(spreads) else float("nan"),
        "spread3_p10": float(np.percentile(spreads, 10)) if len(spreads) else float("nan"),
        "spread3_p90": float(np.percentile(spreads, 90)) if len(spreads) else float("nan"),
        "direct3_med": float(np.median(direct)) if len(direct) else float("nan"),
        "direct3_p10": float(np.percentile(direct, 10)) if len(direct) else float("nan"),
        "direct3_p90": float(np.percentile(direct, 90)) if len(direct) else float("nan"),
        "breath_ratio": float(ratio),
        "breath_bpm": float(f[breath][np.argmax(spec[breath])] * 60),
    }


def suggest(summary):
    """Thresholds halfway (geometrically) between empty and the people steps, also as multiples of empty."""
    empty = [s for s in summary if s["key"].startswith("empty")]
    still = [s for s in summary if s["key"].startswith("still")]
    walk = [s for s in summary if s["key"].startswith("walking")]
    out = {}
    if still and walk:
        # On the detector's own number (presence = CSI_spread in trx.py, i.e. MOVE_THRESHOLD):
        # halfway (geometrically) between the most restless standing and the calmest walking
        st = max(s["presence_p90"] for s in still)
        w = min(s["presence_med"] for s in walk)
        out["movement_threshold"] = float(np.sqrt(st * w))
        out["movement_x_empty"] = (float(np.sqrt(st * w) / np.median([s["presence_med"] for s in empty]))
                                   if empty else float("nan"))
        out["movement_separable"] = bool(min(s["presence_p10"] for s in walk) > max(s["presence_p90"] for s in still))
        # The same on the 3 s spread (across buffers), for comparison
        st3 = max(s["spread3_med"] for s in still)
        w3 = min(s["spread3_med"] for s in walk)
        out["movement_threshold_spread3"] = float(np.sqrt(st3 * w3))
        out["movement_separable_spread3"] = bool(min(s["spread3_p10"] for s in walk)
                                                 > max(s["spread3_p90"] for s in still))
    # Movement behind the wall vs an empty apartment, on the detector's number
    other_moving = [s for s in summary if s["key"] == "other_moving"]
    if empty and other_moving:
        out["other_moving_presence_x_empty"] = float(other_moving[0]["presence_med"]
                                                     / np.median([s["presence_med"] for s in empty]))
        out["other_moving_presence_separable"] = bool(other_moving[0]["presence_p10"]
                                                      > max(s["presence_p90"] for s in empty))
    if empty and still:
        e = max(s["spread3_med"] for s in empty)
        b = min(s["spread3_med"] for s in still)
        out["breath_spread_threshold"] = float(np.sqrt(e * b))
        out["breath_spread_x_empty"] = float(np.sqrt(e * b) / e)
        out["breath_separable"] = bool(b > 1.5 * e)
        out["breath_ratio_empty_max"] = max(s["breath_ratio"] for s in empty)
        out["breath_ratio_still_min"] = min(s["breath_ratio"] for s in still)
    # Other room, judged on its own: can each measure tell it apart from empty at all?
    other_still = [s for s in summary if s["key"] == "other_still"]
    if empty and other_still:
        o = other_still[0]
        out["other_room_spread3_separable"] = bool(o["spread3_p10"] > max(s["spread3_p90"] for s in empty))
        out["other_room_old_phase_separable"] = bool(
            np.percentile(o["old_phase_all"], 10) > max(np.percentile(s["old_phase_all"], 90) for s in empty))
        out["other_room_direct3_separable"] = bool(o["direct3_p10"] > max(s["direct3_p90"] for s in empty))
    return out


def add_x_empty(summary):
    """Each step's medians as multiples of the empty room's: the house-independent way to compare measures."""
    empty = [s for s in summary if s["key"].startswith("empty")]
    if not empty:
        return
    e_spread = np.median([s["spread3_med"] for s in empty])
    e_old = np.median([s["old_phase_med"] for s in empty])
    e_direct = np.median([s["direct3_med"] for s in empty])
    e_presence = np.median([s["presence_med"] for s in empty])
    for s in summary:
        s["presence_x_empty"] = float(s["presence_med"] / e_presence)
        s["spread3_x_empty"] = float(s["spread3_med"] / e_spread)
        s["old_phase_x_empty"] = float(s["old_phase_med"] / e_old)
        s["direct3_x_empty"] = float(s["direct3_med"] / e_direct)


# --- Shared state between the measuring loop and the web page ---
# stage: "ready" (waiting for the button) -> "settle" (get into position) -> "record" -> next step ... -> "done"
state = {"stage": "ready", "step": 1, "n_steps": len(STEPS), "text": STEPS[0][1], "remaining": 0,
         "settle": STEPS[0][2], "presence": 0.0, "amp0": 0.0, "amp1": 0.0, "summary": [], "suggest": {}, "file": ""}
go = False


def press_go():
    global go
    if state["stage"] == "ready":   # ignore stray taps mid-step, or they would skip the next wait
        go = True


skip = False


def press_skip():
    global skip
    if state["stage"] == "settle":  # "I'm already in position": start recording now
        skip = True


phone_view.start(lambda: state, page=open(os.path.join(os.path.dirname(__file__), "calibrate.html")).read(),
                 actions={"/go": press_go, "/skip": press_skip})
print("Open the address above on your phone. Each step starts when you press its button.")

os.makedirs("calibration", exist_ok=True)
stamp = time.strftime("%Y%m%d_%H%M%S")
csv_path = os.path.join("calibration", f"calib_{stamp}.csv")
run_dir = os.path.join("calibration", f"calib_{stamp}")      # everything heavy goes in here
raw_dir = os.path.join(run_dir, "raw")
os.makedirs(raw_dir, exist_ok=True)

# meta.json: enough to know exactly how this recording was made, months from now
with open(os.path.join(run_dir, "meta.json"), "w") as fm:
    json.dump({
        "started": time.strftime("%Y-%m-%d %H:%M:%S"), "uri": URI,
        "fs": FS, "n": N, "tone_bin": BIN, "tone_hz": BIN * FS / N,
        "lo_hz": int(sdr.rx_lo), "rx_gain": [float(sdr.rx_hardwaregain_chan0), float(sdr.rx_hardwaregain_chan1)],
        "tx_gain": float(sdr.tx_hardwaregain_chan0), "rx_rf_bandwidth": int(sdr.rx_rf_bandwidth),
        "rx_buffer": RX_BUF, "tone_amplitude": 2**14,
        "raw_dtype": "int16" if RAW_INT16 else "float32", "raw_layout": "(channel, sample, I/Q)",
        "steps": [{"key": k, "text": t, "settle_s": se, "record_s": re} for k, t, se, re in STEPS],
        "libiio": list(iio.version), "pyadi_iio": getattr(adi, "__version__", "?"),
        "temp_start_c": read_temp(),
    }, fm, indent=2)

# Every buffer's full h0/h1 (also while waiting for the button), saved to h.npz at the end
all_h0, all_h1, all_t, all_step, all_stage = [], [], [], [], []

def save_h():
    """All buffers' h0/h1 so far -> h.npz (overwritten each time, so the latest save has everything)."""
    if all_t:
        np.savez(os.path.join(run_dir, "h.npz"), h0=np.array(all_h0), h1=np.array(all_h1), t=np.array(all_t),
                 step=np.array(all_step), stage=np.array(all_stage))
        print(f"Saved {len(all_t)} buffers of h0/h1 to {run_dir}/h.npz")


CSV_HEADER = ["idx", "t", "t_rx0", "t_rx1", "step", "stage", "presence", "presence_old", "mti0", "mti1",
              "r_re", "r_im", "amp0", "amp1", "old0", "old1", "h0_re", "h0_im", "h1_re", "h1_im",
              "temp", "raw_file"]


def log_buffer(writer, m, key, stage, save_raw_now):
    """Write one buffer to every output. Returns its time since start."""
    idx = len(all_t)
    now = time.time() - t_start
    raw_file = ""
    if save_raw_now:
        raw_file = f"{idx:06d}.npy"
        save_raw(os.path.join(raw_dir, raw_file), m["b0"], m["b1"])
    writer.writerow([idx, f"{now:.3f}", f"{m['t_rx0'] - t_start:.3f}", f"{m['t_rx1'] - t_start:.3f}",
                     key, stage, f"{m['presence']:.6f}", f"{m['presence_old']:.6f}",
                     f"{m['mti0']:.6f}", f"{m['mti1']:.6f}", m["r"].real, m["r"].imag, m["amp0"], m["amp1"],
                     f"{m['old0']:.6f}", f"{m['old1']:.6f}", m["m0"].real, m["m0"].imag, m["m1"].real, m["m1"].imag,
                     f"{m['temp']:.2f}", raw_file])
    all_h0.append(m["h0"].astype(np.complex64))
    all_h1.append(m["h1"].astype(np.complex64))
    all_t.append(now)
    all_step.append(key)
    all_stage.append(stage)
    return now


try:
    recorded = {key: [] for key, *_ in STEPS}
    t_start = time.time()
    with open(csv_path, "w", newline="") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow(CSV_HEADER)

        for i, (key, text, settle, record) in enumerate(STEPS):
            # Wait for the button; keep measuring so the signal numbers on the page stay live.
            # These buffers are logged too (stage "wait", no raw), they cost almost nothing.
            go = False
            state = {**state, "stage": "ready", "step": i + 1, "text": text, "settle": settle, "record": record,
                     "remaining": 0}
            print(f"[{i + 1}/{len(STEPS)} {key}] waiting for the button: {text}")
            while not go:
                m = measure()
                log_buffer(writer, m, key, "wait", save_raw_now=False)
                state = {**state, "presence": float(m["presence"]), "amp0": float(m["amp0"]),
                         "amp1": float(m["amp1"])}

            step_start = time.time()
            skip = False
            while (elapsed := time.time() - step_start) < settle + record:
                if skip and elapsed < settle:
                    step_start = time.time() - settle   # jump straight to recording
                    elapsed = settle
                skip = False
                m = measure()
                stage = "settle" if elapsed < settle else "record"
                remaining = (settle - elapsed) if stage == "settle" else (settle + record - elapsed)
                now = log_buffer(writer, m, key, stage, save_raw_now=SAVE_RAW)
                fcsv.flush()
                if stage == "record":
                    recorded[key].append({"t": now, "presence": m["presence"], "presence_old": m["presence_old"],
                                          "mti0": m["mti0"], "mti1": m["mti1"], "temp": m["temp"],
                                          "r": m["r"], "old_spread": (m["old0"] + m["old1"]) / 2,
                                          "h0": m["m0"], "h1": m["m1"]})
                state = {**state, "stage": stage, "step": i + 1, "text": text, "remaining": max(0, round(remaining)),
                         "presence": float(m["presence"]), "amp0": float(m["amp0"]), "amp1": float(m["amp1"])}
                print(f"[{i + 1}/{len(STEPS)} {key} {stage}] {remaining:4.0f} s | presence {m['presence']:.4f}")

    save_h()   # straight away: don't depend on the program being stopped nicely
    summary = [{"key": key, **analyse(recorded[key])} for key, *_ in STEPS]
    add_x_empty(summary)
    sug = suggest(summary)
    for s in summary:
        del s["old_phase_all"]   # only needed by suggest(); keeps the json and the page small
    with open(csv_path.replace(".csv", "_summary.json"), "w") as fj:
        json.dump({"steps": summary, "suggest": sug}, fj, indent=2)
    state = {**state, "stage": "done", "summary": summary, "suggest": sug, "file": f"{csv_path} + {run_dir}"}

    print(f"\nSaved {csv_path}")
    print(f"{'step':13} {'old phase':>9} {'x empty':>8} {'3s spread':>10} {'x empty':>8} "
          f"{'direct 3s':>10} {'x empty':>8} {'breath ratio':>13} {'bpm':>5}")
    for s in summary:
        print(f"{s['key']:13} {s['presence_med']:9.4f} {s.get('presence_x_empty', float('nan')):8.1f} "
              f"{s['old_phase_med']:9.4f} {s.get('old_phase_x_empty', float('nan')):8.1f} "
              f"{s['spread3_med']:10.4f} {s.get('spread3_x_empty', float('nan')):8.1f} "
              f"{s['direct3_med']:10.4f} {s.get('direct3_x_empty', float('nan')):8.1f} "
              f"{s['breath_ratio']:13.1f} {s['breath_bpm']:5.0f}")
    print(json.dumps(sug, indent=2))
    print("\nResults are on the phone page too. Ctrl+C to quit.")
    while True:
        time.sleep(1)

except KeyboardInterrupt:
    print("Stopped by user")
finally:
    save_h()
    sdr.tx_destroy_buffer()   # stop transmitting
    sdr.rx_destroy_buffer()
