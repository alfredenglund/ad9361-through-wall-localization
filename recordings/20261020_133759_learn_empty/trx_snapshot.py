import csv
import json
import os
import re
import shutil
import time
from collections import deque

import numpy as np
import adi
import matplotlib
matplotlib.use("Agg")                # draw recording figures to files, no window
import matplotlib.pyplot as plt

import phone_view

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
MIN_COHERENCE = 0.5          # 1 = one clear source, 0 = mix of reflections/noise; below this a buffer doesn't vote
MIN_AGREEMENT = 0.6          # share of the vote weight that must lie within +/-20 deg of the winner

# 1. connect, and read something back to prove communication works
sdr = adi.ad9361(uri=URI)
print("connected:", sdr.sample_rate, sdr.rx_lo)

# 2. configure
sdr.sample_rate = FS
sdr.rx_lo = sdr.tx_lo = 2480000000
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
values = deque(maxlen=200)            # CSI_spread history (movement, every buffer)
breath_values = deque(maxlen=200)     # complex mean ratio per buffer, only while listening
dir_votes = deque(maxlen=200)         # (time, angle, weight) for buffers that passed the direction checks
last_direction, last_direction_time = None, None   # the pin stays here when no new direction is found
BREATH_SMOOTH = 1.0           # s, average over this (breathing is 3-5 s per breath, buffer noise is much faster)
BREATH_DRIFT = 5.0            # s, +/- local mean removed = slow drift out, breathing stays
BREATH_MIN_RANGE = 0.02       # the breathing graph shows at least +/- this, so noise isn't blown up to full size
breath_axis = None            # direction of the breathing wobble, kept between updates so the curve doesn't flip

# --- Recording: started/stopped from the web page, each one saved to recordings/<time>_<name>/ ---
REC_SAVE_RAW = True     # also save the untouched IQ samples of every buffer (raw/NNNNNN.npy, ~2 MB each)
rec = {"state": "idle", "name": "", "start_at": 0.0, "duration": 0.0, "flipped": False, "folder": "",
       "stop": False, "t0": 0.0, "saved": ""}
rec_rows, rec_h0, rec_h1 = [], [], []


def rec_start(q):
    """Page button: start a recording after a delay (so pressing the button isn't recorded)."""
    if rec["state"] != "idle" or learn["state"] != "idle":
        return
    def num(key, default):
        try:
            return max(0.0, float(q.get(key, default)))
        except ValueError:
            return default
    rec.update(state="waiting", name=q.get("name", "").strip() or "recording",
               start_at=time.time() + num("delay", 5.0), duration=num("duration", 30.0),
               flipped=q.get("flipped") == "1", stop=False)


def rec_stop():
    """Page button: stop and save (or cancel while still counting down)."""
    if rec["state"] == "waiting":
        rec["state"] = "idle"
    elif rec["state"] == "recording":
        rec["stop"] = True


# --- Learn empty: record the empty room for a while, then put the movement limit just above it ---
learn = {"state": "idle", "start_at": 0.0, "duration": 20.0, "t0": 0.0, "values": []}
noise_limit = NOISE_RATIO              # used by the direction's movement check
empty_ref = None                       # the learned reference (dict), None = using the default


def settings_key():
    """The reference only applies to the setup it was learned with."""
    return {"lo_hz": int(sdr.rx_lo), "tx_gain": TX_GAIN, "rx_buffer": int(sdr.rx_buffer_size)}


if os.path.exists(EMPTY_REF_FILE):     # reuse the last reference if the setup hasn't changed
    try:
        _ref = json.load(open(EMPTY_REF_FILE))
        if all(_ref.get(k) == v for k, v in settings_key().items()):
            empty_ref, noise_limit = _ref, _ref["noise_limit"]
            print(f"using empty reference from {_ref['learned_at']}: movement limit {noise_limit:.2f}")
        else:
            print("empty reference was learned with other settings: ignored, press 'Learn empty'")
    except (ValueError, KeyError):
        pass


def learn_start(q):
    """Page button: learn the empty room after a delay (time to leave the apartment)."""
    if learn["state"] != "idle" or rec["state"] != "idle":
        return
    def num(key, default):
        try:
            return max(0.0, float(q.get(key, default)))
        except ValueError:
            return default
    start_at, duration = time.time() + num("delay", 30.0), max(5.0, num("duration", 20.0))
    learn.update(state="waiting", start_at=start_at, duration=duration, values=[])
    # the empty room is also saved as a normal recording (raw data included), so it can be re-analysed
    rec.update(state="waiting", name="learn empty", start_at=start_at, duration=duration, flipped=False,
               stop=False)


def learn_cancel():
    if learn["state"] == "waiting":
        rec["state"] = "idle"                        # nothing recorded yet
    elif learn["state"] == "learning":
        rec["stop"] = True                           # keep what was recorded, but don't learn from it
    learn["state"] = "idle"


def learn_finish(folder):
    """Set the movement limit from what the empty room produced, and save it."""
    global noise_limit, empty_ref
    v = np.array(learn["values"])
    empty_ref = {**settings_key(), "learned_at": time.strftime("%Y-%m-%d %H:%M:%S"), "recording": folder,
                 "buffers": int(len(v)), "empty_median": float(np.median(v)),
                 "empty_p99": float(np.percentile(v, 99)),
                 "noise_limit": float(max(NOISE_RATIO, EMPTY_MARGIN * np.percentile(v, 99)))}
    noise_limit = empty_ref["noise_limit"]
    json.dump(empty_ref, open(EMPTY_REF_FILE, "w"), indent=2)
    print(f"learned empty room: median {empty_ref['empty_median']:.2f}, p99 {empty_ref['empty_p99']:.2f}"
          f" -> movement limit {noise_limit:.2f}")


def vote_peak(angles, weights):
    """Weighted vote: every vote a bump of ~10 deg; returns (peak angle, share of weight within 20 deg)."""
    grid = np.arange(-90, 91)
    votes = (weights[:, None] * np.exp(-0.5 * ((grid[None, :] - angles[:, None]) / 10) ** 2)).sum(axis=0)
    peak = float(grid[np.argmax(votes)])
    return peak, float(weights[np.abs(angles - peak) <= 20].sum() / weights.sum())


def read_temp():
    """AD9361 chip temperature in deg C (for drift analysis); NaN if not available."""
    try:
        return float(sdr._ctx.find_device("ad9361-phy").find_channel("temp0").attrs["input"].value) / 1000
    except Exception:
        return float("nan")


def radio_readback():
    """The radio settings as the board reports them (not just what was asked for)."""
    out = {}
    for k in ["sample_rate", "rx_lo", "tx_lo", "rx_rf_bandwidth", "tx_rf_bandwidth", "rx_hardwaregain_chan0",
              "rx_hardwaregain_chan1", "tx_hardwaregain_chan0", "gain_control_mode_chan0",
              "gain_control_mode_chan1", "rx_buffer_size", "rx_enabled_channels", "tx_enabled_channels"]:
        try:
            v = getattr(sdr, k)
            out[k] = v if isinstance(v, (str, list)) else float(v)
        except Exception:
            out[k] = None
    return out


def new_recording_folder():
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", rec["name"]).strip("_") or "recording"
    folder = os.path.join("recordings", time.strftime("%Y%m%d_%H%M%S") + "_" + safe)
    os.makedirs(os.path.join(folder, "raw") if REC_SAVE_RAW else folder, exist_ok=True)
    shutil.copy(os.path.abspath(__file__), os.path.join(folder, "trx_snapshot.py"))   # the exact code used
    with open(os.path.join(folder, "radio.json"), "w") as fh:
        json.dump({"read_back_at_start": radio_readback(), "temp_c_at_start": read_temp(),
                   "tone": {"bin": BIN, "length": N, "amplitude": 2**14, "hz": BIN * FS / N}}, fh, indent=2)
    return folder


def save_raw(path, b0, b1):
    """Untouched IQ samples of both receivers, shape (2 receivers, samples, 2 = I/Q). The ADC delivers
    whole numbers, so int16 is lossless. Load: x = np.load(f); rx0 = x[0, :, 0] + 1j * x[0, :, 1]"""
    whole = np.all(b0.real == np.round(b0.real)) and max(np.abs(b0).max(), np.abs(b1).max()) < 32767
    raw = np.empty((2, len(b0), 2), np.int16 if whole else np.float32)
    for ch, b in enumerate((b0, b1)):
        raw[ch, :, 0] = b.real
        raw[ch, :, 1] = b.imag
    np.save(path, raw)


def save_recording():
    """Write data.csv, h.npz, meta.json and figure.png for the finished recording. Returns the folder."""
    folder = rec["folder"]

    with open(os.path.join(folder, "data.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rec_rows[0]))
        w.writeheader()
        w.writerows(rec_rows)
    t = np.array([r["t"] for r in rec_rows])
    np.savez(os.path.join(folder, "h.npz"), h0=np.array(rec_h0), h1=np.array(rec_h1), t=t)

    # Summary numbers
    mu = np.array([r["mu_ratio"] for r in rec_rows])
    voted = [r for r in rec_rows if r["voted"]]
    live = np.array([r["direction"] for r in rec_rows], dtype=float)
    summary = {"buffers": len(rec_rows), "seconds": float(t[-1]) if len(t) else 0.0,
               "mu_ratio_median": float(np.median(mu)), "mu_ratio_p90": float(np.percentile(mu, 90)),
               "movement_share": float(np.mean([r["moving"] for r in rec_rows])),
               "votes": len(voted), "live_direction_share": float(np.mean(~np.isnan(live)))}
    if voted:
        peak, agree = vote_peak(np.array([r["angle"] for r in voted]), np.array([r["weight"] for r in voted]))
        summary.update(recording_direction=peak, recording_agreement=agree)
    if np.any(~np.isnan(live)):
        summary.update(live_direction_median=float(np.nanmedian(live)),
                       live_direction_p25=float(np.nanpercentile(live, 25)),
                       live_direction_p75=float(np.nanpercentile(live, 75)))

    with open(os.path.join(folder, "meta.json"), "w") as fh:
        json.dump({"name": rec["name"], "started": time.strftime("%Y-%m-%d %H:%M:%S",
                                                                 time.localtime(time.time() - summary["seconds"])),
                   "lo_hz": int(sdr.rx_lo), "fs": FS, "n": N, "tone_bin": BIN, "rx_buffer": int(sdr.rx_buffer_size),
                   "tx_gain": TX_GAIN, "rx_gain": 40, "dir_window": DIR_WINDOW, "noise_limit": noise_limit,
                   "empty_ref": empty_ref,
                   "min_coherence": MIN_COHERENCE, "min_agreement": MIN_AGREEMENT,
                   "angles": "in data.csv: as seen from the antennas; figure: as the page showed it",
                   "page_view_flipped": rec["flipped"], "summary": summary,
                   "files": {"raw/NNNNNN.npy": "untouched IQ samples per buffer (row idx in data.csv), int16 (2, n, I/Q)"
                                               if REC_SAVE_RAW else "not saved",
                             "h.npz": "h0/h1 per 1024-sample chunk for every buffer, independent of any detection",
                             "data.csv": "per-buffer measurements; columns moving, voted, weight, direction, agreement,"
                                         " n_votes are the live detector's decisions with the settings above"}},
                  fh, indent=2)

    # Figure: movement over time (top), direction votes and live direction (bottom)
    s = -1 if rec["flipped"] else 1                       # same orientation as the page at the start
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    a1.plot(t, mu, color="#2a78d6", lw=1.5)
    a1.set_yscale("log"); a1.set_ylabel(r"movement $\mu_r$")
    a1.set_title(f"{rec['name']}   ({sdr.rx_lo / 1e9:.2f} GHz)", loc="left")
    if voted:
        tv = np.array([r["t"] for r in voted]); av = s * np.array([r["angle"] for r in voted])
        wv = np.array([r["weight"] for r in voted])
        a2.scatter(tv, av, s=12 + 60 * wv / wv.max(), color="#2a78d6", alpha=0.5, lw=0, label="votes (size = weight)")
        a2.axhline(s * summary["recording_direction"], color="#52514e", ls="--", lw=1,
                   label=f"whole recording: {s * summary['recording_direction']:+.0f}°")
    a2.plot(t, s * live, color="#eb6834", lw=2, label="live direction")
    a2.set_ylim(-90, 90); a2.set_yticks([-90, -45, 0, 45, 90])
    a2.set_ylabel("direction (°)" + ("  [facing the antennas]" if rec["flipped"] else "  [from the antennas]"))
    a2.set_xlabel("time (s)")
    a2.legend(frameon=False, fontsize=8, loc="upper right")
    for a in (a1, a2):
        a.grid(alpha=0.3)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    txt = (f"movement detected in {summary['movement_share']:.0%} of buffers, median $\\mu_r$ "
           f"{summary['mu_ratio_median']:.4f}  |  {summary['votes']} direction votes, live direction "
           f"{summary['live_direction_share']:.0%} of the time")
    fig.text(0.01, 0.005, txt, fontsize=8, color="#52514e")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(folder, "figure.png"), dpi=150)
    plt.close(fig)
    print(f"saved {folder}")
    return folder


# Web page: one graph that switches between movement and breathing. See PAGE below.
# Open the printed address on a phone on the same WiFi.
web = {"state": "detect_movement", "move_t": [], "move_y": [], "breath_t": [], "breath_y": [],
       "threshold": MOVE_THRESHOLD}

PAGE = """<!doctype html>
<html><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Through-wall</title>
<style>
:root { --bg:#fff; --fg:#111; --muted:#666; --grid:#e5e5e5; --line:#2563eb; --line2:#16a34a; --thr:#dc2626; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#111; --fg:#eee; --muted:#999; --grid:#2a2a2a; --line:#60a5fa; --line2:#4ade80; --thr:#f87171; }
}
body { margin:0; padding:16px; background:var(--bg); color:var(--fg); font:16px -apple-system, system-ui, sans-serif; }
.label { color:var(--muted); font-size:14px; margin:20px 0 4px; }
canvas { width:100%; height:260px; display:block; }
#status { color:var(--muted); font-size:13px; margin-top:12px; }
#badge { font-size:40px; font-weight:800; text-align:center; padding:20px; border-radius:14px; color:#fff; background:#888; }
#badge.MOVING { background:#dc2626; } #badge.BREATHING { background:#ea8c0c; } #badge.EMPTY { background:#16a34a; }
#recbox { border:1px solid var(--grid); border-radius:14px; padding:12px; margin-bottom:14px; }
#recbox.on { border-color:#dc2626; box-shadow:0 0 0 2px #dc2626 inset; }
#recbox input { font-size:16px; padding:8px; border-radius:8px; border:1px solid var(--grid); background:var(--bg); color:var(--fg); }
#recbox .row { display:flex; gap:8px; align-items:center; margin-top:8px; flex-wrap:wrap; color:var(--muted); font-size:14px; }
#recbox button { font-size:16px; padding:10px 16px; border-radius:10px; border:0; color:#fff; }
#recstatus { margin-top:8px; font-size:14px; }
</style>
</head><body>
<div class="label" style="margin-top:0">Control panel</div>
<div id="learnbox" style="border:1px solid var(--grid);border-radius:14px;padding:12px;margin-bottom:10px">
  <div class="row" style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;color:var(--muted);font-size:14px">
    start after <input id="learndelay" type="number" value="30" min="0" style="width:60px;font-size:16px;padding:8px;border-radius:8px;border:1px solid var(--grid);background:var(--bg);color:var(--fg)"> s,
    learn for <input id="learndur" type="number" value="20" min="5" style="width:60px;font-size:16px;padding:8px;border-radius:8px;border:1px solid var(--grid);background:var(--bg);color:var(--fg)"> s
  </div>
  <div style="display:flex;gap:8px;margin-top:8px">
    <button onclick="learnStart()" style="font-size:16px;padding:10px 16px;border-radius:10px;border:0;color:#fff;background:#16a34a">Learn empty</button>
    <button onclick="learnCancel()" style="font-size:16px;padding:10px 16px;border-radius:10px;border:0;color:#fff;background:#52514e">Cancel</button>
  </div>
  <div id="learnstatus" style="margin-top:8px;font-size:14px">-</div>
</div>
<div id="recbox">
  <input id="recname" placeholder="name, e.g. standing 45 left bathroom" style="width:100%;box-sizing:border-box">
  <div class="row">start after <input id="recdelay" type="number" value="5" min="0" style="width:60px"> s,
    length <input id="recdur" type="number" value="30" min="0" style="width:70px"> s (0 = until Stop)</div>
  <div class="row">
    <button onclick="recStart()" style="background:#dc2626">Start recording</button>
    <button onclick="recStop()" style="background:#52514e">Stop</button>
  </div>
  <div id="recstatus">not recording</div>
</div>
<div id="badge">WAIT</div>
<div class="label" id="caption">-</div>
<canvas id="chart"></canvas>
<div class="label">Direction (only while someone moves; 0 = straight ahead)</div>
<canvas id="dir" style="height:200px"></canvas>
<div id="angle" style="text-align:center;font-size:28px;font-weight:700">-</div>
<div id="dphi" style="text-align:center;color:var(--muted);font-size:13px">-</div>
<button id="flip" onclick="toggleFlip()" style="display:block;margin:12px auto;padding:10px 18px;font-size:15px;border-radius:10px;border:1px solid var(--grid);background:var(--bg);color:var(--fg)">View: from the antennas</button>
<div id="status">connecting...</div>
<script>
const WINDOW = 30;
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

function draw(canvas, t, y, color, log, threshold, minHalf) {
  const dpr = devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = w * dpr; canvas.height = h * dpr;
  const g = canvas.getContext("2d"); g.scale(dpr, dpr);
  if (!t.length) return;
  const tf = v => log ? Math.log10(Math.max(v, 1e-6)) : v;
  const tStart = t[t.length - 1] - WINDOW;
  const pts = [];
  for (let i = 0; i < t.length; i++) if (t[i] >= tStart && y[i] !== null) pts.push([t[i], tf(y[i])]);
  if (!pts.length) return;
  const all = pts.map(p => p[1]).concat(threshold != null ? [tf(threshold)] : []);
  let lo = Math.min(...all), hi = Math.max(...all);
  if (minHalf) { lo = Math.min(lo, -minHalf); hi = Math.max(hi, minHalf); }   // never zoom in below +/- minHalf
  if (hi - lo < 1e-9) { lo -= 0.5; hi += 0.5; }
  const pad = (hi - lo) * 0.1; lo -= pad; hi += pad;
  const X = s => (s - tStart) / WINDOW * w, Y = v => h - (v - lo) / (hi - lo) * h;
  g.strokeStyle = css("--grid"); g.fillStyle = css("--muted"); g.font = "11px system-ui"; g.lineWidth = 1;
  for (let k = 0; k <= 3; k++) {
    const v = lo + (hi - lo) * k / 3, yy = Y(v);
    g.beginPath(); g.moveTo(0, yy); g.lineTo(w, yy); g.stroke();
    g.fillText(log ? (10 ** v).toPrecision(2) : v.toPrecision(2), 4, Math.max(yy - 3, 12));
  }
  if (threshold != null) {
    g.setLineDash([6, 4]); g.strokeStyle = css("--thr");
    const yy = Y(tf(threshold));
    g.beginPath(); g.moveTo(0, yy); g.lineTo(w, yy); g.stroke();
    g.setLineDash([]);
  }
  g.strokeStyle = color; g.lineWidth = 2; g.beginPath();
  pts.forEach(([s, v], i) => i ? g.lineTo(X(s), Y(v)) : g.moveTo(X(s), Y(v)));
  g.stroke();
}

// Flip: mirror left/right, for looking at the gauge while standing in front of the antennas
let flipped = false;
try { flipped = localStorage.getItem("flip") === "1"; } catch (e) {}
function toggleFlip() {
  flipped = !flipped;
  try { localStorage.setItem("flip", flipped ? "1" : "0"); } catch (e) {}
  tick();
}

// Recording buttons
async function recStart() {
  const q = new URLSearchParams({
    name: document.getElementById("recname").value,
    delay: document.getElementById("recdelay").value,
    duration: document.getElementById("recdur").value,
    flipped: flipped ? "1" : "0",
  });
  await fetch("/rec_start?" + q, { cache: "no-store" });
  tick();
}
async function learnStart() {
  const q = new URLSearchParams({ delay: document.getElementById("learndelay").value,
                                  duration: document.getElementById("learndur").value });
  await fetch("/learn_start?" + q, { cache: "no-store" }); tick();
}
async function learnCancel() { await fetch("/learn_cancel", { cache: "no-store" }); tick(); }

function showLearn(l) {
  if (!l) return;
  const st = document.getElementById("learnstatus");
  const box = document.getElementById("learnbox");
  box.style.boxShadow = l.state === "learning" ? "0 0 0 2px #16a34a inset" : "";
  if (l.state === "waiting") st.textContent = `Leave now - learning starts in ${Math.ceil(l.countdown)} s`;
  else if (l.state === "learning") st.textContent = `Learning the empty room... ${Math.round(l.elapsed)} / ${Math.round(l.duration)} s (stay out)`;
  else st.textContent = (l.learned_at
      ? `Empty reference from ${l.learned_at}: empty ${l.empty_median.toFixed(2)}, limit ${l.noise_limit.toFixed(2)}`
      : `No empty reference yet - using default limit ${l.noise_limit.toFixed(2)}`)
    + `  |  now ${l.now.toFixed(2)}`;
}

async function recStop() { await fetch("/rec_stop", { cache: "no-store" }); tick(); }

function showRec(r) {
  const box = document.getElementById("recbox"), st = document.getElementById("recstatus");
  if (!r) return;
  box.className = r.state === "recording" ? "on" : "";
  if (r.state === "waiting") st.textContent = `"${r.name}" starts in ${Math.ceil(r.countdown)} s - get in position`;
  else if (r.state === "recording")
    st.textContent = `● RECORDING "${r.name}"  ${Math.round(r.elapsed)} s` + (r.duration > 0 ? ` / ${Math.round(r.duration)} s` : "");
  else st.textContent = r.saved ? `saved: ${r.saved}` : "not recording";
}

// Half-circle gauge: -90 deg on the left, 0 straight up (ahead), +90 on the right
function drawDir(canvas, angle, hist, live) {
  const dpr = devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = w * dpr; canvas.height = h * dpr;
  const g = canvas.getContext("2d"); g.scale(dpr, dpr);
  const cx = w / 2, cy = h - 10, R = Math.min(w / 2, h) - 20;
  const at = a => [cx + R * Math.sin(a * Math.PI / 180), cy - R * Math.cos(a * Math.PI / 180)];
  g.strokeStyle = css("--grid"); g.lineWidth = 2;
  g.beginPath(); g.arc(cx, cy, R, Math.PI, 2 * Math.PI); g.stroke();
  g.fillStyle = css("--muted"); g.font = "11px system-ui"; g.textAlign = "center";
  for (const a of [-90, -45, 0, 45, 90]) {
    const [x, y] = at(a); g.beginPath(); g.moveTo(cx, cy); g.lineTo(x, y); g.stroke();
    const [tx, ty] = [cx + (R + 12) * Math.sin(a * Math.PI / 180), cy - (R + 12) * Math.cos(a * Math.PI / 180)];
    g.fillText(a + "°", tx, Math.max(ty, 10));
  }
  g.fillStyle = css("--line");
  hist.forEach((a, i) => {                       // recent estimates: older = fainter
    const [x, y] = at(a); g.globalAlpha = 0.2 + 0.6 * (i + 1) / hist.length;
    g.beginPath(); g.arc(x, y, 6, 0, 2 * Math.PI); g.fill();
  });
  g.globalAlpha = 1;
  if (angle !== null && angle !== undefined) {
    const [x, y] = at(angle);
    g.strokeStyle = live ? css("--thr") : css("--muted"); g.lineWidth = 4;   // red = live, grey = held
    g.beginPath(); g.moveTo(cx, cy); g.lineTo(x, y); g.stroke();
  }
}

async function tick() {
  try {
    const d = await (await fetch("/data", { cache: "no-store" })).json();
    showRec(d.rec);
    showLearn(d.learn);
    const moving = d.state === "detect_movement";
    const badge = document.getElementById("badge");
    badge.textContent = moving ? "MOVING" : "BREATHING";
    badge.className = moving ? "MOVING" : "BREATHING";
    document.getElementById("caption").textContent = moving
      ? "Movement: CSI ratio spread (MTI, log scale; dashed = threshold)"
      : "Breathing: ratio deviation across buffers";
    if (moving) draw(document.getElementById("chart"), d.move_t, d.move_y, css("--line"), true, d.threshold);
    else        draw(document.getElementById("chart"), d.breath_t, d.breath_y, css("--line2"), false, null, d.breath_min);
    const s = flipped ? -1 : 1;                  // mirror when viewed from the front
    const shown = d.angle === null || d.angle === undefined ? d.angle : s * d.angle;
    drawDir(document.getElementById("dir"), shown, (d.angle_hist || []).map(a => s * a), d.angle_live);
    document.getElementById("flip").textContent = flipped ? "View: facing the antennas" : "View: from the antennas";
    const deg = a => { const v = s * a; return (v > 0 ? "+" : "") + v.toFixed(0) + "°"; };
    document.getElementById("angle").textContent =
      d.angle === null || d.angle === undefined ? "no direction yet"
      : d.angle_live ? deg(d.angle)
      : `${deg(d.angle)}  (last seen ${Math.round(d.angle_age)} s ago)`;
    document.getElementById("dphi").textContent =
      `${d.n_votes || 0} votes in 2 s, ${Math.round((d.agreement || 0) * 100)}% agree` +
      (d.delta_phi === undefined ? "" : `  |  raw phase difference ${d.delta_phi.toFixed(0)}°`);
    document.getElementById("status").textContent = (d.clipping ? "⚠ RECEIVER CLIPPING: lower TX_GAIN  |  " : "")
      + "live, updated " + new Date().toLocaleTimeString();
  } catch (e) {
    document.getElementById("status").textContent = "no connection to trx.py";
  }
}
setInterval(tick, 1000); tick();
</script>
</body></html>
"""

phone_view.start(lambda: web, page=PAGE, actions={"/rec_start": rec_start, "/rec_stop": rec_stop,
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
        values.append(CSI_spread)
  
        # State machine
        if current_state == state_movement:
            # switch to breathing when nothing moves
            if CSI_spread < MOVE_THRESHOLD:
                current_state = state_breathing
                breath_values.clear()                # old history is full of walking: start fresh
                breath_axis = None

        elif current_state == state_breathing:
            breath_values.append(CSI_ratio_mean)
            # switch back to movement if someone starts moving
            if CSI_spread > MOVE_THRESHOLD:
                current_state = state_movement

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

        # Overload check: a clipped receiver distorts the phase, which ruins direction and movement
        clipping = bool(max(np.abs(buffer0).max(), np.abs(buffer1).max()) > CLIP_LEVEL)

        # --- Learn empty (controlled from the page; it runs as a recording called "learn empty") ---
        wall = time.time()
        if learn["state"] == "waiting" and wall >= learn["start_at"]:
            learn.update(state="learning", t0=now, values=[])
            print("learning the empty room")
        if learn["state"] == "learning":
            learn["values"].append(noise_ratio_now)

        # --- Recording (controlled from the page) ---
        if rec["state"] == "waiting" and wall >= rec["start_at"]:
            rec.update(state="recording", t0=now, stop=False, folder=new_recording_folder())
            rec_rows.clear(); rec_h0.clear(); rec_h1.clear()
            print(f"recording '{rec['name']}'")
        if rec["state"] == "recording":
            if REC_SAVE_RAW:
                save_raw(os.path.join(rec["folder"], "raw", f"{len(rec_rows):06d}.npy"), buffer0, buffer1)
            rec_rows.append({
                "idx": len(rec_rows),                                           # raw/<idx>.npy, h.npz row
                "t": round(now - rec["t0"], 3),
                "wall_rx_start": round(t_rx0, 4), "wall_rx_end": round(t_rx1, 4),   # exact timing, shows gaps
                "temp_c": read_temp(),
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
            })
            rec_h0.append(h0.astype(np.complex64)); rec_h1.append(h1.astype(np.complex64))
            if rec["stop"] or (rec["duration"] > 0 and now - rec["t0"] >= rec["duration"]):
                rec["saved"] = save_recording() if rec_rows else ""
                if learn["state"] == "learning":            # this was "Learn empty": learn from it now
                    learn_finish(rec["saved"])
                    learn["state"] = "idle"
                rec.update(state="idle", stop=False)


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
            "threshold": MOVE_THRESHOLD,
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
            "rec": {"state": rec["state"], "name": rec["name"], "saved": rec["saved"],
                    "countdown": max(0.0, rec["start_at"] - time.time()),
                    "elapsed": (now - rec["t0"]) if rec["state"] == "recording" else 0.0,
                    "duration": rec["duration"]},
        }

except KeyboardInterrupt:
    print("Stopped by user")
finally:
    sdr.tx_destroy_buffer()
