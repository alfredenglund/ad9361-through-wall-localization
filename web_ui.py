"""Web page for trx.py, to be opened on a phone on the same WiFi.

Shows the presence badge, the movement / breathing graph and the direction gauge, and has the
control panel (Learn empty, Start / Stop recording). trx.py calls LiveView.update() once per
buffer; the page fetches LiveView.data from /data once a second.

Written with AI assistance (Claude); the radio and signal processing are in trx.py.
"""
from collections import deque

import numpy as np

import detection
import phone_view

BREATH_SMOOTH = 1.0           # s, average over this (breathing is 3-5 s per breath, buffer noise is much faster)
BREATH_DRIFT = 5.0            # s, +/- local mean removed = slow drift out, breathing stays
BREATH_MIN_RANGE = 0.02       # the breathing graph shows at least +/- this, so noise isn't blown up to full size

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
    learn for <input id="learndur" type="number" value="60" min="15" style="width:60px;font-size:16px;padding:8px;border-radius:8px;border:1px solid var(--grid);background:var(--bg);color:var(--fg)"> s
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
<div id="presline" style="text-align:center;color:var(--muted);font-size:13px;margin-top:6px">-</div>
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
    const P = { MOVING: ["PRESENT \u00b7 moving", "MOVING"], STILL: ["PRESENT \u00b7 still", "BREATHING"],
                EMPTY: ["EMPTY", "EMPTY"], NO_REF: ["LEARN EMPTY FIRST", ""] }[d.presence] || ["WAIT", ""];
    badge.textContent = P[0]; badge.className = P[1];
    document.getElementById("presline").textContent = d.pres_db === null || d.pres_db === undefined
      ? "still presence: collecting 10 s..."
      : `still presence: ${d.pres_db >= 0 ? "+" : ""}${d.pres_db.toFixed(1)} dB vs empty (limit +${d.pres_margin} dB), `
        + `${Math.round(d.still_share * 100)}% of the last 30 s above`;
    document.getElementById("caption").textContent = moving
      ? "Movement: variation / own noise (log scale; dashed = learned limit)"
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


def start(get_data, actions, port=8000):
    """Serve the page in the background. get_data() returns the dict shown on the page;
    actions maps the page's buttons (e.g. "/rec_start") to functions in trx.py."""
    phone_view.start(get_data, port=port, page=PAGE, actions=actions)


class LiveView:
    """What the page shows. update() once per buffer; `data` is the latest snapshot for /data."""

    def __init__(self):
        self.times = deque(maxlen=200)            # time axis (every buffer)
        self.values = deque(maxlen=200)           # movement value per buffer (variation / own noise)
        self.breath_values = deque(maxlen=200)    # complex mean ratio per buffer, only while nobody moves
        self.breath_axis = None                   # direction of the breathing wobble, kept so the curve doesn't flip
        self.state = "detect_movement"            # which graph: movement graph while moving, breathing otherwise
        self.data = {"state": self.state, "move_t": [], "move_y": [], "breath_t": [], "breath_y": []}

    def update(self, now, noise_ratio, ratio_mean, delta_phi, clipping, det, d, rec_status):
        self.times.append(now)
        self.values.append(noise_ratio)

        # Which graph: movement while moving, breathing otherwise (the breathing history restarts each time)
        if self.state == "detect_movement":
            if not d["moving_filtered"]:
                self.state = "detect_breathing"
                self.breath_values.clear()        # old history is full of walking: start fresh
                self.breath_axis = None
        elif self.state == "detect_breathing":
            self.breath_values.append(ratio_mean)
            if d["moving_filtered"]:
                self.state = "detect_movement"

        # Breathing curve over the visible window, no angles and no unwrap:
        # 1. smooth over BREATH_SMOOTH s and subtract the local mean over +/- BREATH_DRIFT s
        # 2. the change wobbles back and forth along one direction in the complex plane;
        #    find that direction (angle of mean(d^2) / 2 is the main axis of the scatter)
        # 3. measure each point along that direction -> one real, signed value per buffer
        breath_t, breath_y = [], []
        if len(self.breath_values) >= 3:
            z = np.array(self.breath_values)
            t = np.array(list(self.times)[-len(self.breath_values):])
            z = z / abs(z.mean())
            z = np.array([z[np.abs(t - ti) <= BREATH_SMOOTH / 2].mean() for ti in t])
            dz = z - np.array([z[np.abs(t - ti) <= BREATH_DRIFT].mean() for ti in t])
            axis = np.exp(1j * np.angle(np.mean(dz ** 2)) / 2)
            if self.breath_axis is not None and np.real(axis * np.conj(self.breath_axis)) < 0:
                axis = -axis
            self.breath_axis = axis
            breath_t = [float(x) for x in t]
            breath_y = [float(b) for b in np.real(dz * np.conj(axis))]

        # Fresh snapshot for the page (plain floats/lists so it converts to JSON)
        self.data = {
            "state": self.state,
            "move_t": [float(x) for x in self.times],
            "move_y": [float(v) for v in self.values],
            "breath_t": breath_t,
            "breath_y": breath_y,
            "breath_min": BREATH_MIN_RANGE,
            "threshold": det.noise_limit,                    # dashed line on the movement graph
            "presence": d["presence"],
            "pres_db": None if np.isnan(d["presence_db"]) else d["presence_db"],
            "pres_margin": detection.PRES_MARGIN_DB,
            "still_share": d["still_share"],
            # direction: the last voted peak (held when nothing new is found), and whether it's live
            "angle": det.last_direction,
            "angle_live": det.direction_live,
            "angle_age": None if det.last_direction_time is None else float(now - det.last_direction_time),
            "angle_hist": det.recent_angles,                 # the individual votes (dots)
            "agreement": d["agreement"],                     # share of the vote weight behind the peak
            "n_votes": d["n_votes"],
            "delta_phi": float(np.degrees(delta_phi)),       # raw phase difference, for checking
            "clipping": clipping,
            "learn": det.learn_status(now, noise_ratio),
            "rec": rec_status,
        }
