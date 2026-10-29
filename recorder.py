"""Recordings for trx.py: started and stopped from the web page, each one saved to
recordings/<time>_<name>/ with everything needed to analyse it again later:

    raw/NNNNNN.npy     untouched IQ samples of both receivers, one file per buffer (int16, lossless)
    h.npz              h0/h1 per 1024-sample chunk for every buffer
    data.csv           one row per buffer: timing, chip temperature and trx.py's measurements
    meta.json          name, trx.py's settings, a summary and a description of the files
    radio.json         the radio settings as read back from the board, and the transmitted tone
    *_snapshot.py      copies of the exact code that made the recording (trx.py, detection.py)
    figure.png         movement over time and direction over time

Written with AI assistance (Claude); the radio and signal processing are in trx.py.
"""
import csv
import json
import os
import re
import shutil
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")                # draw recording figures to files, no window
import matplotlib.pyplot as plt


class Recorder:
    """trx.py calls start()/stop() (or the page does, via page_start/page_stop), and step() once per
    buffer with that buffer's data. step() returns the folder when a recording has just been saved."""

    def __init__(self, sdr, settings, tone, vote_peak, script, save_raw=True, blocked=lambda: False,
                 folder="recordings"):
        self.sdr = sdr                  # the radio, for read-back and temperature
        self.settings = settings        # callable -> dict of trx.py's settings, stored in meta.json
        self.tone = tone                # dict describing the transmitted tone, stored in radio.json
        self.vote_peak = vote_peak      # trx.py's direction vote, for the whole-recording direction
        self.script = script            # path(s) of the code (trx.py, detection.py), copied into every recording
        self.save_raw_files = save_raw
        self.blocked = blocked          # callable -> True when a page start must be refused
        self.root = folder
        self.state = {"state": "idle", "name": "", "start_at": 0.0, "duration": 0.0, "flipped": False,
                      "folder": "", "stop": False, "t0": 0.0, "saved": ""}
        self.rows, self.h0, self.h1 = [], [], []

    # --- control ---
    @property
    def busy(self):
        return self.state["state"] != "idle"

    def start(self, name, delay, duration, flipped=False):
        """Start recording after `delay` seconds, for `duration` seconds (0 = until stop())."""
        if self.busy:
            return False
        self.state.update(state="waiting", name=name.strip() or "recording", start_at=time.time() + delay,
                          duration=duration, flipped=flipped, stop=False)
        return True

    def stop(self):
        """Stop and save (or cancel while still counting down)."""
        if self.state["state"] == "waiting":
            self.state["state"] = "idle"
        elif self.state["state"] == "recording":
            self.state["stop"] = True

    def page_start(self, q):
        """Page button: /rec_start?name=..&delay=..&duration=..&flipped=1"""
        if self.blocked():
            return
        def num(key, default):
            try:
                return max(0.0, float(q.get(key, default)))
            except ValueError:
                return default
        self.start(q.get("name", ""), num("delay", 5.0), num("duration", 30.0), q.get("flipped") == "1")

    def page_stop(self):
        self.stop()

    # --- once per buffer ---
    def step(self, now, buffer0, buffer1, h0, h1, row, t_rx):
        """Record this buffer if a recording is running. `row` is a callable returning trx.py's
        measurements for this buffer (only called while recording). Returns the folder when saved."""
        st = self.state
        if st["state"] == "waiting" and time.time() >= st["start_at"]:
            st.update(state="recording", t0=now, stop=False, folder=self._new_folder())
            self.rows.clear(); self.h0.clear(); self.h1.clear()
            print(f"recording '{st['name']}'")
        if st["state"] != "recording":
            return None
        if self.save_raw_files:
            self._save_raw(os.path.join(st["folder"], "raw", f"{len(self.rows):06d}.npy"), buffer0, buffer1)
        self.rows.append({"idx": len(self.rows),                                   # raw/<idx>.npy, h.npz row
                          "t": round(now - st["t0"], 3),
                          "wall_rx_start": round(t_rx[0], 4), "wall_rx_end": round(t_rx[1], 4),
                          "temp_c": self._temp(),
                          **row()})
        self.h0.append(h0.astype(np.complex64)); self.h1.append(h1.astype(np.complex64))
        if st["stop"] or (st["duration"] > 0 and now - st["t0"] >= st["duration"]):
            st["saved"] = self._save() if self.rows else ""
            st.update(state="idle", stop=False)
            return st["saved"]
        return None

    def status(self, now):
        """For the page."""
        st = self.state
        return {"state": st["state"], "name": st["name"], "saved": st["saved"],
                "countdown": max(0.0, st["start_at"] - time.time()),
                "elapsed": (now - st["t0"]) if st["state"] == "recording" else 0.0,
                "duration": st["duration"]}

    # --- saving ---
    def _temp(self):
        """AD9361 chip temperature in deg C (for drift analysis); NaN if not available."""
        try:
            return float(self.sdr._ctx.find_device("ad9361-phy").find_channel("temp0").attrs["input"].value) / 1000
        except Exception:
            return float("nan")

    def _readback(self):
        """The radio settings as the board reports them (not just what was asked for)."""
        out = {}
        for k in ["sample_rate", "rx_lo", "tx_lo", "rx_rf_bandwidth", "tx_rf_bandwidth", "rx_hardwaregain_chan0",
                  "rx_hardwaregain_chan1", "tx_hardwaregain_chan0", "gain_control_mode_chan0",
                  "gain_control_mode_chan1", "rx_buffer_size", "rx_enabled_channels", "tx_enabled_channels"]:
            try:
                v = getattr(self.sdr, k)
                out[k] = v if isinstance(v, (str, list)) else float(v)
            except Exception:
                out[k] = None
        return out

    def _new_folder(self):
        safe = re.sub(r"[^A-Za-z0-9_-]+", "_", self.state["name"]).strip("_") or "recording"
        folder = os.path.join(self.root, time.strftime("%Y%m%d_%H%M%S") + "_" + safe)
        os.makedirs(os.path.join(folder, "raw") if self.save_raw_files else folder, exist_ok=True)
        for script in (self.script if isinstance(self.script, (list, tuple)) else [self.script]):
            name = os.path.splitext(os.path.basename(script))[0]           # trx.py -> trx_snapshot.py
            shutil.copy(os.path.abspath(script), os.path.join(folder, f"{name}_snapshot.py"))
        with open(os.path.join(folder, "radio.json"), "w") as fh:
            json.dump({"read_back_at_start": self._readback(), "temp_c_at_start": self._temp(),
                       "tone": self.tone}, fh, indent=2)
        return folder

    @staticmethod
    def _save_raw(path, b0, b1):
        """Untouched IQ samples of both receivers, shape (2 receivers, samples, 2 = I/Q). The ADC delivers
        whole numbers, so int16 is lossless. Load: x = np.load(f); rx0 = x[0, :, 0] + 1j * x[0, :, 1]"""
        whole = np.all(b0.real == np.round(b0.real)) and max(np.abs(b0).max(), np.abs(b1).max()) < 32767
        raw = np.empty((2, len(b0), 2), np.int16 if whole else np.float32)
        for ch, b in enumerate((b0, b1)):
            raw[ch, :, 0] = b.real
            raw[ch, :, 1] = b.imag
        np.save(path, raw)

    def _save(self):
        """Write data.csv, h.npz, meta.json and figure.png for the finished recording. Returns the folder."""
        st, rows, folder = self.state, self.rows, self.state["folder"]
        with open(os.path.join(folder, "data.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        t = np.array([r["t"] for r in rows])
        np.savez(os.path.join(folder, "h.npz"), h0=np.array(self.h0), h1=np.array(self.h1), t=t)

        # Summary numbers
        mu = np.array([r["mu_ratio"] for r in rows])
        voted = [r for r in rows if r["voted"]]
        live = np.array([r["direction"] for r in rows], dtype=float)
        summary = {"buffers": len(rows), "seconds": float(t[-1]) if len(t) else 0.0,
                   "mu_ratio_median": float(np.median(mu)), "mu_ratio_p90": float(np.percentile(mu, 90)),
                   "movement_share": float(np.mean([r["moving"] for r in rows])),
                   "votes": len(voted), "live_direction_share": float(np.mean(~np.isnan(live)))}
        if voted:
            peak, agree = self.vote_peak(np.array([r["angle"] for r in voted]),
                                         np.array([r["weight"] for r in voted]))
            summary.update(recording_direction=peak, recording_agreement=agree)
        if np.any(~np.isnan(live)):
            summary.update(live_direction_median=float(np.nanmedian(live)),
                           live_direction_p25=float(np.nanpercentile(live, 25)),
                           live_direction_p75=float(np.nanpercentile(live, 75)))

        settings = self.settings()
        with open(os.path.join(folder, "meta.json"), "w") as fh:
            json.dump({"name": st["name"],
                       "started": time.strftime("%Y-%m-%d %H:%M:%S",
                                                time.localtime(time.time() - summary["seconds"])),
                       **settings,
                       "angles": "in data.csv: as seen from the antennas; figure: as the page showed it",
                       "page_view_flipped": st["flipped"], "summary": summary,
                       "files": {"raw/NNNNNN.npy": "untouched IQ samples per buffer (row idx in data.csv), "
                                                   "int16 (2, n, I/Q)" if self.save_raw_files else "not saved",
                                 "h.npz": "h0/h1 per 1024-sample chunk for every buffer, independent of any detection",
                                 "data.csv": "per-buffer measurements; columns moving, voted, weight, direction, "
                                             "agreement, n_votes, moving_filtered, presence are the live "
                                             "detector's decisions with the settings above"}},
                      fh, indent=2)

        # Figure: movement over time (top), direction votes and live direction (bottom)
        s = -1 if st["flipped"] else 1                    # same orientation as the page at the start
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
        a1.plot(t, mu, color="#2a78d6", lw=1.5)
        a1.set_yscale("log"); a1.set_ylabel(r"movement $\mu_r$")
        a1.set_title(f"{st['name']}   ({settings.get('lo_hz', 0) / 1e9:.2f} GHz)", loc="left")
        if voted:
            tv = np.array([r["t"] for r in voted]); av = s * np.array([r["angle"] for r in voted])
            wv = np.array([r["weight"] for r in voted])
            a2.scatter(tv, av, s=12 + 60 * wv / wv.max(), color="#2a78d6", alpha=0.5, lw=0,
                       label="votes (size = weight)")
            a2.axhline(s * summary["recording_direction"], color="#52514e", ls="--", lw=1,
                       label=f"whole recording: {s * summary['recording_direction']:+.0f}°")
        a2.plot(t, s * live, color="#eb6834", lw=2, label="live direction")
        a2.set_ylim(-90, 90); a2.set_yticks([-90, -45, 0, 45, 90])
        a2.set_ylabel("direction (°)" + ("  [facing the antennas]" if st["flipped"] else "  [from the antennas]"))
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
