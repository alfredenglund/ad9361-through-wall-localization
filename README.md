# Through-wall presence and direction detection with an AD9361 SDR

A school project that detects whether a person is in a room on the other side of a wall, whether they are moving or still, and roughly which direction they are in. It uses a single AD9361-based software-defined radio, with one transmitter and two receive channels.

The board transmits a constant tone. Its two receivers pick up the tone after it has bounced around the room, wall included. A person moving, or just breathing, changes the reflections slightly. The program looks for those changes.

## How it works

Everything runs in [trx.py](trx.py), one buffer at a time (262144 samples, about 0.13 s at 2 MSPS):

1. **Transmit.** TX1 sends a complex tone at 199.2 kHz above the carrier (102 cycles per 1024 samples), on a loop. The carrier is 5.8 GHz or 2.48 GHz.
2. **Channel estimate.** Each receive buffer is split into 256 chunks of 1024 samples. Each chunk is multiplied by the conjugate of the tone and averaged, which gives one complex channel value per chunk: `h0` for receiver 0 and `h1` for receiver 1.
3. **CSI ratio.** `h1 / h0` cancels anything common to both receivers, such as transmitter drift and phase noise. What remains is the difference in what the two antennas see.
4. **Movement.** `noise_ratio` compares how much `h0` and `h1` vary over the buffer with the chunk-to-chunk noise. It is about 1 for an empty room and clearly above 1 when someone moves.
5. **Direction.** The static part is removed from each channel. The phase difference between the two antennas' *changing* parts then gives an angle of arrival, `arcsin(Δφ / π)`, which assumes the antennas are about half a wavelength apart.
6. **Decisions over time** ([detection.py](detection.py)):
   - *Moving*: the median of the last 5 buffers is above the movement limit.
   - *Still*: the energy of the CSI ratio in the breathing band (0.15–0.6 Hz) over a 10 s window is 7 dB above the empty room's level for most of the last 30 s.
   - *Direction*: a weighted vote over the last 2 s. Only buffers with high coherence (one clear source) get to vote.
   - **Learn empty** records the empty room and sets the limits from it. The result is saved in `empty_ref.json` and reused after a restart.

The result is shown on a web page that you open on a phone on the same WiFi ([web_ui.py](web_ui.py)). The page shows a presence badge, a movement/breathing graph and a direction gauge. You can also start recordings from it.

## Hardware and setup

- An AD9361-based SDR with 2 RX channels and 1 TX channel, connected over USB.
- Three antennas: one for TX and two for RX. The RX antennas sit about λ/2 apart.
- Python 3 with:
  ```
  pip install numpy matplotlib pyadi-iio
  ```
  `pyadi-iio` also needs [libiio](https://github.com/analogdevicesinc/libiio) installed on the system.

The board's `URI` at the top of each script (for example `usb:5.1.5`) depends on which USB port you use. Run `iio_info -s` to find yours.

## Usage

| Script | What it does |
|---|---|
| `python trx.py` | The live system. Open the printed address on your phone, press **Learn empty** with the room empty, then watch. |
| `python survey.py 5.8` | Finds the quietest frequency in a band, with the transmitter off. Use the result as `LO` in `trx.py`. |
| `python calibrate.py full 5.8` | Guided calibration. The phone tells you where to stand, and the script saves the data and suggests thresholds. |
| `python analyze.py calibration/<folder>` | Report-ready numbers and plots from a calibration run. |
| `python reprocess.py --ref recordings/<learn_empty> recordings/<a> ...` | Re-runs saved recordings through the current detection code, so you can compare old and new recordings. |
| `python figures/make_*.py` | Rebuilds the figures in [figures/](figures/). |

Don't run two of these at the same time. They use the same board, and two transmitters on one frequency look like constant movement.

## Data in this repository

- [recordings/](recordings/): test recordings made from the web page. Each folder has `data.csv` (one row per buffer), `h.npz` (the channel estimates), `meta.json` and `radio.json` (the settings), a copy of the code that made it, and `figure.png`. The raw IQ samples (`raw/`) are several GB, so they are not included.
- [calibration/](calibration/): calibration runs from `calibrate.py`.
- [survey/](survey/): band surveys at 2.4 and 5.8 GHz.
- [figures/](figures/): figures for the report, made from the recordings.
- [data/](data/) and [tx.py](tx.py): early runs and the transmitter from the first version, which used two separate boards.

## Results

![Band survey](figures/band_survey_2_4_vs_5_8.png)
![Presence at 2.4 vs 5.8 GHz](figures/presence_2_4_vs_5_8.png)
![Direction results](figures/direction_table.png)

## Note on AI use

AI use was allowed in this project. The radio and signal processing in [trx.py](trx.py) are my own work. Some helper modules (detection, recording, the web page, reprocessing and the figure scripts) were written with AI assistance (Claude), and each of those files says so at the top.
