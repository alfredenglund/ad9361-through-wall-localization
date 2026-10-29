import time

import numpy as np
import adi

import detection      # decisions over time: presence, direction vote, Learn empty
import recorder       # recordings started from the page
import web_ui         # the web page (phone)

URI = "usb:5.1.5"            # board serial ...1f105137; changes with the USB port, rescan if "No device found"
FS  = 2000000              # sample rate, 2 MSPS
N   = 1024                   # tone length in samples
BIN = 102                    # cycles per N samples -> 102*FS/N = 199.2 kHz
LO  = 5800000000             # carrier frequency (2480000000 for 2.4 GHz)
TX_GAIN = 0                  # dB, 0 = maximum transmit power (was -10). Lower it again if the receiver clips
RX_GAIN = 40                 # dB
CLIP_LEVEL = 1900            # the ADC is 12-bit (max ~2047); samples above this mean the receiver is overloaded

# 1. connect, and read something back to prove communication works
sdr = adi.ad9361(uri=URI)
print("connected:", sdr.sample_rate, sdr.rx_lo)

# 2. configure
sdr.sample_rate = FS
sdr.rx_lo = sdr.tx_lo = LO
sdr.rx_rf_bandwidth = sdr.tx_rf_bandwidth = 600000
sdr.rx_enabled_channels = [0,1]
sdr.tx_enabled_channels = [0]

sdr.gain_control_mode_chan0 = "manual"
sdr.rx_hardwaregain_chan0 = RX_GAIN
sdr.tx_hardwaregain_chan0 = TX_GAIN
sdr.gain_control_mode_chan1 = "manual"
sdr.rx_hardwaregain_chan1 = RX_GAIN

# At sample rate FS = 2000000 it takes about 0.13 s to fill the buffer for the receiver
sdr.rx_buffer_size = 2**18

# Build the tone and transmit it on repeat
n = np.arange(N)
sdr.tx_cyclic_buffer = True

# A 199.2 kHz tone (102 turns per 1024 samples)
# Complex, not a sine since a sine is two tones (+199.2 and -199.2 kHz), so half the power would go to a second frequency
tone = np.exp(2j * np.pi * BIN * n / N)

# Transmit it with this ampltitude 2**14 (about half of the DAC's range)
sdr.tx(tone * 2**14)

# Our mixer, the complex conjugate of our town. Multiplying with this mixer, removes teh spin and gives us the ampktitude and phase of channel h
mixer = np.conj(tone)

#Warm up
for _ in range(4): sdr.rx()

# Decisions over time (detection.py), recordings (recorder.py) and the web page (web_ui.py)
# NOT WRITTEN BY ME
det = detection.Detector(settings_key={"lo_hz": int(sdr.rx_lo), "tx_gain": TX_GAIN,
                                       "rx_buffer": int(sdr.rx_buffer_size)})
rec = recorder.Recorder(sdr, script=[__file__, detection.__file__], vote_peak=detection.vote_peak, blocked=lambda: det.busy,
                        tone={"bin": BIN, "length": N, "amplitude": 2**14, "hz": BIN * FS / N},
                        settings=lambda: {"lo_hz": int(sdr.rx_lo), "fs": FS, "n": N, "tone_bin": BIN,
                                          "rx_buffer": int(sdr.rx_buffer_size), "tx_gain": TX_GAIN,
                                          "rx_gain": RX_GAIN, **det.settings()})
view = web_ui.LiveView()
web_ui.start(lambda: view.data, actions={"/rec_start": rec.page_start, "/rec_stop": rec.page_stop,
                                         "/learn_start": lambda q: det.learn_start(q, rec),
                                         "/learn_cancel": lambda: det.learn_cancel(rec)})

start = time.time()

try:
    while True:
        #Receive
        t_rx0 = time.time()

        #262144 samples in this case.
        buffer0, buffer1 = sdr.rx()
        
        t_rx1 = time.time()
        now = time.time() - start

        #Turn our samples into chunks, each containing in this case 1024 samples. Giving us 256 chunks
        chunks0 = buffer0.reshape(-1, N)    
        chunks1 = buffer1.reshape(-1, N)

        # Channel estimate per chunk, first we use the mixer to remove the spin, and then we average it.
        h0 = (chunks0 * mixer).mean(axis=1)
        h1 = (chunks1 * mixer).mean(axis=1)

        #Dividing the channels, gives us the CSI ratio, and removing any variations like noise and drift in the transmitter 
        #as that is a common denominator for both h0 and h1
        CSI_ratio = h1 / h0

        #The mean over the buffer is the static part: the direct path, walls and furnitur
        CSI_ratio_mean = CSI_ratio.mean()

        #The spread around that mean is what changed, i.e. the movement metric.
        #Get the variation relative to the static signal CSI_ratio_mean, because then the number does not
        #depend on how strong the signal is (TX power, RX gain, distance), so values can be compared
        CSI_spread = CSI_ratio.std() / abs(CSI_ratio_mean)

        #Direction: the phase difference between the two antennas, using only what changes.
        #Remove the static part (mean) from each channel
        v0 = h0 - h0.mean()
        v1 = h1 - h1.mean()

        #Multiplying by the complex conjugate subtracts the phases for every chunk of samples.
        #Taking the mean adds them up as arrows, so chunks where the reflection is strong count the most,

        c = np.mean(v1 * np.conj(v0))
        delta_phi = np.angle(c)

        #Turn the phase difference into the direction, in degrees
        angle = np.degrees(np.arcsin(np.clip(delta_phi / np.pi, -1, 1)))

        #Is there movement at all? h0 holds 256 chunk values
        #how much the 256 values vary around their mean (v0 = h0 - mean) = movement + noise
        power0, power1 = np.mean(np.abs(v0) ** 2), np.mean(np.abs(v1) ** 2)

        #Calculate the noise in the chunks by comparing neighbouring chunks to each other. In that small gap a person cant move.
        noise0 = np.mean(np.abs(np.diff(h0)) ** 2) / 2
        noise1 = np.mean(np.abs(np.diff(h1)) ** 2) / 2

        #Now we compare the variation in the buffer and the noise in the buffer.
        #About 1 when only noise, clearly above 1 when someone moves.
        noise_ratio = float(np.sqrt((power0 + power1) / (noise0 + noise1)))

        # 1 = both antennas see the same changes from one clear source, 0 = a mix of reflections or noise.
        coherence = abs(c) / np.sqrt(power0 * power1)

        #Compare the moving part with the static part, so strong movements count more in the 
        #Used when voting for the direction
        strength = abs(c) / (abs(h0.mean()) * abs(h1.mean()))

        # Overload check: a clipped receiver distorts the phase, which ruins direction and movement
        clipping = bool(max(np.abs(buffer0).max(), np.abs(buffer1).max()) > CLIP_LEVEL)

        # Decisions over time: presence (moving / still / empty) and the voted direction
        d = det.update(now, noise_ratio, angle, coherence, strength, complex(h1.mean() / h0.mean()))

        # This buffer's measurements, saved if a recording is running
        measurements = {
            "mu_ratio": float(CSI_spread),                     # movement on the CSI ratio
            "mu_ch0": float(h0.std() / abs(h0.mean())),        # movement, receiver 0 alone
            "mu_ch1": float(h1.std() / abs(h1.mean())),        # movement, receiver 1 alone
            "noise_ratio": noise_ratio,
            "coherence": float(coherence),
            "angle": float(angle),                             # this buffer, from the antennas
            "delta_phi_deg": float(np.degrees(delta_phi)),
            "clipping": clipping,
        }
        saved = rec.step(now, buffer0, buffer1, h0, h1, t_rx=(t_rx0, t_rx1), row=lambda: {**measurements, **d})
        det.recording_saved(saved)

        # Update the web page
        view.update(now, noise_ratio, CSI_ratio_mean, delta_phi, clipping, det, d, rec.status(now))

except KeyboardInterrupt:
    print("Stopped by user")
finally:
    sdr.tx_destroy_buffer()
