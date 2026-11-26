#!/usr/bin/env python3
"""Generate a scalogram image from 50to880chirp.wav using a complex Morlet
continuous wavelet transform (CWT), colorizing pixels by the phase of the
wavelet coefficients.

Approach:
  1. Load the mono PCM audio and normalize to [-1, 1].
  2. Run a CWT with a complex Morlet wavelet ('cmor1.5-1.0') across a
     log-spaced band of scales corresponding to FREQ_MIN..FREQ_MAX Hz,
     bracketing the chirp's roughly 50-880 Hz sweep. The complex Morlet
     wavelet gives complex-valued coefficients directly, so (unlike a real
     wavelet such as Haar) no Hilbert transform is needed to recover phase.
  3. Each scale is a row-band in the output image:
     - hue     = coefficient phase (angle)
     - value   = coefficient magnitude (log-scaled, normalized)
     - rows are stacked highest frequency at the top down to lowest
       frequency at the bottom, like a conventional spectrogram.
"""
from pathlib import Path

import numpy as np
import pywt
from util import load_wav_mono_float, render_phase_magnitude_image

# Input comes from the repo's samples/ folder; the image is written to the
# current working directory.
WAV_PATH = str(Path(__file__).resolve().parent.parent / "samples" / "50to880chirp.wav")
OUT_PATH = "50to880chirp_morlet_phase.png"
WAVELET = "cmor1.5-1.0"   # complex Morlet: bandwidth=1.5, center frequency=1.0
FREQ_MIN = 30.0            # Hz, lower edge of the scalogram (below the chirp)
FREQ_MAX = 1200.0          # Hz, upper edge of the scalogram (above the chirp)
N_SCALES = 200              # number of log-spaced frequency rows
BAND_HEIGHT = 3             # pixels per scale row
IMG_WIDTH = 1024            # output image width (columns)


def main():
    signal, framerate = load_wav_mono_float(WAV_PATH)
    n = len(signal)
    print(f"loaded {n} samples @ {framerate} Hz ({n / framerate:.3f}s)")

    sampling_period = 1.0 / framerate
    center_freq = pywt.central_frequency(WAVELET)

    # Log-spaced target frequencies, highest first so rows read top -> bottom
    # like a spectrogram (high frequency at top).
    freqs = np.geomspace(FREQ_MAX, FREQ_MIN, N_SCALES)
    scales = center_freq / (freqs * sampling_period)

    coeffs, actual_freqs = pywt.cwt(
        signal, scales, WAVELET, sampling_period=sampling_period, method="fft"
    )
    bands = [coeffs[i] for i in range(N_SCALES)]

    img_h = render_phase_magnitude_image(bands, IMG_WIDTH, BAND_HEIGHT, OUT_PATH)
    print(f"wrote {OUT_PATH} ({IMG_WIDTH}x{img_h}), "
          f"freq range {actual_freqs.min():.1f}-{actual_freqs.max():.1f} Hz")


if __name__ == "__main__":
    main()
