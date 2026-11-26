#!/usr/bin/env python3
"""Generate a scalogram image from 50to880chirp.wav using a complex Morlet
CWT with synchronous demodulation, so that the instantaneous-frequency
ridge shows up as a band of stationary (non-rotating) phase.

Approach:
  1. Load, decimate, and CWT exactly as in morlet_chirp_image.py -- a
     log-spaced band of complex Morlet scales bracketing the chirp's
     50-880 Hz sweep.
  2. Synchronously demodulate each row: multiply row i's coefficients by
     exp(-j*2*pi*f_i*t), where f_i is that row's own analysis frequency.
     A CWT row's raw phase always rotates at roughly (signal frequency -
     f_i); removing the f_i carrier leaves only that difference. Where a
     row's frequency matches the chirp's instantaneous frequency (i.e. on
     the ridge), the residual phase's rate of change is ~0, so it stops
     rotating -- it becomes stationary/flat over time. Off the ridge the
     mismatch keeps the residual phase spinning.
  3. Render exactly as before (hue = phase, value = log magnitude). The
     ridge should now read as a smooth, near-constant-hue streak tracing
     the sweep, standing out against the still-rotating (rainbow-banded)
     phase everywhere else -- unlike the plain phase plot, where every row
     shows the same rotating-rainbow texture regardless of proximity to
     the ridge.
"""
from pathlib import Path

import numpy as np
import pywt
from util import load_wav_mono_float, hann_taper, render_phase_magnitude_image, synchronous_demodulate

# Input comes from the repo's samples/ folder; the image is written to the
# current working directory.
WAV_PATH = str(Path(__file__).resolve().parent.parent / "samples" / "50to880chirp.wav")
OUT_PATH = "50to880chirp_morlet_synchrodemod.png"
WAVELET = "cmor1.5-1.0"   # complex Morlet: bandwidth=1.5, center frequency=1.0
FREQ_MIN = 1.0             # Hz, lower edge of the scalogram
FREQ_MAX = 8000.0          # Hz, upper edge of the scalogram (top of screen)
N_SCALES = 2160             # number of log-spaced frequency rows
BAND_HEIGHT = 1             # pixels per scale row
IMG_WIDTH = 3840            # output image width (columns) -- 4K (3840x2160)
DECIMATE = 8                # downsample factor; file is 192kHz but FREQ_MAX is
                             # only 8kHz, so the full-rate CWT is wasted memory


def decimate(signal, framerate, factor):
    """FFT brick-wall low-pass then subsample, to avoid aliasing."""
    n = len(signal)
    spectrum = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(n, d=1.0 / framerate)
    cutoff = framerate / (2 * factor)
    spectrum[freqs > cutoff] = 0
    filtered = np.fft.irfft(spectrum, n=n)
    return filtered[::factor], framerate / factor


def main():
    signal, framerate = load_wav_mono_float(WAV_PATH)
    n = len(signal)
    print(f"loaded {n} samples @ {framerate} Hz ({n / framerate:.3f}s)")

    signal, framerate = decimate(signal, framerate, DECIMATE)
    n = len(signal)
    print(f"decimated to {n} samples @ {framerate:.1f} Hz ({n / framerate:.3f}s)")

    signal = hann_taper(signal)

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

    # Demodulate each row by its own (actual, pywt-reported) analysis
    # frequency so the residual phase is stationary exactly on the ridge.
    # In-place: avoids a second ~1.5GB coefficient matrix alongside `coeffs`.
    synchronous_demodulate(bands, actual_freqs, sampling_period)

    img_h = render_phase_magnitude_image(bands, IMG_WIDTH, BAND_HEIGHT, OUT_PATH)
    print(f"wrote {OUT_PATH} ({IMG_WIDTH}x{img_h}), "
          f"freq range {actual_freqs.min():.1f}-{actual_freqs.max():.1f} Hz")


if __name__ == "__main__":
    main()
