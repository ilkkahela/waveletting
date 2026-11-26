#!/usr/bin/env python3
"""Generate an image from lofi-square.wav using a Haar wavelet transform,
colorizing pixels by the phase of the wavelet coefficients.

Approach:
  1. Load the mono PCM audio and normalize to [-1, 1].
  2. Build an analytic signal via the Hilbert transform so the Haar DWT
     coefficients are complex (real Haar coefficients of the raw signal
     would carry no phase information beyond a sign flip).
  3. Run a multilevel Haar wavedec (periodization mode, so lengths cleanly
     halve at each level) on the complex signal.
  4. Each detail/approximation level is a row-band in the output image:
     - hue     = coefficient phase (angle)
     - value   = coefficient magnitude (log-scaled, normalized)
     - rows are stacked highest frequency (detail level 1) at the top down
       to the approximation (lowest frequency) at the bottom, like a
       conventional spectrogram.
  5. Each level's coefficient row is upsampled (nearest-neighbour repeat)
     to the image width, and each level occupies an equal-height band.
"""
import wave
from pathlib import Path

import numpy as np
import pywt
from matplotlib.colors import hsv_to_rgb
import matplotlib.pyplot as plt

# Input comes from the repo's samples/ folder; the image is written to the
# current working directory.
WAV_PATH = str(Path(__file__).resolve().parent.parent / "samples" / "lofi-square.wav")
OUT_PATH = "lofi-square_haar_phase.png"
WAVELET = "haar"
MODE = "periodization"
BAND_HEIGHT = 48          # pixels per level band
IMG_WIDTH = 1024           # output image width (columns)
MAX_LEVEL = 10             # cap decomposition depth for a readable image


def hilbert_analytic(x):
    """Analytic signal via FFT (equivalent to scipy.signal.hilbert),
    implemented with plain numpy to avoid a scipy dependency."""
    n = len(x)
    spectrum = np.fft.fft(x)
    h = np.zeros(n)
    if n % 2 == 0:
        h[0] = h[n // 2] = 1
        h[1:n // 2] = 2
    else:
        h[0] = 1
        h[1:(n + 1) // 2] = 2
    return np.fft.ifft(spectrum * h)


def load_wav_mono_float(path):
    with wave.open(path, "rb") as w:
        n_channels = w.getnchannels()
        sampwidth = w.getsampwidth()
        n_frames = w.getnframes()
        framerate = w.getframerate()
        raw = w.readframes(n_frames)

    if sampwidth != 2:
        raise ValueError(f"expected 16-bit PCM, got sampwidth={sampwidth}")

    data = np.frombuffer(raw, dtype=np.int16).astype(np.float64)
    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)

    data /= 32768.0
    return data, framerate


def main():
    signal, framerate = load_wav_mono_float(WAV_PATH)
    n = len(signal)
    print(f"loaded {n} samples @ {framerate} Hz ({n / framerate:.3f}s)")

    analytic = hilbert_analytic(signal)

    max_level = min(pywt.dwt_max_level(n, WAVELET), MAX_LEVEL)
    coeffs = pywt.wavedec(analytic, WAVELET, mode=MODE, level=max_level)
    # coeffs = [cA_L, cD_L, cD_{L-1}, ..., cD_1]

    # Order rows top -> bottom as: cD_1 (finest/highest freq) ... cD_L, cA_L (coarsest)
    ordered = list(reversed(coeffs[1:])) + [coeffs[0]]
    labels = [f"cD{max_level - i}" for i in range(max_level)] + [f"cA{max_level}"]

    n_levels = len(ordered)
    img_h = n_levels * BAND_HEIGHT
    hsv = np.zeros((img_h, IMG_WIDTH, 3), dtype=np.float64)

    # Global magnitude normalization (log scale) across all levels for
    # consistent brightness comparison between bands.
    all_mags = np.concatenate([np.abs(c) for c in ordered])
    log_mags = np.log1p(all_mags)
    mag_floor = log_mags.min()
    mag_ceil = log_mags.max()
    mag_range = max(mag_ceil - mag_floor, 1e-12)

    for row_idx, c in enumerate(ordered):
        phase = np.angle(c)                       # [-pi, pi]
        hue = (phase + np.pi) / (2 * np.pi)        # [0, 1]

        mag = np.log1p(np.abs(c))
        value = (mag - mag_floor) / mag_range      # [0, 1]
        value = np.clip(value, 0.05, 1.0)           # keep silence faintly visible

        saturation = np.full_like(hue, 0.9)

        # Upsample this level's coefficients to IMG_WIDTH via nearest-neighbour repeat.
        idx = (np.arange(IMG_WIDTH) * len(c) / IMG_WIDTH).astype(int)
        idx = np.clip(idx, 0, len(c) - 1)

        band_hsv = np.stack([hue[idx], saturation[idx], value[idx]], axis=-1)
        y0 = row_idx * BAND_HEIGHT
        y1 = y0 + BAND_HEIGHT
        hsv[y0:y1, :, :] = band_hsv[np.newaxis, :, :]

    rgb = hsv_to_rgb(hsv)

    plt.imsave(OUT_PATH, rgb)
    print(f"wrote {OUT_PATH} ({IMG_WIDTH}x{img_h}), levels: {labels}")


if __name__ == "__main__":
    main()
