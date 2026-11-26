#!/usr/bin/env python3
"""Shared helpers for wavelet-based audio visualization scripts."""
import wave
import numpy as np
from matplotlib.colors import hsv_to_rgb
import matplotlib.pyplot as plt


_PCM_DTYPES = {
    2: (np.int16, 32768.0),
    4: (np.int32, 2147483648.0),
}


def load_wav_mono_float(path):
    """Load a 16- or 32-bit PCM WAV file as a mono float64 signal in [-1, 1]."""
    with wave.open(path, "rb") as w:
        n_channels = w.getnchannels()
        sampwidth = w.getsampwidth()
        n_frames = w.getnframes()
        framerate = w.getframerate()
        raw = w.readframes(n_frames)

    if sampwidth not in _PCM_DTYPES:
        raise ValueError(f"expected 16- or 32-bit PCM, got sampwidth={sampwidth}")
    dtype, full_scale = _PCM_DTYPES[sampwidth]

    data = np.frombuffer(raw, dtype=dtype).astype(np.float64)
    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)

    data /= full_scale
    return data, framerate


def hann_taper(signal):
    """Apply a Hann window taper to the whole signal.

    The wav's abrupt start/stop otherwise acts like a step discontinuity,
    which the CWT reads as broadband energy smeared across the boundary
    (on top of the usual cone-of-influence edge effects). Tapering the
    ends to zero removes that artificial discontinuity.
    """
    return signal * np.hanning(len(signal))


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


def synchronous_demodulate(bands, freqs, sampling_period):
    """Demodulate each CWT row by its own analysis frequency.

    A complex Morlet CWT row at frequency f is a heterodyne of the signal
    against a fixed reference oscillator at f: even on resonance the raw
    coefficient still carries that f-Hz carrier, and off resonance its
    phase rotates at (signal's instantaneous frequency - f). Multiplying
    row i by exp(-j*2*pi*freqs[i]*t) strips the carrier, so the residual
    phase's rate of change is exactly (instantaneous frequency - f).

    Wherever a row's frequency matches the signal's true instantaneous
    frequency -- i.e. along a ridge -- that residual phase stops advancing
    and becomes stationary (flat) in time; away from a ridge it keeps
    rotating. This makes ridges show up as locally constant-hue streaks
    when the demodulated bands are rendered with
    render_phase_magnitude_image, instead of the smoothly rotating hue a
    plain (non-demodulated) phase plot shows everywhere.

    Mutates each band in place (via `*=`) rather than allocating a second
    full-size copy -- at the scale/width these CWT scripts already run at,
    a duplicate coefficient matrix is the difference between fitting in
    memory and getting OOM-killed. If `bands` is a list of views into a
    single 2D array (e.g. `[coeffs[i] for i in range(n)]`), the underlying
    array is demodulated in place. Returns `bands` for chaining.
    """
    for band, f in zip(bands, freqs):
        t = np.arange(len(band)) * sampling_period
        band *= np.exp(-1j * 2 * np.pi * f * t)
    return bands


def render_phase_magnitude_image(bands, img_width, band_height, out_path, saturation=0.9):
    """Render complex-valued coefficient rows ("bands", ordered top -> bottom
    as they should appear in the image) into a phase/magnitude colorized PNG.

    hue   = coefficient phase (angle)
    value = coefficient magnitude (log-scaled, normalized across all bands)

    Each band is resampled (nearest-neighbour) to img_width columns and
    occupies a `band_height`-pixel-tall row in the output image. Returns
    the output image height in pixels.
    """
    n_levels = len(bands)
    img_h = n_levels * band_height
    hsv = np.zeros((img_h, img_width, 3), dtype=np.float64)

    # Global magnitude normalization (log scale) across all bands for
    # consistent brightness comparison between rows.
    all_mags = np.concatenate([np.abs(b) for b in bands])
    log_mags = np.log1p(all_mags)
    mag_floor = log_mags.min()
    mag_ceil = log_mags.max()
    mag_range = max(mag_ceil - mag_floor, 1e-12)

    for row_idx, c in enumerate(bands):
        phase = np.angle(c)                        # [-pi, pi]
        hue = (phase + np.pi) / (2 * np.pi)         # [0, 1]

        mag = np.log1p(np.abs(c))
        value = (mag - mag_floor) / mag_range       # [0, 1]
        value = np.clip(value, 0.05, 1.0)            # keep silence faintly visible

        sat = np.full_like(hue, saturation)

        # Resample this band's coefficients to img_width via nearest-neighbour.
        idx = (np.arange(img_width) * len(c) / img_width).astype(int)
        idx = np.clip(idx, 0, len(c) - 1)

        band_hsv = np.stack([hue[idx], sat[idx], value[idx]], axis=-1)
        y0 = row_idx * band_height
        y1 = y0 + band_height
        hsv[y0:y1, :, :] = band_hsv[np.newaxis, :, :]

    rgb = hsv_to_rgb(hsv)
    plt.imsave(out_path, rgb)
    return img_h
