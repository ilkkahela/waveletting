#!/usr/bin/env python3
"""Cross-validation harness: checks this project's own C++ CWT
(wavelet.hpp/mother_wavelets.cpp, called headlessly via tools/cwt_dump.cpp)
against the pywavelet-based reference math (util.py, mirrored here from the
pyttis project) that morlet_chirp_synchrodemod.py already uses.

Why not compare raw coefficients directly
------------------------------------------
The two implementations deliberately differ (see docs/phase.md): unit-L2-energy
kernel normalization here vs pywt's 1/sqrt(scale) admissibility norm, and a
real Gaussian-cosine kernel extended to analytic via a one-sided-spectrum
trick here vs pywt's genuinely complex cmor wavelet. Their raw magnitude/
phase values are not expected to agree, and checking that they don't would
just be comparing two arbitrary normalization constants.

What IS implementation-independent, and what this harness actually checks
---------------------------------------------------------------------------
Per Delprat et al. 1992 (already cited in docs/phase.md), for a CWT coefficient
built from *any* wavelet with reference/carrier frequency f_row, analyzing a
signal locally dominated by a tone at instantaneous frequency f_sig within
that wavelet's passband:

    d/dt [arg(c(t)) - 2*pi*f_row*t]  ~=  2*pi*(f_sig - f_row)

i.e. the carrier-relative residual phase's drift rate is the frequency
mismatch, independent of the analyzing wavelet's shape or normalization --
both implementations, if each is a genuine Morlet CWT, MUST reproduce this
same theoretical drift rate for the same (f_sig, f_row) pair. That shared
ground truth -- not each other's raw numbers -- is what this harness checks
both implementations against.

Four kinds of test case:
  - Pure-tone cases (sine80hz_100cycles.wav, a clean 80Hz tone): dial the
    row to 80Hz (on resonance -> drift ~= 0) and to a couple of mismatched
    frequencies (off resonance -> drift ~= 2*pi*(80 - f_row)).
  - The chirp case (50to880chirp.wav, a known-linear 50->880Hz sweep over
    2.0s): dial a row frequency f_row, find where each implementation's own
    magnitude peaks, and check (a) that peak time matches the chirp's own
    known linear sweep law, and (b) that the residual phase drift AT that
    peak is ~0 in both -- the "stationary phase at ridges" property the
    synchronous-demodulation work (morlet_chirp_synchrodemod.py, ../pyttis)
    was built around, now checked on a genuinely time-varying signal rather
    than a stationary tone.
  - The impulse case (dirac_impulse_192k.wav, optional -- skipped unless
    you put a 192kHz WAV of that name in samples/): a point impulse's CWT
    response *is* the (scaled) analysis kernel itself, so the residual
    phase should be flat across the *whole* response, at *any* dialed
    row frequency -- not just a frequency-matched one (see
    tests/wavelet_test.cpp's ComputeHeatmapRow.
    DiracImpulseReproducesTheAnalyticKernelWithAFlatPhaseResidual, which
    checks the same prediction against the C++ implementation's own known-
    answer kernel). Checked here across a wide spread of row frequencies.
  - Real-recording cases (seismic.wav, saturn.wav): genuine field/sonified
    recordings with no known ground-truth instantaneous frequency, so the
    drift-vs-theory check above doesn't apply. Instead this cross-checks
    the two implementations against *each other*: each one's own residual-
    phase drift rate at a given (time, f_row) converts to a local
    instantaneous-frequency estimate f_row + drift/(2*pi), which is a
    property of the recording itself, not of which implementation measured
    it -- so a real (if not perfect, given the two wavelets' different
    bandwidths) agreement between the two estimates is itself evidence both
    are measuring the same thing correctly.

Known simplification: cwt_dump tapers+prepares its shared spectrum sized to
*that single row's own* kernel half-width, whereas the live app taper/
prepares once up front sized to the widest kernel reachable across its whole
[kScaleMin, kScaleMax] range (see wav_main.cpp). This only changes how much
of the recording's edges get tapered, not the interior math being validated
here -- every check below deliberately samples away from the edges.

pywt-specific finding: pywt.cwt hardcodes precision=10 (a fixed 1025-point
table approximating the wavelet, see pywt/_cwt.py) regardless of how large
`scale` ends up being -- for a low target frequency analyzed directly at a
high native sample rate (e.g. 100Hz over the 192kHz dirac_impulse_192k.wav,
scale ~= 1920), that table gets stretched so thin that its own internal
`np.diff` reconstruction of the wavelet degenerates into a sparse staircase
of near-zero samples with occasional spikes, not a smooth kernel -- visible
directly by probing the impulse response, since that response literally
*is* the kernel. This is exactly why the existing pywt-based reference
scripts (morlet_chirp_image.py et al.) always decimate before calling
pywt.cwt when their target frequencies are far below the recording's native
rate; pywt_cwt_row below does the same, automatically, whenever the native
scale would exceed a safe threshold. The C++ implementation has no
equivalent limitation (its kernel is built directly at the signal's own
sample rate, not resampled from a fixed low-resolution table), so no
matching workaround is needed on that side.
"""
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pywt

from util import load_wav_mono_float

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SAMPLES = REPO / "samples"
CWT_DUMP = REPO / "build" / "cwt_dump"
CSV_TMP = Path(tempfile.gettempdir()) / f"waveletting_cross_validate_{os.getpid()}.csv"


def find_recording(name):
    """Real recordings aren't shipped with the repo. Look for one in
    samples/ or the repo root, and return None if it isn't there."""
    for d in (SAMPLES, REPO):
        if (d / name).exists():
            return d / name
    return None
CYCLES_PER_SIGMA = 5.0        # matches wav_main.cpp's kMorletCycles
SIGMA_MULTIPLE = 3.0          # matches wav_main.cpp's kAmplitudeKernelSigma
PYWT_WAVELET = "cmor1.5-1.0"  # same reference wavelet the other scripts use


def cpp_cwt_row(wav_path, f0_hz):
    subprocess.run(
        [str(CWT_DUMP), str(wav_path), str(f0_hz), str(CSV_TMP),
         str(CYCLES_PER_SIGMA), str(SIGMA_MULTIPLE)],
        check=True, capture_output=True, text=True,
    )
    with open(CSV_TMP) as f:
        header = f.readline()
    data = np.genfromtxt(CSV_TMP, delimiter=",", skip_header=2)
    CSV_TMP.unlink(missing_ok=True)
    meta = dict(item.split("=") for item in header.lstrip("# ").split())
    carrier_hz = float(meta["carrierHz"])
    c = data[:, 1] + 1j * data[:, 2]
    return c, carrier_hz


def decimate(signal, framerate, factor):
    """FFT brick-wall low-pass then subsample, to avoid aliasing -- same
    helper morlet_chirp_image.py/morlet_chirp_synchrodemod.py already use."""
    n = len(signal)
    spectrum = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(n, d=1.0 / framerate)
    cutoff = framerate / (2 * factor)
    spectrum[freqs > cutoff] = 0
    filtered = np.fft.irfft(spectrum, n=n)
    return filtered[::factor], framerate / factor


PYWT_MAX_SAFE_SCALE = 60.0  # see the pywt-specific finding in this module's docstring


def pywt_cwt_row(signal, framerate, f0_hz):
    """Returns (coeffs, actual_freq_hz, framerate_used) -- framerate_used
    may be lower than the input `framerate` if this had to decimate first
    to keep pywt's own fixed-precision wavelet table adequately resolved
    (see PYWT_MAX_SAFE_SCALE and this module's docstring)."""
    sampling_period = 1.0 / framerate
    center_freq = pywt.central_frequency(PYWT_WAVELET)
    scale = center_freq / (f0_hz * sampling_period)
    if scale > PYWT_MAX_SAFE_SCALE:
        factor = max(1, int(np.floor(scale / PYWT_MAX_SAFE_SCALE)))
        while factor > 1 and framerate / factor < 4.0 * f0_hz:
            factor -= 1
        if factor > 1:
            signal, framerate = decimate(signal, framerate, factor)
            sampling_period = 1.0 / framerate
            scale = center_freq / (f0_hz * sampling_period)
    coeffs, actual_freqs = pywt.cwt(signal, [scale], PYWT_WAVELET,
                                     sampling_period=sampling_period, method="fft")
    return coeffs[0], float(actual_freqs[0]), framerate


def residual_phase(c, carrier_hz, framerate):
    """Carrier-relative residual phase -- same quantity as computeHeatmapRow's
    outPhase (wavelet.hpp) and this repo's util.synchronous_demodulate."""
    t = np.arange(len(c)) / framerate
    return np.angle(c * np.exp(-1j * 2 * np.pi * carrier_hz * t))


def local_drift_rate_rad_per_s(residual, framerate, center_idx, half_window):
    lo = max(0, center_idx - half_window)
    hi = min(len(residual), center_idx + half_window)
    seg = np.unwrap(residual[lo:hi])
    t = np.arange(lo, hi) / framerate
    slope, _ = np.polyfit(t, seg, 1)
    return slope


def adaptive_half_window(mag, peak_idx, threshold_frac=0.2, min_half=8):
    """How far a kernel's own magnitude extends past its peak before
    dropping under threshold_frac of it -- used instead of a single shared
    window size where the two implementations' kernels can have
    meaningfully different widths at the same nominal f_row (e.g. the
    impulse case's wide frequency spread)."""
    thr = threshold_frac * mag[peak_idx]
    lo, hi = peak_idx, peak_idx
    while lo > 0 and mag[lo] > thr:
        lo -= 1
    while hi < len(mag) - 1 and mag[hi] > thr:
        hi += 1
    return max(peak_idx - lo, hi - peak_idx, min_half)


def run_tone_case(wav_path, f_sig, f_row, half_window_s=0.3):
    signal, framerate = load_wav_mono_float(str(wav_path))

    c_cpp, carrier_cpp = cpp_cwt_row(wav_path, f_row)
    center_cpp = len(c_cpp) // 2  # away from both implementations' edge tapers
    res_cpp = residual_phase(c_cpp, carrier_cpp, framerate)
    drift_cpp = local_drift_rate_rad_per_s(res_cpp, framerate, center_cpp, int(half_window_s * framerate))

    c_py, carrier_py, framerate_py = pywt_cwt_row(signal, framerate, f_row)
    center_py = len(c_py) // 2
    res_py = residual_phase(c_py, carrier_py, framerate_py)
    drift_py = local_drift_rate_rad_per_s(res_py, framerate_py, center_py, int(half_window_s * framerate_py))

    theory = 2 * math.pi * (f_sig - f_row)
    return theory, drift_cpp, drift_py


def run_chirp_case(wav_path, f_row, sweep_f0=50.0, sweep_f1=880.0, sweep_duration=2.0):
    signal, framerate = load_wav_mono_float(str(wav_path))
    t_theory = (f_row - sweep_f0) / (sweep_f1 - sweep_f0) * sweep_duration

    c_cpp, carrier_cpp = cpp_cwt_row(wav_path, f_row)
    peak_cpp = int(np.argmax(np.abs(c_cpp)))
    res_cpp = residual_phase(c_cpp, carrier_cpp, framerate)
    drift_cpp = local_drift_rate_rad_per_s(res_cpp, framerate, peak_cpp, int(0.02 * framerate))

    c_py, carrier_py, framerate_py = pywt_cwt_row(signal, framerate, f_row)
    peak_py = int(np.argmax(np.abs(c_py)))
    res_py = residual_phase(c_py, carrier_py, framerate_py)
    drift_py = local_drift_rate_rad_per_s(res_py, framerate_py, peak_py, int(0.02 * framerate_py))

    return {
        "t_theory": t_theory, "t_cpp": peak_cpp / framerate, "t_py": peak_py / framerate_py,
        "drift_cpp": drift_cpp, "drift_py": drift_py,
    }


def run_impulse_case(wav_path, f_row):
    """A point impulse's response is the kernel itself, so residual phase
    should be flat everywhere the kernel has meaningful energy. Each side's
    window is sized adaptively from its own magnitude envelope (see
    adaptive_half_window) rather than a shared formula, since the two
    implementations' kernels are not guaranteed to have matching widths at
    a given nominal f_row."""
    signal, framerate = load_wav_mono_float(str(wav_path))

    c_cpp, carrier_cpp = cpp_cwt_row(wav_path, f_row)
    mag_cpp = np.abs(c_cpp)
    peak_cpp = int(np.argmax(mag_cpp))
    half_cpp = adaptive_half_window(mag_cpp, peak_cpp)
    res_cpp = residual_phase(c_cpp, carrier_cpp, framerate)
    drift_cpp = local_drift_rate_rad_per_s(res_cpp, framerate, peak_cpp, half_cpp)

    c_py, carrier_py, framerate_py = pywt_cwt_row(signal, framerate, f_row)
    mag_py = np.abs(c_py)
    peak_py = int(np.argmax(mag_py))
    half_py = adaptive_half_window(mag_py, peak_py)
    res_py = residual_phase(c_py, carrier_py, framerate_py)
    drift_py = local_drift_rate_rad_per_s(res_py, framerate_py, peak_py, half_py)

    return drift_cpp, drift_py


def run_real_recording_case(wav_path, f_row, t_sample_s, half_window_s):
    """No known ground-truth instantaneous frequency here -- returns each
    implementation's own local frequency estimate (f_row + drift/(2*pi)) at
    (t_sample_s, f_row) so the caller can compare the two to each other."""
    signal, framerate = load_wav_mono_float(str(wav_path))

    c_cpp, carrier_cpp = cpp_cwt_row(wav_path, f_row)
    center_cpp = int(t_sample_s * framerate)
    res_cpp = residual_phase(c_cpp, carrier_cpp, framerate)
    drift_cpp = local_drift_rate_rad_per_s(res_cpp, framerate, center_cpp, int(half_window_s * framerate))

    c_py, carrier_py, framerate_py = pywt_cwt_row(signal, framerate, f_row)
    center_py = int(t_sample_s * framerate_py)
    res_py = residual_phase(c_py, carrier_py, framerate_py)
    drift_py = local_drift_rate_rad_per_s(res_py, framerate_py, center_py, int(half_window_s * framerate_py))

    f_est_cpp = f_row + drift_cpp / (2 * math.pi)
    f_est_py = f_row + drift_py / (2 * math.pi)
    return f_est_cpp, f_est_py


def main():
    if not CWT_DUMP.exists():
        print(f"error: {CWT_DUMP} not built yet -- run:\n"
              f"  cmake --build build --target cwt_dump\n"
              f"(run from the repository root)", file=sys.stderr)
        sys.exit(2)

    print("=== Pure-tone cases: sine80hz_100cycles.wav (80Hz tone) ===")
    tone_wav = SAMPLES / "sine80hz_100cycles.wav"
    drift_tol = 2 * math.pi * 3.0  # tolerate ~3Hz-equivalent drift error
    tone_ok = True
    for f_sig, f_row in [(80.0, 80.0), (80.0, 100.0), (80.0, 65.0)]:
        theory, drift_cpp, drift_py = run_tone_case(tone_wav, f_sig, f_row)
        ok_cpp = abs(drift_cpp - theory) < drift_tol
        ok_py = abs(drift_py - theory) < drift_tol
        tone_ok &= ok_cpp and ok_py
        print(f"  f_row={f_row:6.1f}Hz  theory={theory:+9.2f} rad/s  "
              f"cpp={drift_cpp:+9.2f} ({'OK' if ok_cpp else 'FAIL'})  "
              f"pywt={drift_py:+9.2f} ({'OK' if ok_py else 'FAIL'})")

    print()
    print("=== Chirp case: 50to880chirp.wav (known linear 50->880Hz/2.0s sweep) ===")
    chirp_wav = SAMPLES / "50to880chirp.wav"
    t_tol = 0.03  # 30ms
    chirp_ok = True
    for f_row in (150.0, 300.0, 600.0):
        r = run_chirp_case(chirp_wav, f_row)
        ok_t_cpp = abs(r["t_cpp"] - r["t_theory"]) < t_tol
        ok_t_py = abs(r["t_py"] - r["t_theory"]) < t_tol
        ok_d_cpp = abs(r["drift_cpp"]) < drift_tol
        ok_d_py = abs(r["drift_py"]) < drift_tol
        chirp_ok &= ok_t_cpp and ok_t_py and ok_d_cpp and ok_d_py
        print(f"  f_row={f_row:6.1f}Hz  t_theory={r['t_theory']:.4f}s  "
              f"t_cpp={r['t_cpp']:.4f}s ({'OK' if ok_t_cpp else 'FAIL'})  "
              f"t_py={r['t_py']:.4f}s ({'OK' if ok_t_py else 'FAIL'})  "
              f"drift_cpp={r['drift_cpp']:+7.2f} ({'OK' if ok_d_cpp else 'FAIL'})  "
              f"drift_py={r['drift_py']:+7.2f} ({'OK' if ok_d_py else 'FAIL'})")

    print()
    print("=== Impulse case: dirac_impulse_192k.wav (flat residual phase at any f_row) ===")
    impulse_wav = find_recording("dirac_impulse_192k.wav")
    impulse_tol = 2 * math.pi * 5.0
    impulse_ok = True
    if impulse_wav is None:
        print("  skipped: dirac_impulse_192k.wav not found (not shipped with the repo; put your own copy in samples/)")
    for f_row in ((100.0, 1000.0, 5000.0, 20000.0) if impulse_wav else ()):
        drift_cpp, drift_py = run_impulse_case(impulse_wav, f_row)
        ok_cpp = abs(drift_cpp) < impulse_tol
        ok_py = abs(drift_py) < impulse_tol
        impulse_ok &= ok_cpp and ok_py
        print(f"  f_row={f_row:8.1f}Hz  cpp={drift_cpp:+8.2f} rad/s ({'OK' if ok_cpp else 'FAIL'})  "
              f"pywt={drift_py:+8.2f} rad/s ({'OK' if ok_py else 'FAIL'})")

    print()
    print("=== Real recording: seismic.wav (no known ground truth -- cross-checking the two implementations) ===")
    seismic_wav = find_recording("seismic.wav")
    real_rel_tol = 0.30  # two different-bandwidth wavelets on noisy real content: generous on purpose
    seismic_ok = True
    if seismic_wav is None:
        print("  skipped: seismic.wav not found (not shipped with the repo; put your own copy in samples/)")
    for f_row in ((245.0, 150.0) if seismic_wav else ()):
        for t_s in (7.0, 14.0, 21.0):
            f_cpp, f_py = run_real_recording_case(seismic_wav, f_row, t_s, half_window_s=0.05)
            ok = abs(f_cpp - f_py) < real_rel_tol * f_row
            seismic_ok &= ok
            print(f"  f_row={f_row:6.1f}Hz t={t_s:5.1f}s  f_est_cpp={f_cpp:8.2f}Hz  "
                  f"f_est_pywt={f_py:8.2f}Hz  diff={f_cpp - f_py:+7.2f}Hz ({'OK' if ok else 'FAIL'})")

    print()
    print("=== Real recording: saturn.wav (no known ground truth -- cross-checking the two implementations) ===")
    saturn_wav = find_recording("saturn.wav")
    saturn_ok = True
    if saturn_wav is None:
        print("  skipped: saturn.wav not found (not shipped with the repo; put your own copy in samples/)")
    for f_row in ((1130.0, 1381.0) if saturn_wav else ()):
        for t_s in (15.0, 35.0, 55.0):
            f_cpp, f_py = run_real_recording_case(saturn_wav, f_row, t_s, half_window_s=0.05)
            ok = abs(f_cpp - f_py) < real_rel_tol * f_row
            saturn_ok &= ok
            print(f"  f_row={f_row:6.1f}Hz t={t_s:5.1f}s  f_est_cpp={f_cpp:8.2f}Hz  "
                  f"f_est_pywt={f_py:8.2f}Hz  diff={f_cpp - f_py:+7.2f}Hz ({'OK' if ok else 'FAIL'})")

    print()
    all_ok = tone_ok and chirp_ok and impulse_ok and seismic_ok and saturn_ok
    print("RESULT:", "PASS" if all_ok else "FAIL")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
