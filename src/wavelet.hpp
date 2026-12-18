                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        #pragma once

// Mother wavelet generation (Morlet, Mexican hat -- see
// mother_wavelets.cpp for these two, and mother_wavelet.hpp for the
// MotherWavelet interface a caller writes their own family against) +
// FFT-based linear convolution ("same" mode), used to build the three
// wavelet-analysis panels in wav_main.cpp: the input signal, the mother
// wavelet itself, and their convolution -- plus the CWT scalogram (heatmap)
// and the 'O' search, which each convolve the same recording against many
// different kernels in a row.
//
// FFT backend is PocketFFT (BSD-3-Clause, header-only C++, the same one
// NumPy/SciPy switched to for speed), single precision, real-input (r2c/c2r)
// -- audio amplitudes don't need double's precision, and a real-valued
// signal's spectrum is conjugate-symmetric, so r2c only needs to store
// fftSize/2+1 complex bins instead of fftSize. Parallelism (the CWT
// scalogram's rows, the 'O' search's coarse grid and drill-downs -- see
// runPeakAmplitudeSearch below) is TBB, not OpenMP -- PocketFFT itself is
// called with nthreads=1 throughout this file (see execForward/execInverse
// below), letting TBB be the only source of parallelism rather than the two
// fighting over cores.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <vector>

#include <pocketfft_hdronly.h>
#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/task_arena.h>

#include "mother_wavelet.hpp"

using Complex = std::complex<float>; // exactly PocketFFT's own std::complex<float> data type, not just layout-compatible with it -- no reinterpret_cast needed anywhere in this file

inline constexpr double kPi = 3.14159265358979323846;

// Ramps the first and last `taperSamples` samples of `signal` smoothly to
// zero with a half-Hann (raised-cosine) curve, in place, leaving everything
// strictly between the two tapered edges untouched. Mitigates the CWT's
// "cone of influence": every kernel convolved against `signal` is implicitly
// zero-padded past its true boundary (see convolveShared's linear, not
// circular, convolution), so a wide/low-frequency kernel evaluated near
// t==0 or t==duration is really being dotted against a hard drop to silence
// partway through its own support -- the same abrupt-truncation mechanism
// that causes ordinary FFT spectral leakage (Harris, "On the Use of Windows
// for Harmonic Analysis with the Discrete Fourier Transform," Proc. IEEE
// 66(1), 1978), just at the scale of the whole recording rather than one
// STFT frame. Tapering the recording's own edges first, the same fix Harris
// catalogs for that frame case, keeps that truncation gentle instead of
// abrupt, so it splatters far less spurious magnitude/phase into nearby
// scale rows near the boundary. `taperSamples` should cover at least the
// widest kernel this signal will ever be convolved against (its ~4-sigma
// half-support in samples, e.g. wav_main.cpp's own maxHalf, already sized
// for exactly that) -- tapering less than that leaves part of the artifact
// in place; more than that just discards real signal for no benefit. Call
// this on the raw signal buffer *before* SharedSignalSpectrum::prepare(),
// which caches an FFT of whatever it's handed -- tapering afterward has no
// effect on anything already computed from it.
inline void applyHannEdgeTaper(std::vector<float>& signal, size_t taperSamples) {
    const size_t n = signal.size();
    taperSamples = std::min(taperSamples, n / 2);
    for (size_t i = 0; i < taperSamples; ++i) {
        double w = 0.5 * (1.0 - std::cos(kPi * (double)i / (double)taperSamples));
        signal[i] = (float)((double)signal[i] * w);
        signal[n - 1 - i] = (float)((double)signal[n - 1 - i] * w);
    }
}

// Smallest FFT-friendly size >= n for a real-input (r2c/c2r) transform: the
// smallest composite of 2, 3, and 5 that's >= n, per PocketFFT's own
// size-selection heuristic (pocketfft::detail::util::good_size_real,
// reached through its `detail` namespace since PocketFFT doesn't re-export
// it as part of its public API -- the same function NumPy/SciPy's FFT uses
// this library for to pick their own transform sizes). This replaces what
// used to be a plain nextPow2 (round up to the next power of 2) -- a
// reasonable choice for this file's former backend, KissFFT (whose real
// strength was power-of-2 sizes), but one that can overshoot by nearly 2x
// in the worst case (anything just past a power-of-2 boundary rounds all
// the way up to the *next* one). PocketFFT handles any of these smooth
// composite sizes about as efficiently as a power of 2, so there's no
// reason to keep paying that padding tax now that it's the backend --
// direct convolution's own fftSize (SharedSignalSpectrum::prepare) and
// overlap-add's block size (chooseOverlapAddBlockSize) both use this, so
// both get a smaller, cheaper transform on average, not just aligned ones.
inline size_t goodFftSizeReal(size_t n) {
    return pocketfft::detail::util::good_size_real(n);
}

// Complex-transform (c2c) counterpart of goodFftSizeReal above -- smallest
// composite of 2, 3, 5, 7, and 11 that's >= n. Used by makeAnalyticWavelet
// below to size its own complex transform. (convolveSharedComplex's c2c
// transforms reuse the real-path sizes, goodFftSizeReal's 2/3/5-smooth
// numbers, which are just as fast for c2c.)
inline size_t goodFftSizeCmplx(size_t n) {
    return pocketfft::detail::util::good_size_cmplx(n);
}

// Real forward/inverse transforms, unnormalized (PocketFFT never scales its
// own output -- see its README -- so, same as this file's previous KissFFT
// backend, every caller divides by n itself; see convolveShared's own
// `invFft` for where that happens). No persistent "plan" object to manage
// here, unlike the old KissFFT-based version: PocketFFT caches its own
// per-size plans internally (a small, mutex-protected, size-keyed cache --
// see get_plan in pocketfft_hdronly.h) and every plan's exec() takes
// caller-owned scratch rather than touching any state shared between calls,
// so calling these concurrently from many TBB worker threads at once (the
// CWT scalogram, the 'O' search) is safe with no bookkeeping of our own --
// contrast with KissFFT's kiss_fftr_cfg, which owned its own mutable
// scratch buffer and forced this file to keep a manual thread_local plan
// cache (twice over, one for convolveShared's direct path and a second,
// deliberately separate one for convolveOverlapAdd's small blocks, so
// neither evicted the other's plan) purely to use it safely from multiple
// threads. `nthreads=1` in both: PocketFFT's own internal threading is
// disabled for 1-D transforms regardless (per its README), so this is just
// documenting that TBB is this file's only source of parallelism, not
// asking for a second one underneath it.
inline void execForward(size_t n, const float* realIn, Complex* specOut) {
    const pocketfft::shape_t  shape{n};
    const pocketfft::stride_t strideIn{sizeof(float)};
    const pocketfft::stride_t strideOut{sizeof(Complex)};
    pocketfft::r2c(shape, strideIn, strideOut, /*axis=*/0, /*forward=*/true, realIn, specOut, 1.0f, /*nthreads=*/1);
}
inline void execInverse(size_t n, const Complex* specIn, float* realOut) {
    const pocketfft::shape_t  shape{n};
    const pocketfft::stride_t strideIn{sizeof(Complex)};
    const pocketfft::stride_t strideOut{sizeof(float)};
    // forward=false is PocketFFT's "traditional" c2r direction -- the
    // inverse of an r2c(..., forward=true) -- per its own README.
    pocketfft::c2r(shape, strideIn, strideOut, /*axis=*/0, /*forward=*/false, specIn, realOut, 1.0f, /*nthreads=*/1);
}
// Plan-level access to PocketFFT, bypassing the pocketfft::r2c/c2c wrappers
// the helpers above use. Those wrappers build a fresh plan (twiddle tables,
// about one complex value per transform point) on every call, and for
// in-place use still allocate a full-length temp copy they then never
// touch -- fine for one-off transforms, but on the complex convolution
// paths below (many concurrent whole-recording-sized transforms) those two
// were most of the peak memory. Holding a plan directly lets a caller build
// it once and reuse it: for both directions, across every block of an
// overlap-save pass, or (SharedSignalSpectrum::complexPlan) across every
// call against one signal. A plan's exec() is const and keeps its scratch
// on its own stack frame, so one plan can run on any number of threads at
// once. std::complex<float> and PocketFFT's cmplx<float> are both two
// adjacent floats, the same cast pocketfft::c2c makes internally.
using ComplexFftPlan = pocketfft::detail::pocketfft_c<float>;
using RealFftPlan    = pocketfft::detail::pocketfft_r<float>;

// Unnormalized, like the helpers above, except that `scale` multiplies the
// output for free (folding a 1/n into the inverse saves a separate pass).
inline void execComplexInPlace(const ComplexFftPlan& plan, Complex* data, bool forward, float scale = 1.0f) {
    plan.exec(reinterpret_cast<pocketfft::detail::cmplx<float>*>(data), scale, forward);
}

// Multiplies the full n-bin spectrum `full` in place by a *real* signal's
// spectrum, given only as that signal's r2c half spectrum `half` (n/2+1
// bins, as execForward produces it). The missing negative-frequency bins
// come from conjugate symmetry, X[m] == conj(X[n-m]); the split below is
// correct for odd n as well as even (for odd n there is no Nyquist bin, and
// n/2 rounds down onto the last stored bin).
inline void multiplyByRealSignalSpectrum(Complex* full, const Complex* half, size_t n) {
    for (size_t m = 0; m <= n / 2; ++m) full[m] *= half[m];
    for (size_t m = n / 2 + 1; m < n; ++m) full[m] *= std::conj(half[n - m]);
}

// Same as multiplyByRealSignalSpectrum, but with the real signal's spectrum
// in the packed "halfcomplex" order a RealFftPlan's forward exec() leaves
// in place: r[0] = X[0], then (Re, Im) pairs for X[1], X[2], ..., and for
// even n a final r[n-1] = X[n/2] (Nyquist, purely real).
inline void multiplyByPackedRealSpectrum(Complex* full, const float* r, size_t n) {
    full[0] *= r[0];
    for (size_t m = 1; 2 * m < n; ++m) {
        const Complex x(r[2 * m - 1], r[2 * m]);
        full[m]     *= x;
        full[n - m] *= std::conj(x);
    }
    if (n % 2 == 0) full[n / 2] *= r[n - 1];
}

// Real Morlet "mother wavelet": a Gaussian-enveloped cosine, sampled at
// `sampleRate`. `oscillatorF0` (the inner sine's frequency, Hz) and
// `sigmaTSeconds` (the Gaussian envelope's standard deviation) are
// independent -- callers can change the wavelet's frequency without
// affecting how wide it is, or vice versa. Truncated at +/-`sigmaMultiple`
// standard deviations -- the default of 4 (envelope decayed to ~3e-4 of its
// peak) is what the display kernel uses for visual fidelity; callers that
// just need an amplitude estimate (the heatmap/search kernels, see
// buildEnergyNormalizedKernel in wav_main.cpp) pass a smaller multiple to
// cut off the near-zero tail earlier and shrink the kernel.
inline std::vector<float> makeMorletMotherWavelet(double sampleRate, double oscillatorF0,
                                                    double sigmaTSeconds,
                                                    double sigmaMultiple = 4.0) {
    const double support = sigmaMultiple * sigmaTSeconds;
    // Clamped before rounding to a long: every legitimate caller already
    // keeps hScale (and so sigmaTSeconds/support) within this app's own
    // limit (kMaxWaveletSeconds), but this function has no way to enforce
    // that itself, and std::llround's behavior on a value outside long's
    // range is undefined -- confirmed via UBSan to land on LONG_MIN on this
    // platform when a caller (the heatmap hover-preview, since fixed) fed it
    // an unclamped, occasionally-infinite scale. 1e7 samples is already
    // many times past this app's own largest legitimate kernel (half of
    // kMaxWaveletSeconds at 192kHz is under 4e5 samples), so this is a
    // generous backstop against future misuse, not a real limit -- kept
    // reasonably tight rather than astronomically large mainly so a test
    // that actually builds a maximally-clamped kernel (see
    // MorletMotherWavelet.ClampsAnAbsurdSigmaInsteadOfCrashing) stays fast.
    long half = (long)std::llround(std::clamp(support * sampleRate, 0.0, 1e7));
    long K = 2 * half + 1;
    std::vector<float> out((size_t)K);
    for (long i = 0; i < K; ++i) {
        double t = (double)(i - half) / sampleRate;
        double envelope = std::exp(-(t * t) / (2.0 * sigmaTSeconds * sigmaTSeconds));
        out[(size_t)i] = (float)(std::cos(2.0 * kPi * oscillatorF0 * t) * envelope);
    }
    return out;
}

// Closed-form frequency response of makeMorletMotherWavelet's kernel after
// energy normalization and makeAnalyticWavelet -- what computeHeatmapRow's
// band-limited path multiplies the signal's spectrum by instead of FFT-ing a
// built kernel (see MotherWavelet::sampleAnalyticResponse).
//
// Kernel w(t) = A exp(-t^2 / 2 sigma^2) cos(2 pi f0 t), sampled at fs. With
// sigma*fs above 1 (true for every Morlet this app builds: at 44.1kHz the
// 20kHz row has ~11 samples per sigma at the startup 5 cycles, ~2.2 at the
// minimum of 1 -- see ranges.hpp), sums over the samples are fs times the
// integrals, so:
//   energy  sum w^2   = A^2 fs sigma sqrt(pi)/2 * (1 + exp(-(2 pi f0 sigma)^2))
//   spectrum W(f)     = A fs sigma sqrt(2 pi)/2 * (G(f - f0) + G(f + f0)),
//                       G(x) = exp(-2 pi^2 sigma^2 x^2)
// A is chosen for unit energy, and making it analytic doubles f > 0. G is a
// Gaussian in frequency with sigmaF = 1 / (2 pi sigma); kMorletBandSigmas of
// those either side of f0 brings it to exp(-18) ~ 1.5e-8 of its peak, below
// float resolution. The G(f + f0) term only matters for low-cycle wavelets,
// whose band then reaches down to DC.
//
// Near Nyquist this is deliberately *not* what sampling w(t) would give: a
// sampled kernel folds whatever part of G lies above Nyquist back down, which
// reads tones too loud and at the wrong row. This is the continuous wavelet.
inline constexpr double kMorletBandSigmas = 6.0;

struct MorletAnalyticResponse {
    double f0Hz, sigmaSeconds, peak, gaussCoeff;
    bool   needImage; // whether G(f + f0) is non-negligible anywhere at f >= 0

    MorletAnalyticResponse(double sampleRate, double oscillatorF0, double sigmaTSeconds)
        : f0Hz(oscillatorF0), sigmaSeconds(sigmaTSeconds) {
        const double w0s = 2.0 * kPi * oscillatorF0 * sigmaTSeconds;
        const double energyOverA2 = sampleRate * sigmaTSeconds * std::sqrt(kPi) * 0.5 * (1.0 + std::exp(-w0s * w0s));
        const double A = 1.0 / std::sqrt(energyOverA2);
        peak = A * sampleRate * sigmaTSeconds * std::sqrt(2.0 * kPi); // analytic: 2 * (A fs sigma sqrt(2 pi) / 2)
        gaussCoeff = 2.0 * kPi * kPi * sigmaTSeconds * sigmaTSeconds;
        needImage = gaussCoeff * oscillatorF0 * oscillatorF0 < 50.0; // exp(-50) ~ 2e-22
    }

    void band(double& loHz, double& hiHz) const {
        const double sigmaF = 1.0 / (2.0 * kPi * sigmaSeconds);
        loHz = std::max(0.0, f0Hz - kMorletBandSigmas * sigmaF);
        hiHz = f0Hz + kMorletBandSigmas * sigmaF;
    }

    double at(double fHz) const {
        const double d = fHz - f0Hz;
        double g = std::exp(-gaussCoeff * d * d);
        if (needImage) {
            const double s = fHz + f0Hz;
            g += std::exp(-gaussCoeff * s * s);
        }
        return peak * g;
    }
};

// Closed-form response of an energy-normalized, analytic Mexican hat -- the
// same contract as MorletAnalyticResponse above.
//
// Kernel w(t) = A (1 - u^2) exp(-u^2 / 2), u = t / sigma:
//   energy    sum w^2 = A^2 fs sigma sqrt(pi) 3/4
//   spectrum  W(f)    = A fs sigma sqrt(2 pi) x^2 exp(-x^2 / 2), x = 2 pi f sigma
// It is exactly zero at DC and peaks at x = sqrt(2), the family's reference
// frequency. A kernel sampled and cut at a few sigma is neither: the cut
// leaves it a DC response at every scale, and near the top of the scalogram
// it is only ~3 samples long. x = 7 is where W has fallen to ~1.5e-9 of its
// peak, below float resolution.
inline constexpr double kMexicanHatBandX = 7.0;

struct MexicanHatAnalyticResponse {
    double radPerHz, gain;

    MexicanHatAnalyticResponse(double sampleRate, double sigmaTSeconds)
        : radPerHz(2.0 * kPi * sigmaTSeconds) {
        const double A = 1.0 / std::sqrt(sampleRate * sigmaTSeconds * std::sqrt(kPi) * 0.75);
        gain = 2.0 * A * sampleRate * sigmaTSeconds * std::sqrt(2.0 * kPi);
    }

    void band(double& loHz, double& hiHz) const {
        loHz = 0.0;
        hiHz = kMexicanHatBandX / radPerHz;
    }

    double at(double fHz) const {
        const double x2 = (fHz * radPerHz) * (fHz * radPerHz);
        return gain * x2 * std::exp(-0.5 * x2);
    }
};

// Second mother-wavelet family: the Mexican hat (Ricker) wavelet -- the
// negative normalized second derivative of a Gaussian,
//   psi(t) = (1 - (t/sigma)^2) * exp(-t^2 / (2*sigma^2)),
// a single central hump flanked by two smaller negative side lobes, easing
// to zero in both directions. Unlike Morlet it has no separate
// carrier/oscillator frequency -- `sigmaTSeconds` (the same envelope-width
// idea as Morlet's own sigma) is its only shape parameter, so it has
// nothing for Z/X to sweep. Same +/-`sigmaMultiple`-standard-deviation
// truncation convention as makeMorletMotherWavelet, and already peak-
// normalized to exactly 1.0 by construction: psi(0) = (1 - 0) * exp(0) = 1.
inline std::vector<float> makeMexicanHatMotherWavelet(double sampleRate, double sigmaTSeconds,
                                                        double sigmaMultiple = 4.0) {
    const double support = sigmaMultiple * sigmaTSeconds;
    // Same clamp-before-round rationale as makeMorletMotherWavelet's own
    // support/half computation above -- see its comment.
    long half = (long)std::llround(std::clamp(support * sampleRate, 0.0, 1e7));
    long K = 2 * half + 1;
    std::vector<float> out((size_t)K);
    for (long i = 0; i < K; ++i) {
        double t = (double)(i - half) / sampleRate;
        double u = t / sigmaTSeconds;
        out[(size_t)i] = (float)((1.0 - u * u) * std::exp(-(u * u) / 2.0));
    }
    return out;
}

// ─── Complex ("analytic") wavelets ──────────────────────────────────────────
// Builds the complex analytic version of any real mother wavelet: the same
// envelope/shape, but with a quadrature (90-degree phase-shifted) imaginary
// part added so the result's spectrum is one-sided (zero for negative
// frequencies). This is the standard construction behind every "complex
// Morlet"/"complex Gaussian" wavelet in the CWT literature -- it works
// uniformly for any real kernel (see makeMorletMotherWavelet,
// makeMexicanHatMotherWavelet above), so there's exactly one function here
// instead of a bespoke derivation per family.
//
// Recipe (the same one scipy.signal.hilbert uses): forward FFT the real
// kernel, zero every negative-frequency bin (doubling the positive ones to
// conserve energy; DC and, for even length, the Nyquist bin keep weight 1),
// inverse FFT back to the time domain. The real part comes back unchanged
// (up to float roundoff) -- Re(x * psi_c) == x * psi_r exactly, by
// linearity -- so this only ever *adds* the imaginary/quadrature part; it
// never perturbs anything that already reads the real part alone.
//
// Uses a plain complex-to-complex transform, not the real-input r2c/c2r
// pair execForward/execInverse wrap: the doctored one-sided spectrum
// generally isn't conjugate-symmetric any more (that's the whole point of
// zeroing one side), so a c2r inverse -- which assumes conjugate symmetry
// and only ever produces real output -- would silently discard exactly the
// imaginary part this function exists to compute. No persistent plan to
// manage here either, for the same reason execForward/execInverse don't
// need one any more -- see their own comment.
//
// Transforms at goodFftSizeCmplx(n), not the raw kernel length n -- the
// same size-rounding SharedSignalSpectrum::prepare already applies for the
// r2c/c2r transforms, but easy to miss here since a plain complex transform
// has no hard "must be even" requirement forcing the issue. This used to
// matter a lot more than it does now: this file's previous FFT backend,
// KissFFT, fell back to an O(n^2) generic radix butterfly for any large
// prime factor in the transform length, and mother-wavelet kernel lengths
// (2*half+1 -- see makeMorletMotherWavelet et al.) are odd with no
// guarantee of smooth factors at all -- a 192kHz recording's default
// Morlet display kernel landing on exactly 384001 samples (itself prime)
// used to hang this app for tens of seconds, synchronously on the main
// thread, the moment such a file loaded. PocketFFT doesn't have that
// failure mode (it falls back to Bluestein's algorithm for awkward lengths
// instead of a naive O(n^2) butterfly), so rounding below is no longer
// load-bearing for *correctness-of-response-time* the way it was -- kept
// anyway since goodFftSizeCmplx makes it essentially free (it rounds up to
// the nearest cheap-to-transform size, not all the way to the next power of
// 2) and this is one less thing to have to re-verify: every kernel this is
// ever called on is deliberately truncated where its envelope has already
// decayed to near zero (that's the entire point of truncating it there), so
// a handful of extra padding samples before the transform doesn't perturb
// anything callers actually read -- only
// MakeAnalyticWavelet.ProducesTheCorrectQuadratureForAPureTone relies on an
// exact, un-padded transform length (its "integer number of cycles, no
// spectral leakage" setup), and that test's N==2048 is already 2^11, itself
// a valid smooth composite, so goodFftSizeCmplx is a no-op for it.
inline std::vector<Complex> makeAnalyticWavelet(const std::vector<float>& real) {
    const size_t n = real.size();
    if (n == 0) return {};
    const size_t fftN = goodFftSizeCmplx(n);

    // One buffer, transformed in place both ways with one plan (see
    // ComplexFftPlan): for the widest scalogram rows the kernel runs to
    // millions of samples, and separate input/spectrum/output arrays plus a
    // plan per direction used to hold several times that at once.
    std::vector<Complex> spec(fftN, Complex(0.0f, 0.0f));
    for (size_t i = 0; i < n; ++i) spec[i] = Complex(real[i], 0.0f);

    const ComplexFftPlan plan(fftN);
    execComplexInPlace(plan, spec.data(), /*forward=*/true);

    // One-sided spectrum: bin 0 (DC) keeps weight 1; positive-frequency bins
    // double; negative-frequency bins zero out. Even/odd fftN split exactly
    // where the Nyquist bin does/doesn't exist -- both branches are live now
    // (unlike back when fftN was always a power of 2 via the old nextPow2,
    // which made the odd branch dead code past the n<=1 degenerate case):
    // goodFftSizeCmplx can legitimately return an odd size, e.g. for any
    // small n<=12, which it rounds to itself, unpadded.
    if (fftN % 2 == 0) {
        for (size_t i = 1; i < fftN / 2; ++i) spec[i] *= 2.0f;
        // spec[fftN/2] (Nyquist) stays weight 1.
        for (size_t i = fftN / 2 + 1; i < fftN; ++i) spec[i] = Complex(0.0f, 0.0f);
    } else {
        for (size_t i = 1; i <= (fftN - 1) / 2; ++i) spec[i] *= 2.0f;
        for (size_t i = (fftN - 1) / 2 + 1; i < fftN; ++i) spec[i] = Complex(0.0f, 0.0f);
    }

    execComplexInPlace(plan, spec.data(), /*forward=*/false, 1.0f / (float)fftN);

    // Truncate back to the caller's own kernel length -- the padded tail
    // was never part of the contract (out.size() == real.size() always).
    // No shrink_to_fit: goodFftSizeCmplx pads only slightly, and shrinking
    // would briefly hold a second copy.
    spec.resize(n);
    return spec;
}

// A fixed real signal's forward transform, computed once via prepare() and
// then only ever *read* afterward -- reused (the `spectrum` array itself)
// by every convolveShared() call against it, however many of those run
// concurrently across TBB threads (safe: PocketFFT's own plan cache handles
// concurrent execution itself -- see execForward/execInverse's comment, no
// manual thread-local plan bookkeeping needed on this file's part any
// more). This is the actual "signal" side of "reuse the FFT": every
// convolution in this app is monoRaw against some kernel, and monoRaw
// itself never changes for the life of a loaded file, so its transform is
// worth paying for exactly once (see wav_main.cpp, built right after
// monoRaw is finalized) rather than redoing it on every Z/X edit, every
// heatmap row, and every search candidate the way the original convolveSame
// did.
struct SharedSignalSpectrum {
    size_t n = 0;
    size_t fftSize = 0;
    std::vector<Complex> spectrum; // length fftSize/2+1
    // Non-owning pointer to the signal prepare() was called with -- convolveShared's
    // overlap-add path (see its own comment) needs the raw time-domain
    // samples, not just their whole-signal spectrum, to slice into blocks.
    // The caller must keep the vector passed to prepare() alive (and never
    // resize/reallocate it) for as long as this SharedSignalSpectrum is used
    // -- true of every call site in this codebase, where the signal is a
    // stable, never-mutated buffer that outlives every SharedSignalSpectrum
    // built from it (see wav_main.cpp's monoRaw/monoRawSpectrum).
    const std::vector<float>* rawSignal = nullptr;
    // Complex transform plan of length fftSize, for convolveSharedComplex's
    // direct path. Built once here instead of twice per call: its twiddle
    // tables are about one complex value per point, as large as the
    // spectrum itself, and every heatmap row would otherwise rebuild them.
    // Read-only after prepare(), and safe to run from many threads at once
    // (see ComplexFftPlan).
    std::shared_ptr<const ComplexFftPlan> complexPlan;

    // `maxKernelLen` must be >= any kernel ever convolved against this
    // spectrum -- it fixes fftSize (and so spectrum's size) once for the
    // signal's whole lifetime. Passing a shorter kernel later is still
    // correct (extra zero-padding beyond n+k-1 doesn't change a linear
    // convolution's result), just leaves a little unused headroom.
    void prepare(const std::vector<float>& signal, size_t maxKernelLen) {
        n = signal.size();
        rawSignal = &signal;
        fftSize = goodFftSizeReal(n + maxKernelLen - 1);
        std::vector<float> padded(fftSize, 0.0f);
        std::copy(signal.begin(), signal.end(), padded.begin());
        spectrum.resize(fftSize / 2 + 1);
        execForward(fftSize, padded.data(), spectrum.data());
        complexPlan = std::make_shared<const ComplexFftPlan>(fftSize);
    }
};

// Picks the FFT block size overlap-add convolution (see convolveOverlapAdd
// below) should use for a kernel of length `k`: an FFT-friendly size
// (goodFftSizeReal above -- the same one convolveShared's direct path
// relies on) minimizing total FFT work per *useful* output sample,
// L*log2(L)/(L-k+1). That ratio has a genuine interior minimum -- it blows
// up as L approaches k from above (almost no valid samples per block) and
// grows again like log2(L) once L is many times k (each block does
// proportionally more work than it needs to) -- so a short scan from just
// above k up to a generous 64x ceiling reliably finds it. The scan steps by
// doubling (L <<= 1) rather than re-deriving a fresh good size at every
// step: 2 is always among goodFftSizeReal's allowed factors {2,3,5}, so
// doubling an already-good size produces another one directly, and log2(L)
// stays small enough across the whole range that the scan itself is
// negligible next to the one convolveShared call it's deciding for.
inline size_t chooseOverlapAddBlockSize(size_t k) {
    size_t bestL = goodFftSizeReal(k + 1);
    double bestCost = std::numeric_limits<double>::infinity();
    for (size_t L = bestL; L <= bestL * 64; L <<= 1) {
        size_t validPerBlock = L - k + 1; // > 0, since L > k by construction
        double cost = ((double)L * std::log2((double)L)) / (double)validPerBlock;
        if (cost < bestCost) { bestCost = cost; bestL = L; }
    }
    return bestL;
}

// Overlap-add linear convolution of `signal` against `kernel` (both real),
// truncated/centered to 'same' mode exactly like convolveShared below --
// see its own comment for that indexing contract, which this reproduces
// (up to ordinary floating-point rounding) so it's a safe drop-in swap.
//
// Unlike convolveShared's single whole-signal FFT (cheap *amortized* over
// many calls since the signal side is computed once and shared, but the
// *kernel* side of every single call still pays for a transform sized to
// the whole recording, however short the kernel actually is), this
// transforms the signal in small blocks sized to *this kernel's own*
// length (chooseOverlapAddBlockSize above): each block costs O(L log L),
// and there are ~n/L of them, for a total O(n log k) instead of the direct
// path's O(n log n) -- a real win once k is meaningfully smaller than n,
// which is most rows of the CWT scalogram away from the very widest
// scales. See convolveShared's own dispatch, which estimates both costs
// for each actual call and picks whichever is cheaper rather than assuming
// this always wins.
//
// The per-block work itself (a small forward FFT, a pointwise multiply,
// and a small inverse FFT) is independent block to block -- only the
// *kernel* spectrum and the *output* they land in are shared -- so it runs
// via tbb::parallel_for rather than a plain loop. That parallel_for isn't
// wrapped in its own tbb::task_arena here: called from inside the CWT
// scalogram's row-level build (already running inside a
// kMaxParallelConvolutions-bounded arena, see wav_main.cpp), it correctly
// participates in and stays bounded by that same arena -- TBB's nesting is
// designed for exactly this. Called from a plain background thread instead
// (e.g. the live WAVELET/CONVOLUTION BAND panel's single-kernel rebuild),
// it falls back to TBB's default global arena (unbounded, up to every
// hardware thread) since nothing bounds it there; if that ever turns out
// to visibly compete with a concurrently-running heatmap build for the
// core(s) that build's own arena deliberately reserves for the UI thread,
// the fix is to wrap that call site in the same bounded arena too, not
// anything here.
//
// Blocks can't just add their own output straight into a shared
// accumulator the way the old sequential version did: adjacent blocks'
// L-sample outputs overlap by k-1 samples (that's the "add" in
// overlap-*add*), so two blocks finishing at the same time on different
// threads would race on those shared elements. Each block instead writes
// into its own disjoint slice of `blockOutputs` during the parallel phase
// -- no two blocks ever touch the same element there, so no race -- and a
// final sequential merge pass (cheap, O(fullLen) total, negligible next to
// the FFT work it's summing up) does the actual overlap-add into `full`.
inline std::vector<float> convolveOverlapAdd(const std::vector<float>& signal,
                                              const std::vector<float>& kernel) {
    const size_t n = signal.size();
    const size_t k = kernel.size();
    if (n == 0 || k == 0) return std::vector<float>(n, 0.0f);

    const size_t L = chooseOverlapAddBlockSize(k);
    const size_t validPerBlock = L - k + 1;
    const size_t specLen = L / 2 + 1;

    // Kernel's own spectrum, padded to L -- computed once per call, reused
    // (read-only) by every block below, the whole reason overlap-add is
    // cheap: the kernel is only ever transformed once, not once per block.
    // Deliberately *not* thread_local, unlike the scratch inside the block
    // lambda below: this has to stay valid and unchanged across the entire
    // (blocking) parallel_for call beneath it, and thread_local storage
    // can't promise that here. A thread blocked waiting on that
    // parallel_for doesn't just idle -- TBB's work-stealing can recruit it
    // to go execute other pending work in the meantime, including a
    // completely unrelated *outer* task (e.g. a different scalogram row)
    // that recursively re-enters this same function, on this same thread,
    // before the original call's parallel_for has returned. A thread_local
    // kernelSpec/kernelPadded would then get overwritten mid-flight by that
    // nested call -- exactly the bug this comment is warning the next
    // editor away from reintroducing (it briefly existed here as
    // thread_local and produced real, if intermittent, out-of-bounds reads
    // once row-level and block-level parallelism could interleave on one
    // thread). An ordinary local, captured by the block lambda's `[&]`,
    // sidesteps this entirely: it's unique to this call, not shared with
    // whatever else this thread ends up doing before this call returns.
    std::vector<float>   kernelPadded(L, 0.0f);
    std::vector<Complex> kernelSpec(specLen);
    std::copy(kernel.begin(), kernel.end(), kernelPadded.begin());
    execForward(L, kernelPadded.data(), kernelSpec.data());

    const size_t fullLen = n + k - 1; // length of the 'full' linear convolution
    const size_t numBlocks = (n + validPerBlock - 1) / validPerBlock;
    std::vector<float> blockOutputs((size_t)numBlocks * L); // block b's L-sample output lives at [b*L, (b+1)*L)
    const float invL = 1.0f / (float)L;

    tbb::parallel_for((size_t)0, numBlocks, [&](size_t b) {
        size_t start = b * validPerBlock;
        size_t segLen = std::min(validPerBlock, n - start);

        // thread_local, not per-block-index: however many blocks a given
        // TBB worker thread ends up running (one at a time, never
        // concurrently with itself), it reuses its own single copy of this
        // scratch across all of them, the same "avoid a fresh allocation
        // per unit of work" reasoning convolveShared's own scratch follows.
        thread_local std::vector<float>   blockPadded;
        thread_local std::vector<Complex> blockSpec;
        blockPadded.resize(L);
        blockSpec.resize(specLen);

        std::copy(signal.begin() + (long)start, signal.begin() + (long)(start + segLen), blockPadded.begin());
        std::fill(blockPadded.begin() + (long)segLen, blockPadded.end(), 0.0f);

        execForward(L, blockPadded.data(), blockSpec.data());
        for (size_t i = 0; i < blockSpec.size(); ++i) blockSpec[i] *= kernelSpec[i];

        float* dst = &blockOutputs[b * L];
        execInverse(L, blockSpec.data(), dst);
        for (size_t i = 0; i < L; ++i) dst[i] *= invL;
    });

    // Sequential overlap-add merge: each block's own linear convolution
    // (segLen input samples against the k-tap kernel) is exactly
    // segLen+k-1 samples long and fits entirely within its L-sample
    // transform (L >= validPerBlock+k-1 == L by construction) with no
    // circular wraparound, so every block's contribution can just be added
    // straight into `full` at its own start offset.
    std::vector<float> full(fullLen, 0.0f);
    for (size_t b = 0; b < numBlocks; ++b) {
        size_t start = b * validPerBlock;
        size_t copyLen = std::min(L, fullLen - start);
        const float* src = &blockOutputs[b * L];
        for (size_t i = 0; i < copyLen; ++i) full[start + i] += src[i];
    }

    const size_t offset = (k - 1) / 2;
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = full[i + offset];
    return out;
}

// Linear convolution of the signal behind `shared` and `kernel`, truncated
// to the signal's length and centered like numpy/scipy's 'same' mode --
// same contract as the old convolveSame, but (on the direct path below)
// only pays for the kernel's forward transform, the pointwise spectrum
// multiply, and the inverse transform: the signal's own transform is
// `shared.spectrum`, already done.
//
// Dispatches to whichever of two strategies is actually cheaper for this
// call's own kernel length, rather than always taking the direct path:
//   - Direct (below): one whole-recording-sized FFT, reusing shared.spectrum
//     -- cheap when the kernel is a meaningful fraction of the recording's
//     own length (the widest CWT scales), since the fixed fftSize is barely
//     larger than it needs to be either way.
//   - Overlap-add (convolveOverlapAdd above): the signal transformed in
//     small blocks sized to *this* kernel instead, O(n log k) total rather
//     than a fixed O(n log n) -- much cheaper once k is a small fraction of
//     n, which is most rows away from the widest scales; a tiny
//     high-frequency wavelet kernel no longer pays for a multi-million-point
//     FFT just because the recording itself is long.
// Both reproduce the exact same 'same'-mode output (see
// ComputeHeatmapRow's ConvolveShared.*OverlapAdd* tests in
// wavelet_test.cpp), so this choice is purely a performance one.
inline std::vector<float> convolveShared(const SharedSignalSpectrum& shared,
                                          const std::vector<float>& kernel) {
    const size_t k = kernel.size();
    if (shared.n == 0 || k == 0) return std::vector<float>(shared.n, 0.0f);
    const size_t fftSize = shared.fftSize;

    {
        // 2 transforms (the kernel's forward transform, and the product's
        // inverse transform -- the signal's own forward transform is
        // shared.spectrum, already paid for once and not part of this
        // call's own cost at all) -- matching costOverlapAdd's own "2 per
        // block, plus 1 for the kernel" counting convention below is what
        // makes this comparison meaningful; counting only 1 here (an
        // earlier version of this dispatch did) systematically undercounted
        // the direct path by 2x and so favored it far more often than it
        // actually deserved -- confirmed against real measured wall-clock
        // timings across a range of kernel lengths, not just reasoned about.
        const double costDirect = 2.0 * (double)fftSize * std::log2((double)fftSize);
        const size_t L = chooseOverlapAddBlockSize(k);
        const size_t validPerBlock = L - k + 1;
        const size_t numBlocks = (shared.n + validPerBlock - 1) / validPerBlock;
        // 2 transforms (forward+inverse) per block, plus one for the kernel.
        const double costOverlapAdd = (double)(2 * numBlocks + 1) * (double)L * std::log2((double)L);
        if (costOverlapAdd < costDirect) return convolveOverlapAdd(*shared.rawSignal, kernel);
    }

    thread_local std::vector<float>   padded;
    thread_local std::vector<Complex> spec;
    thread_local std::vector<float>   realOut;

    padded.resize(fftSize);
    std::copy(kernel.begin(), kernel.end(), padded.begin());
    std::fill(padded.begin() + k, padded.begin() + fftSize, 0.0f);

    spec.resize(fftSize / 2 + 1);
    execForward(fftSize, padded.data(), spec.data());
    for (size_t i = 0; i < spec.size(); ++i) spec[i] *= shared.spectrum[i];

    realOut.resize(fftSize);
    execInverse(fftSize, spec.data(), realOut.data());

    const size_t offset = (k - 1) / 2;
    const float  invFft = 1.0f / (float)fftSize;
    std::vector<float> out(shared.n);
    for (size_t i = 0; i < shared.n; ++i) out[i] = realOut[i + offset] * invFft;
    return out;
}

// Complex-kernel counterpart of convolveOverlapAdd, with the same block size
// (chooseOverlapAddBlockSize) and the same 'same'-mode output, but built as
// overlap-*save* rather than overlap-add, purely to keep memory down. Each
// block reads the L input samples its outputs depend on (the previous k-1
// as well as its own), does one circular convolution of length L, and keeps
// only the L-k+1 outputs that circular wraparound did not touch. Those
// ranges are disjoint from block to block, so each block writes straight
// into `out`: no per-block output staging (numBlocks*L values, ~1.3x the
// signal length, all alive at once), no separate 'full'-length accumulator,
// and no sequential merge pass. A call's large allocation is just `out`.
//
// The signal transform is shared by the kernel's real and imaginary parts:
// per block one r2c plus one c2c (about 3 real-FFT equivalents) instead of
// the 4 that two independent real convolutions would cost. Both plans and
// the kernel spectrum are built once per call and only read by the blocks.
// The kernel spectrum is pre-scaled by 1/L, so the inverse transforms need
// no normalization pass of their own.
//
// The block loop runs under tbb::this_task_arena::isolate. Without it, a
// thread waiting for this call's blocks can be handed an unrelated outer
// task meanwhile -- typically another scalogram row, which then starts its
// own convolution on top of this one's still-alive buffers. That nesting
// can stack several rows' worth of memory onto one thread, so the number of
// rows alive at once was no longer bounded by the heatmap arena's
// concurrency. Isolated, a waiting thread only helps with this call's own
// blocks. (This also makes the "why kernelSpec must not be thread_local"
// hazard described in convolveOverlapAdd impossible here, though the
// kernel spectrum stays an ordinary local regardless.)
//
// Per-block scratch is an ordinary local too, not thread_local: it is small
// next to the FFT work for the many-block case, and for the few-block case
// (a long kernel, large L) a thread_local would stay allocated on every
// TBB worker long after the call returned.
inline std::vector<Complex> convolveOverlapSaveComplex(const std::vector<float>& signal,
                                                        const std::vector<Complex>& kernel) {
    const size_t n = signal.size();
    const size_t k = kernel.size();
    if (n == 0 || k == 0) return std::vector<Complex>(n, Complex(0.0f, 0.0f));

    const size_t L = chooseOverlapAddBlockSize(k);
    const size_t validPerBlock = L - k + 1;
    const size_t numBlocks = (n + validPerBlock - 1) / validPerBlock;
    const size_t offset = (k - 1) / 2; // 'same' mode: out[i] == full[i + offset]

    const ComplexFftPlan cplan(L);
    const RealFftPlan    rplan(L);

    // Full L-bin complex kernel spectrum (a complex kernel's spectrum has no
    // conjugate symmetry, so all L bins are needed).
    std::vector<Complex> kernelSpec(L, Complex(0.0f, 0.0f));
    std::copy(kernel.begin(), kernel.end(), kernelSpec.begin());
    execComplexInPlace(cplan, kernelSpec.data(), /*forward=*/true, 1.0f / (float)L);

    std::vector<Complex> out(n);

    tbb::this_task_arena::isolate([&] {
        tbb::parallel_for((size_t)0, numBlocks, [&](size_t b) {
            const size_t i0 = b * validPerBlock;               // first output sample of this block
            const size_t count = std::min(validPerBlock, n - i0);

            // full[j] needs signal[j-k+1 .. j]. This block's outputs are
            // full[i0+offset .. i0+offset+count), so it reads the L samples
            // from segStart = i0 + offset - (k-1) on, zero outside [0, n).
            const long segStart = (long)i0 + (long)offset - (long)(k - 1);
            std::vector<float> seg(L, 0.0f);
            const long from = std::max(segStart, 0L);
            const long to   = std::min(segStart + (long)L, (long)n);
            if (to > from)
                std::copy(signal.begin() + from, signal.begin() + to, seg.begin() + (from - segStart));
            rplan.exec(seg.data(), 1.0f, /*r2hc=*/true);

            std::vector<Complex> prod(kernelSpec);
            multiplyByPackedRealSpectrum(prod.data(), seg.data(), L);
            execComplexInPlace(cplan, prod.data(), /*forward=*/false);

            // Circular index k-1+u is full[segStart + k-1+u] == full[i0+offset+u],
            // past the k-1 samples that wraparound corrupted.
            std::copy(prod.begin() + (long)(k - 1), prod.begin() + (long)(k - 1 + count), out.begin() + (long)i0);
        });
    });
    return out;
}

// Complex counterpart of convolveShared: convolves the (real) shared signal
// against a complex (analytic, see makeAnalyticWavelet above) kernel, with
// the same 'same'-mode contract. Mathematically this is still
//   x * (kernelRe + i*kernelIm) == (x*kernelRe) + i*(x*kernelIm)
// (it used to be computed literally that way, as two convolveShared calls),
// but it now runs as one complex convolution: the kernel's full complex
// spectrum times the signal's spectrum (extended from its stored half by
// conjugate symmetry), then a single complex inverse transform. Any complex
// kernel works, not just exactly-analytic ones, and the output matches the
// two-real-convolutions formulation up to float rounding.
//
// Same direct vs blocked dispatch as convolveShared, with costs counted in
// the same units (one real-input transform of size N == N log2 N; a complex
// transform counts double):
//   direct:      kernel c2c + inverse c2c                      = 4 units at fftSize
//   overlap-save: kernel c2c + per block (r2c + inverse c2c)   = 2 + 3*numBlocks at L
//
// Memory: the direct path's working set is one fftSize-long complex buffer,
// transformed in place through all three steps (kernel spectrum -> product
// -> output), plus PocketFFT's own same-sized scratch while a transform
// runs; the twiddle tables are shared.complexPlan, built once in prepare()
// rather than twice per call. The buffer is an ordinary local, not
// thread_local, so nothing whole-recording-sized stays allocated on a TBB
// worker after the call returns.
inline std::vector<Complex> convolveSharedComplex(const SharedSignalSpectrum& shared,
                                                    const std::vector<Complex>& kernel) {
    const size_t k = kernel.size();
    if (shared.n == 0 || k == 0) return std::vector<Complex>(shared.n, Complex(0.0f, 0.0f));
    const size_t fftSize = shared.fftSize;

    {
        const double costDirect = 4.0 * (double)fftSize * std::log2((double)fftSize);
        const size_t L = chooseOverlapAddBlockSize(k);
        const size_t validPerBlock = L - k + 1;
        const size_t numBlocks = (shared.n + validPerBlock - 1) / validPerBlock;
        const double costBlocked = (double)(3 * numBlocks + 2) * (double)L * std::log2((double)L);
        if (costBlocked < costDirect) return convolveOverlapSaveComplex(*shared.rawSignal, kernel);
    }

    std::vector<Complex> buf(fftSize, Complex(0.0f, 0.0f));
    std::copy(kernel.begin(), kernel.end(), buf.begin());

    const ComplexFftPlan& plan = *shared.complexPlan;
    execComplexInPlace(plan, buf.data(), /*forward=*/true);
    multiplyByRealSignalSpectrum(buf.data(), shared.spectrum.data(), fftSize);
    execComplexInPlace(plan, buf.data(), /*forward=*/false, 1.0f / (float)fftSize);

    const size_t offset = (k - 1) / 2;
    return std::vector<Complex>(buf.begin() + (long)offset, buf.begin() + (long)(offset + shared.n));
}

// ─── CWT row (used by the scalogram, the CONVOLUTION BAND panel, and the
// 'O' search) ────────────────────────────────────────────────────────────
// Pulled out of wav_main.cpp so the actual "sweep scales, build a
// scalogram row" math is reachable from a test binary and checkable
// against synthetic signals with a known answer (see wavelet_test.cpp),
// not just the individual kernel-shape and FFT-convolution primitives
// above it -- those already have direct known-answer tests, but nothing
// previously exercised the energy normalization that puts every scale on
// equal footing, or the carrier-relative phase residual end to end.
//
// Family dispatch itself -- "which wavelet" -- lives one level up now, in
// mother_wavelet.hpp's MotherWavelet interface: every function below takes
// a `const MotherWavelet&` directly rather than an enum/switch, so it works
// unchanged for any registered family, built-in or a caller's own.

// Morlet's oscillator frequency at (hScale, fScale).
inline double dilatedOscillatorF0(double hScale, double fScale, const WaveletFamilyParams& p) {
    return (p.baseF0Hz * fScale) / hScale;
}

// The (hScale, fScale) that puts `wavelet` at `hz`, asked for the cycles that
// `fScale` stands for, without ever going wider than `maxHScale`. Every
// family's frequency goes as 1/hScale. Where the cycles asked for would need
// a wider wavelet than allowed, the frequency is kept and the cycles give
// way: clamping hScale alone would silently move the wavelet to a higher
// frequency than the row it is drawn on. A family with no frequency parameter
// has no cycles to give, so it is just clamped.
struct WaveletTuning { double hScale, fScale; };
inline WaveletTuning tuneWaveletToHz(const MotherWavelet& wavelet, double hz, double fScale,
                                     double maxHScale, const WaveletFamilyParams& p) {
    const double hScale = wavelet.referenceCarrierHz(1.0, fScale, p) / hz;
    if (hScale <= maxHScale) return {hScale, fScale};
    return {maxHScale, wavelet.hasFrequencyParam() ? fScale * maxHScale / hScale : fScale};
}

// Wraps an angle (radians) into (-pi, pi] -- used to fold both a raw
// carrier-phase ramp and an analytic-minus-carrier residual back into a
// bounded range after subtracting a linearly-growing reference phase.
inline double wrapToPi(double x) {
    return std::atan2(std::sin(x), std::cos(x));
}

// Builds the dilated kernel at (hScale, fScale) and energy-normalizes it
// (unit L2 norm) rather than leaving it peak-normalized as
// wavelet.build() returns it -- a wider envelope simply has more samples
// and so more raw energy, which would otherwise make anything scored from
// it trivially prefer the widest/lowest scale regardless of how well it
// actually matches the signal. Putting every scale on equal footing means
// what wins is genuine resonance with the signal's content, not just
// window length -- the same reason the standard CWT scales wavelets by
// 1/sqrt(scale). Shared by the 'O' search and every row of the scalogram
// (computeHeatmapRow below); the *display* kernel (wav_main.cpp's
// morletUnit2x) deliberately stays peak-normalized instead, since that's
// what makes the wavelet panel's trace comparable across scales by eye.
inline std::vector<float> buildEnergyNormalizedKernel(const MotherWavelet& wavelet, double hScale, double fScale,
                                                        const WaveletFamilyParams& p,
                                                        double sigmaMultiple) {
    std::vector<float> kernel = wavelet.build(hScale, fScale, p, sigmaMultiple);
    double energy = 0.0;
    for (float x : kernel) energy += (double)x * (double)x;
    double norm = (energy > 1e-20) ? 1.0 / std::sqrt(energy) : 0.0;
    for (float& x : kernel) x = (float)((double)x * norm);
    return kernel;
}

// How computeHeatmapRow scales a row's magnitudes.
//
// Energy: the raw coefficient against the unit-L2 kernel above (pywavelet's
//   1/sqrt(scale) convention, which scripts/cross_validate.py compares
//   against). White noise comes out flat across scales, but a pure tone of
//   amplitude a reads a * |R(f)|, where the kernel's gain R grows as
//   sqrt(scale): two equally loud tones at 80 Hz and 700 Hz give ridges
//   ~3x apart, the lower one brighter.
// Amplitude: the same coefficient divided by the row's own gain at its
//   reference frequency (cwtRowAmplitudeGain below), so a cosine of
//   amplitude a at that frequency reads exactly a, at any scale, in the
//   recording's own sample units. Equally loud tones give equally bright
//   ridges; broadband content (noise, clicks) reads brighter toward high
//   frequencies instead. The same idea as MATLAB cwt's default L1
//   normalization, defined by the response itself rather than by a power of
//   the scale, so it also holds for a family whose shape changes with scale.
enum class CwtNorm { Energy, Amplitude };

// |R(fHz)|, the magnitude of a real kernel's frequency response at fHz:
// the factor a cosine of that frequency comes out of the *analytic*
// convolution scaled by (makeAnalyticWavelet doubles R for f > 0, and the
// cosine's own positive-frequency half carries half its amplitude, so the
// two cancel). Independent of where the kernel is centered. Rotates one
// phasor rather than calling cos/sin per sample: the low-frequency rows'
// kernels run to millions of samples, and this runs once per row.
inline double kernelGainAtHz(const std::vector<float>& kernel, double fHz, double sampleRate) {
    const double w = 2.0 * kPi * fHz / sampleRate;
    const std::complex<double> step(std::cos(w), -std::sin(w));
    std::complex<double> phasor(1.0, 0.0), acc(0.0, 0.0);
    for (float x : kernel) {
        acc += (double)x * phasor;
        phasor *= step;
    }
    return std::abs(acc);
}

// The gain CwtNorm::Amplitude divides a row's energy-normalized magnitudes
// by: |R| of the energy-normalized kernel at the family's reference
// frequency. From the closed-form response where the family has one (the
// untruncated wavelet, what computeHeatmapRowBandLimited convolves with),
// otherwise from the built kernel (what computeHeatmapRowViaKernel
// convolves with). The two row paths each compute this from their own
// response instead, so a matched tone reads its amplitude exactly whichever
// path a row takes; this standalone version is for callers converting an
// energy-normalized number into the same units, e.g. wav_main.cpp turning
// an 'O' search peak into a scalogram brightness seed.
inline double cwtRowAmplitudeGain(const MotherWavelet& wavelet, double hScale, double fScale,
                                   const WaveletFamilyParams& p, double sigmaMultiple) {
    const double carrierHz = wavelet.referenceCarrierHz(hScale, fScale, p);
    double loHz, hiHz, halfSupportSeconds;
    if (wavelet.analyticBand(hScale, fScale, p, sigmaMultiple, loHz, hiHz, halfSupportSeconds)) {
        float analytic = 0.0f;
        wavelet.sampleAnalyticResponse(hScale, fScale, p, carrierHz, 0.0, 1, &analytic);
        return 0.5 * (double)analytic; // analytic response is 2R for f > 0
    }
    return kernelGainAtHz(buildEnergyNormalizedKernel(wavelet, hScale, fScale, p, sigmaMultiple),
                          carrierHz, p.sampleRate);
}

// 1/gain, or 0 for a row with no response at its reference frequency
// (nothing meaningful to scale to; its magnitudes are ~0 anyway).
inline float amplitudeNormFactor(double gain) {
    return gain > 1e-20 ? (float)(1.0 / gain) : 0.0f;
}

// One CWT row's worth of binned magnitude/phase columns: the wavelet's
// convolution against the whole recording at a single (hScale, fScale),
// reduced to `cols` columns of (max analytic-envelope magnitude, carrier-
// relative phase residual at that magnitude's own sample). Used both to
// sweep every row of the scalogram (one call per hScale) and, at a single
// live (hScale, fScale), for wav_main.cpp's CONVOLUTION BAND panel.
//
// The kernel is extended to its complex analytic version (see
// makeAnalyticWavelet above) before convolving, so |c[i]| is the analytic
// envelope -- smooth, not oscillating at the carrier frequency the way
// |realConv[i]| would be.
//
// outPhase is a *residual*, not raw arg(c[i]) (unless `rawPhase` is set --
// see below): raw instantaneous phase wraps through its whole range every
// single carrier cycle, so at a fast carrier that's potentially many full
// wraps between one binned column and the next, reading as flickering
// noise even for a rock-solid, perfectly phase-locked resonance -- there's
// nothing actually unstable, wrapped absolute phase just always cycles
// regardless of match quality. Subtracting the reference carrier's own
// expected linear phase ramp before wrapping leaves only genuine deviation
// from that reference, which -- for a real match -- sits still; only an
// actual mismatch between the signal's instantaneous frequency and this
// row's dialed frequency makes it drift. See wavelet_test.cpp's
// ComputeHeatmapRow.PhaseResidualStaysNearZeroAlongAMatchedTonesRidge for
// exactly this property checked against a synthetic signal.
//
// `rawPhase` (default off) skips that subtraction and returns wrapped
// *absolute* phase instead -- the pywavelet/matplotlib convention (see
// docs/phase.md), where a resonant ridge reads as fast vertical rainbow
// stripes (cycling every carrier period) rather than this project's
// default stable-hue-at-a-match horizontal-stripe convention. wav_main.cpp
// wires this to 'H' as an alternate scalogram/CONVOLUTION BAND colorway,
// not a different measurement -- same magnitude, same underlying complex
// coefficient, just colored by its raw phase instead of a carrier-relative
// residual.
//
// `norm` (default CwtNorm::Energy) picks the magnitude scale -- see CwtNorm.
// It never changes the phase, or the shape of a row: Amplitude divides every
// column of a row by the same per-row constant.
//
// Two implementations, same contract: computeHeatmapRowBandLimited (below)
// for families with a closed-form spectrum (Morlet), computeHeatmapRowViaKernel
// for everything else. computeHeatmapRow at the bottom picks between them.

// Time-domain kernel path: build the kernel, make it analytic, convolve it
// against the whole recording at full sample rate, then reduce to columns.
// Works for any family.
inline void computeHeatmapRowViaKernel(const SharedSignalSpectrum& shared, const MotherWavelet& wavelet,
                                        double hScale, double fScale, int cols,
                                        const WaveletFamilyParams& p, double kernelSigmaMultiple,
                                        std::vector<float>& outMag, std::vector<float>& outPhase,
                                        bool rawPhase = false, CwtNorm norm = CwtNorm::Energy) {
    std::vector<float> kernel = buildEnergyNormalizedKernel(wavelet, hScale, fScale, p, kernelSigmaMultiple);
    std::vector<Complex> analyticKernel = makeAnalyticWavelet(kernel);
    std::vector<Complex> c = convolveSharedComplex(shared, analyticKernel);
    double carrierHz = wavelet.referenceCarrierHz(hScale, fScale, p);
    const float magScale = norm == CwtNorm::Amplitude
        ? amplitudeNormFactor(kernelGainAtHz(kernel, carrierHz, p.sampleRate)) : 1.0f;
    outMag.assign((size_t)cols, 0.0f);
    outPhase.assign((size_t)cols, 0.0f);
    size_t n = c.size();
    for (size_t i = 0; i < n; ++i) {
        size_t col = std::min((size_t)cols - 1, (i * (size_t)cols) / std::max(n, (size_t)1));
        float mag = std::abs(c[i]);
        if (mag > outMag[col]) {
            double carrierPhase = rawPhase ? 0.0
                                            : wrapToPi(2.0 * kPi * carrierHz * ((double)i / p.sampleRate));
            outMag[col] = mag;
            outPhase[col] = (float)wrapToPi((double)std::arg(c[i]) - carrierPhase);
        }
    }
    if (magScale != 1.0f)
        for (float& m : outMag) m *= magScale;
}

// How densely the band-limited path samples its output, relative to the
// minimum that represents the band exactly. Sampling at exactly the band's
// width would already reconstruct the coefficient perfectly, but the per-
// column peak is read off the samples themselves, so a sharp transient's
// envelope peak can fall between two of them. At 2x, a Morlet's narrowest
// possible envelope (an impulse's: a Gaussian of the wavelet's own sigma)
// is sampled every ~0.26 sigma, so the peak is underestimated by under 1%.
inline constexpr double kBandLimitedOversample = 2.0;
// Minimum output samples per scalogram column. Beyond never leaving a column
// empty: where an envelope rises or falls across a whole column (narrow-band,
// low-frequency rows, whose envelopes are wider than a column), the column's
// true maximum sits right at its edge, and the nearest decimated sample can
// be up to one sample spacing inside it -- so this bounds that error to an
// 1/8-column time shift. Nearly free: only rows whose band is narrower than
// this ever sit at this floor, and their transforms are tiny anyway.
inline constexpr double kBandLimitedSamplesPerColumn = 8.0;
// Largest response at DC, relative to the band's peak, the band-limited path
// accepts. A wavelet with non-negligible DC response (a Morlet of under about
// one cycle) has an analytic version with slowly decaying ~1/t tails, which
// in the shared spectrum's circular convolution wrap around the zero-padding
// between the recording's end and start. The time-domain path truncates
// those tails to the kernel's own length instead; such rows keep it.
inline constexpr float kBandLimitedMaxDcResponse = 1e-5f;

// The band-limited path below does one transform of M points per row. Once M
// outgrows a core's cache that stops paying: rows run on every core at once
// and all wait for the same memory. Rows above this many points are computed
// in blocks instead (computeHeatmapRowInBlocks) -- in practice a Mexican
// hat's upper rows and a low-cycle Morlet's top ones. Measured on 10 threads,
// a 30 s recording's 270 Mexican hat rows: 2.0 s without blocks, 0.6 s with.
inline constexpr size_t kBlockedRowMinPoints = size_t{1} << 17;
// Samples per block, and how much of each end is thrown away: the outer half
// of that margin fades the input in or out, so that the jump between a
// block's two ends makes no trace of its own; the inner half has to hold
// the wavelet's tails.
inline constexpr size_t kRowBlockSize = size_t{1} << 13;
inline constexpr size_t kRowBlockMargin = size_t{1} << 10;

// The same row as computeHeatmapRowBandLimited, computed block by block
// (overlap-save) with the closed-form response sampled at the block's own
// frequency bins. Returns false, leaving outMag/outPhase untouched, if the
// wavelet is too long for a block's margin or responds at DC.
//
// The one difference in the result: the faint ~1/t tail a click leaves in a
// row whose band is cut at Nyquist ends 512 to 1024 samples after the click,
// where it is down to about 0.1% of the click's own peak.
inline bool computeHeatmapRowInBlocks(const SharedSignalSpectrum& shared, const MotherWavelet& wavelet,
                                       double hScale, double fScale, int cols,
                                       const WaveletFamilyParams& p, double kernelSigmaMultiple,
                                       std::vector<float>& outMag, std::vector<float>& outPhase,
                                       bool rawPhase = false, CwtNorm norm = CwtNorm::Energy) {
    constexpr size_t B = kRowBlockSize, margin = kRowBlockMargin, hop = B - 2 * margin, fade = margin / 2;
    const std::vector<float>& signal = *shared.rawSignal;
    const size_t n = shared.n;
    if (n == 0 || cols <= 0) return false;
    const double fs = p.sampleRate;

    double loHz, hiHz, halfSupportSeconds;
    if (!wavelet.analyticBand(hScale, fScale, p, kernelSigmaMultiple, loHz, hiHz, halfSupportSeconds))
        return false;
    if (!(loHz < 0.5 * fs)) return false;
    // Twice the support: at 3 sigma a tail is still 1% of the peak, at 6 it's gone.
    if (!(2.0 * halfSupportSeconds * fs <= (double)(margin - fade))) return false;

    const double binHz = fs / (double)B;
    const size_t jLo = (size_t)std::floor(loHz / binHz);
    const size_t jHi = std::min(B / 2, (size_t)std::ceil(std::min(hiHz, 0.5 * fs) / binHz));
    const size_t bandBins = jHi - jLo + 1;

    // Every `stride`-th sample is enough (see kBandLimitedOversample and
    // kBandLimitedSamplesPerColumn). A power of two dividing the margin and
    // the hop, so every block's outputs fall on multiples of it.
    size_t stride = 1;
    while (2 * stride <= fade && kBandLimitedOversample * (double)bandBins <= (double)(B / (2 * stride))
           && kBandLimitedSamplesPerColumn * (double)cols * (double)(2 * stride) <= (double)n)
        stride *= 2;
    const size_t M = B / stride;

    std::vector<float> response(bandBins);
    wavelet.sampleAnalyticResponse(hScale, fScale, p, (double)jLo * binHz, binHz, bandBins, response.data());
    if (jLo == 0 && response[0] > kBandLimitedMaxDcResponse * *std::max_element(response.begin(), response.end()))
        return false;
    if (jLo == 0) response.front() *= 0.5f; // as makeAnalyticWavelet: DC and Nyquist aren't doubled
    if (jHi == B / 2) response.back() *= 0.5f;

    static const std::vector<float> fadeIn = [] {
        std::vector<float> f(fade);
        for (size_t i = 0; i < fade; ++i) f[i] = (float)(0.5 - 0.5 * std::cos(kPi * ((double)i + 0.5) / (double)fade));
        return f;
    }();

    const auto plan = pocketfft::detail::get_plan<ComplexFftPlan>(M);
    std::vector<float>   in(B);
    std::vector<Complex> spec(B / 2 + 1), buf(M);
    struct Best { float power = 0.0f; Complex value; size_t sample = 0, q = 0; };
    std::vector<Best> best((size_t)cols);

    size_t col = 0;
    auto colEnd = [&](size_t c) { return ((c + 1) * n + (size_t)cols - 1) / (size_t)cols; }; // first sample past column c
    for (size_t start = 0; start < n; start += hop) {
        // Block sample k is recording sample start + k - margin; silence outside it.
        const size_t head = start < margin ? margin - start : 0;
        const size_t have = std::min(B, n + margin - start);
        std::fill(in.begin(), in.begin() + (long)head, 0.0f);
        std::copy(signal.begin() + (long)(start + head - margin), signal.begin() + (long)(start + have - margin),
                  in.begin() + (long)head);
        std::fill(in.begin() + (long)have, in.end(), 0.0f);
        for (size_t i = 0; i < fade; ++i) {
            in[i] *= fadeIn[i];
            in[B - 1 - i] *= fadeIn[i];
        }

        execForward(B, in.data(), spec.data());
        for (size_t b = 0; b < bandBins; ++b) buf[b] = spec[jLo + b] * response[b];
        std::fill(buf.begin() + (long)bandBins, buf.end(), Complex(0.0f, 0.0f));
        execComplexInPlace(*plan, buf.data(), /*forward=*/false, 1.0f / (float)B);

        const size_t stop = std::min(n, start + hop);
        size_t i = start, q = margin / stride;
        while (i < stop) {
            while (i >= colEnd(col)) ++col;
            const size_t runStop = std::min(stop, colEnd(col));
            Best& top = best[col];
            for (; i < runStop; i += stride, ++q) {
                const float power = std::norm(buf[q]);
                if (power > top.power) top = {power, buf[q], i, q};
            }
        }
    }

    const double carrierHz = wavelet.referenceCarrierHz(hScale, fScale, p);
    float magScale = 1.0f;
    if (norm == CwtNorm::Amplitude) {
        float analytic = 0.0f;
        wavelet.sampleAnalyticResponse(hScale, fScale, p, carrierHz, 0.0, 1, &analytic);
        magScale = amplitudeNormFactor(0.5 * (double)analytic);
    }
    outMag.assign((size_t)cols, 0.0f);
    outPhase.assign((size_t)cols, 0.0f);
    for (size_t c = 0; c < (size_t)cols; ++c) {
        const Best& top = best[c];
        if (top.power == 0.0f) continue;
        outMag[c] = std::sqrt(top.power) * magScale;
        // The band was shifted down by jLo bins of this block: put that back.
        double cycles = (double)((jLo * top.q) % M) / (double)M;
        if (!rawPhase) cycles -= carrierHz * (double)top.sample / fs;
        outPhase[c] = (float)wrapToPi((double)std::arg(top.value) + 2.0 * kPi * (cycles - std::floor(cycles)));
    }
    return true;
}

// Band-limited, decimated path. The analytic coefficient c(t) only contains
// the frequencies inside the wavelet's band [jLo, jHi] (in FFT bins of the
// shared spectrum), so it is fully determined by those few bins:
//
//   c(t) = (1/N) sum_{j=jLo..jHi} X[j] W[j] e^{2 pi i j t / N}
//        = (1/N) e^{2 pi i jLo t / N} * sum_{b} X[jLo+b] W[jLo+b] e^{2 pi i b t / N}
//
// Evaluated at t = q N / M (q = 0..M-1), the remaining sum is exactly an
// M-point inverse FFT of the band shifted down to bin 0, valid for any
// M >= band width. So instead of two whole-recording FFTs per row (plus the
// kernel's own), this costs one FFT of M points, where M only has to cover
// the band (kBandLimitedOversample) and give every column a few samples
// (kBandLimitedSamplesPerColumn) -- for low-frequency rows a few thousand
// points instead of tens of millions. The e^{2 pi i jLo t / N} factor that
// the shift took out is put back into the phase only for each column's
// winning sample; in residual mode it partly cancels the reference carrier,
// so neither is ever evaluated per sample.
//
// Returns false, leaving outMag/outPhase untouched, when this path doesn't
// apply and the caller should use computeHeatmapRowViaKernel instead:
//   - the family has no closed-form response (MotherWavelet::analyticBand);
//   - the whole band lies above Nyquist;
//   - the shared spectrum isn't zero-padded enough for this kernel's support
//     (the same requirement the time-domain path has);
//   - the wavelet responds at DC (see kBandLimitedMaxDcResponse).
//
// A band reaching past Nyquist is cut off there: the recording has nothing
// above it. (The time-domain path's sampled kernel instead folds that part of
// its response back down, so near the top of the scalogram it reads tones too
// loud and at the wrong row.) The cut is a sharp edge, so a click leaves a
// faint ~1/t tail in those top rows: a few percent after 20 samples.
//
// Differences from computeHeatmapRowViaKernel's output: the response is the
// untruncated wavelet rather than one cut at kernelSigmaMultiple sigma (a
// slightly cleaner spectrum, ~1% magnitude difference at the default 3
// sigma), and each column's peak is taken over the decimated samples rather
// than every input sample (see kBandLimitedOversample).
inline bool computeHeatmapRowBandLimited(const SharedSignalSpectrum& shared, const MotherWavelet& wavelet,
                                          double hScale, double fScale, int cols,
                                          const WaveletFamilyParams& p, double kernelSigmaMultiple,
                                          std::vector<float>& outMag, std::vector<float>& outPhase,
                                          bool rawPhase = false, CwtNorm norm = CwtNorm::Energy) {
    const size_t n = shared.n, N = shared.fftSize;
    if (n == 0 || cols <= 0) return false;
    const double fs = p.sampleRate;

    double loHz, hiHz, halfSupportSeconds;
    if (!wavelet.analyticBand(hScale, fScale, p, kernelSigmaMultiple, loHz, hiHz, halfSupportSeconds))
        return false;
    if (!(loHz < 0.5 * fs)) return false;
    hiHz = std::min(hiHz, 0.5 * fs);
    const double halfSupport = std::llround(std::clamp(halfSupportSeconds * fs, 0.0, 1e7));
    if ((double)(N - n) < 2.0 * halfSupport) return false;

    const double binHz = fs / (double)N;
    const size_t nyquistBin = N / 2;
    const size_t jLo = std::min(nyquistBin, (size_t)std::floor(loHz / binHz));
    const size_t jHi = std::min(nyquistBin, (size_t)std::ceil(hiHz / binHz));
    const size_t bandBins = jHi - jLo + 1;

    const double mForBand = kBandLimitedOversample * (double)bandBins;
    const double mForCols = kBandLimitedSamplesPerColumn * (double)cols * (double)N / (double)n;
    size_t M = goodFftSizeCmplx((size_t)std::ceil(std::max(mForBand, mForCols)));
    if (M >= N) M = N; // no decimation left to gain; N is itself a cheap transform size, and >= bandBins
    if (M > kBlockedRowMinPoints
        && computeHeatmapRowInBlocks(shared, wavelet, hScale, fScale, cols, p, kernelSigmaMultiple, outMag, outPhase,
                                      rawPhase, norm))
        return true;

    // Band, shifted down to bin 0, times the wavelet's response. Per-thread
    // scratch: rows run concurrently on TBB workers (see wav_main.cpp's
    // heatmapBuildJob), and these are reused row after row on each one.
    thread_local std::vector<float>   response;
    thread_local std::vector<Complex> buf;
    response.resize(bandBins);
    wavelet.sampleAnalyticResponse(hScale, fScale, p, (double)jLo * binHz, binHz, bandBins, response.data());
    if (jLo == 0 && response[0] > kBandLimitedMaxDcResponse * *std::max_element(response.begin(), response.end()))
        return false;
    buf.assign(M, Complex(0.0f, 0.0f));
    for (size_t b = 0; b < bandBins; ++b) {
        const size_t j = jLo + b;
        // makeAnalyticWavelet doubles positive frequencies but not DC or Nyquist.
        const float w = (j == 0 || (N % 2 == 0 && j == nyquistBin)) ? 0.5f * response[b] : response[b];
        buf[b] = shared.spectrum[j] * w;
    }

    // Plans come from PocketFFT's own small cache: many rows share an M (all
    // the narrow-band ones sit at the mForCols floor), so most are reused.
    const auto plan = pocketfft::detail::get_plan<ComplexFftPlan>(M);
    execComplexInPlace(*plan, buf.data(), /*forward=*/false, 1.0f / (float)N);

    // Output sample q sits at input time t = q N / M samples; only t < n is
    // part of the recording (the rest is the zero-padding's tail).
    // Column c covers t in [c n / cols, (c+1) n / cols), the same binning as
    // the kernel path, i.e. q from ceil(c M n / (N cols)) up to the next
    // column's start. Exact integer bounds (128-bit: M n cols can pass 2^64).
    using u128 = unsigned __int128;
    const size_t qEnd = std::min(M, (size_t)(((u128)n * M + N - 1) / N));
    auto qStart = [&](size_t c) {
        const u128 den = (u128)N * (u128)cols;
        return (size_t)(((u128)c * M * n + den - 1) / den);
    };

    thread_local std::vector<size_t> bestQ;
    bestQ.assign((size_t)cols, SIZE_MAX);
    outMag.assign((size_t)cols, 0.0f); // holds squared magnitude until the end
    size_t q = 0;
    for (size_t col = 0; col < (size_t)cols; ++col) {
        const size_t qStop = std::min(qEnd, qStart(col + 1));
        float best = 0.0f;
        for (; q < qStop; ++q) {
            const float pw = std::norm(buf[q]);
            if (pw > best) { best = pw; bestQ[col] = q; }
        }
        outMag[col] = best;
    }

    // Phase of c at q is arg(buf[q]) + 2 pi jLo q / M. Residual mode
    // subtracts the reference carrier's 2 pi carrierHz t / fs as well, which
    // at t = q N / M combines into 2 pi q (jLo - carrierHz N / fs) / M.
    const double carrierHz = wavelet.referenceCarrierHz(hScale, fScale, p);
    const double carrierBins = rawPhase ? 0.0 : carrierHz * (double)N / fs;
    const double shiftBins = (double)jLo - carrierBins;
    // CwtNorm::Amplitude: this path's own (untruncated) response at the
    // carrier, so a matched tone reads its amplitude here exactly as it
    // does on the kernel path -- see cwtRowAmplitudeGain.
    float magScale = 1.0f;
    if (norm == CwtNorm::Amplitude) {
        float analytic = 0.0f;
        wavelet.sampleAnalyticResponse(hScale, fScale, p, carrierHz, 0.0, 1, &analytic);
        magScale = amplitudeNormFactor(0.5 * (double)analytic);
    }
    outPhase.assign((size_t)cols, 0.0f);
    for (size_t col = 0; col < (size_t)cols; ++col) {
        outMag[col] = std::sqrt(outMag[col]) * magScale;
        const size_t q = bestQ[col];
        if (q == SIZE_MAX) continue;
        double cycles;
        if (rawPhase) {
            cycles = (double)((jLo * q) % M) / (double)M; // exact: jLo * q fits easily in 64 bits
        } else {
            cycles = shiftBins * (double)q / (double)M;
            cycles -= std::floor(cycles);
        }
        outPhase[col] = (float)wrapToPi((double)std::arg(buf[q]) + 2.0 * kPi * cycles);
    }
    return true;
}

inline void computeHeatmapRow(const SharedSignalSpectrum& shared, const MotherWavelet& wavelet,
                               double hScale, double fScale, int cols,
                               const WaveletFamilyParams& p, double kernelSigmaMultiple,
                               std::vector<float>& outMag, std::vector<float>& outPhase,
                               bool rawPhase = false, CwtNorm norm = CwtNorm::Energy) {
    if (computeHeatmapRowBandLimited(shared, wavelet, hScale, fScale, cols, p, kernelSigmaMultiple,
                                      outMag, outPhase, rawPhase, norm))
        return;
    computeHeatmapRowViaKernel(shared, wavelet, hScale, fScale, cols, p, kernelSigmaMultiple,
                               outMag, outPhase, rawPhase, norm);
}

// How long after a click a scalogram row still reads at least `level` (0 to
// 1) of that click's own peak, in seconds. The same distance either side of
// the click, and so also how far a row's values near either end of a
// recording are shaped by that end: the cone of influence (Torrence & Compo
// 1998, section 3g) at that level.
//
// Measured, not derived from sigma: it is the row's own response, cut at
// Nyquist the way computeHeatmapRowBandLimited cuts it, taken back to the
// time domain. That matters where a closed form would mislead: a Morlet
// reaches 1% at 3.03 sigma, but the analytic Mexican hat's tails die out
// only as a power of t (1% at 5.8 sigma, 0.01% at 25), and a row whose band
// is cut at Nyquist rings on as ~1/t (the 20 kHz row of a 1-cycle Morlet at
// 44.1 kHz reaches 1% at 96 samples, about 44 sigma).
//
// nullopt if the family has no closed-form response (analyticBand), if the
// whole band lies above Nyquist, if `level` is outside (0, 1), or if there is
// no sample rate.
inline std::optional<double> waveletReachSeconds(const MotherWavelet& wavelet, double hScale, double fScale,
                                                 const WaveletFamilyParams& p, double level) {
    double loHz, hiHz, sigmaSeconds;
    // At a sigmaMultiple of 1 the half-support is one envelope sigma: a
    // first guess at the time scale.
    if (!(level > 0.0 && level < 1.0) || !(p.sampleRate > 0.0)
        || !wavelet.analyticBand(hScale, fScale, p, 1.0, loHz, hiHz, sigmaSeconds))
        return std::nullopt;
    hiHz = std::min(hiHz, 0.5 * p.sampleRate);
    if (!(loHz < hiHz) || !(sigmaSeconds > 0.0) || !std::isfinite(sigmaSeconds)) return std::nullopt;

    // The response is sampled every 1/span Hz, so its inverse transform is
    // the envelope over a circular span of `span` seconds, from -span/2 to
    // span/2. The span doubles until the outer half of each side is below a
    // quarter of `level`: then wraparound from beyond it moves the result by
    // well under 1% (measured against a margin of a tenth, which costs ~15x
    // as much on a ~1/t tail). The envelope gets at least kMinPoints samples
    // across the span, so a short reach is still found to a small fraction
    // of itself, and more only where the band needs them: an inverse
    // transform holds no more frequencies than it has points.
    // Double precision, so a low `level` isn't lost in rounding.
    using Plan = pocketfft::detail::pocketfft_c<double>;
    constexpr size_t kMinPoints = 1024;
    constexpr double kOuterMargin = 0.25;
    constexpr size_t kMaxBins = size_t{1} << 20; // gives up widening past this
    std::vector<float> response;
    std::vector<std::complex<double>> env;
    for (double span = 16.0 * sigmaSeconds;; span *= 2.0) {
        const size_t bins = (size_t)std::floor((hiHz - loHz) * span) + 1;
        const size_t M = goodFftSizeCmplx(std::max(bins, kMinPoints));
        response.resize(bins);
        wavelet.sampleAnalyticResponse(hScale, fScale, p, loHz, 1.0 / span, bins, response.data());
        env.assign(M, 0.0);
        for (size_t b = 0; b < bins; ++b) env[b] = response[b];
        // Starting the band at bin 0 rather than at loHz only turns the
        // phase; the magnitude is the same.
        pocketfft::detail::get_plan<Plan>(M)->exec(reinterpret_cast<pocketfft::detail::cmplx<double>*>(env.data()),
                                                   1.0, /*forward=*/false);

        // The response is real, so the envelope is symmetric about the
        // click: t >= 0 (q from 0 to M/2) is enough.
        const size_t half = M / 2;
        double peak = 0.0, outer = 0.0;
        for (size_t q = 0; q <= half; ++q) {
            const double a = std::abs(env[q]);
            peak = std::max(peak, a);
            if (q >= half / 2) outer = std::max(outer, a);
        }
        if (!(peak > 0.0)) return std::nullopt;
        const double threshold = level * peak;
        if (outer >= kOuterMargin * threshold && bins < kMaxBins) continue;

        // The last sample at or above the threshold, then the crossing
        // between it and the next one, interpolated in log magnitude (exact
        // for an exponential, close for a Gaussian's tail).
        size_t last = 0;
        for (size_t q = 0; q <= half; ++q)
            if (std::abs(env[q]) >= threshold) last = q;
        const double a = std::abs(env[last]), b = std::abs(env[last + 1]);
        const double frac = b > 0.0 && a > b ? std::clamp(std::log(a / threshold) / std::log(a / b), 0.0, 1.0) : 0.0;
        return ((double)last + frac) * span / (double)M;
    }
}

// Finds the scale (from `scales`, one entry per row) whose row in a
// row-major (rows x cols) magnitude grid -- e.g. the live CWT scalogram,
// built one computeHeatmapRow call per row -- contains the single highest
// magnitude anywhere in the grid. Used to seed a scale-fixed, frequency-
// only search (Morlet's 'O' search, see wav_main.cpp's runSearchParallel)
// from what the data actually shows, rather than from a scale dial that
// might still be sitting at a stale or default value with no relationship
// to this recording. Regression test: fixing search scale at whatever the live wavelet
// happened to be dialed to (often still the 1.0x default, e.g. right
// after loading a new file) let the search converge to a frequency at a
// scale with no real resonance anywhere near it -- a "best fit" that
// looked nothing like the recording's actual content. See
// BestScaleFromHeatmap.* and RunPeakAmplitudeSearch.*
// FixedAtTheHeatmapsOwnScaleFindsAFarBetterPeakThanAStaleDefaultScale in
// wavelet_test.cpp.
//
// Returns `fallback` if `mag`/`scales` is empty or every cell in `mag` is
// non-positive (no real signal to find a peak in yet, e.g. the heatmap
// hasn't finished its first build).
//
// `rowWeights`, if given (one per row; ignored unless it has `rows`
// entries), multiplies each row before comparing -- how wav_main.cpp ranks
// an amplitude-normalized scalogram (CwtNorm::Amplitude) in the L2 energy
// units the search itself scores in, by passing each row's
// cwtRowAmplitudeGain.
inline double bestScaleFromHeatmap(const std::vector<float>& mag, int rows, int cols,
                                    const std::vector<double>& scales, double fallback,
                                    const std::vector<double>& rowWeights = {}) {
    if (mag.empty() || rows <= 0 || cols <= 0 || scales.empty()) return fallback;
    const bool weighted = rowWeights.size() == (size_t)rows;
    auto value = [&](size_t i) {
        const size_t row = std::min(i / (size_t)cols, (size_t)rows - 1);
        return weighted ? (double)mag[i] * rowWeights[row] : (double)mag[i];
    };
    size_t bestIdx = 0;
    double bestValue = value(0);
    for (size_t i = 1; i < mag.size(); ++i) {
        const double v = value(i);
        if (v > bestValue) { bestValue = v; bestIdx = i; }
    }
    if (!(bestValue > 0.0)) return fallback;
    int bestRow = std::clamp((int)(bestIdx / (size_t)cols), 0, rows - 1);
    return scales[(size_t)bestRow];
}

// ─── CWT scale axis mapping (wav_main.cpp's scalogram Y-axis) ─────────────
// Maps a CWT "scale" (the dilation factor) to/from a screen/analysis-
// linear axis position, in one of two conventions ('L' toggles between
// them in the app):
//  - frequency-linear (logAxis=false): axis position is linear in
//    1/scale, which tracks effective frequency for any wavelet family
//    whose characteristic time width scales linearly with `scale` (true
//    for every registered MotherWavelet family). This is what makes a
//    linear frequency sweep trace a straight line across a scalogram
//    plotted this way, instead of the hyperbola a plain linear-in-scale
//    axis would bow it into.
//  - logarithmic (logAxis=true): axis position is linear in log(scale),
//    the traditional CWT scalogram convention, since scale typically
//    spans several orders of magnitude and a frequency-linear axis
//    compresses almost all of that into a sliver near the high-frequency
//    edge.
// scale -> axis position: 0 at scaleMin ... scaleAxisRange(...) at
// scaleMax, monotonic increasing either way.
inline double scaleToAxis(double scale, double scaleMin, bool logAxis) {
    return logAxis ? (std::log(scale) - std::log(scaleMin))
                    : (1.0 / scaleMin - 1.0 / scale);
}

// Inverse of scaleToAxis, clamped into [scaleMin, scaleMax] *before* the
// final log/reciprocal step in either mode -- a raw, unclamped axis
// position (e.g. straight off a zoomed/panned mouse position) would
// otherwise produce an astronomical or negative scale.
inline double axisToScale(double axisPos, double scaleMin, double scaleMax, bool logAxis) {
    double logMin = std::log(scaleMin);
    if (logAxis) {
        double lv = std::clamp(axisPos + logMin, logMin, std::log(scaleMax));
        return std::exp(lv);
    }
    double invAtMin = 1.0 / scaleMin, invAtMax = 1.0 / scaleMax;
    double inv = std::clamp(invAtMin - axisPos, invAtMax, invAtMin);
    return 1.0 / inv;
}

inline double scaleAxisRange(double scaleMin, double scaleMax, bool logAxis) {
    return logAxis ? (std::log(scaleMax) - std::log(scaleMin))
                    : (1.0 / scaleMin - 1.0 / scaleMax);
}

// ─── Generic search-space drill-down (used by the 'O' auto-search) ────────
// findTopKLocalMaxima and patternSearchRefine2D are deliberately generic --
// no wavelet-family/audio dependency at all -- so they can be unit-tested
// against plain synthetic landscapes (see wavelet_test.cpp) independently
// of the FFT convolution machinery that's the *usual* objective function
// wav_main.cpp's runSearchParallel points them at.

struct GridPeak { int hIdx, fIdx; double val; };

// Scans an nH x nF grid of values (row-major, the first index varying
// slowest) for local maxima -- a cell whose value is >= every orthogonal
// (up/down/left/right) neighbor -- and returns up to K of them, highest
// value first. A small/coarse grid often has fewer than K genuine local
// maxima, in which case this just returns fewer; callers should fall back
// to the single global grid max if it returns none at all (a perfectly flat
// or monotonic grid has no interior local max under a strict >= comparison).
inline std::vector<GridPeak> findTopKLocalMaxima(const std::vector<double>& values, int nH, int nF, int K) {
    std::vector<GridPeak> localMaxima;
    for (int hi = 0; hi < nH; ++hi) {
        for (int fi = 0; fi < nF; ++fi) {
            double v = values[(size_t)hi * nF + fi];
            bool isMax = true;
            if (hi > 0              && values[(size_t)(hi - 1) * nF + fi] > v) isMax = false;
            if (isMax && hi + 1 < nH && values[(size_t)(hi + 1) * nF + fi] > v) isMax = false;
            if (isMax && fi > 0              && values[(size_t)hi * nF + (fi - 1)] > v) isMax = false;
            if (isMax && fi + 1 < nF && values[(size_t)hi * nF + (fi + 1)] > v) isMax = false;
            if (isMax) localMaxima.push_back({hi, fi, v});
        }
    }
    std::sort(localMaxima.begin(), localMaxima.end(), [](const GridPeak& a, const GridPeak& b) { return a.val > b.val; });
    if ((int)localMaxima.size() > K) localMaxima.resize((size_t)K);
    return localMaxima;
}

// Derivative-free compass/pattern search maximizer, starting at (h0, f0):
// each iteration tries a multiplicative step in each direction on
// whichever axes are enabled (hasH/hasF -- a caller that only cares about
// one axis, e.g. Mexican Hat has no frequency parameter, or Morlet's 'O' search
// deliberately leaving scale alone since the CWT scalogram's own Y-axis
// already sweeps it -- just disables the other) and moves to whichever
// improves; if none do, the step shrinks (multiplicatively, toward 1x) and
// it tries again. Not literal gradient descent -- deliberately so: some
// objective functions this gets pointed at (e.g. a wavelet kernel whose
// sample count is a quantized function of its scale parameter) can have
// exactly-zero finite-difference derivatives between quantization steps,
// which would stall true gradient descent; a step larger than the
// quantization doesn't have that problem. `objective` is any
// (h, f) -> double callable. At least one of hasH/hasF should be true --
// with both false there are no candidates to try each iteration, so this
// just returns (h0, f0, val0) unchanged.
template <typename Objective>
inline void patternSearchRefine2D(Objective&& objective, double h0, double f0, double val0,
                                   double hLo, double hHi, double fLo, double fHi,
                                   double initialStep, int maxIters, double minStep,
                                   bool hasH, bool hasF,
                                   double& outH, double& outF, double& outVal) {
    double h = h0, f = f0, best = val0;
    double step = initialStep;
    for (int iter = 0; iter < maxIters && step > minStep; ++iter) {
        double ch[4], cf[4]; int nc = 0;
        if (hasH) {
            ch[nc] = std::clamp(h * step, hLo, hHi); cf[nc] = f; ++nc;
            ch[nc] = std::clamp(h / step, hLo, hHi); cf[nc] = f; ++nc;
        }
        if (hasF) {
            ch[nc] = h; cf[nc] = std::clamp(f * step, fLo, fHi); ++nc;
            ch[nc] = h; cf[nc] = std::clamp(f / step, fLo, fHi); ++nc;
        }
        bool improved = false;
        for (int i = 0; i < nc; ++i) {
            double v = objective(ch[i], cf[i]);
            if (v > best) { best = v; h = ch[i]; f = cf[i]; improved = true; }
        }
        if (!improved) step = 1.0 + (step - 1.0) * 0.5; // shrink toward 1x, try a finer step next
    }
    outH = h; outF = f; outVal = best;
}

// ─── Full 'O' search: coarse grid -> top-K local maxima -> pattern-search
// refine ──────────────────────────────────────────────────────────────────
// The whole search wav_main.cpp's 'O' key runs, factored out to be generic
// across mother-wavelet families (and unit-testable against a synthetic
// signal, see wavelet_test.cpp): `buildKernel(hScale, fScale)` is the only
// family-specific piece (an already energy-normalized kernel -- see
// wav_main.cpp's buildEnergyNormalizedKernel), everything else is pure
// wavelet.hpp machinery already used elsewhere -- convolveShared for the
// objective, findTopKLocalMaxima to pick distinct coarse-grid basins,
// patternSearchRefine2D to drill down each one. Runs the coarse grid in a
// TBB-parallel loop (each cell an independent full-recording FFT
// convolution) and the up-to-`topK` drill-downs in a second parallel loop --
// exactly the two-pass shape wav_main.cpp's runSearchParallel used inline
// before this was extracted.
struct SearchResult { double h, f, peak; };

// `hasH`, symmetric to `hasF`: when false, hLo is used as scale's one fixed
// value (candidates/refinement never move off it) rather than sweeping
// [hLo, hHi] -- for a caller that wants the search to leave scale alone
// entirely (e.g. Morlet's 'O' search, since the CWT scalogram's own Y-axis
// already sweeps every scale; see wav_main.cpp's runSearchParallel), pass
// hLo == hHi == whatever scale should stay fixed at.
template <typename KernelBuilder>
inline SearchResult runPeakAmplitudeSearch(const SharedSignalSpectrum& shared, KernelBuilder&& buildKernel,
                                            double hLo, double hHi, int coarseH, bool hasH,
                                            double fLo, double fHi, int coarseF, bool hasF,
                                            int topK, double patternInitialStep, int patternMaxIters,
                                            double patternMinStep, int maxParallel) {
    auto evalPeak = [&](double h, double f) -> double {
        std::vector<float> kernel = buildKernel(h, f);
        std::vector<float> c = convolveShared(shared, kernel);
        float peak = 0.0f;
        for (float x : c) peak = std::max(peak, std::fabs(x));
        return (double)peak;
    };

    auto buildLogGrid = [](double lo, double hi, int n) {
        std::vector<double> out;
        if (n <= 1) { out.push_back(lo); return out; }
        double logLo = std::log(lo), logHi = std::log(hi);
        for (int i = 0; i < n; ++i)
            out.push_back(std::exp(logLo + (logHi - logLo) * (double)i / (double)(n - 1)));
        return out;
    };

    int nH = hasH ? coarseH : 1;
    std::vector<double> hs = hasH ? buildLogGrid(hLo, hHi, coarseH) : std::vector<double>{hLo};
    int nF = hasF ? coarseF : 1;
    std::vector<double> fs = hasF ? buildLogGrid(fLo, fHi, coarseF) : std::vector<double>{1.0};
    std::vector<std::pair<double, double>> candidates;
    candidates.reserve(hs.size() * fs.size());
    for (double h : hs) for (double f : fs) candidates.emplace_back(h, f);

    std::vector<double> peaks(candidates.size());
    tbb::task_arena(maxParallel).execute([&] {
        tbb::parallel_for(0, (int)candidates.size(), [&](int i) {
            peaks[(size_t)i] = evalPeak(candidates[(size_t)i].first, candidates[(size_t)i].second);
        });
    });

    std::vector<GridPeak> starts = findTopKLocalMaxima(peaks, nH, nF, topK);
    if (starts.empty()) {
        // No interior local max (a perfectly flat or monotonic coarse grid)
        // -- fall back to the single global grid cell so the drill-down
        // always has at least one seed.
        size_t bi = 0;
        for (size_t i = 1; i < peaks.size(); ++i) if (peaks[i] > peaks[bi]) bi = i;
        starts.push_back({(int)(bi / (size_t)nF), (int)(bi % (size_t)nF), peaks[bi]});
    }

    int K = (int)starts.size();
    std::vector<double> refH((size_t)K), refF((size_t)K), refPeak((size_t)K);
    tbb::task_arena(std::min(K, maxParallel)).execute([&] {
        tbb::parallel_for(0, K, [&](int k) {
            size_t idx = (size_t)starts[(size_t)k].hIdx * (size_t)nF + (size_t)starts[(size_t)k].fIdx;
            patternSearchRefine2D(evalPeak, candidates[idx].first, candidates[idx].second, starts[(size_t)k].val,
                                   hLo, hHi, fLo, fHi, patternInitialStep, patternMaxIters, patternMinStep, hasH, hasF,
                                   refH[(size_t)k], refF[(size_t)k], refPeak[(size_t)k]);
        });
    });

    SearchResult best{1.0, 1.0, -1.0};
    for (int k = 0; k < K; ++k)
        if (refPeak[(size_t)k] > best.peak) best = {refH[(size_t)k], refF[(size_t)k], refPeak[(size_t)k]};
    return best;
}
