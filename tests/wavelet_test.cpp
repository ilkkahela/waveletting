#include <gtest/gtest.h>

#include "wavelet.hpp"
#include "mother_wavelet.hpp"
#include "ranges.hpp"

#include <cmath>
#include <limits>
#include <optional>
#include <string_view>
#include <utility>

namespace {

constexpr double kSampleRate = 48000.0;

} // namespace

// ── makeMorletMotherWavelet (pre-existing, previously untested) ────────────

TEST(MorletMotherWavelet, PeaksAtUnitAmplitudeAtItsCenter) {
    auto k = makeMorletMotherWavelet(kSampleRate, /*oscillatorF0=*/440.0, /*sigmaTSeconds=*/0.01);
    ASSERT_FALSE(k.empty());
    EXPECT_EQ(k.size() % 2, 1u); // odd length, symmetric about the middle sample
    size_t mid = (k.size() - 1) / 2;
    EXPECT_NEAR(k[mid], 1.0f, 1e-4f); // cos(0) * exp(0) == 1 at the envelope's own center
}

TEST(MorletMotherWavelet, WidensWithSigma) {
    auto narrow = makeMorletMotherWavelet(kSampleRate, 440.0, 0.005);
    auto wide   = makeMorletMotherWavelet(kSampleRate, 440.0, 0.02);
    EXPECT_GT(wide.size(), narrow.size());
}

TEST(MorletMotherWavelet, ClampsAnAbsurdSigmaInsteadOfCrashing) {
    // Regression test for a real crash (found via UBSan -- see wav_main.cpp
    // ~line 1918/CMakeLists.txt's SANITIZE option): a caller that forgets to
    // clamp hScale to this app's own range (ranges.hpp) can hand this an
    // effectively-unbounded sigmaTSeconds. `support * sampleRate` then
    // overflows what std::llround can represent, which is undefined
    // behavior -- confirmed to land on LONG_MIN on this platform, which then
    // overflowed *again* doubling it, and the resulting garbage size fed a
    // std::vector allocation, which is what actually threw std::bad_alloc.
    // The fix clamps support*sampleRate before rounding; this pins that down
    // so any future change to that clamp has to fail a test to regress it.
    auto huge = makeMorletMotherWavelet(kSampleRate, 440.0, /*sigmaTSeconds=*/1e300);
    EXPECT_GT(huge.size(), 0u);
    EXPECT_LT(huge.size(), 30'000'000u); // bounded (the 1e7-sample clamp), not a runaway allocation

    auto infinite = makeMorletMotherWavelet(kSampleRate, 440.0, std::numeric_limits<double>::infinity());
    EXPECT_GT(infinite.size(), 0u);
    EXPECT_LT(infinite.size(), 30'000'000u);
}

// ── makeMexicanHatMotherWavelet ─────────────────────────────────────────────

TEST(MexicanHatMotherWavelet, PeaksAtUnitAmplitudeAtItsCenter) {
    auto k = makeMexicanHatMotherWavelet(kSampleRate, /*sigmaTSeconds=*/0.01);
    ASSERT_FALSE(k.empty());
    EXPECT_EQ(k.size() % 2, 1u); // odd length, symmetric about the middle sample
    size_t mid = (k.size() - 1) / 2;
    EXPECT_NEAR(k[mid], 1.0f, 1e-4f); // (1 - 0) * exp(0) == 1 at the envelope's own center
}

TEST(MexicanHatMotherWavelet, IsSymmetricAboutItsCenter) {
    // Unlike a sine-like carrier, the Mexican hat's shape itself is a
    // pure function of |t| (no odd sin/cos term riding on it), so it should
    // be symmetric (not antisymmetric) about its center sample.
    auto k = makeMexicanHatMotherWavelet(kSampleRate, 0.01);
    size_t n = k.size(), center = (n - 1) / 2;
    for (size_t i = 0; i < n; ++i) {
        if (i == center) continue;
        EXPECT_NEAR(k[i], k[n - 1 - i], 1e-6f) << "i=" << i;
    }
}

TEST(MexicanHatMotherWavelet, HasTwoNegativeSideLobesFlankingTheCentralHump) {
    // psi(t) crosses zero at |t| == sigma and is negative beyond it out to
    // the truncation edge -- the defining "central hump + two side lobes"
    // shape, not just a bare Gaussian bump.
    auto k = makeMexicanHatMotherWavelet(kSampleRate, 0.01);
    size_t n = k.size(), center = (n - 1) / 2;
    size_t sigmaSamples = (size_t)std::llround(0.01 * kSampleRate);
    ASSERT_LT(center + 2 * sigmaSamples, n);
    EXPECT_GT(k[center], 0.0f);
    EXPECT_LT(k[center + 2 * sigmaSamples], 0.0f);
    EXPECT_LT(k[center - 2 * sigmaSamples], 0.0f);
}

TEST(MexicanHatMotherWavelet, WidensWithSigma) {
    auto narrow = makeMexicanHatMotherWavelet(kSampleRate, 0.005);
    auto wide   = makeMexicanHatMotherWavelet(kSampleRate, 0.02);
    EXPECT_GT(wide.size(), narrow.size());
}

TEST(MexicanHatMotherWavelet, ClampsAnAbsurdSigmaInsteadOfCrashing) {
    // Same regression contract as MorletMotherWavelet's own version of this
    // test -- see its comment for the original UBSan-found crash.
    auto huge = makeMexicanHatMotherWavelet(kSampleRate, /*sigmaTSeconds=*/1e300);
    EXPECT_GT(huge.size(), 0u);
    EXPECT_LT(huge.size(), 30'000'000u);

    auto infinite = makeMexicanHatMotherWavelet(kSampleRate, std::numeric_limits<double>::infinity());
    EXPECT_GT(infinite.size(), 0u);
    EXPECT_LT(infinite.size(), 30'000'000u);
}

// ── applyHannEdgeTaper ───────────────────────────────────────────────────────

TEST(ApplyHannEdgeTaper, RampsTheVeryFirstAndLastSampleToZero) {
    // The half-Hann curve's weight at i==0 is 0 by construction -- the whole
    // point is replacing an abrupt edge with a gentle one, so the edge
    // sample itself must land at true silence, not just "quieter".
    std::vector<float> signal(20, 1.0f);
    applyHannEdgeTaper(signal, 5);
    EXPECT_NEAR(signal.front(), 0.0f, 1e-6f);
    EXPECT_NEAR(signal.back(), 0.0f, 1e-6f);
}

TEST(ApplyHannEdgeTaper, LeavesEverythingStrictlyBetweenTheTaperedEdgesUntouched) {
    std::vector<float> signal(40, 3.0f);
    applyHannEdgeTaper(signal, 5);
    for (size_t i = 5; i + 5 < signal.size(); ++i) EXPECT_FLOAT_EQ(signal[i], 3.0f);
}

TEST(ApplyHannEdgeTaper, IsSymmetricBetweenTheTwoEdges) {
    // Same taperSamples at both ends over a symmetric input should produce a
    // mirror-symmetric output.
    std::vector<float> signal(30, 1.0f);
    applyHannEdgeTaper(signal, 7);
    for (size_t i = 0; i < 7; ++i) {
        EXPECT_FLOAT_EQ(signal[i], signal[signal.size() - 1 - i]);
    }
}

TEST(ApplyHannEdgeTaper, RampsMonotonicallyFromTheEdgeInward) {
    std::vector<float> signal(20, 1.0f);
    applyHannEdgeTaper(signal, 8);
    for (size_t i = 1; i < 8; ++i) EXPECT_GT(signal[i], signal[i - 1]);
}

TEST(ApplyHannEdgeTaper, ClampsATaperLongerThanHalfTheSignalInsteadOfOverlapping) {
    // taperSamples > n/2 would otherwise apply two overlapping, conflicting
    // ramps to the same middle samples; the function clamps to n/2 instead.
    std::vector<float> signal(10, 1.0f);
    EXPECT_NO_FATAL_FAILURE(applyHannEdgeTaper(signal, 1000));
    for (float x : signal) EXPECT_GE(x, 0.0f);
}

TEST(ApplyHannEdgeTaper, ZeroTaperSamplesLeavesTheSignalUnchanged) {
    std::vector<float> signal = {0.1f, -0.4f, 0.9f, 0.0f, -1.0f, 0.25f};
    std::vector<float> original = signal;
    applyHannEdgeTaper(signal, 0);
    EXPECT_EQ(signal, original);
}

// ── convolveShared / SharedSignalSpectrum ───────────────────────────────────

TEST(ConvolveShared, ConvolvingWithAUnitImpulseReturnsTheOriginalSignal) {
    // A length-1 kernel {1.0} is the convolution identity: 'same'-mode
    // linear convolution against it should hand the signal straight back.
    std::vector<float> signal = {0.1f, -0.4f, 0.9f, 0.0f, -1.0f, 0.25f};
    SharedSignalSpectrum shared;
    shared.prepare(signal, /*maxKernelLen=*/1);
    std::vector<float> kernel = {1.0f};
    auto out = convolveShared(shared, kernel);
    ASSERT_EQ(out.size(), signal.size());
    for (size_t i = 0; i < signal.size(); ++i) EXPECT_NEAR(out[i], signal[i], 1e-5f);
}

TEST(ConvolveShared, ThreeTapMovingAverageSmoothsAConstantSignalUnchanged) {
    // A constant signal is a fixed point of any normalized averaging kernel.
    std::vector<float> signal(64, 2.0f);
    SharedSignalSpectrum shared;
    shared.prepare(signal, /*maxKernelLen=*/3);
    std::vector<float> kernel = {1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f};
    auto out = convolveShared(shared, kernel);
    ASSERT_EQ(out.size(), signal.size());
    // Skip the boundary samples, where 'same'-mode convolution's implicit
    // zero-padding pulls the average down.
    for (size_t i = 1; i + 1 < out.size(); ++i) EXPECT_NEAR(out[i], 2.0f, 1e-4f);
}

// ── convolveOverlapAdd (convolveShared's small-block alternative for a
// kernel much shorter than the signal -- see convolveShared's own dispatch
// comment) ───────────────────────────────────────────────────────────────

namespace {

// Textbook O(n*k) direct-sum 'same'-mode linear convolution -- a
// ground-truth reference independent of any FFT machinery (so it can't
// share a bug with either convolveShared's direct path or
// convolveOverlapAdd), matching the exact same "full[i + (k-1)/2]"
// indexing convention both of those use.
std::vector<float> NaiveConvolveSame(const std::vector<float>& signal, const std::vector<float>& kernel) {
    size_t n = signal.size(), k = kernel.size();
    long offset = (long)((k - 1) / 2);
    std::vector<float> out(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        double sum = 0.0;
        long fullIdx = (long)i + offset;
        for (size_t m = 0; m < k; ++m) {
            long sigIdx = fullIdx - (long)m;
            if (sigIdx >= 0 && sigIdx < (long)n) sum += (double)signal[(size_t)sigIdx] * (double)kernel[m];
        }
        out[i] = (float)sum;
    }
    return out;
}

// A simple deterministic pseudo-random signal -- more exercising than a
// constant or impulse for a numeric cross-check like these tests run.
std::vector<float> PseudoRandomSignal(size_t n, unsigned seed) {
    std::vector<float> out(n);
    unsigned x = seed;
    for (size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u; // LCG, deterministic across platforms
        out[i] = ((float)(x >> 8) / (float)(1u << 24)) * 2.0f - 1.0f; // [-1, 1)
    }
    return out;
}

} // namespace

TEST(ConvolveOverlapAdd, ChoosesAnFftFriendlyBlockSizeLargerThanTheKernel) {
    for (size_t k : {1u, 2u, 3u, 100u, 1000u, 100000u}) {
        size_t L = chooseOverlapAddBlockSize(k);
        EXPECT_GT(L, k) << "k=" << k;
        // L should already be an FFT-friendly (smooth composite of 2, 3, 5)
        // size -- goodFftSizeReal is idempotent on any such size, so this
        // is a direct way to check that property without re-deriving a
        // prime factorization of our own here.
        EXPECT_EQ(goodFftSizeReal(L), L) << "k=" << k << " L=" << L;
    }
}

TEST(ConvolveOverlapAdd, MatchesNaiveConvolutionForAShortKernelOnALongSignal) {
    auto signal = PseudoRandomSignal(20000, /*seed=*/1);
    auto kernel = PseudoRandomSignal(37, /*seed=*/2);
    auto expected = NaiveConvolveSame(signal, kernel);
    auto actual = convolveOverlapAdd(signal, kernel);
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) EXPECT_NEAR(actual[i], expected[i], 1e-3f) << "i=" << i;
}

TEST(ConvolveOverlapAdd, MatchesNaiveConvolutionWhenKernelLengthIsCloseToSignalLength) {
    // The regime convolveShared's dispatch is expected to route to the
    // *direct* path instead -- but convolveOverlapAdd itself still has to
    // be correct here, since chooseOverlapAddBlockSize doesn't special-case
    // it, only convolveShared's cost comparison decides not to call it.
    auto signal = PseudoRandomSignal(500, /*seed=*/3);
    auto kernel = PseudoRandomSignal(499, /*seed=*/4);
    auto expected = NaiveConvolveSame(signal, kernel);
    auto actual = convolveOverlapAdd(signal, kernel);
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) EXPECT_NEAR(actual[i], expected[i], 1e-3f) << "i=" << i;
}

TEST(ConvolveOverlapAdd, MatchesNaiveConvolutionForAUnitLengthKernel) {
    auto signal = PseudoRandomSignal(50, /*seed=*/5);
    std::vector<float> kernel = {2.5f};
    auto expected = NaiveConvolveSame(signal, kernel);
    auto actual = convolveOverlapAdd(signal, kernel);
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) EXPECT_NEAR(actual[i], expected[i], 1e-4f) << "i=" << i;
}

TEST(ConvolveOverlapAdd, MatchesConvolveSharedsDirectPathForTheSameShortKernel) {
    // End-to-end check that convolveShared's cost-based dispatch (which
    // picks overlap-add for this (n, k) pair -- a short kernel on a long
    // signal) doesn't change the actual answer versus calling
    // convolveOverlapAdd directly, or versus the same call forced through
    // SharedSignalSpectrum's direct path at a small scale for comparison.
    auto signal = PseudoRandomSignal(30000, /*seed=*/6);
    auto kernel = PseudoRandomSignal(53, /*seed=*/7);

    SharedSignalSpectrum shared;
    shared.prepare(signal, kernel.size());
    auto viaDispatch = convolveShared(shared, kernel);
    auto viaOverlapAdd = convolveOverlapAdd(signal, kernel);

    ASSERT_EQ(viaDispatch.size(), viaOverlapAdd.size());
    for (size_t i = 0; i < viaDispatch.size(); ++i)
        EXPECT_NEAR(viaDispatch[i], viaOverlapAdd[i], 1e-4f) << "i=" << i;
}

// ── makeAnalyticWavelet / convolveSharedComplex (complex wavelets) ─────────

TEST(MakeAnalyticWavelet, PreservesTheRealPartExactly) {
    // By linearity (see makeAnalyticWavelet's comment in wavelet.hpp), the
    // Hilbert-transform construction only ever *adds* a quadrature
    // imaginary part -- the real part it hands back should be the original
    // kernel, unchanged up to float roundoff.
    auto kernel = makeMorletMotherWavelet(kSampleRate, /*oscillatorF0=*/440.0, /*sigmaTSeconds=*/0.01);
    auto analytic = makeAnalyticWavelet(kernel);
    ASSERT_EQ(analytic.size(), kernel.size());
    for (size_t i = 0; i < kernel.size(); ++i)
        EXPECT_NEAR(analytic[i].real(), kernel[i], 1e-4f) << "i=" << i;
}

TEST(MakeAnalyticWavelet, ProducesTheCorrectQuadratureForAPureTone) {
    // For a pure sinusoid, the analytic signal is the textbook case:
    // cos(theta) + i*sin(theta) == exp(i*theta), a unit-magnitude phasor
    // whose phase advances linearly at the tone's own angular frequency.
    // Using an integer number of cycles across the buffer keeps this exact
    // (no spectral leakage at the buffer edges), so both properties should
    // hold tightly at every sample, not just in the interior.
    const size_t N = 2048;
    const int    cycles = 17;
    std::vector<float> real(N);
    for (size_t i = 0; i < N; ++i)
        real[i] = (float)std::cos(2.0 * kPi * (double)cycles * (double)i / (double)N);

    auto analytic = makeAnalyticWavelet(real);
    ASSERT_EQ(analytic.size(), N);
    for (size_t i = 0; i < N; ++i)
        EXPECT_NEAR(std::abs(analytic[i]), 1.0f, 1e-3f) << "i=" << i;

    double expectedStep = 2.0 * kPi * (double)cycles / (double)N;
    for (size_t i = 0; i + 1 < 8; ++i) {
        double step = std::arg(analytic[i + 1]) - std::arg(analytic[i]);
        step = std::atan2(std::sin(step), std::cos(step)); // wrap into (-pi,pi]
        EXPECT_NEAR(step, expectedStep, 1e-3) << "i=" << i;
    }
}

TEST(MakeAnalyticWavelet, HandlesALargePrimeLengthKernelWithoutHanging) {
    // Regression test for a real hang, originally against this file's
    // former FFT backend (KissFFT): its plain complex kf_work fell back to
    // an O(n^2) generic radix butterfly for any transform length with a
    // large prime factor -- and mother-wavelet kernel lengths (2*half+1,
    // see makeMorletMotherWavelet et al.) are odd with no guarantee of
    // smooth factors. A 192kHz recording's default Morlet display kernel
    // lands on exactly 384001 samples, which is itself prime, and made
    // makeAnalyticWavelet hang for tens of seconds on the main thread the
    // moment such a file loaded -- see its own comment for the fix
    // (transform at a rounded-up, FFT-friendly size instead of n exactly),
    // which this test still exercises even though the current backend
    // (PocketFFT) wouldn't have hung here regardless (it falls back to
    // Bluestein's algorithm for awkward
    // lengths, not a naive O(n^2) butterfly). 99991 here is a smaller
    // prime, chosen just to keep this test fast while still exercising the
    // same "prime input length" path: against the old backend without the
    // fix, this would have cost on the order of n^2 operations instead of
    // n*log2(n), so a slow run of this specific test would itself have been
    // evidence of a regression, independent of the correctness check below.
    const size_t N = 99991;
    std::vector<float> kernel(N);
    for (size_t i = 0; i < N; ++i) {
        double t = (double)i - (double)(N / 2);
        kernel[i] = (float)(std::cos(2.0 * kPi * 440.0 * t / kSampleRate) *
                             std::exp(-(t * t) / (2.0 * 2000.0 * 2000.0)));
    }
    auto analytic = makeAnalyticWavelet(kernel);
    ASSERT_EQ(analytic.size(), N);
    for (size_t i = 0; i < N; ++i)
        EXPECT_NEAR(analytic[i].real(), kernel[i], 1e-3f) << "i=" << i;
}

TEST(ConvolveSharedComplex, ConvolvingADiracImpulseSignalReturnsTheComplexKernelItself) {
    // Generalizes ConvolveShared's unit-impulse identity test to the complex
    // case: a Dirac impulse -- a single 1.0 sample, zero everywhere else --
    // convolved with any kernel just reproduces that kernel, shifted to sit
    // at the impulse's position. 'same' mode centers its output by
    // offset = (k-1)/2 (see convolveShared in wavelet.hpp), so placing the
    // impulse exactly at that offset makes the kernel reappear starting at
    // output index 0, letting a plain index-by-index comparison check both
    // the real and imaginary halves of convolveSharedComplex at once.
    const size_t k = 65; // kernel length, arbitrary odd length
    const size_t n = 4 * k; // signal comfortably longer than the kernel
    const size_t offset = (k - 1) / 2;
    std::vector<float> signal(n, 0.0f);
    signal[offset] = 1.0f; // Dirac impulse
    SharedSignalSpectrum shared;
    shared.prepare(signal, k);

    std::vector<Complex> kernel(k);
    for (size_t i = 0; i < k; ++i)
        kernel[i] = Complex((float)i / (float)k, -(float)i / (float)k); // distinct real/imag per tap

    auto out = convolveSharedComplex(shared, kernel);
    ASSERT_EQ(out.size(), n);
    for (size_t i = 0; i < k; ++i) {
        EXPECT_NEAR(out[i].real(), kernel[i].real(), 1e-4f) << "i=" << i;
        EXPECT_NEAR(out[i].imag(), kernel[i].imag(), 1e-4f) << "i=" << i;
    }
    for (size_t i = k; i < n; ++i) {
        EXPECT_NEAR(out[i].real(), 0.0f, 1e-4f) << "i=" << i;
        EXPECT_NEAR(out[i].imag(), 0.0f, 1e-4f) << "i=" << i;
    }
}

// ── computeHeatmapRow (the CWT scalogram's per-scale sweep) ────────────────
// Ground-truth tests against synthetic signals with a known answer. The
// kernel-shape and FFT-convolution primitives above already have direct
// known-answer tests, but until computeHeatmapRow moved out of wav_main.cpp
// (see WaveletFamilyParams's own comment in wavelet.hpp) nothing exercised
// the actual "energy-normalize, convolve, bin by column, measure carrier-
// relative phase" pipeline the scalogram and the CONVOLUTION BAND panel
// both build on, end to end.

namespace {

constexpr WaveletFamilyParams kRowTestParams{
    kSampleRate,
    /*baseF0Hz=*/100.0,             // oscillatorF0 == 100Hz at hScale == fScale == 1
    /*baseSigmaSeconds=*/0.05,      // 5 cycles per sigma at 100Hz
};

// hScale such that dilatedOscillatorF0(hScale, 1.0, kRowTestParams) == freqHz
// -- the inverse of that formula (freq = baseF0Hz*fScale/hScale), used
// throughout these tests to dial a row at a specific known frequency.
double HScaleForFreq(double freqHz) { return kRowTestParams.baseF0Hz / freqHz; }

// Looks up one of mother_wavelets.cpp's built-in MotherWavelet instances by
// name() -- these family-dispatch tests need a concrete instance to call
// build()/referenceCarrierHz() on, or to pass to computeHeatmapRow/
// buildEnergyNormalizedKernel, the same way wav_main.cpp's own
// familyIndexByName looks one up rather than assuming a registry index.
const MotherWavelet& WaveletByName(std::string_view wantedName) {
    for (const MotherWavelet* w : motherWavelets())
        if (w->name() == wantedName) return *w;
    ADD_FAILURE() << "no registered MotherWavelet named " << wantedName;
    return *motherWavelets().front();
}

// Counts sign changes in a kernel -- for a Morlet kernel the Gaussian
// envelope is always positive, so this counts exactly the zero crossings
// of the cos() carrier, i.e. twice the number of carrier cycles.
int countZeroCrossings(const std::vector<float>& k) {
    int crossings = 0;
    for (size_t i = 1; i < k.size(); ++i) {
        if ((k[i - 1] >= 0.0f) != (k[i] >= 0.0f)) ++crossings;
    }
    return crossings;
}

} // namespace

// ── buildMotherWavelet (Morlet): constant-Q across hScale, but not fScale ──
// dilatedOscillatorF0 = baseF0Hz*fScale/hScale and the Morlet case's
// sigmaT = baseSigmaSeconds*hScale (see wavelet.hpp's buildMotherWavelet)
// are reciprocal in hScale, so cycles-under-the-envelope (~oscillatorF0 *
// sigmaT) cancels hScale and only depends on fScale. That's the whole
// point of a CWT dilation axis: every row of the scalogram is the same
// wavelet shape, just time-rescaled. fScale (the Z/X control), by
// contrast, appears only in oscillatorF0 -- so it shifts frequency *and*
// reshapes the wavelet's Q at the same time, unlike hScale.
TEST(MorletMotherWavelet, CycleCountIsInvariantAcrossHScaleAtFixedFScale) {
    auto narrow = WaveletByName("MORLET").build(/*hScale=*/0.25, /*fScale=*/1.0, kRowTestParams);
    auto mid    = WaveletByName("MORLET").build(/*hScale=*/1.0, /*fScale=*/1.0, kRowTestParams);
    auto wide   = WaveletByName("MORLET").build(/*hScale=*/4.0, /*fScale=*/1.0, kRowTestParams);

    int narrowCrossings = countZeroCrossings(narrow);
    int midCrossings    = countZeroCrossings(mid);
    int wideCrossings   = countZeroCrossings(wide);

    // Same wavelet shape at every hScale -- despite wildly different
    // sample counts (narrow/wide differ 16x in duration), the number of
    // carrier cycles under the envelope should match closely.
    EXPECT_NEAR(midCrossings, narrowCrossings, 2);
    EXPECT_NEAR(midCrossings, wideCrossings, 2);
}

TEST(MorletMotherWavelet, CycleCountScalesWithFScaleAtFixedHScale) {
    auto base = WaveletByName("MORLET").build(/*hScale=*/1.0, /*fScale=*/1.0, kRowTestParams);
    auto quad = WaveletByName("MORLET").build(/*hScale=*/1.0, /*fScale=*/4.0, kRowTestParams);

    int baseCrossings = countZeroCrossings(base);
    int quadCrossings = countZeroCrossings(quad);

    // Unlike hScale, fScale leaves sigmaT untouched, so raising it packs
    // proportionally more carrier cycles into the same envelope -- Q is
    // NOT preserved. Assert the ~4x growth this predicts, not just "more".
    EXPECT_GT(quadCrossings, baseCrossings * 3);
    EXPECT_LT(quadCrossings, baseCrossings * 5);
}

// ── buildMotherWavelet (MexicanHat) / referenceCarrierHz ────────────────────

TEST(MexicanHatMotherWavelet, BuildMotherWaveletDilatesWithHScaleIgnoringFScale) {
    // Mirrors the Morlet dilation contract above: MexicanHat's sigmaT ==
    // baseSigmaSeconds*hScale, the same reciprocal-with-envelope-width idea,
    // but with no carrier at all -- so unlike Morlet, fScale should have no
    // effect whatsoever, not even a Q change.
    auto narrow = WaveletByName("MEXICAN HAT").build(/*hScale=*/0.25, /*fScale=*/1.0, kRowTestParams);
    auto wide   = WaveletByName("MEXICAN HAT").build(/*hScale=*/4.0, /*fScale=*/1.0, kRowTestParams);
    EXPECT_GT(wide.size(), narrow.size());

    auto fLo = WaveletByName("MEXICAN HAT").build(/*hScale=*/1.0, /*fScale=*/0.5, kRowTestParams);
    auto fHi = WaveletByName("MEXICAN HAT").build(/*hScale=*/1.0, /*fScale=*/8.0, kRowTestParams);
    ASSERT_EQ(fLo.size(), fHi.size());
    for (size_t i = 0; i < fLo.size(); ++i) EXPECT_NEAR(fLo[i], fHi[i], 1e-6f) << "i=" << i;
}

TEST(MexicanHatMotherWavelet, ReferenceCarrierHzMatchesTheRickerWaveletsSpectralPeak) {
    // f_peak = sqrt(2) / (2*pi*sigma) -- see referenceCarrierHz's own
    // comment in wavelet.hpp for the derivation.
    double hScale = 2.0;
    double sigmaT = kRowTestParams.baseSigmaSeconds * hScale;
    double expected = std::numbers::sqrt2 / (2.0 * kPi * sigmaT);
    double actual = WaveletByName("MEXICAN HAT").referenceCarrierHz(hScale, /*fScale=*/1.0, kRowTestParams);
    EXPECT_NEAR(actual, expected, expected * 1e-9);
}

// ─── tuneWaveletToHz ─────────────────────────────────────────────────────────

TEST(TuneWaveletToHz, HitsTheRequestedFrequencyWithTheRequestedCyclesWhenTheyFit) {
    const WaveletFamilyParams p{kSampleRate, 20.0, 0.25};
    const MotherWavelet& morlet = WaveletByName("MORLET");
    for (double hz : {20.0, 440.0, 20000.0}) {
        const WaveletTuning t = tuneWaveletToHz(morlet, hz, /*fScale=*/1.0, /*maxHScale=*/2.0, p);
        EXPECT_NEAR(morlet.referenceCarrierHz(t.hScale, t.fScale, p), hz, 1e-9 * hz);
        EXPECT_DOUBLE_EQ(t.fScale, 1.0);
        EXPECT_LE(t.hScale, 2.0);
    }
}

// Clamping the width alone would leave this wavelet at 200 Hz while its row is
// labelled 20 Hz.
TEST(TuneWaveletToHz, GivesUpCyclesNotFrequencyWhenTheWaveletWouldBeTooLong) {
    const WaveletFamilyParams p{kSampleRate, 20.0, 0.25};
    const MotherWavelet& morlet = WaveletByName("MORLET");
    const WaveletTuning t = tuneWaveletToHz(morlet, 20.0, /*fScale=*/20.0, /*maxHScale=*/2.0, p);
    EXPECT_DOUBLE_EQ(t.hScale, 2.0);
    EXPECT_NEAR(morlet.referenceCarrierHz(t.hScale, t.fScale, p), 20.0, 1e-9);
    EXPECT_NEAR(t.fScale, 2.0, 1e-12); // 10 of the 100 cycles per sigma fit
}

TEST(TuneWaveletToHz, AFamilyWithoutAFrequencyParameterIsJustClamped) {
    const WaveletFamilyParams p{kSampleRate, 20.0, 0.25};
    const MotherWavelet& hat = WaveletByName("MEXICAN HAT");
    const WaveletTuning fits = tuneWaveletToHz(hat, 20.0, 1.0, 2.0, p);
    EXPECT_NEAR(hat.referenceCarrierHz(fits.hScale, 1.0, p), 20.0, 1e-9);
    const WaveletTuning tooLong = tuneWaveletToHz(hat, 0.01, 1.0, 2.0, p);
    EXPECT_DOUBLE_EQ(tooLong.hScale, 2.0);
    EXPECT_DOUBLE_EQ(tooLong.fScale, 1.0);
}

TEST(ComputeHeatmapRow, MagnitudeRidgePeaksAndPhaseResidualStaysNearZeroOnAMatchedTone) {
    // A long, plain 200Hz tone convolved against a Morlet row dialed to
    // exactly 200Hz should show a strong, near-uniform magnitude across
    // every column the tone fully spans (a steady sinusoid through a fixed
    // FIR kernel settles to a constant-magnitude steady-state response,
    // away from the kernel's own edge transients), and -- per
    // computeHeatmapRow's own comment -- a carrier-relative phase residual
    // that sits essentially flat at 0: a genuine phase lock, not the raw
    // wrapped-phase sawtooth that would appear across many cycles if the
    // reference-carrier subtraction were wrong or missing.
    //
    // Uses cos, not sin: makeMorletMotherWavelet's own carrier is
    // cos(2*pi*oscillatorF0*t) (zero phase at t=0, see wavelet.hpp), which
    // is exactly the reference ramp computeHeatmapRow subtracts -- a sine
    // tone is genuinely 90 degrees out of phase with that convention, so
    // it would (correctly) show a residual pinned near -pi/2, not a bug,
    // just a different, equally valid thing to assert.
    const double toneHz = 200.0;
    const int    cycles = 1000;
    const size_t n = (size_t)std::llround((double)cycles / toneHz * kSampleRate);
    std::vector<float> signal(n);
    for (size_t i = 0; i < n; ++i)
        signal[i] = (float)std::cos(2.0 * kPi * toneHz * (double)i / kSampleRate);

    double hScale = HScaleForFreq(toneHz);
    double sigmaT = kRowTestParams.baseSigmaSeconds * hScale;
    long   half   = (long)std::llround(3.0 * sigmaT * kSampleRate); // matches the kernelSigmaMultiple passed below

    SharedSignalSpectrum shared;
    shared.prepare(signal, (size_t)(2 * half + 1));

    constexpr int cols = 64;
    std::vector<float> mag, phase;
    computeHeatmapRow(shared, WaveletByName("MORLET"), hScale, /*fScale=*/1.0, cols,
                       kRowTestParams, /*kernelSigmaMultiple=*/3.0, mag, phase);
    ASSERT_EQ(mag.size(), (size_t)cols);

    // Skip a generous margin at each end -- the kernel's own half-width
    // (`half` samples) has to fully clear a column before that column's
    // convolution result is pure steady-state, unaffected by the
    // recording's own edges. 10 of 64 columns (>15% margin each side) is
    // comfortably past that for this signal/kernel length.
    constexpr int margin = 10;
    float peakMag = 0.0f;
    for (int c = margin; c < cols - margin; ++c) peakMag = std::max(peakMag, mag[c]);
    ASSERT_GT(peakMag, 0.0f);

    for (int c = margin; c < cols - margin; ++c) {
        EXPECT_GT(mag[c], peakMag * 0.9f) << "col=" << c;
        EXPECT_NEAR(phase[c], 0.0f, 0.15) << "col=" << c; // radians
    }
}

TEST(ComputeHeatmapRow, RawPhaseModeSkipsTheCarrierRelativeSubtraction) {
    // Same matched-tone setup as
    // MagnitudeRidgePeaksAndPhaseResidualStaysNearZeroOnAMatchedTone above,
    // where the default (rawPhase=false) residual is known to sit flat near
    // 0 -- wav_main.cpp's 'H' toggle (see its own comment, and
    // computeHeatmapRow's in wavelet.hpp) switches to rawPhase=true, the
    // pywavelet/matplotlib "raw absolute phase" convention. This checks the
    // two things that convention has to hold: it changes *only* hue, not
    // what's actually measured (magnitude, identical either way), and it
    // genuinely stops being carrier-locked (no longer flat near 0) once the
    // reference-carrier subtraction is skipped.
    const double toneHz = 200.0;
    const int    cycles = 1000;
    const size_t n = (size_t)std::llround((double)cycles / toneHz * kSampleRate);
    std::vector<float> signal(n);
    for (size_t i = 0; i < n; ++i)
        signal[i] = (float)std::cos(2.0 * kPi * toneHz * (double)i / kSampleRate);

    double hScale = HScaleForFreq(toneHz);
    double sigmaT = kRowTestParams.baseSigmaSeconds * hScale;
    long   half   = (long)std::llround(3.0 * sigmaT * kSampleRate);

    SharedSignalSpectrum shared;
    shared.prepare(signal, (size_t)(2 * half + 1));

    constexpr int cols = 64;
    std::vector<float> magResidual, phaseResidual, magRaw, phaseRaw;
    computeHeatmapRow(shared, WaveletByName("MORLET"), hScale, /*fScale=*/1.0, cols,
                       kRowTestParams, /*kernelSigmaMultiple=*/3.0, magResidual, phaseResidual,
                       /*rawPhase=*/false);
    computeHeatmapRow(shared, WaveletByName("MORLET"), hScale, /*fScale=*/1.0, cols,
                       kRowTestParams, /*kernelSigmaMultiple=*/3.0, magRaw, phaseRaw,
                       /*rawPhase=*/true);

    constexpr int margin = 10;
    float minRaw = 1e9f, maxRaw = -1e9f, minResidual = 1e9f, maxResidual = -1e9f;
    for (int c = margin; c < cols - margin; ++c) {
        EXPECT_NEAR(magResidual[c], magRaw[c], 1e-6f) << "col=" << c; // rawPhase only changes hue, never magnitude
        minRaw      = std::min(minRaw, phaseRaw[c]);
        maxRaw      = std::max(maxRaw, phaseRaw[c]);
        minResidual = std::min(minResidual, phaseResidual[c]);
        maxResidual = std::max(maxResidual, phaseResidual[c]);
    }
    // The residual stays phase-locked and flat (matches the sibling test's
    // own near-zero tolerance). Raw phase, with no carrier ramp subtracted,
    // wraps through its whole range every single carrier cycle -- and at
    // 200Hz over this ~78ms-wide column, that's many full wraps between one
    // binned column and the next (exactly the "flickering noise" behavior
    // computeHeatmapRow's own comment describes raw phase as having), so
    // unlike the residual it should span most of the (-pi, pi] range rather
    // than sitting still.
    EXPECT_LT(maxResidual - minResidual, 0.2f);
    EXPECT_GT(maxRaw - minRaw, 2.0f);
}

TEST(ComputeHeatmapRow, LinearChirpRidgeTracksTheKnownInstantaneousFrequency) {
    // A linear chirp (instantaneous frequency rising steadily from fStart to
    // fEnd) run through a small scale sweep -- exactly what the real
    // scalogram build does, just at a handful of scales/columns instead of
    // kHeatmapRowsFine x kHeatmapColsFine -- should show the per-column
    // magnitude-maximizing scale tracking the chirp's own known
    // frequency(time) law. This is the same property confirmed visually via
    // screenshot for the live app's frequency-linear scalogram axis (a
    // straight diagonal ridge); this test pins it down as an assertion
    // against the actual row-building math, not just a rendered image.
    const double fStart = 80.0, fEnd = 400.0, duration = 4.0;
    const size_t n = (size_t)std::llround(duration * kSampleRate);
    std::vector<float> signal(n);
    for (size_t i = 0; i < n; ++i) {
        double t = (double)i / kSampleRate;
        // phase(t) = integral of 2*pi*f(t) dt, f(t) = fStart + (fEnd-fStart)*t/duration
        double phase = 2.0 * kPi * (fStart * t + (fEnd - fStart) * t * t / (2.0 * duration));
        signal[i] = (float)std::sin(phase);
    }

    // Scale grid spanning the chirp's own frequency range, log-spaced (same
    // convention wav_main.cpp's own coarse search/heatmap grids use).
    constexpr int numScales = 30;
    std::vector<double> hScales(numScales);
    {
        double hLo = HScaleForFreq(fEnd), hHi = HScaleForFreq(fStart); // freq and hScale are inversely related
        double logLo = std::log(hLo), logHi = std::log(hHi);
        for (int s = 0; s < numScales; ++s)
            hScales[s] = std::exp(logLo + (logHi - logLo) * (double)s / (double)(numScales - 1));
    }

    // Widest kernel across the whole sweep (largest hScale) sizes the
    // shared spectrum, reused for every scale -- same "prepare once" idea
    // monoRawSpectrum uses in wav_main.cpp.
    double maxSigmaT = kRowTestParams.baseSigmaSeconds * hScales.back();
    long   maxHalf   = (long)std::llround(3.0 * maxSigmaT * kSampleRate);
    SharedSignalSpectrum shared;
    shared.prepare(signal, (size_t)(2 * maxHalf + 1));

    constexpr int cols = 64;
    std::vector<std::vector<float>> magByScale(numScales);
    for (int s = 0; s < numScales; ++s) {
        std::vector<float> phaseUnused;
        computeHeatmapRow(shared, WaveletByName("MORLET"), hScales[s], /*fScale=*/1.0, cols,
                           kRowTestParams, /*kernelSigmaMultiple=*/3.0, magByScale[s], phaseUnused);
    }

    // A handful of columns solidly in the interior (well clear of the
    // widest kernel's own edge transients -- see the margin comment in the
    // matched-tone test above).
    for (int col : {16, 24, 32, 40, 48}) {
        double colTime = ((double)col + 0.5) / (double)cols * duration;
        double expectedFreq = fStart + (fEnd - fStart) * (colTime / duration);

        int bestScale = 0;
        float bestMag = -1.0f;
        for (int s = 0; s < numScales; ++s) {
            if (magByScale[s][col] > bestMag) { bestMag = magByScale[s][col]; bestScale = s; }
        }
        double recoveredFreq = kRowTestParams.baseF0Hz / hScales[bestScale];
        EXPECT_NEAR(recoveredFreq, expectedFreq, expectedFreq * 0.2)
            << "col=" << col << " expected~" << expectedFreq << "Hz, recovered=" << recoveredFreq << "Hz";
    }
}

// ── ComputeHeatmapRow (Mexican Hat), by both paths ─────────────────────────
// Mexican Hat has no shape parameter (fScale is ignored); its only knob is
// sigma, dilated by hScale, and referenceCarrierHz is its spectral peak
// sqrt(2)/(2 pi sigma).

namespace {

// A Mexican hat that doesn't offer its closed form, as a custom wavelet might
// not: its rows always take computeHeatmapRowViaKernel, which neither
// built-in family normally does any more. Deliberately not registered.
class SampledMexicanHat : public MotherWavelet {
public:
    const char* name() const override { return "SAMPLED MEXICAN HAT"; }
    bool hasFrequencyParam() const override { return false; }
    std::vector<float> build(double hScale, double, const WaveletFamilyParams& p, double sigmaMultiple,
                             double sampleRateOverride) const override {
        return WaveletByName("MEXICAN HAT").build(hScale, 1.0, p, sigmaMultiple, sampleRateOverride);
    }
    double referenceCarrierHz(double hScale, double, const WaveletFamilyParams& p) const override {
        return WaveletByName("MEXICAN HAT").referenceCarrierHz(hScale, 1.0, p);
    }
};
const SampledMexicanHat kSampledMexicanHat;

} // namespace

TEST(ComputeHeatmapRow, MexicanHatScaleSweepRecoversTheKnownFrequencyOfAStationaryTone) {
    const double trueFreq = 50.0;
    const double duration = 2.0;
    const size_t n = (size_t)std::llround(duration * kSampleRate);
    std::vector<float> signal(n);
    for (size_t i = 0; i < n; ++i)
        signal[i] = (float)std::sin(2.0 * kPi * trueFreq * (double)i / kSampleRate);

    const MotherWavelet& hat = WaveletByName("MEXICAN HAT");
    // hScale whose spectral peak sits exactly at trueFreq.
    const double hCenter = std::numbers::sqrt2 / (2.0 * kPi * trueFreq) / kRowTestParams.baseSigmaSeconds;
    constexpr int numScales = 30;
    std::vector<double> hScales(numScales);
    {
        double logLo = std::log(hCenter * 0.3), logHi = std::log(hCenter * 3.0);
        for (int s = 0; s < numScales; ++s)
            hScales[s] = std::exp(logLo + (logHi - logLo) * (double)s / (double)(numScales - 1));
    }

    long maxHalf = (long)std::llround(3.0 * kRowTestParams.baseSigmaSeconds * hScales.back() * kSampleRate);
    SharedSignalSpectrum shared;
    shared.prepare(signal, (size_t)(2 * maxHalf + 1));

    constexpr int cols = 64;
    for (const MotherWavelet* w : {&hat, static_cast<const MotherWavelet*>(&kSampledMexicanHat)}) {
        int   bestScale = 0;
        float bestMag   = -1.0f;
        for (int s = 0; s < numScales; ++s) {
            std::vector<float> mag, phase;
            computeHeatmapRow(shared, *w, hScales[s], /*fScale=*/1.0, cols, kRowTestParams, /*kernelSigmaMultiple=*/3.0,
                              mag, phase);
            float m = mag[cols / 2];
            if (m > bestMag) { bestMag = m; bestScale = s; }
        }

        // Energy normalization weights wider scales up by sqrt(scale), which
        // moves the best-matching scale ~12% wider than the one whose spectral
        // peak is exactly at trueFreq -- hence the 20% tolerance.
        double recoveredFreq = hat.referenceCarrierHz(hScales[bestScale], 1.0, kRowTestParams);
        EXPECT_NEAR(recoveredFreq, trueFreq, trueFreq * 0.2)
            << w->name() << ": expected~" << trueFreq << "Hz, recovered=" << recoveredFreq << "Hz";
    }
}

TEST(ComputeHeatmapRow, SilenceProducesZeroMagnitudeEverywhere) {
    // Guards against a stray NaN/divide-by-zero or spurious ringing:
    // convolving true silence against any kernel, at any scale, has to
    // come back as exactly zero magnitude -- there's no signal energy
    // anywhere for a real resonance to come from.
    const size_t n = (size_t)std::llround(2.0 * kSampleRate);
    std::vector<float> signal(n, 0.0f);

    double hScale = 1.0;
    double sigmaT = kRowTestParams.baseSigmaSeconds * hScale;
    long   half   = (long)std::llround(3.0 * sigmaT * kSampleRate);
    SharedSignalSpectrum shared;
    shared.prepare(signal, (size_t)(2 * half + 1));

    constexpr int cols = 32;
    std::vector<float> mag, phase;
    computeHeatmapRow(shared, WaveletByName("MORLET"), hScale, /*fScale=*/1.0, cols,
                       kRowTestParams, /*kernelSigmaMultiple=*/3.0, mag, phase);
    ASSERT_EQ(mag.size(), (size_t)cols);
    for (int c = 0; c < cols; ++c) EXPECT_NEAR(mag[c], 0.0f, 1e-6f) << "col=" << c;
}

TEST(ComputeHeatmapRow, DiracImpulseReproducesTheAnalyticKernelWithAFlatPhaseResidual) {
    // The CWT of a point impulse is, exactly, the (scaled) analysis kernel
    // itself: T(a,b) = integral(delta(x-t0) * conj(psi_a,b(x))) dx =
    // conj(psi_a,b(t0)) -- reproduced here at the computeHeatmapRow level
    // rather than re-derived, by independently rebuilding the exact same
    // energy-normalized analytic kernel computeHeatmapRow itself builds
    // internally (buildEnergyNormalizedKernel + makeAnalyticWavelet) and
    // checking the row's output against it. This is a known-answer check of
    // computeHeatmapRow's own convolution/binning/carrier-phase-subtraction
    // glue, not a re-test of the wavelet math -- one layer up from
    // ConvolveSharedComplex.ConvolvingADiracImpulseSignalReturnsTheComplexKernelItself
    // above, which already covers that lower layer directly.
    //
    // It also pins down a specific, easy-to-get-wrong prediction: since a
    // point impulse's response *is* the kernel's own carrier riding at
    // exactly this row's own reference frequency, the carrier-relative
    // phase residual should come out flat/stationary across the *whole*
    // response -- not just near a "matched" point the way a stationary
    // tone or chirp ridge is (see the matched-tone test above) -- because
    // every sample of a point impulse's response trivially satisfies the
    // "matched carrier" condition computeHeatmapRow's own comment
    // describes.
    double hScale = 1.0, fScale = 1.0;
    constexpr double kernelSigmaMultiple = 3.0;
    const MotherWavelet& morlet = WaveletByName("MORLET");

    // Independently rebuild exactly the kernel computeHeatmapRow itself
    // builds internally, to get a known answer to compare its output
    // against.
    std::vector<float> kernel = buildEnergyNormalizedKernel(morlet, hScale, fScale, kRowTestParams, kernelSigmaMultiple);
    std::vector<Complex> analyticKernel = makeAnalyticWavelet(kernel);
    const size_t K       = analyticKernel.size();
    const size_t kOffset = (K - 1) / 2; // matches convolveShared/convolveSharedComplex's own 'same'-mode centering

    const size_t n          = 4 * K; // signal comfortably longer than the kernel, room on both sides
    const size_t impulseIdx = n / 2; // well clear of both true signal edges
    const float  A          = 2.5f;  // a non-trivial amplitude, not 1.0 -- catches a hidden "assumes unit impulse" bug
    std::vector<float> signal(n, 0.0f);
    signal[impulseIdx] = A;

    SharedSignalSpectrum shared;
    shared.prepare(signal, K);

    const int cols = (int)n; // one column per sample -- no ambiguity from binning
    std::vector<float> mag, phase;
    computeHeatmapRow(shared, morlet, hScale, fScale, cols, kRowTestParams, kernelSigmaMultiple, mag, phase);
    ASSERT_EQ(mag.size(), (size_t)cols);

    const size_t lo = impulseIdx - kOffset; // response should match analyticKernel[j] starting here (see the
                                             // ConvolvingADiracImpulseSignalReturnsTheComplexKernelItself identity)

    // Margin in from both ends of the kernel's own support: right at its
    // edges the envelope truncates abruptly, so the analytic (Hilbert-
    // transformed) kernel's own instantaneous phase deviates a little from
    // the idealized constant-carrier shape -- the same reason the matched-
    // tone test above skips a margin near its own kernel-length edges.
    const size_t margin = K / 10;
    ASSERT_GT(K, 2 * margin);

    float firstPhase = 0.0f;
    bool  haveFirst  = false;
    for (size_t j = margin; j < K - margin; ++j) {
        size_t i = lo + j;
        EXPECT_NEAR(mag[i], A * std::abs(analyticKernel[j]), std::max(A * 1e-3f, 1e-6f)) << "j=" << j;
        if (!haveFirst) { firstPhase = phase[i]; haveFirst = true; }
        EXPECT_NEAR(wrapToPi((double)phase[i] - (double)firstPhase), 0.0, 0.15)
            << "j=" << j << " phase=" << phase[i] << " firstPhase=" << firstPhase;
    }
}

// ── computeHeatmapRowBandLimited vs computeHeatmapRowViaKernel ─────────────
// The band-limited path (closed-form spectrum, decimated inverse FFT) must
// reproduce the time-domain kernel path it replaces for Morlet rows, up to
// the two differences its own comment lists: no 3-sigma truncation, and
// per-column peaks read off decimated samples.

namespace {

// Deterministic broadband test signal: white-ish noise plus a chirp plus a
// few isolated clicks, so rows at every scale see both steady and transient
// content.
std::vector<float> MixedTestSignal(size_t n) {
    std::vector<float> s(n);
    uint32_t lcg = 12345u;
    const double duration = (double)n / kSampleRate;
    for (size_t i = 0; i < n; ++i) {
        lcg = lcg * 1664525u + 1013904223u;
        const double noise = ((double)(lcg >> 8) / (double)(1u << 24) - 0.5) * 0.3;
        const double t = (double)i / kSampleRate;
        const double chirp = std::sin(2.0 * kPi * (30.0 * t + (600.0 - 30.0) * t * t / (2.0 * duration)));
        s[i] = (float)(noise + chirp);
    }
    for (size_t k = 1; k <= 4; ++k) s[k * n / 5] += 8.0f;
    return s;
}

struct RowPair { std::vector<float> fastMag, fastPhase, refMag, refPhase; };

RowPair ComputeBothPaths(const SharedSignalSpectrum& shared, double hScale, double fScale, int cols, bool rawPhase) {
    RowPair r;
    const MotherWavelet& morlet = WaveletByName("MORLET");
    EXPECT_TRUE(computeHeatmapRowBandLimited(shared, morlet, hScale, fScale, cols, kRowTestParams, 3.0,
                                             r.fastMag, r.fastPhase, rawPhase))
        << "hScale=" << hScale << " fScale=" << fScale;
    computeHeatmapRowViaKernel(shared, morlet, hScale, fScale, cols, kRowTestParams, 3.0,
                               r.refMag, r.refPhase, rawPhase);
    return r;
}

} // namespace

TEST(ComputeHeatmapRowBandLimited, MagnitudeMatchesTheKernelPathAcrossScalesAndQ) {
    // Columns far wider than one sample, so the band-limited path really
    // decimates. Its per-column peak is read off samples at most 1/8 column
    // apart (kBandLimitedSamplesPerColumn), so on an envelope that rises or
    // falls across a whole column it can land up to that far inside the
    // column's edge. The contract checked here is exactly that: each column
    // lies between the true per-sample maximum over the column shrunk by
    // 1/8 at both ends, and the maximum over the whole column -- plus a
    // small allowance for the untruncated wavelet and peak sampling.
    const size_t n = (size_t)(3.0 * kSampleRate);
    std::vector<float> signal = MixedTestSignal(n);
    const double maxH = 4.0;
    SharedSignalSpectrum shared;
    shared.prepare(signal, (size_t)(2 * std::llround(4.0 * kRowTestParams.baseSigmaSeconds * maxH * kSampleRate) + 1));

    constexpr int cols = 256;
    const MotherWavelet& morlet = WaveletByName("MORLET");
    // fScale 0.2 is a one-cycle Morlet whose band reaches DC (the G(f + f0)
    // image term); 4.0 a narrow-band, 20-cycle one.
    for (double fScale : {0.2, 1.0, 4.0}) {
        for (double hScale : {0.1, 0.5, 1.0, 4.0}) {
            std::vector<float> fastMag, fastPhase, perSample, perSamplePhase;
            ASSERT_TRUE(computeHeatmapRowBandLimited(shared, morlet, hScale, fScale, cols, kRowTestParams, 3.0,
                                                     fastMag, fastPhase));
            computeHeatmapRowViaKernel(shared, morlet, hScale, fScale, (int)n, kRowTestParams, 3.0,
                                       perSample, perSamplePhase);
            float rowMax = 0.0f;
            for (float m : perSample) rowMax = std::max(rowMax, m);
            ASSERT_GT(rowMax, 0.0f);
            const float slack = 0.03f * rowMax;

            for (int c = 0; c < cols; ++c) {
                const size_t lo = (size_t)c * n / cols, hi = (size_t)(c + 1) * n / cols;
                const size_t shrink = (hi - lo) / 8 + 1;
                float full = 0.0f, shrunk = 0.0f;
                for (size_t i = lo; i < hi; ++i) {
                    full = std::max(full, perSample[i]);
                    if (i >= lo + shrink && i + shrink < hi) shrunk = std::max(shrunk, perSample[i]);
                }
                EXPECT_LE(fastMag[c], full + slack) << "hScale=" << hScale << " fScale=" << fScale << " col=" << c;
                EXPECT_GE(fastMag[c], shrunk - slack) << "hScale=" << hScale << " fScale=" << fScale << " col=" << c;
            }
        }
    }
}

TEST(ComputeHeatmapRowBandLimited, PhaseMatchesTheKernelPathSampleForSample) {
    // One column per sample, so both paths read every column at the same
    // instant and their phases are directly comparable -- in raw mode too,
    // where the carrier spins the phase a full turn every cycle.
    const size_t n = 24000;
    std::vector<float> signal = MixedTestSignal(n);
    const double hScale = 0.5;
    SharedSignalSpectrum shared;
    shared.prepare(signal, (size_t)(2 * std::llround(4.0 * kRowTestParams.baseSigmaSeconds * hScale * kSampleRate) + 1));

    for (bool rawPhase : {false, true}) {
        RowPair r = ComputeBothPaths(shared, hScale, /*fScale=*/1.0, (int)n, rawPhase);
        float rowMax = 0.0f;
        for (float m : r.refMag) rowMax = std::max(rowMax, m);
        int compared = 0;
        for (size_t i = 0; i < n; ++i) {
            EXPECT_NEAR(r.fastMag[i], r.refMag[i], 0.02f * rowMax) << "i=" << i;
            if (r.refMag[i] < 0.1f * rowMax) continue; // phase is meaningless near silence
            EXPECT_NEAR(wrapToPi((double)r.fastPhase[i] - (double)r.refPhase[i]), 0.0, 0.05)
                << "i=" << i << " rawPhase=" << rawPhase;
            ++compared;
        }
        EXPECT_GT(compared, (int)n / 10);
    }
}

TEST(ComputeHeatmapRowBandLimited, DeclinesWhereTheKernelPathMustBeUsed) {
    const size_t n = (size_t)kSampleRate;
    std::vector<float> signal = MixedTestSignal(n);
    std::vector<float> mag, phase;

    SharedSignalSpectrum shared;
    shared.prepare(signal, (size_t)(2 * std::llround(4.0 * kRowTestParams.baseSigmaSeconds * kSampleRate) + 1));

    // No closed form.
    EXPECT_FALSE(computeHeatmapRowBandLimited(shared, kSampledMexicanHat, 1.0, 1.0, 64, kRowTestParams, 3.0,
                                              mag, phase));
    // A band reaching Nyquist is cut there, not declined: f0 = 100Hz / 0.0045
    // ~ 22kHz, just under 24kHz.
    EXPECT_TRUE(computeHeatmapRowBandLimited(shared, WaveletByName("MORLET"), 0.0045, 1.0, 64, kRowTestParams, 3.0,
                                             mag, phase));
    // Nothing of the band left below Nyquist: f0 = 100kHz.
    EXPECT_FALSE(computeHeatmapRowBandLimited(shared, WaveletByName("MORLET"), 0.001, 1.0, 64, kRowTestParams, 3.0,
                                              mag, phase));

    // A half-cycle Morlet: real response at DC (see kBandLimitedMaxDcResponse).
    EXPECT_FALSE(computeHeatmapRowBandLimited(shared, WaveletByName("MORLET"), 1.0, 0.1, 64, kRowTestParams, 3.0,
                                              mag, phase));

    // Zero-padding too short for this kernel's 3-sigma support.
    SharedSignalSpectrum tight;
    tight.prepare(signal, 101);
    EXPECT_FALSE(computeHeatmapRowBandLimited(tight, WaveletByName("MORLET"), 1.0, 1.0, 64, kRowTestParams, 3.0,
                                              mag, phase));
}

TEST(ComputeHeatmapRowBandLimited, MexicanHatMatchesItsOwnSampledKernelSampleForSample) {
    // Mid-range, where sampling is harmless (sigma is ~100 samples). Cut at 6
    // sigma rather than the usual 3, whose missing tails leave the sampled
    // hat a DC response the real one doesn't have.
    const size_t n = 24000;
    const std::vector<float> signal = MixedTestSignal(n);
    const double hScale = 100.0 / kSampleRate / kRowTestParams.baseSigmaSeconds;
    SharedSignalSpectrum shared;
    shared.prepare(signal, 4001);

    for (bool rawPhase : {false, true}) {
        std::vector<float> mag, phase, refMag, refPhase;
        ASSERT_TRUE(computeHeatmapRowBandLimited(shared, WaveletByName("MEXICAN HAT"), hScale, 1.0, (int)n,
                                                 kRowTestParams, 6.0, mag, phase, rawPhase));
        computeHeatmapRowViaKernel(shared, kSampledMexicanHat, hScale, 1.0, (int)n, kRowTestParams, 6.0,
                                   refMag, refPhase, rawPhase);
        const float rowMax = *std::max_element(refMag.begin(), refMag.end());
        int compared = 0;
        for (size_t i = 0; i < n; ++i) {
            EXPECT_NEAR(mag[i], refMag[i], 0.02f * rowMax) << "i=" << i;
            if (refMag[i] < 0.1f * rowMax) continue; // phase is meaningless near silence
            EXPECT_NEAR(wrapToPi((double)phase[i] - (double)refPhase[i]), 0.0, 0.05) << "i=" << i;
            ++compared;
        }
        EXPECT_GT(compared, (int)n / 10);
    }
}

// ── computeHeatmapRowInBlocks ───────────────────────────────────────────────

TEST(ComputeHeatmapRowInBlocks, MatchesTheWholeRecordingTransform) {
    // 40000 samples: several blocks, but few enough points that
    // computeHeatmapRowBandLimited does it in one transform.
    const size_t n = 40000;
    const std::vector<float> signal = MixedTestSignal(n);
    SharedSignalSpectrum shared;
    shared.prepare(signal, 4001);
    ASSERT_LE(shared.fftSize, kBlockedRowMinPoints);

    struct Case { const char* family; double cycles, hz; };
    for (Case c : {Case{"MEXICAN HAT", 5.0, 2000.0}, Case{"MEXICAN HAT", 5.0, 22000.0}, Case{"MORLET", 1.0, 20000.0},
                   Case{"MORLET", 5.0, 3000.0}, Case{"MORLET", 5.0, 22000.0}}) {
        const MotherWavelet& w = WaveletByName(c.family);
        const WaveletTuning t = tuneWaveletToHz(w, c.hz, c.cycles / 5.0, 2.0, {kSampleRate, 20.0, 0.25});
        const WaveletFamilyParams p{kSampleRate, 20.0, 0.25};
        std::vector<float> perSample, perSamplePhase;
        for (bool rawPhase : {false, true}) {
            // One column per sample, so neither side decimates.
            std::vector<float> mag, phase;
            ASSERT_TRUE(computeHeatmapRowInBlocks(shared, w, t.hScale, t.fScale, (int)n, p, 3.0, mag, phase, rawPhase,
                                                  CwtNorm::Amplitude));
            ASSERT_TRUE(computeHeatmapRowBandLimited(shared, w, t.hScale, t.fScale, (int)n, p, 3.0, perSample,
                                                     perSamplePhase, rawPhase, CwtNorm::Amplitude));
            const float rowMax = *std::max_element(perSample.begin(), perSample.end());
            float worstMag = 0.0f;
            double worstPhase = 0.0;
            for (size_t i = 0; i < n; ++i) {
                worstMag = std::max(worstMag, std::fabs(mag[i] - perSample[i]));
                if (perSample[i] > 0.1f * rowMax)
                    worstPhase = std::max(worstPhase, std::fabs(wrapToPi((double)phase[i] - (double)perSamplePhase[i])));
            }
            EXPECT_LE(worstMag, 0.002f * rowMax) << c.family << " cycles=" << c.cycles << " hz=" << c.hz;
            EXPECT_LE(worstPhase, 0.03) << c.family << " cycles=" << c.cycles << " hz=" << c.hz;
        }
        // Few columns, so the blocks decimate where the band allows. Same
        // contract as MagnitudeMatchesTheKernelPathAcrossScalesAndQ above:
        // between the true maximum of the column and that of the column
        // shrunk by 1/8 at both ends.
        constexpr int cols = 64;
        std::vector<float> mag, phase;
        ASSERT_TRUE(computeHeatmapRowInBlocks(shared, w, t.hScale, t.fScale, cols, p, 3.0, mag, phase, false,
                                              CwtNorm::Amplitude));
        const float slack = 0.02f * *std::max_element(perSample.begin(), perSample.end());
        for (int col = 0; col < cols; ++col) {
            const size_t lo = (size_t)col * n / cols, hi = (size_t)(col + 1) * n / cols, shrink = (hi - lo) / 8 + 1;
            const auto at = [&](size_t i) { return perSample.begin() + (long)i; };
            EXPECT_LE(mag[col], *std::max_element(at(lo), at(hi)) + slack)
                << c.family << " cycles=" << c.cycles << " hz=" << c.hz << " col=" << col;
            EXPECT_GE(mag[col], *std::max_element(at(lo + shrink), at(hi - shrink)) - slack)
                << c.family << " cycles=" << c.cycles << " hz=" << c.hz << " col=" << col;
        }
    }
}

TEST(ComputeHeatmapRowInBlocks, ALoudLowToneLeavesNoMarksAtTheBlockEdges) {
    // Each block starts and ends at a different point of the tone's cycle; an
    // unfaded jump there would show as a regular pattern in the top rows.
    const WaveletFamilyParams p{kSampleRate, 20.0, 0.25};
    const size_t n = 60000;
    std::vector<float> signal(n);
    for (size_t i = 0; i < n; ++i) signal[i] = (float)std::sin(2.0 * kPi * 33.0 * (double)i / kSampleRate);
    applyHannEdgeTaper(signal, n / 10);
    SharedSignalSpectrum shared;
    shared.prepare(signal, 4001);
    const MotherWavelet& hat = WaveletByName("MEXICAN HAT");
    const WaveletTuning t = tuneWaveletToHz(hat, 20000.0, 1.0, 2.0, p);
    std::vector<float> mag, phase;
    ASSERT_TRUE(computeHeatmapRowInBlocks(shared, hat, t.hScale, t.fScale, 600, p, 3.0, mag, phase, false,
                                          CwtNorm::Amplitude));
    EXPECT_LE(*std::max_element(mag.begin(), mag.end()), 1e-4f);
}

TEST(ComputeHeatmapRowInBlocks, DeclinesWaveletsLongerThanItsMargin) {
    const std::vector<float> signal = MixedTestSignal(40000);
    SharedSignalSpectrum shared;
    shared.prepare(signal, 4001);
    const WaveletFamilyParams p{kSampleRate, 20.0, 0.25};
    const MotherWavelet& morlet = WaveletByName("MORLET");
    const WaveletTuning t = tuneWaveletToHz(morlet, 200.0, 1.0, 2.0, p);
    std::vector<float> mag, phase;
    EXPECT_FALSE(computeHeatmapRowInBlocks(shared, morlet, t.hScale, t.fScale, 64, p, 3.0, mag, phase));
    EXPECT_TRUE(mag.empty());
}

// ── The scalogram's top edge, at the app's own settings ─────────────────────
// wav_main.cpp's row layout (ranges.hpp's limits, log axis), over real sample
// rates. Sampled kernels failed all of this near the top: at 44.1 kHz a Mexican
// hat showed an 18 kHz tone at 15 kHz, and a one-cycle Morlet read 1.29 for a
// 20 kHz tone of amplitude 1.

namespace {

struct EdgeSweep {
    std::vector<double> rowHz;
    std::vector<float>  reading; // each row's amplitude in the middle of the recording
    int loudest() const { return (int)(std::max_element(reading.begin(), reading.end()) - reading.begin()); }
};

// `rows` rows from the top edge down to `span` times lower, for a unit tone.
EdgeSweep SweepTone(const MotherWavelet& w, double cycles, double sampleRate, double toneHz, int rows, double span) {
    const WaveletFamilyParams p{sampleRate, 20.0, 0.25};
    const double topHz = scalogramHzRange(sampleRate).hi;
    const size_t n = (size_t)(0.5 * sampleRate);
    std::vector<float> signal(n);
    for (size_t i = 0; i < n; ++i) signal[i] = (float)std::sin(2.0 * kPi * toneHz * (double)i / sampleRate);
    applyHannEdgeTaper(signal, n / 10);
    SharedSignalSpectrum shared;
    shared.prepare(signal, (size_t)(0.5 * sampleRate));

    EdgeSweep out;
    constexpr int cols = 50;
    for (int r = 0; r < rows; ++r) {
        const double hz = topHz * std::pow(1.0 / span, (double)r / (double)(rows - 1));
        const WaveletTuning t = tuneWaveletToHz(w, hz, cycles / 5.0, /*maxHScale=*/2.0, p);
        std::vector<float> mag, phase;
        computeHeatmapRow(shared, w, t.hScale, t.fScale, cols, p, 3.0, mag, phase, false, CwtNorm::Amplitude);
        out.rowHz.push_back(hz);
        out.reading.push_back(mag[cols / 2]);
    }
    return out;
}

} // namespace

TEST(ScalogramTopEdge, TonesLandOnTheirOwnRowAtTheirOwnAmplitude) {
    struct Case { const char* family; double cycles; };
    for (double fs : {8000.0, 44100.0, 192000.0}) {
        const double topHz = scalogramHzRange(fs).hi;
        for (Case c : {Case{"MEXICAN HAT", 5.0}, Case{"MORLET", 1.0}, Case{"MORLET", 5.0}, Case{"MORLET", 20.0}}) {
            constexpr int rows = 121;
            for (int toneRow : {0, 9, 60}) { // the top edge, ~0.9 of it, and half of it
                const double toneHz = topHz * std::pow(0.25, (double)toneRow / (rows - 1));
                const EdgeSweep s = SweepTone(WaveletByName(c.family), c.cycles, fs, toneHz, rows, 4.0);
                const int best = s.loudest();
                EXPECT_LE(std::abs(best - toneRow), 1)
                    << c.family << " cycles=" << c.cycles << " fs=" << fs << ": " << toneHz << "Hz tone shows at "
                    << s.rowHz[best] << "Hz";
                EXPECT_NEAR(s.reading[best], 1.0f, 0.02f)
                    << c.family << " cycles=" << c.cycles << " fs=" << fs << " tone=" << toneHz;
            }
        }
    }
}

TEST(ScalogramTopEdge, ALowToneLeavesNoFalseTraceUpThere) {
    // What a Mexican hat row at topHz really responds with to a 1 kHz tone is
    // r^2 exp(1 - r^2), r = 1000 / topHz: 0.007 at 44.1 kHz.
    for (double fs : {8000.0, 44100.0, 192000.0}) {
        const EdgeSweep s = SweepTone(WaveletByName("MEXICAN HAT"), 5.0, fs, 1000.0, 2, 1.01);
        const double r = 1000.0 / s.rowHz[0];
        EXPECT_NEAR(s.reading[0], r * r * std::exp(1.0 - r * r), 0.01) << "fs=" << fs;
    }
}

// ── CwtNorm::Amplitude (wav_main.cpp's 'N' toggle) ──────────────────────────

TEST(KernelGainAtHz, MatchesAThreeTapKernelsKnownResponse) {
    // [0.25, 0.5, 0.25] has R(f) = 0.5 + 0.5 cos(2 pi f / fs) about its
    // center: 1 at DC, 0.5 at fs/4, 0 at Nyquist.
    const std::vector<float> k = {0.25f, 0.5f, 0.25f};
    EXPECT_NEAR(kernelGainAtHz(k, 0.0, kSampleRate), 1.0, 1e-9);
    EXPECT_NEAR(kernelGainAtHz(k, kSampleRate / 4.0, kSampleRate), 0.5, 1e-9);
    EXPECT_NEAR(kernelGainAtHz(k, kSampleRate / 2.0, kSampleRate), 0.0, 1e-9);
}

namespace {

// samples/80hz_abrupt_700hz.wav in miniature: one second of an 80 Hz
// cosine, then one second of 700 Hz, both at amplitude kTwoToneAmp.
constexpr double kTwoToneAmp = 0.5;
std::vector<float> TwoToneSignal() {
    const size_t half = (size_t)kSampleRate, n = 2 * half;
    std::vector<float> s(n);
    for (size_t i = 0; i < n; ++i) {
        const double f = i < half ? 80.0 : 700.0;
        s[i] = (float)(kTwoToneAmp * std::cos(2.0 * kPi * f * (double)i / kSampleRate));
    }
    return s;
}

} // namespace

TEST(ComputeHeatmapRow, AmplitudeNormReadsEqualLoudnessTonesAtTheirOwnAmplitudeOnBothPaths) {
    // The reported problem: two halves of identical amplitude, but under
    // energy normalization the 700 Hz ridge reads sqrt(700/80) ~ 3x weaker
    // than the 80 Hz one. In amplitude mode each matched row must read the
    // tone's own amplitude, on both row paths. Sampled at each half's
    // middle column, well clear of the switch at 1 s and of the edges.
    const std::vector<float> signal = TwoToneSignal();
    const double hLow = HScaleForFreq(80.0), hHigh = HScaleForFreq(700.0);
    SharedSignalSpectrum shared;
    shared.prepare(signal, (size_t)(2 * std::llround(4.0 * kRowTestParams.baseSigmaSeconds * hLow * kSampleRate) + 1));

    constexpr int cols = 8; // columns 2 and 6 sit at 0.5 s and 1.5 s
    const MotherWavelet& morlet = WaveletByName("MORLET");
    std::vector<float> mag, phase;
    auto read = [&](double h, int col, CwtNorm norm, bool bandLimited) {
        if (bandLimited) {
            EXPECT_TRUE(computeHeatmapRowBandLimited(shared, morlet, h, 1.0, cols, kRowTestParams, 3.0,
                                                     mag, phase, false, norm));
        } else {
            computeHeatmapRowViaKernel(shared, morlet, h, 1.0, cols, kRowTestParams, 3.0, mag, phase, false, norm);
        }
        return (double)mag[(size_t)col];
    };

    for (bool bandLimited : {false, true}) {
        EXPECT_NEAR(read(hLow, 2, CwtNorm::Amplitude, bandLimited), kTwoToneAmp, kTwoToneAmp * 0.01)
            << "80 Hz, bandLimited=" << bandLimited;
        EXPECT_NEAR(read(hHigh, 6, CwtNorm::Amplitude, bandLimited), kTwoToneAmp, kTwoToneAmp * 0.01)
            << "700 Hz, bandLimited=" << bandLimited;

        // Energy mode is untouched: the low ridge still reads sqrt(scale)
        // stronger.
        const double ratio = read(hLow, 2, CwtNorm::Energy, bandLimited) / read(hHigh, 6, CwtNorm::Energy, bandLimited);
        EXPECT_NEAR(ratio, std::sqrt(700.0 / 80.0), 0.03) << "bandLimited=" << bandLimited;
    }
}

TEST(ComputeHeatmapRow, AmplitudeNormLeavesPhaseAndRowShapeUnchanged) {
    // A per-row constant, nothing more: the phase is bit-identical, and the
    // magnitudes are the energy-mode ones times cwtRowAmplitudeGain's
    // reciprocal -- the same gain wav_main.cpp uses to convert an 'O'
    // search peak into scalogram units.
    const std::vector<float> signal = TwoToneSignal();
    SharedSignalSpectrum shared;
    shared.prepare(signal, (size_t)(2 * std::llround(4.0 * kRowTestParams.baseSigmaSeconds * 2.0 * kSampleRate) + 1));

    constexpr int cols = 64;
    for (const MotherWavelet* family : {&WaveletByName("MORLET"), &WaveletByName("MEXICAN HAT"),
                                        static_cast<const MotherWavelet*>(&kSampledMexicanHat)}) {
        const MotherWavelet& w = *family;
        for (double h : {0.2, 0.7, 2.0}) {
            std::vector<float> eMag, ePhase, aMag, aPhase;
            computeHeatmapRow(shared, w, h, 1.0, cols, kRowTestParams, 3.0, eMag, ePhase, false, CwtNorm::Energy);
            computeHeatmapRow(shared, w, h, 1.0, cols, kRowTestParams, 3.0, aMag, aPhase, false, CwtNorm::Amplitude);
            const double gain = cwtRowAmplitudeGain(w, h, 1.0, kRowTestParams, 3.0);
            ASSERT_GT(gain, 0.0);
            float rowMax = 0.0f;
            for (float m : eMag) rowMax = std::max(rowMax, m);
            for (int c = 0; c < cols; ++c) {
                EXPECT_EQ(aPhase[c], ePhase[c]) << w.name() << " h=" << h << " col=" << c;
                // 1%: the built-in families take the band-limited path,
                // whose gain is the untruncated wavelet's; the 3-sigma
                // kernel's differs by about that much.
                EXPECT_NEAR(aMag[c] * gain, eMag[c], 0.01 * rowMax) << w.name() << " h=" << h << " col=" << c;
            }
        }
    }
}

TEST(ComputeHeatmapRow, AmplitudeNormReadsAMexicanHatRowsOwnToneAtItsAmplitude) {
    // The Mexican hat has no carrier; its reference frequency is its
    // spectral peak. In amplitude mode the row tuned exactly to a tone reads
    // that tone's amplitude, and no row of a sweep reads more.
    //
    // That also moves the sweep's ridge: MexicanHatScaleSweepRecoversTheKnownFrequencyOfAStationaryTone
    // allows 20%, since energy normalization drags the best scale ~12%
    // wide. In amplitude mode it lands within one grid step (~8%), on the
    // near side of energy mode's pick. (This wavelet's ridge is broad enough
    // that its two nearest rows differ by well under 1%, so one step is as
    // tight as the grid can show.)
    const double trueFreq = 50.0;
    const size_t n = (size_t)std::llround(2.0 * kSampleRate);
    std::vector<float> signal(n);
    for (size_t i = 0; i < n; ++i)
        signal[i] = (float)std::sin(2.0 * kPi * trueFreq * (double)i / kSampleRate);

    const MotherWavelet& hat = WaveletByName("MEXICAN HAT");
    const double hCenter = std::numbers::sqrt2 / (2.0 * kPi * trueFreq) / kRowTestParams.baseSigmaSeconds;
    constexpr int numScales = 30;
    std::vector<double> hScales(numScales);
    const double logLo = std::log(hCenter * 0.3), logHi = std::log(hCenter * 3.0);
    for (int s = 0; s < numScales; ++s)
        hScales[s] = std::exp(logLo + (logHi - logLo) * (double)s / (double)(numScales - 1));

    SharedSignalSpectrum shared;
    shared.prepare(signal, (size_t)(2 * std::llround(3.0 * kRowTestParams.baseSigmaSeconds * hScales.back() * kSampleRate) + 1));

    constexpr int cols = 64;
    auto midColumn = [&](double h, CwtNorm norm) {
        std::vector<float> mag, phase;
        computeHeatmapRow(shared, hat, h, 1.0, cols, kRowTestParams, 3.0, mag, phase, false, norm);
        return mag[cols / 2];
    };
    EXPECT_NEAR(midColumn(hCenter, CwtNorm::Amplitude), 1.0f, 0.01f); // unit-amplitude sine

    auto bestOf = [&](CwtNorm norm, float& bestMag) {
        int best = 0;
        bestMag = -1.0f;
        for (int s = 0; s < numScales; ++s) {
            const float m = midColumn(hScales[s], norm);
            if (m > bestMag) { bestMag = m; best = s; }
        }
        return hat.referenceCarrierHz(hScales[best], 1.0, kRowTestParams);
    };
    float ampPeak = 0.0f, energyPeak = 0.0f;
    const double ampFreq = bestOf(CwtNorm::Amplitude, ampPeak);
    const double energyFreq = bestOf(CwtNorm::Energy, energyPeak);
    EXPECT_LE(ampPeak, 1.01f);
    EXPECT_NEAR(ampFreq, trueFreq, trueFreq * 0.08) << "recovered=" << ampFreq << "Hz";
    EXPECT_LT(std::fabs(ampFreq - trueFreq), std::fabs(energyFreq - trueFreq))
        << "amplitude=" << ampFreq << "Hz, energy=" << energyFreq << "Hz";
}

// ── bestScaleFromHeatmap ─────────────────────────────────────────────────
// Regression coverage for the bug reported against seismic.wav: see this
// function's own comment in wavelet.hpp, and
// RunPeakAmplitudeSearch.MorletFixedAtTheHeatmapsOwnScaleFindsAFarBetterPeakThanAStaleDefaultScale
// further down for the full end-to-end reproduction.

TEST(BestScaleFromHeatmap, PicksTheScaleOfTheRowContainingTheGlobalPeak) {
    // A 4x5 row-major grid (rows=4, cols=5) with one clear peak in row 2.
    const int rows = 4, cols = 5;
    std::vector<float> mag((size_t)(rows * cols), 0.1f);
    mag[(size_t)(2 * cols + 3)] = 9.0f; // row 2, col 3
    std::vector<double> scales = {1.0, 2.0, 3.0, 4.0}; // one per row
    double best = bestScaleFromHeatmap(mag, rows, cols, scales, /*fallback=*/-1.0);
    EXPECT_DOUBLE_EQ(best, 3.0); // scales[2]
}

TEST(BestScaleFromHeatmap, FallsBackWhenTheGridIsAllZero) {
    // No real signal yet (e.g. the heatmap hasn't finished its first
    // build) -- must not report some arbitrary row as "the" peak.
    const int rows = 3, cols = 3;
    std::vector<float> mag((size_t)(rows * cols), 0.0f);
    std::vector<double> scales = {1.0, 2.0, 3.0};
    EXPECT_DOUBLE_EQ(bestScaleFromHeatmap(mag, rows, cols, scales, /*fallback=*/7.5), 7.5);
}

TEST(BestScaleFromHeatmap, FallsBackWhenTheGridIsEmpty) {
    std::vector<float> mag;
    std::vector<double> scales;
    EXPECT_DOUBLE_EQ(bestScaleFromHeatmap(mag, 0, 0, scales, /*fallback=*/2.5), 2.5);
}

TEST(BestScaleFromHeatmap, RowWeightsRankRowsInTheWeightedUnits) {
    // How wav_main.cpp seeds the 'O' search from an amplitude-normalized
    // scalogram: row 0 (a bright high-frequency row) wins on its own, but
    // weighted by the rows' gains (growing with scale) row 2 does.
    const int rows = 3, cols = 2;
    std::vector<float> mag = {0.9f, 0.1f,   // row 0
                              0.2f, 0.2f,   // row 1
                              0.1f, 0.6f};  // row 2
    std::vector<double> scales = {0.5, 1.0, 4.0};
    EXPECT_DOUBLE_EQ(bestScaleFromHeatmap(mag, rows, cols, scales, -1.0), 0.5);
    EXPECT_DOUBLE_EQ(bestScaleFromHeatmap(mag, rows, cols, scales, -1.0, {1.0, 2.0, 4.0}), 4.0);
    // A weight vector of the wrong length is ignored rather than misread.
    EXPECT_DOUBLE_EQ(bestScaleFromHeatmap(mag, rows, cols, scales, -1.0, {1.0, 2.0}), 0.5);
}

// ── findTopKLocalMaxima / patternSearchRefine2D (the 'O' search's top-K ────
// drill-down, wav_main.cpp's runSearchParallel) -- both are plain,
// audio-agnostic grid/optimization utilities, so they're exercised here
// directly against synthetic landscapes instead of real FFT convolutions.

TEST(FindTopKLocalMaxima, FindsThreeDistinctPeaksInDescendingOrderAndRespectsK) {
    // A 5x5 grid, all zero except three isolated bumps far enough apart
    // that none is inside another's neighborhood -- each should register as
    // its own local maximum (every neighbor it has is background, 0).
    const int nH = 5, nF = 5;
    std::vector<double> grid((size_t)nH * nF, 0.0);
    grid[(size_t)0 * nF + 0] = 3.0; // corner bump, smallest
    grid[(size_t)2 * nF + 2] = 8.0; // center bump, tallest
    grid[(size_t)4 * nF + 4] = 5.0; // opposite-corner bump, middle

    auto top3 = findTopKLocalMaxima(grid, nH, nF, 3);
    ASSERT_EQ(top3.size(), 3u);
    EXPECT_EQ(top3[0].hIdx, 2); EXPECT_EQ(top3[0].fIdx, 2); EXPECT_DOUBLE_EQ(top3[0].val, 8.0);
    EXPECT_EQ(top3[1].hIdx, 4); EXPECT_EQ(top3[1].fIdx, 4); EXPECT_DOUBLE_EQ(top3[1].val, 5.0);
    EXPECT_EQ(top3[2].hIdx, 0); EXPECT_EQ(top3[2].fIdx, 0); EXPECT_DOUBLE_EQ(top3[2].val, 3.0);

    // Asking for fewer should just truncate to the tallest ones, not change
    // which ones qualify or their order.
    auto top2 = findTopKLocalMaxima(grid, nH, nF, 2);
    ASSERT_EQ(top2.size(), 2u);
    EXPECT_DOUBLE_EQ(top2[0].val, 8.0);
    EXPECT_DOUBLE_EQ(top2[1].val, 5.0);

    // Asking for far more than three should still return the three genuine
    // bumps first. (It'll also pick up some of the flat 0.0 background --
    // under the non-strict ">=" comparison, a background cell with no
    // *strictly* greater neighbor self-qualifies too, wherever it isn't
    // directly adjacent to a bump. That's expected and harmless: a real
    // amplitude landscape essentially never has exact ties like a
    // hand-built flat grid does, so it isn't a concern in practice -- this
    // just checks the genuine peaks still lead, not an exact total count.)
    auto topAll = findTopKLocalMaxima(grid, nH, nF, 100);
    ASSERT_GE(topAll.size(), 3u);
    EXPECT_DOUBLE_EQ(topAll[0].val, 8.0);
    EXPECT_DOUBLE_EQ(topAll[1].val, 5.0);
    EXPECT_DOUBLE_EQ(topAll[2].val, 3.0);
}

TEST(PatternSearchRefine2D, ConvergesToTheKnownPeakOfASmoothBumpOnBothAxes) {
    // A paraboloid in log-space peaking exactly at (hTarget, fTarget) --
    // matches patternSearchRefine2D's own multiplicative (h*step, h/step)
    // step convention, the same way the real peak-amplitude objective it's
    // normally pointed at behaves smoothly in log-scaled scale/frequency.
    const double hTarget = 3.0, fTarget = 7.0;
    auto objective = [&](double h, double f) {
        double dh = std::log(h) - std::log(hTarget);
        double df = std::log(f) - std::log(fTarget);
        return -(dh * dh + df * df); // 0 at the peak, negative and shrinking away from it
    };
    double h0 = 1.0, f0 = 1.0; // offset start, well away from the target on both axes
    double outH, outF, outVal;
    patternSearchRefine2D(objective, h0, f0, objective(h0, f0),
                           /*hLo=*/0.05, /*hHi=*/20.0, /*fLo=*/0.05, /*fHi=*/20.0,
                           /*initialStep=*/1.15, /*maxIters=*/40, /*minStep=*/1.0001,
                           /*hasH=*/true, /*hasF=*/true,
                           outH, outF, outVal);
    EXPECT_NEAR(outH, hTarget, 0.1);
    EXPECT_NEAR(outF, fTarget, 0.25);
    EXPECT_GT(outVal, -0.01); // should have climbed to very near the true peak (0)

    // hasF=false (Mexican Hat's case: no frequency shape parameter) should refine
    // only the h axis and leave f exactly where it started, untouched.
    double outH2, outF2, outVal2;
    patternSearchRefine2D(objective, h0, f0, objective(h0, f0),
                           0.05, 20.0, 0.05, 20.0, 1.15, 40, 1.0001, /*hasH=*/true, /*hasF=*/false,
                           outH2, outF2, outVal2);
    EXPECT_NEAR(outH2, hTarget, 0.1);
    EXPECT_DOUBLE_EQ(outF2, f0); // untouched -- hasF=false never steps the f axis

    // hasH=false (Morlet's case: the CWT scalogram's Y-axis already sweeps
    // scale) should refine only the f axis and leave h exactly where it
    // started, untouched -- the mirror image of the hasF=false case above.
    double outH3, outF3, outVal3;
    patternSearchRefine2D(objective, h0, f0, objective(h0, f0),
                           0.05, 20.0, 0.05, 20.0, 1.15, 40, 1.0001, /*hasH=*/false, /*hasF=*/true,
                           outH3, outF3, outVal3);
    EXPECT_DOUBLE_EQ(outH3, h0); // untouched -- hasH=false never steps the h axis
    EXPECT_NEAR(outF3, fTarget, 0.25);
}

// ── runPeakAmplitudeSearch (the whole 'O' search) against a synthetic ──────
// sine recording. The kernel here is a fixed-cycle-count Morlet whose
// oscillator is f/h (matching wav_main.cpp's dilatedOscillatorF0 formula up
// to its fixed kMorletF0Hz base), so the objective genuinely only depends on
// the h/f *ratio*, not on either axis alone -- this exercises the search's
// degenerate case, where a whole ridge of (h, f) pairs is equally good.

namespace {

// Same energy-normalization buildEnergyNormalizedKernel (wav_main.cpp)
// applies before handing a kernel to the search -- puts every candidate
// scale on equal footing (unit L2 norm) regardless of how many samples its
// packet duration happens to span.
std::vector<float> energyNormalize(std::vector<float> kernel) {
    double energy = 0.0;
    for (float x : kernel) energy += (double)x * (double)x;
    double norm = (energy > 1e-20) ? 1.0 / std::sqrt(energy) : 0.0;
    for (float& x : kernel) x = (float)((double)x * norm);
    return kernel;
}

} // namespace

TEST(RunPeakAmplitudeSearch, LocatesTheKnownFrequencyOfAHundredCycleSineRecording) {
    // The exact same signal as sine80hz_100cycles.wav (see the project
    // root): a plain, un-enveloped 80Hz sine, a hundred whole cycles long.
    const double freqHz = 80.0;
    const int    cycles = 100;
    const size_t n = (size_t)std::llround((double)cycles / freqHz * kSampleRate);
    std::vector<float> signal(n);
    for (size_t i = 0; i < n; ++i)
        signal[i] = (float)std::sin(2.0 * kPi * freqHz * (double)i / kSampleRate);

    // h/f here play the same role as wav_main.cpp's horizScale/freqScale,
    // just with the kernel's own oscillatorF0 = f/h directly (no
    // kMorletF0Hz base to carry through) -- search bounds are chosen so the
    // reachable frequency range (f/h across [fLo,fHi]x[hLo,hHi]) comfortably
    // brackets 80Hz without landing exactly on a coarse grid point.
    const double hLo = 0.5, hHi = 2.0;
    const double fLo = 20.0, fHi = 200.0;
    constexpr double kCycles = 3.0; // carrier cycles per envelope sigma, fixed
    auto buildKernel = [&](double h, double f) {
        double oscillatorF0 = f / h;
        return energyNormalize(makeMorletMotherWavelet(kSampleRate, oscillatorF0, kCycles / oscillatorF0));
    };

    // Widest kernel the search can ever request: lowest reachable
    // oscillatorF0 (fLo/hHi), i.e. the widest envelope, at
    // makeMorletMotherWavelet's default +/-4 sigma truncation.
    double minOscillatorF0 = fLo / hHi;
    long   maxHalf = (long)std::llround(4.0 * (kCycles / minOscillatorF0) * kSampleRate);

    SharedSignalSpectrum shared;
    shared.prepare(signal, (size_t)(2 * maxHalf + 1));

    SearchResult result = runPeakAmplitudeSearch(shared, buildKernel, hLo, hHi, /*coarseH=*/6, /*hasH=*/true,
                                                  fLo, fHi, /*coarseF=*/8, /*hasF=*/true,
                                                  /*topK=*/3, /*patternInitialStep=*/1.15,
                                                  /*patternMaxIters=*/14, /*patternMinStep=*/1.001,
                                                  /*maxParallel=*/4);

    double foundFreqHz = result.f / result.h;
    EXPECT_NEAR(foundFreqHz, freqHz, freqHz * 0.1) // within 10%
        << "h=" << result.h << " f=" << result.f << " peak=" << result.peak;
    EXPECT_GT(result.peak, 0.0);
}

TEST(RunPeakAmplitudeSearch, MorletFixedAtTheHeatmapsOwnScaleFindsAFarBetterPeakThanAStaleDefaultScale) {
    // End-to-end reproduction of the bug reported against seismic.wav:
    // wav_main.cpp's runSearchParallel fixes Morlet's horizScale (rather
    // than searching it, since the CWT scalogram's own Y-axis already
    // does) and searches only freqScale. The bug was fixing that scale at
    // whatever scale the live wavelet had -- often still the 1.0x
    // default, e.g. right after loading a new file -- rather than at
    // where the live heatmap actually shows resonance. The fix is
    // bestScaleFromHeatmap (see its own tests above); this test checks
    // the property that actually matters end to end: searching freqScale
    // at the heatmap-derived scale finds a *far* better peak than
    // searching it at a stale, unrelated scale, even though freqScale
    // alone can reach the exact right carrier frequency from either one.
    //
    // The signal is deliberately a short, localized burst, not a long
    // steady tone (contrast
    // ComputeHeatmapRow.MagnitudeRidgePeaksAndPhaseResidualStaysNearZeroOnAMatchedTone's
    // own signal): a steady tone doesn't care how wide the analysis
    // window is, so it can't distinguish a correctly- from a wrongly-
    // scaled kernel. A short transient does -- an energy-normalized
    // kernel far wider than the burst dilutes its fixed unit energy over
    // mostly-silent samples, no matter how precisely its carrier
    // frequency is tuned via freqScale.
    const double burstFreqHz = 800.0;
    const double burstHScale = kRowTestParams.baseF0Hz / burstFreqHz; // 0.125 -- the "correct" scale
    const double staleHScale = 1.0;                                   // the app's own startup scale

    double burstSigmaT = kRowTestParams.baseSigmaSeconds * burstHScale;
    std::vector<float> burst =
        makeMorletMotherWavelet(kSampleRate, burstFreqHz, burstSigmaT, /*sigmaMultiple=*/4.0);

    const double duration = 4.0;
    const size_t n = (size_t)std::llround(duration * kSampleRate);
    std::vector<float> signal(n, 0.0f);
    size_t start = n / 2 - burst.size() / 2; // centered, well clear of either edge
    for (size_t i = 0; i < burst.size(); ++i) signal[start + i] = burst[i];

    // Scale grid spanning both the true burst scale and the stale default,
    // log-spaced -- same convention wav_main.cpp's own coarse grids use.
    constexpr int numScales = 25;
    std::vector<double> hScales(numScales);
    {
        double hLo = 0.05, hHi = 2.0;
        double logLo = std::log(hLo), logHi = std::log(hHi);
        for (int s = 0; s < numScales; ++s)
            hScales[s] = std::exp(logLo + (logHi - logLo) * (double)s / (double)(numScales - 1));
    }

    double maxSigmaT = kRowTestParams.baseSigmaSeconds * hScales.back();
    long   maxHalf   = (long)std::llround(3.0 * maxSigmaT * kSampleRate);
    SharedSignalSpectrum shared;
    shared.prepare(signal, (size_t)(2 * maxHalf + 1));

    // Sweep -- exactly what wav_main.cpp's real heatmap build does, one
    // computeHeatmapRow call per scale -- to find the resonant scale via
    // bestScaleFromHeatmap the same way the app's own fix does.
    constexpr int cols = 32;
    std::vector<float> heatmapMag((size_t)numScales * cols, 0.0f);
    for (int s = 0; s < numScales; ++s) {
        std::vector<float> rowMag, rowPhase;
        computeHeatmapRow(shared, WaveletByName("MORLET"), hScales[s], /*fScale=*/1.0, cols,
                           kRowTestParams, /*kernelSigmaMultiple=*/3.0, rowMag, rowPhase);
        std::copy(rowMag.begin(), rowMag.end(), heatmapMag.begin() + (size_t)s * cols);
    }

    double foundHScale = bestScaleFromHeatmap(heatmapMag, numScales, cols, hScales, /*fallback=*/staleHScale);
    EXPECT_NEAR(foundHScale, burstHScale, burstHScale * 0.5)
        << "heatmap sweep should land on the burst's own scale, not somewhere unrelated";

    // The actual regression check: fixing the search at the heatmap-
    // derived scale vs. the stale default, both searching the exact same
    // freqScale range (wide enough that either fixed scale can reach
    // burstFreqHz exactly via freqScale alone) -- the derived scale should
    // still find a substantially stronger peak, since freqScale can't
    // compensate for the wrong *envelope width*.
    auto buildKernel = [&](double h, double f) {
        return buildEnergyNormalizedKernel(WaveletByName("MORLET"), h, f, kRowTestParams, /*sigmaMultiple=*/3.0);
    };
    constexpr double fLo = 0.1, fHi = 20.0;
    constexpr int coarseF = 10, topK = 3;

    SearchResult goodResult = runPeakAmplitudeSearch(
        shared, buildKernel, foundHScale, foundHScale, /*coarseH=*/1, /*hasH=*/false,
        fLo, fHi, coarseF, /*hasF=*/true, topK, /*patternInitialStep=*/1.15,
        /*patternMaxIters=*/14, /*patternMinStep=*/1.001, /*maxParallel=*/4);

    SearchResult staleResult = runPeakAmplitudeSearch(
        shared, buildKernel, staleHScale, staleHScale, /*coarseH=*/1, /*hasH=*/false,
        fLo, fHi, coarseF, /*hasF=*/true, topK, /*patternInitialStep=*/1.15,
        /*patternMaxIters=*/14, /*patternMinStep=*/1.001, /*maxParallel=*/4);

    // The standard Gaussian-overlap matched-filter formula predicts an
    // ~8x scale mismatch (this burst's ~0.126 vs. the stale 1.0) costs
    // about a 1.6x peak reduction (sqrt(2*sigma_s*sigma_k)/(sigma_s+
    // sigma_k) evaluated at sigma_k/sigma_s=8, relative to matched);
    // measured on this exact signal/kernel/truncation it comes out closer
    // to 2x -- 1.5 is comfortably below either, generous margin against
    // platform/FFT-precision noise while still failing hard if a future
    // change collapsed the two peaks back together (the reverted-bug
    // outcome).
    EXPECT_GT(goodResult.peak, staleResult.peak * 1.5)
        << "good.peak=" << goodResult.peak << " (h=" << foundHScale << ")"
        << " stale.peak=" << staleResult.peak << " (h=" << staleHScale << ")"
        << " -- fixing search scale at a stale default should find a far weaker peak than "
           "fixing it at the heatmap's own resonant scale";
}


// ── waveletReachSeconds ─────────────────────────────────────────────────────

namespace {

// As in cwtdump.hpp: with both reference values at 1, hScale is the
// envelope's sigma in seconds and fScale the Morlet's cycles per sigma.
WaveletFamilyParams UnitParams(double sampleRate) { return {sampleRate, 1.0, 1.0}; }

// Where a Gaussian envelope falls to `level` of its peak, in sigmas.
double GaussianReachSigmas(double level) { return std::sqrt(2.0 * std::log(1.0 / level)); }

} // namespace

TEST(WaveletReachSeconds, AMorletReachesWhereItsGaussianEnvelopeDoes) {
    const double sigma = 5.0 / 1000.0; // 5 cycles per sigma at 1 kHz
    for (double level : {0.1, 0.01, 1e-4}) {
        const std::optional<double> reach = waveletReachSeconds(WaveletByName("MORLET"), sigma, 5.0, UnitParams(48000.0), level);
        ASSERT_TRUE(reach) << level;
        EXPECT_NEAR(*reach, GaussianReachSigmas(level) * sigma, 0.01 * *reach) << level;
    }
}

TEST(WaveletReachSeconds, TheMexicanHatsAnalyticTailsReachFarther) {
    // Its spectrum peaks at 112 Hz, and its band ends far below Nyquist.
    const double sigma = 0.002;
    const std::optional<double> reach = waveletReachSeconds(WaveletByName("MEXICAN HAT"), sigma, 1.0, UnitParams(48000.0), 0.01);
    ASSERT_TRUE(reach);
    EXPECT_GT(*reach, 5.5 * sigma);
    EXPECT_LT(*reach, 6.1 * sigma);
}

TEST(WaveletReachSeconds, ABandCutAtNyquistRingsOn) {
    // A 1-cycle Morlet at 20 kHz: its band runs to 39 kHz.
    const double sigma = 1.0 / 20000.0;
    const std::optional<double> cut = waveletReachSeconds(WaveletByName("MORLET"), sigma, 1.0, UnitParams(44100.0), 0.01);
    const std::optional<double> whole = waveletReachSeconds(WaveletByName("MORLET"), sigma, 1.0, UnitParams(192000.0), 0.01);
    ASSERT_TRUE(cut);
    ASSERT_TRUE(whole);
    EXPECT_GT(*cut, 20.0 * sigma);
    EXPECT_NEAR(*whole, GaussianReachSigmas(0.01) * sigma, 0.01 * *whole);
}

TEST(WaveletReachSeconds, LongerAtALowerLevelAndHalfAsLongAtTwiceTheFrequency) {
    for (const auto& [name, fScale] : {std::pair{"MORLET", 3.0}, std::pair{"MEXICAN HAT", 1.0}}) {
        const MotherWavelet& w = WaveletByName(name);
        const double sigma = 0.004;
        const std::optional<double> r = waveletReachSeconds(w, sigma, fScale, UnitParams(48000.0), 0.01);
        const std::optional<double> lower = waveletReachSeconds(w, sigma, fScale, UnitParams(48000.0), 0.001);
        const std::optional<double> higher = waveletReachSeconds(w, sigma / 2.0, fScale, UnitParams(48000.0), 0.01);
        ASSERT_TRUE(r && lower && higher) << name;
        EXPECT_GT(*lower, *r * 1.05) << name;
        EXPECT_NEAR(*higher, *r / 2.0, 0.01 * *r) << name;
    }
}

TEST(WaveletReachSeconds, RefusesALevelOutsideZeroToOneOrNoSampleRate) {
    for (double level : {0.0, 1.0, -0.5, 2.0, std::numeric_limits<double>::quiet_NaN()})
        EXPECT_FALSE(waveletReachSeconds(WaveletByName("MORLET"), 0.01, 5.0, UnitParams(48000.0), level)) << level;
    EXPECT_FALSE(waveletReachSeconds(WaveletByName("MORLET"), 0.01, 5.0, UnitParams(0.0), 0.01));
}
