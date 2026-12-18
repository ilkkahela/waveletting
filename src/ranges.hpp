#pragma once

// ─── Every fixed range in the app, in one place ──────────────────────────────
// These are the numbers to edit. Nothing else in the code hard-codes a limit
// on frequency, wavelet cycles, wavelet scale or display gain.

// Scalogram Y axis, in Hz: the range of human hearing. Fixed -- no key moves
// it, whichever wavelet is selected and however Z/X have tuned it.
inline constexpr double kScalogramMinHz = 20.0;
inline constexpr double kScalogramMaxHz = 20000.0;

// No wavelet goes above this fraction of half the sample rate, because a
// recording holds nothing above half its sample rate and a wavelet up there
// only picks up aliases. 0.95 leaves the full 20 kHz at 44.1 kHz and up; an
// 8 kHz recording tops out at 3800 Hz.
inline constexpr double kMaxNyquistFraction = 0.95;

// Z/X: Morlet cycles per sigma of its envelope. More cycles = sharper pitch,
// blurrier timing. Below ~1 the Morlet stops being a proper wavelet (it
// starts responding to DC).
inline constexpr double kMinCyclesPerSigma = 1.0;
inline constexpr double kMaxCyclesPerSigma = 100.0;

// Longest wavelet the app will build, in seconds, end to end. This is the
// memory dial: feel free to turn it.
//
// Cost: the recording is zero-padded by this much before its FFT, and the
// wavelet itself is this long, so memory and rebuild time grow with
// (seconds x sample rate) however short the recording is. Peak memory of the
// whole app on a 0.5 s, 192 kHz recording, with Z at its limit:
//      2 s   0.7 GB
//      4 s   0.8 GB
//     10 s   1.2 GB
//     40 s   2.8 GB
//
// What it buys: frequency detail at the bottom of the scalogram. The finest
// difference a wavelet can resolve is about 1.27 / kMaxWaveletSeconds Hz
// (0.32 Hz at 4 s), and a row at f Hz can hold at most
// f * kMaxWaveletSeconds / 8 cycles per sigma: at 4 s that is 10 at 20 Hz, 50
// at 100 Hz, and Z's full 100 from 200 Hz up. A row asked for more keeps its
// frequency and uses as many cycles as fit (tuneWaveletToHz in wavelet.hpp).
//
// The floor is 2 s, the length of the startup wavelet; below that the app
// won't compile (see the static_asserts in wav_main.cpp).
inline constexpr double kMaxWaveletSeconds = 4.0;

// A wavelet is drawn and built out to this many sigma either side of its
// center, where a Gaussian envelope is down to 0.03% of its peak.
inline constexpr double kWaveletHalfWidthSigmas = 4.0;

// W/S: wavelet panel display gain.
inline constexpr float kMinDisplayGain = 0.0025f;
inline constexpr float kMaxDisplayGain = 20.0f;

// --cwtdump: default size of the array it writes (--width and --height
// change it), and the default of --cycles, its Morlet's cycles per sigma.
// One is the fewest the app allows, for the sharpest timing: a click spreads
// over about 2.4 periods of each row's own frequency. The price is pitch: a
// steady tone spreads over about half an octave. --cycles trades back.
inline constexpr int kCwtDumpCols = 7680;
inline constexpr int kCwtDumpRows = 4320;
inline constexpr double kCwtDumpCyclesPerSigma = 1.0;

// --cwtdump's cone of influence: near either end of the recording, a row's
// values lie inside it where a click at that end would still read more than
// this fraction of its own peak (waveletReachSeconds in wavelet.hpp). The
// dump lists the cone's width for every row; values inside it are shaped by
// the recording's ends rather than by what it holds.
inline constexpr double kCwtDumpCoiLevel = 0.01;

// --cwtdump zero-pads the recording until every row's response is down to
// this fraction of its peak. The transform is circular, so this is how much
// the recording's end may leak into its start, and its start into its end.
inline constexpr double kCwtDumpPadLevel = 1e-4;

// --cwtdump of an image (wavelet2d.hpp): its scales run from the finest the
// pixel grid holds, whose peak sits at kMaxNyquistFraction of the grid's
// limit (a wavelength of 2 / 0.95 = 2.1 px), up to this fraction of the
// image's shorter side, with this many scales per octave by default
// (--per-octave changes it, within the two limits below). An image whose
// shorter side is under kImageMinSide pixels is refused: the range would
// span less than an octave.
inline constexpr double kImageMaxWavelengthFraction = 0.5;
inline constexpr int kImageScalesPerOctave = 8;
inline constexpr int kMinImageScalesPerOctave = 1;
inline constexpr int kMaxImageScalesPerOctave = 64;
inline constexpr int kImageMinSide = 9;

// The image window's memory. It keeps every scale pooled to about screen
// size, at 8 bytes a point, in at most kImageViewOverviewBytes (pooling
// coarser if it must), and a few scales at full resolution, 12 bytes a pixel,
// in at most kImageViewDetailBytes (at least the one on screen, whatever its
// size). The transform itself needs
// 64 bytes a pixel on top: a 12 MP photo comes to about 1.7 GB in all.
// kImageViewMaxRamFraction of the machine's memory is the most it may plan
// to use; a bigger image is refused (--cwtdump still takes it).
inline constexpr double kImageViewOverviewBytes = 640e6;
inline constexpr double kImageViewDetailBytes = 384e6;
inline constexpr double kImageViewMaxRamFraction = 0.5;

static_assert(0.0 < kScalogramMinHz && kScalogramMinHz < kScalogramMaxHz);
static_assert(0.0 < kImageMaxWavelengthFraction && kImageMaxWavelengthFraction <= 1.0);
static_assert(kMinImageScalesPerOctave >= 1 && kMinImageScalesPerOctave <= kImageScalesPerOctave
              && kImageScalesPerOctave <= kMaxImageScalesPerOctave);
static_assert(kImageMinSide * kImageMaxWavelengthFraction >= 2.0 * 2.0 / kMaxNyquistFraction,
              "kImageMinSide must leave at least an octave of scales");
static_assert(kImageViewOverviewBytes > 0 && kImageViewDetailBytes > 0);
static_assert(0.0 < kImageViewMaxRamFraction && kImageViewMaxRamFraction < 1.0);
static_assert(0.0 < kMaxNyquistFraction && kMaxNyquistFraction < 1.0);
static_assert(0.0 < kMinCyclesPerSigma && kMinCyclesPerSigma < kMaxCyclesPerSigma);
static_assert(kMaxWaveletSeconds / (2.0 * kWaveletHalfWidthSigmas) * kScalogramMinHz >= kMinCyclesPerSigma,
              "kMaxWaveletSeconds is too short to fit a proper wavelet at kScalogramMinHz");
static_assert(0.0f < kMinDisplayGain && kMinDisplayGain < kMaxDisplayGain);
static_assert(kCwtDumpCols >= 1 && kCwtDumpRows >= 2);
static_assert(kMinCyclesPerSigma <= kCwtDumpCyclesPerSigma && kCwtDumpCyclesPerSigma <= kMaxCyclesPerSigma);
static_assert(0.0 < kCwtDumpPadLevel && kCwtDumpPadLevel < kCwtDumpCoiLevel && kCwtDumpCoiLevel < 1.0);

// ─── Derived from the above ──────────────────────────────────────────────────

struct HzRange { double lo, hi; };

// The scalogram's range for a recording at `sampleRate`: the constants above,
// with the top lowered where the sample rate can't reach it. The bottom only
// gives way for sample rates so low (under ~84 Hz) that the two would
// otherwise meet, so lo < hi always holds.
inline constexpr HzRange scalogramHzRange(double sampleRate) {
    const double nyquistCap = kMaxNyquistFraction * 0.5 * sampleRate;
    const double hi = nyquistCap < kScalogramMaxHz ? nyquistCap : kScalogramMaxHz;
    const double lo = kScalogramMinHz < 0.5 * hi ? kScalogramMinHz : 0.5 * hi;
    return {lo, hi};
}
