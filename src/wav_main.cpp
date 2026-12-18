#include <SDL3/SDL.h>
#include "wav_reader.hpp"
#include "waveform_render.hpp"
#include "wavelet.hpp"
#include "mother_wavelet.hpp"
#include "heat_color.hpp"
#include "plot_colors.hpp"
#include "panel_layout.hpp"
#include "settle_timer.hpp"
#include "concurrency_limits.hpp"
#include "cwtdump_command.hpp"
#include "image_main.hpp"
#include "ranges.hpp"
#include "ui_style.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <format>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/task_arena.h>
#include <oneapi/tbb/task_scheduler_observer.h>

// ─── Data structures ──────────────────────────────────────────────────────────
// Mother-wavelet *families themselves* live behind the MotherWavelet
// interface (mother_wavelet.hpp) and the registry it exposes
// (motherWavelets()) -- see that header's own comment. `waveletFamily`
// below is an index into that registry, not a fixed enum: the app's Space
// key cycles through whatever's registered (two built-ins, from
// mother_wavelets.cpp, plus any third-party ones linked in), and every
// Z/X/search/scalogram call site drives the selected one generically
// through the interface.

// A GRID-mode panel is either a line-plot Series (ys/pyramid set -- MORLET
// WAVELET, INPUT) or a panel that draws itself some other way (ys left
// null -- the CONVOLUTION BAND panel, a color-coded texture; see its own
// section further down). Either way it still gets a slot in `series` so it
// participates in the shared panel-count/label/legend machinery below.
struct Series {
    std::string name;
    SDL_Color   color;
    const std::vector<float>* ys = nullptr;      // display samples, normalized to peak 1; null if this panel draws itself
    const WaveformPyramid*    pyramid = nullptr; // built from the same buffer as `ys`
    // 0 => drawSeries uses the shared `sampleRate`; otherwise this instead
    // -- for a `ys` buffer that isn't sampled at the recording's own rate
    // (e.g. the WAVELET panel's 2x-oversampled display copy, or the
    // fixed-resolution convolution-band-derived line panels, whose
    // kConvBandCols points span the whole recording's duration regardless
    // of its real sample rate).
    double sampleRateOverride = 0.0;
    // Skip the zoomed-out min/max envelope mode entirely and always draw
    // the continuous line, regardless of samples-per-column -- see
    // drawWaveform's own comment for why a caller would want this.
    bool forceLine = false;
};

// ─── Text ─────────────────────────────────────────────────────────────────────

// kTextColor and kUiTextScale come from ui_style.hpp, shared with the image
// window.

// ─── Legend ───────────────────────────────────────────────────────────────────

// Only lists series that actually draw as an overlaid line (ys != null) --
// a self-drawing panel like CONVOLUTION BAND has nothing to overlay in
// OVERLAY mode (drawSeries skips it there too, see its own comment), so
// listing it in the legend would advertise a trace that isn't on screen.
static void drawLegend(SDL_Renderer* r, const std::vector<Series>& series) {
    constexpr float ch = SDL_DEBUG_TEXT_FONT_CHARACTER_SIZE * kUiTextScale;
    constexpr float pad = 6.0f, dot = 10.0f, gap = 4.0f;
    const float lineH = ch + pad * 2.0f;
    float maxLW = 0;
    int   shown = 0;
    for (const auto& s : series) {
        if (!s.ys) continue;
        maxLW = std::max(maxLW, (float)s.name.size() * ch);
        ++shown;
    }
    float bw = pad*2 + dot + gap + maxLW + pad;
    float bh = lineH * (float)shown + pad;

    SDL_FRect bg{pad, pad, bw, bh};
    SDL_SetRenderDrawColor(r, 15, 15, 30, 210);
    SDL_RenderFillRect(r, &bg);
    SDL_SetRenderDrawColor(r, 80, 80, 120, 200);
    SDL_RenderRect(r, &bg);

    int row = 0;
    for (const auto& s : series) {
        if (!s.ys) continue;
        float y = pad*2.0f + (float)row * lineH + (lineH - ch) * 0.5f;
        ++row;
        SDL_FRect d{pad*2, y + (ch-dot)*0.5f, dot, dot};
        SDL_SetRenderDrawColor(r, s.color.r, s.color.g, s.color.b, 255);
        SDL_RenderFillRect(r, &d);
        SDL_SetRenderDrawColor(r, kTextColor.r, kTextColor.g, kTextColor.b, kTextColor.a);
        SDL_SetRenderScale(r, kUiTextScale, kUiTextScale);
        SDL_RenderDebugText(r, (pad*2+dot+gap) / kUiTextScale, y / kUiTextScale, s.name.c_str());
        SDL_SetRenderScale(r, 1.0f, 1.0f);
    }
}

// ─── Time axis (seconds-based, unlike the hourly BTC axis) ────────────────────

static std::string fmtTime(double seconds) {
    bool neg = seconds < 0.0;
    if (neg) seconds = -seconds;
    int mins = (int)(seconds / 60.0);
    double secs = seconds - mins * 60.0;
    char buf[32];
    snprintf(buf, sizeof(buf), "%s%02d:%06.3f", neg ? "-" : "", mins, secs);
    return buf;
}

// ─── Main ─────────────────────────────────────────────────────────────────────

int main(int argc, char* argv[]) {
    if (wantsCwtDump(argc, argv)) return runCwtDumpCommand(argc, argv); // no window: see cwtdump_command.hpp
    if (argc < 2 || std::string_view(argv[1]) == "-h" || std::string_view(argv[1]) == "--help") {
        std::fprintf(argc < 2 ? stderr : stdout,
            "usage: %s <file.wav | image>\n"
            "       %s --cwtdump <file.wav> -o <file.cwt> [--width W] [--height H]\n"
            "                [--wavelet morlet|mexican-hat] [--cycles C]\n"
            "       %s --cwtdump <image> -o <file.cwt> [--per-octave N]\n"
            "\n"
            "Opens a WAV file (8/16/24/32-bit PCM or 32-bit float, any channel count)\n"
            "in the CWT explorer. Try one of the bundled test signals, e.g.\n"
            "  %s samples/50to880chirp.wav\n"
            "An image (PNG, JPEG, BMP, GIF, QOI, ...) opens in the image explorer\n"
            "instead: its 2D wavelet transform, a scale at a time, e.g.\n"
            "  %s samples/blobs.png\n"
            "Press F1 in the window for the list of controls.\n"
            "\n"
            "--cwtdump opens no window: it writes the scalogram as a NumPy array of\n"
            "complex64, plus a list of its frequencies and times, into one\n"
            "zstd-compressed tar. Progress goes to stderr. --width (time) and --height\n"
            "(frequency) set its size, by default %d x %d. --wavelet picks the wavelet,\n"
            "Morlet by default; --cycles sets the Morlet's cycles per sigma, %g to %g:\n"
            "more is sharper in pitch, blurrier in time (default %g, the sharpest timing).\n"
            "\n"
            "Given an image (PNG, JPEG, BMP, GIF, QOI, ...), --cwtdump writes its 2D\n"
            "monogenic Mexican hat transform instead: float32 e, o1, o2 for every pixel\n"
            "at every scale, from 2.1 px to half the shorter side, %d scales per octave\n"
            "unless --per-octave says otherwise (%d to %d).\n",
            argv[0], argv[0], argv[0], argv[0], argv[0], kCwtDumpCols, kCwtDumpRows, kMinCyclesPerSigma, kMaxCyclesPerSigma,
            kCwtDumpCyclesPerSigma, kImageScalesPerOctave, kMinImageScalesPerOctave, kMaxImageScalesPerOctave);
        return argc < 2 ? 2 : 0;
    }
    const std::string wav_path = argv[1];
    // Anything but a WAV file is tried as an image (image_main.hpp), by its
    // first bytes, not its name. A file that won't open is left to the WAV
    // reader's own error.
    bool isWav = true;
    try { isWav = looksLikeWav(wav_path); } catch (const std::runtime_error&) {}
    if (!isWav) return runImageViewer(wav_path);

    wav::WavData wd;
    try { wav::WavReader reader; wd = reader.read(wav_path); }
    catch (const std::exception& e) { SDL_Log("WAV error: %s", e.what()); return 1; }

    if (wd.frameCount() == 0) { SDL_Log("No samples"); return 1; }

    // Downmix to mono: a single time series (like a price line), regardless of
    // how many channels the file has, rather than overlaid per-channel traces.
    std::vector<float> mono(wd.frameCount());
    for (size_t i = 0; i < mono.size(); ++i) {
        float sum = 0.0f;
        for (uint16_t c = 0; c < wd.numChannels; ++c) sum += wd.channels[c][i];
        mono[i] = sum / (float)wd.numChannels;
    }

    const double sampleRate = wd.sampleRate;
    const double duration   = wd.durationSeconds();

    // Raw (un-normalized) mono samples, kept around so the wavelet/
    // convolution can be recomputed from the true signal whenever the
    // wavelet's shape changes (Z/X/O below) -- `mono` itself gets
    // peak-normalized for display right below and shouldn't be reused for
    // math afterward.
    std::vector<float> monoRaw = mono;

    auto normalizeToPeak = [](std::vector<float>& v) {
        float peak = 0.0f;
        for (float x : v) peak = std::max(peak, std::fabs(x));
        if (peak < 1e-9f) return;
        for (float& x : v) x /= peak;
    };
    normalizeToPeak(mono);
    WaveformPyramid monoPyramid = buildPyramid(mono);

    // The other two panels: the mother wavelet itself, and its convolution
    // against the input. Space (see the key handler below) cycles which
    // *family* the mother wavelet comes from -- Morlet (a Gaussian-
    // enveloped cosine) or Mexican Hat (the Ricker wavelet, a Gaussian's
    // negative second derivative) -- and the wavelet has up to two shape
    // parameters plus a display-only gain:
    //   - horizScale: the wavelet's *scale* in the proper CWT
    //     sense -- a true dilation psi_s(t) = psi(t/s). For Morlet this
    //     widens the Gaussian envelope (sigmaT = kBaseSigmaSeconds *
    //     horizScale) AND divides the inner sine's frequency by the same
    //     factor (see dilatedOscillatorF0 in wavelet.hpp), so the number of cycles
    //     under the envelope stays constant; for Mexican Hat it widens the
    //     same way (sigmaT = kBaseSigmaSeconds * horizScale). No key dials
    //     it directly: this is the CWT scalogram's Y-axis further down,
    //     which shows every scale at once and, on hover, any one of them.
    //     The 'O' search sets it.
    //   - freqScale (Z/X keys): a reference frequency, meaningful for
    //     Morlet only (oscillatorF0 = kMorletF0Hz * freqScale at
    //     horizScale == 1), independent of horizScale, akin to picking a
    //     mother wavelet's center frequency before sweeping scale over it:
    //     the cosine carrier inside the Gaussian envelope. Z raises it, X
    //     lowers it. Mexican Hat is a fixed shape with no parameter of its
    //     own, so Z/X do nothing while it's active (see the key handler
    //     below).
    //   Z/X (Morlet), 'O' or a Space family switch requires
    //   redoing the FFT convolution over the whole recording, so key
    //   presses only set a *target*; the actual recompute is debounced
    //   until the values settle (see kHorizSettleSeconds below), the same
    //   "wait for settled, then redo the expensive pass" pattern the
    //   pan/zoom high-res texture already uses further down. A freqScale or
    //   family change also restarts the scalogram build (see "CWT
    //   scalogram" below) since either redefines the whole family being
    //   swept; a horizScale-only change doesn't, since the scalogram
    //   already covers every scale. Neither moves the scalogram's
    //   frequency range: there, freqScale only sets the cycles per sigma.
    //   - vertGain (W/S keys): a pure display multiplier on the peak-
    //     normalized wavelet curve -- doesn't touch the kernel used for
    //     convolution, so it's applied immediately (no reconvolution) and
    //     only changes how tall the middle panel draws.
    constexpr double kMorletF0Hz        = 20.0;  // oscillator frequency at freqScale == horizScale == 1 -- kept low/simple by default; Z/X still explore up from here
    constexpr double kMorletCycles      = 5.0;   // cycles-per-sigma baseline, used only to derive...
    constexpr double kBaseSigmaSeconds  = kMorletCycles / kMorletF0Hz; // ...envelope width at horizScale == 1.0
    constexpr double kScaleStep         = 1.15;
    // Every limit below comes from ranges.hpp -- that's the file to edit.
    //
    // Z/X's freqScale multiplies kMorletCycles, so its range is the
    // cycles-per-sigma range over that baseline.
    constexpr double kFreqScaleMin      = kMinCyclesPerSigma / kMorletCycles;
    constexpr double kFreqScaleMax      = kMaxCyclesPerSigma / kMorletCycles;
    static_assert(kFreqScaleMin <= 1.0 && 1.0 <= kFreqScaleMax, "the startup wavelet must be inside the Z/X range");
    // The scalogram's frequency range: fixed, apart from a low sample rate
    // pulling the top down. Rows are laid out in Hz between these two and
    // each row's wavelet is tuned to its Hz (tuneToHz below), so
    // neither Z/X nor the wavelet family can move either edge. It used to be
    // the other way round -- a fixed hScale range, whose Hz slid with
    // freqScale: 16 presses of X took the top from 8000 Hz down to 800, Z
    // took it past half the sample rate into aliases, and Mexican Hat never
    // got above 360 Hz.
    const HzRange hzRange = scalogramHzRange(sampleRate);
    // Widest hScale any kernel can be built at: kMaxWaveletSeconds as a
    // multiple of the startup width. The recording's FFT is padded for this
    // one (see monoRawSpectrum), so nothing may exceed it.
    constexpr double kMaxKernelScale    = kMaxWaveletSeconds / (2.0 * kWaveletHalfWidthSigmas * kBaseSigmaSeconds);
    static_assert(kMaxKernelScale >= 1.0, "the startup wavelet must fit in kMaxWaveletSeconds");

    // The CWT scalogram's scale axis has two display modes, toggled by 'L'
    // (see heatmapLogAxis below): the classic log(scale) a CWT scalogram
    // conventionally uses (the default) or frequency-linear. Both funnel
    // through hzToAxis/axisToHz below, so every other consumer
    // (resetHeatmapView, the row grid, hover lookups, the texture blit,
    // tick labels, ...) is written once, against whichever mode is
    // currently selected, rather than duplicated per mode.
    //
    // Logarithmic (the default): equal screen space for equal *ratios* of
    // frequency, i.e. every octave gets the same height -- how pitch is
    // heard, and ten octaves fit between 20 Hz and 20 kHz. A narrowband
    // recording (a test tone, a chirp confined to a few hundred Hz) still
    // gets a fair share of the screen rather than being squeezed into a
    // sliver at one edge.
    //
    // Frequency-linear: position is linear in Hz, so a linear frequency
    // sweep in the recording traces a straight diagonal across the
    // scalogram, the way a normal linear-frequency spectrogram would -- at
    // the cost of the bottom 2 kHz, where most musical notes are, getting a
    // tenth of the height. (Linear in hScale instead would bow that same
    // sweep into a hyperbola, since frequency goes as 1/hScale.)
    bool heatmapLogAxis = true; // 'L' toggles -- see the key handler below

    // Phase colorway: carrier-relative residual (this project's default,
    // stable-hue-at-a-match, horizontal-stripe convention) vs. raw absolute
    // phase (the pywavelet/matplotlib convention, fast vertical rainbow
    // stripes -- see docs/phase.md). 'H' toggles; affects both the scalogram
    // and the CONVOLUTION BAND panel, since both are colored by
    // computeHeatmapRow's/computeConvResult's outPhase. No effect on
    // magnitude/brightness, only on hue -- see the key handler below.
    bool heatmapAbsolutePhase = false;

    // Scalogram magnitude scale (see CwtNorm in wavelet.hpp): Amplitude
    // (default) divides each row by its own gain at its reference frequency,
    // so equally loud tones draw equally bright ridges wherever they sit --
    // samples/80hz_abrupt_700hz.wav's two halves, at identical amplitude,
    // come out alike instead of the 700 Hz half ~3x fainter -- and the hover
    // readout's mag= is the tone's amplitude in sample units. Energy is
    // pywavelet's unit-L2 convention, flat for white noise. 'N' toggles.
    // Scalogram only: the CONVOLUTION BAND and AMPLITUDE panels show a
    // single scale normalized to its own peak, so a per-scale constant
    // can't change them.
    bool heatmapAmplitudeNorm = true;

    // Hz -> axis position: 0 at hzRange.hi (top) ... axisRange() at
    // hzRange.lo (bottom), monotonic either way, so it drops straight into
    // the same toSX/toWX affine pan/zoom machinery every other axis here
    // already uses. Built on wavelet.hpp's own scaleToAxis/axisToScale/
    // scaleAxisRange (pure functions, unit-tested there), fed the *relative*
    // scale hzRange.hi / Hz: 1 at the top edge, whatever the wavelet. They
    // read heatmapLogAxis fresh on every call, so 'L' takes effect
    // immediately without these needing to be rebuilt. axisToHz clamps into
    // hzRange.
    const double maxRelScale = hzRange.hi / hzRange.lo;
    auto axisRange = [&]() { return ::scaleAxisRange(1.0, maxRelScale, heatmapLogAxis); };
    auto hzToAxis  = [&](double hz) { return ::scaleToAxis(hzRange.hi / hz, 1.0, heatmapLogAxis); };
    auto axisToHz  = [&](double a) { return hzRange.hi / ::axisToScale(a, 1.0, maxRelScale, heatmapLogAxis); };

    // One-time forward transform of the whole recording, reused by every
    // convolution for the rest of the run -- every Z/X edit, every
    // heatmap row, every search candidate -- instead of each one redundantly
    // re-transforming the same multi-million-sample signal the way the old
    // convolveSame did on every single call. See SharedSignalSpectrum /
    // convolveShared in wavelet.hpp. Sized for the widest kernel this app
    // can ever build across *every* family: hScale == kMaxKernelScale at the
    // display kernel's +/-4 sigma, which covers Morlet and Mexican Hat
    // alike (both scale sigmaT = kBaseSigmaSeconds * horizScale);
    // buildEnergyNormalizedKernel's tighter +/-3 sigma, used for the
    // heatmap/search kernels below, is always narrower still.
    // convolveShared (wavelet.hpp) trusts fftSize here to already be big
    // enough for whatever kernel it's handed and copies straight into a
    // same-sized scratch buffer with no bounds check -- if a family with a
    // wider worst-case kernel is ever added, this must grow to match.
    SharedSignalSpectrum monoRawSpectrum;
    {
        double maxSigmaT     = kBaseSigmaSeconds * kMaxKernelScale;
        long   maxHalf       = (long)std::llround(kWaveletHalfWidthSigmas * maxSigmaT * sampleRate);
        // Taper monoRaw's own edges before it's ever convolved against
        // anything: sees a gentle fade-to-silence at the recording's true
        // boundary instead of an abrupt one -- see applyHannEdgeTaper's own
        // comment (wavelet.hpp) for why that matters (the CWT's cone of
        // influence). Must happen before prepare() below, which caches an
        // FFT of monoRaw as it stands at that call -- tapering after would
        // leave the cached spectrum built from the untapered signal.
        //
        // Deliberately NOT just maxHalf (the widest kernel this app can ever
        // build, across every family, at kMaxKernelScale -- the most
        // extreme case, not a typical one): applyHannEdgeTaper
        // already clamps its own request to n/2 per edge, and for anything
        // shorter than kMaxWaveletSeconds (every fixture .wav in this
        // repo), that clamp bites immediately and the two
        // edges' ramps meet exactly at the file's center sample. The
        // "taper" then silently becomes a full-length raised-cosine window
        // over the *entire* recording rather than an edge treatment, which
        // is what broke the CONVOLUTION BAND/AMPLITUDE panels: they
        // self-normalize to their own single-scale trace's own peak (see
        // convBandMax/bandPeak below), so that artificial whole-file hump
        // becomes the dominant feature they display -- one bump near the
        // center, fading to near-zero at both true edges regardless of
        // where the real correlation actually is. (The CWT scalogram
        // doesn't show this because heatmapMax normalizes across the
        // *entire* grid, not per row -- a uniform envelope shared by every
        // row barely dents the relative contrast the color mapping shows.)
        // Capping to a bounded fraction of the recording instead guarantees
        // a solid, completely untouched core survives on any file length,
        // at the cost of leaving kernels wider than that reduced taper
        // (the bottom scalogram rows on a short recording)
        // genuinely boundary-limited -- no amount of edge tapering fixes a
        // kernel wider than the recording itself; that's a hard cone-of-
        // influence limit, not something preprocessing can paper over (see
        // the Torrence & Compo "mask it, don't pretend to fix it" approach
        // for that regime).
        long taperCap = (long)(monoRaw.size() / 10); // never taper more than ~10% of the recording from each edge
        applyHannEdgeTaper(monoRaw, (size_t)std::min(maxHalf, taperCap));
        monoRawSpectrum.prepare(monoRaw, (size_t)(2 * maxHalf + 1));
    }

    // Caps concurrent kernel convolutions against monoRawSpectrum regardless
    // of how many cores are available -- shared by the 'O' search
    // (evalCandidatesParallel below) and the heatmap build (heatmapBuildJob
    // further down). Each one owns thread_local FFT scratch sized to the
    // recording (see convolveShared in wavelet.hpp), so peak memory while
    // either is running is roughly this many buffer-sets at once; defaulting
    // to every core (hardware_concurrency()) is what was actually driving the
    // OOM, not the buffer size itself. Fixed at 10 (not tied to
    // kHeatmapRowsFine below) -- raising the row count for more resolution
    // now just means more sequential batches of up to this many rows at
    // once, i.e. a proportionally longer build, rather than also raising
    // this ceiling to compensate (still bounded by hardware_concurrency()-1
    // below on anything smaller, same as before).
    //
    // Also deliberately leaves at least one core free for the main/render
    // thread: Z/X already update the WAVELET panel synchronously and
    // instantly (see rebuildWaveletDisplayOnly below), with the actual
    // whole-recording convolution/heatmap rebuild running on its own
    // background thread so keypresses never wait on it directly -- but a
    // TBB arena saturating *every* hardware thread still starves the main
    // thread of CPU time under the OS scheduler, which reintroduces the
    // same "editing feels blocked by computation" stutter through the back
    // door. Reserving one core keeps that main thread schedulable even
    // while the heatmap/search's TBB workers are maxed out, so key handling
    // and frame pacing stay responsive throughout a build -- the build
    // itself just takes a little longer. hardware_concurrency() can return
    // 0 if it's indeterminate; the max(1, ...) below falls back to
    // single-threaded rather than requesting an invalid 0/negative max
    // concurrency from a TBB task_arena in that case.
    const int kMaxParallelConvolutions = maxParallelConvolutions(std::thread::hardware_concurrency());

    double horizScale       = 1.0; // currently-applied CWT scale (envelope width + inverse frequency)
    double horizScaleTarget = 1.0; // where 'O' wants it (debounced), kept under the top frequency on Z/Space
    double freqScale        = 1.0; // currently-applied Morlet reference frequency
    double freqScaleTarget  = 1.0; // where Z/X presses want it (debounced), while family == Morlet
    float  vertGain          = 1.0f;

    // Which mother-wavelet family is active -- an index into motherWavelets()
    // (mother_wavelet.hpp), not a fixed enum, so any family registered
    // there -- the two built-ins from mother_wavelets.cpp, or a
    // third-party one linked in alongside them -- is a valid value; Space
    // cycles through all of them generically (see the key handler below).
    // The built-ins' indices are looked up by name() below rather
    // than assumed, since registration order is only guaranteed within one
    // .cpp's own static-init order (see motherWavelets()'s own comment).
    int waveletFamily = 0;

    // Looks up a built-in family's registry index by its name() -- used
    // just below to give the families this file special-cases (Morlet's
    // search shortcut) a stable handle, without assuming anything about
    // registration order. Falls back to index 0 if a name isn't found
    // (shouldn't happen for the built-ins, which mother_wavelets.cpp
    // always registers).
    auto familyIndexByName = [](const char* wantedName) -> int {
        const auto& fams = motherWavelets();
        for (size_t i = 0; i < fams.size(); ++i)
            if (std::string_view(fams[i]->name()) == wantedName) return (int)i;
        return 0;
    };
    const int kMorletFamily = familyIndexByName("MORLET"); // Morlet gets a search shortcut, see hasH below
    waveletFamily = kMorletFamily; // startup default

    // Bundles the app-level constants every MotherWavelet's build()/
    // referenceCarrierHz() needs explicitly -- it has no captured/mutable
    // state of its own, which is what makes it independently
    // unit-testable (see mother_wavelet.hpp's own comment on
    // WaveletFamilyParams). Built once here; every wrapper below just
    // forwards to it.
    const WaveletFamilyParams familyParams{sampleRate, kMorletF0Hz, kBaseSigmaSeconds};

    auto familyName = [](int family) { return motherWavelets()[family]->name(); };

    // The reference oscillator frequency the PHASE panel measures deviation
    // against (see computeConvResult below). Thin wrapper dispatching
    // through the selected family's own MotherWavelet::referenceCarrierHz.
    auto referenceCarrierHz = [&](int family, double hScale, double fScale) {
        return motherWavelets()[family]->referenceCarrierHz(hScale, fScale, familyParams);
    };

    // The frequency a wavelet sits at, as every readout shows it. Works for
    // any family: Morlet's carrier, Mexican Hat's spectral peak.
    auto hzLabel = [&](int family, double hScale, double fScale) -> std::string {
        const double hz = referenceCarrierHz(family, hScale, fScale);
        return hz < 10.0 ? std::format("{:.1f}Hz", hz) : std::format("{:.0f}Hz", hz);
    };

    // Thin wrapper around wavelet.hpp's own tuneWaveletToHz (a pure function,
    // unit-tested there): the (hScale, fScale) that puts `family` at `hz`
    // within kMaxKernelScale.
    auto tuneToHz = [&](int family, double hz, double fScale) {
        return ::tuneWaveletToHz(*motherWavelets()[family], hz, fScale, kMaxKernelScale, familyParams);
    };

    // Keeps the live wavelet from going above the scalogram's top frequency
    // when Z or Space raises its frequency at a given hScale.
    auto clampWaveletScale = [&](int family, double hScale, double fScale) {
        return std::clamp(hScale, tuneToHz(family, hzRange.hi, fScale).hScale, kMaxKernelScale);
    };

    // Builds a mother-wavelet kernel for whichever family is requested --
    // dispatches through the registry (mother_wavelet.hpp) rather than a
    // switch, so every kernel-building call site below
    // (rebuildWaveletDisplayOnly, buildEnergyNormalizedKernel, the scalogram
    // hover overlay) works unchanged for any registered family. `fScale` is
    // the reference-frequency multiplier for families where
    // hasFrequencyParam() is true (freqScale/freqScaleTarget); ignored
    // otherwise.
    // `sampleRateOverride` (0 => use the real `sampleRate`) lets a caller ask
    // for a *display-only* kernel sampled denser than the recording's own
    // rate -- passing e.g. 2x here builds the exact same analytic shape at
    // twice the point density (not a linearly-interpolated stand-in), used
    // by the WAVELET panel's own display copy further down. Never pass
    // anything but 0 for a kernel that's actually going to be convolved
    // against monoRawSpectrum -- that one has to stay at the recording's
    // real rate to mean anything as an FFT kernel.
    auto buildMotherWavelet = [&](int family, double hScale, double fScale,
                                   double sigmaMultiple = 4.0,
                                   double sampleRateOverride = 0.0) -> std::vector<float> {
        return motherWavelets()[family]->build(hScale, fScale, familyParams, sigmaMultiple, sampleRateOverride);
    };

    // The live wavelet's shape, for the WAVELET panel only (peak exactly 1.0
    // by construction): built at 2x the recording's real sample rate (see
    // buildMotherWavelet's sampleRateOverride) -- the exact same analytic
    // shape at twice the point density, not a linearly-interpolated
    // stand-in. The panel is forced into line-only mode (see the WAVELET
    // Series entry further down), where a denser point cloud traces the
    // true curve more faithfully. No convolution uses it: the band comes
    // from computeConvResult below.
    std::vector<float> morletUnit2x;
    std::vector<float> morlet;     // display copy: morletUnit2x * vertGain
    WaveformPyramid morletPyramid;
    // The Hilbert/quadrature part: morletUnit2x extended to its complex
    // analytic version (see makeAnalyticWavelet in wavelet.hpp), keeping just the imaginary half. Same length and
    // sample rate as morletUnit2x by construction (makeAnalyticWavelet's
    // contract: out.size() == in.size()), so it overlays directly on the
    // WAVELET panel using the exact same time axis as `morlet` itself --
    // this is literally the 90-degree-phase-shifted twin the real part
    // gets paired with before any convolution/magnitude/phase math runs on
    // it, made visible instead of only ever existing mid-computation.
    std::vector<float> morletHilbert2x;
    std::vector<float> morletHilbert;     // display copy: morletHilbert2x * vertGain
    WaveformPyramid morletHilbertPyramid;

    // CONVOLUTION BAND panel data: the wavelet's convolution against the
    // whole recording, at the app's live (hScale, fScale), reduced to
    // kConvBandCols columns of (magnitude, carrier-relative phase residual)
    // -- exactly one row of what the CWT scalogram computes per scale (see
    // computeHeatmapRow in wavelet.hpp's caller below), just at this one
    // live scale instead of a sweep, and drawn as a horizontal color-coded
    // texture (same green/yellow/violet-by-phase, dark-floor-to-white-by-
    // magnitude coloring as the scalogram -- see bandColorAt further down)
    // rather than a wiggly line. Magnitude is un-normalized (raw |c|); the
    // texture-upload step normalizes against convBandMax the same way the
    // scalogram normalizes against heatmapMax.
    constexpr int kConvBandCols = 1024;
    // Panel index of the CONVOLUTION BAND entry within `series` -- named
    // rather than assumed to be numSeries-1 (the last panel), since the
    // AMPLITUDE/PHASE line panels further down (see their own comment)
    // are appended *after* it.
    constexpr int kConvBandPanelIndex = 2;
    std::vector<float> convBandMag, convBandPhase;
    float convBandMax = 0.0f;
    // Display-normalized copies of whichever band source is currently
    // shown (see bandShown) -- magnitude peak-normalized to [0,1], phase
    // to [-1,1] (matching every other panel's normalize-to-1 convention).
    // Feed the AMPLITUDE/PHASE line panels below as real line traces of
    // the same data the color band shows; rebuilt alongside the band's
    // own texture, on the same convBandTexDirty trigger (including the
    // scalogram-hover swap), so hovering the scalogram previews there too.
    std::vector<float> convBandMagNorm, convBandPhaseNorm;
    WaveformPyramid convBandMagNormPyramid, convBandPhaseNormPyramid;

    // Scalogram rows, the band below and the 'O' search all use wavelets cut
    // at +/-this many sigma (rather than the +/-4 the on-screen wavelet trace
    // is drawn to) wherever they build one in the time domain: that only ever
    // feeds an amplitude estimate, so it's fine to cut the near-zero tail off
    // earlier. Both built-in families' rows come from their closed-form
    // response instead, which has no tail to cut (see
    // computeHeatmapRowBandLimited in wavelet.hpp).
    constexpr double kAmplitudeKernelSigma = 3.0; // envelope ~1.1% of peak here, vs ~0.03% at 4 sigma (Morlet only)

    // The band is literally one scalogram row, computed by the same function
    // the scalogram's rows are, so the left panels always agree with the row
    // being hovered. Energy units, whatever 'N' says: the panels normalize to
    // their own peak, so a per-row constant can't change them. Writes into
    // whatever outBandMag/outBandPhase it's given rather than the live
    // convBandMag/convBandPhase directly, so the same function serves both
    // the one-off synchronous startup build below and the background jobs
    // further down (which write into staging buffers instead -- see "Async
    // convolution recompute").
    auto computeConvResult = [&](int family, double hScale, double fScale,
                                  std::vector<float>& outBandMag, std::vector<float>& outBandPhase) {
        ::computeHeatmapRow(monoRawSpectrum, *motherWavelets()[family], hScale, fScale, kConvBandCols, familyParams,
                             kAmplitudeKernelSigma, outBandMag, outBandPhase, heatmapAbsolutePhase, CwtNorm::Energy);
    };
    auto bandPeak = [](const std::vector<float>& mag) {
        float m = 0.0f;
        for (float v : mag) m = std::max(m, v);
        return m;
    };
    // Cheap: re-applies the display gain to the already-computed
    // morletUnit2x/morletHilbert2x (see their declarations above) and
    // rebuilds their (tiny, ~thousands-of-samples) pyramids -- no
    // reconvolution/re-transform needed, safe to call on every keypress
    // (including a pure W/S gain change, which touches neither buffer).
    auto applyVertGain = [&]() {
        morlet.resize(morletUnit2x.size());
        for (size_t i = 0; i < morletUnit2x.size(); ++i) morlet[i] = morletUnit2x[i] * vertGain;
        morletPyramid = buildPyramid(morlet);

        morletHilbert.resize(morletHilbert2x.size());
        for (size_t i = 0; i < morletHilbert2x.size(); ++i) morletHilbert[i] = morletHilbert2x[i] * vertGain;
        morletHilbertPyramid = buildPyramid(morletHilbert);
    };
    // Rebuilds morletUnit2x AND its Hilbert/quadrature twin morletHilbert2x
    // together -- every call site needs both before applyVertGain scales
    // them to the current gain. Kept separate from applyVertGain itself
    // (rather than folded in there): this does a real FFT
    // (makeAnalyticWavelet), so it only runs when the kernel's actual shape
    // changes, not on every cheap gain-only (W/S) press.
    auto rebuildMorletUnit2x = [&](int family, double hScale, double fScale) {
        morletUnit2x = buildMotherWavelet(family, hScale, fScale, 4.0, sampleRate * 2.0);
        std::vector<Complex> analytic2x = makeAnalyticWavelet(morletUnit2x);
        morletHilbert2x.resize(analytic2x.size());
        for (size_t i = 0; i < analytic2x.size(); ++i) morletHilbert2x[i] = analytic2x[i].imag();
    };
    // Another cheap counterpart, this one for Z/X: rebuilds just the
    // kernel (microseconds, even at the widest scale -- it's the *signal*
    // convolution that costs real time, not generating a few-thousand-sample
    // Gaussian-cosine) and its tiny pyramid, without touching convBandMag/
    // convBandPhase at all. Called synchronously on every Z/X press (see
    // waveletDirty
    // below) so the top panel's wavelet trace tracks the keys instantly
    // instead of sitting frozen on the old shape until the debounced,
    // whole-recording requestConvBuild below finishes -- that's what made
    // editing the basis function feel like it was blocking on the
    // convolution/heatmap, even though input handling itself never blocked.
    auto rebuildWaveletDisplayOnly = [&](int family, double hScale, double fScale) {
        rebuildMorletUnit2x(family, hScale, fScale);
        applyVertGain();
    };
    // Synchronous end-to-end rebuild (kernel + convolution band + pyramid)
    // -- used only for the one-time initial build below, before the window
    // (and so the background-thread machinery further down) exists. Every
    // *subsequent* Z/X-triggered rebuild goes through requestConvBuild
    // instead, which runs computeConvResult on a background thread so the
    // render loop never blocks on it.
    auto rebuildWaveletAndConv = [&](int family, double hScale, double fScale) {
        computeConvResult(family, hScale, fScale, convBandMag, convBandPhase);
        convBandMax = bandPeak(convBandMag);
        rebuildWaveletDisplayOnly(family, hScale, fScale);
    };
    rebuildWaveletAndConv(waveletFamily, horizScale, freqScale);

    // ── Async convolution recompute ─────────────────────────────────────────────
    // Z/X change the wavelet's shape, which needs a fresh FFT
    // convolution over the *entire* recording -- real wall-clock time (up
    // to ~1s at the widest scales). Running that on the main thread would
    // freeze panning/zooming/further key presses for however long it takes,
    // so every post-startup rebuild instead runs on a background thread:
    // the job below writes into its own staging buffers, and the main loop
    // only swaps them into the live convBandMag/convBandPhase
    // once fully written (see convBuildReady's poll further down) -- so
    // there's never concurrent access to the same memory between the two
    // threads.
    std::atomic<bool> convBuildBusy{false};
    std::atomic<bool> convBuildReady{false};
    std::thread        convBuildThread;
    std::vector<float> convStagingBandMag, convStagingBandPhase;
    float               convStagingBandMax = 0.0f;
    double convBuildH = horizScale, convBuildF = freqScale; // params the in-flight/finished build used
    int convBuildFamily = waveletFamily;
    bool   convBuildPending = false; // a newer Z/X request landed while convBuildBusy
    double convPendingH = horizScale, convPendingF = freqScale;
    int convPendingFamily = waveletFamily;

    auto convBuildJob = [&](int family, double hScale, double fScale) {
        computeConvResult(family, hScale, fScale, convStagingBandMag, convStagingBandPhase);
        convStagingBandMax = bandPeak(convStagingBandMag);
        convBuildReady = true; // publish -- must be the last write
    };
    // Launches a background recompute for the given scale/frequency, or --
    // if one's already running -- just remembers these as the latest
    // wanted values so the poll below launches them immediately once the
    // current build finishes (coalescing any requests that land in
    // between, same idea as the settle debounce one level up).
    auto requestConvBuild = [&](int family, double hScale, double fScale) {
        if (convBuildBusy.load()) {
            convBuildPending = true;
            convPendingH = hScale; convPendingF = fScale; convPendingFamily = family;
            return;
        }
        if (convBuildThread.joinable()) convBuildThread.join(); // reap the previous (already-finished) thread
        convBuildBusy  = true;
        convBuildReady = false;
        convBuildH = hScale; convBuildF = fScale; convBuildFamily = family;
        convBuildThread = std::thread(convBuildJob, family, hScale, fScale);
    };

    // ── Hover-scale convolution (scalogram mouseover) ───────────────────────────
    // Hovering the scalogram already reads back a (time, scale) cell and
    // overlays that scale's raw *kernel* shape on the wavelet panel, both
    // cheap (an array lookup; a few thousand samples with no convolution --
    // see tuningAtCursor's use further down). What it doesn't show is what
    // the recording actually looks like convolved against that hovered
    // scale -- a real full-recording FFT convolution, same cost class as
    // requestConvBuild's Z/X-triggered recompute (up to ~1s at the
    // widest scales). tuningAtCursor is driven directly and continuously off
    // raw mouse position (no grid stepping, see its own comment),
    // so kicking off a build on literally every mouse-move would swamp the
    // background thread with work it immediately discards -- this debounces
    // the same way the Z/X path does (kHoverSettleSeconds, deliberately
    // much shorter than kHorizSettleSeconds since a hover build is
    // speculative/exploratory, not a committed edit) and runs on its own
    // background thread + staging buffer, polled the same way. While
    // hovering with a ready result, this replaces what the CONVOLUTION BAND
    // panel shows; moving off the scalogram reverts it to the normal
    // live convBandMag/convBandPhase -- see the scalogram-hover block
    // further down for both the request/poll and the band-source swap.
    constexpr double kHoverSettleSeconds = 0.15;
    // Relative tolerance below which a new tuningAtCursor isn't worth a
    // fresh build -- keeps a barely-jittering mouse from endlessly
    // re-triggering the settle timer instead of ever actually firing it.
    constexpr double kHoverScaleEpsilon = 1e-3;
    std::atomic<bool> hoverConvBuildBusy{false};
    std::atomic<bool> hoverConvBuildReady{false};
    std::thread        hoverConvBuildThread;
    std::vector<float> hoverConvStagingBandMag, hoverConvStagingBandPhase;
    float               hoverConvStagingBandMax = 0.0f;
    WaveletTuning hoverConvBuildTuning{-1.0, -1.0}; // what the in-flight/finished build used; -1 = none yet
    int hoverConvBuildFamily = waveletFamily;
    bool          hoverConvBuildPending = false;
    WaveletTuning hoverConvPendingTuning{1.0, 1.0};
    int hoverConvPendingFamily = waveletFamily;

    std::vector<float> hoverConvBandMag, hoverConvBandPhase; // live result, once ready
    float hoverConvBandMax = 0.0f;
    WaveletTuning hoverConvLiveTuning{-1.0, -1.0}; // what hoverConvBandMag/Phase actually reflect; -1 = nothing ready yet
    // Both halves matter: along the rows where kMaxWaveletSeconds bites,
    // hScale is the same for every row and only fScale tells them apart.
    auto sameTuning = [](WaveletTuning a, WaveletTuning b) {
        return std::fabs(a.hScale - b.hScale) <= a.hScale * kHoverScaleEpsilon
            && std::fabs(a.fScale - b.fScale) <= a.fScale * kHoverScaleEpsilon;
    };

    // Whether the CONVOLUTION BAND panel's texture needs a re-upload before
    // it's next drawn -- set whenever the data actually feeding it changes:
    // a live (Z/X-dialed) band rebuild landing while it's the one shown,
    // a hover band rebuild landing while *that's* the one shown, or the
    // live/hover source itself switching (see the scalogram-hover block
    // further down). bandShown/bandShownTuning mirror which source and (if
    // hovering) which wavelet were last uploaded, so switching back to an
    // already-uploaded state doesn't force a redundant re-upload.
    bool   convBandTexDirty = true; // true so the very first frame uploads it
    bool   bandShown        = false;
    WaveletTuning bandShownTuning{-1.0, -1.0};

    auto hoverConvBuildJob = [&](int family, WaveletTuning tuning) {
        computeConvResult(family, tuning.hScale, tuning.fScale, hoverConvStagingBandMag, hoverConvStagingBandPhase);
        hoverConvStagingBandMax = bandPeak(hoverConvStagingBandMag);
        hoverConvBuildReady = true; // publish -- must be the last write
    };
    auto requestHoverConvBuild = [&](int family, WaveletTuning tuning) {
        if (hoverConvBuildBusy.load()) {
            hoverConvBuildPending  = true;
            hoverConvPendingFamily = family; hoverConvPendingTuning = tuning;
            return;
        }
        if (hoverConvBuildThread.joinable()) hoverConvBuildThread.join(); // reap the previous (already-finished) thread
        hoverConvBuildBusy   = true;
        hoverConvBuildReady  = false;
        hoverConvBuildFamily = family; hoverConvBuildTuning = tuning;
        hoverConvBuildThread = std::thread(hoverConvBuildJob, family, tuning);
    };

    // Builds the dilated kernel at (hScale, fScale) and energy-normalizes it
    // (unit L2 norm) rather than leaving it peak-normalized as
    // makeMorletMotherWavelet returns it -- a wider envelope simply has more
    // samples and so more raw energy, which would otherwise make anything
    // scored from it trivially prefer the widest/lowest scale regardless of
    // how well it actually matches the signal. Putting every scale on equal
    // footing means what wins is genuine resonance with the signal's
    // content, not just window length -- the same reason the standard CWT
    // scales wavelets by 1/sqrt(scale). Shared by the 'O' search
    // (evalPeakAmplitude) and every row of the scalogram (computeHeatmapRow)
    // below; the *display* kernel (morletUnit2x) deliberately stays peak-
    // normalized instead, since that's what makes the top panel's wavelet
    // trace comparable across scales by eye.
    // Thin wrapper around wavelet.hpp's own buildEnergyNormalizedKernel (a
    // pure function, unit-tested there).
    auto buildEnergyNormalizedKernel = [&](int family, double hScale, double fScale) {
        return ::buildEnergyNormalizedKernel(*motherWavelets()[family], hScale, fScale, familyParams, kAmplitudeKernelSigma);
    };

    // The scalogram's row -> wavelet tuning grid for `family` tuned to `fScale`: rows
    // evenly spaced between the two fixed edges of hzRange in whichever axis
    // mode is currently selected (via hzToAxis/axisToHz, see their comment
    // above and heatmapLogAxis), matching the scalogram's own Y-axis (see
    // resetHeatmapView) so row density tracks screen density 1:1. Rebuilt
    // for every build, since 'L', Z/X, Space and the row count all change it.
    auto buildRowTunings = [&](int rows, int family, double fScale) {
        std::vector<WaveletTuning> out;
        out.reserve((size_t)rows);
        for (int r = 0; r < rows; ++r) {
            const double axisPos = rows > 1 ? axisRange() * (double)r / (double)(rows - 1) : 0.0;
            out.push_back(tuneToHz(family, axisToHz(axisPos), fScale));
        }
        return out;
    };

    // ── 'O' auto-search: peak-amplitude scale + reference-frequency ────────────
    // Finds the (horizScale, freqScale) pair whose convolution against the
    // recording has the highest peak |amplitude| -- i.e. the mother wavelet
    // shape that "rings" hardest against this particular signal. The actual
    // coarse-grid / top-K-local-maxima / pattern-search-refine algorithm
    // lives in wavelet.hpp's runPeakAmplitudeSearch (generic, audio-agnostic,
    // unit-tested there directly against a synthetic sine signal); this is
    // just the family-specific wiring: buildEnergyNormalizedKernel as the
    // kernel builder, this app's own axis bounds/search constants, and
    // Mexican Hat's "no frequency shape parameter" case (hasF=false) as
    // patternSearchRefine2D's single-axis mode.
    constexpr int    kSearchPatternMaxIters = 14;
    constexpr double kSearchPatternMinStep  = 1.001;
    // Search runs as a coarse full-range grid pass followed by an
    // independent local drill-down started from each of the coarse grid's
    // top-K distinct local maxima -- not just its single best cell, so a
    // real second resonant peak elsewhere in the space still gets its own
    // shot at winning rather than being discarded the moment a
    // taller-but-not-necessarily-*global* peak wins the coarse pass. The K
    // drill-downs themselves run in parallel too (each one is internally
    // sequential -- every pattern-search iteration depends on the last).
    // A "searching (TBB)..." frame is shown just before the blocking call
    // (see main loop) so the window doesn't just stall with no explanation.
    constexpr int kSearchCoarseH = 6, kSearchCoarseF = 8;
    constexpr int kSearchTopK    = 3;
    bool   searching          = false; // true for exactly one rendered frame before the blocking search below
    bool   searchNeedsRun     = false; // consumed right after the next present (see main loop)
    double searchBestH = 1.0, searchBestF = 1.0, searchBestPeak = -1.0;
    // searchBestPeak in the scalogram's current units (heatmapAmplitudeNorm):
    // the search always scores with energy-normalized kernels, so in
    // amplitude mode its peak is divided by the winning scale's gain before
    // it's shown or used to seed the scalogram's brightness.
    double searchBestPeakShown = -1.0;
    Uint64 searchResultUntilTick = 0; // result banner shown until this tick
    // Set right after a search completes, to whatever heatmapMax the
    // *next* startHeatmapBuild() call (fired from the settle block below,
    // once horizScale/freqScale actually settle) should seed with -- see
    // startHeatmapBuild's own comment for why. -1 means "no search result
    // waiting," so an ordinary Z/X-triggered rebuild doesn't accidentally
    // pick up a stale one; the settle block clears it back to -1 every
    // time it runs, whether or not it actually started a rebuild.
    float nextHeatmapMaxSeed = -1.0f;

    // Runs the full coarse+top-K-drill-down search, leaving the winner in
    // searchBestH/searchBestF/searchBestPeak. Deliberately doesn't apply it
    // (setting horizScaleTarget etc. needs waveletDirty/now, declared later
    // in main() than this lambda) -- the main loop's call site does that
    // right after, exactly like a manual Z/X press would.
    //
    // `morletFixedHScale` is only consulted for Morlet (see hasH below) --
    // the call site computes it from the *live heatmap's own global peak*,
    // not from whatever horizScale the live wavelet currently has.
    // Early versions of this fixed horizScale at the live value
    // instead, which quietly assumed the user had already eyeballed the
    // scalogram and dialed the scale to match before pressing O -- skip that
    // step (e.g. press O right after loading a new file, still at the
    // default 1.0x) and the search would dutifully optimize freqScale
    // against a scale that has no real resonance anywhere near it,
    // producing a "best" fit that's actually meaningless. The heatmap
    // already swept every scale to build itself; reusing its own winner
    // is both cheaper and strictly more informed.
    auto runSearchParallel = [&](double morletFixedHScale) {
        int family = waveletFamily; // snapshot -- search is a single blocking call, family won't change mid-call
        // Mexican Hat has no shape parameter, so its search only sweeps
        // horizScale -- runPeakAmplitudeSearch's hasF=false collapses the
        // f-axis to a single dummy value for it regardless of what's
        // passed here.
        //
        // Morlet is the opposite case: its horizScale axis is exactly the
        // CWT scalogram's own Y-axis, which already sweeps it
        // continuously -- searching it again here
        // would just be re-deriving what the scalogram already shows.
        // hasH=false fixes horizScale at morletFixedHScale (see the call
        // site) and lets the search spend its whole budget on freqScale
        // (Z/X) instead, which has no such continuous readout anywhere
        // else in the app.
        bool hasH = family != kMorletFamily;
        //
        // Either way the search stays inside the scalogram's own frequency
        // range. Morlet's fixed scale is first pinned to where that range
        // and the Z/X range overlap: it can come from outside if Space was
        // pressed and the scalogram on screen is still the other family's.
        double hLo = tuneToHz(family, hzRange.hi, hasH ? 1.0 : kFreqScaleMin).hScale;
        double hHi = tuneToHz(family, hzRange.lo, hasH ? 1.0 : kFreqScaleMax).hScale;
        double fLo = kFreqScaleMin, fHi = kFreqScaleMax;
        if (!hasH) {
            hLo = hHi = std::clamp(morletFixedHScale, hLo, hHi);
            const double hzAtUnitFScale = referenceCarrierHz(family, hLo, 1.0);
            fLo = std::clamp(hzRange.lo / hzAtUnitFScale, kFreqScaleMin, kFreqScaleMax);
            fHi = std::clamp(hzRange.hi / hzAtUnitFScale, kFreqScaleMin, kFreqScaleMax);
        }
        auto buildKernel = [&](double h, double f) { return buildEnergyNormalizedKernel(family, h, f); };
        SearchResult result = runPeakAmplitudeSearch(
            monoRawSpectrum, buildKernel, hLo, hHi, kSearchCoarseH, hasH,
            fLo, fHi, kSearchCoarseF,
            /*hasF=*/motherWavelets()[family]->hasFrequencyParam(),
            kSearchTopK, kScaleStep, kSearchPatternMaxIters, kSearchPatternMinStep, kMaxParallelConvolutions);
        searchBestH    = result.h;
        searchBestF    = result.f;
        searchBestPeak = result.peak;
    };

    // ── CWT scalogram (right-half heatmap) ──────────────────────────────────────
    // A proper continuous wavelet transform: kHeatmapRowsFine scales, evenly
    // spaced along the Y axis between the fixed edges of hzRange (see
    // buildRowTunings) -- each convolved
    // against the whole recording at the current freqScale (Z/X's reference
    // frequency), then binned down to kHeatmapColsFine time columns (max
    // |amplitude| per bin, the same envelope idea the waveform panels' own
    // column binning uses). Row 0 = hzRange.hi (narrowest wavelet), last row
    // = hzRange.lo.
    //
    // kHeatmapRowsFine/kHeatmapColsFine target "pixel-per-pixel": one row
    // per on-screen pixel of the heatmap panel's height, one column per
    // pixel of its width, so the LINEAR-filtered heatmap texture is doing
    // as little interpolating/guessing as possible rather than stretching a
    // small fixed grid to fill however big the panel actually turns out to
    // be. Not `constexpr`, unlike the row-stride constants below, for
    // exactly that reason -- the real answer depends on the
    // window's actual size, which isn't known this early (the window
    // itself doesn't exist yet; see WIN_W/WIN_H further down). These start
    // at a placeholder guess, used only for the very first, pre-window
    // build, and get corrected -- along with a fresh rebuild targeting the
    // *real* size -- once the window's actual dimensions are known, via
    // pendingInitialViewFits' own settling point further down. (A later
    // manual resize doesn't retarget these again -- only that initial
    // settle does -- so the heatmap can drift out of exact pixel-alignment
    // if you resize well after startup; re-triggering on every resize was
    // deliberately left out to avoid rebuilding on every intermediate size
    // while a window is still being dragged.)
    int kHeatmapRowsFine   = 256, kHeatmapColsFine   = 2048;
    // Three explicit detail levels (F6/F7/F8), differing only in *row*
    // density -- column count (kHeatmapRowsFine/ColsFine above) stays at
    // full pixel-perfect resolution in every mode, since it's essentially
    // free: computeHeatmapRow's cost per row is dominated by the wavelet's
    // bandwidth (Morlet's band-limited path) or by one whole-recording FFT
    // convolution (every other family), not by how many columns get binned
    // out of it afterward, so only the row count drives build cost.
    // Row density is expressed as an on-screen pixel *stripe height* --
    // kHeatmapRowsFine/heatmapRowStride(mode) rows, so a coarser mode is
    // literally thicker bands, not a smaller fixed grid -- see
    // retargetHeatmapIfNeeded further down for where that division happens.
    enum class HeatmapDetail { Coarse, Medium, PixelPerfect };
    constexpr int kHeatmapRowStrideCoarse       = 16; // F6: 16px-tall bands, fastest
    constexpr int kHeatmapRowStrideMedium       = 4;  // F7: 4px-tall bands, default
    constexpr int kHeatmapRowStridePixelPerfect = 1;  // F8: one row per screen pixel
    auto heatmapRowStride = [](HeatmapDetail m) {
        switch (m) {
        case HeatmapDetail::Coarse: return kHeatmapRowStrideCoarse;
        case HeatmapDetail::Medium: return kHeatmapRowStrideMedium;
        default:                    return kHeatmapRowStridePixelPerfect;
        }
    };
    // Past this many samples, the initial full-detail build's cost stops
    // being a reasonable thing to make someone wait through before they've
    // even seen the file -- start in coarse mode instead so the window
    // comes up responsive almost immediately, and let F7/F8 opt back into
    // more detail once they actually want it. This only picks the
    // *starting* state; F6/F7/F8 work exactly the same from here on either
    // way.
    constexpr size_t kHeatmapAutoCoarseSampleThreshold = 2'000'000;
    HeatmapDetail heatmapMode = (monoRaw.size() > kHeatmapAutoCoarseSampleThreshold)
        ? HeatmapDetail::Coarse : HeatmapDetail::Medium; // F6/F7/F8-selected from here on

    // Heatmap color-mapping gamma: keys 1-9 pick how steeply magnitude is
    // darkened before the phase-to-hue color lookup (see heatmapGammaExponent
    // and its use at the texture-upload site further down) -- 1 crushes
    // everything but true peaks to black, 5 is the original fixed v*v*v
    // look, 9 lights up even faint resonance.
    int heatmapGammaLevel = 5;

    // Dims of whatever's actually sitting in heatmap/heatmapPhase/heatmapTex
    // right now -- updated the moment a new build is *dispatched* (see
    // beginHeatmapBuild below), not when it completes, so every LIVE READ
    // (hover lookup, pixel upload, blit src-rect, texture-size check) must
    // index against *these*, not heatmapMode directly -- heatmapMode
    // can already have been changed again before a build using it actually
    // starts, same reasoning waveletFamily vs. heatmapFamily already needs
    // below.
    int heatmapLiveRows = kHeatmapRowsFine, heatmapLiveCols = kHeatmapColsFine;
    // Dims the currently in-flight (or just-finished) build job was
    // actually dispatched with -- set at every thread-launch site, the
    // same assign-at-dispatch timing convention heatmapFamily/
    // heatmapFreqScale below already use.
    int heatmapBuiltRows = kHeatmapRowsFine, heatmapBuiltCols = kHeatmapColsFine;

    std::vector<WaveletTuning> heatmapTunings = buildRowTunings(kHeatmapRowsFine, waveletFamily, freqScale);
    std::vector<float>  heatmap((size_t)kHeatmapRowsFine * kHeatmapColsFine, 0.0f); // row-major (live, main-thread-only)
    // Carrier-relative phase *residual* (radians, [-pi,pi]) of whichever
    // sample in each bin produced `heatmap`'s magnitude there -- not raw
    // arg(), see computeHeatmapRow's comment below. Same row-major layout,
    // populated alongside it.
    std::vector<float>  heatmapPhase((size_t)kHeatmapRowsFine * kHeatmapColsFine, 0.0f);
    float  heatmapMax        = 0.0f;
    bool   heatmapBuilding   = false; // true from request until the chain of builds below fully settles
    bool   heatmapTexDirty   = false; // a row (or whole build) landed since the texture was last uploaded
    double heatmapFreqScale  = -1.0;  // shape-param value the *live* heatmap was built for; -1 forces the first build
    int heatmapFamily = kMorletFamily; // family the *live* heatmap was built for

    // Throttles the recolor-the-whole-texture-and-upload work (further
    // down, at the heatmapTexDirty site) to at most once every
    // kHeatmapTexRefreshSeconds while a build is landing rows -- that pass
    // touches every pixel of the texture (not just newly-landed rows), so
    // doing it on every single dirty frame (rows land continuously, so
    // that's most rendered frames for a build's whole duration) was costing
    // far more render-thread time than the background build itself, which
    // is already low-priority and shouldn't be competing with the UI for
    // responsiveness. heatmapTexDirty itself still gets set every frame a
    // row lands (see the progressive-row poll above) -- it just doesn't
    // immediately trigger a re-upload; it stays true, cheaply, until a tick
    // lands or the build finishes.
    //
    // heatmapTexUploadedThisBuild forces the *first* dirty frame of a fresh
    // build through immediately regardless of the clock, reset alongside
    // heatmapTexDirty in beginHeatmapBuild -- without it the panel would sit
    // on the *previous* build's stale picture (or blank, on the very first
    // build) for a full tick after a new one starts, which reads as an
    // unresponsive UI at exactly the moment (Z/X, Space, F6/7/8, a resize
    // retarget) a user just asked for something to happen. Once a build
    // settles (heatmapBuildBusy false), the throttle is bypassed
    // unconditionally too -- see the draw-site comment -- so the final,
    // accurate (non-vivid, gamma-applied) picture never sits behind a
    // stale in-progress one for up to a whole tick after finishing.
    constexpr double kHeatmapTexRefreshSeconds = 0.2;
    Uint64 heatmapTexLastUploadTick   = 0;
    bool   heatmapTexUploadedThisBuild = false;

    // Progressive per-row landing: each worker thread flags its row done
    // (heatmapRowReady[r].store(true)) the instant it finishes writing that
    // row into heatmapStaging/heatmapPhaseStaging/heatmapStagingRowMax; the
    // main thread's poll below picks up any newly-flagged rows every frame
    // and copies just those into the live heatmap/heatmapPhase, folding
    // each into the running heatmapMax -- an ordinary (non-atomic) read of
    // heatmapStaging[row] etc. is safe once heatmapRowReady[row] reads
    // true, since both sides use plain seq_cst atomic ops (the same
    // default `std::atomic<bool>` convention heatmapBuildReady/
    // heatmapBuildBusy already use elsewhere in this file), which
    // guarantees everything a worker wrote before its release-equivalent
    // store is visible to whichever thread's load first observes it. This
    // is what lets the scalogram panel fill in row by row (or in whatever
    // order TBB's work-stealing scheduler happens to finish them) as the
    // build progresses, instead of staying blank until all kHeatmapRowsFine rows land.
    // Sized to the largest row count any build has targeted *so far*, grown
    // (never shrunk) in beginHeatmapBuild below whenever a new target
    // exceeds it -- std::atomic isn't movable, so unlike heatmapStaging
    // this can't just be freshly re-assign()'d to a possibly-smaller size
    // every build; growing only when actually needed means a build smaller
    // than the largest one so far (coarse mode, or a smaller window than
    // some earlier pixel-perfect target) just reuses the existing capacity
    // instead of reallocating -- only indices [0, heatmapBuiltRows) of it
    // are ever meaningful for the currently in-flight build regardless.
    std::vector<std::atomic<bool>> heatmapRowReady(kHeatmapRowsFine);
    std::vector<float> heatmapStagingRowMax(kHeatmapRowsFine, 0.0f);
    // Main-thread-only (never touched by a worker): which of
    // [0, heatmapBuiltRows) have already been copied into the live
    // heatmap/heatmapPhase this build, so the poll below doesn't re-copy
    // (or miss, under dynamic scheduling's out-of-order completion) a row.
    std::vector<char> heatmapRowCopied(kHeatmapRowsFine, 0);
    int heatmapRowsCopiedCount = 0; // just for the "building (N/rows)..." label

    // One row's worth of binned magnitude/phase columns. The kernel is
    // extended to its complex analytic version (see makeAnalyticWavelet in
    // wavelet.hpp) before convolving, so |c[i]| is the analytic envelope --
    // smooth, not oscillating at the carrier frequency the way |realConv[i]|
    // used to be. Same energy-normalized kernel convention as
    // evalPeakAmplitude, for the same reason (equal footing across scales,
    // see buildEnergyNormalizedKernel).
    //
    // outPhase is a *residual*, not raw arg(c[i]) -- exactly the same
    // "carrier-relative" convention the CONVOLUTION/PHASE panels show,
    // since computeConvResult above is one such row: raw instantaneous
    // phase wraps through its whole range every single carrier cycle, so at
    // this row's own oscillatorF0 that's potentially many full wraps
    // between one binned column and the next, coloring even a rock-solid,
    // perfectly phase-locked resonance as flickering noise -- there's
    // nothing to actually be unstable, wrapped absolute phase just always
    // cycles regardless of match quality. Subtracting the reference
    // carrier's own expected linear phase ramp before wrapping leaves only
    // genuine deviation from that reference, which -- for a real match --
    // sits still, so the heatmap's hue does too; only an actual mismatch
    // between the signal's instantaneous frequency and this row's dialed
    // frequency makes it drift.
    // Called concurrently (one call per row, via TBB) by the background
    // build job below, so it must not touch anything outside its own
    // outMag/outPhase/local temps -- it doesn't: its scratch is thread_local
    // or local, and the shared monoRawSpectrum is only *read*, concurrently,
    // from every row.
    // Thin wrapper around wavelet.hpp's own computeHeatmapRow (a pure
    // function of its explicit arguments, unit-tested there against
    // synthetic signals -- see ComputeHeatmapRow.* in wavelet_test.cpp).
    auto computeHeatmapRow = [&](int family, double hScale, double fScale, int cols,
                                  std::vector<float>& outMag, std::vector<float>& outPhase) {
        ::computeHeatmapRow(monoRawSpectrum, *motherWavelets()[family], hScale, fScale, cols, familyParams,
                             kAmplitudeKernelSigma, outMag, outPhase, heatmapAbsolutePhase,
                             heatmapAmplitudeNorm ? CwtNorm::Amplitude : CwtNorm::Energy);
    };

    // ── Async scalogram build ────────────────────────────────────────────────
    // Same "background thread + staging buffers" shape as the convolution
    // recompute above: the whole kHeatmapRowsFine-row build (each row itself TBB-
    // parallel-for'd across cores) runs on its own background thread so the
    // window keeps panning/zooming/responding to keys while it works,
    // rather than blocking for the couple of seconds it takes even with
    // TBB. Unlike the convolution recompute though, this one *is*
    // consumed progressively -- see heatmapRowReady's declaration above --
    // so the main thread does touch heatmapStaging/heatmapPhaseStaging
    // while heatmapBuildBusy is true, just only ever a given row's slice of
    // it, and only after observing that row's own heatmapRowReady flag.
    std::atomic<bool> heatmapBuildBusy{false};
    std::atomic<bool> heatmapBuildReady{false};
    std::thread        heatmapThread;
    // Checked at the top of heatmapBuildJob's per-row loop body (below) and
    // set once, right before the shutdown join sequence at the very bottom
    // of main -- a full-detail scalogram build over a large recording can
    // run for many seconds (each row is its own whole-recording FFT
    // convolution), and heatmapThread.join() there would otherwise block
    // quitting until whatever's left of the CURRENT build finishes. SDL
    // translates both SIGINT and SIGTERM into a normal SDL_EVENT_QUIT (see
    // SDL_quit.c), so the app does see the request promptly -- the delay
    // was entirely this join waiting out an unrelated background computation,
    // not the signal failing to reach it. Rows already mid-computeHeatmapRow
    // on some worker thread when this flips still run to completion (that's
    // one row, milliseconds, not worth the plumbing to abort mid-FFT); every
    // row that hasn't started yet becomes a near-instant no-op, so the whole
    // tbb::parallel_for -- and the join waiting on it -- unblocks in about
    // one row's worth of time instead of however many rows were left.
    std::atomic<bool> shuttingDown{false};
    // Bumped by startHeatmapBuild every time it's called -- including when
    // it takes the busy/pending path and doesn't dispatch a new thread right
    // away -- and captured by heatmapBuildJob at dispatch time as its own
    // "am I still the current one" ticket, checked the same way shuttingDown
    // is at the top of the per-row loop. Before this, F6/F7/F8 (or Z/X/
    // Space, or a resize retarget) changing the mode updated heatmapMode --
    // and so the label's mode tag -- immediately, but heatmapBuiltRows (and
    // the actual on-screen picture) couldn't catch up until whatever build
    // was already running finished completely: startHeatmapBuild's
    // busy-path just queues the new target as pending and returns, so an
    // old, superseded build kept burning through its full remaining row
    // count for no reason, one keystroke behind what the label already
    // claimed. Now a newer call bumps this, the stale job's still-unstarted
    // rows abort within about one row's worth of time (same reasoning as
    // shuttingDown), and the pending target it queued dispatches almost
    // immediately afterward instead of waiting out the rest of the old one.
    std::atomic<uint64_t> heatmapBuildGeneration{0};
    std::vector<float> heatmapStaging((size_t)kHeatmapRowsFine * kHeatmapColsFine, 0.0f);
    std::vector<float> heatmapPhaseStaging((size_t)kHeatmapRowsFine * kHeatmapColsFine, 0.0f);
    bool   heatmapBuildPending  = false; // a newer Z/X/F6 request landed while heatmapBuildBusy
    double heatmapPendingFreqScale = freqScale;
    int heatmapPendingFamily = waveletFamily;
    int    heatmapPendingRows = kHeatmapRowsFine, heatmapPendingCols = kHeatmapColsFine;
    float  heatmapPendingMaxSeed = 0.0f; // see startHeatmapBuild's maxSeed param

    // Resets all progressive-landing state for a fresh (rows x cols) build
    // about to be dispatched -- called right before launching heatmapThread,
    // whether from startHeatmapBuild's immediate-dispatch path or the poll
    // loop's "a newer request was pending" relaunch path (both already
    // guarantee no heatmapThread is alive when this runs). Clears the live
    // heatmap/heatmapPhase to blank (not just resizes) and updates
    // heatmapLiveRows/Cols immediately -- not at completion, like before --
    // so the scalogram panel shows an empty canvas *now* that then fills in
    // row by row as heatmapRowReady flags land, rather than staying stuck
    // on whatever the previous build showed until this whole one finishes.
    //
    // `maxSeed` seeds heatmapMax instead of starting it at 0 -- see
    // startHeatmapBuild's own comment on why a plain 0 start makes the
    // *early* part of a rebuild look actively wrong, not just incomplete.
    auto beginHeatmapBuild = [&](int rows, int cols, float maxSeed = 0.0f) {
        // Grow (never shrink) heatmapRowReady if this build's row count is
        // the largest seen yet -- see its own declaration for why it can't
        // just be freshly re-assign()'d like heatmapStaging every build.
        if ((int)heatmapRowReady.size() < rows) heatmapRowReady = std::vector<std::atomic<bool>>(rows);
        if ((int)heatmapStagingRowMax.size() < rows) heatmapStagingRowMax.resize(rows, 0.0f);
        if ((int)heatmapRowCopied.size() < rows) heatmapRowCopied.resize(rows, 0);

        heatmap.assign((size_t)rows * (size_t)cols, 0.0f);
        heatmapPhase.assign((size_t)rows * (size_t)cols, 0.0f);
        heatmapLiveRows = rows;
        heatmapLiveCols = cols;
        heatmapMax = maxSeed;
        heatmapRowsCopiedCount = 0;
        for (int r = 0; r < rows; ++r) {
            heatmapRowReady[r]  = false;
            heatmapRowCopied[r] = 0;
        }
        heatmapTexDirty = true; // recreate/clear the texture to match on the very next frame
        heatmapTexUploadedThisBuild = false; // let this build's first dirty frame bypass the refresh tick -- see its own declaration
    };

    // Maps a TBB loop iteration index i (processed in whatever order TBB's
    // work-stealing scheduler and its typically-contiguous grain splitting
    // hand iterations out in) to the actual heatmap row to compute at that
    // step, via bit-reversal permutation -- the same trick behind
    // progressive/interlaced image formats (Adam7 PNG interlacing and
    // similar). Without this, TBB's default range splitting hands each
    // worker thread a contiguous chunk of nearby row indices, so the live
    // scalogram fills in as a handful of solid horizontal bands landing
    // more or less at once, not anything resembling the whole image -- with
    // it, the very first handful of completed rows are already spread
    // edge-to-edge (row 0, then the exact middle, then the two quarter
    // points, ...), so a coarse, full-height preview of the whole scalogram
    // appears almost immediately and then progressively sharpens as more
    // rows land, regardless of which physical thread finishes which logical
    // iteration first. Requires a power-of-2 argument to be a true bijection
    // over [0, rows) -- `rows` itself generally isn't one any more now that
    // every detail mode (not just PixelPerfect) derives its row count from
    // the window's own pixel height, so heatmapBuildJob below calls this
    // with the *next* power of 2 >= rows (nextPow2) instead, over-iterating
    // and discarding any output >= the real row count. Bit-reversal on a
    // power-of-2 domain is itself a bijection, so restricting its codomain
    // to a subset (here, indices below the real row count) still guarantees
    // every real row gets computed exactly once, just possibly interleaved
    // with a bounded number of discarded padding iterations (never more
    // than doubling the work).
    auto bitReverseRow = [](int i, int rows) {
        int bits = 0;
        for (int r = rows; r > 1; r >>= 1) ++bits;
        int out = 0;
        for (int b = 0; b < bits; ++b) {
            out = (out << 1) | (i & 1);
            i >>= 1;
        }
        return out;
    };
    auto nextPow2 = [](int n) {
        int p = 1;
        while (p < n) p <<= 1;
        return p;
    };

    // Drops the calling thread's OS scheduling priority for as long as it's
    // observing a given arena -- bound to heatmapBuildJob's own short-lived
    // tbb::task_arena below (constructed fresh per build, one
    // LowPriorityObserver alongside it), not the global default arena, so
    // this doesn't touch the separate 'O'-search arena's threads.
    // kMaxParallelConvolutions above already reserves one hardware thread
    // for the main/render thread, but a merely-idle core doesn't guarantee
    // the OS scheduler actually hands it timeslices promptly under
    // contention -- explicitly deprioritizing every thread that touches
    // heatmap work (the dispatching thread itself, via the
    // SDL_SetCurrentThreadPriority call at the top of heatmapBuildJob below,
    // *and* every TBB worker thread this observer's on_scheduler_entry
    // catches joining the arena) makes the scheduler actively prefer the
    // main thread whenever it wants CPU, rather than just leaving it a
    // theoretically-free core to race for. Pure OS-scheduling change: costs
    // nothing in total build throughput while the main thread is idle, only
    // yields time to it under real contention -- exactly the "left panel
    // goes unresponsive during a heatmap build" symptom this addresses.
    struct LowPriorityObserver : tbb::task_scheduler_observer {
        using tbb::task_scheduler_observer::task_scheduler_observer;
        void on_scheduler_entry(bool /*worker*/) override {
            SDL_SetCurrentThreadPriority(SDL_THREAD_PRIORITY_LOW);
        }
    };

    // `rows`/`cols` are passed in (not read from heatmapMode live) so this
    // job's own view of its target dims can't change out from under it --
    // heatmapMode may already have changed again by the time this runs; see
    // heatmapBuiltRows/Cols's comment above.
    auto heatmapBuildJob = [&](int family, int rows, int cols, uint64_t myGen) {
        SDL_SetCurrentThreadPriority(SDL_THREAD_PRIORITY_LOW); // see LowPriorityObserver's comment above
        // Re-sized here (not just at declaration) since a previous build
        // may have targeted different dims -- safe to touch from this
        // thread: beginHeatmapBuild (which reset heatmapRowReady) already
        // ran on the main thread before this job was launched, and no
        // row's flag goes true again until this job's own loop below sets
        // it, so the main thread's progressive poll has nothing to read
        // here yet.
        heatmapStaging.assign((size_t)rows * (size_t)cols, 0.0f);
        heatmapPhaseStaging.assign((size_t)rows * (size_t)cols, 0.0f);
        const int paddedRows = nextPow2(rows); // see bitReverseRow's own comment
        tbb::task_arena heatmapArena(kMaxParallelConvolutions);
        LowPriorityObserver lowPriorityObserver(heatmapArena);
        lowPriorityObserver.observe(true);
        heatmapArena.execute([&] {
            tbb::parallel_for(0, paddedRows, [&](int i) {
                int r = bitReverseRow(i, paddedRows); // maximally interleaved fill-in -- see bitReverseRow's own comment
                if (r >= rows) return; // padding iteration past the real row count -- see nextPow2's use above
                // Bail out of any row that hasn't started its FFT yet once
                // shutdown has been requested, or once a newer request has
                // superseded this whole build -- see shuttingDown's and
                // heatmapBuildGeneration's own declarations.
                if (shuttingDown.load(std::memory_order_relaxed)) return;
                if (heatmapBuildGeneration.load(std::memory_order_relaxed) != myGen) return;
                std::vector<float> mag, phase;
                computeHeatmapRow(family, heatmapTunings[r].hScale, heatmapTunings[r].fScale, cols, mag, phase);
                float* dstRow      = &heatmapStaging[(size_t)r * cols];
                float* dstPhaseRow = &heatmapPhaseStaging[(size_t)r * cols];
                float rowMax = 0.0f;
                for (int c = 0; c < cols; ++c) {
                    dstRow[c]      = mag[c];
                    dstPhaseRow[c] = phase[c];
                    rowMax = std::max(rowMax, mag[c]);
                }
                heatmapStagingRowMax[r] = rowMax;
                heatmapRowReady[r] = true; // publish this one row -- the main thread's poll picks it up progressively, doesn't wait for the whole job
            });
        });
        heatmapBuildReady = true; // publish -- must be the last write; every row's flag above is already visible by now (task_arena::execute doesn't return until its parallel_for has fully finished, ordering them before this point)
    };
    // Requests a rebuild -- called once at startup, whenever freqScale (Z/X)
    // changes (that redefines the whole wavelet family being swept), and
    // whenever F6/F7/F8 change heatmapMode. A horizScale-only change
    // doesn't call this: the scalogram already covers every scale, so it
    // has nothing to redo. If a build is already in flight, this
    // just remembers the newer target so the poll below launches it
    // immediately once the current one finishes (same coalescing idea as
    // requestConvBuild).
    //
    // `maxSeed`: without it, heatmapMax starts every rebuild at a literal
    // 0 and only climbs as rows land (see the progressive-poll comment
    // above) -- fine when there's no better estimate, but actively
    // misleading right after an 'O' search, which already *knows* the
    // true peak (searchBestPeak, evaluated at the exact winning scale/
    // frequency). Left at 0, the rows that happen to land first under
    // TBB's work-stealing scheduler -- effectively random, anywhere across
    // the whole scale sweep -- get normalized against that still-tiny
    // heatmapMax and light up bright all over the panel, not just where
    // the real resonance is; only once the genuinely loudest row finally
    // lands does everything else dim back down to the correct, usually
    // much more concentrated picture. That collapse is exactly the "picks
    // a nice zoom level, then abruptly zooms out" and "stuff outside
    // range" behavior reported after pressing O. Seeding heatmapMax with
    // the already-known answer skips the misleading transient instead of
    // just accelerating it -- see the 'O' key handler below for where
    // searchBestPeak is passed in.
    auto startHeatmapBuild = [&](float maxSeed = 0.0f) {
        int targetRows = std::max(1, kHeatmapRowsFine / heatmapRowStride(heatmapMode));
        int targetCols = kHeatmapColsFine;
        heatmapBuilding  = true;
        heatmapFamily    = waveletFamily;
        heatmapFreqScale = freqScale;
        // Supersedes whatever's currently running (if anything) regardless
        // of which path below this call takes -- see
        // heatmapBuildGeneration's own declaration for why even the
        // busy/pending path needs this, not just the immediate-dispatch one.
        const uint64_t myGen = heatmapBuildGeneration.fetch_add(1, std::memory_order_relaxed) + 1;
        if (heatmapBuildBusy.load()) {
            heatmapBuildPending     = true;
            heatmapPendingFamily    = waveletFamily;
            heatmapPendingFreqScale = freqScale;
            heatmapPendingRows      = targetRows;
            heatmapPendingCols      = targetCols;
            heatmapPendingMaxSeed   = maxSeed;
            return;
        }
        if (heatmapThread.joinable()) heatmapThread.join(); // reap the previous (already-finished) thread
        heatmapTunings = buildRowTunings(targetRows, waveletFamily, freqScale); // must match the job's own rows/family/fScale before it reads it
        heatmapBuiltRows = targetRows;
        heatmapBuiltCols = targetCols;
        beginHeatmapBuild(targetRows, targetCols, maxSeed);
        heatmapBuildBusy  = true;
        heatmapBuildReady = false;
        heatmapThread = std::thread(heatmapBuildJob, waveletFamily, targetRows, targetCols, myGen);
    };
    // Deliberately NOT called here: at this point in startup,
    // kHeatmapRowsFine/kHeatmapColsFine are still the raw placeholder from
    // their declaration (a guess with no relation to the actual window),
    // and the window itself is still showing WIN_W/WIN_H pre-fullscreen (see
    // SDL_CreateWindow above) even if it weren't -- so a build dispatched
    // right here is guaranteed to be thrown away within the first few real
    // frames once pendingInitialViewFits' settle loop below learns the real,
    // post-fullscreen-transition size, wasting a real (if usually Coarse-
    // mode-cheap) background build in the meantime and, worse, actually
    // visibly starting to render a scalogram sized for the small pre-
    // fullscreen window that then visibly restarts once the transition
    // lands. The settle loop's own retargetHeatmapIfNeeded call (gated to
    // fire once, only after the window size has had time to settle) is what
    // dispatches the real first build instead.

    // Order matters here: it's also the top-to-bottom panel order in GRID
    // mode, and panel index 0 (the wavelet, topmost) is the one that gets
    // its own independent pan/zoom axis below -- see scaleXW/panXW. Panel
    // kConvBandPanelIndex (CONVOLUTION BAND) leaves ys/pyramid null -- it
    // draws itself as a color-coded texture instead of an overlaid line
    // (see its own section further down) but still gets a `series` slot so
    // it participates in the shared panel-count/label machinery
    // (numSeries, per-panel labels, hit-testing, ...) the same as every
    // line panel here.
    //
    // AMPLITUDE/PHASE (below the band) are real line plots of that same
    // band data (convBandMagNorm/convBandPhaseNorm -- see their own
    // declaration), not a color-coded texture: kConvBandCols points
    // spanning the whole recording, so they need sampleRateOverride
    // (kConvBandCols/duration) to land on the correct time axis via the
    // shared panX/scaleX rather than the recording's own, much higher,
    // real sample rate.
    const double convBandSampleRate = (double)kConvBandCols / std::max(duration, 1e-9);
    std::vector<Series> series;
    // Fully saturated (one channel pinned to 0, full alpha) rather than the
    // washed-out pastel blue this used to be, and pushed further apart in
    // hue from the Hilbert/quadrature overlay's color below (~193 deg here
    // vs. ~328 deg there, most of the way to complementary) -- see
    // drawAllWaveforms' additive-blend comment further down for why the two
    // also need to read as distinct hues where they overlap, not just where
    // they don't.
    series.push_back(Series{"MORLET MOTHER WAVELET", kMorletColor, &morlet, &morletPyramid,
                             sampleRate * 2.0, /*forceLine=*/true});
    series.push_back(Series{std::format("INPUT  ({} samples)", mono.size()),
                             kInputColor, &mono, &monoPyramid});
    series.push_back(Series{"CONVOLUTION BAND (INPUT * MORLET)", kMustardColor});
    series.push_back(Series{"AMPLITUDE (INPUT * MORLET)", kMustardColor,
                             &convBandMagNorm, &convBandMagNormPyramid, convBandSampleRate});
    series.push_back(Series{"PHASE (CONVOLUTION - CARRIER)", kPhaseColor,
                             &convBandPhaseNorm, &convBandPhaseNormPyramid, convBandSampleRate});
    const int numSeries = (int)series.size();

    // Every panel is peak-normalized to 1.0 above, so a single shared curve
    // applies uniformly across all three.
    constexpr float globalPeak = 1.0f;

    // ── SDL init ──────────────────────────────────────────────────────────────
    if (!SDL_Init(SDL_INIT_VIDEO)) { SDL_Log("SDL_Init: %s", SDL_GetError()); return 1; }
    const int WIN_W = 1280, WIN_H = 800;
    SDL_Window* window = SDL_CreateWindow(
        "waveletting  |  F1: help",
        WIN_W, WIN_H, SDL_WINDOW_RESIZABLE | SDL_WINDOW_FULLSCREEN);
    if (!window) { SDL_Quit(); return 1; }

    SDL_Renderer* renderer = SDL_CreateRenderer(window, nullptr);
    if (!renderer) { SDL_DestroyWindow(window); SDL_Quit(); return 1; }
    SDL_SetRenderDrawBlendMode(renderer, SDL_BLENDMODE_BLEND);
    if (!SDL_SetRenderVSync(renderer, -1)) SDL_SetRenderVSync(renderer, 1);

    // A high supersample factor on a wide window can ask for a texture wider
    // than the GPU actually supports (e.g. 16x on a 1280px window is a 20480px
    // texture) — SDL_CreateTexture then just silently returns null and that
    // quality level renders nothing. Query the real limit and clamp against it
    // instead of failing quietly.
    int maxTexSize = 4096;
    {
        SDL_PropertiesID props = SDL_GetRendererProperties(renderer);
        if (props) {
            Sint64 v = SDL_GetNumberProperty(props, SDL_PROP_RENDERER_MAX_TEXTURE_SIZE_NUMBER, 0);
            if (v > 0) maxTexSize = (int)v;
        }
    }

    enum class Mode { OVERLAY, GRID };
    Mode mode = Mode::GRID; // default view: the three panels stacked

    // Fraction of the *full* window width the CWT scalogram (heatmap, right
    // side) gets; the left-side plot stack (WAVELET/INPUT/CONVOLUTION
    // BAND/AMPLITUDE/PHASE) gets the rest. 0.5 is an even split; raise it
    // to give the heatmap more room, lower it to give the left plots more.
    // Every layout computation below that used to hardcode "half the
    // window" for this split (the initial winW seed, the per-frame winW
    // update, and the resize handler's newLeftW) now derives it from this
    // one variable instead. Not `constexpr` -- Tab flips this between 0.5
    // and 1.0 at runtime (see its key handler below) to send the heatmap
    // "fullscreen", hiding the left panel stack entirely.
    float kHeatmapWidthFraction = 0.5f;

    // `winW` is deliberately the *left half* of the window from here on --
    // the CWT scalogram (see "CWT scalogram" above) occupies the right half,
    // so every panel/grid/texture calculation downstream that already used
    // `winW` for "the window's width" now naturally confines itself to the
    // left half instead. `fullWinW` is the actual window width, used only by
    // whole-window concerns: the help screen, the startup
    // hint, and the resize handler's delta math.
    // Query the real window size rather than trusting WIN_W/WIN_H here: the
    // window is created SDL_WINDOW_FULLSCREEN (see SDL_CreateWindow above),
    // so the actual surface is whatever the display's native resolution is,
    // not the WIN_W/WIN_H requested size. This can still race the WM/
    // compositor's own asynchronous fullscreen transition, though -- see
    // pendingInitialViewFits below the main loop's start for how the first
    // few frames catch and correct a stale query here.
    int fullWinW = WIN_W, fullWinH = WIN_H;
    SDL_GetWindowSize(window, &fullWinW, &fullWinH);
    int winW = (int)((float)fullWinW * (1.0f - kHeatmapWidthFraction)), winH = fullWinH;

    float scaleX, scaleY, panX, panY;
    float tScaleX, tScaleY, tPanX, tPanY;

    // Independent time-axis pan/zoom for the wavelet panel (GRID mode,
    // panel index 0 -- topmost). Decoupled from panX/scaleX above so
    // scrolling/dragging it doesn't move the input/convolution panels,
    // which share the recording's actual timeline and stay locked
    // together; the wavelet's natural timescale (its own short kernel
    // duration) is otherwise wildly different from the ~seconds/minutes
    // duration those two are viewed at.
    float scaleXW, panXW;
    float tScaleXW, tPanXW;

    auto resetView = [&]() {
        scaleX = (float)(winW - 100) / (float)std::max(duration, 1e-6);
        scaleY = (float)(winH - 100) * 0.5f; // amplitude ±1 must fit above AND below center
        panX   = 50.0f;
        panY   = (float)winH * 0.5f;         // zero-amplitude line at vertical center
        tScaleX = scaleX; tScaleY = scaleY; tPanX = panX; tPanY = panY;
    };
    resetView();

    // Fits panXW/scaleXW to morletUnit2x's current duration, centering it in
    // the wavelet panel -- called synchronously on every Z/X/Space press
    // (right after rebuildWaveletDisplayOnly, which updates
    // morletUnit2x itself first) and once more, as a safety net, whenever the debounced
    // background rebuild of the same shape lands (see the convBuildReady
    // poll below), so the mother wavelet stays centered through every shape
    // change rather than only ones that happen to change the sample count.
    auto resetWaveletView = [&]() {
        double waveletDuration = (double)morletUnit2x.size() / (sampleRate * 2.0);
        scaleXW = (float)(winW - 100) / (float)std::max(waveletDuration, 1e-6);
        panXW   = 50.0f;
        tScaleXW = scaleXW; tPanXW = panXW;
    };
    resetWaveletView();

    // Independent vertical (scale) pan/zoom for the CWT scalogram, in
    // whichever axis mode is currently selected (see heatmapLogAxis):
    // screenY = panYH + hzToAxis(hz) * scaleYH (see hzToAxis/axisToHz/
    // axisRange above). Lets the scalogram's Y-axis be
    // scrolled/zoomed into a sub-range of scales, same "own axis" idea as
    // scaleXW/panXW above but vertical.
    float scaleYH, panYH;
    float tScaleYH, tPanYH;
    auto resetHeatmapView = [&]() {
        scaleYH = (float)winH / (float)std::max(axisRange(), 1e-6);
        panYH   = -(float)hzToAxis(hzRange.hi) * scaleYH; // hzToAxis(hzRange.hi) == 0 -> y=0 (top)
        tScaleYH = scaleYH; tPanYH = panYH;
    };
    resetHeatmapView();

    // GRID-mode panel geometry (left half): each of the numSeries panels
    // used to get an equal 1/numSeries slice of winH. kConvBandPanelIndex
    // (the rainbow-colored CONVOLUTION BAND panel) now gets exactly half
    // that old equal share instead, and the freed winH/(2*numSeries) worth
    // of space is split evenly across the other numSeries-1 panels, rather
    // than everyone getting an equal slice. See PanelLayout (panel_layout.hpp)
    // for the weight derivation -- pulled out into its own header, with its
    // own unit tests, so this tiling math (topY/heightPx/indexAtY have to
    // stay consistent with each other or panels gap/overlap/misroute clicks)
    // isn't just inline lambdas closing over main()'s local state.
    PanelLayout panelLayoutGeom(numSeries, kConvBandPanelIndex);
    auto panelTopY     = [&](int si) { return panelLayoutGeom.topY(si, (float)winH); };
    auto panelHeightPx = [&](int si) { return panelLayoutGeom.heightPx(si, (float)winH); };
    auto panelIndexAtY = [&](float y) -> int { return panelLayoutGeom.indexAtY(y, (float)winH); };

    bool  dragging = false, draggingWavelet = false, draggingHeatmap = false;
    float dragSMX = 0, dragSMY = 0, dragSPX = 0, dragSPY = 0, dragSPXW = 0, dragSPYH = 0;
    float mouseX = 0, mouseY = 0;

    const Uint64 perfFreq = SDL_GetPerformanceFrequency();
    Uint64 lastTick = SDL_GetPerformanceCounter();
    bool showHelp = false; // toggled via F1

    // Debounce state for the wavelet's shape parameters (envelope width,
    // Z/X inner frequency): each press only updates its target and stamps
    // the tick it happened at; the actual (expensive, whole-recording)
    // recompute fires once no new press of either kind has landed for
    // kHorizSettleSeconds, so holding/mashing the keys stays instant and
    // only the final settled values get recomputed. Not snapped back to
    // firing the instant keys stop, so a natural typing/tapping cadence --
    // a brief pause mid-adjustment while deciding the next press -- doesn't
    // itself trigger an expensive recompute. 0.25s (not the original 0.6s)
    // is still comfortably longer than an OS key-repeat interval (typically
    // 30-50ms once auto-repeat kicks in), so mashing/holding a key still
    // coalesces into a single recompute the same way -- it just fires
    // sooner once the user actually stops, which matters more now that the
    // recompute itself is fast (the large-prime-length hang fix in
    // makeAnalyticWavelet -- see wavelet.hpp -- and TBB parallelism mean
    // the settle window, not the FFT convolution, was the dominant felt
    // latency here).
    bool         waveletDirty = false;
    Uint64       waveletChangeTick = 0;
    constexpr double kHorizSettleSeconds = 0.25;

    // The scalogram rebuild that a Z/X (or Space, family-change) press
    // eventually triggers is far more expensive than the wavelet-trace
    // recompute above, and starting it right at kHorizSettleSeconds meant
    // it began competing for TBB workers with the *next* Z/X press almost
    // immediately -- felt like every keystroke while editing the wavelet
    // shape was fighting a heatmap rebuild. heatmapBuildPendingSettle defers
    // just that one call an extra second past the last change (still keyed
    // off the same waveletChangeTick), so a burst of Z/X tapping stays
    // snappy and the heatmap only starts once editing has actually paused.
    bool              heatmapBuildPendingSettle = false;
    constexpr double  kHeatmapSettleSeconds = 1.0;

    // Hover-convolution debounce state (see kHoverSettleSeconds above) --
    // hoverConvTarget/hoverConvChangeTick track tuningAtCursor the same way
    // waveletDirty/waveletChangeTick track horizScaleTarget; both settle
    // checks live in the main loop below.
    WaveletTuning hoverConvTarget{1.0, 1.0};
    Uint64 hoverConvChangeTick = 0;

    // "Press F1 for help" flashes at the top of the screen for 2.5s on startup.
    const Uint64 startTick = lastTick;
    const Uint64 startHintUntilTick = startTick + (Uint64)(2.5 * (double)perfFreq);

    // Adaptive supersampling for waveform antialiasing. The waveform is drawn
    // into an offscreen texture at `ss` times the window's resolution, then
    // blitted back at 1x with linear filtering; the GPU's bilinear downfilter
    // does the actual antialiasing. Kept transparent so grid/axis/text (drawn
    // at native resolution, unaffected) show through underneath and stay crisp.
    //
    // Redoing that at a high factor (e.g. 16x -> 256 samples per output pixel)
    // every single frame would cost real GPU time for no visible benefit while
    // the view is static. So: while the user is actively panning/zooming,
    // redraw every frame into a small, cheap `waveTexLo` (fixed low factor) for
    // snappiness; once the view has been still for a moment, redraw once into
    // `waveTexHi` at the configured high-fidelity factor and just keep
    // re-blitting that cached texture (a near-free textured quad) until the
    // view actually changes again.
    int ssQuality = 16;                   // configurable via +/- : 2, 4, 8, or 16
    // `ss` doubles as the column-binning width (samplesPerCol = sampleRate /
    // (ss*scaleX)), not just an antialiasing factor -- too low a value here
    // doesn't just look less smooth, it bins in more raw samples per column
    // and shows a visibly coarser/blockier envelope than the settled
    // high-fidelity pass, which then pops to the finer shape once still.
    // Deliberately well below the default ssQuality above: dragging redraws
    // this every frame, so it stays cheap even though that means a visibly
    // coarser/softer envelope than the settled pass until the view stops
    // moving -- see downsampleMipChain's comment for the other reason the
    // interactive pass looks softer (it skips the box-filter downsample too).
    constexpr int kSSInteractive = 2;

    bool showGrid = true; // toggled via 'G'

    // Tab: hides the left panel stack and its legends/grid/ticks entirely,
    // stretching the whole (unzoomed, unpanned) heatmap texture edge-to-edge
    // instead. Deliberately just a draw-time switch -- no resize, no rebuild,
    // no pan/scale rescaling -- since flipping kHeatmapWidthFraction and
    // rescaling the view through applyLeftPanelResize/retargetHeatmapIfNeeded
    // (the previous approach) is what broke the layout.
    bool heatmapFullscreen = false; // toggled via Tab

    // Fixed white/dark boundary for the left-side plots: no longer
    // user-adjustable (1-9 now controls the heatmap's own gamma instead --
    // see heatmapGammaLevel), left at what was previously the default
    // level. See GammaCurve and its use in drawWaveform.
    constexpr int kWaveformGammaLevel = 5;
    GammaCurve curve{ globalPeak, kWaveformGammaLevel };

    SDL_Texture* waveTexLo = nullptr; int waveTexLoW = 0, waveTexLoH = 0;
    SDL_Texture* waveTexHi = nullptr; int waveTexHiW = 0, waveTexHiH = 0;
    // Holds the hi-res pass after mip-chain downsampling to native resolution
    // (see downsampleMipChain below) so the per-frame blit stays a cheap 1:1
    // copy instead of redoing the downsample every frame.
    SDL_Texture* waveTexHiFinal = nullptr; int waveTexHiFinalW = 0, waveTexHiFinalH = 0;

    // CWT scalogram texture: sized to match heatmapLiveRows/Cols (fixed at
    // startup, but F6's coarse toggle recreates it -- see heatmapTexW/H and
    // its recreation check below), independent of window size (the visible
    // time range is selected via the source rect at blit time instead, same
    // idea as the waveform hi-res texture's fixed supersample size),
    // re-uploaded whenever a row lands.
    int heatmapTexW = heatmapLiveCols, heatmapTexH = heatmapLiveRows;
    SDL_Texture* heatmapTex = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGBA8888,
                                                 SDL_TEXTUREACCESS_STREAMING, heatmapTexW, heatmapTexH);
    if (heatmapTex) SDL_SetTextureScaleMode(heatmapTex, SDL_SCALEMODE_LINEAR);
    else SDL_Log("scalogram texture alloc failed at %dx%d: %s", heatmapTexW, heatmapTexH, SDL_GetError());

    // Scratch buffers for the heatmap recolor pass below (the texture-upload
    // site further down) -- kept alive across frames and just resize()d in
    // place instead of being declared fresh (and thus heap-allocated) inside
    // the per-frame block that uses them. std::vector::resize is a no-op
    // once capacity already covers the requested size, so re-running a build
    // at the same dims (the overwhelmingly common case, including a window
    // resize that doesn't change heatmapLiveRows/Cols at all -- see
    // retargetHeatmapIfNeeded's own comment on why a plain resize doesn't
    // retarget these) costs nothing here; only an actual grow (a bigger
    // window, or F6/F7/F8 raising row count) ever reallocates, and never
    // shrinks capacity back down, so it can't thrash on repeated toggles
    // either.
    std::vector<Uint32> heatmapPixels;
    std::vector<int>    heatmapEffectiveRow;

    // CONVOLUTION BAND texture: a single row of kConvBandCols pixels,
    // stretched to fill the whole panel height at blit time -- fixed size
    // (unlike heatmapTex, its width never changes), re-uploaded whenever
    // convBandTexDirty is set (see its declaration above).
    SDL_Texture* convBandTex = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGBA8888,
                                                  SDL_TEXTUREACCESS_STREAMING, kConvBandCols, 1);
    if (convBandTex) SDL_SetTextureScaleMode(convBandTex, SDL_SCALEMODE_LINEAR);
    else SDL_Log("convolution band texture alloc failed at %dx1: %s", kConvBandCols, SDL_GetError());

    // Cache for downsampleMipChain's intermediate halving-step textures below:
    // reused across frames instead of SDL_CreateTexture/SDL_DestroyTexture-ing
    // them on every hi-quality redraw. Indexed by step (0 = first halving of
    // the oversized source); a step's texture is only recreated when the size
    // it needs actually changes (window resize, AA quality change, etc).
    std::vector<SDL_Texture*> mipChainTemps;
    std::vector<std::pair<int, int>> mipChainSizes;

    bool  hiResValid  = false;
    Mode  cachedMode  = mode;
    int   cachedWinW = 0, cachedWinH = 0, cachedSSQuality = 0;
    float cachedPanX = 0, cachedPanY = 0, cachedScaleX = 0, cachedScaleY = 0;
    float cachedPanXW = 0, cachedScaleXW = 0;


    // Bytes a single RGBA8 supersampled waveform texture (winW*ss x
    // winH*ss) is allowed to reach -- 256 MiB is generous enough for real
    // supersampling quality at typical window sizes, while still bounding
    // the *worst* case (a large/fullscreen window at the default ssQuality
    // of 16) to something that doesn't come close to exhausting a modern
    // machine's memory. Needed because maxTexSize below only bounds a
    // single axis against the GPU's max 2D texture dimension -- a texture
    // can sit comfortably within that per-axis limit while still reaching
    // the better part of a gigabyte, since its actual byte size scales with
    // the *square* of both window size and ss (each axis independently
    // multiplied by ss). A fullscreen window on a large/high-DPI display
    // hitting exactly that combination (via ensureTex/downsampleMipChain
    // below) is what was actually driving runaway memory use, not a leak.
    constexpr Sint64 kMaxWaveTexBytes = 256ll * 1024 * 1024;

    // Largest ss that still keeps winW*ss and winH*ss within maxTexSize,
    // *and* keeps the resulting texture's total byte size within
    // kMaxWaveTexBytes.
    auto clampSS = [&](int ss) {
        int m = std::min(maxTexSize / std::max(winW, 1), maxTexSize / std::max(winH, 1));
        double areaLimitSS = std::sqrt((double)kMaxWaveTexBytes /
                                        (4.0 * std::max(winW, 1) * std::max(winH, 1)));
        m = std::min(m, std::max(1, (int)areaLimitSS));
        return std::clamp(ss, 1, std::max(1, m));
    };

    auto ensureTex = [&](SDL_Texture*& tex, int& tw, int& th, int ss) -> bool {
        // Clamped to at least 1px: winW hits exactly 0 when Tab has sent the
        // heatmap fullscreen (kHeatmapWidthFraction == 1.0) -- the left
        // panel stack is invisible then anyway (a 0-width blit rect), so a
        // throwaway 1x1 texture is harmless and avoids SDL_CreateTexture
        // failing outright (and re-failing, and logging, every single frame)
        // on a literal 0 dimension.
        int needW = std::max(1, winW * ss), needH = std::max(1, winH * ss);
        if (tex && tw == needW && th == needH) return false;
        if (tex) SDL_DestroyTexture(tex);
        tex = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGBA8888,
                                 SDL_TEXTUREACCESS_TARGET, needW, needH);
        tw = needW; th = needH;
        if (tex) {
            SDL_SetTextureScaleMode(tex, SDL_SCALEMODE_LINEAR);
            SDL_SetTextureBlendMode(tex, SDL_BLENDMODE_BLEND);
        } else {
            SDL_Log("waveform texture alloc failed at %dx%d: %s", needW, needH, SDL_GetError());
        }
        return true;
    };

    // A single LINEAR-filtered blit straight from an ss-times-oversized
    // texture down to native size only ever samples a 2x2 texel neighborhood
    // in *source* space -- at ss=8 that covers 1/16th of each axis's true
    // footprint, so most of the supersampled detail is just aliased past
    // rather than averaged in. Repeatedly halving instead (each step is a
    // true 2:1 reduction, where a 2x2 LINEAR sample legitimately covers the
    // whole source footprint of each output texel) approximates a proper box
    // filter over the full ss x ss neighborhood. Renders into `dst`
    // (already sized dstW x dstH); leaves the render target reset to the
    // screen afterward.
    auto downsampleMipChain = [&](SDL_Texture* src, int srcW, int srcH,
                                   SDL_Texture* dst, int dstW, int dstH) {
        SDL_Texture* cur = src;
        int curW = srcW, curH = srcH;
        size_t step = 0;
        while (curW > dstW * 2 && curH > dstH * 2) {
            int nextW = std::max(dstW, curW / 2);
            int nextH = std::max(dstH, curH / 2);

            if (step >= mipChainTemps.size()) {
                mipChainTemps.push_back(nullptr);
                mipChainSizes.push_back({0, 0});
            }
            if (mipChainSizes[step] != std::pair(nextW, nextH)) {
                if (mipChainTemps[step]) SDL_DestroyTexture(mipChainTemps[step]);
                mipChainTemps[step] = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGBA8888,
                                                         SDL_TEXTUREACCESS_TARGET, nextW, nextH);
                mipChainSizes[step] = {nextW, nextH};
                if (mipChainTemps[step]) {
                    SDL_SetTextureScaleMode(mipChainTemps[step], SDL_SCALEMODE_LINEAR);
                    SDL_SetTextureBlendMode(mipChainTemps[step], SDL_BLENDMODE_BLEND);
                }
            }
            SDL_Texture* next = mipChainTemps[step];
            if (!next) break;

            SDL_SetRenderTarget(renderer, next);
            SDL_SetRenderDrawColor(renderer, 0, 0, 0, 0);
            SDL_RenderClear(renderer);
            SDL_RenderTexture(renderer, cur, nullptr, nullptr);
            cur = next; curW = nextW; curH = nextH;
            ++step;
        }
        // Fewer steps needed than before (e.g. AA quality lowered, window
        // shrunk) -- drop the now-unused trailing cached textures instead of
        // holding onto oversized ones forever.
        while (mipChainTemps.size() > step) {
            SDL_DestroyTexture(mipChainTemps.back());
            mipChainTemps.pop_back();
            mipChainSizes.pop_back();
        }

        SDL_SetRenderTarget(renderer, dst);
        SDL_SetRenderDrawColor(renderer, 0, 0, 0, 0);
        SDL_RenderClear(renderer);
        SDL_RenderTexture(renderer, cur, nullptr, nullptr);
        SDL_SetRenderTarget(renderer, nullptr);
    };

    bool running = true;
    SDL_Event ev;

    // Reset here rather than trusting the value from near the top of main():
    // everything between there and here (WAV decode, SDL/window/renderer
    // init, pyramid build) would otherwise get counted as "frame 1", making
    // its dt meaningless. startTick (the F1-hint fade timer)
    // deliberately keeps the original app-start value instead.
    lastTick = SDL_GetPerformanceCounter();

    // The window is created SDL_WINDOW_FULLSCREEN, but the WM/compositor
    // applies that sizing asynchronously -- the one-shot SDL_GetWindowSize
    // query above (right after SDL_CreateWindow, used to seed the very
    // first resetView/resetWaveletView/resetHeatmapView call) can still
    // race that transition and see the small requested WIN_W/WIN_H, same
    // "not actually mapped/exposed yet" timing that also makes the first
    // few frames' dt unreliable. Re-fit the three views once more on each of the
    // first few real frames, against whatever size SDL_GetWindowSize
    // reports *then* -- by a handful of frames in, the compositor has
    // reliably finished applying the real fullscreen size, so this
    // guarantees a correctly-centered starting view regardless of exactly
    // how many frames the transition actually took. A plain fixed count
    // rather than a "did the size change" check: cheap, doesn't need extra
    // state, and completes well within the time it'd take a user to
    // interact with the still-loading window anyway.
    int pendingInitialViewFits = 5;

    // Rescales the left-plot-stack + heatmap views around a new left-panel
    // width/window height, keeping each axis's current center fixed --
    // shared by the real SDL_EVENT_WINDOW_RESIZED handler below and by the
    // Tab key handler, since a Tab-triggered kHeatmapWidthFraction flip
    // changes the left-panel width exactly the way an actual window resize
    // would, just without the window itself changing size.
    //
    // Takes the OLD left-panel width/window height explicitly (rather than
    // reading winW/winH out of the enclosing scope) because by the time the
    // real SDL_EVENT_WINDOW_RESIZED handler below runs, winW/winH have
    // already been overwritten with the *new* size -- the per-frame
    // SDL_GetWindowSize call at the top of the loop runs before events are
    // polled, so it always wins the race against the resize event describing
    // that same change. Reading winW/winH there instead of taking explicit
    // old values made factorX/factorY collapse to ~1.0 (new-over-new instead
    // of new-over-old), silently turning every real window resize into a
    // no-op rescale: pan/scale never actually recalibrated to the new size,
    // which is what made the scalogram (and, less obviously, the waveform
    // panels' own pan/zoom) disappear or land somewhere off-panel after
    // resizing. The Tab call site doesn't have this problem -- it flips
    // kHeatmapWidthFraction and calls this before winW is ever recomputed
    // for that change, so winW read directly really was still "old" there --
    // but taking explicit parameters here means both call sites are correct
    // by construction instead of one relying on incidental ordering.
    auto applyLeftPanelResize = [&](float oldLeftW, float oldWinH, float newFullWinW, float newWinH) {
        float newLeftW = newFullWinW * (1.0f - kHeatmapWidthFraction);
        float factorX  = newLeftW / std::max(oldLeftW, 1.0f);
        float factorY  = newWinH  / std::max(oldWinH, 1.0f);
        auto rescale = [](float& scale, float& pan, float oldCenter, float newCenter,
                           float factor, float lo, float hi) {
            float world = (oldCenter - pan) / scale;
            scale = std::clamp(scale * factor, lo, hi);
            pan = newCenter - world * scale;
        };
        rescale(scaleX,  panX,  oldLeftW * 0.5f, newLeftW * 0.5f, factorX, 1e-2f, 1e9f);
        rescale(scaleY,  panY,  oldWinH  * 0.5f, newWinH  * 0.5f, factorY, 1.0f,  1e7f);
        rescale(scaleXW, panXW, oldLeftW * 0.5f, newLeftW * 0.5f, factorX, 1e-2f, 1e9f);
        rescale(scaleYH, panYH, oldWinH  * 0.5f, newWinH  * 0.5f, factorY, 1.0f,  1e7f);
        tScaleX = scaleX; tPanX = panX;
        tScaleY = scaleY; tPanY = panY;
        tScaleXW = scaleXW; tPanXW = panXW;
        tScaleYH = scaleYH; tPanYH = panYH;
    };

    // Recomputes the pixel-perfect row/col target (kHeatmapRowsFine/ColsFine
    // -- every detail mode's build target derives from these, see
    // heatmapRowStride) from the *current* window/panel size and
    // heatmapMode, and rebuilds only if that target actually changed.
    // Computes the left-panel width itself rather than trusting the outer
    // `winW`, since callers other than the per-frame top-of-loop (Tab,
    // F6/F7/F8) run mid-frame, before `winW` has been refreshed for a
    // kHeatmapWidthFraction change that just happened. Shared by the
    // startup settle block below, Tab, and F6/F7/F8.
    auto retargetHeatmapIfNeeded = [&] {
        int newWinW = (int)((float)fullWinW * (1.0f - kHeatmapWidthFraction));
        int pixelPerfectRows = std::max(1, winH);
        int pixelPerfectCols = std::max(1, fullWinW - newWinW);
        kHeatmapRowsFine = pixelPerfectRows;
        kHeatmapColsFine = pixelPerfectCols;
        int targetRows = std::max(1, pixelPerfectRows / heatmapRowStride(heatmapMode));
        int targetCols = pixelPerfectCols;
        if (targetRows != heatmapBuiltRows || targetCols != heatmapBuiltCols) startHeatmapBuild();
    };

    while (running) {
        const Uint64 now = SDL_GetPerformanceCounter();
        const float  dt  = (float)(now - lastTick) / (float)perfFreq;
        lastTick = now;
        // Saved before this frame's SDL_GetWindowSize overwrites winW/winH
        // with the live (post-resize) size -- SDL_EVENT_WINDOW_RESIZED,
        // polled further down this same frame, needs the size from *before*
        // this change to compute its rescale factor; see
        // applyLeftPanelResize's own comment on why reading winW/winH at
        // that point instead would already be too late.
        const int preResizeWinW = winW, preResizeWinH = winH;
        SDL_GetWindowSize(window, &fullWinW, &winH);
        winW = (int)((float)fullWinW * (1.0f - kHeatmapWidthFraction));
        if (pendingInitialViewFits > 0) {
            resetView();
            resetWaveletView();
            resetHeatmapView();
            // kHeatmapRowsFine/kHeatmapColsFine started out as a placeholder
            // (see their own declaration) since the window's real size
            // wasn't known yet at that point in startup -- retarget on
            // EVERY one of these settle iterations (not just the last),
            // since there's no reliable way to know from here which frame
            // is the one where the compositor has actually finished the
            // fullscreen transition; a version of this that only retargeted
            // on the fixed last iteration got stuck permanently sized for
            // whatever (possibly still pre-fullscreen) size that one frame
            // happened to see, if the transition hadn't settled by then.
            // Calling this every iteration used to mean dispatching a real
            // background build against each intermediate size only to throw
            // it away moments later (the "small screen, heatmap starts
            // building, then visibly restarts" symptom startHeatmapBuild's
            // own site -- deliberately left uncalled before this loop --
            // still describes) -- but heatmapBuildGeneration now makes a
            // superseded build's still-unstarted rows abort within about one
            // row's worth of time instead of running to completion, so a
            // wrong intermediate size costs a near-instant abort here, not a
            // wasted full rebuild.
            retargetHeatmapIfNeeded();
            --pendingInitialViewFits;
        }

        // Which panel (GRID mode only) a given screen point falls in; -1 in
        // OVERLAY mode (single shared viewport) or when x is over the right-
        // half CWT scalogram, which isn't row-divided like the left half.
        // Panel 0 is always the wavelet (see the series-order comment
        // above).
        auto panelIndexAt = [&](float x, float y) -> int {
            if (mode != Mode::GRID || numSeries <= 0 || x >= (float)winW) return -1;
            return panelIndexAtY(y);
        };

        while (SDL_PollEvent(&ev)) {
            switch (ev.type) {
            case SDL_EVENT_QUIT: running = false; break;

            case SDL_EVENT_KEY_DOWN:
                switch (ev.key.key) {
                case SDLK_ESCAPE: running = false; break;
                case SDLK_HOME: resetView(); resetWaveletView(); resetHeatmapView(); break;
                case SDLK_F1:
                    showHelp = !showHelp;
                    break;
                case SDLK_TAB:
                    heatmapFullscreen = !heatmapFullscreen;
                    break;
                case SDLK_G:
                    showGrid = !showGrid;
                    break;
                case SDLK_M:
                    mode = (mode == Mode::OVERLAY) ? Mode::GRID : Mode::OVERLAY;
                    break;
                case SDLK_SPACE:
                    // Cycles through every registered mother-wavelet family
                    // (mother_wavelet.hpp's motherWavelets() -- the two
                    // built-ins from mother_wavelets.cpp, in their
                    // registration order there, plus any third-party one
                    // linked in alongside them) and wraps back to the
                    // first. This redefines the kernel entirely, same as a
                    // Z/X press, so it goes through the same debounced
                    // rebuild path.
                    waveletFamily = (waveletFamily + 1) % (int)motherWavelets().size();
                    horizScaleTarget = clampWaveletScale(waveletFamily, horizScaleTarget, freqScaleTarget);
                    waveletDirty = true;
                    waveletChangeTick = now;
                    rebuildWaveletDisplayOnly(waveletFamily, horizScaleTarget, freqScaleTarget);
                    hiResValid = false; // freshly rebuilt kernel must redraw next frame, not wait for a pan/zoom or the debounced conv build to invalidate the cache
                    resetWaveletView(); // keep the mother wavelet centered through every shape change
                    break;
                case SDLK_PLUS: case SDLK_EQUALS: case SDLK_KP_PLUS:
                    ssQuality = std::min(ssQuality * 2, 16);
                    break;
                case SDLK_MINUS: case SDLK_KP_MINUS:
                    ssQuality = std::max(ssQuality / 2, 2);
                    break;
                case SDLK_1: case SDLK_2: case SDLK_3: case SDLK_4: case SDLK_5:
                case SDLK_6: case SDLK_7: case SDLK_8: case SDLK_9:
                    heatmapGammaLevel = (int)(ev.key.key - SDLK_1) + 1;
                    heatmapTexDirty = true; // nothing else marks the texture dirty on a gamma-only change
                    break;
                case SDLK_Z:
                    // Only families with a reference-frequency shape
                    // parameter (Morlet) respond -- Mexican Hat is a fixed
                    // shape, so Z/X do nothing while it's active.
                    if (motherWavelets()[waveletFamily]->hasFrequencyParam()) {
                        freqScaleTarget = std::clamp(freqScaleTarget * kScaleStep, kFreqScaleMin, kFreqScaleMax);
                        horizScaleTarget = clampWaveletScale(waveletFamily, horizScaleTarget, freqScaleTarget);
                        waveletDirty = true;
                        waveletChangeTick = now;
                        rebuildWaveletDisplayOnly(waveletFamily, horizScaleTarget, freqScaleTarget);
                        hiResValid = false; // freshly rebuilt kernel must redraw next frame, not wait for a pan/zoom or the debounced conv build to invalidate the cache
                        resetWaveletView(); // keep the mother wavelet centered through every shape change
                    }
                    break;
                case SDLK_X:
                    // See SDLK_Z.
                    if (motherWavelets()[waveletFamily]->hasFrequencyParam()) {
                        freqScaleTarget = std::clamp(freqScaleTarget / kScaleStep, kFreqScaleMin, kFreqScaleMax);
                        horizScaleTarget = clampWaveletScale(waveletFamily, horizScaleTarget, freqScaleTarget);
                        waveletDirty = true;
                        waveletChangeTick = now;
                        rebuildWaveletDisplayOnly(waveletFamily, horizScaleTarget, freqScaleTarget);
                        hiResValid = false; // freshly rebuilt kernel must redraw next frame, not wait for a pan/zoom or the debounced conv build to invalidate the cache
                        resetWaveletView(); // keep the mother wavelet centered through every shape change
                    }
                    break;
                case SDLK_W:
                    vertGain = std::clamp(vertGain * (float)kScaleStep, kMinDisplayGain, kMaxDisplayGain);
                    applyVertGain();
                    hiResValid = false;
                    break;
                case SDLK_S:
                    vertGain = std::clamp(vertGain / (float)kScaleStep, kMinDisplayGain, kMaxDisplayGain);
                    applyVertGain();
                    hiResValid = false;
                    break;
                case SDLK_O:
                    if (!searching) {
                        searching      = true;
                        searchNeedsRun = true;
                    }
                    break;
                case SDLK_F6:
                case SDLK_F7:
                case SDLK_F8:
                    // Selects one of three explicit row-density presets --
                    // F6 coarse (16px-tall bands), F7 medium (4px-tall
                    // bands, the default), F8 pixel-perfect (one row per
                    // screen pixel, what used to be the only "fine" mode).
                    // Column count doesn't change between them -- see
                    // heatmapRowStride's own comment. Each press sets the
                    // mode outright rather than toggling (idempotent on a
                    // repeat press of the same key), then retargets/rebuilds
                    // via the same helper Tab and the startup settle use.
                    heatmapMode = (ev.key.key == SDLK_F6) ? HeatmapDetail::Coarse
                                : (ev.key.key == SDLK_F7) ? HeatmapDetail::Medium
                                                           : HeatmapDetail::PixelPerfect;
                    retargetHeatmapIfNeeded();
                    break;
                case SDLK_L:
                    // Toggles the scalogram's Y-axis between the classic
                    // log(scale) convention (default -- see heatmapLogAxis's
                    // own comment) and frequency-linear. resetHeatmapView
                    // first, since panYH/scaleYH were fit to the *old*
                    // mode's axisRange() -- reusing them against the new
                    // mode's wildly different range would misplace the
                    // whole scalogram. Then re-runs the build so the row
                    // grid itself (not just the display) is evenly spaced
                    // in the newly selected mode -- same "redefines the
                    // whole grid" path F6 above uses.
                    heatmapLogAxis = !heatmapLogAxis;
                    resetHeatmapView();
                    startHeatmapBuild();
                    break;
                case SDLK_H:
                    // Toggles the scalogram/CONVOLUTION BAND phase colorway
                    // between this project's default (carrier-relative
                    // residual -- stable hue at a genuine match) and raw
                    // absolute phase (the pywavelet/matplotlib convention --
                    // see docs/phase.md and computeHeatmapRow's own comment in
                    // wavelet.hpp). Geometry/normalization is untouched, so
                    // no resetHeatmapView; both panels still need their
                    // phase actually recomputed under the new convention
                    // though, so this fires the same background rebuild
                    // calls (startHeatmapBuild/requestConvBuild) the Z/X
                    // settle path eventually makes -- called directly here,
                    // not debounced, since a discrete on/off flip (unlike a
                    // continuously-adjustable shape parameter) has nothing
                    // to coalesce.
                    heatmapAbsolutePhase = !heatmapAbsolutePhase;
                    startHeatmapBuild();
                    requestConvBuild(waveletFamily, horizScale, freqScale);
                    break;
                case SDLK_N:
                    // Toggles the scalogram's magnitude scale between equal
                    // amplitude and L2 energy -- see heatmapAmplitudeNorm.
                    // Same immediate rebuild as 'H'; only the scalogram, as
                    // the conv band is self-normalized. Drops any pending
                    // post-search brightness seed: it was converted into
                    // the old mode's units (see the 'O' call site).
                    heatmapAmplitudeNorm = !heatmapAmplitudeNorm;
                    nextHeatmapMaxSeed = -1.0f;
                    startHeatmapBuild();
                    break;
                default: break;
                }
                break;

            case SDL_EVENT_MOUSE_BUTTON_DOWN:
                if (ev.button.button == SDL_BUTTON_LEFT) {
                    dragging = true;
                    dragSMX = ev.button.x; dragSMY = ev.button.y;
                    dragSPX = tPanX; dragSPY = tPanY;
                    dragSPXW = tPanXW;
                    dragSPYH = tPanYH;
                    // A drag starting over the wavelet (top) panel pans its
                    // own independent time axis for the whole gesture, even
                    // if the mouse later crosses into another panel's row.
                    draggingWavelet = (panelIndexAt(ev.button.x, ev.button.y) == 0);
                    // A drag starting over the scalogram pans its own
                    // independent scale axis (vertically) for the whole
                    // gesture, in addition to the shared time axis below.
                    draggingHeatmap = (ev.button.x >= (float)winW);
                }
                break;
            case SDL_EVENT_MOUSE_BUTTON_UP:
                if (ev.button.button == SDL_BUTTON_LEFT) dragging = false;
                break;

            case SDL_EVENT_MOUSE_MOTION:
                mouseX = ev.motion.x; mouseY = ev.motion.y;
                if (dragging) {
                    float dx = ev.motion.x - dragSMX;
                    float dy = ev.motion.y - dragSMY;
                    if (draggingWavelet) panXW = tPanXW = dragSPXW + dx;
                    else                 panX  = tPanX  = dragSPX  + dx;
                    if (mode == Mode::OVERLAY) panY = tPanY = dragSPY + dy;
                    if (draggingHeatmap)       panYH = tPanYH = dragSPYH + dy;
                }
                break;

            case SDL_EVENT_MOUSE_WHEEL: {
                // Scale by the actual delta rather than just its sign: a
                // fixed per-event step made a fast flick (which fires a
                // burst of wheel events in a single frame on a smooth-
                // scrolling trackpad) apply that same full-size step
                // repeatedly, jumping several multiples of 1.12x before the
                // pan/scale smoothing below could catch up. Raising 1.12 to
                // the actual delta makes the zoom rate track the physical
                // gesture instead of being quantized to one step per event.
                float wheelY = std::clamp(ev.wheel.y, -8.0f, 8.0f);
                float f = std::pow(1.12f, wheelY);
                // Zoom whichever time axis the cursor is over: the wavelet
                // panel's own, or the shared input/convolution/scalogram one.
                bool overWavelet = (panelIndexAt(ev.wheel.mouse_x, ev.wheel.mouse_y) == 0);
                bool overHeatmap = (ev.wheel.mouse_x >= (float)winW);
                float& zPanX   = overWavelet ? tPanXW   : tPanX;
                float& zScaleX = overWavelet ? tScaleXW : tScaleX;
                // The heatmap is drawn shifted right by winW (see heatX0 in
                // its own draw block) but shares the exact same panX/scaleX
                // mapping the panels to its left use -- the zoom pivot has
                // to be in that same *local*, un-shifted coordinate space,
                // or it lands winW pixels off from where the cursor
                // actually is, which is what made zooming over the
                // scalogram feel like the content ran away from the
                // cursor instead of zooming into it.
                float zoomPivotX = overHeatmap ? (ev.wheel.mouse_x - (float)winW) : ev.wheel.mouse_x;
                float nsx = std::clamp(zScaleX * f, 1e-2f, 1e9f);
                float wx  = (zoomPivotX - zPanX) / zScaleX;
                zPanX   = zoomPivotX - wx * nsx;
                zScaleX = nsx;
                // Shift held: zoom time only, leave the amplitude/scale axis
                // as-is. Otherwise OVERLAY zooms amplitude and the scalogram
                // zooms its own scale axis together with time.
                bool timeOnly = (SDL_GetModState() & SDL_KMOD_SHIFT) != 0;
                if (mode == Mode::OVERLAY && !timeOnly) {
                    float nsy = std::clamp(tScaleY * f, 1.0f, 1e7f);
                    float wy  = (tPanY - ev.wheel.mouse_y) / tScaleY;
                    tPanY   = ev.wheel.mouse_y + wy * nsy;
                    tScaleY = nsy;
                }
                if (overHeatmap && !timeOnly) {
                    float nsyH = std::clamp(tScaleYH * f, 1.0f, 1e7f);
                    float wyH  = (ev.wheel.mouse_y - tPanYH) / tScaleYH;
                    tPanYH   = ev.wheel.mouse_y - wyH * nsyH;
                    tScaleYH = nsyH;
                }
                break;
            }

            case SDL_EVENT_WINDOW_RESIZED:
                // ev.window.data1 is the new *full* window width; see
                // applyLeftPanelResize's own comment for why the rescale is
                // keyed off the left-panel width (kHeatmapWidthFraction's
                // complement) rather than the raw full-window delta, and why
                // it's a rescale (not just a re-pan) around each axis's
                // current center. preResizeWinW/H (captured at the top of
                // this frame, before SDL_GetWindowSize ran) are the "old"
                // side of that rescale -- winW/winH themselves already
                // reflect the new size by this point.
                applyLeftPanelResize((float)preResizeWinW, (float)preResizeWinH,
                                     (float)ev.window.data1, (float)ev.window.data2);
                break;
            }
        }

        // Wavelet shape recompute: fires once both targets have held steady
        // for kHorizSettleSeconds, coalescing a whole burst of
        // Z/X presses (or key-repeat while held) into a single FFT-
        // convolution pass instead of one per keystroke. Both the
        // convolution rebuild and (if needed) the scalogram rebuild are
        // *requested* here, not run here -- each launches its own
        // background thread (requestConvBuild / startHeatmapBuild) and runs
        // concurrently with the other, so this stays instant regardless of
        // how long either actually takes; see the two poll blocks below for
        // where their results land.
        if (waveletDirty && hasSettledFor(now, waveletChangeTick, perfFreq, kHorizSettleSeconds)) {
            horizScale = horizScaleTarget;
            if (motherWavelets()[waveletFamily]->hasFrequencyParam())
                freqScale = freqScaleTarget;
            waveletDirty = false;
            requestConvBuild(waveletFamily, horizScale, freqScale);
            // A shape-parameter (Z/X) or family (Space) change redefines the
            // whole wavelet family the scalogram sweeps over -- flag it so
            // the rebuild starts once kHeatmapSettleSeconds of quiet has
            // passed (see the poll below), rather than right here alongside
            // the cheap conv rebuild -- see heatmapBuildPendingSettle's own
            // declaration for why. A horizScale-only change doesn't
            // set this, since the scalogram already covers every scale.
            if (waveletFamily != heatmapFamily || std::fabs(freqScale - heatmapFreqScale) > 1e-9)
                heatmapBuildPendingSettle = true;
        }

        // Deferred scalogram rebuild: fires kHeatmapSettleSeconds (1s) after
        // the last Z/X/Space press, not kHorizSettleSeconds like the
        // conv rebuild above -- see heatmapBuildPendingSettle's declaration.
        // Still keyed off waveletChangeTick, which every one of those key
        // handlers (and the 'O' search below) stamps with `now`, so any
        // further press keeps pushing this back too.
        if (heatmapBuildPendingSettle && hasSettledFor(now, waveletChangeTick, perfFreq, kHeatmapSettleSeconds)) {
            heatmapBuildPendingSettle = false;
            startHeatmapBuild(std::max(nextHeatmapMaxSeed, 0.0f));
            nextHeatmapMaxSeed = -1.0f; // one-shot: consumed above or not needed this settle either way
        }

        // Poll: background convolution recompute finished -- swap its
        // staged result into the live buffers (same end state the old
        // synchronous rebuildWaveletAndConv left), then chase any newer
        // Z/X request that landed while it was running.
        if (convBuildReady.load()) {
            convBuildThread.join();
            convBuildBusy  = false;
            convBuildReady = false;
            // Every Z/X/Space press that triggered this build already
            // called resetWaveletView() itself, synchronously, the instant
            // it was pressed (see rebuildWaveletDisplayOnly's call sites
            // above) -- the panel should already be centered on this same
            // (family, hScale, fScale) by the time the build lands here.
            // This is just a safety-net re-fit in case anything in between
            // (a manual drag mid-build, say) left it off; always re-run it
            // rather than only on a duration/size change, so the panel
            // stays centered on every wavelet-shape change, not just ones
            // that happen to change the sample count.
            convBandMag   = std::move(convStagingBandMag);
            convBandPhase = std::move(convStagingBandPhase);
            convBandMax   = convStagingBandMax;
            rebuildWaveletDisplayOnly(convBuildFamily, convBuildH, convBuildF);
            resetWaveletView();
            hiResValid = false;
            if (!bandShown) convBandTexDirty = true; // live band changed and it's the one currently shown
            if (convBuildPending) {
                convBuildPending = false;
                requestConvBuild(convPendingFamily, convPendingH, convPendingF);
            }
        }

        // Poll: background hover-scale convolution finished -- swap its
        // staged result into the live hover buffers (the scalogram-hover
        // block further down picks these up for the CONVOLUTION BAND panel
        // while still hovering), then chase any newer hover target that
        // landed while it was running. Runs regardless of whether the mouse
        // is still hovering right now -- if it moved off the scalogram
        // mid-build, this just reaps the thread and leaves the hover band
        // unused until the next hover.
        if (hoverConvBuildReady.load()) {
            hoverConvBuildThread.join();
            hoverConvBuildBusy  = false;
            hoverConvBuildReady = false;
            hoverConvBandMag   = std::move(hoverConvStagingBandMag);
            hoverConvBandPhase = std::move(hoverConvStagingBandPhase);
            hoverConvBandMax   = hoverConvStagingBandMax;
            hoverConvLiveTuning = hoverConvBuildTuning;
            if (bandShown) convBandTexDirty = true; // hover band changed and it's the one currently shown
            if (hoverConvBuildPending) {
                hoverConvBuildPending = false;
                requestHoverConvBuild(hoverConvPendingFamily, hoverConvPendingTuning);
            }
        }

        // Poll: pick up any scalogram rows the background build has
        // finished landing since last frame -- copies just those rows into
        // the live heatmap/heatmapPhase and folds each one's own peak into
        // the running heatmapMax, which is what lets the panel fill in row
        // by row (in whatever order TBB's work-stealing scheduler happens to
        // finish them, not necessarily top to bottom) as the build
        // progresses, instead of staying blank until the whole kHeatmapRowsFine-row build
        // lands. Runs every frame a build is in flight, including the frame
        // the build actually finishes on -- see heatmapRowReady's own
        // declaration for why reading heatmapStaging here, from the main
        // thread, is safe once a row's flag reads true.
        if (heatmapBuildBusy.load()) {
            for (int r = 0; r < heatmapBuiltRows; ++r) {
                if (heatmapRowCopied[r] || !heatmapRowReady[r].load()) continue;
                const float* srcRow      = &heatmapStaging[(size_t)r * heatmapBuiltCols];
                const float* srcPhaseRow = &heatmapPhaseStaging[(size_t)r * heatmapBuiltCols];
                float*       dstRow      = &heatmap[(size_t)r * heatmapBuiltCols];
                float*       dstPhaseRow = &heatmapPhase[(size_t)r * heatmapBuiltCols];
                std::copy(srcRow, srcRow + heatmapBuiltCols, dstRow);
                std::copy(srcPhaseRow, srcPhaseRow + heatmapBuiltCols, dstPhaseRow);
                heatmapMax = std::max(heatmapMax, heatmapStagingRowMax[r]);
                heatmapRowCopied[r] = 1;
                ++heatmapRowsCopiedCount;
                heatmapTexDirty = true;
            }
        }

        // Poll: background scalogram build finished -- every row was
        // already copied in progressively above (this same frame, for the
        // last ones still pending), so there's nothing left to swap here,
        // just bookkeeping: reap the thread, then chase any newer
        // freqScale/F6 request that landed while it was running (otherwise
        // the build's fully settled: clear heatmapBuilding).
        if (heatmapBuildReady.load()) {
            heatmapThread.join();
            heatmapBuildBusy  = false;
            heatmapBuildReady = false;
            if (heatmapBuildPending) {
                heatmapBuildPending = false;
                heatmapTunings = buildRowTunings(heatmapPendingRows, heatmapPendingFamily, heatmapPendingFreqScale);
                heatmapBuiltRows = heatmapPendingRows;
                heatmapBuiltCols = heatmapPendingCols;
                beginHeatmapBuild(heatmapPendingRows, heatmapPendingCols, heatmapPendingMaxSeed);
                heatmapBuildBusy = true;
                // Whatever startHeatmapBuild's queuing call bumped
                // heatmapBuildGeneration to is still current here -- nothing
                // else advances it except another startHeatmapBuild call,
                // which would itself have re-queued these very pending
                // fields with a newer generation already.
                heatmapThread = std::thread(heatmapBuildJob, heatmapPendingFamily,
                                             heatmapPendingRows, heatmapPendingCols,
                                             heatmapBuildGeneration.load(std::memory_order_relaxed));
            } else {
                heatmapBuilding = false;
            }
        }

        // The actual (TBB-parallel) search fires after this frame
        // presents -- see the bottom of the main loop -- so that a
        // "searching..." frame (searching is already true here) is visible
        // before the blocking call rather than the window just stalling
        // with no explanation. See startHeatmapBuild's comment above for
        // the same pattern applied to the scalogram.

        {
            // Clamp dt before turning it into a decay factor: a stalled
            // frame (e.g. a slow texture recreation) would otherwise
            // produce one huge dt whose t is ~1, snapping pan/scale
            // straight to their targets instead of easing -- visible as a
            // jump right when the view is already busy re-rendering.
            const float dtClamped = std::min(dt, 0.05f);
            const float t = 1.0f - std::pow(0.0001f, dtClamped);
            panX  += (tPanX  - panX)  * t;  panY  += (tPanY  - panY)  * t;
            scaleX += (tScaleX-scaleX) * t; scaleY += (tScaleY-scaleY) * t;
            panXW  += (tPanXW - panXW) * t;
            scaleXW += (tScaleXW-scaleXW) * t;
            panYH  += (tPanYH - panYH) * t;
            scaleYH += (tScaleYH-scaleYH) * t;
        }

        // ── Scalogram hover: which (time, scale) cell, if any ──────────────────
        // Hoisted ahead of panel drawing (rather than computed inline down
        // in the cursor-readout block, where it used to live) so the
        // CONVOLUTION BAND panel can be pointed at the hover-scale result --
        // built below -- *before* it's actually drawn this frame, not one
        // frame late. The cursor-readout block further down reuses
        // isHoveringHeatmap/tuningAtCursor rather than recomputing them.
        const bool isHoveringHeatmap = mouseX >= (float)winW;
        WaveletTuning tuningAtCursor{horizScale, freqScale}; // meaningless unless isHoveringHeatmap
        if (isHoveringHeatmap) {
            double axisAtCursor = (double)toWX(mouseY, panYH, scaleYH);
            // axisToHz clamps into hzRange (see its comment above)
            // -- unlike a grid/step-quantized value like Z/X's, this one is
            // driven directly by raw mouse position against whatever
            // panYH/scaleYH the heatmap's axis has drifted to, with nothing
            // else bounding it. Hovering after enough zoom/pan drift on
            // that axis used to be able to push an unclamped value
            // arbitrarily far outside the scalogram's range and straight
            // into buildMotherWavelet's hover-kernel preview further down --
            // makeMorletMotherWavelet's `(long)std::llround(support *
            // sampleRate)` on an infinite/astronomical `support` is
            // undefined behavior (confirmed via UBSan: landed on INT64_MIN
            // on this platform), which then overflowed again doubling it,
            // and the resulting garbage cast to size_t was the actual
            // std::vector allocation size behind the "bad_alloc while
            // zooming out" crash.
            tuningAtCursor = tuneToHz(waveletFamily, axisToHz(axisAtCursor), freqScale);

            // Debounce (kHoverSettleSeconds) before actually requesting a
            // background convolution build at this scale -- tuningAtCursor
            // is driven directly off raw mouse position with no grid
            // stepping, so it changes on essentially every mouse-move while
            // hovering; firing a build per-frame would just discard almost
            // all of that work. Mirrors waveletDirty/waveletChangeTick's
            // Z/X settle check above, at kHoverSettleSeconds instead of
            // kHorizSettleSeconds since this is exploratory, not a
            // committed edit.
            if (!sameTuning(hoverConvTarget, tuningAtCursor)) {
                hoverConvTarget = tuningAtCursor;
                hoverConvChangeTick = now;
            }
            bool hoverSettled = hasSettledFor(now, hoverConvChangeTick, perfFreq, kHoverSettleSeconds);
            // Only actually fire once per settled value: compares against
            // whatever's already live or in-flight so holding still over
            // one cell doesn't re-request every single frame once settled.
            bool alreadyLiveOrBuilding =
                (waveletFamily == hoverConvBuildFamily && sameTuning(hoverConvTarget, hoverConvBuildTuning)) ||
                (hoverConvBuildPending && waveletFamily == hoverConvPendingFamily &&
                 sameTuning(hoverConvTarget, hoverConvPendingTuning));
            if (hoverSettled && !alreadyLiveOrBuilding)
                requestHoverConvBuild(waveletFamily, hoverConvTarget);
        }
        // Only trust the hover build for display if it's actually for the
        // live family -- a Space press after the build was requested/
        // finished would otherwise show a stale, wrong-family band
        // (freqScale read fresh inside hoverConvBuildJob covers Z/X
        // drift already, but family isn't captured that way -- see
        // hoverConvBuildJob).
        const bool hoverConvUsable = isHoveringHeatmap && hoverConvLiveTuning.hScale >= 0.0
            && hoverConvBuildFamily == waveletFamily && !hoverConvBandMag.empty();
        // Which source currently feeds the CONVOLUTION BAND panel's
        // texture -- read at texture-upload time further down. Marking the
        // texture dirty here (rather than there) the moment the *source*
        // itself changes -- not just its contents -- means holding still
        // over one already-shown hovered cell doesn't force a redundant
        // re-upload every frame, the same "only touch it when something
        // actually changed" idea bandShown/bandShownTuning replaces below.
        if (hoverConvUsable != bandShown ||
            (hoverConvUsable && (hoverConvLiveTuning.hScale != bandShownTuning.hScale ||
                                 hoverConvLiveTuning.fScale != bandShownTuning.fScale))) {
            convBandTexDirty = true;
            bandShown  = hoverConvUsable;
            bandShownTuning = hoverConvUsable ? hoverConvLiveTuning : WaveletTuning{-1.0, -1.0};
        }

        // Settled = the pan/zoom smoothing animation has actually finished, not
        // just "it's been N ms since the last input event". Gating on elapsed
        // time alone let a big zoom/pan jump keep gliding well past that window,
        // so the high-res pass kept re-triggering every frame at a slightly
        // different phase — visible as flicker right at the waveform's peak
        // edges, where the per-column min/max is most sensitive to exactly
        // where the sample-to-column boundaries fall. Includes the wavelet
        // panel's independent axis too, so panning/zooming just that panel
        // still gets the same interactive-vs-settled treatment.
        const bool isSettled = !dragging
            && std::fabs(tPanX - panX) < 0.05f
            && std::fabs(tPanY - panY) < 0.05f
            && std::fabs(tScaleX - scaleX) < std::max(1.0f, std::fabs(scaleX)) * 0.0005f
            && std::fabs(tScaleY - scaleY) < std::max(1.0f, std::fabs(scaleY)) * 0.0005f
            && std::fabs(tPanXW - panXW) < 0.05f
            && std::fabs(tScaleXW - scaleXW) < std::max(1.0f, std::fabs(scaleXW)) * 0.0005f;
        const int ssQualityEff     = clampSS(ssQuality);
        const int kSSInteractiveEff = clampSS(kSSInteractive);

        // ── Background ────────────────────────────────────────────────────────
        constexpr SDL_Color bg = kBackgroundColor;
        SDL_SetRenderDrawColor(renderer, bg.r, bg.g, bg.b, bg.a);
        SDL_RenderClear(renderer);

        // ── Background grid ───────────────────────────────────────────────────
        // Inkscape-style: major lines snapped to a "nice" 1/2/5 x10^n step
        // chosen so majors land ~kGridTargetPx apart on screen at the current
        // zoom, each major cell subdivided into 10 evenly spaced minor lines.
        // Toggled via 'G'; hidden entirely while heatmapFullscreen (Tab).
        if (showGrid && !heatmapFullscreen) {
            constexpr float kGridTargetPx = 80.0f;
            auto niceStep = [](double targetWorldSpan) -> double {
                if (!(targetWorldSpan > 0.0) || !std::isfinite(targetWorldSpan)) return 1.0;
                double exponent = std::floor(std::log10(targetWorldSpan));
                double fraction = targetWorldSpan / std::pow(10.0, exponent);
                double niceFraction = (fraction < 1.5) ? 1.0 : (fraction < 3.0) ? 2.0 : (fraction < 7.0) ? 5.0 : 10.0;
                return niceFraction * std::pow(10.0, exponent);
            };
            // Walks major cells covering [worldLo, worldHi], calling plot(v,
            // isMajor) for the major itself (k=0) and its 9 minor
            // subdivisions -- avoids float-equality checks for "is this a
            // major line" that a single merged loop would need.
            auto drawAxisLines = [&](double step, double worldLo, double worldHi, auto&& plot) {
                double minor = step / 10.0;
                long m0 = (long)std::floor(worldLo / step) - 1;
                long m1 = (long)std::ceil (worldHi / step) + 1;
                for (long m = m0; m <= m1; ++m) {
                    double majorV = (double)m * step;
                    for (int k = 0; k < 10; ++k) {
                        double v = majorV + (double)k * minor;
                        if (v < worldLo - minor || v > worldHi + minor) continue;
                        plot(v, k == 0);
                    }
                }
            };
            // A light tint that reads clearly against near-black -- bright
            // enough that it stays visually distinct from the waveform's
            // own near-black darkest step, so that step still pops as
            // genuinely black rather than blending into the grid.
            constexpr SDL_Color gridColor{115, 115, 150, 255};
            constexpr int       majorAlpha = 120;
            constexpr int       minorAlpha = 45;
            auto plotColor = [&](bool major) {
                SDL_SetRenderDrawColor(renderer, gridColor.r, gridColor.g, gridColor.b,
                                        major ? majorAlpha : minorAlpha);
            };

            // Vertical lines: time axis. In OVERLAY mode there's one shared
            // viewport; in GRID mode the wavelet panel (index 0) has its own
            // independent time axis, so its gridlines are drawn separately,
            // clipped to its own row, using panXW/scaleXW.
            auto drawVerticalTimeAxis = [&](float px, float sx_, float yTop, float yBot) {
                double stepX = niceStep((double)kGridTargetPx / std::max(1e-6, (double)std::fabs(sx_)));
                double worldXLo = (double)toWX(0.0f, px, sx_);
                double worldXHi = (double)toWX((float)winW, px, sx_);
                if (worldXLo > worldXHi) std::swap(worldXLo, worldXHi);
                drawAxisLines(stepX, worldXLo, worldXHi, [&](double v, bool major) {
                    float sx = toSX((float)v, px, sx_);
                    plotColor(major);
                    SDL_RenderLine(renderer, sx, yTop, sx, yBot);
                });
            };
            if (mode == Mode::OVERLAY) {
                drawVerticalTimeAxis(panX, scaleX, 0.0f, (float)winH);
            } else {
                drawVerticalTimeAxis(panXW, scaleXW, 0.0f, panelHeightPx(0));           // wavelet panel
                drawVerticalTimeAxis(panX, scaleX, panelHeightPx(0), (float)winH);      // input + convolution panels
            }

            // Horizontal lines: amplitude axis. OVERLAY uses the single
            // panY/scaleY viewport; GRID repeats the same nice step per
            // panel, centered on that panel's own pMidY/pAmp.
            if (mode == Mode::OVERLAY) {
                double stepY = niceStep((double)kGridTargetPx / std::max(1e-6, (double)scaleY));
                double worldYLo = ((double)panY - (double)winH) / (double)scaleY;
                double worldYHi = (double)panY / (double)scaleY;
                drawAxisLines(stepY, worldYLo, worldYHi, [&](double v, bool major) {
                    float sy = panY - (float)v * scaleY;
                    plotColor(major);
                    SDL_RenderLine(renderer, 0.0f, sy, (float)winW, sy);
                });
            } else {
                for (int si = 0; si < numSeries; ++si) {
                    const float pTop  = panelTopY(si);
                    const float pH    = panelHeightPx(si);
                    const float pMidY = pTop + pH * 0.5f;
                    const float pAmp  = pH * 0.45f;
                    double stepY = niceStep((double)kGridTargetPx / std::max(1e-6, (double)pAmp));
                    double worldYLo = ((double)pMidY - (double)(pTop + pH)) / (double)pAmp;
                    double worldYHi = ((double)pMidY - (double)pTop) / (double)pAmp;
                    drawAxisLines(stepY, worldYLo, worldYHi, [&](double v, bool major) {
                        float sy = pMidY - (float)v * pAmp;
                        plotColor(major);
                        SDL_RenderLine(renderer, 0.0f, sy, (float)winW, sy);
                    });
                }
            }
        }

        // Reference lines: always native resolution, drawn every frame.
        // Hidden entirely while heatmapFullscreen (Tab) -- part of the left
        // panel stack these lines belong to.
        if (heatmapFullscreen) {
            // no reference lines while the heatmap owns the whole window
        } else if (mode == Mode::OVERLAY) {
            SDL_SetRenderDrawColor(renderer, 90, 90, 130, 255);
            SDL_RenderLine(renderer, 0.0f, panY, (float)winW, panY); // zero line
        } else {
            for (int si = 0; si < numSeries; ++si) {
                const float pTop  = panelTopY(si);
                const float pMidY = pTop + panelHeightPx(si) * 0.5f;
                SDL_SetRenderDrawColor(renderer, 60, 60, 95, 200);
                SDL_RenderLine(renderer, 0.0f, pMidY, (float)winW, pMidY);
                SDL_SetRenderDrawColor(renderer, 70, 70, 110, 255);
                SDL_RenderLine(renderer, 0.0f, pTop, (float)winW, pTop);
            }
        }

        // Waveform: adaptive-quality supersampled pass (see comment above).
        constexpr bool bgIsWhite = false; // fixed dark background, see `bg` above
        // Panels that draw themselves some other way (currently just the
        // CONVOLUTION BAND panel, a color-coded texture -- see its own
        // section further down) leave `ys` null; skip them here rather than
        // dereferencing.
        // `additive`: draw with SDL_BLENDMODE_ADD instead of the normal
        // alpha blend, restored right after -- used only for the mother-
        // wavelet series (WAVELET panel, si==0) and its Hilbert/quadrature
        // overlay just below, so the two combine by summing light where
        // their curves cross (crossings punch through toward white) rather
        // than one alpha-occluding the other. Both are forceLine series, so
        // they always take drawWaveform's plain continuous-line path, which
        // never touches the blend mode itself (unlike the envelope/bar
        // path's own hot-spine layer) -- safe to wrap here without either
        // path fighting the other over render state.
        auto drawSeries = [&](const Series& s, float px, float sx, float cy, float amp, int ss,
                               bool additive = false) {
            if (!s.ys) return;
            double sr = s.sampleRateOverride > 0.0 ? s.sampleRateOverride : sampleRate;
            if (additive) SDL_SetRenderDrawBlendMode(renderer, SDL_BLENDMODE_ADD);
            drawWaveform(renderer, *s.ys, *s.pyramid, sr, px, sx, cy, amp, winW, s.color, ss, curve, bgIsWhite,
                         2.0f, false, s.forceLine);
            if (additive) SDL_SetRenderDrawBlendMode(renderer, SDL_BLENDMODE_BLEND);
        };
        auto drawAllWaveforms = [&](int ss) {
            if (mode == Mode::OVERLAY) {
                // additive temporarily forced off below (both spots in this
                // function) to test a suspected cause of the WAVELET panel's
                // missing blue/pink strokes: waveTexLo/Hi are cleared to
                // alpha==0 (see renderPass above), and SDL_BLENDMODE_ADD's
                // blend equation leaves the destination alpha channel
                // untouched -- so a curve drawn additive onto that target
                // ends up with correct RGB but alpha still 0, which reads as
                // fully transparent once the target is later composited onto
                // the window with normal alpha blending. If turning additive
                // off makes the strokes reappear, that confirms it; the real
                // fix is then to keep the additive *color* blend but force
                // alpha to opaque (e.g. draw an extra BLEND pass first, or a
                // blend mode with an explicit alpha-write op) rather than
                // leaving additive off for good, since off loses the
                // "crossings punch through toward white" effect the comment
                // below describes.
                for (const auto& s : series) drawSeries(s, panX, scaleX, panY, scaleY, ss, /*additive=*/false);
            } else {
                for (int si = 0; si < numSeries; ++si) {
                    const float pTop  = panelTopY(si);
                    const float pMidY = pTop + panelHeightPx(si) * 0.5f;
                    const float pAmp  = panelHeightPx(si) * 0.45f;
                    // Panel 0 (wavelet) uses its own independent time axis.
                    float pPanX   = (si == 0) ? panXW   : panX;
                    float pScaleX = (si == 0) ? scaleXW : scaleX;
                    drawSeries(series[si], pPanX, pScaleX, pMidY, pAmp, ss, /*additive=*/false);
                    // Hilbert/quadrature overlay, WAVELET panel only: same
                    // panel, same time axis as the real part just drawn
                    // above -- see morletHilbert's own declaration for why
                    // it lines up sample-for-sample with `morlet`. Fully
                    // saturated hot pink (~328 deg hue), deliberately far
                    // from the real part's ~193 deg blue. Normally drawn
                    // additive (see drawSeries' comment above) so the two
                    // mother-wavelet components visibly sum wherever they
                    // cross; ADD forced off here too, see this function's
                    // opening comment.
                    if (si == 0 && !morletHilbert.empty()) {
                        drawWaveform(renderer, morletHilbert, morletHilbertPyramid, sampleRate * 2.0,
                                     pPanX, pScaleX, pMidY, pAmp, winW, kHilbertColor, ss,
                                     curve, bgIsWhite, 2.0f, false, /*forceLine=*/true);
                    }
                }
            }
        };
        auto renderPass = [&](SDL_Texture* tex, int ss) {
            SDL_SetRenderTarget(renderer, tex);
            SDL_SetRenderDrawColor(renderer, 0, 0, 0, 0);
            SDL_RenderClear(renderer);
            drawAllWaveforms(ss);
            SDL_SetRenderTarget(renderer, nullptr);
        };

        bool loRecreated = ensureTex(waveTexLo, waveTexLoW, waveTexLoH, kSSInteractiveEff);
        bool hiRecreated = ensureTex(waveTexHi, waveTexHiW, waveTexHiH, ssQualityEff);
        bool hiFinalRecreated = ensureTex(waveTexHiFinal, waveTexHiFinalW, waveTexHiFinalH, 1);
        (void)loRecreated;

        // Both waveform composite textures are sized exactly winW x winH
        // (the left half) via ensureTex above, so blit them into an explicit
        // left-half dst rect rather than nullptr -- nullptr would stretch
        // them across the *whole* (now wider, scalogram-inclusive) window.
        const SDL_FRect leftHalfRect{0.0f, 0.0f, (float)winW, (float)winH};

        if (!isSettled) {
            hiResValid = false; // stale the moment the view starts moving again
            if (waveTexLo) {
                renderPass(waveTexLo, kSSInteractiveEff);
                if (!heatmapFullscreen) SDL_RenderTexture(renderer, waveTexLo, nullptr, &leftHalfRect);
            }
        } else {
            bool viewChanged =
                   mode         != cachedMode
                || winW         != cachedWinW || winH != cachedWinH
                || ssQualityEff != cachedSSQuality
                || std::fabs(panX - cachedPanX) > 0.02f
                || std::fabs(panY - cachedPanY) > 0.02f
                || std::fabs(scaleX - cachedScaleX) > std::max(1.0f, std::fabs(cachedScaleX)) * 0.0002f
                || std::fabs(scaleY - cachedScaleY) > std::max(1.0f, std::fabs(cachedScaleY)) * 0.0002f
                || std::fabs(panXW - cachedPanXW) > 0.02f
                || std::fabs(scaleXW - cachedScaleXW) > std::max(1.0f, std::fabs(cachedScaleXW)) * 0.0002f;

            if (waveTexHi && waveTexHiFinal
                && (hiRecreated || hiFinalRecreated || !hiResValid || viewChanged)) {
                renderPass(waveTexHi, ssQualityEff);
                downsampleMipChain(waveTexHi, waveTexHiW, waveTexHiH,
                                    waveTexHiFinal, waveTexHiFinalW, waveTexHiFinalH);
                cachedMode = mode; cachedWinW = winW; cachedWinH = winH; cachedSSQuality = ssQualityEff;
                cachedPanX = panX; cachedPanY = panY; cachedScaleX = scaleX; cachedScaleY = scaleY;
                cachedPanXW = panXW; cachedScaleXW = scaleXW;
                hiResValid = true;
            }
            if (waveTexHiFinal && !heatmapFullscreen) SDL_RenderTexture(renderer, waveTexHiFinal, nullptr, &leftHalfRect);
        }

        // Live wavelet-parameter readout on the top panel's label: shows the
        // *Target* values (not the debounced Applied ones) so Z/X
        // presses read back instantly, even during the brief window before
        // the actual recompute below catches up. The frequency is the
        // *effective* one (see hzLabel), which depends on both horizScale
        // and freqScale.
        // Kept short: it has to fit the left panel stack's width (half of a
        // 1920px window, i.e. 60 characters at kUiTextScale) even with the
        // widest values and the busy tag, without running into the
        // scalogram. No key hints here -- those live on the F1 help screen,
        // as does the blue/pink/orange color legend.
        series[0].name = std::format(
            "{}  {}  gain={:.2f}x{}",
            familyName(waveletFamily), hzLabel(waveletFamily, horizScaleTarget, freqScaleTarget), vertGain,
            convBuildBusy.load() ? "  computing..." : "");
        series[2].name = std::format("CONVOLUTION BAND (INPUT * {})", familyName(waveletFamily));
        series[3].name = std::format("AMPLITUDE (INPUT * {})", familyName(waveletFamily));

        // ── CWT scalogram (right half) ───────────────────────────────────────────
        // heatLabel (the scalogram's build-status line) is computed once
        // here, unconditionally, and drawn as a small boxed label in the
        // window's bottom-right corner (over the scalogram's corner) further
        // down -- kept compact so it covers as little of the picture as
        // possible, and so it and the cursor readout in the bottom-left
        // corner share one 1920px-wide line without overlapping. The only
        // key hint anywhere on screen is the trailing "F1: help"; every
        // other binding is on the help screen itself.
        const char* heatAxisTag = heatmapLogAxis ? "log" : "lin";
        const char* heatPhaseTag = heatmapAbsolutePhase ? "abs phase" : "resid phase";
        // Kept to 2-3 characters: this label shares its line with the
        // bottom-left cursor readout (see above).
        const char* heatNormTag = heatmapAmplitudeNorm ? "amp" : "L2";
        std::string heatLabel = heatmapBuilding
            ? std::format("CWT {} {}  {}  building {}/{}  F1: help",
                           heatAxisTag, heatNormTag, heatPhaseTag, heatmapRowsCopiedCount, heatmapBuiltRows)
            // heatmapBuiltRows here too (not just the building branch
            // above) -- F6/F7/F8 change the row count (16/4/1 px stride ->
            // a real rebuild with a different target), but a Coarse or
            // Medium build often finishes within a frame or two, so this
            // number is the only visible confirmation of which mode is on.
            : std::format("CWT {} {}  {}  {} rows  F1: help",
                           heatAxisTag, heatNormTag, heatPhaseTag, heatmapBuiltRows);

        // Re-upload the texture whenever a row has landed since the last
        // upload; normalized against the running heatmapMax, so already-
        // filled rows brighten/dim slightly as later, louder rows are
        // discovered -- settles once the build completes.
        //
        // Phase colorway: the shared (magnitude, carrier-relative phase
        // residual) -> RGB mapping in heat_color.hpp -- see its own comment
        // for the full rationale (the rainbow-hue-by-phase convention,
        // matched to matplotlib/pywt; the two-tier saturation/value ramp;
        // and why saturation, not just value, has to fade toward silence).
        // Used identically here and by the CONVOLUTION BAND panel's own
        // texture upload further down, so the two read as one consistent
        // visual language. `mag01` is already normalized to [0,1] and
        // darkening-gamma'd by the caller (v*v*v, so quiet areas read as
        // dark rather than a bright wash -- see each caller's own comment);
        // `phaseResidual` is in radians. Packs heat_color.hpp's
        // format-agnostic RGB8 into this app's RGBA8888 texture layout.
        auto phaseHeatColor = [&](float mag01, float phaseResidual, bool vivid = false) -> Uint32 {
            RGB8 c = heatColor(mag01, phaseResidual, vivid);
            return ((Uint32)c.r << 24) | ((Uint32)c.g << 16) | ((Uint32)c.b << 8) | 0xFFu; // RGBA8888
        };
        // Darkening-gamma exponent for the settled heatmap picture, driven
        // by heatmapGammaLevel (1-9, keys 1-9): level 5 reproduces the
        // original fixed v*v*v curve (exponent 3) exactly; each level away
        // from 5 scales the exponent by kHeatmapGammaStep, so 1 crushes
        // everything but true peaks toward black (~19.7) and 9 nearly
        // linearizes the ramp, lighting up even faint resonance (~0.46).
        auto heatmapGammaExponent = [](int level) {
            constexpr float kHeatmapGammaBase = 3.0f;
            constexpr float kHeatmapGammaStep = 1.6f;
            return kHeatmapGammaBase * std::pow(kHeatmapGammaStep, (float)(5 - level));
        };
        // F6/F7/F8 changing heatmapMode changes heatmapLiveRows/Cols (once
        // the resulting rebuild lands, see the poll above) -- recreate the
        // texture at the new size before uploading into it, the same
        // destroy-then-recreate pattern ensureTex uses for the waveform
        // textures on a window resize.
        if (heatmapTexDirty && (heatmapTexW != heatmapLiveCols || heatmapTexH != heatmapLiveRows)) {
            if (heatmapTex) SDL_DestroyTexture(heatmapTex);
            heatmapTexW = heatmapLiveCols;
            heatmapTexH = heatmapLiveRows;
            heatmapTex = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGBA8888,
                                            SDL_TEXTUREACCESS_STREAMING, heatmapTexW, heatmapTexH);
            if (heatmapTex) SDL_SetTextureScaleMode(heatmapTex, SDL_SCALEMODE_LINEAR);
            else SDL_Log("scalogram texture realloc failed at %dx%d: %s", heatmapTexW, heatmapTexH, SDL_GetError());
        }
        // Building is read here too (not just below, where the comment on
        // its declaration explains its role in the recolor itself) to gate
        // the refresh-tick throttle: bypass it unconditionally once a build
        // has settled, so the final, accurate picture lands the instant it's
        // ready rather than waiting out whatever's left of the current tick.
        const bool heatmapStillBuilding = heatmapBuildBusy.load();
        const bool heatmapTexDueForUpload = !heatmapTexUploadedThisBuild || !heatmapStillBuilding ||
            hasSettledFor(now, heatmapTexLastUploadTick, perfFreq, kHeatmapTexRefreshSeconds);
        if (heatmapTexDirty && heatmapTex && heatmapTexDueForUpload) {
            heatmapPixels.resize((size_t)heatmapLiveCols * (size_t)heatmapLiveRows);
            // Normalizing against the running heatmapMax directly (as
            // opposed to its eventual, fully-settled value) is what made
            // an in-progress build look actively wrong rather than just
            // incomplete: under TBB's work-stealing scheduler, rows land in
            // effectively random order across the whole scale sweep, so
            // whichever handful happen to land first get compared against
            // a heatmapMax that's still far below the build's true final
            // peak -- ordinary, unremarkable rows light up bright/white
            // all over the panel, not just where the real resonance is,
            // until the genuinely loudest row finally arrives and
            // everything else collapses down to the correct, usually far
            // more concentrated picture. That collapse is the "picks a
            // nice zoom level, then abruptly zooms out" / "stuff outside
            // range" effect reported after pressing O (startHeatmapBuild's
            // maxSeed addresses *half* of this -- giving the running max a
            // sane starting point instead of a literal 0 -- but a seed can
            // only ever be an estimate; this compensates for the rest by
            // inflating the effective denominator while few rows have
            // reported in, relaxing back to the true heatmapMax as
            // rowsFrac approaches 1). Below rowsFrac==kMinRowsFrac this
            // stays flat rather than growing further -- an early handful
            // of rows carries too little information to extrapolate a
            // sharper estimate from, so past this floor there's nothing
            // to be gained by inflating the guess any further.
            constexpr float kMinRowsFrac = 0.3f;
            float rowsFrac = (heatmapBuiltRows > 0)
                ? std::max(kMinRowsFrac, (float)heatmapRowsCopiedCount / (float)heatmapBuiltRows)
                : 1.0f;
            const float effectiveMax = heatmapMax / rowsFrac;
            const float invMax = (effectiveMax > 1e-9f) ? 1.0f / effectiveMax : 0.0f;
            // While a build is still in flight, skip the darkening gamma
            // below and tell phaseHeatColor to render vivid (full
            // saturation, no gamma of its own either -- see heatColor's own
            // comment on its `vivid` parameter): the goal for the
            // in-progress picture is to look as colorful as possible so it
            // visibly *forms* band by band (helped along by
            // heatmapBuildJob's bit-reversed row order), accuracy be
            // damned -- including in the quietest regions, where that means
            // some genuine phase noise shows through as color instead of
            // fading to black. Once the build settles (heatmapBuildBusy
            // false), this reverts to the accurate, carefully-darkened
            // treatment for the finished picture.
            const bool building = heatmapStillBuilding; // snapshot taken once above, at the throttle check

            // Progressive placeholder fill: while a build is still landing
            // rows, substitute each not-yet-computed row's *display* data
            // with its nearest already-computed neighbor (whichever of the
            // row above/below is closer; a row with landed data on only one
            // side uses that side; a row with none yet falls back to itself,
            // reproducing today's near-black look for that one row until
            // something nearby lands) -- so the in-progress picture reads as
            // a coarser-but-complete image sharpening in place instead of
            // black gaps waiting to be filled in. Only affects what gets
            // uploaded to the texture -- heatmap/heatmapPhase themselves are
            // left untouched, so hover lookups still see genuine per-row
            // data. Composes with heatmapBuildJob's bit-reversed row fill
            // order, already chosen to spread early-landing rows across the
            // whole height rather than filling top-to-bottom -- that's
            // exactly what keeps these gaps small.
            // heatmapEffectiveRow is a member (see its own declaration) purely
            // to avoid a fresh heap allocation every dirty frame -- every
            // index gets unconditionally overwritten by the two fill loops
            // below regardless of what it held last frame, so resize() (no
            // fill value needed) is enough; the old assign(rows, -1) fill was
            // dead work, since nothing ever reads an index before this same
            // pass writes it.
            if (building && heatmapLiveRows > 0) {
                heatmapEffectiveRow.resize(heatmapLiveRows);
                int lastAbove = -1;
                for (int r = 0; r < heatmapLiveRows; ++r) {
                    if (heatmapRowCopied[r]) lastAbove = r;
                    heatmapEffectiveRow[r] = lastAbove;
                }
                int nextBelow = -1;
                for (int r = heatmapLiveRows - 1; r >= 0; --r) {
                    if (heatmapRowCopied[r]) nextBelow = r;
                    if (heatmapEffectiveRow[r] < 0) {
                        heatmapEffectiveRow[r] = (nextBelow >= 0) ? nextBelow : r;
                    } else if (nextBelow >= 0 && (nextBelow - r) < (r - heatmapEffectiveRow[r])) {
                        heatmapEffectiveRow[r] = nextBelow;
                    }
                }
            }
            for (int r = 0; r < heatmapLiveRows; ++r) {
                const int srcRow = building ? heatmapEffectiveRow[r] : r;
                const float* srcMag   = &heatmap[(size_t)srcRow * heatmapLiveCols];
                const float* srcPhase = &heatmapPhase[(size_t)srcRow * heatmapLiveCols];
                Uint32* dstRow = &heatmapPixels[(size_t)r * heatmapLiveCols];
                for (int c = 0; c < heatmapLiveCols; ++c) {
                    float v = std::clamp(srcMag[c] * invMax, 0.0f, 1.0f);
                    // Darkening gamma, steepness set by heatmapGammaLevel
                    // (1-9): so areas without much resonance read dark
                    // instead of a bright wash, while a genuine peak still
                    // reaches white -- level 5 reproduces the original fixed
                    // v*v*v curve. See heatmapGammaExponent above.
                    if (!building) v = std::pow(v, heatmapGammaExponent(heatmapGammaLevel));
                    dstRow[c] = phaseHeatColor(v, srcPhase[c], building);
                }
            }
            SDL_UpdateTexture(heatmapTex, nullptr, heatmapPixels.data(), heatmapLiveCols * (int)sizeof(Uint32));
            heatmapTexDirty = false;
            heatmapTexLastUploadTick   = now;
            heatmapTexUploadedThisBuild = true;
        }
        if (heatmapFullscreen) {
            // Tab: no legend, no ticks, no divider, no pan/zoom clipping --
            // just the whole (unzoomed, unpanned) heatmap texture stretched
            // to fill the entire window.
            SDL_SetRenderDrawColor(renderer, 5, 5, 10, 255);
            SDL_FRect heatBg{0.0f, 0.0f, (float)fullWinW, (float)winH};
            SDL_RenderFillRect(renderer, &heatBg);
            if (heatmapTex) SDL_RenderTexture(renderer, heatmapTex, nullptr, nullptr);
        } else {
            const float heatX0 = (float)winW;
            const float heatW  = (float)(fullWinW - winW);

            SDL_SetRenderDrawColor(renderer, 5, 5, 10, 255);
            SDL_FRect heatBg{heatX0, 0.0f, heatW, (float)winH};
            SDL_RenderFillRect(renderer, &heatBg);

            // Visible world ranges for the CURRENT pan/zoom -- unclamped,
            // i.e. the whole viewport, which may extend beyond the
            // recording's duration or the wavelet's scale range if panned/
            // zoomed past the data. worldYLo/Hi are in *axis* units (see
            // hzToAxis/axisToHz above), not Hz -- convert back via axisToHz
            // wherever an actual frequency is needed.
            double worldXLo = (double)toWX(0.0f, panX, scaleX);
            double worldXHi = (double)toWX((float)winW, panX, scaleX);
            double worldYLo = (double)toWX(0.0f, panYH, scaleYH);
            double worldYHi = (double)toWX((float)winH, panYH, scaleYH);

            if (heatmapTex) {
                // Clip to the data's actual extent for the texture sample --
                // sampling/drawing only the portion of the viewport that
                // actually has data, at its correctly zoomed/panned screen
                // position, rather than stretching whatever's in range to
                // fill the whole panel (which would falsify the zoom level
                // whenever the view extends past the data).
                const double range = axisRange();
                double visXLo = std::max(0.0, std::min(worldXLo, worldXHi));
                double visXHi = std::min(duration, std::max(worldXLo, worldXHi));
                double visYLo = std::max(0.0, std::min(worldYLo, worldYHi));
                double visYHi = std::min(range, std::max(worldYLo, worldYHi));
                if (visXHi > visXLo && visYHi > visYLo) {
                    float srcColLo = (float)(visXLo / duration) * heatmapLiveCols;
                    float srcColHi = (float)(visXHi / duration) * heatmapLiveCols;
                    float srcRowLo = (float)(visYLo / range) * heatmapLiveRows;
                    float srcRowHi = (float)(visYHi / range) * heatmapLiveRows;
                    float dstXLo = heatX0 + toSX((float)visXLo, panX, scaleX);
                    float dstXHi = heatX0 + toSX((float)visXHi, panX, scaleX);
                    float dstYLo = toSX((float)visYLo, panYH, scaleYH);
                    float dstYHi = toSX((float)visYHi, panYH, scaleYH);
                    SDL_FRect src{srcColLo, srcRowLo, srcColHi - srcColLo, srcRowHi - srcRowLo};
                    SDL_FRect dst{dstXLo, dstYLo, dstXHi - dstXLo, dstYHi - dstYLo};
                    SDL_RenderTexture(renderer, heatmapTex, &src, &dst);
                }
            }

            SDL_SetRenderDrawColor(renderer, 90, 90, 130, 255);
            SDL_RenderLine(renderer, heatX0, 0.0f, heatX0, (float)winH); // divider from the waveform panels
        }

        // ── CONVOLUTION BAND panel (replaces the old CONVOLUTION/PHASE line
        // panels) ────────────────────────────────────────────────────────────────
        // A horizontal color-coded strip, not a wiggly line: the wavelet's
        // convolution against the whole recording at the app's live (or,
        // while hovering the scalogram, the hovered) (hScale, fScale),
        // reduced to kConvBandCols columns of (magnitude, carrier-relative
        // phase residual) and colored exactly like the CWT scalogram (see
        // phaseHeatColor above) -- this panel is, in effect, one live row
        // of that same scalogram. Shares the main panX/scaleX time axis
        // with the INPUT panel above it (not its own axis, unlike the
        // WAVELET panel), so zooming/panning the recording moves this
        // panel's content in lockstep. bandShown already reflects which
        // source (live vs. hover) this frame picked -- set alongside
        // convBandTexDirty up in the scalogram-hover block above.
        {
            const std::vector<float>& bandMag   = bandShown ? hoverConvBandMag   : convBandMag;
            const std::vector<float>& bandPhase = bandShown ? hoverConvBandPhase : convBandPhase;
            const float bandMax                 = bandShown ? hoverConvBandMax   : convBandMax;

            if (convBandTexDirty && convBandTex && bandMag.size() == (size_t)kConvBandCols) {
                std::vector<Uint32> pixels((size_t)kConvBandCols);
                const float invMax = (bandMax > 1e-9f) ? 1.0f / bandMax : 0.0f;
                convBandMagNorm.resize(kConvBandCols);
                convBandPhaseNorm.resize(kConvBandCols);
                for (size_t i = 0; i < pixels.size(); ++i) {
                    float v = std::clamp(bandMag[i] * invMax, 0.0f, 1.0f);
                    convBandMagNorm[i]   = v;                                 // AMPLITUDE panel: honest peak-normalized amplitude, no darkening gamma
                    convBandPhaseNorm[i] = bandPhase[i] / (float)kPi;         // PHASE panel: [-1,1], same convention the old PHASE panel used
                    float vDark = v * v * v; // darkening gamma so quiet stretches read dark -- same curve the scalogram uses, see its own comment
                    pixels[i] = phaseHeatColor(vDark, bandPhase[i]);
                }
                convBandMagNormPyramid   = buildPyramid(convBandMagNorm);
                convBandPhaseNormPyramid = buildPyramid(convBandPhaseNorm);
                SDL_UpdateTexture(convBandTex, nullptr, pixels.data(), kConvBandCols * (int)sizeof(Uint32));
                convBandTexDirty = false;
                // AMPLITUDE/PHASE are drawn through the cached supersampled
                // waveform pipeline (waveTexHi/waveTexHiFinal, see
                // isSettled's branch further down), which only redraws when
                // hiResValid is false -- without this, their freshly
                // rebuilt data above would sit unused until some *other*
                // trigger (a pan/zoom) happened to force a redraw.
                hiResValid = false;
            }

            const float bandTop = panelTopY(kConvBandPanelIndex);
            const float panelH  = panelHeightPx(kConvBandPanelIndex);

            if (convBandTex && !heatmapFullscreen) {
                double worldXLo = (double)toWX(0.0f, panX, scaleX);
                double worldXHi = (double)toWX((float)winW, panX, scaleX);
                double visXLo = std::max(0.0, std::min(worldXLo, worldXHi));
                double visXHi = std::min(duration, std::max(worldXLo, worldXHi));
                if (visXHi > visXLo) {
                    float srcXLo = (float)(visXLo / duration) * kConvBandCols;
                    float srcXHi = (float)(visXHi / duration) * kConvBandCols;
                    float dstXLo = toSX((float)visXLo, panX, scaleX);
                    float dstXHi = toSX((float)visXHi, panX, scaleX);
                    SDL_FRect src{srcXLo, 0.0f, srcXHi - srcXLo, 1.0f};
                    SDL_FRect dst{dstXLo, bandTop, dstXHi - dstXLo, panelH};
                    SDL_RenderTexture(renderer, convBandTex, &src, &dst);
                }
            }
        }

        // ── 'O' search progress / result banner ─────────────────────────────────
        // Centered text banner, same look as the startup hint: a dark rect
        // behind light text. Shown while searching (with a running best-so-
        // far readout) and then, briefly, as a result summary once it lands.
        // Hidden entirely while heatmapFullscreen (Tab) -- same rule as every
        // other overlay: that mode shows nothing but the scalogram itself.
        if ((searching || now < searchResultUntilTick) && !heatmapFullscreen) {
            std::string msg;
            if (searching) {
                msg = std::format("Searching: coarse + top-{} drill-down (TBB x{})...", kSearchTopK, kMaxParallelConvolutions);
            } else {
                msg = std::format("Found peak amplitude: {}  peak={:.3f}",
                                  hzLabel(waveletFamily, horizScaleTarget, freqScaleTarget), searchBestPeakShown);
            }
            // Scale down (from a preferred size) if the message wouldn't
            // otherwise fit the window -- the message length varies with
            // the magnitude of the numbers in it, and the window is
            // resizable, so a fixed scale can't be trusted to always fit.
            constexpr float kSearchScalePreferred = kUiTextScale;
            const float ch0 = SDL_DEBUG_TEXT_FONT_CHARACTER_SIZE;
            float searchScale = kSearchScalePreferred;
            if ((float)msg.size() * ch0 * searchScale > (float)winW - 20.0f)
                searchScale = std::max(0.6f, ((float)winW - 20.0f) / ((float)msg.size() * ch0));
            const float ch = ch0 * searchScale;
            float mw = (float)msg.size() * ch;
            float mx = ((float)winW - mw) * 0.5f;
            float my = 20.0f;
            SDL_SetRenderDrawColor(renderer, 0, 0, 0, 190);
            SDL_FRect bg{mx - 10.0f, my - 6.0f, mw + 20.0f, ch + 12.0f};
            SDL_RenderFillRect(renderer, &bg);
            SDL_SetRenderDrawColor(renderer, kTextColor.r, kTextColor.g, kTextColor.b, kTextColor.a);
            SDL_SetRenderScale(renderer, searchScale, searchScale);
            SDL_RenderDebugText(renderer, mx / searchScale, my / searchScale, msg.c_str());
            SDL_SetRenderScale(renderer, 1.0f, 1.0f);
        }

        // Legend / panel labels: native resolution, drawn on top of the waveform.
        // Only meaningful once there's more than one series to distinguish --
        // with a single (mono) series it was just a redundant "MONO" label
        // sitting in the top-left corner.
        if (numSeries > 1 && !heatmapFullscreen) {
            if (mode == Mode::OVERLAY) {
                drawLegend(renderer, series);
            } else {
                for (int si = 0; si < numSeries; ++si) {
                    const float pTop = panelTopY(si);
                    SDL_SetRenderDrawColor(renderer, kTextColor.r, kTextColor.g, kTextColor.b, kTextColor.a);
                    SDL_SetRenderScale(renderer, kUiTextScale, kUiTextScale);
                    SDL_RenderDebugText(renderer, 4.0f / kUiTextScale, (pTop + 4.0f) / kUiTextScale, series[si].name.c_str());
                    SDL_SetRenderScale(renderer, 1.0f, 1.0f);
                }
            }
        }

        // Scalogram build-status label (heatLabel, see above): bottom-right
        // corner of the window, same dark-box look as the time readout in
        // the bottom-left. Hidden while heatmapFullscreen (Tab), like every
        // other overlay.
        if (!heatmapFullscreen) {
            const float ch = SDL_DEBUG_TEXT_FONT_CHARACTER_SIZE * kUiTextScale;
            const float lw = (float)heatLabel.size() * ch;
            const float lx = (float)fullWinW - lw - 12.0f;
            const float ly = (float)winH - ch - 12.0f;
            SDL_SetRenderDrawColor(renderer, 0, 0, 0, 150);
            SDL_FRect bg{lx - 6.0f, ly - 4.0f, lw + 12.0f, ch + 8.0f};
            SDL_RenderFillRect(renderer, &bg);
            SDL_SetRenderDrawColor(renderer, kTextColor.r, kTextColor.g, kTextColor.b, kTextColor.a);
            SDL_SetRenderScale(renderer, kUiTextScale, kUiTextScale);
            SDL_RenderDebugText(renderer, lx / kUiTextScale, ly / kUiTextScale, heatLabel.c_str());
            SDL_SetRenderScale(renderer, 1.0f, 1.0f);
        }

        // ── Cursor time readout ─────────────────────────────────────────────────
        // Replaces the static time grid: a single line follows the mouse with
        // the exact time, sample ordinal, and amplitude value under it, rather
        // than snapping to fixed intervals or splitting the amplitude off into
        // its own corner HUD. Hidden entirely while heatmapFullscreen (Tab) --
        // it's crosshair/overlay chrome on top of the panels that mode hides.
        if (!heatmapFullscreen) {
            constexpr float kTimeTextScale = kUiTextScale;
            const float ch = SDL_DEBUG_TEXT_FONT_CHARACTER_SIZE * kTimeTextScale;

            // Bright white and drawn unconditionally at the raw mouseX (no
            // clip rect, and winH spans the whole window's height, left
            // panels and heatmap alike) -- so this is the exact same line
            // whether the cursor is over the left plot stack or the
            // heatmap, not two different indicators that happen to look
            // similar. That's deliberate: it's the visual cue that ties
            // "where your mouse is" together across every panel, heatmap
            // included, as literally one and the same position.
            SDL_SetRenderDrawColor(renderer, kCursorColor.r, kCursorColor.g, kCursorColor.b, kCursorColor.a);
            SDL_RenderLine(renderer, mouseX, 0.0f, mouseX, (float)winH);

            std::string label;
            if (!isHoveringHeatmap) {
                // Which panel's centerY/ampScale/time-axis applies depends on
                // mode, same split as the reference-line and per-panel drawing
                // above. In GRID mode, panel 0 (wavelet) reads back its own
                // independent time axis rather than the shared one.
                float centerYAtCursor, ampScaleAtCursor, curPanX, curScaleX;
                if (mode == Mode::OVERLAY) {
                    centerYAtCursor = panY; ampScaleAtCursor = scaleY;
                    curPanX = panX; curScaleX = scaleX;
                } else {
                    int si = panelIndexAtY(mouseY);
                    centerYAtCursor = panelTopY(si) + panelHeightPx(si) * 0.5f;
                    ampScaleAtCursor = panelHeightPx(si) * 0.45f;
                    curPanX = (si == 0) ? panXW : panX;
                    curScaleX = (si == 0) ? scaleXW : scaleX;
                }
                float worldXAtCursor = toWX(mouseX, curPanX, curScaleX);
                float worldY = (centerYAtCursor - mouseY) / ampScaleAtCursor;
                long sampleIdx = std::lround((double)worldXAtCursor * sampleRate);
                label = std::format("{}  {:+.4f}  #{}", fmtTime((double)worldXAtCursor), worldY, sampleIdx);
            } else {
                // Over the scalogram: invert its screen offset (it's drawn
                // shifted right by winW, sharing the same panX/scaleX
                // mapping as the input/convolution panels) and its own
                // panYH/scaleYH Y axis (whichever mode heatmapLogAxis is
                // currently in) to read back the (time, scale) cell under
                // the cursor.
                float worldXAtCursor = toWX(mouseX - (float)winW, panX, scaleX);
                // tuningAtCursor itself (already run through axisToHz) is
                // now computed once, up in the hoisted hover block above --
                // reused here rather than redone, so there's exactly one
                // place doing that conversion (see its comment there for
                // why axisToHz clamps internally: an UBSan-found
                // "bad_alloc while zooming out" crash). The raw axis value
                // is still needed locally for rowFrac's own
                // (unclamped-until-here) bucketing below, since the row
                // grid is uniform in axis space, not in tuningAtCursor's own
                // (nonlinear) units.
                double axisAtCursorForRow = (double)toWX(mouseY, panYH, scaleYH);
                double colFrac = std::clamp((double)worldXAtCursor / std::max(duration, 1e-9), 0.0, 1.0);
                double rowFrac = std::clamp(axisAtCursorForRow / axisRange(), 0.0, 1.0);
                int col = std::clamp((int)(colFrac * heatmapLiveCols), 0, heatmapLiveCols - 1);
                int row = std::clamp((int)(rowFrac * heatmapLiveRows), 0, heatmapLiveRows - 1);
                float coef  = heatmap[(size_t)row * heatmapLiveCols + col];
                float phase = heatmapPhase[(size_t)row * heatmapLiveCols + col];
                label = std::format("{}  {}  mag={:.4f}  phase={:+.0f}\xC2\xB0",
                                     fmtTime((double)worldXAtCursor),
                                     hzLabel(waveletFamily, tuningAtCursor.hScale, tuningAtCursor.fScale), coef,
                                     phase * 180.0f / (float)kPi);

                // Crosshair: horizontal line across the scalogram at the
                // hovered scale (orange -- this one has no counterpart
                // anywhere else, it's purely "which scale row"), and a
                // matching vertical line at the same (shared-axis) time
                // across every panel that shares panX/scaleX -- INPUT,
                // CONVOLUTION BAND, AMPLITUDE, PHASE (panels 1..numSeries-1;
                // WAVELET, panel 0, keeps its own independent time axis, so
                // a shared-axis line wouldn't land on the right spot there)
                // -- so hovering the scalogram shows exactly where that
                // reading comes from in all four at once, not just the
                // convolution band. The vertical line is bright white, same
                // as the general mouseX cursor line above: it's the same
                // "this time position" indicator, just reprojected onto
                // these panels' own X axis instead of following the raw
                // cursor, so it should read as the same visual language,
                // not a differently-colored, seemingly unrelated line.
                SDL_SetRenderDrawColor(renderer, kMustardColor.r, kMustardColor.g, kMustardColor.b, 200);
                SDL_RenderLine(renderer, (float)winW, mouseY, (float)fullWinW, mouseY);
                float convScreenX = toSX(worldXAtCursor, panX, scaleX);
                SDL_SetRenderDrawColor(renderer, kCursorColor.r, kCursorColor.g, kCursorColor.b, kCursorColor.a);
                if (mode == Mode::GRID) {
                    const float bandsTop = panelTopY(1);
                    const float bandsBot = panelTopY(numSeries);
                    SDL_RenderLine(renderer, convScreenX, bandsTop, convScreenX, bandsBot);
                } else {
                    SDL_RenderLine(renderer, convScreenX, 0.0f, convScreenX, (float)winH);
                }

                // Demonstrate the wavelet at this exact (scale, shape
                // parameter) on the wavelet panel, overlaid on top of
                // whatever Z/X currently has dialed in.
                {
                    std::vector<float> hoverKernel = buildMotherWavelet(waveletFamily, tuningAtCursor.hScale, tuningAtCursor.fScale);
                    size_t n = hoverKernel.size();
                    if (n >= 2) {
                        long half = ((long)n - 1) / 2;
                        // drawWaveform maps sample index i -> world-time
                        // i/sampleRate directly (index 0 = t=0), so the
                        // *displayed* wavelet's peak actually sits at
                        // morletPeakTime, not at t=0 -- shift this overlay's
                        // own center to land on that same point rather than
                        // at t=0, so the two visibly coincide instead of the
                        // overlay sitting off to one side. `morlet` itself
                        // is drawn at 2x the real sample rate (see
                        // morletUnit2x's declaration), so its own peak time
                        // has to come from that doubled rate, not
                        // `sampleRate` -- hoverKernel below is still built
                        // at the real rate, so mixing the two back together
                        // happens in actual seconds (morletPeakTime), not
                        // raw sample-index units.
                        long   halfMain2x    = ((long)morlet.size() - 1) / 2;
                        double morletPeakTime = (double)halfMain2x / (sampleRate * 2.0);
                        float ox, osx, oy, oamp;
                        bool useClip = (mode == Mode::GRID);
                        SDL_Rect clip{0, 0, winW, (int)panelHeightPx(0)};
                        if (useClip) {
                            const float panelH = panelHeightPx(0);
                            ox = panXW; osx = scaleXW; oy = panelH * 0.5f; oamp = panelH * 0.45f;
                            clip.h = (int)panelH;
                            SDL_SetRenderClipRect(renderer, &clip);
                        } else {
                            ox = panX; osx = scaleX; oy = panY; oamp = scaleY;
                        }
                        SDL_SetRenderDrawColor(renderer, kHoverWaveletColor.r, kHoverWaveletColor.g,
                                                kHoverWaveletColor.b, kHoverWaveletColor.a);
                        size_t step = std::max((size_t)1, n / 2000); // cap segment count for perf
                        float prevX = 0.0f, prevY = 0.0f;
                        bool havePrev = false;
                        for (size_t i = 0; i < n; i += step) {
                            double t = morletPeakTime + (double)((long)i - half) / sampleRate;
                            float sx = toSX((float)t, ox, osx);
                            float sy = oy - hoverKernel[i] * oamp;
                            if (havePrev) SDL_RenderLine(renderer, prevX, prevY, sx, sy);
                            prevX = sx; prevY = sy; havePrev = true;
                        }
                        if (useClip) SDL_SetRenderClipRect(renderer, nullptr);
                    }
                }
            }
            float lw = (float)label.size() * ch;
            float lx = 12.0f; // left-aligned against the window edge
            float ly = (float)winH - ch - 12.0f;
            SDL_SetRenderDrawColor(renderer, 0, 0, 0, 150);
            SDL_FRect bg{lx - 6.0f, ly - 4.0f, lw + 12.0f, ch + 8.0f};
            SDL_RenderFillRect(renderer, &bg);
            SDL_SetRenderDrawColor(renderer, kTextColor.r, kTextColor.g, kTextColor.b, kTextColor.a);
            SDL_SetRenderScale(renderer, kTimeTextScale, kTimeTextScale);
            SDL_RenderDebugText(renderer, lx / kTimeTextScale, ly / kTimeTextScale, label.c_str());
            SDL_SetRenderScale(renderer, 1.0f, 1.0f);
        }

        // ── Startup hint ──────────────────────────────────────────────────────
        // "Press F1 for help": a single slow fade in and back out over the
        // full 2.5s window, not a repeating blink. Hidden entirely while
        // heatmapFullscreen (Tab) -- same rule as every other overlay: that
        // mode shows nothing but the scalogram itself.
        if (now < startHintUntilTick && !heatmapFullscreen) {
            constexpr float kHintScale = kUiTextScale;
            const float ch = SDL_DEBUG_TEXT_FONT_CHARACTER_SIZE * kHintScale;
            const std::string hint = "Press F1 for help";
            float hw = (float)hint.size() * ch;
            float hx = ((float)fullWinW - hw) * 0.5f;
            float hy = 20.0f;

            constexpr float kPi = 3.14159265358979323846f;
            constexpr double kHintDuration = 2.5;
            double tSec = (double)(now - startTick) / (double)perfFreq;
            float flash = std::sin((float)(tSec / kHintDuration) * kPi); // one rise-and-fall over the whole window
            Uint8 alpha = (Uint8)std::clamp(flash * 255.0f, 0.0f, 255.0f);

            SDL_SetRenderDrawColor(renderer, 0, 0, 0, (Uint8)(alpha * 0.6f));
            SDL_FRect bg{hx - 10.0f, hy - 6.0f, hw + 20.0f, ch + 12.0f};
            SDL_RenderFillRect(renderer, &bg);
            SDL_SetRenderDrawColor(renderer, kTextColor.r, kTextColor.g, kTextColor.b, alpha);
            SDL_SetRenderScale(renderer, kHintScale, kHintScale);
            SDL_RenderDebugText(renderer, hx / kHintScale, hy / kHintScale, hint.c_str());
            SDL_SetRenderScale(renderer, 1.0f, 1.0f);
        }

        // ── Help screen (F1) ─────────────────────────────────────────────────
        if (showHelp) {
            constexpr float kHelpScale = kUiTextScale;
            const float ch = SDL_DEBUG_TEXT_FONT_CHARACTER_SIZE * kHelpScale;
            struct HelpLine { const char* key; const char* desc; };
            // Every key binding lives here and only here (the on-screen
            // labels carry no key hints, just "F1: help"), so this has to
            // fit a 1920x1080 window at kUiTextScale: descriptions stay
            // under ~95 characters and the line count under ~26.
            static const HelpLine lines[] = {
                {"F1",           "Toggle this help screen"},
                {"Esc",          "Quit"},
                {"Home",         "Reset view, including the wavelet panel's own time axis"},
                {"Tab",          "Scalogram fullscreen (hides the left panels and all overlays)"},
                {"G",            "Toggle background grid"},
                {"M",            "Toggle overlay / split-panel view"},
                {"Space",        "Switch mother wavelet: Morlet <-> Mexican hat"},
                {"Z / X",        "More / fewer cycles in the wavelet: sharper pitch / sharper timing (Morlet only)"},
                {"W / S",        "Wavelet panel display gain"},
                {"O",            "Search for the scale + frequency with the highest convolution peak"},
                {"1-9",          "Scalogram gamma: 1 = peaks only, 5 = default, 9 = lights up the darkest parts"},
                {"+ / -",        "Antialiasing quality (4x / 8x / 16x)"},
                {"F6 / F7 / F8", "Scalogram rows: coarse (16px) / medium (4px) / pixel-perfect"},
                {"L",            "Scalogram Y axis: log(scale) / linear frequency (straight chirps)"},
                {"H",            "Phase colors: carrier-relative residual / raw absolute phase (pywavelet)"},
                {"N",            "Scalogram brightness: equal amplitude (equal-loudness tones match) / L2 energy (pywavelet)"},
                {"",             ""},
                {"Drag",         "Pan; over the scalogram, pans time and scale together"},
                {"Scroll",       "Zoom time + amplitude; over the scalogram, time + scale"},
                {"Shift+Scroll", "Zoom time only"},
                {"Hover",        "Bottom-left readout; over the scalogram, crosshair + that scale's wavelet"},
                {"",             ""},
                {"Wavelet",      "blue = real part, pink = Hilbert (imaginary), orange = hovered scale"},
                {"Scalogram",    "time x scale; brightness = resonance strength, hue = phase"},
            };
            constexpr int numLines = (int)(sizeof(lines) / sizeof(lines[0]));

            const float keyColW = 14.0f * ch;
            // Sized to the longest description rather than a fixed constant,
            // since doubling ch would otherwise overflow a fixed panel width.
            size_t maxDescLen = std::string("HELP  (F1 to close)").size();
            for (const auto& l : lines) maxDescLen = std::max(maxDescLen, std::string(l.desc).size());
            const float panelW = keyColW + (float)maxDescLen * ch + 32.0f;
            const float lineH = ch + 6.0f;
            const float panelH = lineH * (float)(numLines + 2) + 20.0f;
            const float px = ((float)fullWinW - panelW) * 0.5f; // centered over the whole window
            const float py = ((float)winH - panelH) * 0.5f;

            SDL_SetRenderDrawColor(renderer, 12, 12, 22, 235);
            SDL_FRect hbg{px, py, panelW, panelH};
            SDL_RenderFillRect(renderer, &hbg);
            SDL_SetRenderDrawColor(renderer, 90, 90, 130, 255);
            SDL_RenderRect(renderer, &hbg);

            SDL_SetRenderDrawColor(renderer, kTextColor.r, kTextColor.g, kTextColor.b, kTextColor.a);
            SDL_SetRenderScale(renderer, kHelpScale, kHelpScale);
            SDL_RenderDebugText(renderer, (px + 12.0f) / kHelpScale, (py + 10.0f) / kHelpScale, "HELP  (F1 to close)");
            for (int i = 0; i < numLines; ++i) {
                if (lines[i].key[0] == '\0') continue; // spacer row
                float ly = py + 10.0f + lineH * (float)(i + 1.5f);
                SDL_RenderDebugText(renderer, (px + 16.0f) / kHelpScale, ly / kHelpScale, lines[i].key);
                SDL_RenderDebugText(renderer, (px + 16.0f + keyColW) / kHelpScale, ly / kHelpScale, lines[i].desc);
            }
            SDL_SetRenderScale(renderer, 1.0f, 1.0f);
        }

        SDL_RenderPresent(renderer);

        // The 'O' search still runs as a single blocking (if now TBB-
        // parallel and so brief) call rather than backgrounded like the
        // convolution/scalogram rebuilds above -- it's a deliberate,
        // explicit action the user triggers and waits on, not something
        // that needs to stay out of the way of continued Z/X editing.
        // The "searching..." frame requested above (searching was already
        // true) has just been shown, so apply the winner exactly like a
        // manual Z/X press would right after this blocking call.
        if (searchNeedsRun) {
            // The scale Morlet's search holds fixed (see runSearchParallel's
            // own comment) -- the live heatmap's own single loudest cell,
            // mapped back to that row's hScale. Thin wrapper around
            // wavelet.hpp's own bestScaleFromHeatmap (a pure function,
            // unit-tested there); falls back to the live scale if the
            // heatmap hasn't produced any real signal yet (still building,
            // or a silent/near-silent recording).
            //
            // Ranked in L2 energy units whichever mode is on screen, the
            // units the search itself scores in: in amplitude mode each row
            // is multiplied back by its gain. Otherwise hiss and clicks,
            // which amplitude mode brightens toward high frequencies, could
            // outrank the tone the search is for. Only Morlet's search uses
            // this scale (see runSearchParallel), and its gain is closed-form.
            std::vector<double> seedRowWeights;
            if (heatmapAmplitudeNorm && waveletFamily == kMorletFamily && heatmapFamily == kMorletFamily) {
                seedRowWeights.resize(heatmapTunings.size());
                for (size_t r = 0; r < heatmapTunings.size(); ++r)
                    seedRowWeights[r] = ::cwtRowAmplitudeGain(*motherWavelets()[heatmapFamily], heatmapTunings[r].hScale,
                                                              heatmapTunings[r].fScale, familyParams, kAmplitudeKernelSigma);
            }
            std::vector<double> rowScales;
            rowScales.reserve(heatmapTunings.size());
            for (const WaveletTuning& t : heatmapTunings) rowScales.push_back(t.hScale);
            double morletFixedHScale = ::bestScaleFromHeatmap(heatmap, heatmapLiveRows, heatmapLiveCols,
                                                                rowScales, /*fallback=*/horizScale,
                                                                seedRowWeights);
            runSearchParallel(morletFixedHScale);
            searchBestPeakShown = heatmapAmplitudeNorm
                ? searchBestPeak * amplitudeNormFactor(::cwtRowAmplitudeGain(*motherWavelets()[waveletFamily],
                                                                              searchBestH, searchBestF, familyParams,
                                                                              kAmplitudeKernelSigma))
                : searchBestPeak;
            nextHeatmapMaxSeed = (float)searchBestPeakShown; // see its own declaration and startHeatmapBuild's comment
            horizScaleTarget = searchBestH;
            if (motherWavelets()[waveletFamily]->hasFrequencyParam())
                freqScaleTarget = searchBestF;
            waveletDirty = true;
            waveletChangeTick = now;
            rebuildWaveletDisplayOnly(waveletFamily, horizScaleTarget, freqScaleTarget);
            hiResValid = false; // freshly rebuilt kernel must redraw next frame, not wait for a pan/zoom or the debounced conv build to invalidate the cache
            resetWaveletView(); // keep the mother wavelet centered through every shape change
            searchResultUntilTick = now + (Uint64)(4.0 * (double)perfFreq);
            searching = false;
            searchNeedsRun = false;
        }
    }

    // Background convolution/scalogram jobs capture main()'s locals by
    // reference (monoRaw, the staging buffers, etc.) -- must not let those
    // go out of scope while a thread is still using them, so wait for
    // whatever's in flight. shuttingDown makes heatmapThread's wait actually
    // brief regardless of how much of its build was left (see its own
    // declaration) -- convBuildThread/hoverConvBuildThread don't get the
    // same treatment since a single whole-recording convolution is already
    // bounded at roughly a second, not worth the same plumbing.
    shuttingDown.store(true, std::memory_order_relaxed);
    if (convBuildThread.joinable())      convBuildThread.join();
    if (hoverConvBuildThread.joinable()) hoverConvBuildThread.join();
    if (heatmapThread.joinable())        heatmapThread.join();

    if (waveTexLo) SDL_DestroyTexture(waveTexLo);
    if (waveTexHi) SDL_DestroyTexture(waveTexHi);
    if (waveTexHiFinal) SDL_DestroyTexture(waveTexHiFinal);
    if (heatmapTex) SDL_DestroyTexture(heatmapTex);
    for (auto* t : mipChainTemps) SDL_DestroyTexture(t);
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();
    return 0;
}
