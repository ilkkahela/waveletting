#include <gtest/gtest.h>

#include "waveform_render.hpp"
#include "waveform_pyramid.hpp"

#include <chrono>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

namespace {

// A fixed seed makes both the correctness checks and the benchmark below
// operate on byte-identical input every run, on every machine — required for
// the benchmark's timings to be comparable across runs and for the
// determinism check to mean anything.
constexpr uint32_t kSeed = 1234567u;

// Synthetic "seed input": a mix of a couple of sine tones plus seeded noise,
// clamped to [-1, 1] like real decoded PCM. Not just noise, so both the
// envelope's min/max path and its RMS-family bands see realistic structure
// rather than uniformly-random per-sample extremes.
std::vector<float> makeSeededSamples(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> noise(-0.05f, 0.05f);
    std::vector<float> ys(n);
    for (size_t i = 0; i < n; ++i) {
        double t = (double)i / 44100.0;
        float tone = 0.6f * std::sin(2.0 * M_PI * 220.0 * t) +
                     0.3f * std::sin(2.0 * M_PI * 5000.0 * t);
        ys[i] = std::clamp(tone + noise(rng), -1.0f, 1.0f);
    }
    return ys;
}

// Headless SDL surface + software renderer: draws entirely into memory, no
// window or display connection required, which is what makes this runnable
// in CI. SDL is reference-counted by subsystem, so Init/Quit per test is
// cheap and keeps tests independent.
struct HeadlessRenderer {
    SDL_Surface* surface = nullptr;
    SDL_Renderer* renderer = nullptr;

    HeadlessRenderer(int w, int h) {
        if (!SDL_WasInit(SDL_INIT_VIDEO)) SDL_Init(SDL_INIT_VIDEO);
        surface = SDL_CreateSurface(w, h, SDL_PIXELFORMAT_RGBA32);
        renderer = surface ? SDL_CreateSoftwareRenderer(surface) : nullptr;
    }
    ~HeadlessRenderer() {
        if (renderer) SDL_DestroyRenderer(renderer);
        if (surface) SDL_DestroySurface(surface);
    }
};

GammaCurve makeCurve(float globalPeak) { return GammaCurve{globalPeak, 5}; }

// Standalone reference (deliberately NOT sharing code with
// waveform_pyramid.hpp) for cross-checking queryPyramid: the same linear
// left-to-right accumulation drawWaveform itself still uses (see
// waveform_render.hpp) -- the pyramid isn't wired into rendering (see
// waveform_pyramid.hpp's header comment for why), just tested standalone here.
BinStat bruteForceRange(const std::vector<float>& ys, long i0, long i1) {
    BinStat b;
    b.mn = ys[i0];
    b.mx = ys[i0];
    for (long i = i0; i <= i1; ++i) {
        float v = ys[i];
        if (v < b.mn) b.mn = v;
        if (v > b.mx) b.mx = v;
        float av = std::fabs(v);
        float sq = av * av;
        b.sumSq += sq;
        b.sumCube += sq * av;
        b.sumQuad += sq * sq;
    }
    b.count = (uint32_t)(i1 - i0 + 1);
    return b;
}

// queryPyramid sums the same terms as bruteForceRange but in a different
// (tree-shaped) grouping, so float rounding differs by a few ULPs per merge
// — expected, not a bug (see waveform_pyramid.hpp's numerical-precision
// comment). Tolerance scales with count since sumSq/sumCube/sumQuad grow
// with it (each term is in [0,1]).
void expectBinStatNear(const BinStat& got, const BinStat& ref) {
    EXPECT_EQ(got.count, ref.count);
    EXPECT_FLOAT_EQ(got.mn, ref.mn);
    EXPECT_FLOAT_EQ(got.mx, ref.mx);
    float tol = std::max(1e-3f, (float)ref.count * 5e-6f);
    EXPECT_NEAR(got.sumSq, ref.sumSq, tol);
    EXPECT_NEAR(got.sumCube, ref.sumCube, tol);
    EXPECT_NEAR(got.sumQuad, ref.sumQuad, tol);
}

} // namespace

// ─── Coordinate transform (toWX/toSX) ───────────────────────────────────────
// These two are the pan/zoom primitives every panel's layout, mouse-hover
// readout, and hit-testing in wav_main.cpp builds on -- toSX maps a world
// (time/amplitude/scale) value to a screen pixel, toWX is its inverse. If
// they ever stop being exact inverses of each other, every one of those
// downstream computations (cursor readout, crosshair, panel content
// alignment) silently drifts.

TEST(CoordinateTransform, ToWXIsExactInverseOfToSX) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> panDist(-2000.0f, 2000.0f);
    std::uniform_real_distribution<float> scaleDist(0.001f, 5000.0f);
    std::uniform_real_distribution<float> worldDist(-10000.0f, 10000.0f);
    for (int i = 0; i < 500; ++i) {
        float pan = panDist(rng), scale = scaleDist(rng), world = worldDist(rng);
        float screen = toSX(world, pan, scale);
        float roundTripped = toWX(screen, pan, scale);
        EXPECT_NEAR(world, roundTripped, std::max(1e-3f, std::fabs(world) * 1e-4f));
    }
}

TEST(CoordinateTransform, ToSXIsIdentityAtZeroPanUnitScale) {
    EXPECT_FLOAT_EQ(toSX(123.5f, 0.0f, 1.0f), 123.5f);
    EXPECT_FLOAT_EQ(toWX(123.5f, 0.0f, 1.0f), 123.5f);
}

TEST(CoordinateTransform, ToSXIsLinearInWorldValue) {
    // toSX(a) + toSX(b) - toSX(0) == toSX(a+b) for a pure pan+scale affine
    // map -- catches an accidental non-affine change (e.g. a stray offset
    // baked into one branch but not another).
    constexpr float pan = 37.0f, scale = 4.25f;
    float a = 10.0f, b = -17.5f;
    float lhs = toSX(a, pan, scale) + toSX(b, pan, scale) - toSX(0.0f, pan, scale);
    float rhs = toSX(a + b, pan, scale);
    EXPECT_NEAR(lhs, rhs, 1e-2f);
}

// ─── Pyramid correctness ────────────────────────────────────────────────────

// Property-based: for a spread of buffer sizes (including small, odd, and
// power-of-two-adjacent N, where the ceil-based level pairing is most likely
// to go wrong at the boundary) cross-check queryPyramid against the brute
// force reference over many seeded random ranges, plus the edge cases
// (single-sample range, full-range query).
TEST(WaveformPyramid, MatchesBruteForceOverRandomRanges) {
    std::mt19937 rng(kSeed);
    for (long n : {1L, 2L, 3L, 4L, 5L, 7L, 8L, 9L, 17L, 31L, 32L, 33L, 1000L, 100037L}) {
        auto ys = makeSeededSamples((size_t)n, kSeed + (uint32_t)n);
        WaveformPyramid pyr = buildPyramid(ys);
        ASSERT_EQ(pyr.n, n);

        // Full-range query.
        expectBinStatNear(queryPyramid(pyr, ys, 0, n - 1), bruteForceRange(ys, 0, n - 1));
        // Every single-sample range.
        for (long i = 0; i < n; ++i)
            expectBinStatNear(queryPyramid(pyr, ys, i, i), bruteForceRange(ys, i, i));

        std::uniform_int_distribution<long> pick(0, n - 1);
        for (int trial = 0; trial < 50; ++trial) {
            long a = pick(rng), b = pick(rng);
            if (a > b) std::swap(a, b);
            expectBinStatNear(queryPyramid(pyr, ys, a, b), bruteForceRange(ys, a, b));
        }
    }
}

TEST(WaveformPyramid, EmptyBufferHasNoLevels) {
    WaveformPyramid pyr = buildPyramid({});
    EXPECT_EQ(pyr.n, 0);
    EXPECT_TRUE(pyr.levels.empty());
}

// ─── Correctness (drawWaveform) ─────────────────────────────────────────────

TEST(DrawWaveform, ProducesNonBlankOutputForNonSilentInput) {
    const int W = 400, H = 200;
    auto ys = makeSeededSamples(20000, kSeed);
    WaveformPyramid pyr = buildPyramid(ys);
    float peak = 0.0f;
    for (float v : ys) peak = std::max(peak, std::fabs(v));

    HeadlessRenderer hr(W, H);
    ASSERT_NE(hr.renderer, nullptr);
    SDL_SetRenderDrawColor(hr.renderer, 0, 0, 0, 255);
    SDL_RenderClear(hr.renderer);

    // Zoomed out: the whole 20000-sample buffer mapped across the window, so
    // this exercises the min/max-binning envelope path (samplesPerCol > 1).
    drawWaveform(hr.renderer, ys, pyr, /*sampleRate=*/44100.0, /*panX=*/0.0f,
                 /*scaleX=*/(float)W / (float)ys.size() * 44100.0f,
                 /*centerY=*/H / 2.0f, /*ampScale=*/H / 2.0f, W,
                 SDL_Color{255, 255, 255, 255}, /*ss=*/1, makeCurve(peak),
                 /*bgIsWhite=*/false);
    SDL_RenderPresent(hr.renderer);

    // Some pixel must differ from the black background wherever the waveform
    // was drawn — a broad correctness signal without pinning exact pixels.
    auto* px = (const uint8_t*)hr.surface->pixels;
    int bpp = SDL_BYTESPERPIXEL(hr.surface->format);
    bool sawNonBlack = false;
    for (int y = 0; y < H && !sawNonBlack; ++y) {
        const uint8_t* row = px + (size_t)y * hr.surface->pitch;
        for (int x = 0; x < W; ++x) {
            const uint8_t* p = row + (size_t)x * bpp;
            if (p[0] || p[1] || p[2]) { sawNonBlack = true; break; }
        }
    }
    EXPECT_TRUE(sawNonBlack);
}

TEST(DrawWaveform, EmptyInputDrawsNothingAndDoesNotCrash) {
    HeadlessRenderer hr(100, 100);
    ASSERT_NE(hr.renderer, nullptr);
    SDL_SetRenderDrawColor(hr.renderer, 10, 20, 30, 255);
    SDL_RenderClear(hr.renderer);

    std::vector<float> empty;
    WaveformPyramid pyr = buildPyramid(empty);
    drawWaveform(hr.renderer, empty, pyr, 44100.0, 0.0f, 1.0f, 50.0f, 50.0f, 100,
                 SDL_Color{255, 255, 255, 255}, 1, makeCurve(1.0f), false);
    SDL_RenderPresent(hr.renderer);

    auto* px = (const uint8_t*)hr.surface->pixels;
    int bpp = SDL_BYTESPERPIXEL(hr.surface->format);
    const uint8_t* p0 = px;
    EXPECT_EQ(p0[0], 10);
    EXPECT_EQ(p0[1], 20);
    EXPECT_EQ(p0[2], 30);
    (void)bpp;
}

// Same seed, same call, twice: must produce byte-identical pixels. This is
// the property the benchmark below leans on to be replicable — if rendering
// weren't deterministic given identical input, per-iteration timings would
// also be comparing apples to oranges across runs.
TEST(DrawWaveform, DeterministicForFixedSeed) {
    const int W = 300, H = 150;
    auto ys = makeSeededSamples(50000, kSeed);
    WaveformPyramid pyr = buildPyramid(ys);
    float peak = 0.0f;
    for (float v : ys) peak = std::max(peak, std::fabs(v));

    auto renderOnce = [&]() {
        HeadlessRenderer hr(W, H);
        SDL_SetRenderDrawColor(hr.renderer, 0, 0, 0, 255);
        SDL_RenderClear(hr.renderer);
        drawWaveform(hr.renderer, ys, pyr, 44100.0, 0.0f,
                     (float)W / (float)ys.size() * 44100.0f, H / 2.0f,
                     H / 2.0f, W, SDL_Color{255, 255, 255, 255}, 2,
                     makeCurve(peak), false);
        SDL_RenderPresent(hr.renderer);
        size_t bytes = (size_t)hr.surface->pitch * hr.surface->h;
        return std::vector<uint8_t>((uint8_t*)hr.surface->pixels,
                                     (uint8_t*)hr.surface->pixels + bytes);
    };

    auto a = renderOnce();
    auto b = renderOnce();
    EXPECT_EQ(a, b);
}

// ─── Correctness (tint / lineWidthPx) ───────────────────────────────────────
//
// These exercise the two params drawWaveform gained for the PHASE panel's
// navy carrier-phase reference (see wav_main.cpp): `tint`, which recolors
// the otherwise-fixed white/gray envelope palette by multiplying it with
// `color`, and `lineWidthPx`, the zoomed-in stroke width.

// Reads back a single pixel as (r,g,b,a) from a HeadlessRenderer's surface.
SDL_Color readPixel(HeadlessRenderer& hr, int x, int y) {
    auto* px = (const uint8_t*)hr.surface->pixels;
    int bpp = SDL_BYTESPERPIXEL(hr.surface->format);
    const uint8_t* p = px + (size_t)y * hr.surface->pitch + (size_t)x * bpp;
    return SDL_Color{p[0], p[1], p[2], p[3]};
}

TEST(DrawWaveform, TintRecolorsTheGammaLevelNineOverrideInsteadOfLeavingItWhite) {
    // Regression test for a real bug caught while writing this: fadeToBlack's
    // curve.level>=9 branch used to unconditionally return literal white,
    // discarding the already-tinted base color entirely -- meaning a tinted
    // (e.g. navy) trace would silently revert to plain white at gamma level
    // 9 specifically, undoing the whole point of tinting it. Level 9 forces
    // every column to the same flat color regardless of loudness, which
    // makes this the simplest case to pin an *exact* expected pixel value to.
    const int W = 200, H = 100;
    auto ys = makeSeededSamples(20000, kSeed);
    WaveformPyramid pyr = buildPyramid(ys);
    float peak = 0.0f;
    for (float v : ys) peak = std::max(peak, std::fabs(v));

    HeadlessRenderer hr(W, H);
    ASSERT_NE(hr.renderer, nullptr);
    SDL_SetRenderDrawColor(hr.renderer, 0, 0, 0, 255);
    SDL_RenderClear(hr.renderer);

    const SDL_Color navy{45, 75, 130, 255};
    GammaCurve level9{peak, 9};
    // Zoomed out (envelope path, samplesPerCol > 3 -- see makeSeededSamples'
    // call site in ProducesNonBlankOutputForNonSilentInput for the same math).
    drawWaveform(hr.renderer, ys, pyr, 44100.0, 0.0f,
                 (float)W / (float)ys.size() * 44100.0f, H / 2.0f, H / 2.0f, W,
                 navy, /*ss=*/1, level9, /*bgIsWhite=*/false,
                 /*lineWidthPx=*/2.0f, /*tint=*/true);
    SDL_RenderPresent(hr.renderer);

    // Level 9 paints every column full-height, so the vertical center must
    // be inside the waveform at every x with real samples -- exact navy,
    // not white, and no stray green/blue the untinted white wouldn't have.
    SDL_Color got = readPixel(hr, W / 2, H / 2);
    EXPECT_EQ(got.r, navy.r);
    EXPECT_EQ(got.g, navy.g);
    EXPECT_EQ(got.b, navy.b);
}

TEST(DrawWaveform, UntintedDefaultStillProducesPlainWhiteAtGammaLevelNine) {
    // The other half of the same regression: every *existing* caller (the
    // wavelet/input/convolution panels) never passes tint=true, so this
    // locks in that they still get literal flat white at level 9 regardless
    // of whatever `color` they're drawn with -- the fix above must not have
    // changed the untinted default's output at all.
    const int W = 200, H = 100;
    auto ys = makeSeededSamples(20000, kSeed);
    WaveformPyramid pyr = buildPyramid(ys);
    float peak = 0.0f;
    for (float v : ys) peak = std::max(peak, std::fabs(v));

    HeadlessRenderer hr(W, H);
    ASSERT_NE(hr.renderer, nullptr);
    SDL_SetRenderDrawColor(hr.renderer, 0, 0, 0, 255);
    SDL_RenderClear(hr.renderer);

    GammaCurve level9{peak, 9};
    // tint left at its default (false); color is an arbitrary non-white
    // value specifically to prove it's being ignored, as documented.
    drawWaveform(hr.renderer, ys, pyr, 44100.0, 0.0f,
                 (float)W / (float)ys.size() * 44100.0f, H / 2.0f, H / 2.0f, W,
                 SDL_Color{255, 0, 0, 255}, /*ss=*/1, level9, /*bgIsWhite=*/false);
    SDL_RenderPresent(hr.renderer);

    SDL_Color got = readPixel(hr, W / 2, H / 2);
    EXPECT_EQ(got.r, 255);
    EXPECT_EQ(got.g, 255);
    EXPECT_EQ(got.b, 255);
}

TEST(DrawWaveform, LineWidthPxScalesTheZoomedInStrokeThicknessProportionally) {
    // Zoomed-in (line) mode: a flat, constant-value signal draws as a level
    // horizontal strip whose pixel height should track lineWidthPx directly
    // -- halfW = lineWidthPx * ss * 0.5 in the perpendicular-offset geometry
    // (see waveform_render.hpp), so at ss=1 the strip's height in pixels
    // should be ~lineWidthPx itself.
    const int W = 100, H = 100;
    const size_t N = 50;
    std::vector<float> ys(N, 0.5f); // flat signal, not silent, not clipped
    WaveformPyramid pyr = buildPyramid(ys);
    GammaCurve curve = makeCurve(1.0f);

    // samplesPerCol = sampleRate / (ss * scaleX); this scaleX spans the
    // whole 50-sample buffer across the 100px window, giving well under the
    // 3-samples-per-column line-mode threshold.
    const double sampleRate = 44100.0;
    const float scaleX = (float)W / (float)N * (float)sampleRate;
    const float centerY = H / 2.0f, ampScale = 40.0f;

    auto strokeHeightAt = [&](float lineWidthPx) {
        HeadlessRenderer hr(W, H);
        SDL_SetRenderDrawColor(hr.renderer, 0, 0, 0, 255);
        SDL_RenderClear(hr.renderer);
        drawWaveform(hr.renderer, ys, pyr, sampleRate, 0.0f, scaleX, centerY, ampScale, W,
                     SDL_Color{255, 255, 255, 255}, /*ss=*/1, curve, /*bgIsWhite=*/false,
                     lineWidthPx, /*tint=*/false);
        SDL_RenderPresent(hr.renderer);
        int count = 0;
        for (int y = 0; y < H; ++y)
            if (readPixel(hr, W / 2, y).r > 10) ++count;
        return count;
    };

    int thin = strokeHeightAt(2.0f);
    int thick = strokeHeightAt(10.0f);
    EXPECT_GE(thin, 1);
    EXPECT_GT(thick, thin * 3); // nominal 5x ratio; generous tolerance for AA softening at the edges
}

// ─── Benchmark: pyramid construction ────────────────────────────────────────
//
// buildPyramid() is a one-time cost paid at WAV load, not per frame — this
// confirms it stays small even for a multi-million-sample buffer (input.wav
// is ~3.9M mono samples). Left enabled (not DISABLED_) since a few builds of
// a few million samples is well under a second, unlike the full-redraw
// benchmark below.
TEST(WaveformPyramid, BenchmarkBuild) {
    constexpr int kPasses = 20;
    constexpr size_t kNumSamples = 4000000; // ~input.wav's mono sample count

    auto ys = makeSeededSamples(kNumSamples, kSeed);
    std::vector<double> buildMicros;
    buildMicros.reserve(kPasses);

    for (int i = 0; i < kPasses; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        WaveformPyramid pyr = buildPyramid(ys);
        auto t1 = std::chrono::steady_clock::now();
        ASSERT_EQ(pyr.n, (long)kNumSamples);
        buildMicros.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }

    std::sort(buildMicros.begin(), buildMicros.end());
    double total = std::accumulate(buildMicros.begin(), buildMicros.end(), 0.0);
    double mean = total / buildMicros.size();
    double median = buildMicros[buildMicros.size() / 2];

    printf("[BenchmarkBuild] passes=%d samples=%zu mean=%.1fus median=%.1fus min=%.1fus max=%.1fus\n",
           kPasses, kNumSamples, mean, median, buildMicros.front(), buildMicros.back());
    RecordProperty("mean_us", mean);
    RecordProperty("median_us", median);
}

// ─── Benchmark: full redraw ─────────────────────────────────────────────────
//
// Not a pass/fail perf gate (thresholds like that are flaky across machines
// and CI load) — it runs a fixed, seed-derived workload for a fixed number of
// passes and reports timing stats, so the *input* is exactly reproducible
// run-to-run even though wall-clock time naturally isn't. Compare successive
// runs on the same machine to judge whether a change regressed (or fixed)
// rendering cost.
//
// IMPORTANT CAVEAT: HeadlessRenderer uses SDL_CreateSoftwareRenderer, not
// the GPU-accelerated backend wav_main.cpp actually gets from
// SDL_CreateRenderer(window, nullptr). The two behave very differently here:
// the software renderer defers a call's real per-pixel rasterization cost
// until SDL_RenderPresent (measured directly -- SDL_RenderGeometry/RenderLine
// calls themselves are cheap to *enqueue*, but Present pays for all of it),
// so "fewer draw calls" doesn't reliably predict "faster" the way it does on
// a real GPU renderer -- this benchmark's numbers (mean ~32.4ms/median
// ~36.9ms per pass with the original per-column SDL_RenderLine code; the
// batched SDL_RenderGeometry version measured *slower* here, ~48-50ms) are
// software-renderer artifacts and should NOT be used to judge either the
// RenderGeometry batching or the pyramid.
//
// The real, decisive numbers came from instrumenting the actual windowed app
// (temporarily, then reverted) against input.wav at its real default
// settings (ss=16, full ~3.9M-sample file), A/B/C testing three configs of
// one renderPass call:
//   A: original SDL_RenderLine, no pyramid        -> ~29.7ms
//   B: batched SDL_RenderGeometry, no pyramid      -> ~26.0ms
//   C: batched SDL_RenderGeometry + WaveformPyramid -> ~14.8ms
// Both optimizations are real, additive wins on the renderer the app
// actually uses -- roughly halving frame cost together -- which is why both
// are wired in (see wav_main.cpp's buildPyramid(mono) call and drawWaveform's
// use of SDL_RenderGeometry above) despite what this specific benchmark says.
//
// DISABLED_ (GoogleTest convention): thousands of full-window redraws take
// tens of seconds, which is too slow to run on every `ctest`/`make test`.
// Run it explicitly with:
//   ./waveform_render_test --gtest_also_run_disabled_tests \
//       --gtest_filter='*BenchmarkManyPasses*'
TEST(DrawWaveform, DISABLED_BenchmarkManyPasses) {
    constexpr int kPasses = 3000;
    constexpr size_t kNumSamples = 200000; // ~4.5s @ 44.1kHz, zoomed out
    constexpr int W = 1280, H = 800;
    constexpr int kSupersample = 2;

    auto ys = makeSeededSamples(kNumSamples, kSeed);
    WaveformPyramid pyr = buildPyramid(ys); // built once, like at WAV load
    float peak = 0.0f;
    for (float v : ys) peak = std::max(peak, std::fabs(v));
    GammaCurve curve = makeCurve(peak);

    HeadlessRenderer hr(W, H);
    ASSERT_NE(hr.renderer, nullptr);

    // Seeded per-pass jitter on pan/scale stands in for a user dragging /
    // zooming across many frames, so the benchmark doesn't just measure one
    // memoized column layout — but it's driven by the same fixed seed, so
    // the exact sequence of (panX, scaleX) values is identical every run.
    std::mt19937 jitterRng(kSeed);
    std::uniform_real_distribution<float> panJitter(-500.0f, 500.0f);
    std::uniform_real_distribution<float> scaleJitter(0.5f, 4.0f);

    std::vector<double> passMicros;
    passMicros.reserve(kPasses);

    for (int i = 0; i < kPasses; ++i) {
        float panX = panJitter(jitterRng);
        float scaleX = ((float)W / (float)kNumSamples * 44100.0f) * scaleJitter(jitterRng);

        auto t0 = std::chrono::steady_clock::now();
        SDL_SetRenderDrawColor(hr.renderer, 0, 0, 0, 255);
        SDL_RenderClear(hr.renderer);
        drawWaveform(hr.renderer, ys, pyr, 44100.0, panX, scaleX, H / 2.0f,
                     H / 2.0f, W, SDL_Color{255, 255, 255, 255},
                     kSupersample, curve, false);
        SDL_RenderPresent(hr.renderer);
        auto t1 = std::chrono::steady_clock::now();

        passMicros.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }

    std::sort(passMicros.begin(), passMicros.end());
    double total = std::accumulate(passMicros.begin(), passMicros.end(), 0.0);
    double mean = total / passMicros.size();
    double median = passMicros[passMicros.size() / 2];
    double p95 = passMicros[(size_t)(passMicros.size() * 0.95)];
    double minV = passMicros.front(), maxV = passMicros.back();

    printf("[BenchmarkManyPasses] passes=%d samples=%zu win=%dx%d ss=%d\n",
           kPasses, kNumSamples, W, H, kSupersample);
    printf("[BenchmarkManyPasses] mean=%.1fus median=%.1fus p95=%.1fus min=%.1fus max=%.1fus total=%.2fms\n",
           mean, median, p95, minV, maxV, total / 1000.0);

    RecordProperty("mean_us", mean);
    RecordProperty("median_us", median);
    RecordProperty("p95_us", p95);

    // Sanity bound only, generous enough to never flake on a loaded CI box —
    // it exists to catch an accidental O(n^2)-style regression, not to
    // enforce a performance target.
    EXPECT_LT(mean, 200000.0) << "drawWaveform mean pass time is unexpectedly high";
}
