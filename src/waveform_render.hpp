#pragma once

// Waveform envelope rendering: pulled out of wav_main.cpp so it can be
// exercised directly by tests/waveform_render_test.cpp (both correctness and
// benchmark passes) without dragging in the windowing/input/HUD code in
// wav_main.cpp. Everything here is `inline` since it's included from more
// than one translation unit.

#include <SDL3/SDL.h>
#include "waveform_pyramid.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

// ─── View math ────────────────────────────────────────────────────────────────

inline float toSX(float wx, float panX, float sx) { return panX + wx * sx; }
inline float toWX(float px, float panX, float sx) { return (px - panX) / sx; }

// ─── Waveform rendering ─────────────────────────────────────────────────────
// Two rendering strategies depending on zoom level:
//
//  - Zoomed out (>1 sample per column): a vertical min/max envelope segment
//    per column, built from a white-core/dark-rim nested fill plus a hot
//    highlight — see the layer comments further down.
//  - Zoomed in (<=1 sample per column): a continuous line through the actual
//    pixel, which sample wins a given column reflows every frame — visible
//    zooming, exactly like a DAW's sample-level waveform view.
//
// `ss` is a supersampling factor: the caller renders into an offscreen texture
// at `winW * ss` and downsamples, which is what it takes to avoid the aliasing
// that make a 1px SDL_RenderLine waveform look "raggedy". Looping at texture
// resolution here (rather than drawing at window resolution and letting
// SDL_SetRenderScale stretch it) is what it takes to avoid 1-texel gaps
// between adjacent columns' bars at high ss.
//
// The zoomed-out envelope is two solid nested fills plus a small additive
// highlight, each column's fill extents set entirely by its own real
// statistics (never reshaped/shrunk by the level) — the "volumetric" DAW
// look, now framed as a white core fading into a dark rim rather than 5
// separately-tinted rings:
//
//   1. dark rim:  true min/max (peak)         -> filled dim gray
//   2. white core: interpolated boundary stat -> filled near-white
//   3. hot spine: mean square, unrooted (MS)  -> additive white highlight
//
// The rim always spans the column's true peak, so the envelope's real extent
// ("where the energy ends") is always fully covered — no gap ever opens up
// between the white core and the true extrema. Keys 1-9 (`level` below) move
// where the boundary between the white core and the dark rim sits, by
// picking (and interpolating between) one of this column's own nested
// statistics — level doesn't touch color at all, only that boundary's
// position. Because MS <= RMS <= cubeM <= quadM <= peak always (power-mean
// inequality; MS is RMS before the final square root, so it's strictly
// tighter still), these four plus the true peak form a natural monotonic
// sequence of 5 anchor radii to interpolate the boundary across.
struct EnvelopeCol { float mn, mx; float ms, rms, cubeM, quadM; bool valid; };

// `level` (1-9, keys 1-9) selects where the white/dark boundary sits along
// each column's own {ms, rms, cubeM, quadM, peak} anchor sequence, gamma-
// spaced rather than linear: 1 puts it at `ms` (mostly dark, a small hot
// core), 8 reaches `peak` ("near white", still loudness-faded), and 9 is a
// hard override -- flat, fully opaque white regardless of loudness.
// `globalPeak` still drives the per-column loudness fade (fadeToBlack
// below), independent of `level` (except at level 9, which skips it).
struct GammaCurve { float globalPeak; int level = 5; };

// `lineWidthPx` sets the zoomed-in (line-mode) stroke width in final
// pixels; `tint`, when true, recolors the zoomed-out envelope mode's
// otherwise-fixed white/gray palette by multiplying it with `color` --
// e.g. a navy `color` turns the white core into a solid navy and the dark
// rim into an even darker, desaturated navy, an at-a-glance-distinct
// "navy gray" band rather than the neutral grayscale every other series
// renders as. Both default to the plain, untinted look every existing
// caller already had before these two params existed. `forceLine`, when
// true, skips the zoomed-out min/max envelope mode entirely and always
// takes the continuous-line path below, regardless of samplesPerCol --
// for a caller that would rather see a real (if occasionally zigzagging
// at extreme zoom-out) line through every sample than the aggregated
// envelope, e.g. the WAVELET panel.
inline void drawWaveform(SDL_Renderer* r, const std::vector<float>& ys,
                          const WaveformPyramid& pyramid,
                          double sampleRate, float panX, float scaleX,
                          float centerY, float ampScale, int winW, SDL_Color color,
                          int ss, const GammaCurve& curve, bool bgIsWhite,
                          float lineWidthPx = 2.0f, bool tint = false,
                          bool forceLine = false) {
    const long N = (long)ys.size();
    if (N == 0) return;

    // Note: the 5-layer envelope palette below is fixed, not series-tinted;
    // `color` is only used by the zoomed-in sample-line path further down.
    const int texW = winW * ss;
    const double samplesPerCol = sampleRate / ((double)ss * scaleX);

    // Threshold: below this many samples per column there's nothing
    // meaningful left to bin (that's what the continuous sample-line path
    // below is for). Above it, fill a solid bar — critically, NOT thin
    // connecting lines: a fast oscillation has many samples per screen
    // pixel, and a thin line only traces a sparse zigzag through that space
    // instead of filling it, which reads as the waveform suddenly going
    // dark right where it's busiest. Bars don't have that problem since
    // they always fill their full min/max span solid regardless of how many
    // samples land in them.
    //
    // Raised above the "exactly 1" point where bars stop being strictly
    // necessary: switching to the line path a bit earlier (while still a
    // few samples per column) means less time spent looking at a min/max
    // envelope while zooming in before the actual sample-accurate curve
    // appears, at the cost of a slightly busier/zigzaggier line on fast
    // oscillations in that last stretch before line mode would otherwise
    // have kicked in anyway.
    constexpr double kLineModeSamplesPerColThreshold = 3.0;
    if (!forceLine && samplesPerCol > kLineModeSamplesPerColThreshold) {
        static thread_local std::vector<EnvelopeCol> cols;
        cols.resize(texW);

        // Each column's sample window is widened to ~3x its native width and
        // centered on the column, so neighboring columns' windows overlap by
        // about 2/3. Binning with disjoint, exactly-column-width windows beats
        // against periodic content (its period rarely divides the column
        // width evenly), which is what produced visible moire/ripple on a
        // pure test tone; overlapping windows is a standard box-filter
        // anti-alias for this — it smooths the bin-to-bin transitions enough
        // to break up the beat pattern without blurring away real transients.
        const float colW = 1.f / ss;
        for (int xt = 0; xt < texW; ++xt) {
            float xLogical = (float)xt / (float)ss;
            float wxL = toWX(xLogical - colW,          panX, scaleX);
            float wxR = toWX(xLogical + 1.f/ss + colW, panX, scaleX);
            long i0raw = (long)std::floor(wxL * sampleRate);
            long i1raw = (long)std::ceil (wxR * sampleRate);

            // Columns entirely before sample 0 or after the last sample have
            // no real data. Clamping their index range to [0, N) instead of
            // skipping them would make every such column read sample 0 (or
            // N-1) over and over — a flat shelf sitting at that one sample's
            // value, stretching out for as far as you pan past the actual
            // recording. Skip them outright so that region just stays empty.
            if (i1raw < 0 || i0raw >= N) { cols[xt].valid = false; continue; }

            long i0 = std::clamp(i0raw, 0L, N - 1);
            long i1 = std::clamp(i1raw, 0L, N - 1);
            if (i1 < i0) i1 = i0;

            BinStat b = queryPyramid(pyramid, ys, i0, i1);
            double count = (double)b.count;
            double meanSq = (double)b.sumSq / count;
            cols[xt] = {
                b.mn, b.mx,
                (float)meanSq,
                (float)std::sqrt(meanSq),
                (float)std::cbrt((double)b.sumCube / count),
                (float)std::pow ((double)b.sumQuad / count, 0.25),
                true,
            };
        }

        // Batched per-layer bar drawing: each layer below issues one
        // SDL_RenderGeometry call for all its columns instead of one
        // SDL_SetRenderDrawColor+SDL_RenderLine call per column -- at
        // texW~2560 and 5 layers, that's ~25,600 SDL calls/frame collapsed
        // to ~7 (5 RenderGeometry + 2 blend-mode switches). Reuses the same
        // build-a-vertex-buffer-then-one-RenderGeometry-call technique the
        // zoomed-in sample-line path below already uses for its geometry.
        // Measured on the real GPU-accelerated renderer wav_main.cpp actually
        // uses (SDL_CreateRenderer(window, nullptr)) via a temporary
        // instrumented run against input.wav at the app's real default
        // settings (ss=16, full ~3.9M-sample file): this batching alone cut
        // renderPass from ~29.7ms to ~26.0ms, and combined with the
        // WaveformPyramid below, ~14.8ms -- about half of the unoptimized
        // baseline. See tests/waveform_render_test.cpp's BenchmarkManyPasses
        // comment for why the *headless test* benchmark disagreed (it uses
        // SDL's software renderer, which behaves very differently here).
        static thread_local std::vector<SDL_Vertex> verts;
        auto addBar = [&](int xt, float top, float bot, SDL_Color color) {
            SDL_FColor fc{color.r / 255.0f, color.g / 255.0f, color.b / 255.0f, color.a / 255.0f};
            float xL = (float)xt, xR = xL + 1.0f;
            SDL_Vertex a{{xL, top}, fc, {0, 0}};
            SDL_Vertex b{{xR, top}, fc, {0, 0}};
            SDL_Vertex c{{xR, bot}, fc, {0, 0}};
            SDL_Vertex d{{xL, bot}, fc, {0, 0}};
            verts.push_back(a); verts.push_back(b); verts.push_back(c);
            verts.push_back(a); verts.push_back(c); verts.push_back(d);
        };
        auto flushLayer = [&]() {
            if (!verts.empty()) SDL_RenderGeometry(r, nullptr, verts.data(), (int)verts.size(), nullptr, 0);
            verts.clear();
        };

        // Both the dark rim and white core (and the hot spine) fade their
        // base color toward black as the column's own loudness (peak
        // relative to the global peak) drops toward silence, so the full
        // black-to-white grayscale range is actually present across the
        // waveform rather than every column sitting at the same fixed tint
        // regardless of how quiet it is. Only RGB fades -- alpha (and the
        // minimum-thickness fill below) stay as-is, so silence still reads
        // as a solid, if near-black, thin line rather than fading to
        // invisible/transparent.
        // A linear colPeak/globalPeak fade left most real audio (whose peaks
        // sit well under the global peak most of the time) looking crushed
        // toward black. Reshaping the fade fraction by 1/kFadeGamma before
        // applying it controls how aggressively mid loudness gets crushed
        // toward dark before reaching true 0 at silence and 1 at the loudest
        // column. kFadeGamma > 1 (exponent 1/kFadeGamma < 1) lifts mid/low
        // loudness up rather than crushing it -- most real audio (whose
        // peaks sit well under the global peak most of the time) reads
        // noticeably brighter than a straight linear fade would.
        constexpr float kFadeGamma = 2.0f;
        // Floor on the fade fraction so true silence lands on a dark gray
        // instead of pure black -- keeps the darkest end of the grayscale
        // range brighter without touching the rest of the curve's shape.
        constexpr float kDarkFloor = 0.14f;
        // On a white backdrop, the near-black colors that quiet regions fade
        // toward still carry their normal (well under 255) alpha, so
        // alpha-blending against white doesn't land on black at all -- it
        // lands on a pale gray with the white showing through. Ramp alpha up
        // toward fully opaque as fade -> 0 (silence) so the darkest regions
        // actually render as true black there; at fade -> 1 (loud) alpha
        // eases back to the color's normal value, leaving loud regions
        // unaffected.
        // Posterized rather than a smooth gradient: snaps to one of 13 flat
        // steps -- darkest, 11 midtones, white -- like an LED loudness
        // meter's rungs, instead of a continuous fade.
        constexpr int kMidtoneSteps = 11;
        constexpr int kFadeSteps = kMidtoneSteps + 1; // intervals between the 13 levels

        // Where the white/dark boundary sits, and how bright the loudness
        // fade is allowed to bottom out: `level` picks a point along the
        // 5-anchor sequence {ms, rms, cubeM, quadM, peak} for this column.
        // The two ends are fixed -- level 1 sits exactly at anchor 0 (ms,
        // mostly dark) and level 8 exactly at anchor 4 (peak, "near white")
        // -- and levels 2-7 interpolate between them along a gamma curve
        // rather than linearly. kLevelCurveGamma < 1 front-loads that curve
        // (fast rise off level 1, flattening out toward level 8) so the
        // midtone levels read brighter sooner instead of staying dim until
        // the last couple of keys. Level 9
        // doesn't need special handling here: t clamps to the same endpoint
        // as level 8, and fadeToBlack's level>=9 override (below) is what
        // actually makes it flat white instead of just "near white".
        // Computed once per frame since it only depends on `level`, not the
        // column.
        constexpr float kLevelCurveGamma = 0.5f;
        const float t   = std::pow(std::clamp((float)(curve.level - 1) / 7.0f, 0.0f, 1.0f), kLevelCurveGamma);
        const float pos = t * 4.0f; // 0..4 across the 5 anchors
        // Higher levels don't just push the boundary out further -- they
        // also raise the minimum brightness a quiet column's fade can fall
        // to, using the same `t` so levels 2-7 brighten in lockstep with
        // level 8 rather than staying dim while only their white *area*
        // grows. Level 1 is unaffected (t=0, no floor raised).
        constexpr float kLevelBrightFloor = 0.95f; // level 8's floor (t=1)
        const float levelFloor = t * kLevelBrightFloor;
        // Level 9 is a hard override, not just the boundary reaching the
        // peak anchor: every layer (dark rim included) renders flat, fully
        // opaque white regardless of a column's own loudness -- an actually
        // solid white waveform silhouette, not "near white with quiet parts
        // still dim". Level 8 reaches the same boundary geometrically (see
        // `pos` above) and gets the brightness floor above, but still goes
        // through the normal loudness fade otherwise, which is what keeps
        // it "near white" rather than flat.
        //
        // Tinted, "flat opaque white" would defeat the entire point of
        // tinting -- it'd make a navy reference trace revert to plain white
        // at this one gamma setting, silently undoing the tint. So when
        // tinted, the flat override lands on flat opaque `color` instead of
        // literal white, consistent with every other level's tinted output.
        auto fadeToBlack = [&](SDL_Color c, float colPeak) -> SDL_Color {
            if (curve.level >= 9) return tint ? SDL_Color{color.r, color.g, color.b, 255} : SDL_Color{255, 255, 255, 255};
            float lin     = std::clamp(colPeak / curve.globalPeak, 0.0f, 1.0f);
            float shaped  = std::pow(lin, 1.0f / kFadeGamma);
            float stepped = std::round(shaped * kFadeSteps) / (float)kFadeSteps;
            float fade    = kDarkFloor + (1.0f - kDarkFloor) * stepped;
            fade = std::max(fade, levelFloor);
            float a = bgIsWhite ? (255.0f + (c.a - 255.0f) * fade) : (float)c.a;
            return SDL_Color{
                (uint8_t)std::clamp(c.r * fade, 0.0f, 255.0f),
                (uint8_t)std::clamp(c.g * fade, 0.0f, 255.0f),
                (uint8_t)std::clamp(c.b * fade, 0.0f, 255.0f),
                (uint8_t)std::clamp(a, 0.0f, 255.0f)
            };
        };
        // Multiply-tint: since whiteBase/hotBase start at (255,255,255,*),
        // multiplying by `color` lands exactly on `color` itself for those
        // two layers, with darkBase landing on a proportionally darker,
        // equally-tinted shade -- one coherent tinted gradient rather than
        // three independently-colored layers.
        auto tintOf = [&](SDL_Color base) -> SDL_Color {
            if (!tint) return base;
            return SDL_Color{
                (Uint8)((int)base.r * color.r / 255),
                (Uint8)((int)base.g * color.g / 255),
                (Uint8)((int)base.b * color.b / 255),
                base.a
            };
        };
        const SDL_Color darkBase = tintOf(SDL_Color{150, 150, 168, 165});
        // Full opacity: at fade=1 (the column at or above the global peak)
        // this must land on literal opaque (255,255,255,255), not a
        // still-translucent near-white blending with the background --
        // untinted, that is; tinted, it lands on `color` at full alpha.
        const SDL_Color whiteBase = tintOf(SDL_Color{255, 255, 255, 255});
        const SDL_Color hotBase   = tintOf(SDL_Color{255, 255, 255, 190});
        const float minH = (float)ss;
        const int lo = std::clamp((int)std::floor(pos), 0, 3);
        const int hi = lo + 1;
        const float frac = std::clamp(pos - (float)lo, 0.0f, 1.0f);

        // 1. Dark rim: always the column's true peak extent, so the real
        // envelope ("where the energy ends") is always fully covered, no
        // matter where the white/dark boundary below sits.
        verts.reserve((size_t)texW * 6);
        for (int xt = 0; xt < texW; ++xt) {
            const auto& c = cols[xt];
            if (!c.valid) continue;
            float colPeak = std::max(std::fabs(c.mn), std::fabs(c.mx));
            SDL_Color dc = fadeToBlack(darkBase, colPeak);
            float top = (centerY - c.mx * ampScale) * ss;
            float bot = (centerY - c.mn * ampScale) * ss;
            if (bot - top < minH) { float mid = (top + bot) * 0.5f; top = mid - minH * 0.5f; bot = mid + minH * 0.5f; }
            addBar(xt, top, bot, dc);
        }
        flushLayer();
        // 2. White core: extends out to the level-selected boundary, which
        // is itself one of this column's own real statistics (or an
        // interpolation between two adjacent ones) -- genuinely data-driven,
        // like a DAW's RMS overlay, not a fixed cutoff, and by construction
        // never past colPeak so it can never poke out past the dark rim.
        verts.reserve((size_t)texW * 6);
        for (int xt = 0; xt < texW; ++xt) {
            const auto& c = cols[xt];
            if (!c.valid) continue;
            float colPeak = std::max(std::fabs(c.mn), std::fabs(c.mx));
            SDL_Color wc = fadeToBlack(whiteBase, colPeak);
            float anchors[5] = { c.ms, c.rms, c.cubeM, c.quadM, colPeak };
            float boundary = anchors[lo] + (anchors[hi] - anchors[lo]) * frac;
            float rad = boundary * ampScale * ss;
            addBar(xt, centerY * ss - rad, centerY * ss + rad, wc);
        }
        flushLayer();
        // 3. Hot spine: mean square (unrooted, so always <= rms <= ... <=
        // peak), fixed at that anchor regardless of level -- the
        // Pro-Tools-style overexposed loudness spine. Additive blending
        // (rather than alpha) is what gives it that genuinely "hot"
        // punched-through-white look instead of just another flat gray tone
        // -- harmless for the untinted white/gray palette (white+white
        // stays clamped white), but tinted, adding a full copy of `color`
        // on top of the already-`color`-tinted white core doubles it (e.g.
        // navy (45,75,130) becomes (90,150,255), a washed-out lighter blue,
        // not navy) -- so tinted, this layer alpha-blends instead, landing
        // on a brighter shade *within* the tint's own hue rather than
        // overshooting past it.
        SDL_SetRenderDrawBlendMode(r, tint ? SDL_BLENDMODE_BLEND : SDL_BLENDMODE_ADD);
        verts.reserve((size_t)texW * 6);
        for (int xt = 0; xt < texW; ++xt) {
            const auto& c = cols[xt];
            if (!c.valid) continue;
            float colPeak = std::max(std::fabs(c.mn), std::fabs(c.mx));
            SDL_Color hc = fadeToBlack(hotBase, colPeak);
            float rMs = std::min(c.ms, colPeak) * ampScale * ss;
            float top = centerY * ss - rMs, bot = centerY * ss + rMs;
            if (bot - top < minH) { float mid = (top + bot) * 0.5f; top = mid - minH * 0.5f; bot = mid + minH * 0.5f; }
            addBar(xt, top, bot, hc);
        }
        flushLayer();
        SDL_SetRenderDrawBlendMode(r, SDL_BLENDMODE_BLEND);
    } else {
        // A zero-width SDL_RenderLine hairline is 1 *texel* wide regardless of
        // ss — at ss=8 that's 1/8 of a final pixel, so even a perfectly clean,
        // isolated segment downsamples to faint gray instead of a solid line.
        // Antialiasing needs an actual width to work with: draw each segment
        // as a filled quad ~2 final pixels wide (2*ss texels) via
        // SDL_RenderGeometry: the fill gives a solid core, and the same
        // supersample-then-bilinear-downfilter pipeline used everywhere else
        // here smooths its edges for free — this is what makes a smooth sine
        // actually render as a clean, accurately-thick curve at fine zoom.
        const float halfW = lineWidthPx * ss * 0.5f;
        const SDL_FColor fc{color.r / 255.0f, color.g / 255.0f, color.b / 255.0f, color.a / 255.0f};

        float wxL = toWX(0.0f,          panX, scaleX);
        float wxR = toWX((float)winW,   panX, scaleX);
        long i0 = std::clamp((long)std::floor(wxL * sampleRate) - 1, 0L, N - 1);
        long i1 = std::clamp((long)std::ceil (wxR * sampleRate) + 1, 0L, N - 1);

        auto toTex = [&](long i, float& sx, float& sy) {
            sx = toSX((float)((double)i / sampleRate), panX, scaleX) * ss;
            sy = (centerY - ys[i] * ampScale) * ss;
        };
        if (i1 == i0) {
            float sx, sy; toTex(i0, sx, sy);
            SDL_FRect dot{sx - halfW, sy - halfW, halfW * 2.0f, halfW * 2.0f};
            SDL_SetRenderDrawColor(r, color.r, color.g, color.b, color.a);
            SDL_RenderFillRect(r, &dot);
        } else {
            static thread_local std::vector<SDL_Vertex> verts;
            verts.clear();
            verts.reserve((size_t)(i1 - i0) * 6);

            float px, py; toTex(i0, px, py);
            for (long i = i0 + 1; i <= i1; ++i) {
                float sx, sy; toTex(i, sx, sy);

                float dx = sx - px, dy = sy - py;
                float len = std::sqrt(dx * dx + dy * dy);
                float nx, ny; // unit perpendicular
                if (len > 1e-6f) { nx = -dy / len * halfW; ny = dx / len * halfW; }
                else             { nx = halfW; ny = 0.0f; }

                SDL_Vertex a{{px + nx, py + ny}, fc, {0, 0}};
                SDL_Vertex b{{px - nx, py - ny}, fc, {0, 0}};
                SDL_Vertex c{{sx - nx, sy - ny}, fc, {0, 0}};
                SDL_Vertex d{{sx + nx, sy + ny}, fc, {0, 0}};
                verts.push_back(a); verts.push_back(b); verts.push_back(c);
                verts.push_back(a); verts.push_back(c); verts.push_back(d);

                px = sx; py = sy;
            }
            SDL_RenderGeometry(r, nullptr, verts.data(), (int)verts.size(), nullptr, 0);
        }
    }
}
