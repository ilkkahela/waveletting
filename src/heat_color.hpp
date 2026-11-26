#pragma once

// The (magnitude, carrier-relative phase residual) -> color mapping shared
// by the CWT scalogram (heatmap) and the CONVOLUTION BAND panel -- pulled
// out into its own header so the colorway is a single, independently
// testable, swappable function rather than logic embedded in wav_main.cpp's
// render loop. To use a different colorway, write your own function with
// heatColor's signature and call that instead at the two call sites in
// wav_main.cpp (its texture-upload code, not this file, decides how the
// result gets packed into a pixel format) -- nothing else needs to change.

#include <algorithm>
#include <cmath>

inline constexpr double kHeatColorPi = 3.14159265358979323846;

// Plain 8-bit RGB, alpha-less and format-agnostic -- the caller packs this
// into whatever pixel layout its texture actually wants (see wav_main.cpp's
// two call sites, which both pack RGBA8888).
struct RGB8 {
    unsigned char r, g, b;
};

// Standard HSV -> RGB (h wrapped into [0,1); s, v in [0,1]), each output
// channel in [0,1].
inline void hsvToRgbF(float h, float s, float v, float& r, float& g, float& b) {
    h -= std::floor(h);
    float h6 = h * 6.0f;
    int   i  = (int)h6 % 6;
    float f  = h6 - std::floor(h6);
    float p  = v * (1.0f - s);
    float q  = v * (1.0f - s * f);
    float t  = v * (1.0f - s * (1.0f - f));
    switch (i) {
    case 0:  r = v; g = t; b = p; break;
    case 1:  r = q; g = v; b = p; break;
    case 2:  r = p; g = v; b = t; break;
    case 3:  r = p; g = q; b = v; break;
    case 4:  r = t; g = p; b = v; break;
    default: r = v; g = p; b = q; break; // case 5
    }
}

// Fraction of full brightness retained at mag01==0 -- a small but nonzero
// floor keeps a genuine, if faint, hue visible right down near silence
// rather than crushing it to indistinct black.
inline constexpr float kHeatValueFloor = 0.06f;

// Gamma applied to the value ramp's own [0,1) input (mag01*2, below the
// midpoint) before it's lerped between kHeatValueFloor and full brightness
// -- >1 holds the lower/mid part of that range darker for longer, only
// climbing toward full brightness near the midpoint itself, so quiet-to-
// moderate regions read as genuinely dark rather than already-bright well
// before a real peak. Applied on top of, not instead of, the caller's own
// v*v*v darkening gamma (see heatColor's own comment) -- that one shapes
// how *raw* magnitude maps to mag01 in the first place; this one further
// shapes how the bottom half of mag01 itself maps to brightness. The two
// *multiply* (an effective mag01^(3*kHeatValueGamma) overall once the
// caller's own cubing is folded in), which is easy to lose track of when
// tuning just this one in isolation -- kept at 1.0 (a no-op on top of the
// caller's v*v*v) after a higher value here, stacked on that cubing,
// crushed real-but-faint resonance to near-black in the settled picture;
// raise it again only with the caller's own gamma in mind, not this
// number alone.
inline constexpr float kHeatValueGamma = 1.0f;

// Saturation retained at mag01==1.0 (true peak) -- low enough that the very
// loudest ridges read as genuinely hot/white, not just a paler version of
// their own hue, but still above a true 0 so that white stays a legible
// tint rather than an identical, information-free ceiling every strong
// signal slams into alike. Mixing real white in at the top is deliberate,
// not just a side effect of the ramp: letting the "perfect" match clip
// toward white the way a peak-limited signal does gives the rest of the
// range -- everything that *isn't* the ridge -- more perceptual room to
// show its own dynamic range, the same reason a photo with a blown-out
// highlight can still read as more dynamic than one where nothing ever
// reaches true white.
inline constexpr float kHeatPeakSaturationFloor = 0.25f;

// Saturation retained at mag01==0 (true silence) in the settled (non-vivid)
// picture -- kept above 0 for the same "don't let a hard floor make two
// genuinely different regions read identically" reason kHeatPeakSaturationFloor
// exists at the other end: desaturating all the way to a true 0 made every
// quiet stretch collapse to the same flat gray/black regardless of its own
// hue, so real-but-faint resonance (the whole point of a CWT scalogram is
// showing exactly this) visually vanished into a uniform floor the instant
// the build settled -- a jarring loss right after the in-progress (`vivid`)
// picture had been showing it in full color. Some phase noise in the very
// darkest, most uncertain regions (see the vivid-mode comment below) is the
// accepted tradeoff for keeping that resonance visible here too. Set high
// enough to actually show what's hiding in the shadows, not just gesture at
// it -- this is meant to be a real look into the quiet regions, not a token
// hint that something's there.
inline constexpr float kHeatDarkSaturationFloor = 0.55f;

// A full HSV "rainbow" hue wheel driven directly by phase -- hue =
// (phaseResidual + pi) / (2*pi) -- the same phase-to-hue convention
// matplotlib's hsv_to_rgb (and so any pywt-based reference tool/script)
// uses. Matched deliberately: anyone comparing against (or migrating a
// workflow from) a pywt/matplotlib CWT scalogram already reads phase as a
// rainbow, and there's no reason to invent a different convention here.
// Phase residual is carrier-relative (see wavelet.hpp's computeHeatmapRow),
// so a genuine, phase-locked match sits at a *stable* hue instead of
// cycling through the rainbow -- a mismatch is what makes the hue visibly
// drift/cycle.
//
// Magnitude drives saturation AND value, not one linear RGB blend factor --
// two independent channels sweeping the amplitude range buys more
// discriminable steps than a single blend ever could. Below the midpoint,
// *both* ramp from a floor up to full: value from kHeatValueFloor (never
// fully black, so a faint hue stays visible), optionally gamma-shaped
// (kHeatValueGamma, currently a no-op at 1.0 -- see its own comment on why)
// to stay dark longer rather than brightening linearly, and saturation from
// kHeatDarkSaturationFloor rather than a true 0 -- so genuine silence still
// reads as a faint tint of its own hue, not flat gray/black. (An analytic
// signal's phase is mathematically undefined right at zero amplitude --
// atan2 of two near-zero components -- so tiny numerical noise sends
// `phaseResidual` spinning through its whole range there; a nonzero floor
// means that noise shows up as a bit of visible color in the darkest
// regions rather than fading out entirely, a deliberately accepted
// tradeoff -- see kHeatDarkSaturationFloor's own comment.) Above the
// midpoint, value stays maxed and saturation instead ramps down to
// kHeatPeakSaturationFloor, so a genuine peak fades toward an (almost)
// unambiguous hot white rather than just a brighter shade of its own hue --
// the same two-tier "quiet stays dark(ish), peaks go white(ish)" shape
// spent across S and V instead of one RGB lerp. `mag01` is expected
// already normalized to [0,1] and darkening-gamma'd by the caller (v*v*v,
// so quiet stretches read dark rather than a bright wash -- see each call
// site's own comment); `phaseResidual` is in radians.
//
// `vivid` (default off) additionally pins saturation to full (rather than
// ramping up from kHeatDarkSaturationFloor) and skips the below-midpoint
// darkening gamma entirely -- meant for a scalogram that's still being
// built row by row, where showing every landed pixel as colorfully as
// possible (so the image visibly *forms*, band by band) is worth even more
// than in the settled picture; see each call site for how it decides which
// mode it's in. Genuinely uncomputed pixels (mag01 exactly 0, e.g. a scale
// row that hasn't landed yet) still read as dark either way -- kHeatValueFloor
// alone already pins those near-black regardless of how saturated they are,
// so this doesn't blur "not computed yet" into "computed and quiet".
inline RGB8 heatColor(float mag01, float phaseResidual, bool vivid = false) {
    float hue = (float)((phaseResidual + kHeatColorPi) / (2.0 * kHeatColorPi));
    float s, v;
    if (mag01 < 0.5f) {
        float t = mag01 * 2.0f;
        v = kHeatValueFloor + (1.0f - kHeatValueFloor) * (vivid ? t : std::pow(t, kHeatValueGamma));
        s = vivid ? 1.0f : kHeatDarkSaturationFloor + (1.0f - kHeatDarkSaturationFloor) * t;
    } else {
        v = 1.0f;
        s = 1.0f - (mag01 - 0.5f) * 2.0f * (1.0f - kHeatPeakSaturationFloor);
    }
    float r, g, b;
    hsvToRgbF(hue, s, v, r, g, b);
    return RGB8{
        (unsigned char)std::clamp(r * 255.0f, 0.0f, 255.0f),
        (unsigned char)std::clamp(g * 255.0f, 0.0f, 255.0f),
        (unsigned char)std::clamp(b * 255.0f, 0.0f, 255.0f),
    };
}
