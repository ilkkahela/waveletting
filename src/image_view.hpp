#pragma once

// The image viewer's arithmetic, apart from SDL so it is testable headless:
// the compact form the viewer keeps a scale in, max pooling, pan and zoom,
// the panel layout, the three color modes, the scale profile's axis and the
// cone of influence. image_viewer.hpp draws with it; image_scale_builder.hpp
// fills the scales.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <numbers>
#include <string>
#include <vector>

#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/parallel_for.h>

#include "heat_color.hpp"

namespace imgview {

// ─── One point of one scale ──────────────────────────────────────────────────

// How the viewer keeps a point: 8 bytes rather than the dump's 12, since
// amplitude, phase and orientation determine e, o1 and o2. Phase (0..pi) and
// orientation (-pi..pi) are quantized to 16 bits, steps of 5e-5 and 1e-4
// radians: far finer than any color or readout shows.
struct ScalePoint {
    float amplitude = 0.0f;
    uint16_t phase = 0;       // 0..65535 for 0..pi
    uint16_t orientation = 0; // 0..65535 for -pi..pi, wrapping
};
static_assert(sizeof(ScalePoint) == 8);

inline ScalePoint encodePoint(float e, float o1, float o2) {
    constexpr double pi = std::numbers::pi;
    const double odd = std::hypot((double)o1, (double)o2);
    ScalePoint p;
    p.amplitude = (float)std::hypot((double)e, odd);
    p.phase = (uint16_t)std::lround(std::atan2(odd, (double)e) / pi * 65535.0);
    p.orientation = (uint16_t)(std::lround((std::atan2((double)o2, (double)o1) + pi) / (2 * pi) * 65536.0) & 0xFFFF);
    return p;
}

// 0 on a bright line or blob, pi/2 on an edge, pi on a dark line or blob.
inline double phaseOf(ScalePoint p) { return p.phase * (std::numbers::pi / 65535.0); }

// Radians from +x toward +y (clockwise on screen), across the feature; on an
// edge, from the bright side toward the dark side.
inline double orientationOf(ScalePoint p) {
    return p.orientation * (2 * std::numbers::pi / 65536.0) - std::numbers::pi;
}

inline void decodePoint(ScalePoint p, double& e, double& o1, double& o2) {
    const double ph = phaseOf(p), th = orientationOf(p);
    e = p.amplitude * std::cos(ph);
    const double odd = p.amplitude * std::sin(ph);
    o1 = odd * std::cos(th);
    o2 = odd * std::sin(th);
}

// What a phase means, for the readout.
inline const char* phaseKind(double phase) {
    constexpr double pi = std::numbers::pi;
    return phase < pi / 4 ? "bright line or blob" : phase > 3 * pi / 4 ? "dark line or blob" : "edge";
}

// ─── Max pooling ─────────────────────────────────────────────────────────────

inline int pooledSize(int n, int factor) { return (n + factor - 1) / factor; }

// The loudest pixel of the block [x0, x1) x [y0, y1) of `full` (rows of w
// pixels, e, o1, o2 interleaved): a pointer to its three values.
inline const float* loudestInBlock(const float* full, int w, int x0, int x1, int y0, int y1) {
    float best = -1.0f;
    const float* bp = full + ((size_t)y0 * w + x0) * 3;
    for (int y = y0; y < y1; ++y) {
        const float* p = full + ((size_t)y * w + x0) * 3;
        for (int x = x0; x < x1; ++x, p += 3) {
            const float a2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
            if (a2 > best) {
                best = a2;
                bp = p;
            }
        }
    }
    return bp;
}

// Every factor x factor block of `full` (h rows of w pixels, e, o1, o2
// interleaved, as MonogenicTransform::computeScale writes them) becomes its
// loudest point, the way the 1D scalogram's columns keep their loudest
// moment: a thin line stays visible however far out the view is. Blocks at
// the right and bottom edges may be partial. `out` holds pooledSize(w) x
// pooledSize(h) points. Returns the largest amplitude, which pooling keeps.
inline float poolScale(const float* full, int w, int h, int factor, ScalePoint* out) {
    const int pw = pooledSize(w, factor), ph = pooledSize(h, factor);
    std::vector<float> rowPeak((size_t)ph, 0.0f);
    tbb::parallel_for(tbb::blocked_range<int>(0, ph), [&](const tbb::blocked_range<int>& r) {
        for (int oy = r.begin(); oy < r.end(); ++oy) {
            const int y0 = oy * factor, y1 = std::min(h, y0 + factor);
            float peak = 0.0f;
            for (int ox = 0; ox < pw; ++ox) {
                const int x0 = ox * factor, x1 = std::min(w, x0 + factor);
                const float* bp = loudestInBlock(full, w, x0, x1, y0, y1);
                const ScalePoint sp = encodePoint(bp[0], bp[1], bp[2]);
                out[(size_t)oy * pw + ox] = sp;
                peak = std::max(peak, sp.amplitude);
            }
            rowPeak[(size_t)oy] = peak;
        }
    });
    return rowPeak.empty() ? 0.0f : *std::max_element(rowPeak.begin(), rowPeak.end());
}

// The overview keeps every scale, pooled so that one point is about one
// screen pixel when the whole image fits the slice panel (the nearest whole
// factor, as detailPoolFactor picks at that zoom), and coarser still if the
// whole stack would pass `budgetBytes`.
inline int overviewPoolFactor(int w, int h, int panelW, int panelH, size_t scales, double budgetBytes) {
    const double fit = std::max((double)w / std::max(panelW, 1), (double)h / std::max(panelH, 1));
    int f = std::max(1, (int)std::lround(fit));
    while (f < std::max(w, h) &&
           (double)pooledSize(w, f) * pooledSize(h, f) * (double)scales * sizeof(ScalePoint) > budgetBytes)
        ++f;
    return f;
}

// ─── Pan and zoom ────────────────────────────────────────────────────────────

struct Rect {
    float x = 0, y = 0, w = 0, h = 0;
    bool contains(float px, float py) const { return w > 0 && h > 0 && px >= x && px < x + w && py >= y && py < y + h; }
};

// Image coordinates are in pixels: pixel (i, j) covers [i, i+1) x [j, j+1).
// A view is the image point at a panel's center and the zoom, in screen
// pixels per image pixel.
struct View {
    double cx = 0, cy = 0, zoom = 1;
};

// The whole image in the panel. Magnified, the zoom is a whole number, so
// every image pixel is the same number of screen pixels.
inline double fitZoom(int w, int h, Rect panel) {
    const double z = std::min(panel.w / (double)w, panel.h / (double)h);
    return z >= 1.0 ? std::floor(z) : z;
}
inline View fitView(int w, int h, Rect panel) { return {w / 2.0, h / 2.0, fitZoom(w, h, panel)}; }

inline double toScreenX(const View& v, Rect p, double ix) { return p.x + p.w / 2.0 + (ix - v.cx) * v.zoom; }
inline double toScreenY(const View& v, Rect p, double iy) { return p.y + p.h / 2.0 + (iy - v.cy) * v.zoom; }
inline double toImageX(const View& v, Rect p, double sx) { return v.cx + (sx - p.x - p.w / 2.0) / v.zoom; }
inline double toImageY(const View& v, Rect p, double sy) { return v.cy + (sy - p.y - p.h / 2.0) / v.zoom; }

// Zooms by `factor` about the screen point (sx, sy), which keeps showing the
// same image point.
inline void zoomAbout(View& v, Rect p, double sx, double sy, double factor, double minZoom, double maxZoom) {
    const double ix = toImageX(v, p, sx), iy = toImageY(v, p, sy);
    v.zoom = std::clamp(v.zoom * factor, minZoom, maxZoom);
    v.cx = ix - (sx - p.x - p.w / 2.0) / v.zoom;
    v.cy = iy - (sy - p.y - p.h / 2.0) / v.zoom;
}

// Drags the image by a screen distance: the point under the cursor follows it.
inline void panBy(View& v, double dxScreen, double dyScreen) {
    v.cx -= dxScreen / v.zoom;
    v.cy -= dyScreen / v.zoom;
}

// The center stays on the image, so it can't be dragged out of sight.
inline void clampCenter(View& v, int w, int h) {
    v.cx = std::clamp(v.cx, 0.0, (double)w);
    v.cy = std::clamp(v.cy, 0.0, (double)h);
}

// The view that shows, in `other`, the region `main` shows in `mainPanel`:
// the same center, the zoom scaled by the panels' sizes.
inline View sameRegion(const View& main, Rect mainPanel, Rect other) {
    View v = main;
    if (mainPanel.w > 0 && mainPanel.h > 0) v.zoom = main.zoom * std::min(other.w / mainPanel.w, other.h / mainPanel.h);
    return v;
}

// How many image pixels a texel pools at this zoom: the nearest whole number
// to one screen pixel's worth, never less than one. A texel then covers
// between 2/3 and 3/2 of a screen pixel: the renderer neither blurs much
// detail away nor shows big blocks.
inline int detailPoolFactor(double zoom) { return std::max(1, (int)std::lround(1.0 / zoom)); }

// ─── Layout ──────────────────────────────────────────────────────────────────

// Text is SDL's 8 px debug font at twice its size; a label line is that plus
// a gap.
inline constexpr float kCharWidth = 16.0f;
inline constexpr float kLabelHeight = 24.0f;
inline constexpr float kReadoutLineHeight = 20.0f;
inline constexpr int kReadoutLines = 6;

// The slice on the right, the main view. On the left, the image, the scale
// profile and the readout. sliceOnly (Tab) gives the slice the whole window.
// Each panel has a label line above it.
struct Layout {
    Rect slice, image, profile, readout;
};

inline Layout imageLayout(float width, float height, bool sliceOnly) {
    Layout l;
    if (sliceOnly) {
        l.slice = {0, kLabelHeight, width, std::max(0.0f, height - kLabelHeight)};
        return l;
    }
    constexpr float gap = 8.0f;
    const float leftW = std::round(width * 0.36f);
    const float readoutH = kReadoutLines * kReadoutLineHeight + 8.0f;
    const float profileH = std::clamp(height * 0.24f, 120.0f, 320.0f);
    l.readout = {0, height - readoutH, leftW, readoutH};
    l.profile = {0, l.readout.y - profileH, leftW, profileH};
    l.image = {0, kLabelHeight, leftW, std::max(0.0f, l.profile.y - kLabelHeight - gap - kLabelHeight)};
    l.slice = {leftW + gap, kLabelHeight, std::max(0.0f, width - leftW - gap), std::max(0.0f, height - kLabelHeight)};
    return l;
}

// The longest amplitude label (amplitudeLabel) the profile has room for.
inline constexpr int kAmplitudeLabelChars = 6;

// The profile's plot area inside its panel: room below for the wavelength
// labels, and on the left for the amplitude's. The left margin is fixed, so
// the wavelength axis stays put while the amplitude's labels change.
inline Rect profilePlot(Rect panel) {
    constexpr float left = kAmplitudeLabelChars * kCharWidth + 12.0f, right = 10.0f;
    return {panel.x + left, panel.y + 8, std::max(0.0f, panel.w - left - right), std::max(0.0f, panel.h - 8 - 24)};
}

// ─── Colors ──────────────────────────────────────────────────────────────────

enum class ColorMode { Phase, Orientation, Even };

inline ColorMode nextColorMode(ColorMode m) {
    return m == ColorMode::Phase ? ColorMode::Orientation : m == ColorMode::Orientation ? ColorMode::Even : ColorMode::Phase;
}

inline const char* colorModeName(ColorMode m) {
    return m == ColorMode::Phase ? "phase" : m == ColorMode::Orientation ? "orientation" : "signed e";
}

// The 1D scalogram's gamma keys: level 5 is v^3, and each level away from it
// multiplies the exponent by 1.6 (1 = peaks only, 9 lights up the darkest
// parts).
inline float gammaExponent(int level) { return 3.0f * std::pow(1.6f, (float)(5 - level)); }

// A point's color. Brightness is its amplitude (|e| for signed e) relative
// to the scale's peak, gamma-shaped. Hue:
//   phase        red on a bright line or blob (0), green on an edge (pi/2),
//                blue on a dark line or blob (pi)
//   orientation  the whole wheel: red pointing right, then yellow-green
//                down, cyan left, violet up
//   signed e     red where e > 0, blue where e < 0
// heat_color.hpp's heatColor does the shading, as for the 1D scalogram; its
// phase argument is a hue on its wheel (hue = (arg + pi) / 2 pi).
inline RGB8 pointColor(ColorMode mode, ScalePoint p, float invPeak, float gammaExp) {
    constexpr double pi = std::numbers::pi;
    double hue = 0.0, mag = p.amplitude;
    switch (mode) {
    case ColorMode::Phase: hue = phaseOf(p) / pi * (2.0 / 3.0); break;
    case ColorMode::Orientation: hue = orientationOf(p) / (2 * pi); break;
    case ColorMode::Even: {
        const double e = p.amplitude * std::cos(phaseOf(p));
        mag = std::fabs(e);
        hue = e >= 0 ? 0.0 : 2.0 / 3.0;
        break;
    }
    }
    const float v = std::pow(std::clamp((float)mag * invPeak, 0.0f, 1.0f), gammaExp);
    return heatColor(v, (float)(hue * 2 * pi - pi));
}

// SDL_PIXELFORMAT_RGBA8888, as wav_main.cpp's textures.
inline uint32_t packRgba8888(RGB8 c) {
    return ((uint32_t)c.r << 24) | ((uint32_t)c.g << 16) | ((uint32_t)c.b << 8) | 0xFFu;
}

// Colors pooled points into `pixels`, pw x ph, in parallel rows.
inline void colorPoints(const ScalePoint* points, int pw, int ph, ColorMode mode, float peak, int gammaLevel,
                        uint32_t* pixels) {
    const float invPeak = peak > 0 ? 1.0f / peak : 0.0f, g = gammaExponent(gammaLevel);
    tbb::parallel_for(tbb::blocked_range<int>(0, ph), [&](const tbb::blocked_range<int>& r) {
        for (int y = r.begin(); y < r.end(); ++y)
            for (int x = 0; x < pw; ++x) {
                const size_t i = (size_t)y * pw + x;
                pixels[i] = packRgba8888(pointColor(mode, points[i], invPeak, g));
            }
    });
}

// poolScale and colorPoints in one pass, for a full-resolution scale shown
// zoomed in: no pooled copy is kept.
inline void poolAndColor(const float* full, int w, int h, int factor, ColorMode mode, float peak, int gammaLevel,
                         uint32_t* pixels) {
    const int pw = pooledSize(w, factor), ph = pooledSize(h, factor);
    const float invPeak = peak > 0 ? 1.0f / peak : 0.0f, g = gammaExponent(gammaLevel);
    tbb::parallel_for(tbb::blocked_range<int>(0, ph), [&](const tbb::blocked_range<int>& r) {
        for (int oy = r.begin(); oy < r.end(); ++oy) {
            const int y0 = oy * factor, y1 = std::min(h, y0 + factor);
            for (int ox = 0; ox < pw; ++ox) {
                const int x0 = ox * factor, x1 = std::min(w, x0 + factor);
                const float* bp = loudestInBlock(full, w, x0, x1, y0, y1);
                pixels[(size_t)oy * pw + ox] =
                    packRgba8888(pointColor(mode, encodePoint(bp[0], bp[1], bp[2]), invPeak, g));
            }
        }
    });
}

// ─── Scale axis and navigation ───────────────────────────────────────────────

// The profile's x axis: scale index, finest at the left. The scales are
// evenly spaced in log wavelength, so this is a log wavelength axis.
inline double profileX(double scale, int scales, Rect plot) {
    return plot.x + (scales > 1 ? scale / (scales - 1) : 0.5) * plot.w;
}
inline int scaleAtProfileX(double x, int scales, Rect plot) {
    if (scales <= 1 || plot.w <= 0) return 0;
    return std::clamp((int)std::lround((x - plot.x) / plot.w * (scales - 1)), 0, scales - 1);
}

// The profile's y axis: linear amplitude from 0 at the bottom. It follows the
// hovered pixel: the curve's own peak, `top`, is always at this fraction of
// the plot's height.
inline constexpr double kProfilePeakHeight = 0.92;
inline float profileY(double amplitude, double top, Rect plot) {
    return plot.y + plot.h - (float)((top > 0 ? amplitude / top : 0.0) * kProfilePeakHeight) * plot.h;
}

// The spacing of that axis's ticks: the smallest 1, 2 or 5 x 10^k that keeps
// them at least `minGap` screen pixels apart. 0 if there is nothing to label.
inline double amplitudeTickStep(double top, Rect plot, double minGap) {
    if (!(top > 0) || !(plot.h > 0)) return 0.0;
    const double least = top / kProfilePeakHeight * minGap / plot.h;
    const double decade = std::pow(10.0, std::floor(std::log10(least)));
    for (double m : {1.0, 2.0, 5.0})
        if (m * decade >= least) return m * decade;
    return 10.0 * decade;
}

// Tick number i's label, at most kAmplitudeLabelChars long down to steps of
// 1e-9. Steps under 0.0001 are written as powers of ten throughout, so one
// axis doesn't mix the two.
inline std::string amplitudeLabel(int i, double step) {
    const double a = i * step;
    if (i == 0 || step > 0.99e-4) return std::format("{:g}", a);
    const int k = (int)std::floor(std::log10(a) + 1e-9);
    return std::format("{:.3g}e{}", a / std::pow(10.0, k), k);
}

// Where a wavelength falls between the scales, as a fractional index.
inline double scaleIndexOf(double wavelength, const std::vector<double>& wavelengths) {
    if (wavelengths.size() < 2) return 0.0;
    const double a = std::log(wavelengths.front()), b = std::log(wavelengths.back());
    return (std::log(wavelength) - a) / (b - a) * (double)(wavelengths.size() - 1);
}

inline int stepScale(int scale, int delta, int scales) { return std::clamp(scale + delta, 0, std::max(0, scales - 1)); }

// The window opens at the middle of the range in log wavelength.
inline int middleScale(int scales) { return std::max(0, scales - 1) / 2; }

// ─── Cone of influence ───────────────────────────────────────────────────────

// From pixel (x, y)'s center to the nearest edge of a w x h image.
inline double edgeDistance(int x, int y, int w, int h) {
    return std::min({x + 0.5, w - x - 0.5, y + 0.5, h - y - 0.5});
}

// Whether a scale's value at (x, y) is partly made of the mirror at the
// edges (README, "Images").
inline bool insideCone(int x, int y, int w, int h, double coiPx) { return edgeDistance(x, y, w, h) < coiPx; }

} // namespace imgview
