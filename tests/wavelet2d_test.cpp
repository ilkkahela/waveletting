#include "wavelet2d.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <functional>
#include <numbers>
#include <vector>

using namespace wavelet2d;

namespace {

constexpr double kPi = std::numbers::pi;

// One scale of the transform of an image, with accessors per pixel.
struct Field {
    int w = 0, h = 0;
    std::vector<float> v; // h x w x 3
    double e(int x, int y) const { return v[((size_t)y * w + x) * 3]; }
    double o1(int x, int y) const { return v[((size_t)y * w + x) * 3 + 1]; }
    double o2(int x, int y) const { return v[((size_t)y * w + x) * 3 + 2]; }
    double amplitude(int x, int y) const { return std::sqrt(e(x, y) * e(x, y) + o1(x, y) * o1(x, y) + o2(x, y) * o2(x, y)); }
    double phase(int x, int y) const { return std::atan2(std::hypot(o1(x, y), o2(x, y)), e(x, y)); }
};

std::vector<float> Image(int w, int h, const std::function<double(int x, int y)>& value) {
    std::vector<float> img((size_t)w * h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) img[(size_t)y * w + x] = (float)value(x, y);
    return img;
}

Field Transform(const std::vector<float>& img, int w, int h, double wavelength) {
    MonogenicTransform t(img.data(), w, h);
    Field f{w, h, std::vector<float>((size_t)w * h * 3)};
    t.computeScale(wavelength, f.v.data());
    return f;
}

// A grating that the mirror at the image's edges continues exactly: n
// periods across the 2 x `size` mirrored image, so it is one pair of
// frequencies and the transform has no edge effects at all.
double MirrorGrating(int n, int size, int at) { return std::cos(2.0 * kPi * n * (at + 0.5) / (2.0 * size)); }
double MirrorGratingSine(int n, int size, int at) { return std::sin(2.0 * kPi * n * (at + 0.5) / (2.0 * size)); }

} // namespace

// ── Scales ──────────────────────────────────────────────────────────────────

TEST(ImageWavelengths, SpanFromTheFinestToHalfTheShorterSide) {
    for (const auto& [w, h] : std::vector<std::pair<int, int>>{{1024, 1024}, {4000, 3000}, {300, 100}, {9, 9}}) {
        const std::vector<double> l = imageWavelengths(w, h, 8);
        ASSERT_GE(l.size(), 2u);
        EXPECT_DOUBLE_EQ(l.front(), 2.0 / kMaxNyquistFraction);
        EXPECT_DOUBLE_EQ(l.back(), 0.5 * std::min(w, h));
        for (size_t i = 1; i < l.size(); ++i) {
            EXPECT_GT(l[i], l[i - 1]);
            EXPECT_LE(std::log2(l[i] / l[i - 1]), 1.0 / 8.0 + 1e-12) << "at " << i;
        }
    }
    // 65 and 77 are counts the README quotes.
    EXPECT_EQ(imageWavelengths(1024, 1024, 8).size(), 65u);
    EXPECT_EQ(imageWavelengths(4000, 3000, 8).size(), 77u);
    EXPECT_EQ(imageWavelengths(4000, 3000, 16).size(), 153u);
}

TEST(ImageWavelengths, RefusesImagesTooSmallForAnOctave) {
    EXPECT_THROW(imageWavelengths(8, 100, 8), std::invalid_argument);
    EXPECT_THROW(imageWavelengths(100, 8, 8), std::invalid_argument);
    EXPECT_THROW(imageWavelengths(100, 100, 0), std::invalid_argument);
    EXPECT_NO_THROW(imageWavelengths(9, 9, 1));
}

// ── The response ────────────────────────────────────────────────────────────

TEST(ScaleResponse, PeaksAtOneAtItsOwnWavelengthAndStopsAtTheGridsLimit) {
    EXPECT_DOUBLE_EQ(mexicanHatResponse(1.0), 1.0);
    EXPECT_LT(mexicanHatResponse(0.9), 1.0);
    EXPECT_LT(mexicanHatResponse(1.1), 1.0);
    EXPECT_NEAR(mexicanHatResponse(2.0), 4.0 * std::exp(-3.0), 1e-15);
    EXPECT_DOUBLE_EQ(scaleResponse(1.0 / 16.0, 16.0), 1.0);
    EXPECT_GT(scaleResponse(0.499, kFinestWavelength), 0.9); // the finest scale is still strong at the cut...
    EXPECT_EQ(scaleResponse(0.5, kFinestWavelength), 0.0);   // ...and nothing past it
    EXPECT_EQ(scaleResponse(0.7, kFinestWavelength), 0.0);
    EXPECT_EQ(scaleResponse(0.0, 8.0), 0.0); // no response to a constant
}

// ── Closed-form checks of the transform ─────────────────────────────────────

TEST(MonogenicTransform, AGratingReadsItsOwnContrastAtItsOwnWavelength) {
    constexpr int W = 64, H = 48;
    constexpr double C = 0.3;
    // Along x: n periods over 2W, from 32 px down to 2.13 px (f = 0.47,
    // past the 2.1 px finest scale's peak but inside the cut).
    for (const int n : {4, 16, 60}) {
        const double lambda = 2.0 * W / n;
        const Field f = Transform(Image(W, H, [&](int x, int) { return 0.5 + C * MirrorGrating(n, W, x); }), W, H, lambda);
        double worst = 0.0;
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                worst = std::max(worst, std::abs(f.e(x, y) - C * MirrorGrating(n, W, x)));
                worst = std::max(worst, std::abs(f.o1(x, y) - C * MirrorGratingSine(n, W, x)));
                worst = std::max(worst, std::abs(f.o2(x, y)));
            }
        EXPECT_LT(worst, 2e-5 * C) << "lambda " << lambda;
    }
    // Along y: o2 takes the sine.
    for (const int n : {3, 12, 45}) {
        const double lambda = 2.0 * H / n;
        const Field f = Transform(Image(W, H, [&](int, int y) { return C * MirrorGrating(n, H, y); }), W, H, lambda);
        double worst = 0.0;
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                worst = std::max(worst, std::abs(f.e(x, y) - C * MirrorGrating(n, H, y)));
                worst = std::max(worst, std::abs(f.o1(x, y)));
                worst = std::max(worst, std::abs(f.o2(x, y) - C * MirrorGratingSine(n, H, y)));
            }
        EXPECT_LT(worst, 2e-5 * C) << "lambda " << lambda;
    }
}

TEST(MonogenicTransform, AGratingOffAScalesWavelengthReadsTheResponseThere) {
    constexpr int W = 64, H = 32;
    constexpr int n = 8; // a 16 px grating
    const std::vector<float> img = Image(W, H, [&](int x, int) { return MirrorGrating(n, W, x); });
    for (const double scale : {kFinestWavelength, 5.0, 8.0, 12.0, 16.0, 24.0, 32.0}) {
        const Field f = Transform(img, W, H, scale);
        const double expected = mexicanHatResponse(scale / 16.0);
        for (const int x : {0, 7, 30, 63})
            EXPECT_NEAR(f.amplitude(x, 5), expected, 2e-5) << "scale " << scale << " x " << x;
    }
}

TEST(MonogenicTransform, TheCutIsRoundNotSquare) {
    // Standing waves along the diagonal. 48/128 cycles/px on each axis is
    // inside the grid's square, but |f| = 0.53 is past the round cut, where
    // the finest scale would otherwise respond at 98%. 42/128 is inside both.
    constexpr int N = 64;
    for (const int n : {48, 42}) {
        const std::vector<float> img =
            Image(N, N, [&](int x, int y) { return MirrorGrating(n, N, x) * MirrorGrating(n, N, y); });
        const Field f = Transform(img, N, N, kFinestWavelength);
        const double fr = std::numbers::sqrt2 * n / (2.0 * N);
        const double gain = scaleResponse(fr, kFinestWavelength);
        EXPECT_EQ(gain > 0.0, n == 42);
        double worst = 0.0;
        for (int y = 0; y < N; ++y)
            for (int x = 0; x < N; ++x)
                worst = std::max(worst, std::abs(f.e(x, y) - gain * img[(size_t)y * N + x]));
        EXPECT_LT(worst, 2e-5) << "n " << n;
    }
}

TEST(MonogenicTransform, AnObliqueGratingPointsAcrossItsStripes) {
    // Not mirror-exact, so it is checked far from the edges.
    constexpr int N = 256;
    constexpr double lambda = 8.0;
    for (const double degrees : {0.0, 30.0, 75.0, 135.0}) {
        const double a = degrees * kPi / 180.0, ux = std::cos(a), uy = std::sin(a);
        const auto phaseAt = [&](int x, int y) { return 2.0 * kPi * (ux * x + uy * y) / lambda; };
        const Field f = Transform(Image(N, N, [&](int x, int y) { return std::cos(phaseAt(x, y)); }), N, N, lambda);
        for (int y = 120; y < 136; y += 3)
            for (int x = 120; x < 136; x += 3) {
                EXPECT_NEAR(f.amplitude(x, y), 1.0, 1e-3);
                EXPECT_NEAR(f.e(x, y), std::cos(phaseAt(x, y)), 1e-3);
                // o = sin(phase) u: along the stripes' normal.
                EXPECT_NEAR(f.o1(x, y), std::sin(phaseAt(x, y)) * ux, 1e-3) << degrees;
                EXPECT_NEAR(f.o2(x, y), std::sin(phaseAt(x, y)) * uy, 1e-3) << degrees;
            }
    }
}

TEST(MonogenicTransform, ABlobReadsTheScaleNormalizedLaplacianAtItsCenter) {
    // A Gaussian blob of sigma_b and height 1 reads, at its center,
    //   e sigma^2 sigma_b^2 / (sigma^2 + sigma_b^2)^2     (e = 2.718...)
    // at the scale of sigma: Lindeberg's scale selection, largest (e/4) at
    // sigma = sigma_b.
    constexpr int N = 128;
    constexpr double sb = 4.0;
    const std::vector<float> img = Image(N, N, [&](int x, int y) {
        const double dx = x - 64, dy = y - 64;
        return std::exp(-(dx * dx + dy * dy) / (2.0 * sb * sb));
    });
    double best = 0.0, bestSigma = 0.0;
    for (const double sigma : {2.0, 3.0, 3.5, 4.0, 4.5, 6.0, 8.0}) {
        const Field f = Transform(img, N, N, sigma * kPi * std::numbers::sqrt2);
        const double expected = std::numbers::e * sigma * sigma * sb * sb / std::pow(sigma * sigma + sb * sb, 2.0);
        EXPECT_NEAR(f.e(64, 64), expected, 1e-4) << "sigma " << sigma;
        EXPECT_NEAR(f.o1(64, 64), 0.0, 1e-5);
        EXPECT_NEAR(f.o2(64, 64), 0.0, 1e-5);
        if (f.amplitude(64, 64) > best) best = f.amplitude(64, 64), bestSigma = sigma;
    }
    EXPECT_EQ(bestSigma, sb);
    EXPECT_NEAR(best, std::numbers::e / 4.0, 1e-4);
}

TEST(MonogenicTransform, AnEdgeReadsAQuarterTurnAndPointsToItsDarkSide) {
    // Dark left, bright right, the edge between columns 31 and 32. Mirrored,
    // that is a square wave odd about the edge: e is odd about it and o1
    // even, so the two columns' phases add up to exactly pi.
    constexpr int W = 64, H = 16;
    const std::vector<float> img = Image(W, H, [](int x, int) { return x < 32 ? 0.0 : 1.0; });
    for (const double lambda : {6.0, 8.0, 16.0}) {
        const Field f = Transform(img, W, H, lambda);
        for (const int y : {0, 7, 15}) {
            EXPECT_LT(f.e(31, y), 0.0); // dark side negative
            EXPECT_GT(f.e(32, y), 0.0); // bright side positive
            EXPECT_NEAR(f.phase(31, y) + f.phase(32, y), kPi, 1e-4);
            EXPECT_NEAR(f.phase(32, y), kPi / 2.0, 2.0 * kPi * 0.5 / lambda);
            EXPECT_LT(f.o1(32, y), 0.0); // toward the dark side, -x
            EXPECT_NEAR(f.o2(32, y), 0.0, 1e-5);
            EXPECT_GT(std::abs(f.o1(32, y)), std::abs(f.e(32, y)));
        }
    }
}

TEST(MonogenicTransform, RotatingTheImageRotatesTheTransform) {
    // A quarter turn maps the grid, its mirror and its frequencies onto
    // themselves, so the result is exact up to rounding, even off-square.
    constexpr int W = 40, H = 24;
    uint32_t state = 12345;
    const std::vector<float> img = Image(W, H, [&](int, int) {
        state = state * 1664525u + 1013904223u;
        return (double)(state >> 8) / (double)(1u << 24);
    });
    // Rotated: (x', y') = (H-1-y, x), so a vector (dx, dy) becomes (-dy, dx).
    const std::vector<float> rot = Image(H, W, [&](int xr, int yr) { return img[(size_t)(H - 1 - xr) * W + yr]; });
    for (const double lambda : {kFinestWavelength, 5.0, 11.0}) {
        const Field f = Transform(img, W, H, lambda), g = Transform(rot, H, W, lambda);
        double scale = 0.0, worst = 0.0;
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                const int xr = H - 1 - y, yr = x;
                scale = std::max(scale, f.amplitude(x, y));
                worst = std::max(worst, std::abs(g.e(xr, yr) - f.e(x, y)));
                worst = std::max(worst, std::abs(g.o1(xr, yr) + f.o2(x, y)));
                worst = std::max(worst, std::abs(g.o2(xr, yr) - f.o1(x, y)));
            }
        EXPECT_LT(worst, 1e-5 * scale) << "lambda " << lambda;
    }
}

TEST(MonogenicTransform, AConstantImageReadsZero) {
    const Field f = Transform(Image(33, 20, [](int, int) { return 0.73; }), 33, 20, 7.0);
    for (const float v : f.v) EXPECT_NEAR(v, 0.0f, 1e-6f);
}

TEST(MonogenicTransform, RefusesValuesThatArentNumbers) {
    std::vector<float> img(100, 0.5f);
    img[57] = std::nanf("");
    EXPECT_THROW(MonogenicTransform(img.data(), 10, 10), std::invalid_argument);
    img[57] = INFINITY;
    EXPECT_THROW(MonogenicTransform(img.data(), 10, 10), std::invalid_argument);
}

// ── Reach and energy ────────────────────────────────────────────────────────

TEST(ImageReachPixels, MatchesWhereAPointsAmplitudeFallsBelowTheLevel) {
    constexpr int N = 512, c = 256;
    const std::vector<float> img = Image(N, N, [](int x, int y) { return x == c && y == c ? 1.0 : 0.0; });
    for (const double lambda : {kFinestWavelength, 3.0, 8.0, 32.0}) {
        const std::optional<double> reach = imageReachPixels(lambda, 0.01);
        ASSERT_TRUE(reach) << lambda;
        const Field f = Transform(img, N, N, lambda);
        const double peak = f.amplitude(c, c);
        int last = 0; // the last offset along +x still at 1% or more
        for (int d = 0; c + d < N; ++d)
            if (f.amplitude(c + d, c) >= 0.01 * peak) last = d;
        EXPECT_GE(*reach, last - 0.05) << "lambda " << lambda;
        EXPECT_LE(*reach, last + 1.05) << "lambda " << lambda;
        // Isotropic: along y and the diagonal too.
        int lastY = 0;
        for (int d = 0; c + d < N; ++d)
            if (f.amplitude(c, c + d) >= 0.01 * peak) lastY = d;
        EXPECT_EQ(lastY, last);
    }
}

TEST(ImageReachPixels, GrowsWithTheScaleOnceNothingIsCut) {
    const double r32 = *imageReachPixels(32.0, 0.01), r64 = *imageReachPixels(64.0, 0.01);
    EXPECT_NEAR(r64 / 64.0, r32 / 32.0, 0.005 * r32 / 32.0);
    // A cut scale rings, and reaches further for its size.
    EXPECT_GT(*imageReachPixels(kFinestWavelength, 0.01) / kFinestWavelength, r32 / 32.0);
    EXPECT_FALSE(imageReachPixels(8.0, 0.0));
    EXPECT_FALSE(imageReachPixels(8.0, 1.0));
}

TEST(EnergyFactor, GivesAPointUnitEnergy) {
    // A point's e is the wavelet itself; summed squared over the pixels it
    // is the squared L2 norm, exactly, since the response fits in the grid.
    constexpr int N = 512, c = 256;
    const std::vector<float> img = Image(N, N, [](int x, int y) { return x == c && y == c ? 1.0 : 0.0; });
    for (const double lambda : {kFinestWavelength, 4.0, 16.0}) {
        const Field f = Transform(img, N, N, lambda);
        double sum = 0.0;
        for (int y = 0; y < N; ++y)
            for (int x = 0; x < N; ++x) sum += f.e(x, y) * f.e(x, y);
        const double k = energyFactor(lambda);
        EXPECT_NEAR(sum * k * k, 1.0, 3e-3) << "lambda " << lambda;
    }
    // Uncut, the closed form's limit.
    EXPECT_NEAR(energyFactor(64.0), 2.0 * 64.0 / (std::numbers::e * std::sqrt(kPi)), 1e-9);
}
