// The image window's arithmetic (image_view.hpp) and its background builder
// (image_scale_builder.hpp), headless.

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <numbers>
#include <random>
#include <thread>
#include <vector>

#include "image_scale_builder.hpp"
#include "image_view.hpp"
#include "wavelet2d.hpp"

using namespace imgview;

namespace {

constexpr double kPiD = std::numbers::pi;

// e, o1, o2 interleaved, w x h, from a function of the pixel.
template <class F>
std::vector<float> field(int w, int h, F f) {
    std::vector<float> v((size_t)w * h * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float* p = &v[((size_t)y * w + x) * 3];
            f(x, y, p[0], p[1], p[2]);
        }
    return v;
}

// A smooth random image.
std::vector<float> randomImage(int w, int h, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    std::vector<float> img((size_t)w * h);
    for (float& v : img) v = u(rng);
    return img;
}

template <class Pred>
bool waitFor(Pred done, double seconds = 20.0) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    while (!done()) {
        if (std::chrono::steady_clock::now() > end) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return true;
}

} // namespace

// ─── ScalePoint ──────────────────────────────────────────────────────────────

TEST(ScalePoint, KeepsEveryPartToFarBetterThanAColorShows) {
    std::mt19937 rng(7);
    std::normal_distribution<float> n(0.0f, 1.0f);
    for (int i = 0; i < 2000; ++i) {
        const float e = n(rng), o1 = n(rng), o2 = n(rng);
        double de, d1, d2;
        decodePoint(encodePoint(e, o1, o2), de, d1, d2);
        const double amp = std::sqrt(e * e + o1 * o1 + o2 * o2);
        EXPECT_NEAR(de, e, 2e-4 * amp);
        EXPECT_NEAR(d1, o1, 2e-4 * amp);
        EXPECT_NEAR(d2, o2, 2e-4 * amp);
    }
}

TEST(ScalePoint, FollowsTheDumpsConventions) {
    EXPECT_NEAR(phaseOf(encodePoint(1, 0, 0)), 0.0, 1e-9);           // bright line or blob
    EXPECT_NEAR(phaseOf(encodePoint(-1, 0, 0)), kPiD, 1e-9);         // dark
    EXPECT_NEAR(phaseOf(encodePoint(0, 1, 0)), kPiD / 2, 1e-4);      // edge
    EXPECT_NEAR(orientationOf(encodePoint(0, 1, 0)), 0.0, 1e-4);     // +x
    EXPECT_NEAR(orientationOf(encodePoint(0, 0, 1)), kPiD / 2, 1e-4); // +y, down
    EXPECT_NEAR(std::fabs(orientationOf(encodePoint(0, -1, 0))), kPiD, 1e-4);
    EXPECT_STREQ(phaseKind(0.1), "bright line or blob");
    EXPECT_STREQ(phaseKind(kPiD / 2), "edge");
    EXPECT_STREQ(phaseKind(3.0), "dark line or blob");
}

// ─── Pooling ─────────────────────────────────────────────────────────────────

TEST(PoolScale, KeepsTheLoudestPointOfEveryBlockAndThePeak) {
    const int w = 7, h = 5; // blocks of 3: partial at the right and bottom
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> full = field(w, h, [&](int, int, float& e, float& o1, float& o2) {
        e = u(rng);
        o1 = u(rng);
        o2 = u(rng);
    });
    std::vector<ScalePoint> out((size_t)pooledSize(w, 3) * pooledSize(h, 3));
    const float peak = poolScale(full.data(), w, h, 3, out.data());
    ASSERT_EQ(pooledSize(w, 3), 3);
    ASSERT_EQ(pooledSize(h, 3), 2);
    float wholePeak = 0;
    for (int by = 0; by < 2; ++by)
        for (int bx = 0; bx < 3; ++bx) {
            float best = 0;
            for (int y = by * 3; y < std::min(h, by * 3 + 3); ++y)
                for (int x = bx * 3; x < std::min(w, bx * 3 + 3); ++x) {
                    const float* p = &full[((size_t)y * w + x) * 3];
                    best = std::max(best, std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]));
                }
            EXPECT_NEAR(out[(size_t)by * 3 + bx].amplitude, best, 1e-6f);
            wholePeak = std::max(wholePeak, best);
        }
    EXPECT_NEAR(peak, wholePeak, 1e-6f);
}

TEST(PoolScale, AThinLineSurvivesPooling) {
    // A one-pixel line in a quiet field reads at full strength in every
    // pooled block it crosses, as the 1D scalogram's columns keep a click.
    const int w = 64, h = 64;
    std::vector<float> full = field(w, h, [](int x, int, float& e, float& o1, float& o2) {
        e = x == 37 ? 1.0f : 0.01f;
        o1 = o2 = 0;
    });
    std::vector<ScalePoint> out((size_t)pooledSize(w, 8) * pooledSize(h, 8));
    poolScale(full.data(), w, h, 8, out.data());
    for (int by = 0; by < 8; ++by) EXPECT_NEAR(out[(size_t)by * 8 + 37 / 8].amplitude, 1.0f, 1e-6f);
}

TEST(PoolAndColor, MatchesPoolingThenColoring) {
    const int w = 50, h = 31, f = 4;
    std::mt19937 rng(11);
    std::normal_distribution<float> n(0.0f, 1.0f);
    std::vector<float> full = field(w, h, [&](int, int, float& e, float& o1, float& o2) {
        e = n(rng);
        o1 = n(rng);
        o2 = n(rng);
    });
    const int pw = pooledSize(w, f), ph = pooledSize(h, f);
    std::vector<ScalePoint> pooled((size_t)pw * ph);
    const float peak = poolScale(full.data(), w, h, f, pooled.data());
    for (ColorMode mode : {ColorMode::Phase, ColorMode::Orientation, ColorMode::Even}) {
        std::vector<uint32_t> a((size_t)pw * ph), b((size_t)pw * ph);
        colorPoints(pooled.data(), pw, ph, mode, peak, 6, a.data());
        poolAndColor(full.data(), w, h, f, mode, peak, 6, b.data());
        EXPECT_EQ(a, b) << colorModeName(mode);
    }
}

TEST(OverviewPoolFactor, FitsThePanelAndTheBudget) {
    EXPECT_EQ(overviewPoolFactor(256, 256, 1200, 1000, 49, 1e12), 1);
    EXPECT_EQ(overviewPoolFactor(4000, 3000, 1240, 1056, 77, 1e12), 3);
    EXPECT_EQ(overviewPoolFactor(1800, 1500, 1240, 1056, 70, 1e12), 1);
    EXPECT_EQ(overviewPoolFactor(2480, 1000, 1240, 1056, 70, 1e12), 2);
    // A budget the fit would break pools coarser, until it holds.
    const int f = overviewPoolFactor(4000, 3000, 1240, 1056, 77, 100e6);
    EXPECT_GT(f, 3);
    EXPECT_LE((double)pooledSize(4000, f) * pooledSize(3000, f) * 77 * sizeof(ScalePoint), 100e6);
    EXPECT_GT((double)pooledSize(4000, f - 1) * pooledSize(3000, f - 1) * 77 * sizeof(ScalePoint), 100e6);
}

// ─── Pan and zoom ────────────────────────────────────────────────────────────

TEST(View, FitShowsTheWholeImageCentered) {
    const Rect panel{100, 20, 800, 600};
    const View v = fitView(1600, 900, panel);
    EXPECT_DOUBLE_EQ(v.zoom, 0.5);
    EXPECT_NEAR(toScreenX(v, panel, 0), 100, 1e-9);
    EXPECT_NEAR(toScreenX(v, panel, 1600), 900, 1e-9);
    EXPECT_NEAR(toScreenY(v, panel, 450), 320, 1e-9);
    // Magnified, every image pixel gets the same whole number of screen pixels.
    EXPECT_DOUBLE_EQ(fitView(256, 256, panel).zoom, 2.0);
    EXPECT_DOUBLE_EQ(fitView(100, 100, panel).zoom, 6.0);
}

TEST(View, ZoomKeepsThePointUnderTheCursor) {
    const Rect panel{100, 20, 800, 600};
    View v = fitView(1600, 900, panel);
    const double sx = 321, sy = 222;
    const double ix = toImageX(v, panel, sx), iy = toImageY(v, panel, sy);
    zoomAbout(v, panel, sx, sy, 3.7, 0.01, 100);
    EXPECT_NEAR(v.zoom, 1.85, 1e-12);
    EXPECT_NEAR(toImageX(v, panel, sx), ix, 1e-9);
    EXPECT_NEAR(toImageY(v, panel, sy), iy, 1e-9);
    zoomAbout(v, panel, sx, sy, 1000, 0.01, 8);
    EXPECT_DOUBLE_EQ(v.zoom, 8.0);
    EXPECT_NEAR(toImageX(v, panel, sx), ix, 1e-9);
}

TEST(View, DraggingMovesThePointWithTheCursor) {
    const Rect panel{0, 0, 800, 600};
    View v{400, 300, 2.5};
    const double ix = toImageX(v, panel, 100), iy = toImageY(v, panel, 50);
    panBy(v, 37, -12);
    EXPECT_NEAR(toImageX(v, panel, 137), ix, 1e-9);
    EXPECT_NEAR(toImageY(v, panel, 38), iy, 1e-9);
    clampCenter(v, 300, 200);
    EXPECT_LE(v.cx, 300);
    EXPECT_LE(v.cy, 200);
}

TEST(View, TheImagePanelShowsTheSlicesRegion) {
    const Rect slice{700, 24, 1200, 1000}, image{0, 24, 680, 500};
    const View v{812.5, 405.25, 1.75};
    const View o = sameRegion(v, slice, image);
    // Same center, and the slice's visible region fits inside the image
    // panel exactly along the tighter axis.
    EXPECT_DOUBLE_EQ(o.cx, v.cx);
    EXPECT_DOUBLE_EQ(o.cy, v.cy);
    const double sliceSpanY = slice.h / v.zoom, imageSpanY = image.h / o.zoom;
    const double sliceSpanX = slice.w / v.zoom, imageSpanX = image.w / o.zoom;
    EXPECT_NEAR(imageSpanY, sliceSpanY, 1e-9);
    EXPECT_GE(imageSpanX, sliceSpanX - 1e-9);
}

TEST(View, DetailPoolsAboutAScreenPixel) {
    EXPECT_EQ(detailPoolFactor(4.0), 1);
    EXPECT_EQ(detailPoolFactor(1.0), 1);
    EXPECT_EQ(detailPoolFactor(0.75), 1);
    EXPECT_EQ(detailPoolFactor(0.5), 2);
    EXPECT_EQ(detailPoolFactor(0.45), 2);
    EXPECT_EQ(detailPoolFactor(0.34), 3);
    EXPECT_EQ(detailPoolFactor(1.0 / 3.0), 3);
    // The fit view of an image the overview pools uses the overview.
    const Rect panel{0, 0, 1240, 1056};
    EXPECT_EQ(detailPoolFactor(fitZoom(4000, 3000, panel)), overviewPoolFactor(4000, 3000, 1240, 1056, 77, 1e12));
    EXPECT_EQ(detailPoolFactor(0.1), 10);
}

// ─── Layout ──────────────────────────────────────────────────────────────────

TEST(ImageLayout, PanelsShareTheWindowWithoutOverlapping) {
    for (auto [w, h] : {std::pair{1920.0f, 1080.0f}, {1280.0f, 800.0f}, {800.0f, 500.0f}}) {
        const Layout l = imageLayout(w, h, false);
        for (const Rect& r : {l.slice, l.image, l.profile, l.readout}) {
            EXPECT_GT(r.w, 0);
            EXPECT_GT(r.h, 0);
            EXPECT_GE(r.x, 0);
            EXPECT_LE(r.x + r.w, w + 0.01f);
            EXPECT_LE(r.y + r.h, h + 0.01f);
        }
        EXPECT_GE(l.slice.x, l.image.x + l.image.w);
        EXPECT_GE(l.profile.y, l.image.y + l.image.h + kLabelHeight); // room for the profile's label
        EXPECT_GE(l.readout.y, l.profile.y + l.profile.h);
        EXPECT_GT(l.slice.w, l.image.w);
    }
    const Layout full = imageLayout(1920, 1080, true);
    EXPECT_FLOAT_EQ(full.slice.w, 1920);
    EXPECT_FLOAT_EQ(full.slice.h, 1080 - kLabelHeight);
    EXPECT_FLOAT_EQ(full.image.w, 0);
}

// ─── Colors ──────────────────────────────────────────────────────────────────

namespace {
RGB8 colorOf(ColorMode mode, float e, float o1, float o2) {
    return pointColor(mode, encodePoint(e, o1, o2), 1.0f / 0.5f, 1.0f); // at 90% of the peak's brightness ramp
}
bool dominant(unsigned char a, unsigned char b, unsigned char c) { return a > b + 40 && a > c + 40; }
} // namespace

TEST(PointColor, PhaseRunsRedGreenBlue) {
    const RGB8 bright = colorOf(ColorMode::Phase, 0.45f, 0, 0);
    const RGB8 edge = colorOf(ColorMode::Phase, 0, 0.45f, 0);
    const RGB8 dark = colorOf(ColorMode::Phase, -0.45f, 0, 0);
    EXPECT_TRUE(dominant(bright.r, bright.g, bright.b));
    EXPECT_TRUE(dominant(edge.g, edge.r, edge.b));
    EXPECT_TRUE(dominant(dark.b, dark.r, dark.g));
    // The edge's direction doesn't change its phase color.
    const RGB8 edge2 = colorOf(ColorMode::Phase, 0, -0.3f, 0.33f);
    EXPECT_TRUE(dominant(edge2.g, edge2.r, edge2.b));
}

TEST(PointColor, OrientationGoesRoundTheWheel) {
    const RGB8 right = colorOf(ColorMode::Orientation, 0, 0.45f, 0);  // bright side to the left
    const RGB8 left = colorOf(ColorMode::Orientation, 0, -0.45f, 0);  // bright side to the right
    EXPECT_TRUE(dominant(right.r, right.g, right.b));
    EXPECT_GT(left.g, left.r + 40);
    EXPECT_GT(left.b, left.r + 40);
}

TEST(PointColor, SignedEIsRedOrBlueAndDarkAtZero) {
    const RGB8 pos = colorOf(ColorMode::Even, 0.45f, 0.1f, 0);
    const RGB8 neg = colorOf(ColorMode::Even, -0.45f, 0, 0.1f);
    const RGB8 edge = colorOf(ColorMode::Even, 0, 0.45f, 0); // e = 0 on an edge
    EXPECT_TRUE(dominant(pos.r, pos.g, pos.b));
    EXPECT_TRUE(dominant(neg.b, neg.r, neg.g));
    EXPECT_LT(std::max({edge.r, edge.g, edge.b}), 40);
}

TEST(PointColor, NothingIsDarkInEveryMode) {
    for (ColorMode m : {ColorMode::Phase, ColorMode::Orientation, ColorMode::Even}) {
        const RGB8 c = pointColor(m, encodePoint(0, 0, 0), 1.0f, gammaExponent(5));
        EXPECT_LT(std::max({c.r, c.g, c.b}), 40) << colorModeName(m);
    }
    EXPECT_FLOAT_EQ(gammaExponent(5), 3.0f);
    EXPECT_GT(gammaExponent(1), gammaExponent(9));
    EXPECT_EQ(nextColorMode(nextColorMode(nextColorMode(ColorMode::Phase))), ColorMode::Phase);
}

// ─── Scale axis, navigation, cone ────────────────────────────────────────────

TEST(Profile, MapsScalesToXAndBack) {
    const Rect plot{10, 8, 600, 200};
    for (int s = 0; s < 65; ++s) EXPECT_EQ(scaleAtProfileX(profileX(s, 65, plot), 65, plot), s);
    EXPECT_EQ(scaleAtProfileX(-100, 65, plot), 0);
    EXPECT_EQ(scaleAtProfileX(5000, 65, plot), 64);
    const std::vector<double> wl = wavelet2d::imageWavelengths(1024, 1024, 8);
    for (size_t s = 0; s < wl.size(); ++s) EXPECT_NEAR(scaleIndexOf(wl[s], wl), (double)s, 1e-9);
    EXPECT_NEAR(scaleIndexOf(wl[8] * std::sqrt(wl[9] / wl[8]), wl), 8.5, 1e-9);
}

TEST(Profile, AmplitudeTicksAreRoundAndFitTheirMargin) {
    const Rect plot{108, 8, 500, 168};
    EXPECT_FLOAT_EQ(profileY(0, 0.4, plot), plot.y + plot.h);
    EXPECT_FLOAT_EQ(profileY(0.4, 0.4, plot), plot.y + plot.h * 0.08f);
    EXPECT_FLOAT_EQ(profileY(0, 0, plot), plot.y + plot.h); // nothing to show: the bottom line
    EXPECT_EQ(amplitudeTickStep(0, plot, 28), 0);
    EXPECT_NEAR(amplitudeTickStep(0.407, plot, 28), 0.1, 1e-12);

    for (float h : {88.0f, 168.0f, 288.0f}) {
        const Rect p{108, 8, 500, h};
        for (double top = 1.3e-8; top < 3; top *= 1.037) {
            const double step = amplitudeTickStep(top, p, 28);
            EXPECT_GE(profileY(0, top, p) - profileY(step, top, p), 27.9) << top;
            EXPECT_GE(profileY(step, top, p), p.y) << top; // at least one tick above 0
            for (int i = 0; profileY(i * step, top, p) >= p.y; ++i) {
                const std::string t = amplitudeLabel(i, step);
                EXPECT_LE(t.size(), (size_t)kAmplitudeLabelChars) << t;
                EXPECT_NEAR(std::stod(t), i * step, 1e-6 * step) << t;
            }
        }
    }
    EXPECT_EQ(amplitudeLabel(0, 0), "0");
    EXPECT_EQ(amplitudeLabel(3, 0.05), "0.15");
    EXPECT_EQ(amplitudeLabel(3, 5e-4), "0.0015");
    EXPECT_EQ(amplitudeLabel(3, 5e-5), "1.5e-4");
}

TEST(Profile, TheMarginHoldsTheLongestLabel) {
    const Rect panel{0, 400, 360, 200}, plot = profilePlot(panel);
    EXPECT_GE(plot.x - 6 - kAmplitudeLabelChars * kCharWidth, panel.x);
    EXPECT_LE(plot.x + plot.w, panel.x + panel.w);
    EXPECT_GT(plot.w, 200);
}

TEST(Navigation, StepsStayInRange) {
    EXPECT_EQ(stepScale(10, 1, 49), 11);
    EXPECT_EQ(stepScale(48, 1, 49), 48);
    EXPECT_EQ(stepScale(3, -8, 49), 0);
    EXPECT_EQ(middleScale(49), 24);
    EXPECT_EQ(middleScale(65), 32);
}

TEST(Cone, MatchesTheReadmesMask) {
    // Pixel centers at x + 0.5; edges at 0 and w.
    EXPECT_DOUBLE_EQ(edgeDistance(0, 50, 100, 100), 0.5);
    EXPECT_DOUBLE_EQ(edgeDistance(99, 50, 100, 100), 0.5);
    EXPECT_DOUBLE_EQ(edgeDistance(49, 50, 100, 100), 49.5);
    EXPECT_TRUE(insideCone(10, 50, 100, 100, 11.0));
    EXPECT_FALSE(insideCone(10, 50, 100, 100, 10.5));
}

// ─── The builder ─────────────────────────────────────────────────────────────

TEST(ImageScaleBuilder, BuildsEveryScaleAsTheTransformPooled) {
    const int w = 96, h = 72, pool = 3;
    const std::vector<float> img = randomImage(w, h, 5);
    const std::vector<double> wl = wavelet2d::imageWavelengths(w, h, 4);
    ImageScaleBuilder b(img, w, h, wl, pool, 1e9, 2);
    ASSERT_TRUE(waitFor([&] { return b.complete(); }));
    EXPECT_TRUE(b.error().empty());
    EXPECT_EQ(b.overviewWidth(), 32);
    EXPECT_EQ(b.overviewHeight(), 24);

    wavelet2d::MonogenicTransform t(img.data(), w, h, 2);
    std::vector<float> full((size_t)w * h * 3);
    std::vector<ScalePoint> ref((size_t)32 * 24);
    for (int s = 0; s < b.scales(); ++s) {
        t.computeScale(wl[(size_t)s], full.data());
        const float peak = poolScale(full.data(), w, h, pool, ref.data());
        EXPECT_FLOAT_EQ(b.peak(s), peak);
        const ScalePoint* o = b.overview(s);
        ASSERT_NE(o, nullptr);
        for (size_t i = 0; i < ref.size(); ++i) {
            ASSERT_EQ(o[i].amplitude, ref[i].amplitude) << s << " " << i;
            ASSERT_EQ(o[i].phase, ref[i].phase);
            ASSERT_EQ(o[i].orientation, ref[i].orientation);
        }
    }
}

TEST(ImageScaleBuilder, KeepsTheScaleOnScreenAtFullResolution) {
    const int w = 80, h = 64;
    const std::vector<float> img = randomImage(w, h, 9);
    const std::vector<double> wl = wavelet2d::imageWavelengths(w, h, 4);
    ImageScaleBuilder b(img, w, h, wl, 2, 1e9, 2);
    // It opens on the middle scale and keeps it.
    const int mid = middleScale(b.scales());
    ASSERT_TRUE(waitFor([&] { return b.complete(); }));
    ASSERT_NE(b.detail(mid), nullptr);

    // Zoomed in on another scale: that one, then its neighbors.
    b.setFocus(2, true);
    ASSERT_TRUE(waitFor([&] { return b.detail(1) && b.detail(2) && b.detail(3); }));
    wavelet2d::MonogenicTransform t(img.data(), w, h, 2);
    std::vector<float> full((size_t)w * h * 3);
    t.computeScale(wl[2], full.data());
    EXPECT_EQ(*b.detail(2), full);
}

TEST(ImageScaleBuilder, KeepsNoMoreFullScalesThanItsBudget) {
    const int w = 64, h = 64;
    const std::vector<float> img = randomImage(w, h, 13);
    const std::vector<double> wl = wavelet2d::imageWavelengths(w, h, 4);
    const double scaleBytes = 12.0 * w * h;
    ImageScaleBuilder b(img, w, h, wl, 1, 2.5 * scaleBytes, 2);
    EXPECT_EQ(b.detailCapacity(), 2u);
    for (int s : {1, 5, 3, 7, 2}) {
        b.setFocus(s, true);
        ASSERT_TRUE(waitFor([&] { return b.detail(s) != nullptr; }));
        int kept = 0;
        for (int c = 0; c < b.scales(); ++c) kept += b.detail(c) != nullptr;
        EXPECT_LE(kept, 2) << "focus " << s;
    }
    // A pointer handed out stays good after its scale is dropped.
    ImageScaleBuilder::Detail held = b.detail(2);
    for (int s : {6, 4}) {
        b.setFocus(s, true);
        ASSERT_TRUE(waitFor([&] { return b.detail(s) != nullptr; }));
    }
    EXPECT_EQ(b.detail(2), nullptr);
    ASSERT_NE(held, nullptr);
    EXPECT_EQ(held->size(), (size_t)w * h * 3);
}

TEST(ImageScaleBuilder, StopsPromptlyWhenDestroyedMidBuild) {
    const int w = 1024, h = 768;
    const std::vector<float> img = randomImage(w, h, 17);
    const auto start = std::chrono::steady_clock::now();
    {
        ImageScaleBuilder b(img, w, h, wavelet2d::imageWavelengths(w, h, 16), 2, 1e9);
        waitFor([&] { return b.readyCount() >= 2; });
    }
    // One scale in flight, not the remaining ~120.
    EXPECT_LT(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), 10.0);
}
