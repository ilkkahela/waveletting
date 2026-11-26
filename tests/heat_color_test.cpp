#include <gtest/gtest.h>

#include "heat_color.hpp"

namespace {

// ─── hsvToRgbF ──────────────────────────────────────────────────────────────

TEST(HsvToRgbF, PureHuesLandOnTheExpectedPrimary) {
    float r, g, b;
    hsvToRgbF(0.0f, 1.0f, 1.0f, r, g, b);
    EXPECT_NEAR(r, 1.0f, 1e-5f);
    EXPECT_NEAR(g, 0.0f, 1e-5f);
    EXPECT_NEAR(b, 0.0f, 1e-5f);

    hsvToRgbF(1.0f / 3.0f, 1.0f, 1.0f, r, g, b);
    EXPECT_NEAR(r, 0.0f, 1e-5f);
    EXPECT_NEAR(g, 1.0f, 1e-5f);
    EXPECT_NEAR(b, 0.0f, 1e-5f);

    hsvToRgbF(2.0f / 3.0f, 1.0f, 1.0f, r, g, b);
    EXPECT_NEAR(r, 0.0f, 1e-5f);
    EXPECT_NEAR(g, 0.0f, 1e-5f);
    EXPECT_NEAR(b, 1.0f, 1e-5f);
}

TEST(HsvToRgbF, ZeroSaturationIsGrayRegardlessOfHue) {
    for (float h : {0.0f, 0.2f, 0.5f, 0.9f}) {
        float r, g, b;
        hsvToRgbF(h, 0.0f, 0.7f, r, g, b);
        EXPECT_NEAR(r, 0.7f, 1e-5f) << "h=" << h;
        EXPECT_NEAR(g, 0.7f, 1e-5f) << "h=" << h;
        EXPECT_NEAR(b, 0.7f, 1e-5f) << "h=" << h;
    }
}

TEST(HsvToRgbF, ZeroValueIsBlackRegardlessOfHueOrSaturation) {
    float r, g, b;
    hsvToRgbF(0.4f, 1.0f, 0.0f, r, g, b);
    EXPECT_NEAR(r, 0.0f, 1e-5f);
    EXPECT_NEAR(g, 0.0f, 1e-5f);
    EXPECT_NEAR(b, 0.0f, 1e-5f);
}

TEST(HsvToRgbF, HueWrapsAtOneBackToZero) {
    float r0, g0, b0, r1, g1, b1;
    hsvToRgbF(0.0f, 0.8f, 0.9f, r0, g0, b0);
    hsvToRgbF(1.0f, 0.8f, 0.9f, r1, g1, b1);
    EXPECT_NEAR(r0, r1, 1e-4f);
    EXPECT_NEAR(g0, g1, 1e-4f);
    EXPECT_NEAR(b0, b1, 1e-4f);
}

// ─── heatColor ──────────────────────────────────────────────────────────────

TEST(HeatColor, TrueSilenceIsNeverPureBlack) {
    // kHeatValueFloor/kHeatDarkSaturationFloor are both nonzero specifically
    // so mag01==0 still shows a faint tint of its own hue rather than
    // crushing to indistinct black -- see heat_color.hpp's own comment.
    RGB8 c = heatColor(0.0f, 1.23f);
    EXPECT_GT((int)c.r + (int)c.g + (int)c.b, 0);
}

TEST(HeatColor, TruePeakReachesFullBrightnessOnAtLeastOneChannel) {
    // value stays maxed (==1) at mag01==1 regardless of hue -- a genuine
    // peak fades toward hot white, not just a brighter shade of its hue.
    for (float phase : {-3.0f, -1.0f, 0.0f, 1.0f, 3.0f}) {
        RGB8 c = heatColor(1.0f, phase);
        int peak = std::max({(int)c.r, (int)c.g, (int)c.b});
        EXPECT_EQ(peak, 255) << "phase=" << phase;
    }
}

TEST(HeatColor, PhaseResidualIsPeriodicOverTwoPi) {
    for (float phase : {-2.9f, 0.0f, 1.5f, 3.0f}) {
        RGB8 a = heatColor(0.4f, phase);
        RGB8 b = heatColor(0.4f, phase + 2.0f * (float)kHeatColorPi);
        EXPECT_NEAR((int)a.r, (int)b.r, 1) << "phase=" << phase;
        EXPECT_NEAR((int)a.g, (int)b.g, 1) << "phase=" << phase;
        EXPECT_NEAR((int)a.b, (int)b.b, 1) << "phase=" << phase;
    }
}

TEST(HeatColor, VividModeIsMoreSaturatedThanSettledModeAtLowMagnitude) {
    // Below the midpoint, vivid pins saturation to full instead of ramping
    // up from kHeatDarkSaturationFloor -- so at the same (low) magnitude and
    // hue, vivid's channel spread (max-min, i.e. chroma) should be at least
    // as wide as the settled picture's.
    for (float phase : {-2.5f, -0.5f, 0.5f, 2.5f}) {
        RGB8 vivid  = heatColor(0.1f, phase, /*vivid=*/true);
        RGB8 settled = heatColor(0.1f, phase, /*vivid=*/false);
        auto chroma = [](RGB8 c) {
            int mx = std::max({(int)c.r, (int)c.g, (int)c.b});
            int mn = std::min({(int)c.r, (int)c.g, (int)c.b});
            return mx - mn;
        };
        EXPECT_GE(chroma(vivid), chroma(settled)) << "phase=" << phase;
    }
}

TEST(HeatColor, MagnitudeIsMonotonicInOverallBrightness) {
    // Value ramps up from the floor across the lower half, then stays
    // pinned at full across the upper half -- so summed brightness should
    // never decrease as mag01 rises.
    int prevSum = -1;
    for (float mag : {0.0f, 0.25f, 0.5f, 0.75f, 1.0f}) {
        RGB8 c = heatColor(mag, 0.7f);
        int sum = (int)c.r + (int)c.g + (int)c.b;
        EXPECT_GE(sum, prevSum) << "mag01=" << mag;
        prevSum = sum;
    }
}

}  // namespace
