#include <gtest/gtest.h>

#include "panel_layout.hpp"

namespace {

// Real app values today (WAVELET/INPUT/CONVOLUTION BAND/AMPLITUDE/PHASE, conv
// band at index 2) plus a couple of edge cases -- 1 panel (no conv band to
// special-case) and a larger count, to make sure the tiling math generalizes
// rather than happening to work only for the one shape the app currently uses.
struct LayoutCase { int numPanels; int convBandIndex; };
const LayoutCase kCases[] = {
    {5, 2},
    {1, -1},
    {2, 0},
    {8, 5},
};

class PanelLayoutTiling : public ::testing::TestWithParam<LayoutCase> {};

TEST_P(PanelLayoutTiling, StackSpansExactlyFromZeroToWinH) {
    const LayoutCase c = GetParam();
    PanelLayout layout(c.numPanels, c.convBandIndex);
    constexpr float winH = 843.0f; // arbitrary, deliberately not a round number

    ASSERT_EQ(layout.numPanels(), c.numPanels);
    EXPECT_NEAR(layout.topY(0, winH), 0.0f, 1e-3f);
    int last = c.numPanels - 1;
    EXPECT_NEAR(layout.topY(last, winH) + layout.heightPx(last, winH), winH, 1e-3f);
}

TEST_P(PanelLayoutTiling, ConsecutivePanelsShareAnEdgeExactly) {
    const LayoutCase c = GetParam();
    PanelLayout layout(c.numPanels, c.convBandIndex);
    constexpr float winH = 1200.0f;
    for (int si = 0; si + 1 < c.numPanels; ++si) {
        EXPECT_NEAR(layout.topY(si, winH) + layout.heightPx(si, winH),
                    layout.topY(si + 1, winH), 1e-3f)
            << "panel " << si << "'s bottom edge should equal panel " << (si + 1) << "'s top edge";
    }
}

INSTANTIATE_TEST_SUITE_P(VariousPanelCounts, PanelLayoutTiling, ::testing::ValuesIn(kCases));

TEST(PanelLayout, ConvBandGetsExactlyHalfTheEqualShare) {
    // See panel_layout.hpp's constructor comment: convBandIndex's weight
    // should make its share of the total exactly 1/(2*numPanels) -- half of
    // the 1/numPanels every other panel gets.
    constexpr int numPanels = 5;
    constexpr int convBandIndex = 2;
    PanelLayout layout(numPanels, convBandIndex);
    constexpr float winH = 1000.0f;
    float convShare = layout.heightPx(convBandIndex, winH) / winH;
    EXPECT_NEAR(convShare, 1.0f / (2.0f * numPanels), 1e-4f);

    // Every other panel keeps an equal share of what's left.
    for (int si = 0; si < numPanels; ++si) {
        if (si == convBandIndex) continue;
        float share = layout.heightPx(si, winH) / winH;
        for (int sj = 0; sj < numPanels; ++sj) {
            if (sj == convBandIndex || sj == si) continue;
            EXPECT_NEAR(share, layout.heightPx(sj, winH) / winH, 1e-4f);
        }
    }
}

TEST(PanelLayout, NoConvBandIndexGivesAllPanelsAnEqualShare) {
    constexpr int numPanels = 4;
    PanelLayout layout(numPanels, /*convBandIndex=*/-1);
    constexpr float winH = 800.0f;
    for (int si = 0; si < numPanels; ++si) {
        EXPECT_NEAR(layout.heightPx(si, winH), winH / numPanels, 1e-3f);
    }
}

// indexAtY is topY/heightPx's inverse: for every panel, a Y strictly inside
// [topY(si), topY(si)+heightPx(si)) must map back to si. This is exactly the
// invariant a mouse-hit-testing regression (a click routed to the wrong
// panel, or the wrong panel's readout showing under the cursor) would break.
TEST_P(PanelLayoutTiling, IndexAtYRoundTripsThroughTopYAndHeightPx) {
    const LayoutCase c = GetParam();
    PanelLayout layout(c.numPanels, c.convBandIndex);
    constexpr float winH = 957.0f;
    for (int si = 0; si < c.numPanels; ++si) {
        float top = layout.topY(si, winH);
        float h   = layout.heightPx(si, winH);
        ASSERT_GT(h, 0.0f);
        float midY = top + h * 0.5f;
        EXPECT_EQ(layout.indexAtY(midY, winH), si) << "panel " << si << " midpoint";

        // Just inside the top edge (not exactly on it, to stay clear of
        // float-rounding at the boundary itself).
        float justInside = top + h * 0.01f;
        EXPECT_EQ(layout.indexAtY(justInside, winH), si) << "panel " << si << " near top edge";
    }
    EXPECT_EQ(layout.indexAtY(0.0f, winH), 0);
    EXPECT_EQ(layout.indexAtY(winH - 0.01f, winH), c.numPanels - 1);
}

TEST(PanelLayout, IndexAtYClampsOutOfRangeY) {
    PanelLayout layout(3, 1);
    constexpr float winH = 600.0f;
    EXPECT_EQ(layout.indexAtY(-100.0f, winH), 0);
    EXPECT_EQ(layout.indexAtY(winH + 100.0f, winH), 2);
}

} // namespace
