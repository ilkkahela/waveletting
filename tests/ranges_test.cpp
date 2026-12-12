#include <gtest/gtest.h>

#include "ranges.hpp"

namespace {

TEST(ScalogramHzRange, IsTheFullFixedRangeAtCommonMusicSampleRates) {
    for (double fs : {44100.0, 48000.0, 96000.0, 192000.0}) {
        const HzRange r = scalogramHzRange(fs);
        EXPECT_DOUBLE_EQ(r.lo, kScalogramMinHz) << fs;
        EXPECT_DOUBLE_EQ(r.hi, kScalogramMaxHz) << fs;
    }
}

TEST(ScalogramHzRange, TopStaysBelowHalfTheSampleRate) {
    for (double fs : {8000.0, 11025.0, 16000.0, 22050.0, 32000.0}) {
        const HzRange r = scalogramHzRange(fs);
        EXPECT_LT(r.hi, 0.5 * fs) << fs;
        EXPECT_DOUBLE_EQ(r.hi, kMaxNyquistFraction * 0.5 * fs) << fs;
        EXPECT_DOUBLE_EQ(r.lo, kScalogramMinHz) << fs;
    }
}

TEST(ScalogramHzRange, NeverInvertsAtAbsurdlyLowSampleRates) {
    for (double fs : {1.0, 10.0, 40.0, 84.0}) {
        const HzRange r = scalogramHzRange(fs);
        EXPECT_GT(r.lo, 0.0) << fs;
        EXPECT_LT(r.lo, r.hi) << fs;
    }
}

} // namespace
