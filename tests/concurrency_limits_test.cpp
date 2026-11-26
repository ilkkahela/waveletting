#include <gtest/gtest.h>

#include "concurrency_limits.hpp"

namespace {

TEST(MaxParallelConvolutions, ZeroHardwareConcurrencyFallsBackToOneNotZeroOrNegative) {
    // std::thread::hardware_concurrency()'s own documented "indeterminate"
    // value -- a TBB task_arena rejects a non-positive max concurrency, so
    // this must clamp up to 1, not pass 0 or -1 straight through.
    EXPECT_EQ(maxParallelConvolutions(0), 1);
}

TEST(MaxParallelConvolutions, SingleCoreMachineAlsoGetsOne) {
    EXPECT_EQ(maxParallelConvolutions(1), 1);
}

TEST(MaxParallelConvolutions, ReservesOneCoreForTheMainThreadBelowTheHardCap) {
    EXPECT_EQ(maxParallelConvolutions(4), 3);
    EXPECT_EQ(maxParallelConvolutions(8), 7);
}

TEST(MaxParallelConvolutions, NeverExceedsTheHardCapNoMatterHowManyCoresAreAvailable) {
    EXPECT_EQ(maxParallelConvolutions(64), 10);
    EXPECT_EQ(maxParallelConvolutions(256), 10);
}

TEST(MaxParallelConvolutions, ACustomHardCapIsRespected) {
    EXPECT_EQ(maxParallelConvolutions(100, /*hardCap=*/4), 4);
    EXPECT_EQ(maxParallelConvolutions(2, /*hardCap=*/4), 1);
}

}  // namespace
