#include <gtest/gtest.h>

#include "settle_timer.hpp"

namespace {

TEST(HasSettledFor, NotSettledTheInstantTheValueChanges) {
    EXPECT_FALSE(hasSettledFor(/*now=*/1000, /*changeTick=*/1000, /*perfFreq=*/1000, /*settleSeconds=*/0.25));
}

TEST(HasSettledFor, NotSettledBeforeTheThresholdElapses) {
    // perfFreq=1000 -> 1 tick == 1ms; 100 ticks == 0.1s, short of a 0.25s threshold.
    EXPECT_FALSE(hasSettledFor(/*now=*/1100, /*changeTick=*/1000, /*perfFreq=*/1000, /*settleSeconds=*/0.25));
}

TEST(HasSettledFor, SettledOnceStrictlyPastTheThreshold) {
    EXPECT_TRUE(hasSettledFor(/*now=*/1251, /*changeTick=*/1000, /*perfFreq=*/1000, /*settleSeconds=*/0.25));
}

TEST(HasSettledFor, ExactlyAtTheThresholdIsNotYetSettled) {
    // Strict '>' in the implementation, not '>=' -- elapsed == settleSeconds
    // exactly should not fire yet.
    EXPECT_FALSE(hasSettledFor(/*now=*/1250, /*changeTick=*/1000, /*perfFreq=*/1000, /*settleSeconds=*/0.25));
}

TEST(HasSettledFor, ResultIsIndependentOfThePerfCounterFrequency) {
    // Same 0.3s of real elapsed time, expressed against two very different
    // counter frequencies -- the answer shouldn't depend on which clock
    // resolution the platform happens to report.
    EXPECT_TRUE(hasSettledFor(/*now=*/300, /*changeTick=*/0, /*perfFreq=*/1000, /*settleSeconds=*/0.25));
    EXPECT_TRUE(hasSettledFor(/*now=*/300000000ull, /*changeTick=*/0, /*perfFreq=*/1000000000ull, /*settleSeconds=*/0.25));
}

}  // namespace
