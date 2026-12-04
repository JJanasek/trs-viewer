// The t-test threshold (modules/ttest/ttest_threshold.h).
#include <gtest/gtest.h>
#include "ttest_threshold.h"

#include <cmath>

TEST(TTestThreshold, NormalQuantilesMatchTables) {
    EXPECT_NEAR(invNormCdf(0.975), 1.95996, 5e-4);
    EXPECT_NEAR(invNormCdf(0.5), 0.0, 5e-4);
    EXPECT_NEAR(invNormCdf(0.025), -1.95996, 5e-4);
    EXPECT_NEAR(invNormCdf(1.0 - 1e-5), 4.26489, 5e-4);
}

TEST(TTestThreshold, TQuantilesMatchTablesAndBecomeNormal) {
    // t tables: 0.975 quantile at ν = 10, 30.
    EXPECT_NEAR(invTCdf(0.975, 10.0), 2.228, 0.01);
    EXPECT_NEAR(invTCdf(0.975, 30.0), 2.042, 0.005);
    EXPECT_DOUBLE_EQ(invTCdf(0.975, 500.0), invNormCdf(0.975));
    EXPECT_GT(invTCdf(0.99, 20.0), invTCdf(0.99, 100.0));   // heavier tails, larger quantile
}

TEST(TTestThreshold, SidakLevel) {
    EXPECT_NEAR(sidakAlpha(0.05, 1), 0.05, 1e-15);
    // 1 − (1 − α_TH)^n = α
    const double a = sidakAlpha(1e-3, 10000);
    EXPECT_NEAR(1.0 - std::pow(1.0 - a, 10000.0), 1e-3, 1e-12);
    EXPECT_LT(a, 1e-3 / 10000.0 * 1.001);   // about α / n for small α
    EXPECT_NEAR(sidakAlpha(0.05, 0), 0.05, 1e-15);   // no tests: treated as one
}

TEST(TTestThreshold, ThresholdGrowsWithTheNumberOfSamples) {
    const double few  = ttestThreshold(1e-3, 100, 1000.0);
    const double many = ttestThreshold(1e-3, 1'000'000, 1000.0);
    EXPECT_GT(many, few);
    // The TVLA level 4.5 corresponds to roughly α_TH ≈ 1e-5 per sample.
    EXPECT_NEAR(invTCdf(1.0 - 0.5e-5, 1e6), 4.42, 0.05);
}

TEST(TTestThreshold, WelchDfForEqualVariances) {
    // Equal group sizes n: ν = 2(n − 1).
    EXPECT_NEAR(welchDfEqualVariance(100, 100), 198.0, 1e-9);
    EXPECT_NEAR(welchDfEqualVariance(2, 2), 2.0, 1e-9);
    // Unequal: between the smaller group's n − 1 and n_a + n_b − 2.
    const double nu = welchDfEqualVariance(10, 1000);
    EXPECT_GT(nu, 9.0);
    EXPECT_LT(nu, 1008.0);
}

TEST(TTestThreshold, MedianDf) {
    EXPECT_EQ(medianDf({}), 0.0);
    EXPECT_EQ(medianDf({5.0}), 5.0);
    EXPECT_EQ(medianDf({9.0, 1.0, 5.0}), 5.0);
    EXPECT_EQ(medianDf({4.0, 1.0, 3.0, 2.0}), 3.0);   // the upper middle, as before
}
