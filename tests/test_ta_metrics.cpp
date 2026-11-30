#include <gtest/gtest.h>
#include "ta/metrics.h"

#include <cmath>
#include <random>

TEST(TaMetrics, PerfectAndUselessClassifiers) {
    // 4 classes, uniform prior: a perfect posterior gives PI = 2 bits, a flat one 0.
    const int n = 100, C = 4;
    std::vector<float> perfect(n * C), flat(n * C, std::log(0.25f));
    std::vector<int32_t> truth(n);
    for (int t = 0; t < n; t++) {
        truth[t] = t % C;
        for (int c = 0; c < C; c++) perfect[t * C + c] = c == truth[t] ? 0.0f : -1e30f;
    }
    const std::vector<double> prior(C, std::log(0.25));
    const auto p = ta::evalVariable(perfect.data(), n, C, C, truth.data(), 1, prior);
    EXPECT_EQ(p.n, n);
    EXPECT_DOUBLE_EQ(p.accuracy, 1.0);
    EXPECT_NEAR(p.pi, 2.0, 1e-9);
    EXPECT_DOUBLE_EQ(p.ge, 0.0);
    const auto f = ta::evalVariable(flat.data(), n, C, C, truth.data(), 1, prior);
    EXPECT_NEAR(f.pi, 0.0, 1e-6);
    EXPECT_DOUBLE_EQ(f.accuracy, 0.0);         // all tied: not first
    EXPECT_NEAR(f.mean_rank, 1.5, 1e-9);       // ties count half: 3 others × 0.5
    // Wilson interval contains the estimate and is inside [0, 1]
    EXPECT_LE(p.wilson_lo, 1.0);
    EXPECT_GT(p.wilson_lo, 0.95);
    // unknown truth is skipped
    truth[0] = -1;
    EXPECT_EQ(ta::evalVariable(perfect.data(), n, C, C, truth.data(), 1, prior).n, n - 1);
}

TEST(TaMetrics, HistogramRankAgreesWithEnumeration) {
    std::mt19937 rng(3);
    std::normal_distribution<float> g(0, 2);
    for (int trial = 0; trial < 20; trial++) {
        // 14 binary variables and one 16-class one: 2^18 combinations
        std::vector<std::vector<float>> lp;
        std::vector<int32_t> C, truth;
        for (int v = 0; v < 15; v++) {
            const int c = v < 14 ? 2 : 16;
            std::vector<float> row(static_cast<size_t>(c));
            double m = -1e300;
            for (auto& x : row) { x = g(rng); m = std::max<double>(m, x); }
            double s = 0;
            for (float x : row) s += std::exp(x - m);
            for (auto& x : row) x = static_cast<float>(x - m - std::log(s));
            lp.push_back(row);
            C.push_back(c);
            truth.push_back(static_cast<int32_t>(rng() % static_cast<unsigned>(c)));
        }
        std::vector<const float*> ptr;
        for (auto& r : lp) ptr.push_back(r.data());
        const double exact = ta::exactLog2Rank(ptr, C, truth);
        const ta::RankBounds hb = ta::groupRank(ptr, C, truth, 8000);
        EXPECT_LE(hb.lo, exact + 1e-9) << trial;
        EXPECT_GE(hb.hi, exact - 1e-9) << trial;
        EXPECT_NEAR(hb.est, exact, 0.5) << trial;
    }
}

TEST(TaMetrics, RankOfACertainTruthIsZero) {
    std::vector<float> a{0.0f, -50.0f}, b{-50.0f, 0.0f};
    const ta::RankBounds r = ta::groupRank({a.data(), b.data()}, {2, 2}, {0, 1});
    EXPECT_NEAR(r.est, 0.0, 1e-9);
}
