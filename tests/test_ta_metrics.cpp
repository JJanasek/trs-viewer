#include <gtest/gtest.h>
#include "ta/metrics.h"
#include "ta/poi.h"

#include <cmath>
#include <limits>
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
    EXPECT_DOUBLE_EQ(p.mean_log2_rank, 0.0);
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

TEST(TaMetrics, NanAndImpossibleTruthCountAsWorst) {
    const int C = 4;
    const float nan = std::numeric_limits<float>::quiet_NaN(), ninf = -std::numeric_limits<float>::infinity();
    std::vector<float> lp{nan, nan, nan, nan,  ninf, 0.0f, ninf, ninf};
    std::vector<int32_t> truth{0, 0};
    const std::vector<double> prior(C, std::log(0.25));
    const auto m = ta::evalVariable(lp.data(), 2, C, C, truth.data(), 1, prior);
    EXPECT_EQ(m.n, 2);
    EXPECT_DOUBLE_EQ(m.accuracy, 0.0);               // NaN is not a hit
    EXPECT_DOUBLE_EQ(m.mean_rank, (3 + 2) / 2.0);    // NaN: worst (3); −inf tied with 2 others: 1 + 1
    EXPECT_EQ(m.clamped, 2);
    // invalid traces are skipped
    const uint8_t valid[2] = {0, 1};
    EXPECT_EQ(ta::evalVariable(lp.data(), 2, C, C, truth.data(), 1, prior, valid).n, 1);
    // from ranks (top-K posteriors)
    const int32_t rank[2] = {0, 3};
    const float tl[2] = {-0.1f, -5.0f};
    const auto r = ta::evalRanks(rank, tl, 2, 1, C, truth.data(), prior);
    EXPECT_DOUBLE_EQ(r.accuracy, 0.5);
    EXPECT_DOUBLE_EQ(r.mean_rank, 1.5);
    EXPECT_NEAR(ta::chanceLog2Rank(1), 0.0, 1e-12);
    EXPECT_NEAR(ta::chanceLog2Rank(2), 0.5, 1e-12);
}

TEST(TaMetrics, GroupRankKeepsImpossibleClassesApart) {
    // Variable 0: 4 classes, two impossible. Variable 1: 2 classes.
    const float ninf = -std::numeric_limits<float>::infinity();
    std::vector<float> a{std::log(0.6f), std::log(0.4f), ninf, ninf}, b{std::log(0.7f), std::log(0.3f)};
    const std::vector<const float*> lp{a.data(), b.data()};
    const std::vector<int32_t> C{4, 2};
    for (int32_t y0 = 0; y0 < 2; y0++)
        for (int32_t y1 = 0; y1 < 2; y1++) {
            const std::vector<int32_t> tr{y0, y1};
            const ta::RankBounds r = ta::groupRank(lp, C, tr, 4000);
            const double exact = ta::exactLog2Rank(lp, C, tr);
            EXPECT_LE(r.lo, exact + 1e-9);
            EXPECT_GE(r.hi, exact - 1e-9);
            EXPECT_NEAR(r.est, exact, 1e-9);
        }
    // an impossible truth: below the 4 possible combinations, tied with 3 other impossible ones
    const ta::RankBounds r = ta::groupRank(lp, C, {2, 0}, 4000);
    EXPECT_NEAR(r.est, std::log2(4 + 1.5 + 1), 1e-9);
}

TEST(TaMetrics, TopKSkipsNonFiniteScores) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> s{1.0f, nan, 3.0f, std::numeric_limits<float>::infinity(), 2.0f};
    const auto k = ta::topK(s, 5, 1);
    EXPECT_EQ(k, (std::vector<int32_t>{2, 4, 0}));
}
