#include <gtest/gtest.h>
#include "snr.h"

#include <cmath>
#include <vector>

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// Add a constant trace (all samples equal to `value`) to class `label`.
static void addConstantTrace(SNRAccumulator& acc, int label,
                              float value, int n_samples) {
    std::vector<float> t(static_cast<size_t>(n_samples), value);
    acc.addTrace(label, t.data(), n_samples);
}

// ---------------------------------------------------------------------------
// Insufficient data → compute() returns false
// ---------------------------------------------------------------------------

TEST(SNRAccumulator, NoDataReturnsError) {
    SNRAccumulator acc(10, 2);
    std::vector<float> out;
    std::string err;
    EXPECT_FALSE(acc.compute(out, err));
    EXPECT_FALSE(err.empty());
}

TEST(SNRAccumulator, OnlyOneClassPopulatedReturnsError) {
    SNRAccumulator acc(4, 3);
    // Only class 0 has traces (and only 1, which is also insufficient)
    addConstantTrace(acc, 0, 1.f, 4);
    std::vector<float> out;
    std::string err;
    EXPECT_FALSE(acc.compute(out, err));
}

TEST(SNRAccumulator, SingleTracePerClassReturnsError) {
    // Welch-style: need >= 2 traces per active class
    SNRAccumulator acc(4, 2);
    addConstantTrace(acc, 0, 0.f, 4);
    addConstantTrace(acc, 1, 1.f, 4);
    std::vector<float> out;
    std::string err;
    EXPECT_FALSE(acc.compute(out, err));
}

// ---------------------------------------------------------------------------
// Label out of range: silently ignored, no crash
// ---------------------------------------------------------------------------

TEST(SNRAccumulator, LabelOutOfRangeIgnored) {
    SNRAccumulator acc(4, 2);
    std::vector<float> t = {1.f, 2.f, 3.f, 4.f};
    // Labels 2 and -1 are out of [0, 2)
    acc.addTrace(2,  t.data(), 4);
    acc.addTrace(-1, t.data(), 4);
    // Still need valid data to avoid error in compute
    for (int i = 0; i < 3; ++i) addConstantTrace(acc, 0, 0.f, 4);
    for (int i = 0; i < 3; ++i) addConstantTrace(acc, 1, 1.f, 4);
    std::vector<float> out;
    std::string err;
    EXPECT_TRUE(acc.compute(out, err)) << err;
}

// ---------------------------------------------------------------------------
// Basic correctness: 2 classes with known values → expected SNR
// ---------------------------------------------------------------------------
//
//  Class 0 (10 traces, single sample):
//    values = [0.0, 0.1, -0.1, 0.0, 0.0, 0.1, -0.1, 0.0, 0.05, -0.05]
//    mean   = 0.0
//    var    = (Σ x² - n·mean²) / (n-1) = 0.045 / 9 = 0.005
//
//  Class 1 (10 traces, single sample):
//    values = [1.0, 1.1, 0.9, 1.0, 1.0, 1.1, 0.9, 1.0, 1.05, 0.95]
//    mean   = 1.0
//    var    = (Σ(x-1)² ) / 9 = 0.045 / 9 = 0.005
//
//  grand_mean = 0.5
//  signal = (10*(0-0.5)² + 10*(1-0.5)²) / 20 = 0.25
//  noise  = (10*0.005 + 10*0.005) / 20        = 0.005
//  SNR    = 0.25 / 0.005 = 50.0
// ---------------------------------------------------------------------------

TEST(SNRAccumulator, BasicTwoClassCorrectness) {
    const int N_SAMPLES = 1;
    SNRAccumulator acc(N_SAMPLES, 2);

    const std::vector<float> class0 = {0.f, .1f, -.1f, 0.f, 0.f, .1f, -.1f, 0.f, .05f, -.05f};
    const std::vector<float> class1 = {1.f, 1.1f, .9f, 1.f, 1.f, 1.1f, .9f, 1.f, 1.05f, .95f};

    for (float v : class0) acc.addTrace(0, &v, 1);
    for (float v : class1) acc.addTrace(1, &v, 1);

    std::vector<float> out;
    std::string err;
    ASSERT_TRUE(acc.compute(out, err)) << err;
    ASSERT_EQ(out.size(), 1u);
    EXPECT_NEAR(out[0], 50.f, 2.f);  // generous tolerance for float arithmetic
}

// A class of one trace adds to the signal but has no variance: it must not
// dilute the noise. Class 0: {0, 2} (var 2), class 1: {4, 6} (var 2),
// class 2: {10} alone. Mean 22/5 = 4.4; signal = (2*3.4² + 2*0.6² + 5.6²)/5
// = 11.04; noise = (2*2 + 2*2)/4 = 2 (not 8/5), so SNR = 5.52.
TEST(SNRAccumulator, SingletonClassDoesNotDiluteTheNoise) {
    SNRAccumulator acc(1, 3);
    for (float v : {0.f, 2.f}) acc.addTrace(0, &v, 1);
    for (float v : {4.f, 6.f}) acc.addTrace(1, &v, 1);
    const float lone = 10.f;
    acc.addTrace(2, &lone, 1);
    std::vector<float> out;
    std::string err;
    ASSERT_TRUE(acc.compute(out, err)) << err;
    EXPECT_NEAR(out[0], 5.52f, 1e-4f);
}

// ---------------------------------------------------------------------------
// Zero within-class variance → noise = 0 → SNR = 0 (not infinite)
// ---------------------------------------------------------------------------

TEST(SNRAccumulator, ZeroNoiseGivesZeroSNR) {
    SNRAccumulator acc(1, 2);
    // Class 0: all exactly 0.0
    for (int i = 0; i < 5; ++i) addConstantTrace(acc, 0, 0.f, 1);
    // Class 1: all exactly 1.0
    for (int i = 0; i < 5; ++i) addConstantTrace(acc, 1, 1.f, 1);

    std::vector<float> out;
    std::string err;
    ASSERT_TRUE(acc.compute(out, err)) << err;
    ASSERT_EQ(out.size(), 1u);
    EXPECT_FLOAT_EQ(out[0], 0.f);  // noise = 0 → SNR clamped to 0
}

// ---------------------------------------------------------------------------
// Multiple samples per trace
// ---------------------------------------------------------------------------

TEST(SNRAccumulator, MultiSample) {
    const int N = 4;
    SNRAccumulator acc(N, 2);

    // Class 0: mean = 0 at every sample
    for (int i = 0; i < 4; ++i) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        v[i % N] = 0.1f * (i + 1);  // add small variance
        acc.addTrace(0, v, N);
    }
    // Class 1: mean = 1 at every sample
    for (int i = 0; i < 4; ++i) {
        float v[4] = {1.f, 1.f, 1.f, 1.f};
        v[i % N] += 0.1f * (i + 1);
        acc.addTrace(1, v, N);
    }

    std::vector<float> out;
    std::string err;
    ASSERT_TRUE(acc.compute(out, err)) << err;
    ASSERT_EQ(out.size(), static_cast<size_t>(N));
    // All SNR values should be > 0 since the classes differ in mean
    for (float v : out) EXPECT_GE(v, 0.f);
}

// ---------------------------------------------------------------------------
// Counting helpers
// ---------------------------------------------------------------------------

TEST(SNRAccumulator, CountingMethods) {
    SNRAccumulator acc(2, 3);
    EXPECT_EQ(acc.totalTraces(), 0);

    std::vector<float> t = {0.f, 0.f};
    acc.addTrace(0, t.data(), 2);
    acc.addTrace(0, t.data(), 2);
    acc.addTrace(1, t.data(), 2);

    EXPECT_EQ(acc.countClass(0), 2);
    EXPECT_EQ(acc.countClass(1), 1);
    EXPECT_EQ(acc.countClass(2), 0);
    EXPECT_EQ(acc.totalTraces(), 3);
}

// ---------------------------------------------------------------------------
// Whole runs over a trace file (computeSNR / computeStaticSNR): what
// Analyze › SNR and Static SNR compute, without the GUI.
// ---------------------------------------------------------------------------
#include "processing.h"
#include "trs_file.h"

#include <algorithm>
#include <random>

namespace {

// 400 traces of 64 samples of noise. Sample 20 carries the Hamming weight of
// the trace's data byte 1; every sample has an offset of 5.
struct SnrRunFixture {
    static constexpr int32_t kN = 400, kNS = 64, kLeakAt = 20;
    TrsFile file;
    SnrRunFixture() {
        std::mt19937 rng(7);
        std::normal_distribution<float> noise(0.0f, 0.1f);
        std::vector<float> x(static_cast<size_t>(kN) * kNS);
        std::vector<uint8_t> d(static_cast<size_t>(kN) * 2);
        for (int32_t t = 0; t < kN; t++) {
            const uint8_t byte = static_cast<uint8_t>(rng() & 0xFF);
            d[static_cast<size_t>(t) * 2 + 1] = byte;
            for (int32_t s = 0; s < kNS; s++)
                x[static_cast<size_t>(t) * kNS + s] = 5.0f + noise(rng);
            x[static_cast<size_t>(t) * kNS + kLeakAt] += static_cast<float>(__builtin_popcount(byte));
        }
        file.openFromArray(x.data(), kN, kNS, "snr", d.data(), 2);
    }
};

size_t peakOf(const std::vector<float>& c) {
    return static_cast<size_t>(std::max_element(c.begin(), c.end()) - c.begin());
}

}  // namespace

TEST(SnrRun, FindsTheSampleThatCarriesTheLabel) {
    SnrRunFixture f;
    std::vector<float> snr;
    int64_t total = 0;
    int32_t skipped = 0;
    std::string err;
    ASSERT_TRUE(computeSNR(&f.file, {}, 0, f.kN, 0, f.kNS, f.kNS, /*byte_idx=*/1,
                           /*use_hw=*/true, /*use_sbox=*/false, 0, 9, nullptr,
                           snr, total, skipped, err)) << err;
    EXPECT_EQ(total, f.kN);
    EXPECT_EQ(skipped, 0);
    ASSERT_EQ(snr.size(), static_cast<size_t>(f.kNS));
    EXPECT_EQ(peakOf(snr), static_cast<size_t>(f.kLeakAt));
    EXPECT_GT(snr[f.kLeakAt], 20.0f);
    EXPECT_LT(snr[0], 1.0f);
}

TEST(SnrRun, AppliesThePipelineAndTheSampleRange) {
    SnrRunFixture f;
    // Samples 16..47, then pairs averaged: the leak lands at (20 - 16) / 2.
    std::vector<std::shared_ptr<ITransform>> pipeline = {
        std::make_shared<WindowResampleTransform>(2, 0.0f)};
    const int64_t raw_ns = 32, out_ns = processedCountForRaw(pipeline, raw_ns);
    std::vector<float> snr;
    int64_t total = 0;
    int32_t skipped = 0;
    std::string err;
    ASSERT_TRUE(computeSNR(&f.file, pipeline, 0, f.kN, 16, raw_ns, out_ns, 1, true, false, 0, 9,
                           nullptr, snr, total, skipped, err)) << err;
    ASSERT_EQ(snr.size(), static_cast<size_t>(out_ns));
    EXPECT_EQ(peakOf(snr), 2u);
}

TEST(SnrRun, FailsWithoutTheByteAndStopsWhenCancelled) {
    SnrRunFixture f;
    std::vector<float> snr;
    int64_t total = 0;
    int32_t skipped = 0;
    std::string err;
    // Data byte 5 doesn't exist: every trace is skipped, so no class has traces.
    EXPECT_FALSE(computeSNR(&f.file, {}, 0, f.kN, 0, f.kNS, f.kNS, 5, true, false, 0, 9, nullptr,
                            snr, total, skipped, err));
    EXPECT_FALSE(err.empty());

    err.clear();
    EXPECT_FALSE(computeSNR(&f.file, {}, 0, f.kN, 0, f.kNS, f.kNS, 1, true, false, 0, 9,
                            [](int64_t done, int64_t) { return done < 10; },
                            snr, total, skipped, err));
    EXPECT_EQ(err, "Cancelled.");
}

TEST(SnrRun, StaticSnrIsMeanOverDeviation) {
    SnrRunFixture f;
    std::vector<float> snr;
    int64_t total = 0;
    std::string err;
    ASSERT_TRUE(computeStaticSNR(&f.file, {}, 0, f.kN, 0, f.kNS, f.kNS, nullptr, snr, total, err))
        << err;
    EXPECT_EQ(total, f.kN);
    ASSERT_EQ(snr.size(), static_cast<size_t>(f.kNS));
    // Offset 5 over noise 0.1: about 50. Where the label is added the
    // deviation is far larger, so the ratio drops.
    EXPECT_NEAR(snr[0], 50.0f, 8.0f);
    EXPECT_LT(snr[f.kLeakAt], 10.0f);

    EXPECT_FALSE(computeStaticSNR(&f.file, {}, 0, 1, 0, f.kNS, f.kNS, nullptr, snr, total, err));
}

// A pipeline that expands (STFT) and then shrinks (stride): the scratch
// buffer must hold the largest stage, not only the final count (ASan would
// see the overflow); a pipeline that leaves nothing is an error.
TEST(SnrRun, PipelinesThatExpandThenShrinkOrLeaveNothing) {
    SnrRunFixture f;
    std::vector<std::shared_ptr<ITransform>> pipeline = {
        std::make_shared<STFTMagnitudeTransform>(16, 4), std::make_shared<StrideResampleTransform>(4)};
    const int64_t raw_ns = f.kNS, out_ns = processedCountForRaw(pipeline, raw_ns);
    EXPECT_GT(peakCountForRaw(pipeline, raw_ns), std::max<int64_t>(raw_ns, out_ns));
    std::vector<float> snr;
    int64_t total = 0;
    int32_t skipped = 0;
    std::string err;
    ASSERT_TRUE(computeSNR(&f.file, pipeline, 0, f.kN, 0, raw_ns, out_ns, 1, true, false, 0, 9,
                           nullptr, snr, total, skipped, err)) << err;
    EXPECT_EQ(snr.size(), static_cast<size_t>(out_ns));
    ASSERT_TRUE(computeStaticSNR(&f.file, pipeline, 0, f.kN, 0, raw_ns, out_ns, nullptr, snr, total, err)) << err;
    EXPECT_EQ(snr.size(), static_cast<size_t>(out_ns));

    // One sample through a two-sample window: nothing comes out.
    const std::vector<std::shared_ptr<ITransform>> shrink = {std::make_shared<WindowResampleTransform>(2, 0.0f)};
    EXPECT_EQ(processedCountForRaw(shrink, 1), 0);
    EXPECT_FALSE(computeStaticSNR(&f.file, shrink, 0, f.kN, 0, 1, 0, nullptr, snr, total, err));
    EXPECT_NE(err.find("No samples"), std::string::npos) << err;
    EXPECT_FALSE(computeSNR(&f.file, shrink, 0, f.kN, 0, 1, 0, 1, true, false, 0, 9, nullptr,
                            snr, total, skipped, err));
}

TEST(SnrRun, SboxClassesArePermutedValuesButNotTheirWeights) {
    SnrRunFixture f;
    std::vector<float> plain, sbox, sbox_hw, hw;
    int64_t total = 0;
    int32_t skipped = 0;
    std::string err;
    // The S-box is a permutation of the 256 values: the classes are the same
    // sets of traces, so the SNR is the same.
    ASSERT_TRUE(computeSNR(&f.file, {}, 0, f.kN, 0, f.kNS, f.kNS, 1, false, false, 0, 256, nullptr,
                           plain, total, skipped, err)) << err;
    ASSERT_TRUE(computeSNR(&f.file, {}, 0, f.kN, 0, f.kNS, f.kNS, 1, false, true, 0x2B, 256, nullptr,
                           sbox, total, skipped, err)) << err;
    ASSERT_EQ(plain.size(), sbox.size());
    for (size_t s = 0; s < plain.size(); s++) EXPECT_FLOAT_EQ(plain[s], sbox[s]) << s;
    // The weight of S-box(byte ^ key) is not the weight the traces leak.
    ASSERT_TRUE(computeSNR(&f.file, {}, 0, f.kN, 0, f.kNS, f.kNS, 1, true, false, 0, 9, nullptr,
                           hw, total, skipped, err)) << err;
    ASSERT_TRUE(computeSNR(&f.file, {}, 0, f.kN, 0, f.kNS, f.kNS, 1, true, true, 0x2B, 9, nullptr,
                           sbox_hw, total, skipped, err)) << err;
    EXPECT_GT(hw[f.kLeakAt], 10.0f * sbox_hw[f.kLeakAt]);
}
