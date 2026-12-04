// The shared shifted-window read (trace_window.h), and the analyses that use
// it agreeing on which traces an alignment keeps.
#include <gtest/gtest.h>

#include "align.h"
#include "processing.h"
#include "snr.h"
#include "trace_window.h"
#include "trs_file.h"
#include "xcorr.h"

#include <random>

namespace {

constexpr int32_t kD = kAlignDiscardShift;

// Trace t, sample s holds 1000·t + s: every read shows where it came from.
struct Numbered {
    static constexpr int32_t kN = 6, kNS = 50;
    std::vector<float> x;
    TrsFile file;
    Numbered() : x(static_cast<size_t>(kN) * kNS) {
        for (int32_t t = 0; t < kN; t++)
            for (int32_t s = 0; s < kNS; s++) x[static_cast<size_t>(t) * kNS + s] = 1000.0f * t + s;
        EXPECT_TRUE(file.openFromArray(x.data(), kN, kNS, "numbered"));
    }
};

}  // namespace

TEST(TraceWindow, ShiftOfFollowsTheAlignmentsOwnTraces) {
    EXPECT_EQ(shiftOf({}, 7, 123), 0);                 // no alignment: every trace, unshifted
    const std::vector<int32_t> sh = {3, kD, -2};       // traces 10, 11, 12
    EXPECT_EQ(shiftOf(sh, 10, 10), 3);
    EXPECT_EQ(shiftOf(sh, 10, 11), std::nullopt);      // discarded
    EXPECT_EQ(shiftOf(sh, 10, 12), -2);
    EXPECT_EQ(shiftOf(sh, 10, 9), std::nullopt);       // before the alignment
    EXPECT_EQ(shiftOf(sh, 10, 13), std::nullopt);      // after it
    EXPECT_EQ(keptTraces(sh, 10, 8, 6), (std::vector<int32_t>{10, 12}));
    EXPECT_EQ(keptTraces({}, 0, 4, 3), (std::vector<int32_t>{4, 5, 6}));
}

TEST(TraceWindow, ReadsAreZeroOutsideWhatMayBeRead) {
    Numbered d;
    std::vector<float> out(10);
    // inside
    ASSERT_TRUE(readShiftedWindow(&d.file, 2, 5, 10, 0, 0, out.data()));
    for (int i = 0; i < 10; i++) EXPECT_EQ(out[i], 2005 + i);
    // a negative start: zeros, then the trace from sample 0
    ASSERT_TRUE(readShiftedWindow(&d.file, 1, -3, 10, 0, 0, out.data()));
    for (int i = 0; i < 10; i++) EXPECT_EQ(out[i], i < 3 ? 0.0f : 1000.0f + (i - 3));
    // past the end
    ASSERT_TRUE(readShiftedWindow(&d.file, 1, 45, 10, 0, 0, out.data()));
    for (int i = 0; i < 10; i++) EXPECT_EQ(out[i], i < 5 ? 1045.0f + i : 0.0f);
    // entirely outside: all zero, and not a failure
    std::fill(out.begin(), out.end(), 7.0f);
    ASSERT_TRUE(readShiftedWindow(&d.file, 1, 80, 10, 0, 0, out.data()));
    for (float v : out) EXPECT_EQ(v, 0.0f);
    // a tile's bounds: a shift doesn't pull in the next tile
    ASSERT_TRUE(readShiftedWindow(&d.file, 0, 15, 10, 10, 20, out.data()));
    for (int i = 0; i < 10; i++) EXPECT_EQ(out[i], i < 5 ? 15.0f + i : 0.0f);
}

// A pipeline that grows the data and then shrinks it needs the peak, not the
// input or output length; run under ASan this would catch an overrun.
TEST(TraceWindow, LoadSizesTheBufferForTheLargestStage) {
    Numbered d;
    Pipeline pl;
    pl.push_back(std::make_shared<STFTMagnitudeTransform>(8, 1));   // 43 windows × 5 bins
    pl.push_back(std::make_shared<StrideResampleTransform>(16));
    const int64_t raw = 50;
    ASSERT_GT(peakCountForRaw(pl, raw), raw);
    std::vector<float> buf;
    int64_t n = 0;
    ASSERT_EQ(loadProcessedTrace(&d.file, pl, 3, 0, raw, {}, 0, 0, 0, buf, n), TraceLoad::Ok);
    EXPECT_EQ(n, processedCountForRaw(pl, raw));
    EXPECT_GE(static_cast<int64_t>(buf.size()), peakCountForRaw(pl, raw));
    EXPECT_EQ(loadProcessedTrace(&d.file, pl, 3, 0, raw, {0}, 0, 0, 0, buf, n), TraceLoad::Discarded);
}

// Traces the alignment doesn't cover are left out by every analysis: the
// cross-correlation as well as SNR (which now applies the alignment too).
TEST(TraceWindow, AnalysesLeaveOutTracesTheAlignmentDoesntCover) {
    const int32_t nt = 40, ns = 30;
    std::mt19937 rng(5);
    std::normal_distribution<float> g(0, 1);
    std::vector<float> x(static_cast<size_t>(nt) * ns);
    for (auto& v : x) v = g(rng);
    TrsFile f;
    ASSERT_TRUE(f.openFromArray(x.data(), nt, ns, "cover"));

    // An alignment of the first 30 traces, all unshifted.
    const std::vector<int32_t> first30(30, 0);
    XCorrResult part, whole;
    std::string err;
    ASSERT_TRUE(computeXCorr(&f, 0, nt, 0, 0, 1, XCorrMethod::Baseline, {}, first30, part, nullptr, err)) << err;
    ASSERT_TRUE(computeXCorr(&f, 0, 30, 0, 0, 1, XCorrMethod::Baseline, {}, {}, whole, nullptr, err)) << err;
    EXPECT_EQ(part.n_traces, 30);
    EXPECT_EQ(part.matrix, whole.matrix);

    std::vector<float> a, b;
    int64_t ta = 0, tb = 0;
    ASSERT_TRUE(computeStaticSNR(&f, {}, 0, nt, 0, ns, ns, nullptr, a, ta, err, ShiftedReads{first30, 0, 0, 0}));
    ASSERT_TRUE(computeStaticSNR(&f, {}, 0, 30, 0, ns, ns, nullptr, b, tb, err));
    EXPECT_EQ(ta, 30);
    EXPECT_EQ(a, b);
}

// SNR with the alignment applied sees the shifted samples.
TEST(TraceWindow, SnrAppliesTheShifts) {
    const int32_t nt = 20, ns = 40;
    std::vector<float> x(static_cast<size_t>(nt) * ns, 0.0f), y = x;
    std::vector<int32_t> shifts(nt);
    for (int32_t t = 0; t < nt; t++) {
        shifts[static_cast<size_t>(t)] = t % 5;
        for (int32_t s = 0; s < ns; s++) {
            const float v = 10.0f + static_cast<float>((s * 7 + t * 3) % 11);
            y[static_cast<size_t>(t) * ns + s] = v;                                  // aligned
            if (s + t % 5 < ns) x[static_cast<size_t>(t) * ns + s + t % 5] = v;      // jittered by t % 5
        }
    }
    TrsFile fx, fy;
    ASSERT_TRUE(fx.openFromArray(x.data(), nt, ns, "jittered"));
    ASSERT_TRUE(fy.openFromArray(y.data(), nt, ns, "aligned"));
    std::vector<float> a, b;
    int64_t ta = 0, tb = 0;
    std::string err;
    ASSERT_TRUE(computeStaticSNR(&fx, {}, 0, nt, 0, 30, 30, nullptr, a, ta, err, ShiftedReads{shifts, 0, 0, 0}));
    ASSERT_TRUE(computeStaticSNR(&fy, {}, 0, nt, 0, 30, 30, nullptr, b, tb, err));
    ASSERT_EQ(a.size(), b.size());
    for (size_t i = 0; i < a.size(); i++) EXPECT_FLOAT_EQ(a[i], b[i]) << i;
}

// The aligned preview pads with the mean of what was read, not zeros.
TEST(TraceWindow, MeanPadFillsTheEdgesWithTheMean) {
    Numbered d;
    std::vector<float> out(10);
    ASSERT_TRUE(readShiftedWindow(&d.file, 1, -2, 10, 0, 0, out.data(), true));
    // read 1000..1007 (8 samples), mean 1003.5
    EXPECT_EQ(out[0], 1003.5f);
    EXPECT_EQ(out[1], 1003.5f);
    for (int i = 2; i < 10; i++) EXPECT_EQ(out[i], 1000.0f + (i - 2));
    ASSERT_TRUE(readShiftedWindow(&d.file, 1, 45, 10, 0, 0, out.data(), true));
    for (int i = 5; i < 10; i++) EXPECT_EQ(out[i], 1047.0f);   // mean of 1045..1049
}

TEST(TraceWindow, ReadInParallelHandsTheTracesOverInOrder) {
    // Each row says which trace it is; use() must see 0, 1, 2, ... whatever
    // order the workers finished in, with the status load() gave.
    for (int threads : {1, 4}) {
        for (int32_t n : {0, 1, 7, 1000}) {
            std::vector<int32_t> seen;
            const bool ok = readInParallel(n, 3, threads,
                [](int, int32_t k, float* row) -> int64_t {
                    row[0] = static_cast<float>(k); row[1] = row[2] = -1.0f;
                    return k % 3;
                },
                [&](int32_t k, int64_t status, const float* row) {
                    EXPECT_EQ(row[0], static_cast<float>(k));
                    EXPECT_EQ(status, k % 3);
                    seen.push_back(k);
                    return true;
                });
            EXPECT_TRUE(ok);
            ASSERT_EQ(static_cast<int32_t>(seen.size()), n) << threads << " threads";
            for (int32_t k = 0; k < n; k++) EXPECT_EQ(seen[static_cast<size_t>(k)], k);
        }
    }
}

TEST(TraceWindow, ReadInParallelStopsWhenAskedTo) {
    int32_t used = 0;
    EXPECT_FALSE(readInParallel(1000, 1, 4, [](int, int32_t, float*) -> int64_t { return 0; },
                                [&](int32_t k, int64_t, const float*) { used++; return k < 10; }));
    EXPECT_EQ(used, 11);
    // A cancel from progress, before the first batch: nothing is used.
    used = 0;
    EXPECT_FALSE(readInParallel(1000, 1, 4, [](int, int32_t, float*) -> int64_t { return 0; },
                                [&](int32_t, int64_t, const float*) { used++; return true; },
                                [](int32_t, int32_t) { return false; }));
    EXPECT_EQ(used, 0);
}

TEST(TraceWindow, ReadInParallelRunsEachPipelineCopyOnItsOwnThread) {
    // A stage with state (a moving average) on every thread: the rows match
    // what one thread with one copy gives.
    TrsFile f;
    const int32_t n = 200;
    const int32_t ns = 500;
    std::vector<float> data(static_cast<size_t>(n * ns));
    std::mt19937 rng(3);
    std::normal_distribution<float> g;
    for (float& v : data) v = g(rng);
    ASSERT_TRUE(f.openFromArray(data.data(), n, ns));
    const Pipeline pl{std::make_shared<MovingAverageTransform>(9)};
    std::vector<float> one(static_cast<size_t>(n * ns)), many(static_cast<size_t>(n * ns));
    for (auto [threads, out] : {std::pair{1, &one}, std::pair{4, &many}}) {
        auto pls = pipelinePerThread(pl, threads);
        ASSERT_EQ(static_cast<int>(pls.size()), threads);
        ASSERT_TRUE(readInParallel(n, peakCountForRaw(pl, ns), threads,
            [&](int tid, int32_t k, float* row) -> int64_t {
                int64_t n_out = 0;
                loadProcessedTrace(&f, pls[static_cast<size_t>(tid)], k, 0, ns, {}, 0, 0, 0, row, n_out);
                return n_out;
            },
            [&](int32_t k, int64_t n_out, const float* row) {
                EXPECT_EQ(n_out, ns);
                std::copy(row, row + ns, out->begin() + k * ns);
                return true;
            }));
    }
    EXPECT_EQ(one, many);
}

TEST(SampleBlocks, AFilterStartsEarlyToSettle) {
    const BlockSpan none = blockSpan({}, 10000, 10000, 5000, 100);
    EXPECT_EQ(none.margin, 0);
    EXPECT_EQ(none.raw_start, 5000);
    EXPECT_EQ(none.raw_len, 100);
    const Pipeline ma = {std::make_shared<MovingAverageTransform>(8)};
    const BlockSpan b = blockSpan(ma, 10000, 10000, 5000, 100);
    EXPECT_EQ(b.margin, 4096);
    EXPECT_EQ(b.raw_start, 5000 - 4096);
    EXPECT_EQ(b.raw_len, 4096 + 100);
    // The first block has nothing before it.
    EXPECT_EQ(blockSpan(ma, 10000, 10000, 0, 100).margin, 0);
}

TEST(SampleBlocks, AWholeTraceStageRefusesMoreThanOneBlock) {
    int64_t n_blocks = 0;
    std::string err;
    EXPECT_TRUE(planSampleBlocks({}, 10, 100, 30, n_blocks, err));
    EXPECT_EQ(n_blocks, 4);
    const Pipeline fft = {std::make_shared<FFTMagnitudeTransform>()};
    EXPECT_TRUE(planSampleBlocks(fft, 10, 100, 100, n_blocks, err));
    EXPECT_EQ(n_blocks, 1);
    EXPECT_FALSE(planSampleBlocks(fft, 10, 100, 30, n_blocks, err));
    EXPECT_NE(err.find("at most 30 samples"), std::string::npos) << err;
}

TEST(SampleBlocks, RowsComeShiftedAndDiscardedRowsAreZero) {
    Numbered f;
    const std::vector<int32_t> shifts = {1, 0, kD, 0, -15, 0};
    const BlockSpan span = blockSpan({}, 20, 20, 5, 4);
    std::vector<float> rows(3 * 4, -1.0f);
    std::vector<TraceLoad> loads;
    int64_t last_done = 0;
    ASSERT_TRUE(loadBlockRows(&f.file, {}, {0, 2, 4}, 10, span, 4, ShiftedReads{shifts, 0, 0, 0},
                              rows.data(), [&](int64_t done) { last_done = done; return true; }, &loads));
    EXPECT_EQ(last_done, 3);
    EXPECT_EQ(rows, (std::vector<float>{16, 17, 18, 19, 0, 0, 0, 0, 4000, 4001, 4002, 4003}));
    EXPECT_EQ(loads, (std::vector<TraceLoad>{TraceLoad::Ok, TraceLoad::Discarded, TraceLoad::Ok}));
}

TEST(TraceWindow, ShiftsForRangeSlicesByFileTrace) {
    const std::vector<int32_t> sh = {1, 2, 3, 4};   // traces 10..13
    int32_t outside = 0;
    EXPECT_EQ(shiftsForRange(sh, 10, 9, 6, &outside),
              (std::vector<int32_t>{kD, 1, 2, 3, 4, kD}));
    EXPECT_EQ(outside, 2);
    EXPECT_EQ(shiftsForRange(sh, 10, 12, 2), (std::vector<int32_t>{3, 4}));
    EXPECT_TRUE(shiftsForRange({}, 0, 0, 5).empty());
}

TEST(TraceWindow, ShiftsForRangeCoversTheRunsOwnTraces) {
    const std::vector<int32_t> sh = {1, 2, 3};   // traces 10..12
    int32_t outside = 0;
    EXPECT_EQ(shiftsForRange(sh, 10, 9, 5, &outside), (std::vector<int32_t>{kD, 1, 2, 3, kD}));
    EXPECT_EQ(outside, 2);
    EXPECT_TRUE(shiftsForRange({}, 0, 0, 4).empty());
}
