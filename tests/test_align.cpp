#include <gtest/gtest.h>
#include "support/trs_test.h"
#include "align.h"
#include "processing.h"
#include "trs_file.h"

#include <cmath>
#include <memory>
#include <vector>

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// Build a single-impulse trace: all zeros except 1.0 at (base_pos + offsets[t]).
// mem must outlive the TrsFile.
static void makeImpulseDataset(TrsFile& file, std::vector<float>& mem,
                                int n_traces, int n_samples, int base_pos,
                                const std::vector<int>& offsets) {
    mem.assign(static_cast<size_t>(n_traces) * n_samples, 0.f);
    for (int t = 0; t < n_traces; ++t) {
        int pos = base_pos + offsets[static_cast<size_t>(t)];
        if (pos >= 0 && pos < n_samples)
            mem[static_cast<size_t>(t) * n_samples + pos] = 1.0f;
    }
    file.openFromArray(mem.data(), n_traces, n_samples);
}

// Build a triangular-bump trace centred at (base_pos + offsets[t]).
static void makeTriangleDataset(TrsFile& file, std::vector<float>& mem,
                                 int n_traces, int n_samples, int base_pos,
                                 const std::vector<int>& offsets, int width) {
    mem.assign(static_cast<size_t>(n_traces) * n_samples, 0.f);
    for (int t = 0; t < n_traces; ++t) {
        int centre = base_pos + offsets[static_cast<size_t>(t)];
        for (int s = 0; s < n_samples; ++s) {
            int d = std::abs(s - centre);
            if (d < width)
                mem[static_cast<size_t>(t) * n_samples + s] =
                    1.0f - static_cast<float>(d) / width;
        }
    }
    file.openFromArray(mem.data(), n_traces, n_samples);
}

// ---------------------------------------------------------------------------
// alignByPeak — basic correctness
// ---------------------------------------------------------------------------

TEST(AlignByPeak, KnownShifts) {
    const int NT = 5, NS = 40, BASE = 10;
    std::vector<int> offsets = {0, 10, -10, 5, -5};
    TrsFile f;
    std::vector<float> mem;
    makeImpulseDataset(f, mem, NT, NS, BASE, offsets);

    AlignResult res;
    std::string err;
    bool ok = alignByPeak(&f, {}, 0, NT, 0, 1, 0, NS, 15, true, res, trs_test::noProgress, err);
    ASSERT_TRUE(ok) << err;
    ASSERT_EQ(static_cast<int>(res.shifts.size()), NT);

    EXPECT_EQ(res.shifts[0], 0);
    for (int t = 1; t < NT; ++t)
        EXPECT_EQ(res.shifts[static_cast<size_t>(t)], offsets[static_cast<size_t>(t)]);
}

TEST(AlignByPeak, IdenticalTracesZeroShift) {
    const int NT = 6, NS = 32;
    std::vector<int> offsets(NT, 0);
    TrsFile f;
    std::vector<float> mem;
    makeImpulseDataset(f, mem, NT, NS, 15, offsets);

    AlignResult res;
    std::string err;
    bool ok = alignByPeak(&f, {}, 0, NT, 0, 1, 0, NS, 10, true, res, trs_test::noProgress, err);
    ASSERT_TRUE(ok) << err;
    for (int t = 0; t < NT; ++t)
        EXPECT_EQ(res.shifts[static_cast<size_t>(t)], 0);
}

// ---------------------------------------------------------------------------
// alignByPeak — non-zero ref_trace_offset
// ---------------------------------------------------------------------------

TEST(AlignByPeak, NonZeroRefTrace) {
    const int NT = 4, NS = 30, BASE = 10;
    std::vector<int> offsets = {5, 0, -3, 7};  // ref = trace 1
    TrsFile f;
    std::vector<float> mem;
    makeImpulseDataset(f, mem, NT, NS, BASE, offsets);

    AlignResult res;
    std::string err;
    bool ok = alignByPeak(&f, {}, 0, NT, 1, 1, 0, NS, 10, true, res, trs_test::noProgress, err);
    ASSERT_TRUE(ok) << err;
    ASSERT_EQ(static_cast<int>(res.shifts.size()), NT);

    EXPECT_EQ(res.shifts[1], 0);
    EXPECT_EQ(res.shifts[0], offsets[0] - offsets[1]);
    EXPECT_EQ(res.shifts[2], offsets[2] - offsets[1]);
    EXPECT_EQ(res.shifts[3], offsets[3] - offsets[1]);
}

// ---------------------------------------------------------------------------
// alignByPeak — ref_trace_offset out of range → error
// ---------------------------------------------------------------------------

TEST(AlignByPeak, RefTraceOutOfRangeError) {
    const int NT = 5, NS = 20;
    std::vector<int> offsets(NT, 0);
    TrsFile f;
    std::vector<float> mem;
    makeImpulseDataset(f, mem, NT, NS, 10, offsets);

    AlignResult res;
    std::string err;
    bool ok = alignByPeak(&f, {}, 0, NT, NT, 1, 0, NS, 5, true, res, trs_test::noProgress, err);
    EXPECT_FALSE(ok);
    EXPECT_FALSE(err.empty());
}

// ---------------------------------------------------------------------------
// alignByPeak — averaged reference (ref_trace_count > 1)
// ---------------------------------------------------------------------------

// With ref_trace_count == 1 the reference is trace ref_trace_offset alone.
// With ref_trace_count > 1 it's the elementwise average of that many
// consecutive traces starting there — for impulse data that means the
// averaged "peak" moves toward wherever the *majority* of those traces'
// impulses sit, even away from ref_trace_offset's own position. This picks
// offsets where trace 0 alone and traces 0-2 averaged disagree about where
// the tallest point is, and checks a downstream trace's recovered shift
// reflects whichever reference was actually used — i.e. the averaging sum
// in loadProcessedAveraged() is really being applied, not a no-op.
TEST(AlignByPeak, AveragedReferenceShiftsPeakToMajority) {
    const int NT = 4, NS = 40, BASE = 15;
    // trace 0 @ BASE, traces 1-2 @ BASE+4 (outvote trace 0 in the average),
    // trace 3 @ BASE+9 is just along for the ride to show the effect.
    std::vector<int> offsets = {0, 4, 4, 9};
    TrsFile f;
    std::vector<float> mem;
    makeImpulseDataset(f, mem, NT, NS, BASE, offsets);

    // ref_trace_count = 1: reference is trace 0 alone, peak at BASE.
    {
        AlignResult res;
        std::string err;
        bool ok = alignByPeak(&f, {}, 0, NT, /*ref_off=*/0, /*ref_count=*/1,
                              0, NS, 20, true, res, trs_test::noProgress, err);
        ASSERT_TRUE(ok) << err;
        EXPECT_EQ(res.shifts[0], 0);   // ref trace itself: hardcoded shift 0
        EXPECT_EQ(res.shifts[3], 9);   // BASE+9 vs reference peak BASE
    }

    // ref_trace_count = 3: reference is avg(trace0, trace1, trace2) — traces
    // 1-2's shared position (BASE+4) outweighs trace 0's own (BASE), so the
    // averaged peak lands at BASE+4, not BASE.
    {
        AlignResult res;
        std::string err;
        bool ok = alignByPeak(&f, {}, 0, NT, /*ref_off=*/0, /*ref_count=*/3,
                              0, NS, 20, true, res, trs_test::noProgress, err);
        ASSERT_TRUE(ok) << err;
        // No automatic shift-0 shortcut once averaging more than one trace —
        // trace 0 is searched like any other and comes back negative (its
        // own peak now sits *behind* the averaged reference).
        EXPECT_EQ(res.shifts[0], -4);
        EXPECT_EQ(res.shifts[1], 0);
        EXPECT_EQ(res.shifts[2], 0);
        EXPECT_EQ(res.shifts[3], 5);   // BASE+9 vs averaged peak BASE+4
    }
}

// ---------------------------------------------------------------------------
// alignByXCorr — basic correctness
// ---------------------------------------------------------------------------

TEST(AlignByXCorr, KnownShifts) {
    // Traces have 120 samples, bump centred at 60 with ±5/±3 shifts.
    // Reference region [40, 40+40) = [40, 80): well inside trace bounds so the
    // search window [40-10, 80+10) = [30, 90) fits without clamping.
    const int NT = 5, NS = 120, BASE = 60;
    std::vector<int> offsets = {0, 5, -5, 3, -3};
    TrsFile f;
    std::vector<float> mem;
    makeTriangleDataset(f, mem, NT, NS, BASE, offsets, 10);

    AlignResult res;
    std::string err;
    bool ok = alignByXCorr(&f, {}, 0, NT, 0, 1, /*ref_first=*/40, /*ref_num=*/40, 10,
                           -2.0f, res, trs_test::noProgress, err);
    ASSERT_TRUE(ok) << err;
    ASSERT_EQ(static_cast<int>(res.shifts.size()), NT);

    EXPECT_EQ(res.shifts[0], 0);
    for (int t = 1; t < NT; ++t)
        EXPECT_EQ(res.shifts[static_cast<size_t>(t)], offsets[static_cast<size_t>(t)]);
}

TEST(AlignByXCorr, IdenticalTracesZeroShift) {
    const int NT = 6, NS = 80;
    std::vector<int> offsets(NT, 0);
    TrsFile f;
    std::vector<float> mem;
    makeTriangleDataset(f, mem, NT, NS, 40, offsets, 8);

    AlignResult res;
    std::string err;
    // Reference region [20, 60): well inside trace, leaving room for ±5 search
    bool ok = alignByXCorr(&f, {}, 0, NT, 0, 1, 20, 40, 5, -2.0f, res, trs_test::noProgress, err);
    ASSERT_TRUE(ok) << err;
    for (int t = 0; t < NT; ++t)
        EXPECT_EQ(res.shifts[static_cast<size_t>(t)], 0);
}

// When the traces being averaged into the reference are already at the same
// true position, averaging more of them doesn't change the resulting
// alignment — their average is exactly the same triangle shape, so this
// should reproduce AlignByXCorr.KnownShifts's results exactly. A sanity
// check that loadProcessedAveraged()'s sum isn't scaling/distorting the
// template in a way that shifts the match, for the realistic case this
// feature targets (reducing noise across traces that share a true position).
TEST(AlignByXCorr, AveragedReferenceOfIdenticalTracesUnaffected) {
    const int NT = 5, NS = 120, BASE = 60;
    std::vector<int> offsets = {0, 0, 0, 5, -5};   // traces 0-2 share BASE
    TrsFile f;
    std::vector<float> mem;
    makeTriangleDataset(f, mem, NT, NS, BASE, offsets, 10);

    AlignResult res;
    std::string err;
    bool ok = alignByXCorr(&f, {}, 0, NT, /*ref_off=*/0, /*ref_count=*/3,
                           /*ref_first=*/40, /*ref_num=*/40, 10, -2.0f,
                           res, trs_test::noProgress, err);
    ASSERT_TRUE(ok) << err;
    ASSERT_EQ(static_cast<int>(res.shifts.size()), NT);
    for (int t = 0; t < NT; ++t)
        EXPECT_EQ(res.shifts[static_cast<size_t>(t)], offsets[static_cast<size_t>(t)]);
}

// Enough traces that the adaptive batch size actually grows past its initial
// value mid-run (small traces => sub-millisecond batches => it doubles toward
// the cap). Guards the batch loop's bookkeeping: a stale size used for the
// increment instead of the computed batch_end would silently skip or
// re-process traces, which small-NT tests can't catch because they never
// leave a batch size of 1.
TEST(AlignByXCorr, AdaptiveBatchingCoversEveryTrace) {
    const int NT = 300, NS = 120, BASE = 60;
    std::vector<int> offsets(NT);
    for (int t = 0; t < NT; ++t) offsets[static_cast<size_t>(t)] = (t % 11) - 5;  // -5..+5
    TrsFile f;
    std::vector<float> mem;
    makeTriangleDataset(f, mem, NT, NS, BASE, offsets, 10);

    AlignResult res;
    std::string err;
    bool ok = alignByXCorr(&f, {}, 0, NT, /*ref_off=*/0, /*ref_count=*/1,
                           /*ref_first=*/40, /*ref_num=*/40, 10, -2.0f,
                           res, trs_test::noProgress, err);
    ASSERT_TRUE(ok) << err;
    ASSERT_EQ(static_cast<int>(res.shifts.size()), NT);
    // Every trace — not just the ones in the first batch — must carry its own
    // correct shift relative to trace 0's offset.
    for (int t = 0; t < NT; ++t)
        EXPECT_EQ(res.shifts[static_cast<size_t>(t)],
                  offsets[static_cast<size_t>(t)] - offsets[0]) << "trace " << t;
}

// ---------------------------------------------------------------------------
// Cancellation — should not crash
// ---------------------------------------------------------------------------

// A trace that can't be read (here: past the file's last) is dropped, not
// aligned on a buffer of zeros.
TEST(AlignByPeak, AnUnreadableTraceIsDiscarded) {
    const int NT = 4, NS = 40;
    TrsFile f;
    std::vector<float> mem;
    makeImpulseDataset(f, mem, NT, NS, 10, {0, 2, -2, 1});
    AlignResult res;
    std::string err;
    ASSERT_TRUE(alignByPeak(&f, {}, 0, NT + 2, 0, 1, 0, NS, 8, false, res, trs_test::noProgress, err)) << err;
    ASSERT_EQ(res.shifts.size(), size_t(NT + 2));
    EXPECT_EQ(res.shifts[1], 2);
    EXPECT_EQ(res.shifts[NT], kAlignDiscardShift);
    EXPECT_EQ(res.shifts[NT + 1], kAlignDiscardShift);
}

TEST(AlignByXCorr, AnUnreadableTraceIsDiscardedWithoutAThreshold) {
    const int NT = 4, NS = 120;
    TrsFile f;
    std::vector<float> mem;
    makeTriangleDataset(f, mem, NT, NS, 60, {0, 5, -5, 3}, 10);
    AlignResult res;
    std::string err;
    ASSERT_TRUE(alignByXCorr(&f, {}, 0, NT + 1, 0, 1, 40, 40, 10, -2.0f, res, trs_test::noProgress, err)) << err;
    EXPECT_EQ(res.shifts[1], 5);
    EXPECT_EQ(res.shifts[NT], kAlignDiscardShift);
    EXPECT_FLOAT_EQ(res.scores[NT], -1.0f);
}

TEST(AlignByPeak, CancellationNoCrash) {
    const int NT = 10, NS = 40;
    std::vector<int> offsets(NT, 0);
    TrsFile f;
    std::vector<float> mem;
    makeImpulseDataset(f, mem, NT, NS, 15, offsets);

    int calls = 0;
    auto cancel = [&](int, int) -> bool { return ++calls > 2; };

    AlignResult res;
    std::string err;
    alignByPeak(&f, {}, 0, NT, 0, 1, 0, NS, 5, true, res, cancel, err);
    // No assertion — just verify no crash/hang
}

// ---------------------------------------------------------------------------
// Processing pipeline is applied before searching
// ---------------------------------------------------------------------------

// Signed-max peak search on a trough (negative bump): without the pipeline,
// the flat zero baseline is the signed max everywhere, so every trace
// "aligns" to shift 0. Running the same data through an AbsTransform first
// turns the trough into the tallest positive feature, so the search should
// recover the true offsets — proving the pipeline stage actually ran.
TEST(AlignByPeak, PipelineAppliedBeforeSearch) {
    const int NT = 4, NS = 120, BASE = 60, WIDTH = 10;
    std::vector<int> offsets = {0, 5, -5, 3};
    std::vector<float> mem(static_cast<size_t>(NT) * NS, 0.f);
    for (int t = 0; t < NT; ++t) {
        int centre = BASE + offsets[static_cast<size_t>(t)];
        for (int s = 0; s < NS; ++s) {
            int d = std::abs(s - centre);
            if (d < WIDTH)
                mem[static_cast<size_t>(t) * NS + s] =
                    -(1.0f - static_cast<float>(d) / WIDTH);
        }
    }
    TrsFile f;
    f.openFromArray(mem.data(), NT, NS);

    // Without a pipeline, signed-max search can't see the (negative) trough.
    {
        AlignResult res;
        std::string err;
        bool ok = alignByPeak(&f, {}, 0, NT, 0, 1, 0, NS, 15, /*use_abs=*/false,
                              res, trs_test::noProgress, err);
        ASSERT_TRUE(ok) << err;
        for (int t = 1; t < NT; ++t)
            EXPECT_NE(res.shifts[static_cast<size_t>(t)], offsets[static_cast<size_t>(t)]);
    }

    // With AbsTransform in the pipeline, the trough becomes the visible peak.
    {
        std::vector<std::shared_ptr<ITransform>> pipeline = {
            std::make_shared<AbsTransform>()
        };
        AlignResult res;
        std::string err;
        bool ok = alignByPeak(&f, pipeline, 0, NT, 0, 1, 0, NS, 15, /*use_abs=*/false,
                              res, trs_test::noProgress, err);
        ASSERT_TRUE(ok) << err;
        EXPECT_EQ(res.shifts[0], 0);
        for (int t = 1; t < NT; ++t)
            EXPECT_EQ(res.shifts[static_cast<size_t>(t)], offsets[static_cast<size_t>(t)]);
    }
}

// A pipeline stage that shortens the buffer (decimation) still works: found
// positions are rescaled from the decimated domain back to raw samples, so
// shifts come out close to the true offsets (within the decimation factor's
// rounding resolution) instead of being rejected outright.
TEST(AlignByPeak, DecimatingPipelineRescalesShifts) {
    const int NT = 4, NS = 200, BASE = 100, WIDTH = 15;
    std::vector<int> offsets = {0, 10, -10, 5};
    TrsFile f;
    std::vector<float> mem;
    makeTriangleDataset(f, mem, NT, NS, BASE, offsets, WIDTH);

    const int window = 5;
    std::vector<std::shared_ptr<ITransform>> pipeline = {
        std::make_shared<WindowResampleTransform>(window)
    };
    AlignResult res;
    std::string err;
    bool ok = alignByPeak(&f, pipeline, 0, NT, 0, 1, 0, NS, 30, /*use_abs=*/true,
                          res, trs_test::noProgress, err);
    ASSERT_TRUE(ok) << err;
    EXPECT_EQ(res.shifts[0], 0);
    for (int t = 1; t < NT; ++t)
        EXPECT_NEAR(res.shifts[static_cast<size_t>(t)],
                    offsets[static_cast<size_t>(t)], window);
}

TEST(AlignByXCorr, DecimatingPipelineRescalesShifts) {
    const int NT = 4, NS = 200, BASE = 100, WIDTH = 20;
    std::vector<int> offsets = {0, 10, -10, 5};
    TrsFile f;
    std::vector<float> mem;
    makeTriangleDataset(f, mem, NT, NS, BASE, offsets, WIDTH);

    const int window = 4;
    std::vector<std::shared_ptr<ITransform>> pipeline = {
        std::make_shared<WindowResampleTransform>(window)
    };
    AlignResult res;
    std::string err;
    bool ok = alignByXCorr(&f, pipeline, 0, NT, 0, 1, /*ref_first=*/60, /*ref_num=*/80,
                           30, -2.0f, res, trs_test::noProgress, err);
    ASSERT_TRUE(ok) << err;
    EXPECT_EQ(res.shifts[0], 0);
    for (int t = 1; t < NT; ++t)
        EXPECT_NEAR(res.shifts[static_cast<size_t>(t)],
                    offsets[static_cast<size_t>(t)], window);
}

// ---------------------------------------------------------------------------
// min_correlation threshold: traces with a poor match get discarded
// ---------------------------------------------------------------------------

TEST(AlignByXCorr, ScoresAndThresholdDiscardsPoorMatches) {
    // Traces 0-2 have the usual triangle bump (good match to the reference);
    // trace 3 is left flat/all-zero — a constant patch has zero variance, so
    // its NCC against any window is exactly 0.0 (see the ref_norm>0 && sq>0
    // guard in align.cpp), well below a 0.5 threshold.
    const int NT = 4, NS = 120, BASE = 60;
    std::vector<int> offsets = {0, 5, -5, 0};
    TrsFile f;
    std::vector<float> mem;
    makeTriangleDataset(f, mem, NT, NS, BASE, offsets, 10);
    std::fill(mem.begin() + 3 * NS, mem.begin() + 4 * NS, 0.0f);  // flatten trace 3
    f.openFromArray(mem.data(), NT, NS);

    AlignResult res;
    std::string err;
    // No threshold: every trace (including the flat one) gets a real shift.
    bool ok = alignByXCorr(&f, {}, 0, NT, 0, 1, 40, 40, 10, -2.0f, res, trs_test::noProgress, err);
    ASSERT_TRUE(ok) << err;
    ASSERT_EQ(static_cast<int>(res.scores.size()), NT);
    EXPECT_FLOAT_EQ(res.scores[0], 1.0f);          // reference always scores 1.0
    EXPECT_GT(res.scores[1], 0.9f);                // clean triangle match
    EXPECT_FLOAT_EQ(res.scores[3], 0.0f);           // flat trace: zero-variance patch
    for (int t = 0; t < NT; ++t)
        EXPECT_NE(res.shifts[static_cast<size_t>(t)], kAlignDiscardShift);

    // With threshold 0.5: only the flat trace should be discarded.
    ok = alignByXCorr(&f, {}, 0, NT, 0, 1, 40, 40, 10, 0.5f, res, trs_test::noProgress, err);
    ASSERT_TRUE(ok) << err;
    EXPECT_NE(res.shifts[0], kAlignDiscardShift);
    EXPECT_NE(res.shifts[1], kAlignDiscardShift);
    EXPECT_NE(res.shifts[2], kAlignDiscardShift);
    EXPECT_EQ(res.shifts[3], kAlignDiscardShift);
    // The score is still reported even though the trace was discarded.
    EXPECT_FLOAT_EQ(res.scores[3], 0.0f);
}

// ---------------------------------------------------------------------------
// A pipeline stage that *expands* the sample count (STFT with heavy window
// overlap) must not overflow the internal load buffer. Regression test for a
// crash: loadProcessed() used to size its buffer to the raw sample count
// only, so an expanding transform (out_n > count) wrote past the end of it.
// ---------------------------------------------------------------------------

TEST(AlignByPeak, ExpandingStftPipelineDoesNotCrash) {
    const int NT = 4, NS = 200, BASE = 100;
    std::vector<int> offsets = {0, 5, -5, 3};
    TrsFile f;
    std::vector<float> mem;
    makeTriangleDataset(f, mem, NT, NS, BASE, offsets, 10);

    // window=64, hop=4 → heavy overlap → transformedCount(40) and
    // transformedCount(any small search window) are both >> the raw input.
    std::vector<std::shared_ptr<ITransform>> pipeline = {
        std::make_shared<STFTMagnitudeTransform>(
            64, 4, STFTMagnitudeTransform::Window::Hann)
    };

    AlignResult res;
    std::string err;
    bool ok = alignByPeak(&f, pipeline, 0, NT, 0, 1, 60, 80, 15, true,
                          res, trs_test::noProgress, err);
    // Whether or not the region is large enough for the STFT window, the
    // important thing is that it doesn't corrupt memory / crash.
    if (ok) EXPECT_EQ(static_cast<int>(res.shifts.size()), NT);
}

TEST(AlignByXCorr, ExpandingStftPipelineDoesNotCrash) {
    const int NT = 4, NS = 200, BASE = 100;
    std::vector<int> offsets = {0, 5, -5, 3};
    TrsFile f;
    std::vector<float> mem;
    makeTriangleDataset(f, mem, NT, NS, BASE, offsets, 10);

    std::vector<std::shared_ptr<ITransform>> pipeline = {
        std::make_shared<STFTMagnitudeTransform>(
            64, 4, STFTMagnitudeTransform::Window::Hann)
    };

    AlignResult res;
    std::string err;
    bool ok = alignByXCorr(&f, pipeline, 0, NT, 0, 1, 60, 80, 15, -2.0f,
                           res, trs_test::noProgress, err);
    if (ok) EXPECT_EQ(static_cast<int>(res.shifts.size()), NT);
}

// ---------------------------------------------------------------------------
// The stored alignment's core (alignment_state.h)
// ---------------------------------------------------------------------------

#include "alignment_state.h"
#include "chain.h"

TEST(AlignmentState, SliceATileOutOfFlattenedShifts) {
    // 3 traces × 2 tiles of 10 samples: [trace * 2 + tile]
    const std::vector<int32_t> flat = {1, 2, 3, 4, 5, 6};
    const auto t1 = sliceAlignmentTile(flat, 10, 20, 1, 0, 20);
    EXPECT_EQ(t1.shifts, (std::vector<int32_t>{2, 4, 6}));
    EXPECT_EQ(t1.first_sample, 10);
    EXPECT_EQ(t1.n_samples, 10);
    EXPECT_EQ(sliceAlignmentTile(flat, 10, 20, 9, 0, 20).shifts, t1.shifts);   // clamped to the last tile
    const auto whole = sliceAlignmentTile(flat, 0, 20, 1, 3, 7);               // untiled: as it is
    EXPECT_EQ(whole.shifts, flat);
    EXPECT_EQ(whole.first_sample, 3);
    EXPECT_EQ(whole.n_samples, 7);
    EXPECT_TRUE(sliceAlignmentTile({1, 2, 3}, 10, 20, 0, 0, 20).shifts.empty());   // doesn't fit 2 tiles
}

TEST(AlignmentState, CropRangeIsWhatEveryKeptTraceFills) {
    const std::vector<int32_t> sh = {2, -3, kAlignDiscardShift};   // traces 10, 11, 12
    int64_t start = 0, len = 0;
    std::string err;
    ASSERT_TRUE(cropRangeForShifts(sh, 10, 10, 3, 50, start, len, err)) << err;
    EXPECT_EQ(start, 3);          // trace 11 reads from start - 3
    EXPECT_EQ(start + len, 48);   // trace 10 reads up to end + 2
    ASSERT_TRUE(cropRangeForShifts(sh, 10, 0, 11, 50, start, len, err));   // only trace 10 in range
    EXPECT_EQ(start, 0);
    EXPECT_EQ(len, 48);
    EXPECT_FALSE(cropRangeForShifts(sh, 10, 12, 5, 50, start, len, err));  // nothing kept
    EXPECT_FALSE(cropRangeForShifts({30, -30}, 0, 0, 2, 50, start, len, err));   // too far apart
}

// The Align dialog and the Chain step both run this: the same shifts as
// calling the aligner directly, tiled when asked.
TEST(AlignmentState, RunAlignStepUntiledAndTiled) {
    const int NT = 4, NS = 40;
    const std::vector<int> a = {0, 3, -2, 4}, b = {0, -4, 1, 2};   // the shift in each half
    std::vector<float> mem(static_cast<size_t>(NT) * NS, 0.f);
    for (int t = 0; t < NT; t++) {
        mem[static_cast<size_t>(t) * NS + 10 + a[static_cast<size_t>(t)]] = 1.f;
        mem[static_cast<size_t>(t) * NS + 30 + b[static_cast<size_t>(t)]] = 1.f;
    }
    TrsFile f;
    ASSERT_TRUE(f.openFromArray(mem.data(), NT, NS));

    ChainStep s;
    s.kind = ChainStep::Kind::Align;
    s.align_method = 0;
    s.first_trace = 0;
    s.trace_count = NT;
    s.ref_first = 0;
    s.ref_len = 20;
    s.search_half = 6;
    AlignResult res;
    std::string err;
    ASSERT_TRUE(runAlignStep(&f, {}, s, res, trs_test::noProgress, err)) << err;
    for (int t = 0; t < NT; t++) EXPECT_EQ(res.shifts[static_cast<size_t>(t)], a[static_cast<size_t>(t)]) << t;

    s.align_tile_size = 20;
    ASSERT_TRUE(runAlignStep(&f, {}, s, res, trs_test::noProgress, err)) << err;
    ASSERT_EQ(res.shifts.size(), static_cast<size_t>(NT * 2));
    for (int t = 0; t < NT; t++) {
        EXPECT_EQ(res.shifts[static_cast<size_t>(t * 2)], a[static_cast<size_t>(t)]) << t;
        EXPECT_EQ(res.shifts[static_cast<size_t>(t * 2 + 1)], b[static_cast<size_t>(t)]) << t;
    }

    s.align_tile_size = 7;   // doesn't divide 40
    EXPECT_FALSE(runAlignStep(&f, {}, s, res, trs_test::noProgress, err));
    s.align_tile_size = 0;
    s.ref_offset = NT;       // outside the range
    EXPECT_FALSE(runAlignStep(&f, {}, s, res, trs_test::noProgress, err));
    s.ref_offset = 0;
    EXPECT_FALSE(runAlignStep(&f, {}, s, res, [](int, int) { return false; }, err));
    EXPECT_EQ(err, "Cancelled.");
}

TEST(Align, KeptTraceCount) {
    EXPECT_EQ(keptTraceCount({}), 0);
    EXPECT_EQ(keptTraceCount({0, kAlignDiscardShift, -3, kAlignDiscardShift, 7}), 3);
}

// What an analysis reads with the tab's alignment: nothing of it when it is
// off (in particular not a tile's bounds: those would zero every sample
// outside the tile), one tile's shifts and bounds when tiled.
TEST(TraceAlignmentReads, OffMeansNoShiftsAndTheWholeTrace) {
    TraceAlignment al;
    al.first_trace = 3;
    al.first_sample = 0;
    al.n_samples = 100;
    al.tile_size = 50;                      // 2 tiles of 50 samples
    al.shifts = {1, 2, 3, 4};               // 2 traces × 2 tiles
    const ShiftedReads off = al.reads(false, 1, 100);
    EXPECT_TRUE(off.shifts.empty());
    EXPECT_LE(off.read_hi, off.read_lo);    // the whole trace

    const ShiftedReads on = al.reads(true, 1, 100);
    EXPECT_EQ(on.shifts, (std::vector<int32_t>{2, 4}));
    EXPECT_EQ(on.shifts_first_trace, 3);
    EXPECT_EQ(on.read_lo, 50);
    EXPECT_EQ(on.read_hi, 100);

    al.tile_size = 0;                       // untiled: shifts, whole trace
    al.shifts = {7, 8};
    const ShiftedReads flat = al.reads(true, 0, 100);
    EXPECT_EQ(flat.shifts, (std::vector<int32_t>{7, 8}));
    EXPECT_LE(flat.read_hi, flat.read_lo);
}
