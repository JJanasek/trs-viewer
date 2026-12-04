// The Pattern editor's rules (modules/patterns/pattern_edit.h).
#include <gtest/gtest.h>
#include "pattern_edit.h"

#include <cmath>

namespace {
PatternUnits raw(int64_t ns) { return PatternUnits::make({}, ns, true); }
// Units of a ×10 Window Resample.
PatternUnits byTen(int64_t ns) {
    return PatternUnits::make({std::make_shared<WindowResampleTransform>(10, 0.0f)}, ns, true);
}
}  // namespace

TEST(PatternEdit, UnitsArePipelineSamplesOnlyWhenTheyDecimate) {
    EXPECT_FALSE(raw(1000).pipe);
    const PatternUnits u = byTen(1000);
    EXPECT_TRUE(u.pipe);
    EXPECT_EQ(u.step, 10);
    EXPECT_EQ(u.toDisplay(500), 50);
    EXPECT_EQ(u.rawStart(50), 500);
    EXPECT_EQ(u.searchShown(40), 4);
    EXPECT_FALSE(PatternUnits::make(u.pipeline, 1000, false).pipe);   // raw samples asked for
}

TEST(PatternEdit, EditsAreClampedOrderedAndInRawSamples) {
    PatternDef d;
    d.raw_start = 100; d.raw_end = 200; d.search_half = 20;
    EXPECT_TRUE(applyPatternEdit(d, PatternField::End, 5000, raw(1000)));
    EXPECT_EQ(d.raw_end, 1000);                                   // clamped to the trace
    EXPECT_TRUE(applyPatternEdit(d, PatternField::Start, 1200, raw(1000)));
    EXPECT_EQ(d.raw_start, 1000);                                 // clamped, then ordered:
    EXPECT_TRUE(applyPatternEdit(d, PatternField::Start, 50, raw(1000)));
    EXPECT_EQ(d.raw_start, 50);
    EXPECT_FALSE(applyPatternEdit(d, PatternField::Length, 2, raw(1000)));   // under 4 samples
    EXPECT_TRUE(applyPatternEdit(d, PatternField::Length, 30, raw(1000)));
    EXPECT_EQ(d.raw_end, 80);
    // In pipeline units the typed numbers are ×10.
    EXPECT_TRUE(applyPatternEdit(d, PatternField::Search, 7, byTen(1000)));
    EXPECT_EQ(d.search_half, 70);
    EXPECT_TRUE(applyPatternEdit(d, PatternField::End, 50, byTen(1000)));
    EXPECT_EQ(d.raw_end, 500);
    EXPECT_TRUE(applyPatternEdit(d, PatternField::Start, 20, byTen(1000)));
    EXPECT_EQ(d.raw_start, 200);
    EXPECT_FALSE(applyPatternEdit(d, PatternField::Start, 20, byTen(1000)));   // no change
}

TEST(PatternEdit, NewPatternDefaults) {
    PatternDef d;
    EXPECT_FALSE(newPattern(10, 12, 1, 1000, d));
    ASSERT_TRUE(newPattern(400, 200, 3, 1000, d));
    EXPECT_EQ(d.name, "P3");
    EXPECT_EQ(d.raw_start, 200);
    EXPECT_EQ(d.raw_end, 400);
    EXPECT_EQ(d.search_half, 50);          // a quarter of the length
    EXPECT_FLOAT_EQ(d.min_corr, 0.7f);
    ASSERT_TRUE(newPattern(0, 8, 1, 1000, d));
    EXPECT_EQ(d.search_half, 8);           // at least 8
}

TEST(PatternEdit, RepeatStopsAtTheEndOfTheTrace) {
    PatternDef base;
    base.name = "R"; base.raw_start = 0; base.raw_end = 100;
    const auto copies = repeatPattern(base, 20, 300, 1000);
    ASSERT_EQ(copies.size(), 3u);          // 300-400, 600-700, 900-1000
    EXPECT_EQ(copies[0].name, "R #2");
    EXPECT_EQ(copies[2].raw_start, 900);
    EXPECT_EQ(copies[2].raw_end, 1000);
}

TEST(PatternEdit, Verdict) {
    PatternResult r;
    EXPECT_EQ(judgePattern(r).text, "not aligned");
    r.aligned = true;
    r.shifts.assign(100, 0);
    r.discarded = 10;
    r.median_score = 0.84f;
    PatternVerdict v = judgePattern(r);
    EXPECT_EQ(v.text, "kept 90 / 100 (90%) · median r 0.84");
    EXPECT_EQ(v.level, PatternVerdict::Ok);
    r.at_limit = 11;
    EXPECT_EQ(judgePattern(r).level, PatternVerdict::Warn);
    r.at_limit = 0; r.discarded = 80;
    EXPECT_EQ(judgePattern(r).level, PatternVerdict::Bad);
}

TEST(PatternEdit, SearchInAlignedSamples) {
    PatternDef d;
    d.raw_start = 0; d.raw_end = 1000; d.search_half = 50;
    double step = 0;
    EXPECT_DOUBLE_EQ(searchInAlignedSamples(d, {}, &step), 50.0);
    EXPECT_DOUBLE_EQ(step, 1.0);
    EXPECT_DOUBLE_EQ(searchInAlignedSamples(d, {std::make_shared<WindowResampleTransform>(10, 0.0f)}, &step), 5.0);
    EXPECT_DOUBLE_EQ(step, 10.0);
}
