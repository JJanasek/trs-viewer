// The shared dialog pieces of gui_common.h, built offscreen.

#include <gtest/gtest.h>

#include "gui_common.h"

#include <QApplication>

#include <memory>

namespace {

struct Dialog {
    QWidget w;
    QFormLayout* fl = new QFormLayout(&w);
    RangeFields range;
    explicit Dialog(int32_t traces = 100, int64_t samples = 1000) {
        TrsHeader h;
        h.num_traces = traces;
        h.num_samples = static_cast<int32_t>(samples);
        range = addRangeFields(fl, h, 1);
    }
};

TraceAlignment untiled() {
    TraceAlignment al;
    al.shifts = {1, 2, kAlignDiscardShift, 4};
    al.first_trace = 10;
    al.first_sample = 100;
    al.n_samples = 200;
    return al;
}

TraceAlignment tiled() {
    TraceAlignment al;
    al.shifts.assign(4 * 2, 0);   // 4 traces × 2 tiles of 500
    al.first_trace = 20;
    al.first_sample = 0;
    al.n_samples = 1000;
    al.tile_size = 500;
    al.baked_tile = 1;
    return al;
}

}  // namespace

TEST(AlignmentGroup, NoAlignmentIsOffAndDisabled) {
    Dialog d;
    const AlignmentGroup g = addAlignmentGroup(d.fl, TraceAlignment{}, 1000, d.range.first, d.range.count);
    EXPECT_FALSE(g.apply->isChecked());
    EXPECT_FALSE(g.apply->isEnabled());
    EXPECT_EQ(g.tile, nullptr);
    EXPECT_EQ(g.crop, nullptr);
    EXPECT_EQ(d.range.first->value(), 0);
}

TEST(AlignmentGroup, FillsTheAlignedTracesAndSamples) {
    Dialog d;
    AlignmentGroupOptions opt;
    opt.s_first = d.range.s_first;
    opt.s_count = d.range.s_count;
    const AlignmentGroup g = addAlignmentGroup(d.fl, untiled(), 1000, d.range.first, d.range.count, opt);
    EXPECT_TRUE(g.apply->isChecked());
    EXPECT_EQ(d.range.first->value(), 10);
    EXPECT_EQ(d.range.count->value(), 4);
    EXPECT_EQ(d.range.s_first->value(), 100);
    EXPECT_EQ(d.range.s_count->value(), 200);
    EXPECT_TRUE(g.apply->toolTip().contains("1 of those are marked discarded"));
    // A starting point, not a lock: narrowing it sticks until ticked again.
    d.range.count->setValue(2);
    g.apply->setChecked(false);
    EXPECT_EQ(d.range.count->value(), 2);
    g.apply->setChecked(true);
    EXPECT_EQ(d.range.count->value(), 4);
}

TEST(AlignmentGroup, LeavesTheTracesAloneWhenAsked) {
    Dialog d;
    AlignmentGroupOptions opt;
    opt.seed_traces = false;
    addAlignmentGroup(d.fl, untiled(), 1000, d.range.first, d.range.count, opt);
    EXPECT_EQ(d.range.first->value(), 0);
    EXPECT_EQ(d.range.count->value(), 100);
}

TEST(AlignmentGroup, TiledPicksATileAndItsWindow) {
    Dialog d;
    AlignmentGroupOptions opt;
    opt.s_first = d.range.s_first;
    opt.s_count = d.range.s_count;
    const AlignmentGroup g = addAlignmentGroup(d.fl, tiled(), 1000, d.range.first, d.range.count, opt);
    ASSERT_NE(g.tile, nullptr);
    EXPECT_EQ(g.tile_index(), 1);          // the tile the view shows
    EXPECT_EQ(d.range.first->value(), 20);
    EXPECT_EQ(d.range.count->value(), 4);  // traces, not shifts
    EXPECT_EQ(d.range.s_first->value(), 500);
    EXPECT_EQ(d.range.s_count->value(), 500);
    g.tile->setValue(0);
    EXPECT_EQ(d.range.s_first->value(), 0);
    EXPECT_EQ(g.crop, nullptr);
}

TEST(AlignmentGroup, TiledCanBeRefused) {
    Dialog d;
    AlignmentGroupOptions opt;
    opt.allow_tiled = false;
    const AlignmentGroup g = addAlignmentGroup(d.fl, tiled(), 1000, d.range.first, d.range.count, opt);
    EXPECT_FALSE(g.apply->isChecked());
    EXPECT_FALSE(g.apply->isEnabled());
    EXPECT_EQ(g.tile, nullptr);
    EXPECT_TRUE(g.apply->toolTip().contains("tiling"));
}

TEST(AlignmentGroup, CropOnlyWhenAskedAndFollowsApply) {
    Dialog plain;
    EXPECT_EQ(addAlignmentGroup(plain.fl, untiled(), 1000, plain.range.first, plain.range.count).crop, nullptr);
    Dialog d;
    AlignmentGroupOptions opt;
    opt.crop = true;
    const AlignmentGroup g = addAlignmentGroup(d.fl, untiled(), 1000, d.range.first, d.range.count, opt);
    ASSERT_NE(g.crop, nullptr);
    EXPECT_TRUE(g.crop->isEnabled());
    g.apply->setChecked(false);
    EXPECT_FALSE(g.crop->isEnabled());
}

TEST(AlignmentGroup, FillsFromTheAlignmentAsItIsNow) {
    Dialog d;
    auto now = std::make_shared<TraceAlignment>(untiled());
    AlignmentGroupOptions opt;
    opt.current = [now]() { return *now; };
    const AlignmentGroup g = addAlignmentGroup(d.fl, untiled(), 1000, d.range.first, d.range.count, opt);
    now->first_trace = 30;
    g.apply->setChecked(false);
    g.apply->setChecked(true);
    EXPECT_EQ(d.range.first->value(), 30);
}

TEST(TableToCsv, QuotesWhatNeedsIt) {
    QTableWidget t(2, 2);
    t.setHorizontalHeaderLabels({"name", "value, raw"});
    t.setItem(0, 0, new QTableWidgetItem("ldr r3, [r1]"));
    t.setItem(0, 1, new QTableWidgetItem("say \"hi\""));
    t.setItem(1, 0, new QTableWidgetItem("two\nlines"));   // (1, 1) left empty
    EXPECT_EQ(tableToCsv(&t), "name,\"value, raw\"\n\"ldr r3, [r1]\",\"say \"\"hi\"\"\"\n\"two\nlines\",\n");
    EXPECT_EQ(tableToCsv(&t, false, '\t'), "ldr r3, [r1]\t\"say \"\"hi\"\"\"\n\"two\nlines\"\t\n");
}

int main(int argc, char** argv) {
    qputenv("QT_QPA_PLATFORM", "offscreen");
    QApplication app(argc, argv);
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
