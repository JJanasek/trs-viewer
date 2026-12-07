// PlotWidget's instruction strip (InstructionTrack): drawn under the plot,
// a row of function calls above a row of instructions, coloured by kind or
// by leakage; a click reports the span under it, hovering bands the plot,
// and Left/Right step from the highlighted span.

#include <gtest/gtest.h>

#include "draw_on_plot.h"
#include "figure.h"
#include "plot_widget.h"

#include <QApplication>
#include <QImage>
#include <QKeyEvent>
#include <QMouseEvent>
#include <QToolTip>

#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>

namespace {

constexpr int kW = 800, kH = 400;
// PlotWidget's margins (plot_widget.h): left 65, right 12, top 12, bottom 36.
constexpr int kPlotLeft = 65, kPlotWidth = kW - 65 - 12;
// The strip (40 px, plot_widget.h) starts 3 px below the plot's last row:
// a 12 px function row, a 1 px gap, then the instruction row (21 px).
constexpr int kStripTop = 12 + (kH - 12 - 36 - 40) + 2;
constexpr int kFnRowY = kStripTop + 6;          // middle of the function row
constexpr int kInsRowY = kStripTop + 13 + 10;   // middle of the instruction row

std::unique_ptr<PlotWidget> makePlot(int n_instr, int n_samples = 1000,
                                     const std::function<void(InstructionTrack&)>& edit = {}) {
    auto pw = std::make_unique<PlotWidget>();
    pw->resize(kW, kH);
    pw->addTrace(std::make_shared<std::vector<float>>(static_cast<size_t>(n_samples), 1.0f), Qt::white, "c", true);
    pw->setViewRange(0, n_samples);
    auto t = std::make_shared<InstructionTrack>();
    t->palette = {QColor(255, 0, 0), QColor(0, 0, 255), QColor(0, 255, 0)};
    const double w = static_cast<double>(n_samples) / n_instr;
    for (int i = 0; i < n_instr; i++)
        t->instructions.push_back({i * w, (i + 1) * w, static_cast<uint32_t>(i), static_cast<uint16_t>(i % 2)});
    // Two function calls, each half of the samples.
    t->functions.push_back({0, n_samples / 2.0, 0, 2});
    t->functions.push_back({n_samples / 2.0, static_cast<double>(n_samples), static_cast<uint32_t>(n_instr / 2), 2});
    t->label = [](const InstructionTrack::Span& s, bool f) { return f ? QString("fn") : QString("i%1").arg(s.row); };
    if (edit) edit(*t);
    pw->setInstructionTrack(t);
    return pw;
}

int xOfSample(double s, int n_samples = 1000) {
    return kPlotLeft + static_cast<int>(s / n_samples * kPlotWidth);
}

struct Click { int row = -1; bool function = false; int count = 0; };

void moveTo(PlotWidget& pw, int x, int y, Qt::MouseButtons held = Qt::NoButton) {
    QMouseEvent move(QEvent::MouseMove, QPointF(x, y), pw.mapToGlobal(QPointF(x, y)),
                     Qt::NoButton, held, Qt::NoModifier);
    QApplication::sendEvent(&pw, &move);
}

struct Step { int delta = 0; bool function = false; int count = 0; };

Step pressKey(PlotWidget& pw, int key, Qt::KeyboardModifiers mods = Qt::NoModifier) {
    Step st;
    const auto conn = QObject::connect(&pw, &PlotWidget::instructionStep, [&st](int d, bool f) {
        st.delta = d; st.function = f; st.count++;
    });
    QKeyEvent ev(QEvent::KeyPress, key, mods);
    QApplication::sendEvent(&pw, &ev);
    QObject::disconnect(conn);
    return st;
}

bool isHot(const QColor& c) { return c.red() > 180 && c.green() < 120; }

Click clickAt(PlotWidget& pw, int x, int y) {
    Click c;
    const auto conn = QObject::connect(&pw, &PlotWidget::instructionClicked, [&c](int row, bool f) {
        c.row = row; c.function = f; c.count++;
    });
    QMouseEvent press(QEvent::MouseButtonPress, QPointF(x, y), pw.mapToGlobal(QPointF(x, y)),
                      Qt::LeftButton, Qt::LeftButton, Qt::NoModifier);
    QApplication::sendEvent(&pw, &press);
    QObject::disconnect(conn);
    return c;
}

}  // namespace

TEST(InstructionTrack, DrawsFunctionsAboveInstructions) {
    auto pw = makePlot(10);
    const QImage img = pw->grab().toImage();
    // Instruction 0 is red, instruction 1 blue (palette 0 / 1), the calls above them green.
    const QColor c0 = img.pixelColor(xOfSample(50), kInsRowY);
    const QColor c1 = img.pixelColor(xOfSample(150), kInsRowY);
    const QColor f = img.pixelColor(xOfSample(150), kFnRowY);
    EXPECT_GT(c0.red(), 200);
    EXPECT_LT(c0.blue(), 60);
    EXPECT_GT(c1.blue(), 200);
    EXPECT_LT(c1.red(), 60);
    EXPECT_GT(f.green(), 200);
    EXPECT_LT(f.red(), 60);
}

TEST(InstructionTrack, ZoomedOutInstructionRowStillClicksInstructions) {
    auto pw = makePlot(1000);   // 1000 instructions on 723 px: one column per pixel
    const Click k = clickAt(*pw, xOfSample(750), kInsRowY);
    EXPECT_EQ(k.count, 1);
    EXPECT_FALSE(k.function);
    EXPECT_NEAR(k.row, 750, 2);
    const Click f = clickAt(*pw, xOfSample(750), kFnRowY);
    EXPECT_EQ(f.count, 1);
    EXPECT_TRUE(f.function);
    EXPECT_EQ(f.row, 500);   // the second call starts at instruction 500
}

TEST(InstructionTrack, OnlyFunctionsFillsTheStrip) {
    auto pw = makePlot(10, 1000, [](InstructionTrack& t) { t.instructions.clear(); });
    const Click k = clickAt(*pw, xOfSample(750), kInsRowY);
    EXPECT_EQ(k.count, 1);
    EXPECT_TRUE(k.function);
    EXPECT_EQ(k.row, 5);
    EXPECT_GT(pw->grab().toImage().pixelColor(xOfSample(250), kInsRowY).green(), 200);
}

TEST(InstructionTrack, ClickReportsTheInstruction) {
    auto pw = makePlot(10);
    const Click k = clickAt(*pw, xOfSample(350), kInsRowY);
    EXPECT_EQ(k.count, 1);
    EXPECT_FALSE(k.function);
    EXPECT_EQ(k.row, 3);
}

TEST(InstructionTrack, FollowsTheView) {
    auto pw = makePlot(10);
    pw->setViewRange(500, 1000);   // instruction 5 now starts at the left edge
    const Click k = clickAt(*pw, kPlotLeft + 10, kInsRowY);
    EXPECT_EQ(k.row, 5);
}

TEST(InstructionTrack, ClickOnThePlotIsNotAStripClick) {
    auto pw = makePlot(10);
    const Click k = clickAt(*pw, xOfSample(350), 100);
    EXPECT_EQ(k.count, 0);
}

TEST(InstructionTrack, RemovedLeavesNoStrip) {
    auto pw = makePlot(10);
    pw->setInstructionTrack(nullptr);
    const Click k = clickAt(*pw, xOfSample(350), kInsRowY);
    EXPECT_EQ(k.count, 0);
}

TEST(InstructionTrack, HoverBandsThePlot) {
    auto pw = makePlot(10);
    const QImage before = pw->grab().toImage();
    moveTo(*pw, xOfSample(350), kInsRowY);
    const QImage after = pw->grab().toImage();
    EXPECT_NE(before.pixel(xOfSample(350), 100), after.pixel(xOfSample(350), 100));
    EXPECT_EQ(before.pixel(xOfSample(750), 100), after.pixel(xOfSample(750), 100));
    EXPECT_EQ(pw->cursor().shape(), Qt::PointingHandCursor);
}

// A curve value at x belongs to the instruction at x - value_lag: hovering
// an instruction bands the part of the curve that holds its values.
TEST(InstructionTrack, HoverBandFollowsTheValueLag) {
    auto pw = makePlot(10, 1000, [](InstructionTrack& t) { t.value_lag = 100; });
    const QImage before = pw->grab().toImage();
    moveTo(*pw, xOfSample(350), kInsRowY);   // instruction 3, samples 300-400
    const QImage after = pw->grab().toImage();
    EXPECT_EQ(before.pixel(xOfSample(350), 100), after.pixel(xOfSample(350), 100));
    EXPECT_NE(before.pixel(xOfSample(450), 100), after.pixel(xOfSample(450), 100));
}

// The highlight band is on the curve; the strip outlines the instruction its
// values belong to, value_lag earlier, as it would without a lag.
TEST(InstructionTrack, HighlightOutlineFollowsTheValueLag) {
    auto lagged = makePlot(10, 1000, [](InstructionTrack& t) { t.value_lag = 100; });
    lagged->setHighlightBand(400, 500);
    auto plain = makePlot(10);
    plain->setHighlightBand(300, 400);
    const QImage a = lagged->grab().toImage(), b = plain->grab().toImage();
    for (int y : {kFnRowY, kInsRowY - 9, kInsRowY, kInsRowY + 9})
        for (int x = kPlotLeft; x < kPlotLeft + kPlotWidth; x++)
            ASSERT_EQ(a.pixel(x, y), b.pixel(x, y)) << "x " << x << " y " << y;
    // Across the plot the band is where the values are.
    EXPECT_NE(a.pixel(xOfSample(450), 100), b.pixel(xOfSample(450), 100));
    EXPECT_NE(a.pixel(xOfSample(350), 100), b.pixel(xOfSample(350), 100));
}

TEST(InstructionTrack, LeaveClearsHover) {
    auto pw = makePlot(10);
    const QImage before = pw->grab().toImage();
    moveTo(*pw, xOfSample(350), kInsRowY);
    QEvent leave(QEvent::Leave);
    QApplication::sendEvent(pw.get(), &leave);
    EXPECT_EQ(before, pw->grab().toImage());
    EXPECT_NE(pw->cursor().shape(), Qt::PointingHandCursor);
}

TEST(InstructionTrack, MovingOffTheStripRestoresTheModeCursor) {
    auto pw = makePlot(10);
    pw->setMode(InteractionMode::Measure);
    moveTo(*pw, xOfSample(350), kInsRowY);
    EXPECT_EQ(pw->cursor().shape(), Qt::PointingHandCursor);
    moveTo(*pw, xOfSample(350), 100);
    EXPECT_EQ(pw->cursor().shape(), Qt::CrossCursor);
}

TEST(InstructionTrack, HoverWhileDraggingDoesNothing) {
    auto pw = makePlot(10);
    const QImage before = pw->grab().toImage();
    moveTo(*pw, xOfSample(350), kInsRowY, Qt::LeftButton);
    EXPECT_EQ(before, pw->grab().toImage());
    EXPECT_NE(pw->cursor().shape(), Qt::PointingHandCursor);
}

TEST(InstructionTrack, ArrowKeysStepOnlyWithASelection) {
    auto pw = makePlot(10);
    EXPECT_EQ(pressKey(*pw, Qt::Key_Right).count, 0);
    pw->setHighlightBand(300, 400);
    const Step r = pressKey(*pw, Qt::Key_Right);
    EXPECT_EQ(r.count, 1);
    EXPECT_EQ(r.delta, 1);
    EXPECT_FALSE(r.function);
    const Step l = pressKey(*pw, Qt::Key_Left, Qt::ShiftModifier);
    EXPECT_EQ(l.count, 1);
    EXPECT_EQ(l.delta, -1);
    EXPECT_TRUE(l.function);
    pw->setInstructionTrack(nullptr);
    EXPECT_EQ(pressKey(*pw, Qt::Key_Right).count, 0);
}

TEST(InstructionTrack, AltArrowsStepToTheSiblingIteration) {
    auto pw = makePlot(10);
    int delta = 0, count = 0;
    QObject::connect(pw.get(), &PlotWidget::instructionSibling, [&](int d) { delta = d; count++; });
    // Not a plain step: Alt+arrow goes to the same code in another iteration.
    EXPECT_EQ(pressKey(*pw, Qt::Key_Right, Qt::AltModifier).count, 0);
    EXPECT_EQ(count, 1);
    EXPECT_EQ(delta, 1);
    pw->setHighlightBand(300, 400);
    EXPECT_EQ(pressKey(*pw, Qt::Key_Left, Qt::AltModifier).count, 0);
    EXPECT_EQ(count, 2);
    EXPECT_EQ(delta, -1);
    pw->setInstructionTrack(nullptr);
    pressKey(*pw, Qt::Key_Right, Qt::AltModifier);
    EXPECT_EQ(count, 2);
}

TEST(InstructionTrack, HeatColoursInstructions) {
    auto pw = makePlot(10, 1000, [](InstructionTrack& t) {
        t.heat.assign(10, 0.0f);
        t.heat[3] = 10;
        t.heat_lo = 4.5f;
        t.heat_hi = 10;
    });
    const QImage img = pw->grab().toImage();
    EXPECT_TRUE(isHot(img.pixelColor(xOfSample(350), kInsRowY)));
    EXPECT_LT(img.pixelColor(xOfSample(150), kInsRowY).saturation(), 60);   // cold: dim grey
    // No heat for the calls: they keep their kind colour.
    EXPECT_GT(img.pixelColor(xOfSample(150), kFnRowY).green(), 200);
}

TEST(InstructionTrack, HeatMaxPoolsWhenZoomedOut) {
    // 3000 instructions on 723 px. The column at sample 500 holds 1500 (at
    // its centre) to 1502; only 1502 is hot, so only pooling shows it.
    auto heated = [](InstructionTrack& t) {
        t.heat.assign(t.instructions.size(), 0.0f);
        t.heat[1502] = 10;
        t.heat_lo = 4.5f;
        t.heat_hi = 10;
    };
    auto pw = makePlot(3000, 1000, heated);
    EXPECT_TRUE(isHot(pw->grab().toImage().pixelColor(xOfSample(500), kInsRowY)));
    auto kind = makePlot(3000);
    const QColor c = kind->grab().toImage().pixelColor(xOfSample(500), kInsRowY);
    EXPECT_GT(c.red(), 200);   // instruction 1500: palette 0, red
    EXPECT_LT(c.blue(), 60);
}

// The pooled column shows instruction 1502's heat, so hover and click pick
// 1502, not 1500 at the column centre. By kind they pick the centre.
TEST(InstructionTrack, HeatPoolPicksTheHottestSpan) {
    int hovered = -1;
    auto heated = [&hovered](InstructionTrack& t) {
        t.heat.assign(t.instructions.size(), 0.0f);
        t.heat[1502] = 10;
        t.heat_lo = 4.5f;
        t.heat_hi = 10;
        t.tooltip = [&hovered](const InstructionTrack::Span& s, bool) {
            hovered = static_cast<int>(s.row);
            return QString("i%1").arg(s.row);
        };
    };
    auto pw = makePlot(3000, 1000, heated);
    const Click k = clickAt(*pw, xOfSample(500), kInsRowY);
    EXPECT_EQ(k.count, 1);
    EXPECT_FALSE(k.function);
    EXPECT_EQ(k.row, 1502);
    moveTo(*pw, xOfSample(500), kInsRowY);
    EXPECT_EQ(hovered, 1502);

    // A column with no heat at all (NaN) picks the span at its centre.
    auto nan = makePlot(3000, 1000, [](InstructionTrack& t) {
        t.heat.assign(t.instructions.size(), std::numeric_limits<float>::quiet_NaN());
    });
    EXPECT_EQ(clickAt(*nan, xOfSample(500), kInsRowY).row, 1500);

    auto kind = makePlot(3000);
    EXPECT_EQ(clickAt(*kind, xOfSample(500), kInsRowY).row, 1500);
}

TEST(InstructionTrack, HeatOnFunctions) {
    auto pw = makePlot(1000, 1000, [](InstructionTrack& t) {
        t.heat_fn = {0, 10};
        t.heat_lo = 4.5f;
        t.heat_hi = 10;
    });
    const QImage img = pw->grab().toImage();
    EXPECT_TRUE(isHot(img.pixelColor(xOfSample(750), kFnRowY)));
    EXPECT_FALSE(isHot(img.pixelColor(xOfSample(250), kFnRowY)));
    EXPECT_LT(img.pixelColor(xOfSample(250), kFnRowY).saturation(), 60);
}

// Key-bit dependency: an underline along the bottom of the instruction row,
// in the dependency's colour; a dep list of the wrong size is ignored.
TEST(InstructionTrack, DepUnderlinesInstructions) {
    constexpr int kUnderY = kStripTop + 13 + 20;   // the instruction row's last pixel row
    auto plain = makePlot(10);
    auto dep = makePlot(10, 1000, [](InstructionTrack& t) {
        t.dep.assign(10, 0);
        t.dep[3] = 1;   // value
        t.dep[5] = 2;   // address
    });
    auto wrong = makePlot(10, 1000, [](InstructionTrack& t) { t.dep.assign(9, 2); });
    const QImage a = plain->grab().toImage(), b = dep->grab().toImage(), c = wrong->grab().toImage();
    EXPECT_EQ(b.pixelColor(xOfSample(350), kUnderY), instructionDepColour(1));
    EXPECT_EQ(b.pixelColor(xOfSample(550), kUnderY), instructionDepColour(2));
    // Elsewhere, and above the underline, the strip is as without.
    EXPECT_EQ(b.pixel(xOfSample(150), kUnderY), a.pixel(xOfSample(150), kUnderY));
    EXPECT_EQ(b.pixel(xOfSample(350), kInsRowY), a.pixel(xOfSample(350), kInsRowY));
    for (int x = 0; x < kW; x++)
        ASSERT_EQ(c.pixel(x, kUnderY), a.pixel(x, kUnderY)) << "x " << x;
}

// dep_tested only tells "not compared" from "no dependency" for the POI table;
// the strip draws exactly as from dep alone, whatever it holds.
TEST(InstructionTrack, DepTestedDoesNotChangeTheStrip) {
    auto fill = [](InstructionTrack& t) {
        t.dep.assign(10, 0);
        t.dep[3] = 1;
        t.dep[5] = 3;
    };
    auto dep = makePlot(10, 1000, fill);
    auto tested = makePlot(10, 1000, [&](InstructionTrack& t) {
        fill(t);
        t.dep_tested.assign(10, 0);   // none compared
        t.dep_tested[3] = 1;
    });
    EXPECT_EQ(dep->grab().toImage(), tested->grab().toImage());
}

TEST(InstructionTrack, DepShowsZoomedOut) {
    constexpr int kUnderY = kStripTop + 13 + 20;
    // 3000 instructions on 723 px; one dependent instruction still shows.
    auto pw = makePlot(3000, 3000, [](InstructionTrack& t) {
        t.dep.assign(3000, 0);
        t.dep[1500] = 3;
    });
    EXPECT_EQ(pw->grab().toImage().pixelColor(xOfSample(1500.5, 3000), kUnderY), instructionDepColour(3));
}

// A comparison: a band along the top of the instruction row in the
// difference's colour, a tick where the other has instructions this lacks;
// a diff list of the wrong size is ignored.
TEST(InstructionTrack, DiffBandsInstructions) {
    constexpr int kBandY = kStripTop + 13 + 1;   // inside the 3 px band at the instruction row's top
    auto plain = makePlot(10);
    auto diff = makePlot(10, 1000, [](InstructionTrack& t) {
        t.diff.assign(10, 0);
        t.diff[3] = 1;   // other timing
        t.diff[5] = 2;   // not in the other
        t.diff_gaps = {800.0};
    });
    auto wrong = makePlot(10, 1000, [](InstructionTrack& t) { t.diff.assign(9, 2); });
    const QImage a = plain->grab().toImage(), b = diff->grab().toImage(), c = wrong->grab().toImage();
    EXPECT_EQ(b.pixelColor(xOfSample(350), kBandY), instructionDiffColour(1));
    EXPECT_EQ(b.pixelColor(xOfSample(550), kBandY), instructionDiffColour(2));
    EXPECT_EQ(b.pixelColor(xOfSample(800), kInsRowY), instructionDiffColour(3));
    // Elsewhere, and below the band, the strip is as without.
    EXPECT_EQ(b.pixel(xOfSample(150), kBandY), a.pixel(xOfSample(150), kBandY));
    EXPECT_EQ(b.pixel(xOfSample(350), kInsRowY), a.pixel(xOfSample(350), kInsRowY));
    for (int x = 0; x < kW; x++)
        ASSERT_EQ(c.pixel(x, kBandY), a.pixel(x, kBandY)) << "x " << x;
    EXPECT_FALSE(instructionDiffColour(0).isValid());
}

TEST(InstructionTrack, DiffShowsZoomedOut) {
    constexpr int kBandY = kStripTop + 13 + 1;
    // 3000 instructions on 723 px; one changed instruction still shows.
    auto pw = makePlot(3000, 3000, [](InstructionTrack& t) {
        t.diff.assign(3000, 0);
        t.diff[1500] = 2;
    });
    EXPECT_EQ(pw->grab().toImage().pixelColor(xOfSample(1500.5, 3000), kBandY), instructionDiffColour(2));
}

TEST(InstructionTrack, SelectInstructionAtEmitsTheRow) {
    auto pw = makePlot(10);
    Click c;
    QObject::connect(pw.get(), &PlotWidget::instructionClicked, [&c](int row, bool f) {
        c.row = row; c.function = f; c.count++;
    });
    EXPECT_TRUE(pw->selectInstructionAt(350));
    EXPECT_EQ(c.count, 1);
    EXPECT_EQ(c.row, 3);
    EXPECT_FALSE(c.function);
    EXPECT_FALSE(pw->selectInstructionAt(-5));
    EXPECT_EQ(c.count, 1);
}

TEST(InstructionTrack, InstructionSpanAt) {
    auto pw = makePlot(10);
    const auto* f = pw->instructionSpanAt(750, true);
    ASSERT_NE(f, nullptr);
    EXPECT_EQ(f->row, 5u);   // the second call
    const auto* i = pw->instructionSpanAt(750);
    ASSERT_NE(i, nullptr);
    EXPECT_EQ(i->row, 7u);
    EXPECT_EQ(pw->instructionSpanAt(1000), nullptr);
    pw->setInstructionTrack(nullptr);
    EXPECT_EQ(pw->instructionSpanAt(750), nullptr);
}

// The curve the instruction timeline scores: the first one unless the tab
// marks another. A live t-test tab draws its faded earlier snapshots first
// and the current curve last, and marks the last one.
TEST(InstructionTrack, PrimaryTraceIsWhatTheTabMarks) {
    auto pw = std::make_unique<PlotWidget>();
    EXPECT_EQ(pw->primaryTrace(), 0);
    EXPECT_EQ(pw->memTrace(pw->primaryTrace()), nullptr);   // no traces yet

    auto first = std::make_shared<std::vector<float>>(100, 1.0f);
    pw->addTrace(first, Qt::white, "first");
    EXPECT_EQ(pw->memTrace(pw->primaryTrace()), first);

    // Overlays (older snapshots) first, the current curve last.
    std::vector<std::shared_ptr<std::vector<float>>> overlays;
    for (int k = 0; k < 2; k++) {
        overlays.push_back(std::make_shared<std::vector<float>>(100, 2.0f + k));
        pw->addTrace(overlays.back(), Qt::gray, "earlier");
    }
    auto current = std::make_shared<std::vector<float>>(100, 9.0f);
    pw->addTrace(current, Qt::white, "current");
    EXPECT_EQ(pw->memTrace(pw->primaryTrace()), first);   // unmarked: still the first
    pw->setPrimaryTrace(pw->traceCount() - 1);
    EXPECT_EQ(pw->primaryTrace(), 3);
    EXPECT_EQ(pw->memTrace(pw->primaryTrace()), current);

    // Out of range (the overlays were removed): falls back to the first.
    pw->removeTracesFrom(1);
    EXPECT_EQ(pw->primaryTrace(), 0);
    EXPECT_EQ(pw->memTrace(pw->primaryTrace()), first);

    // A redraw starts again from the first curve.
    pw->setPrimaryTrace(0);
    pw->addTrace(current, Qt::white, "current");
    pw->setPrimaryTrace(1);
    pw->clearTraces();
    pw->addTrace(current, Qt::white, "current");
    pw->addTrace(first, Qt::gray, "other");
    EXPECT_EQ(pw->primaryTrace(), 0);
    EXPECT_EQ(pw->memTrace(pw->primaryTrace()), current);
}

// The timeline's predicted curve is appended to the tab: the curve it is
// fitted on stays the primary one (the ranking keeps scoring it), and it is
// found again by its data, so it is removed only while it is still last.
TEST(InstructionTrack, AppendedOverlayLeavesThePrimaryTrace) {
    auto pw = std::make_unique<PlotWidget>();
    auto curve = std::make_shared<std::vector<float>>(100, 1.0f);
    pw->addTrace(curve, Qt::white, "mean", true);
    auto pred = std::make_shared<std::vector<float>>(100, std::numeric_limits<float>::quiet_NaN());
    (*pred)[10] = 2.0f;   // gaps where nothing was written
    pw->addTrace(pred, Qt::cyan, "Predicted HW", true);
    EXPECT_EQ(pw->memTrace(pw->primaryTrace()), curve);
    EXPECT_EQ(pw->memTrace(pw->traceCount() - 1), pred);
    pw->resize(kW, kH);
    pw->grab();   // draws a curve that is mostly NaN without trouble
    pw->removeTracesFrom(pw->traceCount() - 1);
    EXPECT_EQ(pw->traceCount(), 1);
    EXPECT_EQ(pw->memTrace(0), curve);
}

TEST(InstructionTrack, EscClearsTheHighlight) {
    auto pw = makePlot(10);
    int cleared = 0;
    QObject::connect(pw.get(), &PlotWidget::highlightCleared, [&] { cleared++; });
    pressKey(*pw, Qt::Key_Escape);   // nothing highlighted: nothing to say
    EXPECT_EQ(cleared, 0);
    pw->setHighlightBand(300, 400);
    pressKey(*pw, Qt::Key_Escape);
    EXPECT_FALSE(pw->hasHighlight());
    EXPECT_EQ(cleared, 1);
    // And the arrows have nothing to step from.
    EXPECT_EQ(pressKey(*pw, Qt::Key_Right).count, 0);
}

TEST(InstructionTrack, HighlightOutlineInTheThemesTextColour) {
    // On the light theme the outline used to be white on white.
    auto pw = makePlot(10);
    pw->setTheme(PlotTheme::light());
    pw->setHighlightBand(300, 400);
    const QImage img = pw->grab().toImage();
    const QColor want = PlotTheme::light().legend_text;
    int dark = 0;
    for (int y = kStripTop; y < kStripTop + 36; y++) {
        const QColor c = img.pixelColor(xOfSample(350), y);
        dark += std::abs(c.red() - want.red()) < 30 && std::abs(c.green() - want.green()) < 30 &&
                std::abs(c.blue() - want.blue()) < 30;
    }
    EXPECT_GT(dark, 0);
}

TEST(InstructionTrack, AnchorMarkerShowsItsTooltip) {
    auto pw = makePlot(10, 1000, [](InstructionTrack& t) {
        t.anchors = {350};
        t.anchor_tips = {"Anchor: cycle 7 -> sample 350"};
        t.tooltip = [](const InstructionTrack::Span& sp, bool) { return QString("row %1").arg(sp.row); };
    });
    pw->show();
    moveTo(*pw, xOfSample(350), kInsRowY + 8);   // on the marker, at the row's lower edge
    EXPECT_EQ(QToolTip::text(), "Anchor: cycle 7 -> sample 350");
    moveTo(*pw, xOfSample(150), kInsRowY + 8);   // elsewhere: the instruction's own
    EXPECT_EQ(QToolTip::text(), "row 1");
}

TEST(ReadableText, PicksTheHigherContrast) {
    const QColor dark(20, 20, 20), light(245, 245, 245);
    EXPECT_EQ(readableTextOn(Qt::white), dark);
    EXPECT_EQ(readableTextOn(Qt::black), light);
    EXPECT_EQ(readableTextOn(QColor(0, 0, 255)), light);
    // Saturated mid colours HSL lightness called dark: amber, a store's
    // orange, pure red. Black text has the higher contrast on all of them.
    EXPECT_EQ(readableTextOn(QColor(0xf5, 0x9e, 0x0b)), dark);
    EXPECT_EQ(readableTextOn(QColor(0xea, 0x58, 0x0c)), dark);
    EXPECT_EQ(readableTextOn(QColor(255, 0, 0)), dark);
    EXPECT_EQ(readableTextOn(QColor(0x1f, 0x3a, 0x8a)), light);
}

int main(int argc, char** argv) {
    qputenv("QT_QPA_PLATFORM", "offscreen");
    QApplication app(argc, argv);
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}

// Export / Copy Figure carries the strip: the calls and instructions in view,
// labelled as on screen, and drawn between the axes and the tick labels.
TEST(InstructionTrack, FigureCarriesTheStrip) {
    auto pw = makePlot(10);
    pw->setViewRange(250, 750);
    const FigureData d = pw->figureData(400);
    ASSERT_EQ(d.track_fn.size(), 2u);
    EXPECT_DOUBLE_EQ(d.track_fn[0].x0, 250);   // cut to the view
    EXPECT_DOUBLE_EQ(d.track_fn[1].x1, 750);
    EXPECT_EQ(d.track_fn[0].label, "fn");
    ASSERT_EQ(d.track_ins.size(), 6u);         // i2 .. i7 overlap [250, 750)
    EXPECT_EQ(d.track_ins.front().label, "i2");
    EXPECT_EQ(d.track_ins.front().color, QColor(255, 0, 0));

    // Drawn: red instruction spans under the plot, none above its bottom.
    FigureStyle st;
    const QImage img = renderFigureImage(d, st, 2.0);
    int red_rows_low = 0, red_rows_high = 0;
    for (int y = 0; y < img.height(); y++) {
        bool red = false;
        for (int x = 0; x < img.width() && !red; x++) {
            const QColor c = img.pixelColor(x, y);
            red = c.red() > 200 && c.green() < 60 && c.blue() < 60;
        }
        (y > img.height() * 2 / 3 ? red_rows_low : red_rows_high) += red;
    }
    EXPECT_GT(red_rows_low, 0);
    EXPECT_EQ(red_rows_high, 0);
}

TEST(InstructionTrack, FigureCarriesTheDepUnderline) {
    auto pw = makePlot(10, 1000, [](InstructionTrack& t) {
        t.dep.assign(10, 0);
        t.dep[4] = 2;
    });
    pw->setViewRange(250, 750);
    const FigureData d = pw->figureData(400);
    ASSERT_EQ(d.track_ins.size(), 6u);
    EXPECT_FALSE(d.track_ins[0].dep_color.isValid());          // i2
    EXPECT_EQ(d.track_ins[2].dep_color, instructionDepColour(2));   // i4
    for (const auto& f : d.track_fn) EXPECT_FALSE(f.dep_color.isValid());
    // Drawn: the address colour appears in the figure, and only with the dep.
    auto has = [](const QImage& img, const QColor& want) {
        for (int y = 0; y < img.height(); y++)
            for (int x = 0; x < img.width(); x++)
                if (img.pixelColor(x, y) == want) return true;
        return false;
    };
    FigureStyle st;
    EXPECT_TRUE(has(renderFigureImage(d, st, 2.0), instructionDepColour(2)));
    FigureData none = d;
    for (auto& sp : none.track_ins) sp.dep_color = QColor();
    EXPECT_FALSE(has(renderFigureImage(none, st, 2.0), instructionDepColour(2)));
}

TEST(InstructionTrack, FigureLeavesOutRowsDenserThanItsColumns) {
    auto pw = makePlot(1000);
    const FigureData d = pw->figureData(400);
    EXPECT_TRUE(d.track_ins.empty());
    EXPECT_EQ(d.track_fn.size(), 2u);
    // Time axis: the strip moves with the data.
    FigureData t = d;
    t.x_samples = true;
    AxisUnits u; u.time = true; u.dt = 1e-6;
    const FigureData o = applyAxisUnits(t, u, nullptr, nullptr);
    EXPECT_NEAR(o.track_fn[1].x0 / o.x1, 0.5, 1e-9);
}


// Code location and iteration per instruction (for the POI panel's "code
// locations" list): lists of another size than the instructions count as
// none, and the strip draws and exports as without them.
TEST(InstructionTrack, SitesOfTheWrongSizeCountAsNone) {
    auto good = makePlot(10, 1000, [](InstructionTrack& t) {
        for (int i = 0; i < 10; i++) {
            t.site.push_back(static_cast<uint64_t>(i % 5));
            t.iteration.push_back(static_cast<int16_t>(i / 5));
        }
        t.iteration_bit = {7, 6};
    });
    ASSERT_TRUE(good->instructionTrack());
    EXPECT_TRUE(instructionTrackHasSites(*good->instructionTrack()));
    EXPECT_TRUE(instructionTrackHasIterations(*good->instructionTrack()));

    auto wrong = makePlot(10, 1000, [](InstructionTrack& t) {
        t.site.assign(9, 1);
        t.iteration.assign(11, 0);
        t.iteration_bit = {3};
    });
    EXPECT_FALSE(instructionTrackHasSites(*wrong->instructionTrack()));
    EXPECT_FALSE(instructionTrackHasIterations(*wrong->instructionTrack()));
    auto none = makePlot(10, 1000);
    EXPECT_FALSE(instructionTrackHasSites(*none->instructionTrack()));
    EXPECT_FALSE(instructionTrackHasIterations(*none->instructionTrack()));

    // Drawn and exported the same as a strip without them.
    EXPECT_EQ(wrong->grab().toImage(), none->grab().toImage());
    wrong->setViewRange(250, 750);
    none->setViewRange(250, 750);
    EXPECT_EQ(wrong->figureData(400).track_ins.size(), none->figureData(400).track_ins.size());
}

// The axis meta the timeline places its strip from: a curve of another length
// (a trim or a cut) or clearAxisPositions() leaves no stale raw offset behind.
TEST(AxisMeta, ResizedOrClearedCurveForgetsTheRawOffset) {
    auto pw = makePlot(10, 1000);
    EXPECT_FALSE(pw->axisPositionsKnown());
    pw->setAxisMeta(1e-9, 500);
    EXPECT_TRUE(pw->axisPositionsKnown());
    EXPECT_EQ(pw->axisRawOffset(), 500);

    // Same length: positions still hold.
    pw->replaceMemTrace(0, std::make_shared<std::vector<float>>(1000, 2.0f));
    EXPECT_TRUE(pw->axisPositionsKnown());
    EXPECT_EQ(pw->axisRawOffset(), 500);

    // Shorter: unknown, and the offset no longer labels figures.
    pw->replaceMemTrace(0, std::make_shared<std::vector<float>>(900, 2.0f));
    EXPECT_FALSE(pw->axisPositionsKnown());
    EXPECT_EQ(pw->axisRawOffset(), 0);
    EXPECT_DOUBLE_EQ(pw->axisSecondsPerSample(), 1e-9);

    // A trim that knows its new start sets it again.
    pw->setAxisMeta(1e-9, 600);
    EXPECT_EQ(pw->axisRawOffset(), 600);
    int changed = 0;
    QObject::connect(pw.get(), &PlotWidget::dataChanged, [&changed] { changed++; });
    pw->clearAxisPositions();
    EXPECT_FALSE(pw->axisPositionsKnown());
    EXPECT_EQ(pw->axisRawOffset(), 0);
    EXPECT_DOUBLE_EQ(pw->axisSecondsPerSample(), 1e-9);
    EXPECT_EQ(changed, 1);
    pw->clearAxisPositions();   // nothing left to clear: no signal
    EXPECT_EQ(changed, 1);
}

// The t-test result tab trims and cuts its curve by editing the vector in
// place and handing the same pointer back. The plot must still see the new
// length, or a cut after a trim keeps the trim's raw offset and everything
// after the cut sits at the wrong position.
TEST(AxisMeta, InPlaceEditOfTheSameVectorStillForgetsTheRawOffset) {
    auto pw  = makePlot(10, 1000);
    auto cur = std::make_shared<std::vector<float>>(1000, 1.0f);
    pw->replaceMemTrace(0, cur);            // the tab swaps in its own vector
    pw->setAxisMeta(1e-9, 600);
    EXPECT_TRUE(pw->axisPositionsKnown());

    // Same vector, same length: positions still hold.
    pw->replaceMemTrace(0, cur);
    EXPECT_TRUE(pw->axisPositionsKnown());
    EXPECT_EQ(pw->axisRawOffset(), 600);

    // Cut 100 samples out of the middle of the same vector.
    cur->erase(cur->begin() + 400, cur->begin() + 500);
    pw->replaceMemTrace(0, cur);
    EXPECT_FALSE(pw->axisPositionsKnown());
    EXPECT_EQ(pw->axisRawOffset(), 0);
    EXPECT_EQ(pw->totalSamples(), 900);
}

// The timeline's ranking reads what a result curve is from its y label
// (curveKindOf), to scale its threshold: the label must come back as set.
TEST(AxisMeta, YLabelReadsBack) {
    auto pw = makePlot(10, 100);
    EXPECT_TRUE(pw->axisLabelY().isEmpty());
    pw->setAxisLabels("Sample Index", "Correlation r");
    EXPECT_EQ(pw->axisLabelY(), "Correlation r");
}

// "Draw on plot": the range a dialog drew is removed when the dialog ends,
// the user's own ranges stay (draw_on_plot.h).
TEST(DrawOnPlot, ClearDrawnRangeRemovesOnlyThatRange) {
    auto pw = makePlot(10);
    pw->addCropRange(10, 20);    // the user's own
    pw->addCropRange(100, 150);  // the drawn one
    clearDrawnRange(pw.get(), 100, 150);
    ASSERT_EQ(pw->cropRanges().size(), 1u);
    EXPECT_EQ(pw->cropRanges()[0], std::make_pair(int64_t(10), int64_t(20)));
    clearDrawnRange(pw.get(), 100, 150);   // gone already: nothing else is touched
    EXPECT_EQ(pw->cropRanges().size(), 1u);
    clearDrawnRange(nullptr, 0, 1);        // no plot: no crash
}

// The POI dialog's "Timeline iterations": the samples whose values belong to
// iterations k0..k1, shifted by value_lag.
TEST(InstructionTrack, IterationSampleSpan) {
    InstructionTrack t;
    t.instructions = {{0, 10}, {10, 20}, {20, 30}, {30, 40}};
    double s0 = 0, s1 = 0;
    EXPECT_FALSE(iterationSampleSpan(t, 0, 0, s0, s1));   // no iterations
    EXPECT_EQ(iterationCount(t), 0);
    t.iteration = {-1, 0, 0, 1};
    t.value_lag = 2.5;
    EXPECT_EQ(iterationCount(t), 2);
    ASSERT_TRUE(iterationSampleSpan(t, 0, 0, s0, s1));
    EXPECT_DOUBLE_EQ(s0, 12.5);
    EXPECT_DOUBLE_EQ(s1, 32.5);
    ASSERT_TRUE(iterationSampleSpan(t, 0, 1, s0, s1));
    EXPECT_DOUBLE_EQ(s1, 42.5);
    EXPECT_FALSE(iterationSampleSpan(t, 2, 3, s0, s1));   // none ran
    EXPECT_FALSE(iterationSampleSpan(t, 1, 0, s0, s1));   // empty range
}
