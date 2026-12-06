// PlotWidget's instruction strip (InstructionTrack): drawn under the plot,
// a row of function calls above a row of instructions, coloured by kind or
// by leakage; a click reports the span under it, hovering bands the plot,
// and Left/Right step from the highlighted span.

#include <gtest/gtest.h>

#include "figure.h"
#include "plot_widget.h"

#include <QApplication>
#include <QImage>
#include <QKeyEvent>
#include <QMouseEvent>

#include <functional>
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

