// PlotWidget's instruction strip (InstructionTrack): drawn under the plot,
// instructions when zoomed in, function calls when they'd be too narrow, and
// a click reports the span under it.

#include <gtest/gtest.h>

#include "plot_widget.h"

#include <QApplication>
#include <QImage>
#include <QMouseEvent>

#include <memory>

namespace {

constexpr int kW = 800, kH = 400;
// PlotWidget's margins (plot_widget.h): left 65, right 12, top 12, bottom 36.
constexpr int kPlotLeft = 65, kPlotWidth = kW - 65 - 12;
constexpr int kStripY = 12 + (kH - 12 - 36 - 30) + 14;   // middle of the strip under the plot

std::unique_ptr<PlotWidget> makePlot(int n_instr, int n_samples = 1000) {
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
    pw->setInstructionTrack(t);
    return pw;
}

int xOfSample(double s, int n_samples = 1000) {
    return kPlotLeft + static_cast<int>(s / n_samples * kPlotWidth);
}

struct Click { int row = -1; bool function = false; int count = 0; };

Click clickAt(PlotWidget& pw, int x, int y) {
    Click c;
    QObject::connect(&pw, &PlotWidget::instructionClicked, [&c](int row, bool f) { c.row = row; c.function = f; c.count++; });
    QMouseEvent press(QEvent::MouseButtonPress, QPointF(x, y), pw.mapToGlobal(QPointF(x, y)),
                      Qt::LeftButton, Qt::LeftButton, Qt::NoModifier);
    QApplication::sendEvent(&pw, &press);
    return c;
}

}  // namespace

TEST(InstructionTrack, DrawsInstructionColoursUnderThePlot) {
    auto pw = makePlot(10);
    const QImage img = pw->grab().toImage();
    // Instruction 0 is red, instruction 1 blue (palette 0 / 1).
    const QColor c0 = img.pixelColor(xOfSample(50), kStripY);
    const QColor c1 = img.pixelColor(xOfSample(150), kStripY);
    EXPECT_GT(c0.red(), 200);
    EXPECT_LT(c0.blue(), 60);
    EXPECT_GT(c1.blue(), 200);
    EXPECT_LT(c1.red(), 60);
}

TEST(InstructionTrack, ZoomedOutShowsFunctions) {
    auto pw = makePlot(1000);   // 1000 instructions on 723 px: too narrow
    const QImage img = pw->grab().toImage();
    const QColor c = img.pixelColor(xOfSample(250), kStripY);
    EXPECT_GT(c.green(), 200);
    EXPECT_LT(c.red(), 60);
    const Click k = clickAt(*pw, xOfSample(750), kStripY);
    EXPECT_EQ(k.count, 1);
    EXPECT_TRUE(k.function);
    EXPECT_EQ(k.row, 500);   // the second call starts at instruction 500
}

TEST(InstructionTrack, ClickReportsTheInstruction) {
    auto pw = makePlot(10);
    const Click k = clickAt(*pw, xOfSample(350), kStripY);
    EXPECT_EQ(k.count, 1);
    EXPECT_FALSE(k.function);
    EXPECT_EQ(k.row, 3);
}

TEST(InstructionTrack, FollowsTheView) {
    auto pw = makePlot(10);
    pw->setViewRange(500, 1000);   // instruction 5 now starts at the left edge
    const Click k = clickAt(*pw, kPlotLeft + 10, kStripY);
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
    const Click k = clickAt(*pw, xOfSample(350), kStripY);
    EXPECT_EQ(k.count, 0);
}

int main(int argc, char** argv) {
    qputenv("QT_QPA_PLATFORM", "offscreen");
    QApplication app(argc, argv);
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
