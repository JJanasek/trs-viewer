#include "draw_on_plot.h"

#include "plot_widget.h"
#include "workspace.h"

#include <QDialog>
#include <QPointer>
#include <QPushButton>

void clearDrawnRange(PlotWidget* plot, int64_t start, int64_t end) {
    if (!plot) return;
    const auto& r = plot->cropRanges();
    for (int i = static_cast<int>(r.size()) - 1; i >= 0; i--)
        if (r[static_cast<size_t>(i)].first == start && r[static_cast<size_t>(i)].second == end) {
            plot->removeCropRangeAt(i);
            return;
        }
}

QPushButton* makeDrawOnPlotButton(Workspace& ws, QDialog* dlg, std::shared_ptr<TrsFile> file,
                                  const QString& tooltip,
                                  std::function<void(int64_t, int64_t)> on_range) {
    static const QString kIdle = "Draw on plot →";
    auto* btn = new QPushButton(kIdle);
    btn->setToolTip(tooltip);
    const QPointer<PlotWidget> plot = ws.activePlot();
    if (!plot) { btn->setEnabled(false); return btn; }
    Workspace* wsp = &ws;
    // The range this button drew last: removed from the plot when the dialog ends.
    auto drawn = std::make_shared<std::pair<int64_t, int64_t>>(-1, -1);
    QObject::connect(btn, &QPushButton::clicked, dlg, [=]() {
        if (!plot || !wsp->returnToFile(file, dlg)) return;   // draw on this dialog's file
        plot->clearCropRanges();
        plot->setCropAutoConfirm(true);
        plot->setMode(InteractionMode::CropSelect);
        btn->setText("Drawing… (drag on plot)");
        btn->setEnabled(false);
    });
    QObject::connect(plot, &PlotWidget::cropRangesChanged, dlg, [=]() {
        if (!plot || btn->isEnabled()) return;   // only a drawing this button started
        const auto& ranges = plot->cropRanges();
        if (ranges.empty()) return;
        const auto [s, e] = ranges.back();
        plot->setCropAutoConfirm(false);
        plot->setMode(InteractionMode::Pan);
        btn->setText(kIdle);
        btn->setEnabled(true);
        *drawn = {s, e};
        on_range(s, e);
    });
    auto clear_drawn = [plot, drawn]() {
        if (plot && drawn->first >= 0) clearDrawnRange(plot, drawn->first, drawn->second);
        *drawn = {-1, -1};
    };
    QObject::connect(dlg, &QDialog::finished, dlg, [=](int) {
        clear_drawn();
        if (!plot || btn->isEnabled()) return;
        plot->setCropAutoConfirm(false);
        if (plot->mode() == InteractionMode::CropSelect) plot->setMode(InteractionMode::Pan);
    });
    // A dialog deleted without finishing (its tab closed) clears it too.
    QObject::connect(dlg, &QObject::destroyed, plot, clear_drawn);
    return btn;
}
