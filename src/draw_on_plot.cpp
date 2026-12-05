#include "draw_on_plot.h"

#include "plot_widget.h"
#include "workspace.h"

#include <QDialog>
#include <QPointer>
#include <QPushButton>

QPushButton* makeDrawOnPlotButton(Workspace& ws, QDialog* dlg, std::shared_ptr<TrsFile> file,
                                  const QString& tooltip,
                                  std::function<void(int64_t, int64_t)> on_range) {
    static const QString kIdle = "Draw on plot →";
    auto* btn = new QPushButton(kIdle);
    btn->setToolTip(tooltip);
    const QPointer<PlotWidget> plot = ws.activePlot();
    if (!plot) { btn->setEnabled(false); return btn; }
    Workspace* wsp = &ws;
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
        on_range(s, e);
    });
    QObject::connect(dlg, &QDialog::finished, dlg, [=](int) {
        if (!plot || btn->isEnabled()) return;
        plot->setCropAutoConfirm(false);
        if (plot->mode() == InteractionMode::CropSelect) plot->setMode(InteractionMode::Pan);
    });
    return btn;
}
