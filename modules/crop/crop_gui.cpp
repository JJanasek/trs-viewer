// Process › Crop & Merge: sample ranges drawn on the plot or typed in, kept as
// a list, repeated at a period, and exported as a TRS file that holds only
// those ranges.

#include "analysis_registry.h"
#include "gui_common.h"
#include "movable_dialog.h"
#include "plot_widget.h"
#include "theme.h"

#include <QDockWidget>
#include <QProgressBar>
#include <QActionGroup>
#include <QWidgetAction>
#include <QToolButton>
#include <QStyleHints>
#include <QAbstractButton>
#include <QPointer>
#include <QListWidgetItem>
#include <QDir>
#include <QMimeData>
#include <QDropEvent>
#include <QDragEnterEvent>
#include <QApplication>
#include <QDesktopServices>
#include <QUrl>
#include <QButtonGroup>
#include <QCheckBox>
#include <QComboBox>
#include <QColorDialog>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFileInfo>
#include <QSettings>
#include <QFormLayout>
#include <QFrame>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QEventLoop>
#include <QInputDialog>
#include <QLineEdit>
#include <QLabel>
#include <QMenu>
#include <QMenuBar>
#include <QLocale>
#include <QMessageBox>
#include <QPainter>
#include <QPdfWriter>
#include <QPageLayout>
#include <QPageSize>
#include <QProgressDialog>
#include <QPushButton>
#include <QShortcut>
#include <QRadioButton>
#include <QGuiApplication>
#include <QScreen>
#include <QScrollArea>
#include <QScrollBar>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QSplitter>
#include <QStandardItemModel>
#include <QHeaderView>
#include <QStatusBar>
#include <QTableWidget>
#include <QTextBrowser>
#include <QClipboard>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <numeric>

namespace {

void runCropMerge(Workspace& ws) {
    Workspace* const wsp = &ws;      // by value into the dialog's lambdas
    QWidget* const win = ws.window();
    if (!wsp->activeTraces().file) {
        QMessageBox::information(win, "Crop & Merge", "No file loaded.");
        return;
    }
    // A non-modal dialog: by the time a button here is pressed another tab
    // may be active. Its actions go back to this file first (returnToFile).
    const std::shared_ptr<TrsFile> dlg_file = wsp->activeTraces().file;
    // The ranges live on this file's plot: every button works on that plot,
    // whichever tab is active by then.
    const QPointer<PlotWidget> crop_plot = wsp->activePlot();

    // Restore Pan mode when dialog is closed
    InteractionMode prev_mode = crop_plot->mode();

    auto* dlg = new QDialog(win);
    dlg->setAttribute(Qt::WA_DeleteOnClose);
    dlg->setWindowTitle("Crop & Merge — Range Editor");
    dlg->resize(500, 380);

    // ---- widgets ----
    auto* lbl_hint = new QLabel(
        "Drag on the plot (in drag-select mode) or click "
        "<b>Add current view</b> to add sample ranges.\n"
        "Ranges are concatenated per trace on export, unless "
        "<b>Export ranges separately</b> is checked below.");
    lbl_hint->setTextFormat(Qt::RichText);
    lbl_hint->setWordWrap(true);

    auto* btn_drag = new QPushButton("Enable drag-select on plot");
    btn_drag->setCheckable(true);
    btn_drag->setToolTip("When enabled, drag on the plot to add ranges");

    auto* list = new QListWidget;
    list->setSelectionMode(QAbstractItemView::SingleSelection);

    auto* lbl_total = new QLabel("Total: 0 samples across 0 ranges");

    auto* btn_add_view = new QPushButton("Add current view");
    auto* btn_remove   = new QPushButton("Remove selected");
    auto* btn_clear    = new QPushButton("Clear all");
    auto* btn_export   = new QPushButton("Export TRS…");
    auto* btn_close    = new QPushButton("Close");

    // Repeat generator: takes the selected list row (or the last range if
    // none selected) as the base window and stamps out N-1 more same-width
    // copies of it, `period` samples apart — for marking every occurrence of
    // a repeating operation (e.g. AES rounds) once you've hand-picked one.
    auto* grp_repeat  = new QGroupBox("Repeat selected range");
    auto* fl_repeat   = new QFormLayout(grp_repeat);
    auto* sp_rep_count  = new QSpinBox;
    sp_rep_count->setRange(1, 100000);
    sp_rep_count->setValue(1);
    sp_rep_count->setToolTip("Total number of copies, including the base range.");
    auto* sp_rep_period = new QSpinBox;
    sp_rep_period->setRange(1, 2000000000);
    sp_rep_period->setValue(1);
    sp_rep_period->setToolTip("Samples between the start of each successive copy.");
    auto* btn_apply_repeat = new QPushButton("Add repeats");
    fl_repeat->addRow("Count:",           sp_rep_count);
    fl_repeat->addRow("Period (samples):", sp_rep_period);
    fl_repeat->addRow(btn_apply_repeat);

    auto* chk_separate = new QCheckBox("Export ranges separately (one output trace per range, not merged)");
    chk_separate->setToolTip(
        "Off: each source trace's ranges are concatenated into one output trace (old behavior).\n"
        "On: every range becomes its own output trace, so N traces × K ranges → N×K output traces.\n"
        "Requires all ranges to be the same length.");

    // ---- layout ----
    auto* vl = new QVBoxLayout(dlg);
    vl->addWidget(lbl_hint);
    vl->addWidget(btn_drag);
    vl->addWidget(list, 1);
    vl->addWidget(lbl_total);
    vl->addWidget(grp_repeat);
    vl->addWidget(chk_separate);

    auto* btns_l = new QHBoxLayout;
    btns_l->addWidget(btn_add_view);
    btns_l->addWidget(btn_remove);
    btns_l->addWidget(btn_clear);
    btns_l->addStretch();
    btns_l->addWidget(btn_export);
    btns_l->addWidget(btn_close);
    vl->addLayout(btns_l);

    // ---- helpers ----
    auto rebuildList = [=]() {
        if (!crop_plot) return;
        list->clear();
        const auto& ranges = crop_plot->cropRanges();
        int64_t total = 0;
        for (int i = 0; i < static_cast<int>(ranges.size()); i++) {
            int64_t len = ranges[i].second - ranges[i].first;
            total += len;
            list->addItem(
                QString("#%1   %2 – %3   (%4 samples)")
                    .arg(i + 1)
                    .arg(ranges[i].first)
                    .arg(ranges[i].second)
                    .arg(len));
        }
        lbl_total->setText(
            QString("Total: <b>%1</b> samples across <b>%2</b> range(s)")
                .arg(total).arg(ranges.size()));
        btn_export->setEnabled(!ranges.empty());
    };
    rebuildList();

    // ---- connections ----
    QObject::connect(crop_plot, &PlotWidget::cropRangesChanged, dlg, rebuildList);

    QObject::connect(btn_drag, &QPushButton::toggled, dlg, [wsp, win, crop_plot](bool on) {
        if (!crop_plot) return;
        crop_plot->setMode(on ? InteractionMode::CropSelect : InteractionMode::Pan);
    });

    QObject::connect(btn_add_view, &QPushButton::clicked, dlg, [wsp, win, crop_plot]() {
        if (!crop_plot) return;
        crop_plot->addCropRange(crop_plot->viewStart(), crop_plot->viewEnd());
    });

    QObject::connect(btn_remove, &QPushButton::clicked, dlg, [=]() {
        if (!crop_plot) return;
        int row = list->currentRow();
        if (row >= 0) crop_plot->removeCropRangeAt(row);
    });

    QObject::connect(btn_apply_repeat, &QPushButton::clicked, dlg, [wsp, win, crop_plot, dlg, list, sp_rep_count, sp_rep_period]() {
        if (!crop_plot) return;
        const auto& ranges = crop_plot->cropRanges();
        if (ranges.empty()) {
            QMessageBox::information(dlg, "Repeat range", "Add a base range first (drag on the plot or click \"Add current view\").");
            return;
        }
        // Base window: the selected row, or the last range if none is selected.
        int base_idx = list->currentRow();
        if (base_idx < 0) base_idx = static_cast<int>(ranges.size()) - 1;
        auto [base_start, base_end] = ranges[base_idx];
        int64_t width  = base_end - base_start;
        if (width <= 0) return;
        int64_t period = sp_rep_period->value();
        int     count  = sp_rep_count->value();
        int64_t total  = crop_plot->totalSamples();
        int     added = 0;
        for (int i = 1; i < count; i++) {
            int64_t s = base_start + static_cast<int64_t>(i) * period;
            int64_t e = s + width;
            if (e > total) break; // stop once a copy would run past the end of the trace
            crop_plot->addCropRange(s, e, /*is_repeat=*/true);
            added++;
        }
        if (added < count - 1) {
            QMessageBox::information(dlg, "Repeat range",
                QString("Added %1 of %2 requested repeats; the rest would run past the end of the trace.")
                    .arg(added).arg(count - 1));
        }
    });

    QObject::connect(btn_clear, &QPushButton::clicked, dlg, [wsp, win, crop_plot]() {
        if (!crop_plot) return;
        crop_plot->clearCropRanges();
    });

    QObject::connect(btn_close, &QPushButton::clicked, dlg, &QDialog::close);

    QObject::connect(dlg, &QDialog::finished, win, [wsp, win, crop_plot, prev_mode]() {
        if (!crop_plot) return;
        // Restore previous interaction mode and clear any pending rubber-band
        crop_plot->setMode(prev_mode);
    });

    // ---- export ----
    QObject::connect(btn_export, &QPushButton::clicked, dlg, [wsp, win, crop_plot, dlg, chk_separate, dlg_file]() {
        if (!crop_plot) return;
        if (!wsp->returnToFile(dlg_file, dlg)) return;
        // A copy: the editor stays usable while the save picker is open, and
        // what is written must be what was sized.
        const auto ranges = crop_plot->cropRanges();
        if (ranges.empty()) return;

        bool separate = chk_separate->isChecked();

        // Separate mode needs one fixed sample count for every output trace,
        // so every range must be the same width (TRS files have a single
        // global NUMBER_SAMPLES for all traces).
        int64_t range_width = ranges[0].second - ranges[0].first;
        if (separate) {
            for (const auto& r : ranges) {
                if (r.second - r.first != range_width) {
                    QMessageBox::warning(dlg, "Export failed",
                        "\"Export ranges separately\" requires every range to be the same "
                        "length. Use the repeat generator, or fix up ranges so their widths match.");
                    return;
                }
            }
        }

        // Compute total samples per output trace
        int64_t total_samples = 0;
        for (const auto& r : ranges) total_samples += r.second - r.first;
        if (total_samples <= 0) return;

        // The file itself, held: the progress loop below runs the event loop,
        // where the tab can be closed.
        const std::shared_ptr<TrsFile> src = wsp->activeTraces().file;
        const TrsHeader& h = src->header();

        QString path = wsp->pickSaveFile(
            dlg, "Export cropped TRS", recentDir("trs"), "TRS files (*.trs)");
        if (path.isEmpty()) return;
        updateRecentDir("trs", path);

        int     n_src_traces = h.num_traces;
        int64_t out_samples  = separate ? range_width : total_samples;
        int     n_out_traces = separate
            ? static_cast<int>(static_cast<int64_t>(n_src_traces) * static_cast<int64_t>(ranges.size()))
            : n_src_traces;

        QProgressDialog prog("Exporting traces…", "Cancel", 0, n_src_traces, dlg);
        prog.setWindowModality(Qt::WindowModal);
        prog.setMinimumDuration(400);

        FILE* fp = std::fopen(path.toLocal8Bit().constData(), "wb");
        if (!fp) {
            QMessageBox::critical(dlg, "Export failed", "Cannot create:\n" + path);
            return;
        }

        // Header helpers
        auto fputle16 = [&](int16_t v) {
            uint8_t b[2] = { uint8_t(v & 0xFF), uint8_t((v >> 8) & 0xFF) };
            std::fwrite(b, 1, 2, fp);
        };
        auto fputle32 = [&](int32_t v) {
            uint8_t b[4] = {uint8_t(v),uint8_t(v>>8),uint8_t(v>>16),uint8_t(v>>24)};
            std::fwrite(b, 1, 4, fp);
        };
        auto tlv = [&](uint8_t tag, uint8_t len) {
            std::fputc(tag, fp); std::fputc(len, fp);
        };

        // Write TRS header
        tlv(0x41, 4); fputle32(n_out_traces);                    // NUMBER_TRACES
        tlv(0x42, 4); fputle32(static_cast<int32_t>(out_samples)); // NUMBER_SAMPLES
        tlv(0x43, 1); std::fputc(0x14, fp);                     // float32
        if (h.data_length > 0) {
            tlv(0x44, 2); fputle16(h.data_length);              // DATA_LENGTH
        }
        std::fputc(0x5F, fp); std::fputc(0x00, fp);             // TRACE_BLOCK

        constexpr int64_t CHUNK = 256 * 1024;
        std::vector<float> buf(CHUNK);
        bool cancelled = false;

        // Writes samples [s, end) of source trace ti, zero-filling on a short read.
        auto writeSampleRange = [&](int ti, int64_t s, int64_t end) {
            while (s < end) {
                int64_t chunk = std::min(CHUNK, end - s);
                int64_t read  = src->readSamples(ti, s, chunk, buf.data());
                if (read <= 0) {
                    int64_t remain = end - s;
                    std::fill(buf.begin(), buf.begin() + remain, 0.0f);
                    std::fwrite(buf.data(), sizeof(float),
                                static_cast<size_t>(remain), fp);
                    break;
                }
                std::fwrite(buf.data(), sizeof(float),
                            static_cast<size_t>(read), fp);
                s += read;
            }
        };

        for (int ti = 0; ti < n_src_traces && !cancelled; ti++) {
            if (prog.wasCanceled()) { cancelled = true; break; }
            prog.setLabelText(QString("Exporting trace %1 / %2…").arg(ti + 1).arg(n_src_traces));
            prog.setValue(ti);
            QApplication::processEvents();

            std::vector<uint8_t> data;
            if (h.data_length > 0) data = src->readData(ti);

            if (separate) {
                // One output trace per range: aux data (if any) is repeated
                // for each range copy, since every output trace needs its own.
                for (const auto& r : ranges) {
                    if (h.data_length > 0) std::fwrite(data.data(), 1, data.size(), fp);
                    writeSampleRange(ti, r.first, r.second);
                }
            } else {
                // Concatenate each range into one output trace.
                if (h.data_length > 0) std::fwrite(data.data(), 1, data.size(), fp);
                for (const auto& r : ranges) writeSampleRange(ti, r.first, r.second);
            }
        }

        prog.setValue(n_src_traces);
        std::fclose(fp);

        if (cancelled) {
            QFile::remove(path);
            QMessageBox::information(dlg, "Cancelled", "Export was cancelled.");
        } else if (separate) {
            QMessageBox::information(dlg, "Export complete",
                QString("Saved %1 trace(s) (%2 source × %3 ranges), %4 samples each, to:\n%5")
                    .arg(n_out_traces).arg(n_src_traces).arg(ranges.size()).arg(out_samples).arg(path));
        } else {
            QMessageBox::information(dlg, "Export complete",
                QString("Saved %1 trace(s) with %2 samples each to:\n%3")
                    .arg(n_out_traces).arg(out_samples).arg(path));
        }
    });

    dlg->show();
}

const RegisterAnalysis reg([] {
    AnalysisInfo a;
    a.id     = "crop_merge";
    a.listed = false;          // the main window has it in its Process menu
    a.run    = runCropMerge;
    return a;
}());

}  // namespace
