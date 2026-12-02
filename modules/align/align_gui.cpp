// Align Traces: the dialog (reference window, method, tiling), the run, the
// table of shifts with its checks, saving and loading shifts, and applying the
// result to the tab. The computation is in the core (inc/align.h); storing an
// alignment in a tab is the workspace's applyAlignment().

#include "align.h"
#include "align_gui.h"
#include "figure_dialog.h"
#include "gui_common.h"
#include "movable_dialog.h"
#include "pattern_align.h"
#include "plot_widget.h"
#include "shifts_io.h"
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

void showAlignDialog(Workspace& ws, std::function<void(const ChainStep&)> onAddToChain)
{
    Workspace* const wsp = &ws;      // by value into the dialog's lambdas
    QWidget* const win = ws.window();
    // The active tab as it is while the dialog is built.
    const TraceSource src = ws.activeTraces();
    if (!src.file) {
        QMessageBox::information(win, "Align Traces", "No file loaded.");
        return;
    }
    // A non-modal dialog: by the time a button here is pressed another tab
    // may be active. Its actions go back to this file first (returnToFile).
    const std::shared_ptr<TrsFile> dlg_file = src.file;
    const TrsHeader& h = dlg_file->header();

    // Every range control below (reference region, search window, drag-to-
    // select) is expressed in *pipeline-processed* sample units, not raw —
    // with a decimating pipeline stage active, that's the domain the user
    // actually cares about, and it lets the raw window read+processed per
    // candidate trace stay as small as the request needs instead of the
    // caller having to over-provision a raw count "just in case". Converted
    // back to raw right before calling alignByPeak/alignByXCorr, which still
    // take raw sample positions/counts (see rawCountForProcessedCount()).
    // Identity when there's no pipeline, so this is a no-op in the common case.
    const int64_t proc_total = processedCountForRaw(src.pipeline, h.num_samples);

    auto* dlg = new QDialog(win);
    dlg->setWindowTitle("Align Traces");
    dlg->setAttribute(Qt::WA_DeleteOnClose);
    auto* vl = new QVBoxLayout(dlg);

    // ── Parameters ───────────────────────────────────────────────────────────
    auto* grp = new QGroupBox("Parameters");
    auto* fl  = new QFormLayout(grp);

    // Reference trace
    auto* sp_ref = new QSpinBox;
    sp_ref->setRange(0, h.num_traces - 1);
    sp_ref->setValue(wsp->shownFirstTrace());
    sp_ref->setToolTip("Absolute trace index used as the alignment template.");

    // Optional averaging: build the template from the elementwise average of
    // this many consecutive traces starting at Reference trace, instead of
    // that one trace alone. A less noisy template — but only an improvement
    // if those traces are already close to aligned with each other; averaging
    // jittered traces blurs the very feature being searched for. Default 1 =
    // today's exact single-trace behavior.
    auto* sp_ref_count = new QSpinBox;
    sp_ref_count->setRange(1, h.num_traces);
    sp_ref_count->setValue(1);
    sp_ref_count->setToolTip(
        "Average this many consecutive traces (starting at Reference trace) "
        "into the template instead of using a single trace — reduces noise "
        "in the template, but only helps if those traces are already close "
        "to aligned with each other. 1 = use the reference trace alone.");

    // Reference region — in pipeline-processed sample units (see note above).
    auto* sp_ref_first = new QSpinBox;
    sp_ref_first->setRange(0, static_cast<int>(std::max<int64_t>(0, proc_total - 1)));
    sp_ref_first->setToolTip("Pipeline-processed sample index (after any active pipeline stages).");
    auto* sp_ref_len = new QSpinBox;
    sp_ref_len->setRange(2, static_cast<int>(std::max<int64_t>(2, proc_total)));
    sp_ref_len->setValue(static_cast<int>(std::min<int64_t>(200, proc_total)));
    sp_ref_len->setToolTip("Length in pipeline-processed samples.");

    // Seed from first crop range if one exists (crop ranges are always raw —
    // the plot's own coordinate system — so convert to processed here).
    if (!wsp->activePlot()->cropRanges().empty()) {
        auto [cs, ce] = wsp->activePlot()->cropRanges()[0];
        int64_t pcs = processedCountForRaw(wsp->activeTraces().pipeline, cs);
        int64_t pce = processedCountForRaw(wsp->activeTraces().pipeline, ce);
        sp_ref_first->setValue(static_cast<int>(pcs));
        sp_ref_len->setValue(static_cast<int>(std::max<int64_t>(2, pce - pcs)));
    }

    // "Draw on plot" button — puts the main plot into CropSelect mode;
    // when the user draws a region the spinboxes update automatically.
    auto* btn_draw = new QPushButton("Draw on plot →");
    btn_draw->setToolTip("Switch the main plot to crop-select mode.\n"
                         "Drag to mark the reference region — releasing the "
                         "mouse confirms it immediately, no Enter needed.");

    QObject::connect(btn_draw, &QPushButton::clicked, dlg, [=]() {
        wsp->activePlot()->clearCropRanges();
        wsp->activePlot()->setCropAutoConfirm(true);
        wsp->activePlot()->setMode(InteractionMode::CropSelect);
        btn_draw->setText("Drawing… (drag on plot)");
        btn_draw->setEnabled(false);
    });

    // A QObject parented to dlg so the connection is torn down when the dialog
    // closes, even if the user never finishes drawing.
    auto* crop_guard = new QObject(dlg);
    QObject::connect(wsp->activePlot(), &PlotWidget::cropRangesChanged, crop_guard, [=]() {
        const auto& ranges = wsp->activePlot()->cropRanges();
        if (ranges.empty()) return;
        auto [s, e] = ranges.back();
        int64_t ps = processedCountForRaw(wsp->activeTraces().pipeline, s);
        int64_t pe = processedCountForRaw(wsp->activeTraces().pipeline, e);
        sp_ref_first->setValue(static_cast<int>(ps));
        sp_ref_len->setValue(static_cast<int>(std::max<int64_t>(2, pe - ps)));
        // Restore normal mode and re-enable button
        wsp->activePlot()->setCropAutoConfirm(false);
        wsp->activePlot()->setMode(InteractionMode::Pan);
        btn_draw->setText("Draw on plot →");
        btn_draw->setEnabled(true);
    });

    // Restore Pan mode if the dialog is closed mid-draw
    QObject::connect(dlg, &QDialog::finished, dlg, [=](int) {
        wsp->activePlot()->setCropAutoConfirm(false);
        if (wsp->activePlot()->mode() == InteractionMode::CropSelect)
            wsp->activePlot()->setMode(InteractionMode::Pan);
    });

    auto* region_row = new QWidget;
    auto* region_hl  = new QHBoxLayout(region_row);
    region_hl->setContentsMargins(0, 0, 0, 0);
    region_hl->addWidget(new QLabel("First:"));
    region_hl->addWidget(sp_ref_first);
    region_hl->addWidget(new QLabel("Length:"));
    region_hl->addWidget(sp_ref_len);
    region_hl->addWidget(btn_draw);
    region_hl->addStretch();

    // Tile size — 0 (default) is today's untiled behavior. >0 splits each
    // trace into num_samples/tile_size independent tiles and computes one
    // shift per (trace, tile) pair — see runTiledAlignment().
    auto* sp_tile_size = new QSpinBox;
    sp_tile_size->setRange(0, static_cast<int>(std::min<int64_t>(INT32_MAX, h.num_samples)));
    sp_tile_size->setValue(0);
    sp_tile_size->setSpecialValueText("Whole trace");
    sp_tile_size->setToolTip(
        "Split each trace into num_samples/tile_size independent tiles and align "
        "each (trace, tile) pair separately — e.g. a capture that repeats the same "
        "operation N times back-to-back. Must evenly divide the trace's raw sample "
        "count. 0 = whole trace (today's untiled behavior).\n"
        "The reference region above is relative to the start of each tile, not the "
        "start of the trace. Keep the search half-window within one tile — this is "
        "not enforced, and a too-large search window can pull in a neighboring "
        "tile's samples.");

    // Method
    auto* combo_method = new QComboBox;
    combo_method->addItem("Peak alignment");
    combo_method->addItem("Cross-correlation");
    combo_method->setToolTip(
        "Peak: each trace's highest peak within the search window is matched "
        "to the reference peak.\n"
        "Cross-correlation: the reference region is used as a template; "
        "the lag with maximum normalised correlation is used.");

    // Search window — also in pipeline-processed sample units.
    auto* sp_search = new QSpinBox;
    sp_search->setRange(1, static_cast<int>(std::max<int64_t>(1, proc_total / 2)));
    sp_search->setValue(static_cast<int>(std::min<int64_t>(50, std::max<int64_t>(1, proc_total / 2))));
    sp_search->setToolTip("Maximum shift to consider (± pipeline-processed samples "
                          "around the reference position).");

    // Peak mode row (hidden for XCorr)
    auto* peak_row = new QWidget;
    auto* peak_hl  = new QHBoxLayout(peak_row);
    peak_hl->setContentsMargins(0, 0, 0, 0);
    auto* combo_peak = new QComboBox;
    combo_peak->addItem("Absolute max  |v|");
    combo_peak->addItem("Signed max");
    peak_hl->addWidget(new QLabel("Peak mode:"));
    peak_hl->addWidget(combo_peak);
    peak_hl->addStretch();

    // Discard-below-threshold row (Cross-correlation only)
    auto* corr_row = new QWidget;
    auto* corr_hl  = new QHBoxLayout(corr_row);
    corr_hl->setContentsMargins(0, 0, 0, 0);
    auto* chk_discard = new QCheckBox("Discard below correlation:");
    auto* sp_min_corr = new QDoubleSpinBox;
    sp_min_corr->setRange(-1.0, 1.0);
    sp_min_corr->setSingleStep(0.05);
    sp_min_corr->setDecimals(2);
    sp_min_corr->setValue(0.5);
    sp_min_corr->setEnabled(false);
    chk_discard->setToolTip(
        "Traces whose best normalised cross-correlation (NCC, -1..1) against "
        "the reference falls below this value are excluded rather than "
        "shifted — from this dialog's own output, and later from t-test/CPA/"
        "cross-correlation if the stored alignment is reused.");
    QObject::connect(chk_discard, &QCheckBox::toggled, sp_min_corr, &QDoubleSpinBox::setEnabled);
    corr_hl->addWidget(chk_discard);
    corr_hl->addWidget(sp_min_corr);
    corr_hl->addStretch();

    QObject::connect(combo_method, QOverload<int>::of(&QComboBox::currentIndexChanged),
            dlg, [peak_row, corr_row](int idx) {
                peak_row->setVisible(idx == 0);
                corr_row->setVisible(idx == 1);
            });
    // Cross-correlation is the usual choice, so it's the default.
    combo_method->setCurrentIndex(1);
    peak_row->setVisible(false);
    corr_row->setVisible(true);

    // Traces to align
    auto* sp_tr_first = new QSpinBox;
    sp_tr_first->setRange(0, h.num_traces - 1);
    sp_tr_first->setValue(wsp->shownFirstTrace());
    auto* sp_tr_count = new QSpinBox;
    sp_tr_count->setRange(1, h.num_traces);
    sp_tr_count->setValue(wsp->shownTraceCount());

    auto* tr_row = new QWidget;
    auto* tr_hl  = new QHBoxLayout(tr_row);
    tr_hl->setContentsMargins(0, 0, 0, 0);
    tr_hl->addWidget(new QLabel("First:"));
    tr_hl->addWidget(sp_tr_first);
    tr_hl->addWidget(new QLabel("Count:"));
    tr_hl->addWidget(sp_tr_count);
    auto* btn_tr_all = new QPushButton("All");
    btn_tr_all->setToolTip("First = 0, Count = every trace in the file.");
    int32_t h_num_traces = h.num_traces;
    QObject::connect(btn_tr_all, &QPushButton::clicked, dlg, [sp_tr_first, sp_tr_count, h_num_traces]() {
        sp_tr_first->setValue(0);
        sp_tr_count->setValue(h_num_traces);
    });
    tr_hl->addWidget(btn_tr_all);
    tr_hl->addStretch();

    fl->addRow("Reference trace:",   sp_ref);
    fl->addRow("Average reference over (traces):", sp_ref_count);
    fl->addRow("Reference region (pipeline samples):", region_row);
    fl->addRow("Tile size (samples, 0 = whole trace):", sp_tile_size);
    fl->addRow("Method:",            combo_method);
    fl->addRow("Search window ± (pipeline samples):", sp_search);
    fl->addRow(peak_row);
    fl->addRow(corr_row);
    fl->addRow("Traces:",            tr_row);
    vl->addWidget(grp);

    auto* run_row = new QWidget;
    auto* run_hl  = new QHBoxLayout(run_row);
    run_hl->setContentsMargins(0, 0, 0, 0);
    auto* btn_run = new QPushButton("Run");
    auto* btn_load_shifts = new QPushButton("Load Shifts from File…");
    btn_load_shifts->setToolTip(
        "Load a previously-exported (trace,offset) shift table instead of "
        "running a search — e.g. shifts computed elsewhere, or with some "
        "traces manually omitted.");
    run_hl->addWidget(btn_run);
    run_hl->addWidget(btn_load_shifts);
    vl->addWidget(run_row);

    // ── Results (shown after a successful run) ────────────────────────────────
    // Tile selector — shown only when the current result is tiled (Run with
    // Tile size > 0, or a loaded shift table, which is always untiled).
    // Drives showResults()'s displayed slice, "Show in New Window…"'s
    // preview, and the tile Apply to Main View bakes.
    auto* result_tile_row = new QWidget;
    auto* result_tile_hl  = new QHBoxLayout(result_tile_row);
    result_tile_hl->setContentsMargins(0, 0, 0, 0);
    result_tile_hl->addWidget(new QLabel("Tile:"));
    auto* sp_result_tile = new QSpinBox;
    sp_result_tile->setRange(0, 0);
    result_tile_hl->addWidget(sp_result_tile);
    result_tile_hl->addStretch();
    result_tile_row->setVisible(false);
    vl->addWidget(result_tile_row);

    auto* tbl = new QTableWidget(0, 3);
    tbl->setHorizontalHeaderLabels({"Trace", "Shift (samples)", "Correlation"});
    tbl->setEditTriggers(QAbstractItemView::NoEditTriggers);
    tbl->horizontalHeader()->setStretchLastSection(true);
    tbl->setMaximumHeight(220);
    tbl->hide();
    vl->addWidget(tbl);

    auto* lbl_discard_summary = new QLabel;
    lbl_discard_summary->setWordWrap(true);
    lbl_discard_summary->hide();
    vl->addWidget(lbl_discard_summary);

    // Output mode selector + show button (hidden until run completes)
    auto* output_row = new QWidget;
    auto* output_hl  = new QHBoxLayout(output_row);
    output_hl->setContentsMargins(0, 0, 0, 0);
    auto* combo_output = new QComboBox;
    combo_output->addItem("Full trace — pad with average");
    combo_output->addItem("Full trace — pad with zeros");
    combo_output->addItem("Crop to common range");
    combo_output->setToolTip(
        "Pad with average: fill the shifted-in region with the mean of each trace.\n"
        "Pad with zeros: fill with 0.\n"
        "Crop: trim all traces to the sample range where every trace has real data.\n"
        "Crop is unavailable when tiled — per-tile crop bounds reassembling into "
        "one trace is ambiguous.");
    // "Crop to common range" doesn't make sense when tiled (see tooltip
    // above) — disable that combo entry, and bounce a current selection of
    // it back to avg-pad, whenever Tile size is set.
    auto* combo_output_model = qobject_cast<QStandardItemModel*>(combo_output->model());
    auto updateCropAvailability = [=]() {
        bool tiled_now = sp_tile_size->value() > 0;
        if (combo_output_model) {
            if (auto* item = combo_output_model->item(2)) item->setEnabled(!tiled_now);
        }
        if (tiled_now && combo_output->currentIndex() == 2)
            combo_output->setCurrentIndex(0);
    };
    QObject::connect(sp_tile_size, QOverload<int>::of(&QSpinBox::valueChanged), dlg,
            [updateCropAvailability](int){ updateCropAvailability(); });
    updateCropAvailability();
    auto* btn_show  = new QPushButton("Show in New Window…");
    auto* btn_apply = new QPushButton(onAddToChain ? "Apply to Main View + Add to Chain"
                                                     : "Apply to Main View");
    btn_apply->setToolTip(onAddToChain
        ? "Replace the main plot with the aligned traces, and capture these exact "
          "parameters (method, range, reference, region, search window, threshold, "
          "output mode) as an Align step in the chain being built."
        : "Replace the main plot with the aligned traces.");
    auto* btn_export_shifts = new QPushButton("Export Shifts…");
    btn_export_shifts->setToolTip(
        "Save the (trace,offset) table shown above to a text file — omitted/"
        "discarded traces are left out, so it can later be reloaded with "
        "some traces intentionally excluded.");
    output_hl->addWidget(combo_output);
    output_hl->addWidget(btn_show);
    output_hl->addWidget(btn_apply);
    output_hl->addWidget(btn_export_shifts);
    output_row->hide();
    vl->addWidget(output_row);

    // Shared mutable state between Run and Show. result_ptr->shifts is the
    // flattened tile-aware array when result_tile_size_ptr's value is > 0
    // (size == num_traces*n_tiles), a plain per-trace array otherwise —
    // result_first_tr_ptr remembers the first_tr that produced it, so the
    // Tile selector's own valueChanged handler (which has no other way to
    // know it) can re-run showResults() with the right trace numbering.
    auto result_ptr           = std::make_shared<AlignResult>();
    auto result_tile_size_ptr = std::make_shared<int32_t>(0);
    auto result_first_tr_ptr  = std::make_shared<int32_t>(0);

    // Populates the results table + reveals the output controls from
    // whatever's currently in result_ptr — shared by a live Run and by
    // loading a shift table from a file, so both end up in the same state.
    // When tiled, result_ptr->shifts is the flattened
    // shifts[local_trace*n_tiles+tile_idx] array — iterates local_trace and
    // indexes accordingly, showing first_tr+local_trace (not first_tr+i) in
    // the Trace column, same as every other tile-aware consumer.
    auto showResults = [=](int32_t first_tr) {
        const int32_t tsz = *result_tile_size_ptr;
        const int32_t n_tiles = tsz > 0
            ? static_cast<int32_t>(h.num_samples / tsz) : 1;
        const int32_t sel_tile = std::clamp(
            static_cast<int32_t>(sp_result_tile->value()), 0, std::max(0, n_tiles - 1));
        const int32_t num_tr = (tsz > 0 && n_tiles > 0)
            ? static_cast<int32_t>(result_ptr->shifts.size()) / n_tiles
            : static_cast<int32_t>(result_ptr->shifts.size());
        const auto& scores = result_ptr->scores;
        int n_discarded = 0;
        tbl->setRowCount(0);
        for (int local_trace = 0; local_trace < num_tr; local_trace++) {
            int idx = (tsz > 0) ? local_trace * n_tiles + sel_tile : local_trace;
            int row = tbl->rowCount();
            tbl->insertRow(row);
            const int32_t shift = result_ptr->shifts[static_cast<size_t>(idx)];
            const bool discarded = (shift == kAlignDiscardShift);
            if (discarded) n_discarded++;

            auto* item_trace = new QTableWidgetItem(QString::number(first_tr + local_trace));
            auto* item_shift = new QTableWidgetItem(
                discarded ? QString("discarded") : QString::number(shift));
            auto* item_score = new QTableWidgetItem(
                (idx < static_cast<int>(scores.size()))
                    ? QString::number(scores[static_cast<size_t>(idx)], 'f', 3)
                    : QString());
            if (discarded) {
                for (auto* item : {item_trace, item_shift, item_score}) {
                    item->setBackground(QColor(255, 200, 200));
                    item->setForeground(QColor(150, 0, 0));
                }
            }
            tbl->setItem(row, 0, item_trace);
            tbl->setItem(row, 1, item_shift);
            tbl->setItem(row, 2, item_score);
        }
        tbl->show();

        if (n_discarded > 0) {
            lbl_discard_summary->setText(
                QString("%1 of %2 traces discarded/omitted.").arg(n_discarded).arg(num_tr));
            lbl_discard_summary->show();
        } else {
            lbl_discard_summary->hide();
        }

        result_tile_row->setVisible(tsz > 0);
        if (tsz > 0) {
            QSignalBlocker blocker(sp_result_tile);   // avoid re-entering showResults
            sp_result_tile->setRange(0, std::max(0, n_tiles - 1));
            sp_result_tile->setValue(sel_tile);
        }
        output_row->show();
        dlg->adjustSize();
    };
    QObject::connect(sp_result_tile, QOverload<int>::of(&QSpinBox::valueChanged), dlg,
            [=](int){ showResults(*result_first_tr_ptr); });

    // ── Run ──────────────────────────────────────────────────────────────────
    QObject::connect(btn_run, &QPushButton::clicked, dlg, [=]() {
        if (!wsp->returnToFile(dlg_file, dlg)) return;
        int32_t first_tr = static_cast<int32_t>(sp_tr_first->value());
        int32_t num_tr   = static_cast<int32_t>(sp_tr_count->value());
        num_tr = std::min(num_tr, h.num_traces - first_tr);
        if (num_tr <= 0) {
            QMessageBox::warning(dlg, "Align Traces", "No traces in range.");
            return;
        }

        int32_t ref_abs = static_cast<int32_t>(sp_ref->value());
        int32_t ref_off = ref_abs - first_tr;
        if (ref_off < 0 || ref_off >= num_tr) {
            QMessageBox::warning(dlg, "Align Traces",
                QString("Reference trace %1 is outside the selected range [%2, %3).")
                    .arg(ref_abs).arg(first_tr).arg(first_tr + num_tr));
            return;
        }
        int32_t ref_count = static_cast<int32_t>(sp_ref_count->value());

        // sp_ref_first/sp_ref_len/sp_search are pipeline-processed sample
        // units (see comment at the top of showAlignDialog); convert to raw
        // sample positions/counts here, right before calling into align.cpp,
        // which — like the rest of the app — works in raw terms and applies
        // the pipeline itself.
        // Copies: the progress loop below runs the event loop, where the tab
        // can be closed or its pipeline edited.
        const auto pipeline_now = wsp->activeTraces().pipeline;
        const std::shared_ptr<TrsFile> file_now = wsp->activeTraces().file;
        int64_t proc_ref_first = static_cast<int64_t>(sp_ref_first->value());
        int64_t proc_ref_end   = proc_ref_first + static_cast<int64_t>(sp_ref_len->value());
        int64_t ref_first = rawStartForProcessedIndex(pipeline_now, proc_ref_first, h.num_samples);
        int64_t ref_end   = rawCountForProcessedCount(pipeline_now, proc_ref_end,   h.num_samples);
        int64_t ref_len   = std::max<int64_t>(1, ref_end - ref_first);
        int32_t shalf     = static_cast<int32_t>(std::max<int64_t>(1,
            rawStartForProcessedIndex(pipeline_now, sp_search->value(), h.num_samples)));
        bool    use_abs   = (combo_peak->currentIndex() == 0);
        bool    is_peak   = (combo_method->currentIndex() == 0);

        QProgressDialog prog(
            is_peak ? "Finding peaks…" : "Cross-correlating…",
            "Cancel", 0, num_tr, dlg);
        prog.setWindowModality(Qt::WindowModal);
        prog.setMinimumDuration(300);
        prog.setValue(0);

        auto progress_fn = [&](int done, int total) -> bool {
            prog.setValue(done);
            prog.setMaximum(total);
            QApplication::processEvents();
            return !prog.wasCanceled();
        };

        const bool  discard_enabled = !is_peak && chk_discard->isChecked();
        const float min_corr        = discard_enabled
            ? static_cast<float>(sp_min_corr->value()) : -2.0f;
        const int32_t tile_size_val = static_cast<int32_t>(sp_tile_size->value());

        std::string err;
        bool ok;
        if (tile_size_val > 0) {
            ok = runTiledAlignment(file_now.get(), pipeline_now,
                                    first_tr, num_tr, ref_off, ref_count,
                                    ref_first, ref_len, shalf, tile_size_val,
                                    is_peak, use_abs, min_corr,
                                    *result_ptr, progress_fn, err);
        } else if (is_peak) {
            ok = alignByPeak(file_now.get(), pipeline_now,
                             first_tr, num_tr, ref_off, ref_count,
                             ref_first, ref_len, shalf, use_abs,
                             *result_ptr, progress_fn, err);
        } else {
            ok = alignByXCorr(file_now.get(), pipeline_now,
                              first_tr, num_tr, ref_off, ref_count,
                              ref_first, ref_len, shalf, min_corr,
                              *result_ptr, progress_fn, err);
        }
        prog.setValue(prog.maximum());

        if (!ok) {
            if (!err.empty())
                QMessageBox::critical(dlg, "Alignment failed",
                                      QString::fromStdString(err));
            return;
        }

        *result_tile_size_ptr = tile_size_val;
        *result_first_tr_ptr  = first_tr;
        // A tiled result can't round-trip through the flat (trace,offset)
        // CSV format — see the Export Shifts handler below.
        btn_export_shifts->setEnabled(tile_size_val == 0);
        btn_export_shifts->setToolTip(tile_size_val == 0
            ? "Save the (trace,offset) table shown above to a text file — omitted/"
              "discarded traces are left out, so it can later be reloaded with "
              "some traces intentionally excluded."
            : "Export/Load Shifts doesn't support tiled alignment yet — use the "
              "per-tile Export (TRS/NPY/NPZ) buttons instead.");
        showResults(first_tr);
    });

    // ── Load shifts from file ───────────────────────────────────────────────
    // File format: one "trace,offset" pair per line (blank lines and lines
    // starting with '#' are ignored). Trace numbers not present in the file
    // are treated as discarded/omitted, same as a live run's threshold
    // filter — so a hand-edited or filtered export can leave traces out.
    QObject::connect(btn_load_shifts, &QPushButton::clicked, dlg, [=]() {
        QString path = QFileDialog::getOpenFileName(dlg, "Load alignment shifts",
                                                     recentDir("align_shifts"),
                                                     "Shift tables (*.csv *.txt);;All files (*)");
        if (path.isEmpty()) return;
        updateRecentDir("align_shifts", path);

        int32_t first_tr = 0;
        int bad_lines = 0;
        QString err;
        if (!loadShiftsCsv(path, first_tr, result_ptr->shifts, err, &bad_lines)) {
            QMessageBox::critical(dlg, "Load failed", err);
            return;
        }
        result_ptr->scores.clear();   // not available from a file — table shows blank scores
        // A loaded (trace,offset) CSV is always a flat, untiled table.
        *result_tile_size_ptr = 0;
        *result_first_tr_ptr  = first_tr;
        btn_export_shifts->setEnabled(true);
        btn_export_shifts->setToolTip(
            "Save the (trace,offset) table shown above to a text file — omitted/"
            "discarded traces are left out, so it can later be reloaded with "
            "some traces intentionally excluded.");

        sp_tr_first->setValue(first_tr);
        sp_tr_count->setValue(static_cast<int>(result_ptr->shifts.size()));
        showResults(first_tr);

        if (bad_lines > 0)
            QMessageBox::warning(dlg, "Load shifts",
                QString("Loaded %1 trace(s); skipped %2 unparseable line(s).")
                    .arg(result_ptr->shifts.size()).arg(bad_lines));
    });

    // ── Export shifts to file ───────────────────────────────────────────────
    // saveShiftsCsv()'s flat (trace,offset) format has no room for a tile
    // axis, so exporting a tiled result_ptr->shifts (btn_export_shifts is
    // also disabled in that case — this is a belt-and-braces guard) would
    // silently write the wrong thing rather than erroring.
    QObject::connect(btn_export_shifts, &QPushButton::clicked, dlg, [=]() {
        if (result_ptr->shifts.empty()) return;
        if (*result_tile_size_ptr > 0) {
            QMessageBox::critical(dlg, "Export Shifts",
                "Export/Load Shifts doesn't support tiled alignment yet — use the "
                "per-tile Export (TRS/NPY/NPZ) buttons instead.");
            return;
        }
        QString path = QFileDialog::getSaveFileName(dlg, "Export alignment shifts",
                                                     recentDir("align_shifts"),
                                                     "CSV files (*.csv);;All files (*)");
        if (path.isEmpty()) return;
        updateRecentDir("align_shifts", path);

        int32_t first_tr = static_cast<int32_t>(sp_tr_first->value());
        int32_t n_written = static_cast<int32_t>(std::count_if(
            result_ptr->shifts.begin(), result_ptr->shifts.end(),
            [](int32_t s) { return s != kAlignDiscardShift; }));
        QString err;
        if (!saveShiftsCsv(path, first_tr, result_ptr->shifts, err)) {
            QMessageBox::critical(dlg, "Export failed", err);
            return;
        }
        QMessageBox::information(dlg, "Export complete",
            QString("Saved %1 trace shift(s) to:\n%2").arg(n_written).arg(path));
    });

    // ── Show aligned traces ───────────────────────────────────────────────────
    // Builds aligned trace data into a PlotWidget from the dialog's current
    // result/range/output-mode — thin wrapper around buildAlignedTraces(),
    // which also backs the Chain "Align" step (see mainwindow.h). Resolves
    // the selected tile (if any) via sliceAlignmentTile() first, since
    // result_ptr->shifts may still be the flattened tile-aware array.
    auto buildAligned = [=](PlotWidget* pw, int max_display = INT_MAX) -> bool {
        int32_t tsz = *result_tile_size_ptr;
        int32_t tile_idx = tsz > 0 ? static_cast<int32_t>(sp_result_tile->value()) : 0;
        ResolvedAlignment resolved = sliceAlignmentTile(result_ptr->shifts, tsz, h.num_samples,
                                                          tile_idx, 0, h.num_samples);
        return wsp->drawAlignedTraces(pw, resolved.shifts,
                                   static_cast<int32_t>(sp_tr_first->value()),
                                   combo_output->currentIndex(), max_display, dlg,
                                   resolved.first_sample, resolved.n_samples);
    };

    QObject::connect(btn_show, &QPushButton::clicked, dlg, [=]() {
        if (!wsp->returnToFile(dlg_file, dlg)) return;
        if (result_ptr->shifts.empty()) return;
        int32_t tsz = *result_tile_size_ptr;
        int32_t tile_idx = tsz > 0 ? static_cast<int32_t>(sp_result_tile->value()) : 0;
        ResolvedAlignment resolved = sliceAlignmentTile(result_ptr->shifts, tsz, h.num_samples,
                                                          tile_idx, 0, h.num_samples);
        int32_t num_tr = static_cast<int32_t>(std::count_if(
            resolved.shifts.begin(), resolved.shifts.end(),
            [](int32_t s) { return s != kAlignDiscardShift; }));

        auto* vdlg = new QDialog(dlg);
        vdlg->setWindowTitle(QString("Aligned traces — %1 traces%2").arg(num_tr)
                                 .arg(tsz > 0 ? QString(" (tile %1)").arg(tile_idx) : QString()));
        vdlg->setAttribute(Qt::WA_DeleteOnClose);
        auto* vl2 = new QVBoxLayout(vdlg);
        auto* pw  = new PlotWidget(vdlg);
        vl2->addWidget(pw);

        if (!buildAligned(pw)) { vdlg->deleteLater(); return; }

        pw->resetView();
        vdlg->resize(1100, 500);
        vdlg->show();
    });

    QObject::connect(btn_apply, &QPushButton::clicked, dlg, [=]() {
        if (!wsp->returnToFile(dlg_file, dlg)) return;
        if (result_ptr->shifts.empty()) return;
        const int32_t tsz = *result_tile_size_ptr;
        // The tile applied is whatever the current result was actually
        // produced with (result_tile_size_ptr), not sp_tile_size's live
        // value — the user may have changed Tile size after Running without
        // Running again, in which case result_ptr->shifts is still shaped
        // for the old tile_size and must be resolved accordingly.
        const int32_t apply_tile_idx = tsz > 0 ? static_cast<int32_t>(sp_result_tile->value()) : 0;
        QString err;
        if (!wsp->applyAlignment(result_ptr->shifts,
                                       static_cast<int32_t>(sp_tr_first->value()),
                                       combo_output->currentIndex(), tsz, apply_tile_idx, dlg, err))
            return;   // buildAlignedTraces() already showed the warning, if any

        if (onAddToChain) {
            // Same fields btn_run just used to produce result_ptr->shifts —
            // captured from the dialog's own widgets rather than duplicated
            // into a separate blind parameter form, so adding an Align step
            // to a chain means actually running it against the current view
            // first, same as using this dialog normally.
            ChainStep s;
            s.kind            = ChainStep::Kind::Align;
            s.align_method    = combo_method->currentIndex();
            s.first_trace     = static_cast<int32_t>(sp_tr_first->value());
            s.trace_count     = static_cast<int32_t>(sp_tr_count->value());
            s.ref_offset      = static_cast<int32_t>(sp_ref->value()) - s.first_trace;
            s.ref_count       = static_cast<int32_t>(sp_ref_count->value());
            s.ref_first       = static_cast<int64_t>(sp_ref_first->value());
            s.ref_len         = static_cast<int64_t>(sp_ref_len->value());
            s.search_half     = static_cast<int32_t>(sp_search->value());
            s.peak_use_abs    = (combo_peak->currentIndex() == 0);
            s.discard_enabled = chk_discard->isChecked();
            s.min_corr        = sp_min_corr->value();
            s.output_mode     = combo_output->currentIndex();
            s.align_tile_size    = tsz;
            s.align_preview_tile = apply_tile_idx;
            onAddToChain(s);
        }
        dlg->accept();
    });

    dlg->resize(480, 220);
    dlg->show();
}
