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
    // The tab's own stage objects: for showing and measuring the pipeline, and
    // for noticing that it was edited.
    auto displayed_pipeline = std::make_shared<std::vector<std::shared_ptr<ITransform>>>(src.stages);

    auto* dlg = new QDialog(win);
    dlg->setWindowTitle("Align Traces");
    dlg->setAttribute(Qt::WA_DeleteOnClose);
    auto* vl = new QVBoxLayout(dlg);
    auto* lbl_pipeline = new QLabel;
    lbl_pipeline->setTextFormat(Qt::PlainText);
    lbl_pipeline->setWordWrap(true);
    vl->addWidget(lbl_pipeline);
    auto showPipeline = [=]() {
        lbl_pipeline->setText(displayed_pipeline->empty()
            ? QString("Calculate shifts from the source samples")
            : QString("Calculate shifts using %1").arg(describePipeline(*displayed_pipeline)));
    };
    showPipeline();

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

    const QPointer<PlotWidget> source_plot = wsp->activePlot();
    QObject::connect(btn_draw, &QPushButton::clicked, dlg, [=]() {
        if (!source_plot || !wsp->returnToFile(dlg_file, dlg)) return;
        source_plot->clearCropRanges();
        source_plot->setCropAutoConfirm(true);
        source_plot->setMode(InteractionMode::CropSelect);
        btn_draw->setText("Drawing… (drag on plot)");
        btn_draw->setEnabled(false);
    });

    QObject::connect(source_plot, &PlotWidget::cropRangesChanged, dlg, [=]() {
        const auto& ranges = source_plot->cropRanges();
        if (btn_draw->isEnabled() || ranges.empty()) return;
        auto [s, e] = ranges.back();
        int64_t ps = processedCountForRaw(*displayed_pipeline, s);
        int64_t pe = processedCountForRaw(*displayed_pipeline, e);
        sp_ref_first->setValue(static_cast<int>(ps));
        sp_ref_len->setValue(static_cast<int>(std::max<int64_t>(2, pe - ps)));
        // Restore normal mode and re-enable button
        source_plot->setCropAutoConfirm(false);
        source_plot->setMode(InteractionMode::Pan);
        btn_draw->setText("Draw on plot →");
        btn_draw->setEnabled(true);
    });

    // Restore Pan mode if the dialog is closed mid-draw
    QObject::connect(dlg, &QDialog::finished, dlg, [=](int) {
        if (!source_plot || btn_draw->isEnabled()) return;
        source_plot->setCropAutoConfirm(false);
        if (source_plot->mode() == InteractionMode::CropSelect)
            source_plot->setMode(InteractionMode::Pan);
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
    auto* btn_run = new QPushButton("Calculate Alignment");
    auto* btn_load_shifts = new QPushButton("Load Shifts from File…");
    btn_load_shifts->setToolTip(
        "Load a previously-exported (trace,offset) shift table instead of "
        "running a search — e.g. shifts computed elsewhere, or with some "
        "traces manually omitted.");
    run_hl->addWidget(btn_run);
    run_hl->addWidget(btn_load_shifts);
    btn_load_shifts->setVisible(!onAddToChain);
    if (onAddToChain) {
        auto* lbl_import = new QLabel("For a CSV, use Add step → Load Shifts in the Chain Editor.");
        lbl_import->setWordWrap(true);
        vl->addWidget(lbl_import);
    }
    vl->addWidget(run_row);

    auto* lbl_result_state = new QLabel("Calculate or load shifts, then choose whether to use them for this dataset.");
    if (onAddToChain)
        lbl_result_state->setText("Calculate shifts, then use them for this dataset and add the settings to the chain.");
    lbl_result_state->setWordWrap(true);
    vl->addWidget(lbl_result_state);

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
    auto* combo_output_model = qobject_cast<QStandardItemModel*>(combo_output->model());
    auto* btn_show  = new QPushButton("Preview Aligned Traces…");
    auto* btn_apply = new QPushButton(onAddToChain ? "Use Alignment and Add to Chain"
                                                     : "Use Alignment for This Dataset");
    btn_apply->setToolTip("Make these shifts active for supported analyses and trace exports, "
                          "and show an aligned preview in the main plot.");
    auto* btn_export_shifts = new QPushButton("Save Shift Table (CSV)…");
    btn_export_shifts->setToolTip("Write trace IDs and offsets. The active alignment stays as it is.");
    auto* output_buttons = new QHBoxLayout;
    output_hl->addWidget(new QLabel("Preview edges"));
    output_hl->addWidget(combo_output);
    output_hl->addStretch();
    output_buttons->addWidget(btn_show);
    output_buttons->addWidget(btn_export_shifts);
    output_buttons->addWidget(btn_apply);
    output_row->hide();
    auto* results_layout = new QVBoxLayout;
    results_layout->addWidget(output_row);
    results_layout->addLayout(output_buttons);
    vl->addLayout(results_layout);

    struct AlignmentDraft {
        AlignResult result;
        ChainStep settings;
        bool stale = false;
        bool loaded = false;
        int input_revision = 0;
    };
    auto draft = std::make_shared<AlignmentDraft>();
    auto refreshDraftActions = [=]() {
        const bool available = !draft->result.shifts.empty();
        const bool current = available && !draft->stale;
        const bool tiled = draft->settings.align_tile_size > 0;
        output_row->setVisible(available);
        btn_show->setVisible(available);
        btn_apply->setVisible(available);
        btn_export_shifts->setVisible(available);
        btn_show->setEnabled(current);
        btn_apply->setEnabled(current);
        btn_export_shifts->setEnabled(current && !tiled);
        btn_export_shifts->setToolTip(tiled
            ? "A CSV stores one offset per trace. To write aligned samples for a tile, use a trace export."
            : "Write trace IDs and offsets. The active alignment stays as it is.");
        if (combo_output_model)
            if (auto* item = combo_output_model->item(2)) item->setEnabled(!tiled);
        if (tiled && combo_output->currentIndex() == 2) combo_output->setCurrentIndex(0);
        if (available)
            lbl_result_state->setText(draft->stale
                ? (draft->loaded ? "Inputs changed. Load the shift table again or calculate new shifts."
                                 : "Inputs changed. Calculate alignment again to use these settings.")
                : "Shifts ready. Use Alignment activates them for this dataset.");
    };
    refreshDraftActions();

    auto invalidateDraft = [=]() {
        ++draft->input_revision;
        draft->stale = true;
        refreshDraftActions();
    };
    for (auto* input : {sp_tr_first, sp_tr_count, sp_ref, sp_ref_count, sp_ref_first,
                        sp_ref_len, sp_search, sp_tile_size})
        QObject::connect(input, QOverload<int>::of(&QSpinBox::valueChanged), dlg, invalidateDraft);
    for (auto* input : {combo_method, combo_peak})
        QObject::connect(input, QOverload<int>::of(&QComboBox::currentIndexChanged), dlg, invalidateDraft);
    QObject::connect(chk_discard, &QCheckBox::toggled, dlg, invalidateDraft);
    QObject::connect(sp_min_corr, QOverload<double>::of(&QDoubleSpinBox::valueChanged), dlg, invalidateDraft);

    wsp->onPipelineChanged(dlg, [=]() {
        const TraceSource cur = wsp->tracesOf(dlg_file);
        if (!cur.file || cur.stages == *displayed_pipeline) return;
        *displayed_pipeline = cur.stages;
        showPipeline();
        const int64_t samples = processedCountForRaw(*displayed_pipeline, h.num_samples);
        const QSignalBlocker block_first(sp_ref_first), block_len(sp_ref_len), block_search(sp_search);
        sp_ref_first->setMaximum(static_cast<int>(std::clamp<int64_t>(samples - 1, 0, INT_MAX)));
        sp_ref_len->setMaximum(static_cast<int>(std::clamp<int64_t>(samples, 2, INT_MAX)));
        sp_search->setMaximum(static_cast<int>(std::clamp<int64_t>(samples / 2, 1, INT_MAX)));
        // Imported offsets are in source sample units and can use any pipeline.
        if (!draft->loaded) invalidateDraft();
    });

    // Populates the results table + reveals the output controls from
    // the current draft — shared by a live Run and by
    // loading a shift table from a file, so both end up in the same state.
    // When tiled, draft->result.shifts is the flattened
    // shifts[local_trace*n_tiles+tile_idx] array — iterates local_trace and
    // indexes accordingly, showing first_tr+local_trace (not first_tr+i) in
    // the Trace column, same as every other tile-aware consumer.
    auto showResults = [=]() {
        const int32_t first_tr = draft->settings.first_trace;
        const int32_t tsz = draft->settings.align_tile_size;
        const int32_t n_tiles = tsz > 0
            ? static_cast<int32_t>(h.num_samples / tsz) : 1;
        const int32_t sel_tile = std::clamp(
            static_cast<int32_t>(sp_result_tile->value()), 0, std::max(0, n_tiles - 1));
        const int32_t num_tr = (tsz > 0 && n_tiles > 0)
            ? static_cast<int32_t>(draft->result.shifts.size()) / n_tiles
            : static_cast<int32_t>(draft->result.shifts.size());
        const auto& scores = draft->result.scores;
        int n_discarded = 0;
        tbl->setRowCount(0);
        for (int local_trace = 0; local_trace < num_tr; local_trace++) {
            int idx = (tsz > 0) ? local_trace * n_tiles + sel_tile : local_trace;
            int row = tbl->rowCount();
            tbl->insertRow(row);
            const int32_t shift = draft->result.shifts[static_cast<size_t>(idx)];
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
        refreshDraftActions();
        dlg->adjustSize();
    };
    QObject::connect(sp_result_tile, QOverload<int>::of(&QSpinBox::valueChanged), dlg,
            [=](int){ showResults(); });

    // ── Run ──────────────────────────────────────────────────────────────────
    QObject::connect(btn_run, &QPushButton::clicked, dlg, [=]() {
        if (!wsp->returnToFile(dlg_file, dlg)) return;
        ChainStep settings;
        settings.kind = ChainStep::Kind::Align;
        settings.align_method = combo_method->currentIndex();
        settings.first_trace = sp_tr_first->value();
        settings.trace_count = std::min(sp_tr_count->value(), h.num_traces - settings.first_trace);
        settings.ref_offset = sp_ref->value() - settings.first_trace;
        settings.ref_count = sp_ref_count->value();
        settings.ref_first = sp_ref_first->value();
        settings.ref_len = sp_ref_len->value();
        settings.search_half = sp_search->value();
        settings.peak_use_abs = combo_peak->currentIndex() == 0;
        const bool is_peak = settings.align_method == 0;
        settings.discard_enabled = !is_peak && chk_discard->isChecked();
        settings.min_corr = sp_min_corr->value();
        settings.align_tile_size = sp_tile_size->value();

        if (settings.trace_count <= 0) {
            QMessageBox::warning(dlg, "Align Traces", "No traces in range.");
            return;
        }
        if (settings.ref_offset < 0 || settings.ref_offset >= settings.trace_count) {
            QMessageBox::warning(dlg, "Align Traces",
                QString("Reference trace %1 is outside the selected range [%2, %3).")
                    .arg(sp_ref->value()).arg(settings.first_trace)
                    .arg(settings.first_trace + settings.trace_count));
            return;
        }

        // Alignment works in source samples, while the form uses processed samples.
        const auto pipeline_now = wsp->activeTraces().pipeline;
        const auto file_now = wsp->activeTraces().file;
        const int input_revision = draft->input_revision;
        const int64_t ref_first = rawStartForProcessedIndex(pipeline_now, settings.ref_first, h.num_samples);
        const int64_t ref_end = rawCountForProcessedCount(
            pipeline_now, settings.ref_first + settings.ref_len, h.num_samples);
        const int64_t ref_len = std::max<int64_t>(1, ref_end - ref_first);
        const int32_t shalf = static_cast<int32_t>(std::max<int64_t>(1,
            rawStartForProcessedIndex(pipeline_now, settings.search_half, h.num_samples)));
        const float min_corr = settings.discard_enabled ? static_cast<float>(settings.min_corr) : -2.0f;

        QProgressDialog prog(
            is_peak ? "Finding peaks…" : "Cross-correlating…",
            "Cancel", 0, settings.trace_count, dlg);
        prog.setWindowModality(Qt::WindowModal);
        prog.setMinimumDuration(300);
        prog.setValue(0);

        auto progress_fn = [&](int done, int total) -> bool {
            prog.setValue(done);
            prog.setMaximum(total);
            QApplication::processEvents();
            return !prog.wasCanceled();
        };

        AlignResult result;
        std::string err;
        bool ok;
        if (settings.align_tile_size > 0) {
            ok = runTiledAlignment(file_now.get(), pipeline_now,
                                    settings.first_trace, settings.trace_count, settings.ref_offset, settings.ref_count,
                                    ref_first, ref_len, shalf, settings.align_tile_size,
                                    is_peak, settings.peak_use_abs, min_corr, result, progress_fn, err);
        } else if (is_peak) {
            ok = alignByPeak(file_now.get(), pipeline_now,
                             settings.first_trace, settings.trace_count, settings.ref_offset, settings.ref_count,
                             ref_first, ref_len, shalf, settings.peak_use_abs, result, progress_fn, err);
        } else {
            ok = alignByXCorr(file_now.get(), pipeline_now,
                              settings.first_trace, settings.trace_count, settings.ref_offset, settings.ref_count,
                              ref_first, ref_len, shalf, min_corr, result, progress_fn, err);
        }
        prog.setValue(prog.maximum());

        if (!ok) {
            if (!err.empty())
                QMessageBox::critical(dlg, "Alignment failed",
                                      QString::fromStdString(err));
            return;
        }

        draft->result = std::move(result);
        draft->settings = settings;
        draft->stale = draft->input_revision != input_revision;
        draft->loaded = false;
        showResults();
    });

    // ── Load shifts from file ───────────────────────────────────────────────
    // File format: one "trace,offset" pair per line (blank lines and lines
    // starting with '#' are ignored). Trace numbers not present in the file
    // are treated as discarded/omitted, same as a live run's threshold
    // filter — so a hand-edited or filtered export can leave traces out.
    QObject::connect(btn_load_shifts, &QPushButton::clicked, dlg, [=]() {
        QString path = wsp->pickOpenFile(dlg, "Load alignment shifts",
                                                     recentDir("align_shifts"),
                                                     "Shift tables (*.csv *.txt);;All files (*)");
        if (path.isEmpty()) return;
        updateRecentDir("align_shifts", path);

        int32_t first_tr = 0;
        int bad_lines = 0;
        QString err;
        AlignResult result;
        if (!loadShiftsCsv(path, first_tr, result.shifts, err, &bad_lines)) {
            QMessageBox::critical(dlg, "Load failed", err);
            return;
        }
        if (first_tr < 0 || first_tr >= h.num_traces ||
            result.shifts.size() > static_cast<size_t>(h.num_traces - first_tr)) {
            QMessageBox::warning(dlg, "Load shifts", "The shift table contains trace IDs outside this dataset.");
            return;
        }
        draft->result = std::move(result);
        draft->settings = {};
        draft->settings.first_trace = first_tr;
        draft->settings.trace_count = static_cast<int32_t>(draft->result.shifts.size());
        draft->stale = false;
        draft->loaded = true;
        {
            const QSignalBlocker block_first(sp_tr_first), block_count(sp_tr_count), block_tile(sp_tile_size);
            sp_tr_first->setValue(first_tr);
            sp_tr_count->setValue(draft->settings.trace_count);
            sp_tile_size->setValue(0);
        }
        showResults();

        if (bad_lines > 0)
            QMessageBox::warning(dlg, "Load shifts",
                QString("Loaded %1 trace(s); skipped %2 unparseable line(s).")
                    .arg(draft->result.shifts.size()).arg(bad_lines));
    });

    // ── Export shifts to file ───────────────────────────────────────────────
    // saveShiftsCsv()'s flat (trace,offset) format has no room for a tile
    // axis, so exporting a tiled draft->result.shifts (btn_export_shifts is
    // also disabled in that case — this is a belt-and-braces guard) would
    // silently write the wrong thing rather than erroring.
    QObject::connect(btn_export_shifts, &QPushButton::clicked, dlg, [=]() {
        if (draft->stale || draft->result.shifts.empty()) return;
        if (draft->settings.align_tile_size > 0) {
            QMessageBox::critical(dlg, "Export Shifts",
                "Export/Load Shifts doesn't support tiled alignment yet — use the "
                "per-tile Export (TRS/NPY/NPZ) buttons instead.");
            return;
        }
        QString path = wsp->pickSaveFile(dlg, "Export alignment shifts",
                                                     recentDir("align_shifts"),
                                                     "CSV files (*.csv);;All files (*)");
        if (path.isEmpty()) return;
        updateRecentDir("align_shifts", path);

        const int32_t first_tr = draft->settings.first_trace;
        int32_t n_written = static_cast<int32_t>(std::count_if(
            draft->result.shifts.begin(), draft->result.shifts.end(),
            [](int32_t s) { return s != kAlignDiscardShift; }));
        QString err;
        if (!saveShiftsCsv(path, first_tr, draft->result.shifts, err)) {
            QMessageBox::critical(dlg, "Export failed", err);
            return;
        }
        QMessageBox::information(dlg, "Export complete",
            QString("Saved %1 trace shift(s) to:\n%2").arg(n_written).arg(path));
    });

    // ── Show aligned traces ───────────────────────────────────────────────────
    // Builds aligned trace data into a PlotWidget from the dialog's current
    // result/range/output-mode — thin wrapper around wsp->drawAlignedTraces(),
    // which also backs the Chain "Align" step (see mainwindow.h). Resolves
    // the selected tile (if any) via sliceAlignmentTile() first, since
    // draft->result.shifts may still be the flattened tile-aware array.
    QObject::connect(btn_show, &QPushButton::clicked, dlg, [=]() {
        if (!wsp->returnToFile(dlg_file, dlg)) return;
        if (draft->stale || draft->result.shifts.empty()) return;
        int32_t tsz = draft->settings.align_tile_size;
        int32_t tile_idx = tsz > 0 ? static_cast<int32_t>(sp_result_tile->value()) : 0;
        ResolvedAlignment resolved = sliceAlignmentTile(draft->result.shifts, tsz, h.num_samples,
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

        if (!wsp->drawAlignedTraces(pw, resolved, draft->settings.first_trace,
                                combo_output->currentIndex(), INT_MAX, dlg)) {
            vdlg->deleteLater();
            return;
        }

        pw->resetView();
        vdlg->resize(1100, 500);
        vdlg->show();
    });

    QObject::connect(btn_apply, &QPushButton::clicked, dlg, [=]() {
        if (!wsp->returnToFile(dlg_file, dlg)) return;
        if (draft->stale || draft->result.shifts.empty()) return;
        ChainStep settings = draft->settings;
        settings.output_mode = combo_output->currentIndex();
        settings.align_preview_tile = settings.align_tile_size > 0 ? sp_result_tile->value() : 0;
        QString err;
        if (!wsp->applyAlignment(draft->result.shifts, settings.first_trace, settings.output_mode,
                                       settings.align_tile_size, settings.align_preview_tile, dlg, err))
            return;

        if (onAddToChain) onAddToChain(settings);
        dlg->accept();
    });

    dlg->resize(480, 220);
    dlg->show();
}
