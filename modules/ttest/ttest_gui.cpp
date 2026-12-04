// The t-test: its configuration dialog with every kind of run it starts
// (first and higher order, live, patterns, bivariate, distance correlation,
// every bit of a label), and the Chain Editor's "Run T-test" step. The result
// views are in ttest_results_gui.cpp, the computation in the core
// (inc/ttest_run.h and its neighbours).

#include "align.h"
#include "analysis_registry.h"
#include "bit_scan.h"
#include "chain.h"
#include "dcor.h"
#include "figure_dialog.h"
#include "gui_common.h"
#include "heatmap_widget.h"
#include "heatmap_window.h"
#include "job_manager.h"
#include "movable_dialog.h"
#include "pattern_align.h"
#include "plot_widget.h"
#include "theme.h"
#include "ttest.h"
#include "ttest_bivariate.h"
#include "ttest_dcor.h"
#include "ttest_gui.h"
#include "ttest_results_gui.h"
#include "ttest_run.h"
#include "workspace.h"

#include <algorithm>
#include <cmath>
#include <numeric>

// ---------------------------------------------------------------------------
// Parallelised Welch t-test accumulation + compute — shared by
// showTTestDialog(*wsp, ) and the Chain "Run T-test" step. shifts empty => no
// alignment; shift == kAlignDiscardShift excludes that trace. Returns false
// on failure: err == "Cancelled." for a user cancel or a declined memory
// warning (not worth reporting as an error), otherwise a real failure
// message from TTestAccumulator::compute().
// ---------------------------------------------------------------------------
// Asked here, before a run is submitted, because computeTTestCore() may then
// be running on a worker thread with no way to put a question on screen.
// See estimateTTestBytes() for what is counted.
bool confirmTTestMemory(QWidget* parent,
                                const std::vector<std::shared_ptr<ITransform>>& pipeline,
                                int64_t raw_ns, int n_threads, int order = 1)
{
    int64_t effective = raw_ns;
    for (const auto& t : pipeline) effective = t->transformedCount(effective);
    const int64_t bytes = estimateTTestBytes(raw_ns, effective, order, n_threads,
                                             peakCountForRaw(pipeline, raw_ns));
    return confirmMemory(parent, bytes,
                         QString("The t-test (%1 samples per trace)")
                             .arg(QLocale().toString(static_cast<qlonglong>(effective))));
}


void showTTestDialog(Workspace& ws, std::function<void(const ChainStep&)> onAddToChain)
{
    Workspace* const wsp = &ws;
    QWidget* const win = ws.window();
    (void)wsp; (void)win;
    // The active tab as it is when the dialog opens.
    const TraceSource at_open = ws.activeTraces();
    const std::vector<Pattern> open_pats = ws.activePatterns();
    if (!at_open.file) {
        QMessageBox::information(win, "T-test", "No file loaded.");
        return;
    }
    // Held for the whole dialog: h stays valid even if the tab is closed
    // while the range is being drawn (see the exec() loop below).
    const std::shared_ptr<TrsFile> run_file = at_open.file;
    const TrsHeader& h = run_file->header();
    if (h.data_length <= 0) {
        QMessageBox::critical(win, "T-test",
            noDataBytesText(*run_file) + "\nGroup assignment requires at least 1 data byte per trace.");
        return;
    }

    // Check whether the file has a named "ttest" parameter in its parameter map
    bool have_ttest_param = h.param_map.count("ttest") > 0;
    int32_t auto_byte_idx = have_ttest_param
        ? static_cast<int32_t>(h.param_map.at("ttest").offset)
        : 0;

    // --- Configuration dialog ---
    int n_total = h.num_traces;
    QDialog cfg(win);
    cfg.setWindowTitle("Welch t-test — configuration");
    auto* fl        = new QFormLayout(&cfg);
    auto* sp_first  = new QSpinBox; sp_first->setRange(0, std::max(0, n_total-1)); sp_first->setValue(0);
    auto* sp_count  = new QSpinBox; sp_count->setRange(2, n_total); sp_count->setValue(n_total);
    auto* sp_s_first = new QSpinBox; sp_s_first->setRange(0, std::max(0, (int)h.num_samples - 1)); sp_s_first->setValue(0);
    auto* sp_s_count = new QSpinBox; sp_s_count->setRange(0, (int)h.num_samples); sp_s_count->setValue(0);
    sp_s_count->setSpecialValueText("All");
    fl->addRow("First trace:", sp_first);
    fl->addRow("Count:",       sp_count);
    addSelectAllTracesButton(fl, sp_first, sp_count, n_total);
    fl->addRow("First sample:", sp_s_first);
    fl->addRow("Sample count (0=all):", sp_s_count);

    // "Draw on plot": drag the sample range on the main plot (raw samples,
    // the same units as the spin boxes). The dialog is modal, so the button
    // ends exec() with kDrawRange and the loop around exec() below does the
    // drawing; pressed again while drawing, it cancels.
    constexpr int kDrawRange = 2;
    bool drawing = false;
    auto* btn_draw = new QPushButton("Draw on plot →");
    btn_draw->setToolTip("Drag the region to test on the main plot — releasing the mouse "
                         "sets First sample and Count.");
    fl->addRow(btn_draw);
    QObject::connect(btn_draw, &QPushButton::clicked, &cfg, [&]() {
        if (!drawing) cfg.done(kDrawRange);
    });

    // Alignment group
    const bool has_alignment = (at_open.alignment.n_samples > 0);
    const bool ds_tiled = has_alignment && (at_open.alignment.tile_size > 0);
    const int32_t n_tiles_now = ds_tiled
        ? static_cast<int32_t>(h.num_samples / at_open.alignment.tile_size) : 1;
    const int32_t align_trace_count = ds_tiled
        ? static_cast<int32_t>(at_open.alignment.shifts.size()) / std::max(1, n_tiles_now)
        : static_cast<int32_t>(at_open.alignment.shifts.size());
    const int  n_align_discarded = static_cast<int>(std::count(
        at_open.alignment.shifts.begin(), at_open.alignment.shifts.end(), kAlignDiscardShift));
    auto* grp_align  = new QGroupBox("Alignment");
    auto* fl_align   = new QFormLayout(grp_align);
    auto* chk_shifts = new QCheckBox("Apply last alignment shifts");
    chk_shifts->setChecked(has_alignment);
    chk_shifts->setEnabled(has_alignment);
    chk_shifts->setToolTip(has_alignment
        ? QString("Use shifts from the last alignment run (%1 traces%2). "
                   "First trace/Count/First sample/Sample count above still narrow the run to "
                   "a subset if you want — traces outside the alignment's own range are simply "
                   "excluded (counted as skipped) rather than run unshifted.%3")
              .arg(align_trace_count)
              .arg(ds_tiled
                       ? QString(", %1 tiles of %2 samples each").arg(n_tiles_now).arg(at_open.alignment.tile_size)
                       : QString(", first_sample=%1, n_samples=%2")
                             .arg(at_open.alignment.first_sample).arg(at_open.alignment.n_samples))
              .arg(n_align_discarded > 0
                       ? QString(" %1 of those are marked discarded and will be skipped.").arg(n_align_discarded)
                       : QString())
        : "No alignment has been applied to the main view yet.");
    fl_align->addRow(chk_shifts);

    // Tile selector — only when the stored alignment is tiled. Drives which
    // tile's shifts+window applyAlignmentToSpinboxes()/the accept-time code
    // below resolve via resolveAlignmentTile().
    QSpinBox* sp_tile = nullptr;
    if (ds_tiled) {
        sp_tile = new QSpinBox;
        sp_tile->setRange(0, std::max(0, n_tiles_now - 1));
        sp_tile->setValue(std::clamp(at_open.alignment.baked_tile, 0, std::max(0, n_tiles_now - 1)));
        sp_tile->setToolTip(QString("Which of the %1 tiles to run — the alignment was computed "
                                    "independently per (trace, tile).").arg(n_tiles_now));
        fl_align->addRow("Tile:", sp_tile);
    }

    // Seeds First trace/Count/First sample/Sample count from the alignment's
    // own range (tile-resolved, when tiled) when checked — a convenient
    // starting point, not a lock: they stay editable so the shift can be
    // applied to only a subset of the aligned traces/samples instead of
    // forcing the full aligned range. computeTTest() looks up each trace's
    // shift by its absolute index, so any subset works correctly regardless
    // of where it starts.
    // The dialog's own file, not activeDs(): while the range is drawn other
    // tabs can be activated or this one closed.
    auto applyAlignmentToSpinboxes = [&](bool on) {
        if (!on) return;
        const TraceSource cur = wsp->tracesOf(run_file);
        if (!cur.file) return;
        sp_first->setValue(cur.alignment.first_trace);
        sp_count->setValue(align_trace_count);
        int32_t tile_idx = sp_tile ? sp_tile->value() : 0;
        ResolvedAlignment resolved = cur.alignment.tile(tile_idx, h.num_samples);
        sp_s_first->setValue(static_cast<int>(resolved.first_sample));
        sp_s_count->setValue(static_cast<int>(resolved.n_samples));
    };
    QObject::connect(chk_shifts, &QCheckBox::toggled, &cfg, [&](bool on){ applyAlignmentToSpinboxes(on); });
    if (sp_tile)
        QObject::connect(sp_tile, QOverload<int>::of(&QSpinBox::valueChanged), &cfg, [&](int){
            if (chk_shifts->isChecked()) applyAlignmentToSpinboxes(true);
        });
    if (has_alignment) applyAlignmentToSpinboxes(true);
    fl->addRow(grp_align);

    // Patterns (Process › Patterns): test each aligned pattern on the raw
    // traces with its own shifts, results side by side.
    std::vector<int> aligned_patterns;
    for (size_t i = 0; i < open_pats.size(); i++)
        if (open_pats[i].res.aligned) aligned_patterns.push_back(static_cast<int>(i));
    QGroupBox*   grp_pat  = nullptr;
    QListWidget* lst_pat  = nullptr;
    if (!aligned_patterns.empty()) {
        grp_pat = new QGroupBox("Use patterns");
        grp_pat->setCheckable(true);
        grp_pat->setChecked(true);
        grp_pat->setToolTip("Test each pattern on the raw traces with its own shifts; the "
                            "results are shown side by side in one tab.");
        auto* pl = new QVBoxLayout(grp_pat);
        lst_pat = new QListWidget;
        lst_pat->setMaximumHeight(120);
        for (int i : aligned_patterns) {
            const auto& p = open_pats[static_cast<size_t>(i)];
            auto* it = new QListWidgetItem(QString("%1   [%2 – %3)")
                .arg(QString::fromStdString(p.def.name)).arg(p.def.raw_start).arg(p.def.raw_end));
            it->setFlags(it->flags() | Qt::ItemIsUserCheckable);
            it->setCheckState(Qt::Checked);
            it->setData(Qt::UserRole, i);
            it->setForeground(themeTraceColor(i));
            lst_pat->addItem(it);
        }
        pl->addWidget(lst_pat);
        if (onAddToChain)
            grp_pat->setToolTip("In a chain this uses every pattern aligned by an earlier "
                                "Align Patterns step.");
        fl->addRow(grp_pat);
        auto syncPatternMode = [=](bool on) {
            sp_s_first->setEnabled(!on);
            sp_s_count->setEnabled(!on);
            btn_draw->setEnabled(!on);
            grp_align->setEnabled(!on);
        };
        QObject::connect(grp_pat, &QGroupBox::toggled, &cfg, syncPatternMode);
        syncPatternMode(grp_pat->isChecked());
    }

    GroupPicker* picker = nullptr;
    if (have_ttest_param) {
        auto* lbl = new QLabel(
            QString("Group assignment: <b>ttest</b> parameter (data byte offset %1)")
                .arg(auto_byte_idx));
        lbl->setTextFormat(Qt::RichText);
        fl->addRow(lbl);
    } else {
        picker = new GroupPicker(run_file, true, /*with_scan=*/true);
        fl->addRow("Group by:", picker);
    }

    DialogMemory mem("ttest");
    if (picker) picker->remember(mem);   // none when the file carries a ttest param
    auto* chk_abs = mem.bind(new QCheckBox("Absolute value |t|"), "abs");
    chk_abs->setToolTip("Report |t| instead of the signed t-statistic — only magnitude "
                        "matters against the significance threshold, so this makes peaks "
                        "symmetric and comparable regardless of leakage direction.");
    fl->addRow(chk_abs);

    // Order / jitter window / sanity check (ttest_run.h: TTestOptions).
    auto* grp_order = new QGroupBox("Test");
    auto* fl_order  = new QFormLayout(grp_order);
    auto* cmb_order = mem.bind(new QComboBox, "order");
    cmb_order->addItems({"1st order — compare means",
                         "2nd order, univariate — each sample with itself",
                         "2nd order, bivariate — pairs of samples at different times (A × B)",
                         "2nd order, bivariate — fixed offset Δ, for long or raw ranges (t × t+Δ)",
                         "Any order, per sample — distance correlation (dcor)",
                         "Any order, multivariate — distance correlation over windows"});
    cmb_order->setToolTip("2nd order, univariate: tests y = (x − group mean)², for masking "
                          "whose shares are handled at the same time (hardware).\n"
                          "2nd order, bivariate: tests y = (x_a − mean)·(x_b − mean) for every "
                          "pair of samples a in window A and b in window B, for shares handled "
                          "at different times (software masking). The result is an A × B map.\n"
                          "Fixed offset: the same, but only for pairs (t, t + Δ) over a few offsets Δ "
                          "and every sample t — cheap enough for long raw ranges (Schneider & Moradi "
                          "swept Δ over 1–31 clock cycles on raw traces).\n"
                          "Distance correlation (Chowdhury & Oswald, TCHES 2026): sees any "
                          "difference between the groups' distributions, not only in the mean — "
                          "1st, 2nd or higher order in one test. Per sample: a curve like the "
                          "t-test's. Over windows: one test per window or pattern, which also sees "
                          "leakage spread over several samples (masked shares at different times), "
                          "but not where in the window. Both report z, which behaves like |t| when "
                          "nothing leaks.\n"
                          "All need good alignment.");
    auto* sp_win = mem.bind(new QSpinBox, "integrate");
    sp_win->setRange(1, 100001);
    sp_win->setSingleStep(2);
    sp_win->setValue(1);
    sp_win->setSpecialValueText("off");
    sp_win->setToolTip("2nd order: add up the centred squares over this many samples, so "
                       "leftover misalignment smaller than the window still counts. Use about "
                       "2–4× the remaining jitter; 1 = off.");
    auto* chk_first = mem.bind(new QCheckBox("Show the 1st-order curve alongside"), "show_first");
    chk_first->setChecked(true);
    chk_first->setToolTip("Drawn faded behind the 2nd-order result. For a masked design the "
                          "1st order should be flat while the 2nd order shows the leak.");
    auto* chk_sanity = mem.bind(new QCheckBox("Random-split sanity check"), "sanity");
    chk_sanity->setToolTip("Use only group-0 traces, split into two random halves. Nothing "
                           "should leak; if it does, the preprocessing or alignment created it.");
    fl_order->addRow("Order:", cmb_order);
    fl_order->addRow("Jitter window:", sp_win);
    fl_order->addRow(chk_first);
    fl_order->addRow(chk_sanity);
    auto syncOrder = [=](int idx) {
        sp_win->setEnabled(idx == 1);
        chk_first->setEnabled(idx == 1);
    };
    QObject::connect(cmb_order, QOverload<int>::of(&QComboBox::currentIndexChanged), &cfg, syncOrder);
    syncOrder(0);
    fl->addRow(grp_order);

    // Bivariate: the two windows whose sample pairs are tested. Each is an
    // aligned pattern (tested with its own shifts) or a raw sample range
    // (with the last alignment's shifts, if applied).
    struct PairWindow { QComboBox* src; QSpinBox* start; QSpinBox* len; };
    auto* grp_pairs = new QGroupBox("Sample pairs (A × B)");
    auto* fl_pairs  = new QFormLayout(grp_pairs);
    auto makePairWindow = [&](const QString& label) {
        PairWindow w;
        w.src   = new QComboBox;
        w.start = new QSpinBox;
        w.len   = new QSpinBox;
        w.src->addItem("Sample range", -1);
        for (int i : aligned_patterns)
            w.src->addItem(QString("Pattern %1").arg(QString::fromStdString(
                               open_pats[static_cast<size_t>(i)].def.name)), i);
        w.start->setRange(0, static_cast<int>(std::min<int64_t>(h.num_samples - 1, INT_MAX)));
        w.len->setRange(1, static_cast<int>(std::min<int64_t>(h.num_samples, INT_MAX)));
        w.start->setToolTip("First raw sample of the window.");
        w.len->setToolTip("Length in raw samples. The pipeline (e.g. a Window Resample) "
                          "shortens it before the pairs are formed.");
        auto* row = widgetRow({w.src, new QLabel("from"), w.start, new QLabel("length"), w.len});
        fl_pairs->addRow(label, row);
        auto sync = [w, &open_pats](int) {
            const int pi = w.src->currentData().toInt();
            w.start->setEnabled(pi < 0);
            w.len->setEnabled(pi < 0);
            if (pi >= 0 && pi < static_cast<int>(open_pats.size())) {
                const auto& d = open_pats[static_cast<size_t>(pi)].def;
                w.start->setValue(static_cast<int>(d.raw_start));
                w.len->setValue(static_cast<int>(d.raw_end - d.raw_start));
            }
        };
        QObject::connect(w.src, QOverload<int>::of(&QComboBox::currentIndexChanged), &cfg, sync);
        return w;
    };
    const PairWindow win_a = makePairWindow("Window A:");
    const PairWindow win_b = makePairWindow("Window B:");
    // Fixed offset: Δ from, to, step (processed samples).
    auto* sp_lag_lo   = mem.bind(new QSpinBox, "lag_from");
    auto* sp_lag_hi   = mem.bind(new QSpinBox, "lag_to");
    auto* sp_lag_step = mem.bind(new QSpinBox, "lag_step");
    sp_lag_lo->setRange(0, 10000000);
    sp_lag_hi->setRange(0, 10000000);
    sp_lag_step->setRange(1, 10000000);
    sp_lag_lo->setValue(1);
    sp_lag_hi->setValue(100);
    sp_lag_step->setValue(1);
    for (QSpinBox* sp : {sp_lag_lo, sp_lag_hi, sp_lag_step})
        sp->setToolTip("Offset Δ between the two samples of a pair, in samples after the "
                       "pipeline (raw samples without one). With a known clock, a step of one "
                       "clock period in samples tests one offset per cycle.");
    auto* row_lag = widgetRow({sp_lag_lo, new QLabel("to"), sp_lag_hi, new QLabel("step"), sp_lag_step});
    fl_pairs->addRow("Offsets Δ:", row_lag);
    auto* lbl_pairs = new QLabel;
    lbl_pairs->setWordWrap(true);
    fl_pairs->addRow(lbl_pairs);
    {
        // Defaults: the first two aligned patterns, else the visible range.
        const PlotWidget* pw = wsp->activePlot();
        const int64_t v0 = pw ? std::clamp<int64_t>(pw->viewStart(), 0, h.num_samples - 1) : 0;
        const int64_t v1 = pw ? std::clamp<int64_t>(pw->viewEnd(), v0 + 1, h.num_samples) : h.num_samples;
        for (const PairWindow& w : {win_a, win_b}) {
            w.start->setValue(static_cast<int>(v0));
            w.len->setValue(static_cast<int>(std::min<int64_t>(v1 - v0, INT_MAX)));
        }
        if (!aligned_patterns.empty()) win_a.src->setCurrentIndex(1);
        if (aligned_patterns.size() >= 2) win_b.src->setCurrentIndex(2);
        else if (!aligned_patterns.empty()) win_b.src->setCurrentIndex(1);
    }
    auto pairShape = [=](int64_t& rows, int64_t& cols) {
        rows = processedLength(at_open.pipeline, win_a.len->value());
        cols = processedLength(at_open.pipeline, win_b.len->value());
    };
    auto lagShape = [=](int64_t& len, std::vector<int32_t>& lags) {
        len  = processedLength(at_open.pipeline, win_a.len->value());
        lags = bivariateLags(sp_lag_lo->value(), sp_lag_hi->value(), sp_lag_step->value());
    };
    auto updatePairs = [=]() {
        const QLocale loc;
        if (cmb_order->currentIndex() == 3) {
            int64_t len = 0;
            std::vector<int32_t> lags;
            lagShape(len, lags);
            const int64_t cells = len * static_cast<int64_t>(lags.size());
            if (lags.empty()) {
                lbl_pairs->setStyleSheet(themeErrorStyle());
                lbl_pairs->setText("The offset range is empty.");
            } else if (cells > kLagMaxCells) {
                lbl_pairs->setStyleSheet(themeErrorStyle());
                lbl_pairs->setText(QString("%1 samples × %2 offsets = %3 values after the pipeline — "
                                           "too many (at most %4). Shorten the range or test fewer offsets.")
                    .arg(loc.toString(static_cast<qlonglong>(len)), loc.toString(static_cast<qlonglong>(lags.size())),
                         loc.toString(static_cast<qlonglong>(cells)),
                         loc.toString(static_cast<qlonglong>(kLagMaxCells))));
            } else {
                lbl_pairs->setStyleSheet(QString());
                lbl_pairs->setText(QString("%1 samples × %2 offsets = %3 pairs after the pipeline, ~%4 MB.")
                    .arg(loc.toString(static_cast<qlonglong>(len)), loc.toString(static_cast<qlonglong>(lags.size())),
                         loc.toString(static_cast<qlonglong>(cells)))
                    .arg(estimateLagBytes(len, static_cast<int64_t>(lags.size()), lags.back(),
                                          wsp->plannedThreadBudget()) / (1024 * 1024)));
            }
            return;
        }
        int64_t rows = 0, cols = 0;
        pairShape(rows, cols);
        const int64_t pairs = rows * cols;
        if (pairs > kBivariateMaxPairs) {
            lbl_pairs->setStyleSheet(themeErrorStyle());
            lbl_pairs->setText(QString("%1 × %2 = %3 pairs after the pipeline — too many "
                                       "(at most %4). Shorten the windows or resample.")
                .arg(loc.toString(static_cast<qlonglong>(rows)), loc.toString(static_cast<qlonglong>(cols)),
                     loc.toString(static_cast<qlonglong>(pairs)),
                     loc.toString(static_cast<qlonglong>(kBivariateMaxPairs))));
        } else {
            lbl_pairs->setStyleSheet(QString());
            lbl_pairs->setText(QString("%1 × %2 = %3 pairs after the pipeline, ~%4 MB.")
                .arg(loc.toString(static_cast<qlonglong>(rows)), loc.toString(static_cast<qlonglong>(cols)),
                     loc.toString(static_cast<qlonglong>(pairs)))
                .arg(estimateBivariateBytes(rows, cols, wsp->plannedThreadBudget()) / (1024 * 1024)));
        }
    };
    for (const PairWindow& w : {win_a, win_b}) {
        QObject::connect(w.len, QOverload<int>::of(&QSpinBox::valueChanged), &cfg, updatePairs);
        QObject::connect(w.src, QOverload<int>::of(&QComboBox::currentIndexChanged), &cfg, updatePairs);
    }
    for (QSpinBox* sp : {sp_lag_lo, sp_lag_hi, sp_lag_step})
        QObject::connect(sp, QOverload<int>::of(&QSpinBox::valueChanged), &cfg, updatePairs);
    updatePairs();
    fl->addRow(grp_pairs);

    // Multivariate distance correlation: one test per window — windows
    // sliding over the sample range, or each selected pattern.
    auto* grp_mv = new QGroupBox("Windows (multivariate)");
    auto* fl_mv  = new QFormLayout(grp_mv);
    auto* sp_mv_len  = mem.bind(new QSpinBox, "mv_len");
    auto* sp_mv_step = mem.bind(new QSpinBox, "mv_step");
    sp_mv_len->setRange(2, std::max(2, static_cast<int>(std::min<int64_t>(h.num_samples, INT_MAX))));
    sp_mv_step->setRange(1, std::max(1, static_cast<int>(std::min<int64_t>(h.num_samples, INT_MAX))));
    sp_mv_len->setValue(64);
    sp_mv_step->setValue(64);
    sp_mv_len->setToolTip("Raw samples per window. Keep windows short: leakage that only shows "
                          "when samples are combined (masked shares) fades roughly as 1 / width "
                          "here. Use a resampled pipeline (about one point per clock cycle) and "
                          "windows of tens of points, or patterns around the operations.");
    sp_mv_step->setToolTip("Raw samples from one window's start to the next (equal to the "
                           "length: windows side by side).");
    auto* chk_mv_unit = mem.bind(new QCheckBox("Scale each sample to unit variance"), "mv_unit");
    chk_mv_unit->setChecked(true);
    chk_mv_unit->setToolTip("Every sample counts equally in the distances between traces. "
                            "Otherwise samples with a large spread (noise, big swings) drown out "
                            "quiet ones that may carry the leak.");
    auto* lbl_mv = new QLabel;
    lbl_mv->setWordWrap(true);
    fl_mv->addRow("Window:", widgetRow({sp_mv_len, new QLabel("step"), sp_mv_step}));
    fl_mv->addRow(chk_mv_unit);
    fl_mv->addRow(lbl_mv);
    auto mvPatternMode = [=]() { return grp_pat && grp_pat->isEnabled() && grp_pat->isChecked(); };
    auto updateMv = [=]() {
        const bool pat = mvPatternMode();
        sp_mv_len->setEnabled(!pat);
        sp_mv_step->setEnabled(!pat);
        const QLocale loc;
        const int64_t n_traces = sp_count->value();
        if (pat) {
            lbl_mv->setStyleSheet(QString());
            lbl_mv->setText("Each ticked pattern is one window, with its own shifts.");
            return;
        }
        const int64_t start = sp_s_first->value();
        const int64_t range = sp_s_count->value() == 0 ? h.num_samples - start
                                                       : std::min<int64_t>(sp_s_count->value(), h.num_samples - start);
        const int64_t len = sp_mv_len->value(), step = sp_mv_step->value();
        const int64_t count = range >= len ? (range - len) / step + 1 : 0;
        const int64_t plen = processedLength(at_open.pipeline, len);
        if (count == 0) {
            lbl_mv->setStyleSheet(themeErrorStyle());
            lbl_mv->setText("The sample range is shorter than one window.");
        } else if (plen > maxDcorWindow(n_traces)) {
            lbl_mv->setStyleSheet(themeErrorStyle());
            lbl_mv->setText(QString("A window of %1 samples (after the pipeline) × %2 traces doesn't fit "
                                    "in memory: at most %3 samples. Shorten it or resample.")
                .arg(loc.toString(static_cast<qlonglong>(plen)), loc.toString(static_cast<qlonglong>(n_traces)),
                     loc.toString(static_cast<qlonglong>(maxDcorWindow(n_traces)))));
        } else {
            lbl_mv->setStyleSheet(QString());
            lbl_mv->setText(QString("%1 windows of %2 samples after the pipeline, ~%3 MB each.")
                .arg(loc.toString(static_cast<qlonglong>(count)), loc.toString(static_cast<qlonglong>(plen)))
                .arg(std::max<int64_t>(1, plen * n_traces * 4 / (1024 * 1024))));
        }
    };
    for (QSpinBox* sp : {sp_mv_len, sp_mv_step, sp_s_first, sp_s_count, sp_count})
        QObject::connect(sp, QOverload<int>::of(&QSpinBox::valueChanged), &cfg, updateMv);
    fl->addRow(grp_mv);

    // Live progress: intermediate t-curves while the job runs (ttest_run.h).
    auto* grp_live = new QGroupBox("Live progress");
    auto* fl_live  = new QFormLayout(grp_live);
    auto* chk_live = mem.bind(new QCheckBox("Show intermediate results while it runs"), "live");
    chk_live->setChecked(true);
    chk_live->setToolTip("Opens the result tab immediately and redraws the t-curve as traces "
                         "come in, with a max |t| vs traces-processed plot underneath. "
                         "Pause, or stop early and keep the result so far.");
    auto* sp_every = mem.bind(new QSpinBox, "live_every");
    sp_every->setRange(50, 10000000);
    sp_every->setSingleStep(500);
    sp_every->setValue(std::clamp(n_total / 25, 100, 5000));
    sp_every->setToolTip("Recompute the t-curve after this many traces. The display is "
                         "also limited to a few updates per second.");
    auto* chk_shuffle = mem.bind(new QCheckBox("Random trace order (recommended)"), "live_shuffle");
    chk_shuffle->setChecked(true);
    chk_shuffle->setToolTip("Process the traces in a fixed pseudo-random order. If the file "
                            "stores one group first and then the other, file order would make "
                            "early results lopsided or impossible to compute. The final result "
                            "is the same either way.");
    fl_live->addRow(chk_live);
    fl_live->addRow("Update every (traces):", sp_every);
    if (grp_pat) {
        auto syncLive = [=](bool patterns_on) {
            grp_live->setEnabled(!patterns_on);
            grp_live->setToolTip(patterns_on ? "Live progress isn't available for pattern runs yet."
                                             : QString());
        };
        QObject::connect(grp_pat, &QGroupBox::toggled, &cfg, syncLive);
        syncLive(grp_pat->isChecked());
    }
    fl_live->addRow(chk_shuffle);
    QObject::connect(chk_live, &QCheckBox::toggled, sp_every, &QWidget::setEnabled);
    QObject::connect(chk_live, &QCheckBox::toggled, chk_shuffle, &QWidget::setEnabled);
    fl->addRow(grp_live);

    QCheckBox* chk_add_chain = nullptr;
    if (onAddToChain) {
        chk_add_chain = new QCheckBox("Add to Chain");
        chk_add_chain->setChecked(true);
        chk_add_chain->setToolTip("Also capture these exact parameters as a Run T-test step "
                                  "in the chain being built.");
        fl->addRow(chk_add_chain);
    }

    // Bivariate runs use the A × B windows instead of the sample range and
    // patterns list, and have no live view or chain step (yet).
    auto syncBivariate = [=, &cfg](int idx) {
        const bool bi  = idx == 2 || idx == 3;
        const bool lag = idx == 3;
        const bool dc  = idx >= 4;          // distance correlation
        grp_pairs->setVisible(bi);
        grp_mv->setVisible(idx == 5);
        grp_pairs->setTitle(lag ? "Sample pairs (t, t + Δ)" : "Sample pairs (A × B)");
        grp_pairs->setToolTip(lag
            ? "Every sample t of the window is paired with t + Δ for each offset Δ (read past "
              "the end of the window where needed). Cost grows with length × offsets, so long "
              "raw ranges work."
            : "Every sample of A is paired with every sample of B, so keep the "
              "windows short: a pattern on a resampled pipeline, or a few thousand "
              "samples. A = B gives the symmetric map of all pairs inside one window.");
        // A form row = its label + its field (QFormLayout::setRowVisible needs Qt 6.4).
        auto showRow = [fl_pairs](QWidget* field, bool on) {
            field->setVisible(on);
            if (QWidget* l = fl_pairs->labelForField(field)) l->setVisible(on);
        };
        showRow(win_b.src->parentWidget(), !lag);
        if (auto* l = qobject_cast<QLabel*>(fl_pairs->labelForField(win_a.src->parentWidget())))
            l->setText(lag ? "Window:" : "Window A:");
        showRow(row_lag, lag);
        updatePairs();
        if (grp_pat) grp_pat->setEnabled(!bi);
        const bool pat_mode = grp_pat && grp_pat->isEnabled() && grp_pat->isChecked();
        sp_s_first->setEnabled(!bi && !pat_mode);
        sp_s_count->setEnabled(!bi && !pat_mode);
        btn_draw->setEnabled(!bi && !pat_mode);
        grp_align->setEnabled(!pat_mode);
        grp_live->setEnabled(!bi && !dc && !pat_mode);
        if (chk_add_chain) {
            chk_add_chain->setEnabled(!bi && !dc);
            chk_add_chain->setToolTip(bi || dc ? "This test can't be added to a chain yet." : QString());
        }
        updateMv();
        cfg.adjustSize();
    };
    QObject::connect(cmb_order, QOverload<int>::of(&QComboBox::currentIndexChanged), &cfg, syncBivariate);
    if (grp_pat)
        QObject::connect(grp_pat, &QGroupBox::toggled, &cfg, [=]() { syncBivariate(cmb_order->currentIndex()); });

    auto* cfg_bb = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    cfg_bb->button(QDialogButtonBox::Ok)->setText("Run t-test");
    fl->addRow(cfg_bb);
    QObject::connect(cfg_bb, &QDialogButtonBox::accepted, &cfg, &QDialog::accept);
    QObject::connect(cfg_bb, &QDialogButtonBox::rejected, &cfg, &QDialog::reject);
    mem.restore();
    syncBivariate(cmb_order->currentIndex());
    // Every bit: 1st order on the sample range, none of the other options.
    if (picker) {
        picker->clearScan();
        auto syncScan = [=]() {
            const bool scan = picker->scanAll();
            if (scan) {
                cmb_order->setCurrentIndex(0);
                chk_sanity->setChecked(false);
                if (grp_pat) grp_pat->setChecked(false);
            }
            syncBivariate(cmb_order->currentIndex());
            cmb_order->setEnabled(!scan);
            chk_sanity->setEnabled(!scan);
            chk_abs->setEnabled(!scan);
            if (grp_pat && scan) grp_pat->setEnabled(false);
            if (scan) grp_live->setEnabled(false);
            if (chk_add_chain && scan) {
                chk_add_chain->setChecked(false);
                chk_add_chain->setEnabled(false);
            }
        };
        QObject::connect(picker->bitCombo(), QOverload<int>::of(&QComboBox::currentIndexChanged), &cfg, syncScan);
        syncScan();
    }
    for (;;) {
        // Shown non-modal, not exec(): GNOME attaches a modal dialog to its
        // main window, so it can't be moved apart from it. Run goes back to
        // the dialog's file below (returnToFile) if another tab took over.
        const int res = execMovable(cfg);
        if (res == QDialog::Accepted) break;
        if (res != kDrawRange) return;
        // Drawing: the main plot needs the mouse, so the dialog stays up
        // non-modal until a range is dragged, the button is pressed again,
        // or Run/Cancel is pressed, then goes back to being modal.
        // The tab can be closed while drawing, taking its plot with it.
        const QPointer<PlotWidget> pw = wsp->activePlot();
        drawing = true;
        btn_draw->setText("Drawing… (drag on plot; click here to cancel)");
        cfg.show();
        pw->clearCropRanges();
        pw->setCropAutoConfirm(true);
        pw->setMode(InteractionMode::CropSelect);
        QEventLoop loop;
        int finished = -1;   // Run or Cancel pressed while drawing
        QObject::connect(pw, &PlotWidget::cropRangesChanged, &loop, [&]() {
            const auto& ranges = pw->cropRanges();
            if (ranges.empty()) return;
            const auto [a, b] = ranges.back();
            sp_s_first->setValue(static_cast<int>(a));
            sp_s_count->setValue(static_cast<int>(std::max<int64_t>(1, b - a)));
            loop.quit();
        });
        QObject::connect(btn_draw, &QPushButton::clicked, &loop, &QEventLoop::quit);
        QObject::connect(&cfg, &QDialog::finished, &loop, [&](int r) { finished = r; loop.quit(); });
        QObject::connect(pw, &QObject::destroyed, &loop, &QEventLoop::quit);
        loop.exec();
        drawing = false;
        btn_draw->setText("Draw on plot →");
        if (pw) {
            pw->setCropAutoConfirm(false);
            if (pw->mode() == InteractionMode::CropSelect) pw->setMode(InteractionMode::Pan);
        }
        if (finished == QDialog::Accepted) break;
        if (finished >= 0) return;
    }
    // The run reads the dialog's file through activeDs(): go back to it if a
    // tab switch (or a job's result tab) took over meanwhile.
    if (!wsp->returnToFile(run_file, win)) return;
    // The tab again, as it is now that the run starts.
    const TraceSource at_run = wsp->activeTraces();
    const std::vector<Pattern> run_pats = wsp->activePatterns();
    mem.save();

    int32_t first    = static_cast<int32_t>(sp_first->value());
    int32_t count    = static_cast<int32_t>(sp_count->value());
    const GroupBy group_by = have_ttest_param ? GroupBy(auto_byte_idx) : picker->groupBy();
    const QString group_note = groupNote(h, group_by);

    TTestOptions topt;
    topt.order        = cmb_order->currentIndex() == 1 ? 2 : 1;
    topt.integrate    = topt.order == 2 ? sp_win->value() : 1;
    topt.sanity_split = chk_sanity->isChecked();
    const bool show_first = topt.order == 2 && chk_first->isChecked();
    // "Welch t-test", plus what kind of run it was.
    const QString group_suffix = group_note.isEmpty() ? QString() : " · " + group_note;
    const QString run_kind = QString("Welch t-test%1%2%3%4")
        .arg(group_suffix)
        .arg(topt.order == 2 ? QString(" 2nd order") : QString())
        .arg(topt.order == 2 && topt.integrate > 1 ? QString(" (window %1)").arg(topt.integrate) : QString())
        .arg(topt.sanity_split ? QString(" · SANITY SPLIT") : QString());
    // After a result tab is built: the faded 1st-order curve, if wanted.
    auto addFirstOrderOverlay = [wsp, win](const std::vector<float>& t1) {
        if (t1.empty()) return;
        QColor c = currentTheme().muted;
        c.setAlpha(150);
        wsp->activePlot()->addTrace(std::make_shared<std::vector<float>>(t1), c, "1st order");
    };

    // ---- Every bit of a label: one pass over the traces, one window of results ----
    if (picker && picker->scanAll()) {
        const int32_t tile_idx = sp_tile ? sp_tile->value() : 0;
        const std::vector<int32_t> all_shifts = chk_shifts->isChecked()
            ? at_run.alignment.tile(tile_idx, h.num_samples).shifts : std::vector<int32_t>{};
        // Per trace of the run; traces the alignment doesn't cover are left out.
        std::vector<int32_t> shifts;
        if (!all_shifts.empty()) {
            shifts.assign(static_cast<size_t>(count), kAlignDiscardShift);
            const int64_t base = int64_t(first) - at_run.alignment.first_trace;
            for (int32_t i = 0; i < count; i++)
                if (base + i >= 0 && base + i < static_cast<int64_t>(all_shifts.size()))
                    shifts[static_cast<size_t>(i)] = all_shifts[static_cast<size_t>(base + i)];
        }
        const std::vector<int32_t> traces = cpaTraces(count, shifts);
        const int64_t first_sample = sp_s_first->value();
        const int64_t n_samples = sp_s_count->value();
        const auto job_pipeline = at_run.pipeline;
        const int64_t raw_ns = n_samples == 0 ? h.num_samples - first_sample
                                              : std::min<int64_t>(n_samples, h.num_samples - first_sample);
        const int32_t first_byte = picker->scanFirstByte(), n_bytes = picker->scanBytes();
        const int64_t n_bits = int64_t(n_bytes) * 8;
        const int64_t ns_out = processedLength(job_pipeline, raw_ns);
        const int64_t base_bytes = estimateBitScanBytes(static_cast<int64_t>(traces.size()), n_bits, ns_out);
        // The curves, the heatmap's copy of them and its display matrix.
        const int64_t curve_bytes = 3 * n_bits * ns_out * 4;
        const int64_t avail = memoryAvailableBytes();
        const bool keep_curves = avail <= 0 || base_bytes + curve_bytes <= avail / 2;
        if (!confirmMemory(win, base_bytes + (keep_curves ? curve_bytes : 0), "The t-test on every bit"))
            return;
        if (!keep_curves)
            wsp->showStatus(QString("Every bit: the %1 curves would need %2, so only the table is kept.")
                                         .arg(n_bits).arg(gigabytes(curve_bytes)), 15000);

        const QString label = picker->scanLabel();
        const QString fname = at_run.name;
        struct ScanOut { std::shared_ptr<BitScanResult> r = std::make_shared<BitScanResult>(); std::string err; };
        auto out = std::make_shared<ScanOut>();
        const std::shared_ptr<TrsFile> job_file = run_file;
        wsp->submitJob(QString("T-test on every bit of %1 — %2").arg(label.isEmpty() ? QString("byte %1").arg(first_byte) : label, fname),
            [=](JobContext& ctx) {
                return computeBitScan(job_file.get(), first, traces, first_sample, n_samples, shifts, job_pipeline,
                                      first_byte, n_bytes, keep_curves, *out->r,
                                      [&ctx](int64_t done, int64_t total) {
                                          ctx.setProgress(done, total);
                                          return !ctx.cancelled();
                                      }, out->err);
            },
            [=](bool ok) {
                if (!ok) {
                    if (!out->err.empty() && out->err != "Cancelled.")
                        QMessageBox::critical(win, "T-test failed", QString::fromStdString(out->err));
                    return;
                }
                showBitScanResult(*wsp, out->r, label, first_sample, fname);
            });
        return;
    }

    // ---- Distance correlation: any order, per sample (4) or per window (5) ----
    if (cmb_order->currentIndex() >= 4) {
        const bool per_window = cmb_order->currentIndex() == 5;
        const int32_t tile_idx = sp_tile ? sp_tile->value() : 0;
        const ResolvedAlignment resolved = at_run.alignment.tile(tile_idx, h.num_samples);
        const bool use_shifts = chk_shifts->isChecked();
        const bool pat_mode = mvPatternMode();
        // Patterns read the whole trace with their own shifts; the sample
        // range uses the last alignment's (one tile's bounds, when tiled).
        const int64_t read_lo = !pat_mode && ds_tiled && use_shifts ? resolved.first_sample : 0;
        const int64_t read_hi = !pat_mode && ds_tiled && use_shifts
            ? resolved.first_sample + resolved.n_samples : h.num_samples;
        std::vector<BivariateWindow> ranges;   // per sample: what to test; per window: the windows
        if (pat_mode) {
            for (int r = 0; r < lst_pat->count(); r++) {
                if (lst_pat->item(r)->checkState() != Qt::Checked) continue;
                const Pattern& p = run_pats[static_cast<size_t>(lst_pat->item(r)->data(Qt::UserRole).toInt())];
                BivariateWindow w;
                w.name      = QString::fromStdString(p.def.name);
                w.raw_start = p.def.raw_start;
                w.raw_len   = p.def.raw_end - p.def.raw_start;
                w.shifts    = p.res.shifts;
                w.shifts_first_trace = p.res.first_trace;
                ranges.push_back(w);
            }
            if (ranges.empty()) {
                QMessageBox::information(win, "T-test", "Tick at least one pattern.");
                return;
            }
        } else {
            BivariateWindow range;
            range.name      = "range";
            range.raw_start = sp_s_first->value();
            range.raw_len   = sp_s_count->value() == 0
                ? h.num_samples - range.raw_start
                : std::min<int64_t>(sp_s_count->value(), h.num_samples - range.raw_start);
            if (use_shifts) {
                range.shifts = resolved.shifts;
                range.shifts_first_trace = at_run.alignment.first_trace;
            }
            if (!per_window) {
                ranges.push_back(range);
            } else {
                const int64_t len = sp_mv_len->value(), step = sp_mv_step->value();
                for (int64_t a = range.raw_start; a + len <= range.raw_start + range.raw_len; a += step) {
                    BivariateWindow w = range;
                    w.name      = QString::number(a);
                    w.raw_start = a;
                    w.raw_len   = len;
                    ranges.push_back(w);
                }
                if (ranges.empty()) {
                    QMessageBox::warning(win, "T-test", lbl_mv->text());
                    return;
                }
            }
        }
        const int64_t step = sp_mv_step->value();
        const bool standardize = chk_mv_unit->isChecked();
        const bool sanity = chk_sanity->isChecked();
        std::shared_ptr<TrsFile> job_file = at_run.file;
        std::vector<std::shared_ptr<ITransform>> job_pipeline;
        for (const auto& t : at_run.pipeline) job_pipeline.push_back(t->clone());
        const QString fname = at_run.name + group_suffix;
        struct DcOut {
            std::vector<DcorCurveResult> curves;   // per sample: one per range
            DcorWindowResult windows;              // per window
            QString warn, err;
        };
        auto out = std::make_shared<DcOut>();

        wsp->submitJob(QString("Distance correlation%1 — %2").arg(per_window ? " (windows)" : "").arg(fname),
            [=](JobContext& ctx) {
                if (per_window)
                    return computeWindowDcor(job_file.get(), job_pipeline, first, count, ranges, group_by,
                                             read_lo, read_hi, sanity, standardize,
                                             [&ctx](int64_t done, int64_t total) {
                                                 ctx.setProgress(done, total);
                                                 return !ctx.cancelled();
                                             },
                                             out->windows, out->warn, out->err);
                out->curves.resize(ranges.size());
                for (size_t k = 0; k < ranges.size(); k++) {
                    QString warn;
                    auto prog = [&](int64_t done, int64_t total) {
                        ctx.setProgress(static_cast<int64_t>(k) * total + done,
                                        static_cast<int64_t>(ranges.size()) * total);
                        return !ctx.cancelled();
                    };
                    if (!computeDcorCurve(job_file.get(), job_pipeline, first, count, ranges[k], group_by,
                                          read_lo, read_hi, sanity, prog, out->curves[k], warn, out->err)) {
                        if (out->err != "Cancelled." && pat_mode)
                            out->err = QString("Pattern \"%1\": %2").arg(ranges[k].name, out->err);
                        return false;
                    }
                    if (!warn.isEmpty())
                        out->warn += (out->warn.isEmpty() ? "" : "\n")
                                   + (pat_mode ? ranges[k].name + ": " : QString()) + warn;
                }
                return true;
            },
            [=](bool ok) {
                if (!ok) {
                    if (!out->err.isEmpty() && out->err != "Cancelled.")
                        QMessageBox::critical(win, "T-test failed", out->err);
                    return;
                }
                if (!out->warn.isEmpty()) QMessageBox::warning(win, "T-test", out->warn);
                const QString tag = sanity ? QString(" · SANITY SPLIT") : QString();
                const QString z_label = "dcor z (≈ |t|)";
                if (!per_window) {
                    // One curve per range, side by side for patterns.
                    std::vector<float> joined;
                    std::vector<PlotWidget::PatternBand> bands;
                    int64_t n0 = 0, n1 = 0;
                    for (size_t k = 0; k < out->curves.size(); k++) {
                        const auto& c = out->curves[k];
                        const int64_t off = static_cast<int64_t>(joined.size());
                        joined.insert(joined.end(), c.z.begin(), c.z.end());
                        if (pat_mode)
                            bands.push_back({off, static_cast<int64_t>(joined.size()), ranges[k].name,
                                             themeTraceColor(static_cast<int>(k)), true});
                        n0 = std::max(n0, c.n0);
                        n1 = std::max(n1, c.n1);
                    }
                    const std::vector<double> df(joined.size(), 1e9);   // z is normal: no df
                    buildTTestResultTab(*wsp, nullptr, std::move(joined), n0, n1, count, true, &df, bands,
                        QString("Distance correlation, any order%1 — %2%3 traces (G0:%4  G1:%5)")
                            .arg(tag).arg(pat_mode ? QString("%1 patterns, ").arg(ranges.size()) : QString())
                            .arg(count).arg(n0).arg(n1), z_label);
                    wsp->activePlot()->setAxisLabels(pat_mode ? "Patterns (joined, raw samples)" : "Sample Index", z_label);
                    if (!pat_mode && keepsSamplePositions(job_pipeline))
                        wsp->activePlot()->setAxisMeta(fileSampleInterval(job_file->header()), ranges.front().raw_start);
                    return;
                }
                // One value per window.
                const DcorWindowResult& r = out->windows;
                std::vector<PlotWidget::PatternBand> bands;
                if (pat_mode)
                    for (size_t k = 0; k < ranges.size(); k++)
                        bands.push_back({static_cast<int64_t>(k), static_cast<int64_t>(k) + 1, ranges[k].name,
                                         themeTraceColor(static_cast<int>(k)), true});
                int64_t n0 = 0, n1 = 0;
                for (size_t k = 0; k < r.z.size(); k++) { n0 = std::max(n0, r.n0[k]); n1 = std::max(n1, r.n1[k]); }
                const std::vector<double> df(r.z.size(), 1e9);
                buildTTestResultTab(*wsp, nullptr, r.z, n0, n1, count, true, &df, bands,
                    QString("Multivariate distance correlation%1 — %2 (G0:%3  G1:%4)")
                        .arg(tag)
                        .arg(pat_mode ? QString("%1 patterns").arg(ranges.size())
                                      : QString("%1 windows of %2").arg(ranges.size()).arg(ranges.front().raw_len))
                        .arg(n0).arg(n1), z_label);
                PlotWidget* pw = wsp->activePlot();
                if (pat_mode) {
                    pw->setAxisLabels("Pattern", z_label);
                } else {
                    pw->setXScale(static_cast<double>(step), static_cast<double>(ranges.front().raw_start));
                    pw->setAxisLabels("Window start (raw sample)", z_label);
                }
                pw->resetView();
                const auto best = std::max_element(r.z.begin(), r.z.end());
                const size_t bi = static_cast<size_t>(best - r.z.begin());
                wsp->showStatus(QString("Strongest window: %1 (z = %2, p ≈ %3, R*² = %4)")
                    .arg(pat_mode ? ranges[bi].name : QString("samples %1–%2").arg(ranges[bi].raw_start)
                                                          .arg(ranges[bi].raw_start + ranges[bi].raw_len - 1))
                    .arg(static_cast<double>(*best), 0, 'f', 2)
                    .arg(dcorPValue(*best), 0, 'g', 2)
                    .arg(r.r2[bi], 0, 'g', 3), 20000);
            });
        return;
    }

    // ---- Bivariate run: every pair (a in A, b in B), or (t, t + Δ) ----
    if (cmb_order->currentIndex() == 2 || cmb_order->currentIndex() == 3) {
        const bool lag_mode = cmb_order->currentIndex() == 3;
        int64_t bytes = 0;
        std::vector<int32_t> lags;
        if (lag_mode) {
            int64_t len = 0;
            lagShape(len, lags);
            if (lags.empty() || len * static_cast<int64_t>(lags.size()) > kLagMaxCells) {
                QMessageBox::warning(win, "T-test", lbl_pairs->text());
                return;
            }
            bytes = estimateLagBytes(len, static_cast<int64_t>(lags.size()), lags.back(),
                                     wsp->plannedThreadBudget());
        } else {
            int64_t rows = 0, cols = 0;
            pairShape(rows, cols);
            if (rows * cols > kBivariateMaxPairs) {
                QMessageBox::warning(win, "T-test", lbl_pairs->text());
                return;
            }
            bytes = estimateBivariateBytes(rows, cols, wsp->plannedThreadBudget());
        }
        if (!confirmMemory(win, bytes, "The bivariate t-test",
                           "Shorter windows, fewer offsets or a Window Resample step in "
                           "the pipeline need less."))
            return;

        const int32_t tile_idx = sp_tile ? sp_tile->value() : 0;
        const ResolvedAlignment resolved = at_run.alignment.tile(tile_idx, h.num_samples);
        auto makeWindow = [&](const PairWindow& w, const QString& tag) {
            BivariateWindow bw;
            const int pi = w.src->currentData().toInt();
            if (pi >= 0) {
                const Pattern& p = run_pats[static_cast<size_t>(pi)];
                bw.name      = QString::fromStdString(p.def.name);
                bw.raw_start = p.def.raw_start;
                bw.raw_len   = p.def.raw_end - p.def.raw_start;
                bw.shifts    = p.res.shifts;
                bw.shifts_first_trace = p.res.first_trace;
            } else {
                bw.name      = tag;
                bw.raw_start = w.start->value();
                bw.raw_len   = std::min<int64_t>(w.len->value(), h.num_samples - bw.raw_start);
                if (chk_shifts->isChecked()) {
                    bw.shifts = resolved.shifts;
                    bw.shifts_first_trace = at_run.alignment.first_trace;
                }
            }
            return bw;
        };
        const BivariateWindow wa = makeWindow(win_a, lag_mode ? "range" : "A");
        const BivariateWindow wb = makeWindow(win_b, "B");
        const int64_t read_lo = ds_tiled && chk_shifts->isChecked() ? resolved.first_sample : 0;
        const int64_t read_hi = ds_tiled && chk_shifts->isChecked()
            ? resolved.first_sample + resolved.n_samples : h.num_samples;

        std::shared_ptr<TrsFile> job_file = at_run.file;
        std::vector<std::shared_ptr<ITransform>> job_pipeline;
        for (const auto& t : at_run.pipeline) job_pipeline.push_back(t->clone());
        const bool abs_value = chk_abs->isChecked();
        const bool sanity    = chk_sanity->isChecked();
        struct BiOut { BivariateResult r; QString warn, err; };
        auto out = std::make_shared<BiOut>();
        const QString fname = at_run.name + group_suffix;

        if (lag_mode) {
            struct LagOut { LagResult r; QString warn, err; };
            auto lout = std::make_shared<LagOut>();
            wsp->submitJob(QString("Bivariate t-test — %1, %2 offsets of %3").arg(wa.name).arg(lags.size()).arg(fname),
                [=](JobContext& ctx) {
                    auto prog = [&](int64_t done, int64_t total) {
                        ctx.setProgress(done, total);
                        return !ctx.cancelled();
                    };
                    return computeLagTTest(job_file.get(), job_pipeline, first, count, group_by,
                                           wa, lags, read_lo, read_hi, sanity, abs_value, prog,
                                           lout->r, lout->warn, lout->err);
                },
                [=](bool ok) {
                    if (!ok) {
                        if (!lout->err.isEmpty() && lout->err != "Cancelled.")
                            QMessageBox::critical(win, "T-test failed", lout->err);
                        return;
                    }
                    if (!lout->warn.isEmpty()) QMessageBox::warning(win, "T-test", lout->warn);
                    showLagResult(*wsp, lout->r, wa, job_pipeline, job_file, fname, count, abs_value, sanity);
                });
            return;
        }

        wsp->submitJob(QString("Bivariate t-test — %1 × %2 of %3").arg(wa.name, wb.name, fname),
            [=](JobContext& ctx) {
                auto prog = [&](int64_t done, int64_t total) {
                    ctx.setProgress(done, total);
                    return !ctx.cancelled();
                };
                return computeBivariateTTest(job_file.get(), job_pipeline, first, count, group_by,
                                             wa, wb, read_lo, read_hi, sanity, abs_value, prog,
                                             out->r, out->warn, out->err);
            },
            [=](bool ok) {
                if (!ok) {
                    if (!out->err.isEmpty() && out->err != "Cancelled.")
                        QMessageBox::critical(win, "T-test failed", out->err);
                    return;
                }
                if (!out->warn.isEmpty()) QMessageBox::warning(win, "T-test", out->warn);
                showBivariateResult(*wsp, out->r, wa, wb, job_pipeline, fname, sanity);
            });
        return;
    }

    // ---- Pattern run: each selected pattern on the raw traces, own shifts ----
    if (grp_pat && grp_pat->isChecked()) {
        if (onAddToChain && chk_add_chain && chk_add_chain->isChecked()) {
            ChainStep st;
            st.kind               = ChainStep::Kind::RunTTest;
            st.first_trace        = first;
            st.trace_count        = count;
            st.ttest_byte_idx     = group_by.byte;
            st.ttest_bit_mask     = group_by.mask;
            st.ttest_abs          = chk_abs->isChecked();
            st.ttest_use_patterns = true;
            st.ttest_order        = topt.order;
            st.ttest_integrate    = topt.integrate;
            st.ttest_sanity       = topt.sanity_split;
            st.ttest_show_first   = chk_first->isChecked();
            onAddToChain(st);
        }
        std::vector<Pattern> pats;
        for (int r = 0; r < lst_pat->count(); r++)
            if (lst_pat->item(r)->checkState() == Qt::Checked)
                pats.push_back(run_pats[static_cast<size_t>(
                    lst_pat->item(r)->data(Qt::UserRole).toInt())]);
        if (pats.empty()) {
            QMessageBox::information(win, "T-test", "Tick at least one pattern.");
            return;
        }
        std::shared_ptr<TrsFile> job_file = at_run.file;
        std::vector<std::shared_ptr<ITransform>> job_pipeline;
        for (const auto& t : at_run.pipeline) job_pipeline.push_back(t->clone());
        int64_t longest = 0;
        for (const auto& p : pats) longest = std::max(longest, p.def.raw_end - p.def.raw_start);
        if (!confirmTTestMemory(win, job_pipeline, longest, wsp->plannedThreadBudget(), topt.order))
            return;
        const bool abs_value = chk_abs->isChecked();

        struct PatOut {
            std::vector<std::shared_ptr<TTestAccumulator>> acc;
            std::vector<std::vector<float>> t, t1;
            std::vector<int64_t> n0, n1;
            QStringList warn;
            QString err;
        };
        auto out = std::make_shared<PatOut>();
        out->acc.resize(pats.size()); out->t.resize(pats.size()); out->t1.resize(pats.size());
        out->n0.resize(pats.size()); out->n1.resize(pats.size());
        const int64_t ns = h.num_samples;
        const QString fname = at_run.name + group_suffix;

        wsp->submitJob(QString("T-test — %1 patterns of %2").arg(pats.size()).arg(fname),
            [=](JobContext& ctx) {
                for (size_t k = 0; k < pats.size(); k++) {
                    const auto& p = pats[k];
                    QString warn, err;
                    auto prog = [&](int64_t done, int64_t total) {
                        ctx.setProgress(static_cast<int64_t>(k) * total + done,
                                        static_cast<int64_t>(pats.size()) * total);
                        return !ctx.cancelled();
                    };
                    if (!computeTTest(job_file.get(), job_pipeline, first, count,
                                      p.def.raw_start, p.def.raw_end - p.def.raw_start,
                                      group_by, p.res.shifts, p.res.first_trace,
                                      0, ns, abs_value, topt, prog,
                                      out->acc[k], out->t[k], out->n0[k], out->n1[k],
                                      warn, err, nullptr, show_first ? &out->t1[k] : nullptr)) {
                        out->err = err == "Cancelled." ? err
                                 : QString("Pattern \"%1\": %2").arg(QString::fromStdString(p.def.name), err);
                        return false;
                    }
                    if (!warn.isEmpty())
                        out->warn << QString("%1: %2").arg(QString::fromStdString(p.def.name), warn);
                }
                return true;
            },
            [=](bool ok) {
                if (!ok) {
                    if (!out->err.isEmpty() && out->err != "Cancelled.")
                        QMessageBox::critical(win, "T-test failed", out->err);
                    return;
                }
                if (!out->warn.isEmpty()) QMessageBox::warning(win, "T-test", out->warn.join('\n'));
                showPatternTTestResult(*wsp, pats, out->acc, std::move(out->t), out->t1, out->n0, out->n1,
                                       count, abs_value, run_kind, show_first);
            });
        return;
    }

    // Trace/sample range are always whatever's in the spinboxes now — Apply
    // last alignment shifts only controls whether shifts get looked up and
    // applied, not the range itself, so it can be applied to a subset of the
    // aligned traces instead of forcing the full aligned range.
    const bool use_alignment = chk_shifts->isChecked();
    const int32_t eff_first  = first;
    const int32_t eff_count  = count;
    const int64_t eff_first_sample = static_cast<int64_t>(sp_s_first->value());
    const int64_t eff_n_samples    = static_cast<int64_t>(sp_s_count->value()); // 0 = all
    const int32_t tile_idx = sp_tile ? sp_tile->value() : 0;
    ResolvedAlignment resolved_tt = at_run.alignment.tile(tile_idx, h.num_samples);
    const std::vector<int32_t> use_shifts = use_alignment ? resolved_tt.shifts : std::vector<int32_t>{};
    const int32_t shifts_first_trace = at_run.alignment.first_trace;
    // Valid raw-sample bounds for the shift-adjusted read — one tile's own
    // bounds when tiled, the whole file otherwise (see computeTTest()).
    const int64_t read_lo = ds_tiled ? resolved_tt.first_sample : 0;
    const int64_t read_hi = ds_tiled ? resolved_tt.first_sample + resolved_tt.n_samples : h.num_samples;

    const bool abs_value = chk_abs->isChecked();

    if (onAddToChain && chk_add_chain->isChecked()) {
        ChainStep s;
        s.kind                = ChainStep::Kind::RunTTest;
        s.first_trace          = first;
        s.trace_count           = count;
        s.use_last_alignment      = use_alignment;
        s.ttest_first_sample        = eff_first_sample;
        s.ttest_n_samples             = eff_n_samples;
        s.ttest_byte_idx                = group_by.byte;
        s.ttest_bit_mask                = group_by.mask;
        s.ttest_abs                       = abs_value;
        s.ttest_order                     = topt.order;
        s.ttest_integrate                 = topt.integrate;
        s.ttest_sanity                    = topt.sanity_split;
        s.ttest_show_first                = chk_first->isChecked();
        s.tile_idx                        = ds_tiled ? tile_idx : -1;
        onAddToChain(s);
    }

    // Everything the run needs is captured now, on the GUI thread: the file
    // by shared_ptr (so closing this tab mid-run can't unmap it) and the
    // pipeline as clones (so editing it afterwards doesn't change what this
    // run sees). Nothing inside the job may touch activeDs() — by the time
    // it finishes the user may well be on a different tab.
    std::shared_ptr<TrsFile> job_file = at_run.file;
    std::vector<std::shared_ptr<ITransform>> job_pipeline;
    for (const auto& t : at_run.pipeline) job_pipeline.push_back(t->clone());

    const int64_t prompt_ns = (eff_n_samples == 0)
        ? (h.num_samples - eff_first_sample)
        : std::min<int64_t>(eff_n_samples, h.num_samples - eff_first_sample);
    const bool want_live = chk_live->isChecked();
    // Live snapshots are computed straight from the run's accumulator, so a
    // live run needs no extra memory.
    if (!confirmTTestMemory(win, job_pipeline, prompt_ns, wsp->plannedThreadBudget(), topt.order))
        return;

    struct TTestOut {
        std::shared_ptr<TTestAccumulator> acc;
        std::vector<float> tstat, tstat1;   // tstat1: 1st-order curve of a 2nd-order run
        int64_t n0 = 0, n1 = 0;
        QString warn, err;
    };
    auto out = std::make_shared<TTestOut>();
    const QString job_title = QString("T-test — %1 (%2 traces)")
                                  .arg(at_run.name).arg(eff_count);

    std::shared_ptr<TTestLive>     live;
    std::shared_ptr<LiveTTestView> view;
    if (want_live) {
        live = std::make_shared<TTestLive>();
        live->snapshot_every = sp_every->value();
        if (chk_shuffle->isChecked())
            live->order = makeInterleavedOrder(eff_count, 0x7e57'5eedULL);
        view = createLiveTTestTab(*wsp, QString("Live %1 — %2").arg(run_kind, at_run.name),
                                  eff_count, abs_value, live);
        // Worker thread → GUI: keep only the newest snapshot and post at
        // most one redraw at a time, so a slow repaint drops intermediate
        // snapshots instead of queueing them up.
        std::weak_ptr<LiveTTestView> wv = view;
        live->on_snapshot = [wsp, win, wv](std::shared_ptr<const LiveTTestSnapshot> snap) {
            auto v = wv.lock();
            if (!v) return;
            {
                std::lock_guard<std::mutex> lk(v->m);
                v->pending = std::move(snap);
                if (v->posted) return;
                v->posted = true;
            }
            QMetaObject::invokeMethod(win, [wsp, win, wv]() {
                auto v = wv.lock();
                if (!v) return;
                std::shared_ptr<const LiveTTestSnapshot> s;
                {
                    std::lock_guard<std::mutex> lk(v->m);
                    s = std::move(v->pending);
                    v->posted = false;
                }
                if (s) { v->last = s; applyLiveTTestSnapshot(*wsp, *v, s); }
            }, Qt::QueuedConnection);
        };
    }

    const int job_id = wsp->submitJob(job_title,
        [=](JobContext& ctx) {
            return computeTTest(job_file.get(), job_pipeline,
                                eff_first, eff_count, eff_first_sample, eff_n_samples,
                                group_by, use_shifts, shifts_first_trace,
                                read_lo, read_hi, abs_value, topt,
                                [&ctx](int64_t done, int64_t total) {
                                    ctx.setProgress(done, total);
                                    return !ctx.cancelled();
                                },
                                out->acc, out->tstat, out->n0, out->n1,
                                out->warn, out->err, live.get(),
                                show_first ? &out->tstat1 : nullptr);
        },
        [=](bool ok) {
            if (view) finishLiveTTestView(*view, ok, ok ? QString() : out->err);
            if (!ok) {
                if (!out->err.isEmpty() && out->err != "Cancelled.")
                    QMessageBox::critical(win, "T-test failed", out->err);
                return;
            }
            // Stopping early is the user's own choice and already shown in
            // the live tab — only pop up for the other warnings.
            QStringList warn = out->warn.split('\n', Qt::SkipEmptyParts);
            warn.erase(std::remove_if(warn.begin(), warn.end(),
                [](const QString& l) { return l.startsWith("Stopped early"); }), warn.end());
            if (!warn.isEmpty()) QMessageBox::warning(win, "T-test", warn.join('\n'));
            const int32_t n_used = live ? static_cast<int32_t>(live->processed) : eff_count;
            const QString title = (topt.order == 1 && !topt.sanity_split && group_note.isEmpty()) ? QString()
                : QString("%1 — %2 traces (G0:%3  G1:%4)%5").arg(run_kind).arg(n_used)
                      .arg(out->n0).arg(out->n1).arg(abs_value ? QString(" |t|") : QString());
            buildTTestResultTab(*wsp, out->acc, std::move(out->tstat), out->n0, out->n1,
                                 n_used, abs_value, nullptr, {}, title);
            if (show_first) addFirstOrderOverlay(out->tstat1);
            if (keepsSamplePositions(job_pipeline))
                wsp->activePlot()->setAxisMeta(fileSampleInterval(job_file->header()), eff_first_sample);
        });
    if (view) view->job_id = job_id;
}


// ---------------------------------------------------------------------------
// Chain "Run T-test" step: always runs over the step's own
// first_trace/trace_count (the exact range chosen when the step was
// authored — matches showTTestDialog(*wsp, ), which no longer forces the full
// aligned range either). use_last_alignment only controls whether shifts
// get looked up/applied for that range, so a step can run alignment-shifted
// on any subset of the aligned traces.
// ---------------------------------------------------------------------------
bool runTTestChainStep(Workspace& ws, const ChainStep& step, QWidget* msg_parent, QString& err) {
    Workspace* const wsp = &ws;
    QWidget* const win = ws.window();
    (void)wsp; (void)win;
    const TraceSource at_run = ws.activeTraces();
    const std::vector<Pattern> run_pats = ws.activePatterns();
    if (!at_run.file) { err = "No file loaded."; return false; }
    const TrsHeader& h = at_run.file->header();
    if (h.data_length <= 0) {
        err = noDataBytesText(*at_run.file);
        return false;
    }

    bool have_ttest_param = h.param_map.count("ttest") > 0;
    const GroupBy group_by = have_ttest_param
        ? GroupBy(static_cast<int32_t>(h.param_map.at("ttest").offset))
        : GroupBy(step.ttest_byte_idx, step.ttest_bit_mask);
    const QString group_note = groupNote(h, group_by);

    const int32_t eff_first = step.first_trace;
    const int32_t eff_count = step.trace_count;
    if (eff_count < 2) {
        err = "Not enough traces in range (need at least 2).";
        return false;
    }
    TTestOptions topt;
    topt.order        = step.ttest_order == 2 ? 2 : 1;
    topt.integrate    = std::max(1, step.ttest_integrate);
    topt.sanity_split = step.ttest_sanity;
    const bool show_first = topt.order == 2 && step.ttest_show_first;
    const QString run_kind = QString("Welch t-test%1%2%3%4")
        .arg(group_note.isEmpty() ? QString() : " · " + group_note)
        .arg(topt.order == 2 ? QString(" 2nd order") : QString())
        .arg(topt.order == 2 && topt.integrate > 1 ? QString(" (window %1)").arg(topt.integrate) : QString())
        .arg(topt.sanity_split ? QString(" · SANITY SPLIT") : QString());
    auto progressFor = [](QProgressDialog& prog) {
        return [&prog](int64_t done, int64_t total) {
            prog.setMaximum(static_cast<int>(std::min<int64_t>(total, INT32_MAX)));
            prog.setValue(static_cast<int>(std::min<int64_t>(done, INT32_MAX)));
            QApplication::processEvents();
            return !prog.wasCanceled();
        };
    };

    if (step.ttest_use_patterns) {
        std::vector<Pattern> pats;
        for (const auto& p : run_pats) if (p.res.aligned) pats.push_back(p);
        if (pats.empty()) { err = "No aligned patterns — run an Align Patterns step first."; return false; }
        std::vector<std::shared_ptr<TTestAccumulator>> accs(pats.size());
        std::vector<std::vector<float>> ts(pats.size()), t1s(pats.size());
        std::vector<int64_t> n0s(pats.size()), n1s(pats.size());
        QStringList warns;
        QProgressDialog prog("T-test on patterns…", "Cancel", 0, 100, msg_parent);
        prog.setWindowModality(Qt::WindowModal);
        prog.setMinimumDuration(400);
        for (size_t k = 0; k < pats.size(); k++) {
            const auto& p = pats[k];
            prog.setLabelText(QString("Pattern %1 of %2 (%3)…").arg(k + 1).arg(pats.size())
                                  .arg(QString::fromStdString(p.def.name)));
            QString w;
            if (!computeTTest(at_run.file.get(), at_run.pipeline, eff_first, eff_count,
                              p.def.raw_start, p.def.raw_end - p.def.raw_start, group_by,
                              p.res.shifts, p.res.first_trace, 0, h.num_samples,
                              step.ttest_abs, topt, progressFor(prog),
                              accs[k], ts[k], n0s[k], n1s[k], w, err, nullptr,
                              show_first ? &t1s[k] : nullptr))
                return false;
            if (!w.isEmpty()) warns << QString("%1: %2").arg(QString::fromStdString(p.def.name), w);
        }
        if (!warns.isEmpty()) QMessageBox::warning(msg_parent, "T-test", warns.join('\n'));
        showPatternTTestResult(*wsp, pats, accs, std::move(ts), t1s, n0s, n1s, eff_count,
                               step.ttest_abs, run_kind, show_first);
        return true;
    }

    const bool use_alignment = step.use_last_alignment && at_run.alignment.n_samples > 0;
    const bool ds_tiled = at_run.alignment.tile_size > 0;
    const int32_t tile_idx = std::max<int32_t>(0, step.tile_idx);
    ResolvedAlignment resolved_tt = at_run.alignment.tile(tile_idx, h.num_samples);
    const std::vector<int32_t> use_shifts = use_alignment ? resolved_tt.shifts
                                                             : std::vector<int32_t>{};
    const int32_t shifts_first_trace = at_run.alignment.first_trace;
    const int64_t read_lo = ds_tiled ? resolved_tt.first_sample : 0;
    const int64_t read_hi = ds_tiled ? resolved_tt.first_sample + resolved_tt.n_samples : h.num_samples;

    // Deliberately synchronous, unlike the menu action: chain steps run in
    // order and a later one may depend on this result, so the Run loop has
    // to wait here rather than moving on while it computes.
    const int64_t prompt_ns = (step.ttest_n_samples == 0)
        ? (h.num_samples - step.ttest_first_sample)
        : std::min<int64_t>(step.ttest_n_samples, h.num_samples - step.ttest_first_sample);
#ifdef _OPENMP
    const int prompt_threads = std::clamp(omp_get_max_threads(), 1, 8);
#else
    const int prompt_threads = 1;
#endif
    if (!confirmTTestMemory(msg_parent, at_run.pipeline, prompt_ns, prompt_threads, topt.order)) {
        err = "Cancelled.";
        return false;
    }

    QProgressDialog prog("Accumulating traces…", "Cancel", 0, eff_count, msg_parent);
    prog.setWindowModality(Qt::WindowModal);
    prog.setMinimumDuration(400);

    std::shared_ptr<TTestAccumulator> acc_ptr;
    std::vector<float> tstat, tstat1;
    int64_t n0 = 0, n1 = 0;
    QString warn;
    if (!computeTTest(at_run.file.get(), at_run.pipeline,
                      eff_first, eff_count, step.ttest_first_sample, step.ttest_n_samples,
                      group_by, use_shifts, shifts_first_trace, read_lo, read_hi,
                      step.ttest_abs, topt, progressFor(prog),
                      acc_ptr, tstat, n0, n1, warn, err, nullptr,
                      show_first ? &tstat1 : nullptr))
        return false;
    prog.setValue(prog.maximum());
    if (!warn.isEmpty()) QMessageBox::warning(msg_parent, "T-test", warn);

    const QString title = (topt.order == 1 && !topt.sanity_split && group_note.isEmpty()) ? QString()
        : QString("%1 — %2 traces (G0:%3  G1:%4)%5").arg(run_kind).arg(eff_count).arg(n0).arg(n1)
              .arg(step.ttest_abs ? QString(" |t|") : QString());
    buildTTestResultTab(*wsp, acc_ptr, std::move(tstat), n0, n1, eff_count, step.ttest_abs,
                        nullptr, {}, title);
    if (keepsSamplePositions(at_run.pipeline))
        wsp->activePlot()->setAxisMeta(fileSampleInterval(h), step.ttest_first_sample);
    if (show_first && !tstat1.empty()) {
        QColor c = currentTheme().muted;
        c.setAlpha(150);
        wsp->activePlot()->addTrace(std::make_shared<std::vector<float>>(std::move(tstat1)), c, "1st order");
    }
    return true;
}

namespace {

const RegisterAnalysis reg([] {
    AnalysisInfo a;
    a.id        = "ttest";
    a.menu_text = "Welch &t-test (TVLA)…";
    a.order     = 10;
    a.run       = [](Workspace& ws) { showTTestDialog(ws, nullptr); };
    return a;
}());

}  // namespace
