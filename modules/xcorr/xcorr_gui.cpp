// Analyze › Cross-Correlation: the configuration dialog (methods, template
// drawing on the plot), the run, and the result window with its heatmap. The
// computation is in the core (inc/xcorr.h).

#include "align.h"
#include "analysis_registry.h"
#include "figure_dialog.h"
#include "gui_common.h"
#include "heatmap_widget.h"
#include "heatmap_window.h"
#include "movable_dialog.h"
#include "pattern_align.h"     // rawStartForProcessedIndex
#include "plot_widget.h"
#include "theme.h"
#include "xcorr.h"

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

// ---------------------------------------------------------------------------
// Cross-Correlation SCA
// ---------------------------------------------------------------------------

void runXCorr(Workspace& ws) {
    Workspace* const wsp = &ws;      // by value into the dialog's lambdas
    QWidget* const win = ws.window();
    // The active tab as it is while the dialog is built.
    const TraceSource src = ws.activeTraces();
    if (!src.file) {
        QMessageBox::information(win, "Cross-Correlation", "No file loaded.");
        return;
    }
    // A non-modal dialog: by the time a button here is pressed another tab
    // may be active. Its actions go back to this file first (returnToFile).
    const std::shared_ptr<TrsFile> dlg_file = src.file;
    const TrsHeader& h = dlg_file->header();
    int n_total   = h.num_traces;
    int n_samples = h.num_samples;

    // Reference/template window pickers below are pipeline-processed sample
    // units, same rationale and conversion helpers as onAlignTraces() — see
    // the comment there. Only the small "match this pattern" windows
    // (Two-Window's reference, Template Match's template) get this
    // treatment; the general "Samples" range shared by every method (matrix
    // size, search region) stays raw since it isn't a search/template window.
    const int64_t proc_total_xcorr = processedCountForRaw(src.pipeline, h.num_samples);

    struct TemplateSpec { int32_t trace; int64_t first; int64_t len; };
    // Heap-allocated (like draw_target below): cfg is non-modal, so onRunXCorr()
    // returns immediately and every lambda below must keep this alive by holding
    // a copy of the shared_ptr rather than a reference to a local that's gone.
    auto template_list = std::make_shared<QVector<TemplateSpec>>();

    // ---- Config dialog ----
    // Non-modal (show(), not exec()): QDialog::setVisible(false) tears down an
    // exec() event loop as soon as it's hidden, which made the old hide()-while-
    // drawing trick close this dialog outright instead of just stepping aside.
    // Non-modal avoids that entirely — the main plot is always interactive.
    // Deleted by hand, not WA_DeleteOnClose: an accepted run is queued and needs it.
    auto* cfg = new QDialog(win);
    cfg->setWindowTitle("Cross-Correlation — configuration");
    auto* vl_cfg = new QVBoxLayout(cfg);

    // Trace range
    auto* grp_traces = new QGroupBox("Traces");
    auto* fl_traces  = new QFormLayout(grp_traces);
    auto* sp_first   = new QSpinBox; sp_first->setRange(0, std::max(0, n_total - 1)); sp_first->setValue(0);
    auto* sp_count   = new QSpinBox; sp_count->setRange(1, n_total); sp_count->setValue(n_total);
    fl_traces->addRow("First trace:", sp_first);
    fl_traces->addRow("Count:",       sp_count);
    addSelectAllTracesButton(fl_traces, sp_first, sp_count, n_total);

    // Sample range
    auto* grp_samples = new QGroupBox("Samples");
    auto* fl_samples  = new QFormLayout(grp_samples);
    auto* sp_s_first  = new QSpinBox; sp_s_first->setRange(0, std::max(0, n_samples - 1)); sp_s_first->setValue(0);
    auto* sp_s_count  = new QSpinBox; sp_s_count->setRange(0, n_samples); sp_s_count->setValue(0);
    sp_s_count->setSpecialValueText("All");
    fl_samples->addRow("First sample:", sp_s_first);
    fl_samples->addRow("Count (0=all):", sp_s_count);

    // Stride / downsampling
    auto* grp_ds   = new QGroupBox("Downsampling");
    auto* fl_ds    = new QFormLayout(grp_ds);
    auto* sp_stride = new QSpinBox; sp_stride->setRange(1, 10000); sp_stride->setValue(1);
    sp_stride->setToolTip("Take every Nth sample; M = ceil(num_samples / stride).\n"
                          "Increase to reduce memory and computation time.");
    auto* lbl_M    = new QLabel;
    auto* lbl_mem  = new QLabel;
    fl_ds->addRow("Stride:", sp_stride);
    fl_ds->addRow("Output M (samples):", lbl_M);
    fl_ds->addRow("Matrix memory:", lbl_mem);

    // Method
    auto* grp_method  = new QGroupBox("Method");
    auto* vl_method   = new QVBoxLayout(grp_method);
    auto* rb_baseline = new QRadioButton("Baseline  (direct M×M outer products)");
    auto* rb_dual     = new QRadioButton("Dual Matrix  (via n×n Gram eigendecomposition)");
    auto* rb_mp       = new QRadioButton("MP-Cleaned  (Marchenko-Pastur denoising)");
    rb_baseline->setChecked(true);
    auto* lbl_dual_warn = new QLabel(
        "<small><i>Dual / MP methods use Eigen SelfAdjointEigenSolver + OpenMP.\n"
        "Memory limit: ~4 GB. Practical limit: n ≤ 5000 for reasonable speed.</i></small>");
    lbl_dual_warn->setTextFormat(Qt::RichText);
    lbl_dual_warn->setWordWrap(true);
    lbl_dual_warn->setEnabled(false);
    auto* rb_twowin   = new QRadioButton("Two-Window Template Match  (search × ref rectangular C)");
    auto* rb_template = new QRadioButton("Template Match  (fixed template, sliding NCC per trace)");
    // MP threshold scale (only shown for MP-Cleaned)
    auto* mp_scale_row   = new QWidget;
    auto* mp_scale_hl    = new QHBoxLayout(mp_scale_row);
    mp_scale_hl->setContentsMargins(20, 0, 0, 0);
    auto* mp_scale_lbl   = new QLabel("Threshold scale (×λ+):");
    auto* sp_mp_scale    = new QDoubleSpinBox;
    sp_mp_scale->setRange(1.0, 10.0);
    sp_mp_scale->setSingleStep(0.1);
    sp_mp_scale->setDecimals(2);
    sp_mp_scale->setValue(1.0);
    sp_mp_scale->setToolTip("Multiply λ+ by this factor before thresholding.\n"
                            "1.0 = standard MP cutoff.\n"
                            ">1.0 = keep only stronger signal components (more denoising).");
    mp_scale_hl->addWidget(mp_scale_lbl);
    mp_scale_hl->addWidget(sp_mp_scale);
    mp_scale_row->setVisible(false);

    vl_method->addWidget(rb_baseline);
    vl_method->addWidget(rb_dual);
    vl_method->addWidget(rb_mp);
    vl_method->addWidget(mp_scale_row);
    vl_method->addWidget(rb_twowin);
    vl_method->addWidget(rb_template);
    vl_method->addWidget(lbl_dual_warn);

    QObject::connect(rb_mp,   &QRadioButton::toggled, mp_scale_row, &QWidget::setVisible);
    QObject::connect(rb_dual, &QRadioButton::toggled, lbl_dual_warn, &QLabel::setEnabled);
    QObject::connect(rb_mp,   &QRadioButton::toggled, [lbl_dual_warn, rb_dual, rb_mp]() {
        lbl_dual_warn->setEnabled(rb_dual->isChecked() || rb_mp->isChecked());
    });

    // Alignment group. Tiled alignment isn't supported here yet
    // (align_shifts.size() would be num_traces*n_tiles, fed straight into
    // the compute loop below as a trace count) — treated the same as "no
    // alignment" so the checkbox stays off and disabled, with its own
    // explanatory tooltip.
    const bool has_alignment_xcorr   = (src.alignment.n_samples > 0) && (src.alignment.tile_size <= 0);
    const bool tiled_alignment_xcorr = (src.alignment.n_samples > 0) && (src.alignment.tile_size > 0);
    const int  n_align_discarded_xcorr = static_cast<int>(std::count(
        src.alignment.shifts.begin(), src.alignment.shifts.end(), kAlignDiscardShift));
    auto* grp_align_xcorr  = new QGroupBox("Alignment");
    auto* fl_align_xcorr   = new QFormLayout(grp_align_xcorr);
    auto* chk_shifts_xcorr = new QCheckBox("Apply last alignment shifts");
    chk_shifts_xcorr->setChecked(has_alignment_xcorr);
    chk_shifts_xcorr->setEnabled(has_alignment_xcorr);
    chk_shifts_xcorr->setToolTip(tiled_alignment_xcorr
        ? "The last alignment run used tiling — Cross-Correlation doesn't support tiled alignment yet."
        : has_alignment_xcorr
              ? QString("Use shifts from the last alignment run (%1 traces, first_sample=%2, n_samples=%3)."
                         "%4")
                    .arg(src.alignment.shifts.size()).arg(src.alignment.first_sample).arg(src.alignment.n_samples)
                    .arg(n_align_discarded_xcorr > 0
                             ? QString(" %1 of those are marked discarded and will be skipped.").arg(n_align_discarded_xcorr)
                             : QString())
              : "No alignment has been applied to the main view yet.");
    fl_align_xcorr->addRow(chk_shifts_xcorr);
    // NOTE: [=] (not [&]) throughout this dialog — cfg is non-modal, so
    // runXCorr() returns as soon as cfg->show() runs, and these lambdas keep
    // firing long after that. Capturing locals by reference would dangle.
    auto applyAlignmentToSpinboxesXCorr = [=](bool on) {
        if (on) {
            const TraceAlignment al = wsp->activeTraces().alignment;
            sp_first->setValue(al.first_trace);
            sp_count->setValue(static_cast<int>(al.shifts.size()));
            sp_s_first->setValue(static_cast<int>(al.first_sample));
            sp_s_count->setValue(static_cast<int>(al.n_samples));
        }
        sp_first->setEnabled(!on);
        sp_count->setEnabled(!on);
        sp_s_first->setEnabled(!on);
        sp_s_count->setEnabled(!on);
    };
    QObject::connect(chk_shifts_xcorr, &QCheckBox::toggled, cfg, [=](bool on){ applyAlignmentToSpinboxesXCorr(on); });
    if (has_alignment_xcorr) applyAlignmentToSpinboxesXCorr(true);

    // Reference window (Two-Window mode only)
    auto* grp_ref   = new QGroupBox("Reference Window (Two-Window mode)");
    auto* fl_ref    = new QFormLayout(grp_ref);
    auto* sp_r_first = new QSpinBox;
    sp_r_first->setRange(0, static_cast<int>(std::max<int64_t>(0, proc_total_xcorr - 1)));
    sp_r_first->setValue(0);
    sp_r_first->setToolTip("Pipeline-processed sample index.");
    auto* sp_r_count = new QSpinBox;
    sp_r_count->setRange(1, static_cast<int>(std::max<int64_t>(1, proc_total_xcorr)));
    sp_r_count->setValue(static_cast<int>(std::min<int64_t>(512, proc_total_xcorr)));
    sp_r_count->setToolTip("Length in pipeline-processed samples.");
    fl_ref->addRow("Ref first sample (pipeline samples):", sp_r_first);
    fl_ref->addRow("Ref count (pipeline samples):",        sp_r_count);
    grp_ref->setVisible(false);
    QObject::connect(rb_twowin, &QRadioButton::toggled, grp_ref, &QWidget::setVisible);

    // Template region(s) (Template Match mode only): step 1 — pick one or more templates.
    // Each entry queued in the list below is matched independently; a separate
    // result window opens for every template once the run completes.
    auto* grp_tmpl   = new QGroupBox("1 · Templates  (Template Match mode)");
    auto* vl_tmpl    = new QVBoxLayout(grp_tmpl);
    auto* fl_tmpl    = new QFormLayout;
    vl_tmpl->addLayout(fl_tmpl);
    auto* sp_tmpl_trace = new QSpinBox;
    sp_tmpl_trace->setRange(0, std::max(0, n_total - 1));
    sp_tmpl_trace->setValue(wsp->shownFirstTrace());
    sp_tmpl_trace->setToolTip("Absolute trace index the template pattern is extracted from.");
    auto* sp_tmpl_first = new QSpinBox;
    sp_tmpl_first->setRange(0, static_cast<int>(std::max<int64_t>(0, proc_total_xcorr - 1)));
    sp_tmpl_first->setValue(0);
    sp_tmpl_first->setToolTip("Pipeline-processed sample index.");
    auto* sp_tmpl_len   = new QSpinBox;
    sp_tmpl_len->setRange(2, static_cast<int>(std::max<int64_t>(2, proc_total_xcorr)));
    sp_tmpl_len->setValue(static_cast<int>(std::min<int64_t>(512, proc_total_xcorr)));
    sp_tmpl_len->setToolTip("Length in pipeline-processed samples.");

    // Seed from first crop range if one exists (crop ranges are always raw —
    // the plot's own coordinate system — so convert to processed here).
    if (!wsp->activePlot()->cropRanges().empty()) {
        auto [cs, ce] = wsp->activePlot()->cropRanges()[0];
        int64_t pcs = processedCountForRaw(src.pipeline, cs);
        int64_t pce = processedCountForRaw(src.pipeline, ce);
        sp_tmpl_first->setValue(static_cast<int>(pcs));
        sp_tmpl_len->setValue(static_cast<int>(std::max<int64_t>(2, pce - pcs)));
    }

    auto* btn_draw_tmpl = new QPushButton("Draw on plot →");
    btn_draw_tmpl->setToolTip("Switch the main plot to crop-select mode.\n"
                              "Drag to mark the template region, press Enter to confirm\n"
                              "(Escape cancels), then this dialog comes back.");

    auto* tmpl_region_row = new QWidget;
    auto* tmpl_region_hl  = new QHBoxLayout(tmpl_region_row);
    tmpl_region_hl->setContentsMargins(0, 0, 0, 0);
    tmpl_region_hl->addWidget(new QLabel("First:"));
    tmpl_region_hl->addWidget(sp_tmpl_first);
    tmpl_region_hl->addWidget(new QLabel("Length:"));
    tmpl_region_hl->addWidget(sp_tmpl_len);
    tmpl_region_hl->addWidget(btn_draw_tmpl);
    tmpl_region_hl->addStretch();

    fl_tmpl->addRow("Template trace:",  sp_tmpl_trace);
    fl_tmpl->addRow("Template region (pipeline samples):", tmpl_region_row);

    // Queued templates — each drawn region is appended here automatically;
    // "Add to list" lets you queue the current spin-box values without drawing.
    auto* lw_templates = new QListWidget;
    lw_templates->setToolTip("Each entry here is matched independently against the search\n"
                             "region — one result window opens per template.\n"
                             "Empty list = run once, using the values above.");
    auto* hl_tmpl_btns    = new QHBoxLayout;
    auto* btn_tmpl_add    = new QPushButton("Add to list");
    auto* btn_tmpl_remove = new QPushButton("Remove");
    btn_tmpl_remove->setEnabled(false);
    hl_tmpl_btns->addWidget(btn_tmpl_add);
    hl_tmpl_btns->addWidget(btn_tmpl_remove);
    hl_tmpl_btns->addStretch();
    vl_tmpl->addWidget(lw_templates);
    vl_tmpl->addLayout(hl_tmpl_btns);

    auto tmplSummary = [](const TemplateSpec& s) {
        return QString("Trace %1   [%2, %3)   len %4")
            .arg(s.trace).arg(s.first).arg(s.first + s.len).arg(s.len);
    };
    auto addTemplateToList = [=](const TemplateSpec& spec) {
        template_list->push_back(spec);
        new QListWidgetItem(tmplSummary(spec), lw_templates);
    };

    QObject::connect(lw_templates, &QListWidget::currentRowChanged, cfg, [=](int row) {
        btn_tmpl_remove->setEnabled(row >= 0);
    });
    QObject::connect(btn_tmpl_add, &QPushButton::clicked, cfg, [=]() {
        // sp_tmpl_first/sp_tmpl_len are pipeline-processed; TemplateSpec (and
        // everything that consumes it) expects raw sample positions/counts.
        const auto pl = wsp->activeTraces().pipeline;
        int64_t proc_first = static_cast<int64_t>(sp_tmpl_first->value());
        int64_t proc_end    = proc_first + static_cast<int64_t>(sp_tmpl_len->value());
        int64_t raw_first  = rawStartForProcessedIndex(pl, proc_first, h.num_samples);
        int64_t raw_end     = rawCountForProcessedCount(pl, proc_end,   h.num_samples);
        addTemplateToList({ static_cast<int32_t>(sp_tmpl_trace->value()),
                            raw_first, std::max<int64_t>(1, raw_end - raw_first) });
    });
    QObject::connect(btn_tmpl_remove, &QPushButton::clicked, cfg, [=]() {
        int row = lw_templates->currentRow();
        if (row < 0) return;
        template_list->remove(row);
        delete lw_templates->takeItem(row);
    });

    grp_tmpl->setVisible(false);
    QObject::connect(rb_template, &QRadioButton::toggled, grp_tmpl, &QWidget::setVisible);

    // Search region draw button, appended next to the existing "Samples" group
    // (used as the search window in Template Match mode).
    auto* btn_draw_search = new QPushButton("Draw on plot →");
    btn_draw_search->setToolTip("Switch the main plot to crop-select mode.\n"
                                "Drag to mark the search region, press Enter to confirm\n"
                                "(Escape cancels), then this dialog comes back.");
    btn_draw_search->setVisible(false);
    fl_samples->addRow("", btn_draw_search);
    QObject::connect(rb_template, &QRadioButton::toggled, btn_draw_search, &QWidget::setVisible);
    QObject::connect(rb_template, &QRadioButton::toggled, cfg, [=](bool on) {
        grp_samples->setTitle(on ? "2 · Search Region" : "Samples");
    });

    // ── Interactive drag-select wiring, shared between the two drawable
    //    regions (template / search) — only one can be "active" at a time.
    enum class DrawTarget { None, Template, Search };
    auto draw_target = std::make_shared<DrawTarget>(DrawTarget::None);

    // cfg is non-modal (show(), not exec()), so the main plot stays interactive
    // the whole time — no need to hide/show this dialog to "step out of the way".
    // The plot of the file this dialog was opened for, not whichever is active later.
    const QPointer<PlotWidget> draw_plot = wsp->activePlot();
    auto startDraw = [=](DrawTarget target) {
        if (!draw_plot || !wsp->returnToFile(dlg_file, cfg)) return;   // draw on this dialog's file
        *draw_target = target;
        draw_plot->clearCropRanges();
        draw_plot->setMode(InteractionMode::CropSelect);
        btn_draw_tmpl->setText("Drag, then Enter…");
        btn_draw_search->setText("Drag, then Enter…");
        btn_draw_tmpl->setEnabled(false);
        btn_draw_search->setEnabled(false);
    };
    QObject::connect(btn_draw_tmpl,   &QPushButton::clicked, cfg, [=]() { startDraw(DrawTarget::Template); });
    QObject::connect(btn_draw_search, &QPushButton::clicked, cfg, [=]() { startDraw(DrawTarget::Search); });

    auto* crop_guard = new QObject(cfg);
    QObject::connect(draw_plot, &PlotWidget::cropRangesChanged, crop_guard, [=]() {
        if (!draw_plot) return;
        const auto& ranges = draw_plot->cropRanges();
        if (ranges.empty() || *draw_target == DrawTarget::None) return;
        auto [s, e] = ranges.back();
        if (*draw_target == DrawTarget::Template) {
            sp_tmpl_first->setValue(static_cast<int>(s));
            sp_tmpl_len->setValue(static_cast<int>(std::max<int64_t>(2, e - s)));
            // Each confirmed drag queues its own template — draw again for another.
            addTemplateToList({ static_cast<int32_t>(sp_tmpl_trace->value()),
                                s, std::max<int64_t>(2, e - s) });
        } else {
            sp_s_first->setValue(static_cast<int>(s));
            sp_s_count->setValue(static_cast<int>(std::max<int64_t>(2, e - s)));
        }
        *draw_target = DrawTarget::None;
        draw_plot->setMode(InteractionMode::Pan);
        btn_draw_tmpl->setText("Draw on plot →");
        btn_draw_search->setText("Draw on plot →");
        btn_draw_tmpl->setEnabled(true);
        btn_draw_search->setEnabled(true);
        cfg->raise();
        cfg->activateWindow();
    });

    // Restore Pan mode (and bring the dialog back) if it's closed/hidden mid-draw
    QObject::connect(cfg, &QDialog::finished, cfg, [=](int) {
        if (!draw_plot || *draw_target == DrawTarget::None) return;   // only a drawing this dialog started
        if (draw_plot->mode() == InteractionMode::CropSelect)
            draw_plot->setMode(InteractionMode::Pan);
    });
    // QDialog::accept()/reject() call done(), which hide()s rather than close()s
    // the dialog — WA_DeleteOnClose alone would never fire, so clean up
    // explicitly: here when cancelled, after the run when accepted.
    QObject::connect(cfg, &QDialog::rejected, cfg, &QObject::deleteLater);

    // Update output-size / memory estimate labels (accounts for pipeline decimation).
    // Branches on Template Match (n_traces × n_lags) vs. matrix methods (M × M).
    auto updateEstimate = [=]() {
        int64_t ns = sp_s_count->value() == 0 ? n_samples : sp_s_count->value();
        for (const auto& t : wsp->activeTraces().pipeline) ns = t->transformedCount(ns);
        int st = sp_stride->value();
        double mem_mb;
        if (rb_template->isChecked()) {
            // sp_tmpl_len is already pipeline-processed — unlike ns above,
            // it must NOT be run through transformedCount() again.
            int64_t tmpl_ns = static_cast<int64_t>(sp_tmpl_len->value());
            int64_t n_lags = std::max<int64_t>(1, (ns - tmpl_ns) / std::max(1, st) + 1);
            lbl_M->setText(QString("%1 lags").arg(n_lags));
            mem_mb = static_cast<double>(sp_count->value()) * static_cast<double>(n_lags) * 4.0
                   / (1024.0 * 1024.0);
        } else {
            int64_t M = (ns + st - 1) / st;
            lbl_M->setText(QString::number(M));
            mem_mb = static_cast<double>(M) * M * 4.0 / (1024.0 * 1024.0);
        }
        if (mem_mb >= 1024.0)
            lbl_mem->setText(QString("%1 GB").arg(mem_mb / 1024.0, 0, 'f', 2));
        else
            lbl_mem->setText(QString("%1 MB").arg(mem_mb, 0, 'f', 1));
    };
    QObject::connect(sp_stride,    QOverload<int>::of(&QSpinBox::valueChanged), cfg, [=](int) { updateEstimate(); });
    QObject::connect(sp_s_count,   QOverload<int>::of(&QSpinBox::valueChanged), cfg, [=](int) { updateEstimate(); });
    QObject::connect(sp_count,     QOverload<int>::of(&QSpinBox::valueChanged), cfg, [=](int) { updateEstimate(); });
    QObject::connect(sp_tmpl_len,  QOverload<int>::of(&QSpinBox::valueChanged), cfg, [=](int) { updateEstimate(); });
    QObject::connect(rb_template,  &QRadioButton::toggled, cfg, [=](bool) { updateEstimate(); });
    updateEstimate();

    // Method only — stride is left out on purpose: it sets the output matrix
    // size, which depends on this file's sample count.
    auto mem = std::make_shared<DialogMemory>("xcorr");
    mem->bind(rb_baseline, "method_baseline");
    mem->bind(rb_dual, "method_dual");
    mem->bind(rb_mp, "method_mp");
    mem->bind(rb_twowin, "method_twowin");
    mem->bind(rb_template, "method_template");
    mem->bind(sp_mp_scale, "mp_scale");
    mem->restore();

    auto* cfg_bb = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    cfg_bb->button(QDialogButtonBox::Ok)->setText("Run cross-correlation");
    QObject::connect(cfg_bb, &QDialogButtonBox::accepted, cfg, &QDialog::accept);
    QObject::connect(cfg_bb, &QDialogButtonBox::rejected, cfg, &QDialog::reject);

    vl_cfg->addWidget(grp_traces);
    vl_cfg->addWidget(grp_samples);
    vl_cfg->addWidget(grp_align_xcorr);
    vl_cfg->addWidget(grp_ref);
    vl_cfg->addWidget(grp_ds);
    vl_cfg->addWidget(grp_method);
    vl_cfg->addWidget(grp_tmpl);
    vl_cfg->addWidget(cfg_bb);

    // Everything below used to run synchronously after `cfg.exec()` returned
    // Accepted. Now that cfg is non-modal, it runs instead when the user clicks
    // OK, via QDialog::accepted(), queued: the run (progress loops, result
    // windows) must not happen inside done(), which still emits finished()
    // afterwards — on Qt 6.4 building the result window there left finished()
    // reading freed memory. The dialog goes once the run is over.
    QObject::connect(cfg, &QDialog::accepted, cfg, [=]() {
    struct DeleteAfterRun { QDialog* d; ~DeleteAfterRun() { d->deleteLater(); } } delete_after{cfg};
    if (!wsp->returnToFile(dlg_file, cfg)) return;
    mem->save();
    // Copies: the progress loops below run the event loop, where the tab can
    // be closed or its pipeline edited.
    const TraceSource now = wsp->activeTraces();
    const auto xc_pipeline = now.pipeline;

    int32_t first_trace  = static_cast<int32_t>(sp_first->value());
    int32_t num_traces   = static_cast<int32_t>(sp_count->value());
    int64_t first_sample = static_cast<int64_t>(sp_s_first->value());
    int64_t num_samples_req = static_cast<int64_t>(sp_s_count->value()); // 0 = all
    int32_t stride       = static_cast<int32_t>(sp_stride->value());
    bool    is_twowin    = rb_twowin->isChecked();
    bool    is_template  = rb_template->isChecked();
    double  mp_scale     = sp_mp_scale->value();
    XCorrMethod method   = rb_mp->isChecked()     ? XCorrMethod::MPCleaned
                         : rb_dual->isChecked()    ? XCorrMethod::DualMatrix
                         : is_twowin               ? XCorrMethod::TwoWindow
                         : is_template             ? XCorrMethod::TemplateMatch
                                                   : XCorrMethod::Baseline;

    const bool use_alignment_xcorr = chk_shifts_xcorr->isChecked();
    if (use_alignment_xcorr) {
        first_trace      = now.alignment.first_trace;
        num_traces       = static_cast<int32_t>(now.alignment.shifts.size());
        first_sample     = now.alignment.first_sample;
        num_samples_req  = now.alignment.n_samples;
    }
    std::vector<int32_t> use_shifts = use_alignment_xcorr ? now.alignment.shifts : std::vector<int32_t>{};

    // Template Match: the queued list, or (if empty) the currently staged
    // trace/first/length spin-box values as a single implicit template.
    std::vector<TemplateSpec> template_specs;
    if (is_template) {
        for (const auto& s : *template_list) template_specs.push_back(s);
        if (template_specs.empty()) {
            // sp_tmpl_first/sp_tmpl_len are pipeline-processed; convert to
            // raw, same as the "Add to list" button does.
            const auto& pl = xc_pipeline;
            int64_t proc_first = static_cast<int64_t>(sp_tmpl_first->value());
            int64_t proc_end    = proc_first + static_cast<int64_t>(sp_tmpl_len->value());
            int64_t raw_first  = rawStartForProcessedIndex(pl, proc_first, h.num_samples);
            int64_t raw_end     = rawCountForProcessedCount(pl, proc_end,   h.num_samples);
            template_specs.push_back({ static_cast<int32_t>(sp_tmpl_trace->value()),
                                       raw_first, std::max<int64_t>(1, raw_end - raw_first) });
        }
    }

    // Memory warning for large matrices (effective M accounts for pipeline).
    // For Template Match this is the worst case across all queued templates —
    // each is computed (and shown) one at a time, so memory isn't cumulative.
    {
        int64_t ns = num_samples_req == 0 ? (n_samples - first_sample) : num_samples_req;
        for (const auto& t : xc_pipeline) ns = t->transformedCount(ns);
        double mem_mb = 0.0;
        if (is_template) {
            for (const auto& spec : template_specs) {
                int64_t tmpl_ns = spec.len;
                for (const auto& t : xc_pipeline) tmpl_ns = t->transformedCount(tmpl_ns);
                int64_t n_lags = std::max<int64_t>(1, (ns - tmpl_ns) / std::max(1, stride) + 1);
                double mb = static_cast<double>(num_traces) * static_cast<double>(n_lags) * 4.0
                          / (1024.0 * 1024.0);
                mem_mb = std::max(mem_mb, mb);
            }
        } else {
            int64_t M = (ns + stride - 1) / stride;
            mem_mb = static_cast<double>(M) * M * 4.0 / (1024.0 * 1024.0);
        }
        if (!confirmMemory(win, static_cast<int64_t>(mem_mb * 1024.0 * 1024.0), "The cross-correlation"))
            return;
    }

    // ---- Progress dialog ----
    QProgressDialog prog("Initialising…", "Cancel", 0, 100, win);
    prog.setWindowModality(Qt::WindowModal);
    prog.setMinimumDuration(0);
    prog.setValue(0);
    QApplication::processEvents();

    // ---- Result window (called once per template for Template Match,
    //      once overall for the matrix methods) ----
    auto showResultWindow = [=](XCorrResult result_in, const QString& extra_title) {
    auto result_ptr = std::make_shared<XCorrResult>(std::move(result_in));

    auto* dlg = new QDialog(win);
    dlg->setAttribute(Qt::WA_DeleteOnClose);

    QString method_str = result_ptr->method == XCorrMethod::MPCleaned      ? "MP-Cleaned"
                       : result_ptr->method == XCorrMethod::DualMatrix      ? "Dual Matrix"
                       : result_ptr->method == XCorrMethod::TwoWindow       ? "Two-Window"
                       : result_ptr->method == XCorrMethod::TemplateMatch   ? "Template Match"
                                                                             : "Baseline";
    QString title = (result_ptr->method == XCorrMethod::TemplateMatch)
        ? QString("Template Match  template_len=%1  traces=%2  lags=%3  lag_stride=%4")
              .arg(result_ptr->tm_template_len).arg(result_ptr->rows).arg(result_ptr->cols)
              .arg(result_ptr->tm_lag_stride)
        : (result_ptr->method == XCorrMethod::TwoWindow)
        ? QString("Two-Window Match  search=%1  ref=%2  n=%3")
              .arg(result_ptr->rows).arg(result_ptr->cols).arg(result_ptr->n_traces)
        : QString("Cross-Correlation [%1]  M=%2  n=%3")
              .arg(method_str).arg(result_ptr->M).arg(result_ptr->n_traces);
    if (!extra_title.isEmpty()) title += "  " + extra_title;
    if (result_ptr->method == XCorrMethod::MPCleaned) {
        title += QString("  λ+=%1").arg(result_ptr->lambda_plus, 0, 'g', 4);
        if (result_ptr->mp_threshold_scale > 1.0)
            title += QString("×%1").arg(result_ptr->mp_threshold_scale, 0, 'f', 2);
        title += QString("  signal=%1").arg(result_ptr->n_signal);
    }
    dlg->setWindowTitle(title);
    dlg->resize(820, 760);

    auto* heatmap = new HeatmapWidget(dlg);
    heatmap->setMatrix(result_ptr->matrix, result_ptr->rows, result_ptr->cols);

    // Controls row
    auto* lbl_hover   = new QLabel("Hover over matrix to inspect values");
    lbl_hover->setTextInteractionFlags(Qt::TextSelectableByMouse);

    auto* lbl_vmin    = new QLabel("Color min:");
    auto* lbl_vmax    = new QLabel("Color max:");
    auto* sp_vmin     = new QDoubleSpinBox;
    auto* sp_vmax     = new QDoubleSpinBox;
    sp_vmin->setRange(-1e9, 1e9); sp_vmin->setDecimals(4); sp_vmin->setValue(-1.0);
    sp_vmax->setRange(-1e9, 1e9); sp_vmax->setDecimals(4); sp_vmax->setValue( 1.0);
    sp_vmin->setSingleStep(0.1);
    sp_vmax->setSingleStep(0.1);

    auto* btn_reset_view     = new QPushButton("Reset View");
    auto* btn_exp_png        = new QPushButton("Export PNG…");
    auto* btn_exp_npy        = new QPushButton("Export matrix .npy…");
    auto* btn_show_traces    = new QPushButton("Show corr traces…");
    auto* btn_exp_corr_trs   = new QPushButton("Export corr traces .trs…");

    // Compute actual data range for sensible default colour bounds
    {
        float dmin =  1e38f, dmax = -1e38f;
        for (float v : result_ptr->matrix) {
            if (v < dmin) dmin = v;
            if (v > dmax) dmax = v;
        }
        float abs_max = std::max(std::abs(dmin), std::abs(dmax));
        sp_vmin->setValue(static_cast<double>(-abs_max));
        sp_vmax->setValue(static_cast<double>( abs_max));
        heatmap->setColorRange(-abs_max, abs_max);
    }

    QObject::connect(sp_vmin, QOverload<double>::of(&QDoubleSpinBox::valueChanged), [=](double v) {
        heatmap->setColorRange(static_cast<float>(v), static_cast<float>(sp_vmax->value()));
    });
    QObject::connect(sp_vmax, QOverload<double>::of(&QDoubleSpinBox::valueChanged), [=](double v) {
        heatmap->setColorRange(static_cast<float>(sp_vmin->value()), static_cast<float>(v));
    });
    QObject::connect(btn_reset_view, &QPushButton::clicked, heatmap, &HeatmapWidget::resetView);

    QObject::connect(heatmap, &HeatmapWidget::hoverInfo, dlg, [lbl_hover, result_ptr](int s1, int s2, float val) {
        if (result_ptr->method == XCorrMethod::TemplateMatch) {
            int64_t abs_sample = result_ptr->tm_search_first_sample
                               + static_cast<int64_t>(s2) * result_ptr->tm_lag_stride;
            lbl_hover->setText(
                QString("Trace %1  lag %2 (sample %3)  NCC = %4")
                    .arg(tmRowTrace(*result_ptr, s1))
                    .arg(s2).arg(abs_sample)
                    .arg(static_cast<double>(val), 0, 'g', 6));
        } else {
            lbl_hover->setText(
                QString("C[%1, %2] = %3").arg(s1).arg(s2)
                    .arg(static_cast<double>(val), 0, 'g', 6));
        }
    });

    // Processing controls
    auto* lbl_scheme2   = new QLabel("Color scheme:");
    auto* combo_scheme2 = new QComboBox;
    combo_scheme2->addItems({"RdBu", "Grayscale", "Hot", "Viridis", "Plasma", "Lukasz"});
    QObject::connect(combo_scheme2, QOverload<int>::of(&QComboBox::currentIndexChanged), [=](int idx) {
        heatmap->setColorScheme(static_cast<ColorScheme>(idx));
    });

    auto* lbl_sigma2  = new QLabel("Gaussian σ:");
    auto* sp_sigma2   = new QDoubleSpinBox;
    sp_sigma2->setRange(0.0, 50.0); sp_sigma2->setDecimals(1); sp_sigma2->setSingleStep(0.5);
    sp_sigma2->setValue(0.0); sp_sigma2->setSpecialValueText("off");
    QObject::connect(sp_sigma2, QOverload<double>::of(&QDoubleSpinBox::valueChanged), [=](double v) {
        heatmap->setGaussianSigma(static_cast<float>(v));
    });

    auto* chk_abs2   = new QCheckBox("Abs value");

    // A magnitude map wants a sequential colormap, a signed one a diverging
    // one: follow Abs value between RdBu (0) and Viridis (3) unless the user
    // picked something else.
    QObject::connect(chk_abs2, &QCheckBox::toggled, combo_scheme2, [combo_scheme2](bool on) {
        if (on && combo_scheme2->currentIndex() == 0)       combo_scheme2->setCurrentIndex(3);
        else if (!on && combo_scheme2->currentIndex() == 3) combo_scheme2->setCurrentIndex(0);
    });
    QObject::connect(chk_abs2, &QCheckBox::toggled, [=](bool on) {
        heatmap->setAbsValue(on);
        if (on) {
            sp_vmin->setValue(0.0);
            heatmap->setColorRange(0.0f, static_cast<float>(sp_vmax->value()));
        } else {
            double vm = sp_vmax->value();
            sp_vmin->setValue(-vm);
            heatmap->setColorRange(static_cast<float>(-vm), static_cast<float>(vm));
        }
    });

    // Two-Window / Template Match: default to Lukasz colormap + abs value for
    // template-match look
    if (result_ptr->method == XCorrMethod::TwoWindow ||
        result_ptr->method == XCorrMethod::TemplateMatch) {
        combo_scheme2->setCurrentIndex(5);  // Lukasz (black → neon green)
        chk_abs2->setChecked(true);         // abs: collapses to [0,1], snaps vmin→0
    }

    auto* lbl_gamma2 = new QLabel("Power γ:");
    auto* sp_gamma2  = new QDoubleSpinBox;
    sp_gamma2->setRange(1.0, 10.0); sp_gamma2->setDecimals(2); sp_gamma2->setSingleStep(0.1);
    sp_gamma2->setValue(1.0); sp_gamma2->setSpecialValueText("off");
    QObject::connect(sp_gamma2, QOverload<double>::of(&QDoubleSpinBox::valueChanged), [=](double v) {
        heatmap->setPowerGamma(static_cast<float>(v));
    });

    auto* chk_thresh2 = new QCheckBox("Binary threshold |v|≥");
    auto* sp_thresh2  = new QDoubleSpinBox;
    sp_thresh2->setRange(0.0, 1e9); sp_thresh2->setDecimals(4);
    sp_thresh2->setSingleStep(0.05); sp_thresh2->setValue(0.5);
    sp_thresh2->setEnabled(false);
    QObject::connect(chk_thresh2, &QCheckBox::toggled, [=](bool on) {
        sp_thresh2->setEnabled(on);
        heatmap->setBinaryThreshold(on, static_cast<float>(sp_thresh2->value()));
    });
    QObject::connect(sp_thresh2, QOverload<double>::of(&QDoubleSpinBox::valueChanged), [=](double v) {
        if (chk_thresh2->isChecked())
            heatmap->setBinaryThreshold(true, static_cast<float>(v));
    });

    QDoubleSpinBox* sp_clip_pct2 = nullptr;
    auto* btn_autoclip2 = makeAutoClipRow(heatmap, sp_vmin, sp_vmax, &sp_clip_pct2);

    QObject::connect(btn_exp_png, &QPushButton::clicked, dlg, [=]() {
        QString path = wsp->pickSaveFile(dlg, "Export heatmap as PNG",
                                                    recentDir("export"), "PNG images (*.png)");
        if (path.isEmpty()) return;
        updateRecentDir("export", path);
        if (!heatmap->exportPng(path))
            QMessageBox::critical(dlg, "Export failed", "Could not write:\n" + path);
        else
            QMessageBox::information(dlg, "Saved", "Saved: " + path);
    });

    QObject::connect(btn_exp_npy, &QPushButton::clicked, dlg, [=]() {
        QString path = wsp->pickSaveFile(dlg, "Export matrix as NumPy",
                                                    recentDir("npy"), "NumPy files (*.npy)");
        if (path.isEmpty()) return;
        updateRecentDir("npy", path);
        // Write 2-D float32 .npy
        FILE* fp = std::fopen(path.toLocal8Bit().constData(), "wb");
        if (!fp) { QMessageBox::critical(dlg, "Export failed", "Cannot create:\n" + path); return; }
        const uint8_t magic[] = {0x93,'N','U','M','P','Y',0x01,0x00};
        std::fwrite(magic, 1, 8, fp);
        int32_t rows = result_ptr->rows, cols = result_ptr->cols;
        std::string dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (" +
                           std::to_string(rows) + ", " + std::to_string(cols) + "), }";
        size_t content_len = dict.size() + 1;
        size_t header_len  = ((content_len + 10 + 63) / 64) * 64 - 10;
        dict.resize(header_len - 1, ' ');
        dict += '\n';
        uint16_t hl = static_cast<uint16_t>(header_len);
        uint8_t hl_bytes[2] = {uint8_t(hl & 0xFF), uint8_t(hl >> 8)};
        std::fwrite(hl_bytes, 1, 2, fp);
        std::fwrite(dict.c_str(), 1, dict.size(), fp);
        std::fwrite(result_ptr->matrix.data(), sizeof(float),
                    static_cast<size_t>(rows) * static_cast<size_t>(cols), fp);
        std::fclose(fp);
        QMessageBox::information(dlg, "Saved", "Saved: " + path);
    });

    // ── Show correlation traces in a PlotWidget ───────────────────────────
    QObject::connect(btn_show_traces, &QPushButton::clicked, dlg, [=]() {
        int32_t rows = result_ptr->rows;
        int32_t cols = result_ptr->cols;
        if (rows <= 0 || cols <= 0) return;

        const bool is_tm = (result_ptr->method == XCorrMethod::TemplateMatch);

        // Rows can number in the thousands (M for matrix methods, n_traces for
        // Template Match) and only kTraceColours distinct colours exist — ask which
        // slice to actually plot instead of dumping every row into one view.
        QDialog pick(dlg);
        pick.setWindowTitle("Select rows to plot");
        auto* pfl = new QFormLayout(&pick);
        auto* lbl_avail = new QLabel(is_tm
            ? QString("%1 traces available (trace %2..%3)")
                  .arg(rows).arg(tmRowTrace(*result_ptr, 0)).arg(tmRowTrace(*result_ptr, rows - 1))
            : QString("%1 rows available").arg(rows));
        pfl->addRow(lbl_avail);
        auto* sp_pick_first = new QSpinBox;
        sp_pick_first->setRange(0, rows - 1);
        sp_pick_first->setValue(0);
        auto* sp_pick_count = new QSpinBox;
        sp_pick_count->setRange(1, rows);
        sp_pick_count->setValue(std::min(rows, kTraceColours));
        sp_pick_count->setToolTip(QString("Only %1 distinct colours are used; they repeat past that many rows.")
                                       .arg(kTraceColours));
        pfl->addRow(is_tm ? "First trace row:" : "First row:", sp_pick_first);
        pfl->addRow("Count:", sp_pick_count);
        auto* pick_bb = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
        QObject::connect(pick_bb, &QDialogButtonBox::accepted, &pick, &QDialog::accept);
        QObject::connect(pick_bb, &QDialogButtonBox::rejected, &pick, &QDialog::reject);
        pfl->addRow(pick_bb);
        if (pick.exec() != QDialog::Accepted) return;

        int32_t sel_first = static_cast<int32_t>(sp_pick_first->value());
        int32_t sel_count = std::min(static_cast<int32_t>(sp_pick_count->value()), rows - sel_first);

        auto* tdlg = new QDialog(dlg);
        tdlg->setWindowTitle(is_tm
            ? QString("Match curves — %1 of %2 traces × %3 lags").arg(sel_count).arg(rows).arg(cols)
            : QString("Correlation traces — %1 of %2 rows × %3 samples").arg(sel_count).arg(rows).arg(cols));
        tdlg->setAttribute(Qt::WA_DeleteOnClose);
        auto* tvl = new QVBoxLayout(tdlg);
        auto* pw  = new PlotWidget(tdlg);
        if (is_tm)
            pw->setAxisLabels("Lag (samples)", "NCC");
        tvl->addWidget(pw);

        const float* mat = result_ptr->matrix.data();
        for (int32_t i = sel_first; i < sel_first + sel_count; i++) {
            auto trace = std::make_shared<std::vector<float>>(
                mat + static_cast<ptrdiff_t>(i) * cols,
                mat + static_cast<ptrdiff_t>(i) * cols + cols);
            pw->addTrace(std::move(trace),
                         themeTraceColor(i - sel_first),
                         is_tm ? QString("Trace %1").arg(tmRowTrace(*result_ptr, i))
                               : QString("C[%1,:]").arg(i));
        }
        pw->resetView();
        tdlg->resize(1100, 500);
        tdlg->show();
    });

    // ── Export correlation traces as TRS ─────────────────────────────────
    QObject::connect(btn_exp_corr_trs, &QPushButton::clicked, dlg, [=]() {
        int32_t rows = result_ptr->rows;
        int32_t cols = result_ptr->cols;
        if (rows <= 0 || cols <= 0) return;

        QString path = wsp->pickSaveFile(dlg, "Export correlation traces as TRS",
                                                    recentDir("trs"), "TRS files (*.trs);;All files (*)");
        if (path.isEmpty()) return;
        updateRecentDir("trs", path);

        FILE* fp = std::fopen(path.toLocal8Bit().constData(), "wb");
        if (!fp) {
            QMessageBox::critical(dlg, "Export failed", "Cannot create:\n" + path);
            return;
        }
        // Write TRS header
        auto wle32 = [&](int32_t v) {
            uint8_t b[4] = { uint8_t(v), uint8_t(v>>8), uint8_t(v>>16), uint8_t(v>>24) };
            std::fwrite(b, 1, 4, fp);
        };
        std::fputc(0x41, fp); std::fputc(4, fp); wle32(rows);  // NUMBER_TRACES
        std::fputc(0x42, fp); std::fputc(4, fp); wle32(cols);  // NUMBER_SAMPLES
        std::fputc(0x43, fp); std::fputc(1, fp); std::fputc(0x14, fp); // SAMPLE_CODING: float32
        std::fputc(0x5F, fp); std::fputc(0, fp);               // TRACE_BLOCK
        // Write trace data (each row of the matrix is one trace)
        std::fwrite(result_ptr->matrix.data(), sizeof(float),
                    static_cast<size_t>(rows) * static_cast<size_t>(cols), fp);
        std::fclose(fp);
        QMessageBox::information(dlg, "Saved", "Saved: " + path);
    });

    auto* ctrl = new QWidget(dlg);
    auto* ctrl_l = new QHBoxLayout(ctrl);
    ctrl_l->setContentsMargins(4, 2, 4, 2);
    ctrl_l->addWidget(lbl_hover, 1);
    ctrl_l->addWidget(btn_reset_view);
    ctrl_l->addWidget(btn_show_traces);
    ctrl_l->addWidget(makeMenuButton("Export", dlg, {
        {"PNG image…",                 btn_exp_png},
        {"Matrix as .npy…",            btn_exp_npy},
        {"Correlation traces as .trs…", btn_exp_corr_trs}}));
    delete lbl_vmin; delete lbl_vmax; delete lbl_scheme2; delete lbl_sigma2; delete lbl_gamma2;

    // Info bar (λ+, n_signal for MP-Cleaned)
    QWidget* info_bar = nullptr;
    if (result_ptr->method == XCorrMethod::MPCleaned) {
        info_bar = new QWidget(dlg);
        auto* il = new QHBoxLayout(info_bar);
        il->setContentsMargins(4, 0, 4, 0);
        {
            QString thr_str = QString("λ+ = <b>%1</b>").arg(result_ptr->lambda_plus, 0, 'g', 5);
            if (result_ptr->mp_threshold_scale > 1.0)
                thr_str += QString("  ×<b>%1</b> (threshold = <b>%2</b>)")
                               .arg(result_ptr->mp_threshold_scale, 0, 'f', 2)
                               .arg(result_ptr->lambda_plus * result_ptr->mp_threshold_scale, 0, 'g', 5);
            thr_str += QString("    Signal eigenvalues above threshold: <b>%1</b>")
                           .arg(result_ptr->n_signal);
            il->addWidget(new QLabel(thr_str));
        }
        auto* l = qobject_cast<QLabel*>(il->itemAt(0)->widget());
        if (l) l->setTextFormat(Qt::RichText);
        il->addStretch();
    }

    // ---- Template Match: project match peaks back onto the main trace plot ----
    // The trivial "best match" is the template matching its own source location
    // (NCC=1) — not useful. This instead finds every recurrence of the pattern
    // above a threshold and highlights each one on the main plot as an amber
    // marker, since the same operation can repeat many times in a trace.
    QWidget* peak_row = nullptr;
    if (result_ptr->method == XCorrMethod::TemplateMatch) {
        peak_row = new QWidget(dlg);
        auto* pl = new QHBoxLayout(peak_row);
        pl->setContentsMargins(4, 2, 4, 2);

        auto* sp_peak_trace = new QSpinBox;
        sp_peak_trace->setRange(0, std::max(0, result_ptr->rows - 1));
        sp_peak_trace->setValue(0);
        sp_peak_trace->setToolTip("Row (trace) in this result whose match curve is scanned for peaks.");

        auto* sp_peak_thr = new QDoubleSpinBox;
        sp_peak_thr->setRange(-1.0, 1.0);
        sp_peak_thr->setDecimals(2);
        sp_peak_thr->setSingleStep(0.05);
        sp_peak_thr->setValue(0.8);
        sp_peak_thr->setToolTip("Local maxima of NCC at or above this value are projected onto\n"
                                "the main trace plot as amber markers — finds every recurrence\n"
                                "of the pattern, not just the trivial self-match.");

        auto* chk_peak_show  = new QCheckBox("Show on main plot");
        auto* lbl_peak_count = new QLabel;
        // The plot of the file this ran on — not whichever tab is active by
        // the time the markers change — and it may be closed first.
        const QPointer<PlotWidget> marked_plot = wsp->activePlot();

        auto updatePeaks = [=]() {
            if (!marked_plot) return;
            if (!chk_peak_show->isChecked()) {
                marked_plot->clearMatchMarkers();
                lbl_peak_count->setText(QString());
                return;
            }
            int32_t ti = sp_peak_trace->value();
            if (ti < 0 || ti >= result_ptr->rows) return;
            const float* row = result_ptr->matrix.data()
                             + static_cast<size_t>(ti) * static_cast<size_t>(result_ptr->cols);
            float   thr     = static_cast<float>(sp_peak_thr->value());
            // Minimum spacing between accepted peaks, in lag columns: one
            // template length, so a single true hit isn't reported many times.
            int64_t min_sep = std::max<int64_t>(1, result_ptr->tm_template_len / result_ptr->tm_lag_stride);

            std::vector<std::pair<int64_t,int64_t>> ranges;
            int64_t lag = 0;
            while (lag < result_ptr->cols) {
                if (row[lag] >= thr) {
                    int64_t best = lag;
                    int64_t end  = std::min<int64_t>(result_ptr->cols, lag + min_sep);
                    for (int64_t j = lag + 1; j < end; j++)
                        if (row[j] > row[best]) best = j;
                    int64_t abs_start = result_ptr->tm_search_first_sample
                                       + best * result_ptr->tm_lag_stride;
                    ranges.push_back({abs_start, abs_start + result_ptr->tm_template_len});
                    lag = best + min_sep;
                } else {
                    lag++;
                }
            }
            marked_plot->setMatchMarkers(ranges);
            lbl_peak_count->setText(QString("%1 match%2 found")
                .arg(ranges.size()).arg(ranges.size() == 1 ? "" : "es"));
        };

        QObject::connect(sp_peak_trace, QOverload<int>::of(&QSpinBox::valueChanged),    dlg, [=](int)    { updatePeaks(); });
        QObject::connect(sp_peak_thr,   QOverload<double>::of(&QDoubleSpinBox::valueChanged), dlg, [=](double) { updatePeaks(); });
        QObject::connect(chk_peak_show, &QCheckBox::toggled,                            dlg, [=](bool)   { updatePeaks(); });

        // Clear this window's markers when it is closed, but only if it was
        // the one showing them — avoids stomping on another still-open result
        // window. finished, not destroyed: destroyed also fires while the
        // main window is being torn down, when no plot is safe to touch.
        QObject::connect(dlg, &QDialog::finished, dlg, [chk_peak_show, marked_plot](int) {
            if (marked_plot && chk_peak_show->isChecked()) marked_plot->clearMatchMarkers();
        });

        pl->addWidget(new QLabel("Trace:"));
        pl->addWidget(sp_peak_trace);
        pl->addSpacing(8);
        pl->addWidget(new QLabel("Threshold ≥:"));
        pl->addWidget(sp_peak_thr);
        pl->addSpacing(8);
        pl->addWidget(chk_peak_show);
        pl->addWidget(lbl_peak_count);
        pl->addStretch();
    }

    layoutHeatmapWindow(dlg, heatmap, {info_bar, peak_row, ctrl}, ctrl_l, {
        panelSection("Colour", makeHeatmapColourSection(combo_scheme2, sp_vmin, sp_vmax,
                                                        btn_autoclip2, chk_abs2, sp_sigma2,
                                                        sp_gamma2, chk_thresh2, sp_thresh2)),
        panelSection("Tone", makeHeatmapToneRow(heatmap, combo_scheme2, sp_sigma2, chk_abs2,
                                                sp_gamma2, chk_thresh2, sp_thresh2,
                                                sp_vmin, sp_vmax, sp_clip_pct2)),
        panelSection("Navigate", makeHeatmapNavRow(heatmap, result_ptr->rows,
                                                   result_ptr->cols, dlg)),
        panelSection("Annotate", makeHeatmapAnnotateRow(heatmap, result_ptr->rows,
                                                        result_ptr->cols, dlg)),
    });

    dlg->show();
    };

    // ---- Computation ----
    std::string err;

    if (is_template) {
        int64_t ns = (num_samples_req == 0) ? (h.num_samples - first_sample) : num_samples_req;
        const int n_tmpl = static_cast<int>(template_specs.size());
        for (int ti = 0; ti < n_tmpl; ti++) {
            const auto& spec = template_specs[static_cast<size_t>(ti)];
            QString prefix = n_tmpl > 1 ? QString("Template %1/%2 — ").arg(ti + 1).arg(n_tmpl) : QString();

            auto progCb = [&](int32_t done, int32_t total) -> bool {
                if (prog.wasCanceled()) return false;
                prog.setMaximum(total);
                prog.setValue(done);
                prog.setLabelText(
                    total > 0 ? prefix + QString("Processing trace %1 / %2…").arg(done).arg(total)
                              : prefix + QString("Processing…"));
                QApplication::processEvents();
                return true;
            };

            XCorrResult result;
            bool ok = computeTemplateMatch(
                dlg_file.get(), spec.trace, spec.first, spec.len,
                first_trace, num_traces,
                first_sample, ns,
                stride, xc_pipeline, use_shifts, result, progCb, err);
            prog.setValue(prog.maximum());

            if (!ok) {
                if (!err.empty())
                    QMessageBox::critical(win, "Cross-Correlation failed",
                                          QString::fromStdString(err));
                return;  // cancelled / error — abort remaining templates too
            }

            QString extra = n_tmpl > 1
                ? QString("[template %1/%2: trace %3, %4:%5]")
                      .arg(ti + 1).arg(n_tmpl).arg(spec.trace).arg(spec.first).arg(spec.first + spec.len)
                : QString();
            showResultWindow(std::move(result), extra);
        }
    } else {
        auto progCb = [&](int32_t done, int32_t total) -> bool {
            if (prog.wasCanceled()) return false;
            prog.setMaximum(total);
            prog.setValue(done);
            prog.setLabelText(
                total > 0 ? QString("Processing trace %1 / %2…").arg(done).arg(total)
                          : QString("Processing…"));
            QApplication::processEvents();
            return true;
        };

        XCorrResult result;
        bool ok;
        if (is_twowin) {
            // sp_r_first/sp_r_count are pipeline-processed; convert to raw.
            const auto& pl = xc_pipeline;
            int64_t proc_ref_first = static_cast<int64_t>(sp_r_first->value());
            int64_t proc_ref_end    = proc_ref_first + static_cast<int64_t>(sp_r_count->value());
            int64_t ref_first = rawStartForProcessedIndex(pl, proc_ref_first, h.num_samples);
            int64_t ref_end    = rawCountForProcessedCount(pl, proc_ref_end,   h.num_samples);
            int64_t ref_count = std::max<int64_t>(1, ref_end - ref_first);
            int64_t ns = (num_samples_req == 0) ? (h.num_samples - first_sample) : num_samples_req;
            ok = computeTwoWindowCorr(
                dlg_file.get(), first_trace, num_traces,
                ref_first, ref_count,
                first_sample, ns,
                stride, xc_pipeline, use_shifts, result, progCb, err);
        } else {
            ok = computeXCorr(
                dlg_file.get(),
                first_trace, num_traces,
                first_sample, num_samples_req,
                stride, method, xc_pipeline, use_shifts, result, progCb, err,
                mp_scale);
        }
        prog.setValue(prog.maximum());

        if (!ok) {
            if (!err.empty())
                QMessageBox::critical(win, "Cross-Correlation failed",
                                      QString::fromStdString(err));
            return;  // cancelled
        }
        showResultWindow(std::move(result), QString());
    }
    }, Qt::QueuedConnection);

    cfg->show();
}

const RegisterAnalysis reg([] {
    AnalysisInfo a;
    a.id        = "xcorr";
    a.menu_text = "&Cross-Correlation…";
    a.order     = 190;
    a.run       = runXCorr;
    return a;
}());

}  // namespace
