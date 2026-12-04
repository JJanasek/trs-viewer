// Process › Patterns: the editor of a tab's patterns (named sample ranges that
// are aligned on their own): the table, drawing a pattern on the plot,
// aligning as a background job, saving and loading the shifts. The
// computation is in the core (inc/pattern_align.h). The patterns belong to
// the tab: the editor changes them in place through the workspace.

#include "analysis_registry.h"
#include "gui_common.h"
#include "heatmap_window.h"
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
#include <QTimer>

#include <algorithm>
#include <cmath>
#include <numeric>

namespace {

void runPatternEditor(Workspace& ws) {
    // One editor at a time.
    static QPointer<QDialog> open_editor;
    if (open_editor) { open_editor->raise(); open_editor->activateWindow(); return; }
    Workspace* const wsp = &ws;      // by value into the dialog's lambdas
    QWidget* const win = ws.window();
    const TraceSource src = ws.activeTraces();
    if (!src.file) {
        QMessageBox::information(win, "Patterns", "Open a trace file first.");
        return;
    }

    // The editor stays bound to the file it was opened on, even if another
    // tab becomes active meanwhile.
    std::weak_ptr<TrsFile> bound = src.file;
    // >= 0 while a tab still shows that file (the value itself means nothing
    // more): the lambdas below ask before every use, then reach the tab
    // through tabPatterns() / tab() / plot().
    auto dsIndex = [wsp, bound]() -> int {
        auto f = bound.lock();
        return f && wsp->patternsOf(f) ? 0 : -1;
    };
    auto tabPatterns = [wsp, bound]() -> std::vector<Pattern>& { return *wsp->patternsOf(bound.lock()); };
    auto tab  = [wsp, bound]() { return wsp->tracesOf(bound.lock()); };
    auto plot = [wsp, bound]() { return wsp->plotOf(bound.lock()); };
    const TrsHeader& h = src.file->header();
    const int32_t n_total = h.num_traces;

    auto* dlg = new QDialog(win);
    dlg->setAttribute(Qt::WA_DeleteOnClose);
    dlg->setWindowTitle("Patterns — " + src.name);
    dlg->resize(760, 560);
    open_editor = dlg;
    // An alignment job can finish after this editor was closed (and another
    // opened): its completion only rebuilds the editor it was started from.
    const QPointer<QDialog> this_editor = dlg;
    auto* vl = new QVBoxLayout(dlg);

    auto* hint = new QLabel(
        "Mark the regions you want to analyse — add a Window Resample stage first if the "
        "structure is hard to see. Each pattern is aligned on its own and only its shifts are "
        "kept; the t-test can then use them on the raw traces.");
    hint->setWordWrap(true);
    vl->addWidget(hint);

    // Positions can be shown in the units of the (resampled) signal on the
    // plot — easier to relate to what you see — or in raw samples; edits are
    // converted back to exact raw positions either way.
    auto* cmb_units = new QComboBox;
    cmb_units->addItems({"Pipeline samples (as on the plot)", "Raw samples"});
    cmb_units->setToolTip("Units for Start, End, Length and Search. Pipeline samples are the "
                          "positions of the resampled signal you align on; patterns are always "
                          "stored and applied in raw samples.");
    {
        auto* row = new QHBoxLayout;
        row->addWidget(new QLabel("Positions in:"));
        row->addWidget(cmb_units);
        row->addStretch();
        vl->addLayout(row);
    }

    enum Col { CName, CStart, CEnd, CLen, CSearch, CMethod, CMinCorr, CResult, NCols };
    auto* tbl = new QTableWidget(0, NCols);
    tbl->setHorizontalHeaderLabels({"Name", "Start", "End", "Length", "Search ±", "Method",
                                    "Min corr.", "Result"});
    tbl->horizontalHeader()->setSectionResizeMode(CResult, QHeaderView::Stretch);
    tbl->setColumnWidth(CName, 110);
    for (int c : {CStart, CEnd, CLen, CSearch}) tbl->setColumnWidth(c, 80);
    tbl->setColumnWidth(CMethod, 150);
    tbl->setColumnWidth(CMinCorr, 90);
    tbl->verticalHeader()->setVisible(false);
    tbl->setSelectionBehavior(QAbstractItemView::SelectRows);
    tbl->setSelectionMode(QAbstractItemView::ExtendedSelection);
    tbl->setToolTip("Start, End, Length and Search are in raw samples; editing Length moves End. "
                    "Select rows (Ctrl/Shift-click) to align only those.");
    tbl->horizontalHeaderItem(CMinCorr)->setToolTip(
        "Cross-correlation only: traces whose best correlation with the template is below "
        "this are excluded from the pattern. off = keep every trace.");
    vl->addWidget(tbl, 1);

    auto* btn_draw   = new QPushButton("Draw on Plot");
    auto* btn_redraw = new QPushButton("Redraw Selected");
    btn_redraw->setToolTip("Your next drag on the plot replaces the selected pattern's region "
                           "(name and settings stay); then Align Selected again");
    btn_draw->setCheckable(true);
    btn_draw->setToolTip("Drag across the plot to add a pattern; stays on until you click again");
    auto* btn_view   = new QPushButton("Add Current View");
    auto* btn_repeat = new QPushButton("Repeat…");
    btn_repeat->setToolTip("Copy the selected pattern N times at a fixed period (e.g. cipher rounds)");
    auto* btn_remove = new QPushButton("Remove");
    auto* btn_clear  = new QPushButton("Clear All");
    vl->addWidget(widgetRow({btn_draw, btn_redraw, btn_view, btn_repeat, btn_remove, btn_clear}));

    auto* grp = new QGroupBox("Alignment");
    auto* fl  = new QFormLayout(grp);
    // Start from the traces loaded in the view (like Align Traces): first =
    // the view's first trace, count = the rest of the file, template = that
    // same first trace. The template is an absolute trace index, as in Align
    // Traces.
    const int32_t loaded_first = std::clamp(src.loaded_first_trace, 0, std::max(0, n_total - 1));
    auto* sp_first = new QSpinBox; sp_first->setRange(0, std::max(0, n_total - 1));
    sp_first->setValue(loaded_first);
    auto* sp_count = new QSpinBox; sp_count->setRange(2, std::max(2, n_total));
    sp_count->setValue(std::max(2, n_total - loaded_first));
    auto* sp_ref   = new QSpinBox; sp_ref->setRange(0, std::max(0, n_total - 1));
    sp_ref->setValue(loaded_first);
    sp_ref->setToolTip("Absolute index of the template trace; must lie within the traces above");
    // Keep the template inside [first, first + count).
    auto clampRef = [=]() {
        const int lo = sp_first->value();
        const int hi = std::min(n_total - 1, lo + sp_count->value() - 1);
        if (sp_ref->value() < lo) sp_ref->setValue(lo);
        if (sp_ref->value() > hi) sp_ref->setValue(hi);
    };
    QObject::connect(sp_first, QOverload<int>::of(&QSpinBox::valueChanged), dlg, clampRef);
    QObject::connect(sp_count, QOverload<int>::of(&QSpinBox::valueChanged), dlg, clampRef);
    QObject::connect(sp_ref,   &QSpinBox::editingFinished, dlg, clampRef);
    auto* sp_refn  = new QSpinBox; sp_refn->setRange(1, 1000); sp_refn->setValue(1);
    sp_refn->setToolTip("Average this many traces into the template (only helps if they are "
                        "already roughly aligned)");
    auto* chk_refine = new QCheckBox("Refine to the exact raw sample");
    chk_refine->setChecked(true);
    chk_refine->setToolTip("After aligning on the resampled signal, re-match at full resolution "
                           "within one resampling step");
    auto* chk_strip = new QCheckBox("Remove the pipeline stages once every pattern is aligned");
    chk_strip->setChecked(true);
    chk_strip->setToolTip("The resampling and filters only help you see and align the patterns; "
                          "the t-test should normally run on the raw traces. They stay while some "
                          "patterns are still unaligned, so you can align them one at a time.");
    fl->addRow("Traces:", widgetRow({new QLabel("first"), sp_first, new QLabel("count"), sp_count}));
    fl->addRow("Template:", widgetRow({new QLabel("trace"), sp_ref, new QLabel("average"), sp_refn}));
    fl->addRow(chk_refine);
    fl->addRow(chk_strip);
    vl->addWidget(grp);

    auto* lbl_on = new QLabel;
    lbl_on->setWordWrap(true);
    lbl_on->setTextFormat(Qt::RichText);
    vl->addWidget(lbl_on);
    auto* lbl_status = new QLabel;
    lbl_status->setWordWrap(true);
    vl->addWidget(lbl_status);

    auto* btn_load  = new QPushButton("Load Shifts…");
    auto* btn_save  = new QPushButton("Save Shifts…");
    auto* btn_close = new QPushButton("Close");
    auto* btn_align_sel = new QPushButton("Align Selected");
    btn_align_sel->setToolTip("Align only the selected patterns (Ctrl/Shift-click rows)");
    auto* btn_align = new QPushButton("Align All");
    btn_align->setProperty("primary", true);
    auto* bottom = new QHBoxLayout;
    bottom->addWidget(btn_load);
    bottom->addWidget(btn_save);
    bottom->addStretch();
    bottom->addWidget(btn_close);
    bottom->addWidget(btn_align_sel);
    bottom->addWidget(btn_align);
    vl->addLayout(bottom);

    // Which pipeline alignment uses: the view's own if it has one (and that
    // becomes the remembered one), otherwise the one the patterns were last
    // aligned on — so clearing the view's pipeline afterwards doesn't send
    // later re-alignments to the full-resolution raw traces.
    auto alignmentPipeline = [tab]() {
        const TraceSource t = tab();
        return t.stages.empty() ? t.pattern_stages : t.stages;
    };
    // Raw <-> displayed units (see cmb_units).
    struct Units { bool pipe = false; std::vector<std::shared_ptr<ITransform>> pl; int64_t step = 1; };
    auto currentUnits = [=]() {
        Units u;
        const int i = dsIndex();
        if (i < 0) return u;
        u.pl = alignmentPipeline();
        u.step = std::max<int64_t>(1, rawStartForProcessedIndex(u.pl, 1, h.num_samples));
        u.pipe = cmb_units->currentIndex() == 0 && u.step > 1;
        return u;
    };
    auto toDisplay = [=](const Units& u, int64_t raw) {
        return u.pipe ? processedCountForRaw(u.pl, raw) : raw;
    };
    // ---- model <-> table ----
    auto refreshing = std::make_shared<bool>(false);
    // Cell widgets inside the table re-render the table, which is built by
    // rebuild itself; a weak handle avoids a reference cycle.
    auto rebuild_holder = std::make_shared<std::function<void()>>();
    std::weak_ptr<std::function<void()>> rebuild_ref = rebuild_holder;
    auto rebuild = [=]() {
        const int idx = dsIndex();
        *refreshing = true;
        tbl->setRowCount(0);
        if (idx >= 0) {
            const auto& pats = tabPatterns();
            tbl->setRowCount(static_cast<int>(pats.size()));
            for (int r = 0; r < static_cast<int>(pats.size()); r++) {
                const auto& p = pats[static_cast<size_t>(r)];
                auto* it_name = new QTableWidgetItem(QString::fromStdString(p.def.name));
                it_name->setForeground(themeTraceColor(r));
                tbl->setItem(r, CName,   it_name);
                const Units un = currentUnits();
                const int64_t ds_ = toDisplay(un, p.def.raw_start), de_ = toDisplay(un, p.def.raw_end);
                tbl->setItem(r, CStart,  new QTableWidgetItem(QString::number(ds_)));
                tbl->setItem(r, CEnd,    new QTableWidgetItem(QString::number(de_)));
                tbl->setItem(r, CLen,    new QTableWidgetItem(QString::number(de_ - ds_)));
                for (int c : {CStart, CEnd, CLen})
                    tbl->item(r, c)->setToolTip(QString("raw samples: %1 – %2 (length %3)")
                        .arg(p.def.raw_start).arg(p.def.raw_end).arg(p.def.raw_end - p.def.raw_start));
                auto* it_search = new QTableWidgetItem(QString::number(
                    un.pipe ? static_cast<int64_t>(std::llround(static_cast<double>(p.def.search_half) / un.step))
                            : static_cast<int64_t>(p.def.search_half)));
                {
                    // In units of the signal alignment runs on: a window of a
                    // couple of resampled samples can't catch real jitter.
                    const auto& pl = alignmentPipeline();
                    const int64_t L = std::max<int64_t>(1, p.def.raw_end - p.def.raw_start);
                    const int64_t pl_len = processedCountForRaw(pl, L);
                    const double step = pl_len > 0 ? static_cast<double>(L) / pl_len : 1.0;
                    const double in_steps = p.def.search_half / step;
                    if (step > 1.5) {
                        it_search->setToolTip(QString("±%1 raw samples = ±%2 samples of the resampled "
                                                      "signal it is aligned on").arg(p.def.search_half)
                                                  .arg(in_steps, 0, 'f', 1));
                        if (in_steps < 3.0) {
                            it_search->setForeground(currentTheme().warn);
                            it_search->setToolTip(it_search->toolTip() + QString(" — too narrow to "
                                                  "catch real misalignment; widen it, e.g. to 50 pipeline "
                                                  "samples (%1 raw).").arg(static_cast<int64_t>(step * 50)));
                        }
                    }
                }
                tbl->setItem(r, CSearch, it_search);
                auto* sp_mc = new QDoubleSpinBox;
                sp_mc->setRange(0.0, 1.0);
                sp_mc->setSingleStep(0.05);
                sp_mc->setDecimals(2);
                sp_mc->setSpecialValueText("off");
                sp_mc->setValue(p.def.min_corr > 0.0f ? p.def.min_corr : 0.0);
                sp_mc->setEnabled(p.def.method == PatternDef::Method::XCorr);
                sp_mc->setToolTip(tbl->horizontalHeaderItem(CMinCorr)->toolTip());
                QObject::connect(sp_mc, QOverload<double>::of(&QDoubleSpinBox::valueChanged), dlg, [=](double v) {
                    const int i = dsIndex();
                    if (i < 0 || r >= static_cast<int>(tabPatterns().size())) return;
                    auto& pat = tabPatterns()[static_cast<size_t>(r)];
                    pat.def.min_corr = v > 0.0 ? static_cast<float>(v) : -2.0f;
                    if (pat.res.aligned) {   // excluded traces lost their shift — realign
                        pat.res = PatternResult{};
                        if (auto f = rebuild_ref.lock()) QTimer::singleShot(0, dlg, *f);
                    }
                });
                tbl->setCellWidget(r, CMinCorr, sp_mc);
                QString res = "not aligned";
                QColor res_col;
                if (p.res.aligned) {
                    const int64_t total = static_cast<int64_t>(p.res.shifts.size());
                    const int64_t kept  = total - p.res.discarded;
                    const int pct = total > 0 ? static_cast<int>(std::lround(100.0 * kept / total)) : 0;
                    res = QString("kept %1 / %2 (%3%)").arg(kept).arg(total).arg(pct);
                    if (!std::isnan(p.res.median_score))
                        res += QString(" · median r %1").arg(p.res.median_score, 0, 'f', 2);
                    if (p.res.at_limit > 0)
                        res += QString(" · %1 at search limit").arg(p.res.at_limit);
                    // Few traces kept usually means the region or template is off:
                    // redraw it and align it again.
                    if (pct < 25)      res_col = currentTheme().danger;
                    else if (pct < 50 || p.res.at_limit > total / 10) res_col = currentTheme().warn;
                }
                auto* it_res = new QTableWidgetItem(res);
                if (res_col.isValid()) {
                    it_res->setForeground(res_col);
                    it_res->setToolTip("Few traces matched well, or many matched only at the edge of "
                                       "the search window (their real position is probably outside "
                                       "it). Try a wider Search ±, Redraw Selected around clearer "
                                       "structure, or a lower Min corr.");
                }
                it_res->setFlags(it_res->flags() & ~Qt::ItemIsEditable);
                tbl->setItem(r, CResult, it_res);
                auto* cmb = new QComboBox;
                cmb->addItems({"Cross-correlation", "Peak"});
                cmb->setCurrentIndex(static_cast<int>(p.def.method));
                QObject::connect(cmb, QOverload<int>::of(&QComboBox::currentIndexChanged), dlg, [=](int m) {
                    const int i = dsIndex();
                    if (i < 0 || r >= static_cast<int>(tabPatterns().size())) return;
                    auto& pat = tabPatterns()[static_cast<size_t>(r)];
                    pat.def.method = static_cast<PatternDef::Method>(m);
                    pat.res = PatternResult{};
                    if (QWidget* w = tbl->cellWidget(r, CMinCorr))
                        w->setEnabled(m == static_cast<int>(PatternDef::Method::XCorr));
                    wsp->patternsChanged(bound.lock());
                    if (auto f = rebuild_ref.lock()) QTimer::singleShot(0, dlg, *f);
                });
                tbl->setCellWidget(r, CMethod, cmb);
            }
            wsp->patternsChanged(bound.lock());
        }
        *refreshing = false;
        int aligned = 0, n = tbl->rowCount();
        if (idx >= 0) for (const auto& p : tabPatterns()) aligned += p.res.aligned;
        if (idx >= 0) {
            const auto pl = alignmentPipeline();
            const bool view_has_pipeline = !tab().stages.empty();
            if (pl.empty())
                lbl_on->setText("<b>Aligning on:</b> the raw traces. For long patterns add a "
                                "<i>Window Resample</i> stage first — it is much faster, and the "
                                "shifts are still refined to the exact sample.");
            else if (!view_has_pipeline)
                lbl_on->setText(QString("<b>Aligning on:</b> %1 <i>(the pipeline the patterns "
                                        "were aligned on; the view itself shows raw traces)</i>")
                                    .arg(describePipeline(pl).toHtmlEscaped()));
            else
                lbl_on->setText(QString("<b>Aligning on:</b> %1").arg(describePipeline(pl).toHtmlEscaped()));
        }
        lbl_status->setText(idx < 0 ? "The file this editor was opened on is closed."
                                    : QString("%1 pattern%2, %3 aligned.").arg(n).arg(n == 1 ? "" : "s").arg(aligned));
        btn_align->setEnabled(idx >= 0 && n > 0);
        btn_align_sel->setEnabled(idx >= 0 && !tbl->selectionModel()->selectedRows().isEmpty());
        btn_save->setEnabled(idx >= 0 && aligned > 0);
        wsp->refreshStateIndicators();
    };
    *rebuild_holder = rebuild;
    {
        const int i = dsIndex();
        bool view_decimates = false, align_decimates = false;
        if (i >= 0) {
            view_decimates  = rawStartForProcessedIndex(tab().stages, 1, h.num_samples) > 1;
            align_decimates = rawStartForProcessedIndex(alignmentPipeline(), 1, h.num_samples) > 1;
        }
        cmb_units->setCurrentIndex(view_decimates ? 0 : 1);
        cmb_units->setEnabled(align_decimates);
        QObject::connect(cmb_units, QOverload<int>::of(&QComboBox::currentIndexChanged), dlg, [=](int) { rebuild(); });
    }
    // Keep the holder alive exactly as long as the dialog (the cell widgets
    // only hold a weak reference to it).
    QObject::connect(dlg, &QObject::destroyed, dlg, [rebuild_holder]() {});
    QObject::connect(tbl, &QTableWidget::itemChanged, dlg, [=](QTableWidgetItem* it) {
        if (*refreshing) return;
        const int i = dsIndex();
        if (i < 0) return;
        auto& pats = tabPatterns();
        const int r = it->row();
        if (r < 0 || r >= static_cast<int>(pats.size())) return;
        auto& d = pats[static_cast<size_t>(r)].def;
        bool ok = true;
        // Typed values are in the displayed units; store raw positions.
        const Units un = currentUnits();
        auto rawStart = [&](qlonglong v) { return un.pipe ? rawStartForProcessedIndex(un.pl, v, h.num_samples) : static_cast<int64_t>(v); };
        auto rawEnd   = [&](qlonglong v) { return un.pipe ? rawCountForProcessedCount(un.pl, v, h.num_samples) : static_cast<int64_t>(v); };
        switch (it->column()) {
        case CName:   d.name = it->text().toStdString(); break;
        case CStart:  { const qlonglong v = it->text().toLongLong(&ok); if (ok) d.raw_start = std::clamp<int64_t>(rawStart(v), 0, h.num_samples); } break;
        case CEnd:    { const qlonglong v = it->text().toLongLong(&ok); if (ok) d.raw_end = std::clamp<int64_t>(rawEnd(v), 0, h.num_samples); } break;
        case CLen:    { const qlonglong v = it->text().toLongLong(&ok);
                        if (ok && v >= 1) {
                            const int64_t end = un.pipe ? rawEnd(toDisplay(un, d.raw_start) + v) : d.raw_start + v;
                            if (end - d.raw_start >= 4) d.raw_end = std::clamp<int64_t>(end, 0, h.num_samples);
                        } } break;
        case CSearch: { const qlonglong v = it->text().toLongLong(&ok);
                        if (ok) d.search_half = static_cast<int32_t>(std::clamp<int64_t>(
                            un.pipe ? v * un.step : v, 1, h.num_samples)); } break;
        default: return;
        }
        if (d.raw_end < d.raw_start) std::swap(d.raw_start, d.raw_end);
        if (it->column() != CName) pats[static_cast<size_t>(r)].res = PatternResult{};
        QTimer::singleShot(0, dlg, rebuild);   // re-render (also reverts unparsable input)
    });

    auto addPattern = [=](int64_t a, int64_t b) {
        const int i = dsIndex();
        if (i < 0 || b - a < 4) return;
        auto& pats = tabPatterns();
        Pattern p;
        p.def.name = "P" + std::to_string(pats.size() + 1);
        p.def.raw_start = std::min(a, b);
        p.def.raw_end   = std::max(a, b);
        // ±¼ of the pattern: wide enough for the jitter a resampled view
        // shows (no fixed cap — at a 2000× resample even 100k raw samples
        // are only 50 steps of the signal being aligned).
        p.def.search_half = static_cast<int32_t>(std::clamp<int64_t>((p.def.raw_end - p.def.raw_start) / 4,
                                                                     8, std::max<int64_t>(8, h.num_samples / 2)));
        p.def.min_corr    = 0.7f;   // keep only traces that clearly match the template
        pats.push_back(std::move(p));
        rebuild();
    };

    // ---- drawing on the plot ----
    auto draw_conn = std::make_shared<QMetaObject::Connection>();
    auto redraw_row = std::make_shared<int>(-1);   // >= 0: the next drag replaces this pattern
    auto stopDrawing = [=]() {
        QObject::disconnect(*draw_conn);
        const int i = dsIndex();
        if (i >= 0 && plot()) {
            plot()->setCropAutoConfirm(false);
            if (plot()->mode() == InteractionMode::CropSelect)
                plot()->setMode(InteractionMode::Pan);
        }
        wsp->resetPlotMode();
    };
    QObject::connect(btn_draw, &QPushButton::toggled, dlg, [=](bool on) {
        const int i = dsIndex();
        if (!on || i < 0) { stopDrawing(); return; }
        wsp->activateTraceTab(bound.lock());
        PlotWidget* pw = plot();
        wsp->clearPlotMode();
        pw->setCropAutoConfirm(true);
        pw->setMode(InteractionMode::CropSelect);
        // React only to a newly drawn range; removing it again (below) or the
        // user's own Range Editor ranges must not turn into patterns.
        auto known = std::make_shared<size_t>(pw->cropRanges().size());
        *draw_conn = QObject::connect(pw, &PlotWidget::cropRangesChanged, dlg, [=]() {
            const auto& cr = pw->cropRanges();
            if (cr.size() <= *known) { *known = cr.size(); return; }
            const auto [a, b] = cr.back();
            *known = cr.size() - 1;
            pw->removeCropRangeAt(static_cast<int>(cr.size()) - 1);
            const int row = *redraw_row;
            const int di  = dsIndex();
            if (row >= 0 && di >= 0
                && row < static_cast<int>(tabPatterns().size())
                && std::abs(b - a) >= 4) {
                auto& pat = tabPatterns()[static_cast<size_t>(row)];
                pat.def.raw_start = std::min(a, b);
                pat.def.raw_end   = std::max(a, b);
                pat.res = PatternResult{};
                *redraw_row = -1;
                btn_draw->setChecked(false);   // one redraw per click
                if (auto f = rebuild_ref.lock()) (*f)();
                tbl->selectRow(row);
                return;
            }
            addPattern(a, b);
        });
    });
    wsp->onPlotModeChosen(btn_draw, [btn_draw]() { btn_draw->setChecked(false); });
    QObject::connect(btn_draw, &QPushButton::toggled, dlg, [=](bool on) { if (!on) *redraw_row = -1; });
    QObject::connect(btn_redraw, &QPushButton::clicked, dlg, [=]() {
        const auto sel = tbl->selectionModel()->selectedRows();
        if (sel.size() != 1) {
            QMessageBox::information(dlg, "Redraw", "Select one pattern to redraw.");
            return;
        }
        btn_draw->setChecked(false);
        *redraw_row = sel.front().row();
        btn_draw->setChecked(true);   // reuses the drawing mode; the handler sees redraw_row
    });
    QObject::connect(btn_view, &QPushButton::clicked, dlg, [=]() {
        const int i = dsIndex();
        if (i < 0) return;
        PlotWidget* pw = plot();
        addPattern(pw->viewStart(), pw->viewEnd());
    });
    QObject::connect(btn_remove, &QPushButton::clicked, dlg, [=]() {
        const int i = dsIndex();
        const int r = tbl->currentRow();
        if (i < 0 || r < 0) return;
        auto& pats = tabPatterns();
        if (r < static_cast<int>(pats.size())) pats.erase(pats.begin() + r);
        rebuild();
    });
    QObject::connect(btn_clear, &QPushButton::clicked, dlg, [=]() {
        const int i = dsIndex();
        if (i < 0 || tabPatterns().empty()) return;
        if (QMessageBox::question(dlg, "Patterns", "Remove all patterns and their shifts?")
                != QMessageBox::Yes) return;
        tabPatterns().clear();
        rebuild();
    });
    QObject::connect(btn_repeat, &QPushButton::clicked, dlg, [=]() {
        const int i = dsIndex();
        const int r = tbl->currentRow();
        if (i < 0 || r < 0) { QMessageBox::information(dlg, "Repeat", "Select a pattern first."); return; }
        const PatternDef base = tabPatterns()[static_cast<size_t>(r)].def;
        QDialog d(dlg);
        d.setWindowTitle("Repeat pattern");
        auto* f = new QFormLayout(&d);
        auto* sp_n = new QSpinBox; sp_n->setRange(1, 1000); sp_n->setValue(9);
        auto* sp_p = new QSpinBox; sp_p->setRange(1, std::max<int>(1, static_cast<int>(h.num_samples)));
        sp_p->setValue(static_cast<int>(std::max<int64_t>(1, base.raw_end - base.raw_start)));
        f->addRow("Copies to add:", sp_n);
        f->addRow("Period (raw samples):", sp_p);
        auto* bb = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
        bb->button(QDialogButtonBox::Ok)->setText("Add");
        f->addRow(bb);
        QObject::connect(bb, &QDialogButtonBox::accepted, &d, &QDialog::accept);
        QObject::connect(bb, &QDialogButtonBox::rejected, &d, &QDialog::reject);
        if (d.exec() != QDialog::Accepted) return;
        auto& pats = tabPatterns();
        for (int k = 1; k <= sp_n->value(); k++) {
            Pattern p;
            p.def = base;
            p.def.raw_start = base.raw_start + static_cast<int64_t>(k) * sp_p->value();
            p.def.raw_end   = base.raw_end   + static_cast<int64_t>(k) * sp_p->value();
            if (p.def.raw_end > h.num_samples) break;
            p.def.name = base.name + " #" + std::to_string(k + 1);
            pats.push_back(std::move(p));
        }
        rebuild();
    });

    // ---- shifts files ----
    QObject::connect(btn_save, &QPushButton::clicked, dlg, [=]() {
        const int i = dsIndex();
        if (i < 0) return;
        const QString path = wsp->pickSaveFile(dlg, "Save pattern shifts",
            recentDir("chain"), "Shift tables (*.csv);;All files (*)");
        if (path.isEmpty()) return;
        updateRecentDir("chain", path);
        std::string err;
        if (!savePatternShifts(path.toStdString(), tabPatterns(), err))
            QMessageBox::critical(dlg, "Save failed", QString::fromStdString(err));
    });
    QObject::connect(btn_load, &QPushButton::clicked, dlg, [=]() {
        const int i = dsIndex();
        if (i < 0) return;
        const QString path = wsp->pickOpenFile(dlg, "Load pattern shifts",
            recentDir("chain"), "Shift tables (*.csv *.txt);;All files (*)");
        if (path.isEmpty()) return;
        updateRecentDir("chain", path);
        std::vector<Pattern> pats;
        std::string err;
        if (!loadPatternShifts(path.toStdString(), h.num_samples, pats, err)) {
            QMessageBox::critical(dlg, "Load failed", QString::fromStdString(err));
            return;
        }
        wsp->activateTraceTab(bound.lock());
        wsp->saveUndoPoint();
        tabPatterns() = std::move(pats);
        rebuild();
    });

    // ---- align all ----
    auto alignRows = [=](std::vector<int> rows) {
        const int i = dsIndex();
        if (i < 0 || rows.empty()) return;
        btn_draw->setChecked(false);
        const TraceSource ds = tab();
        std::vector<PatternDef> defs;
        for (int row : rows) {
            const auto& p = tabPatterns()[static_cast<size_t>(row)];
            PatternDef d = p.def;
            d.refine_raw = chk_refine->isChecked();
            // Absolute template index -> offset within the aligned traces.
            d.ref_offset = std::clamp(sp_ref->value() - sp_first->value(), 0,
                                      std::max(0, std::min(sp_count->value(), n_total - sp_first->value()) - 1));
            d.ref_count  = sp_refn->value();
            defs.push_back(d);
        }
        std::shared_ptr<TrsFile> file = ds.file;
        std::vector<std::shared_ptr<ITransform>> pipeline;
        for (const auto& t : alignmentPipeline()) pipeline.push_back(t->clone());
        const int32_t first = sp_first->value();
        const int32_t count = std::min(sp_count->value(), n_total - first);
        const bool strip = chk_strip->isChecked();
        auto results = std::make_shared<std::vector<PatternResult>>(defs.size());
        auto err = std::make_shared<std::string>();
        btn_align->setEnabled(false);
        btn_align_sel->setEnabled(false);
        lbl_status->setText("Aligning…");

        wsp->submitJob(QString("Align %1 pattern%2 — %3").arg(defs.size())
                          .arg(defs.size() == 1 ? "" : "s").arg(ds.name),
            [=](JobContext& ctx) {
                const int64_t per = 1000;
                for (size_t k = 0; k < defs.size(); k++) {
                    auto prog = [&](int done, int total) {
                        ctx.setProgress(static_cast<int64_t>(k) * per + (total > 0 ? per * done / total : 0),
                                        per * static_cast<int64_t>(defs.size()));
                        return !ctx.cancelled();
                    };
                    if (!alignPattern(file.get(), pipeline, first, count, defs[k],
                                      (*results)[k], prog, *err)) {
                        *err = "\"" + defs[k].name + "\": " + *err;
                        return false;
                    }
                }
                return true;
            },
            [=](bool ok) {
                const int j = dsIndex();
                if (j < 0) return;
                if (!ok) {
                    if (*err != "Cancelled." && err->find("Cancelled.") == std::string::npos)
                        QMessageBox::critical(win, "Pattern alignment failed", QString::fromStdString(*err));
                    if (this_editor) rebuild();
                    return;
                }
                wsp->activateTraceTab(bound.lock());
                wsp->saveUndoPoint();   // undoable, including the pipeline change below
                const std::shared_ptr<TrsFile> f = bound.lock();
                // Remember what these patterns were aligned on.
                wsp->setPatternPipeline(f, pipeline);
                std::vector<Pattern>& stored = tabPatterns();
                for (size_t k = 0; k < rows.size(); k++) {
                    const size_t row = static_cast<size_t>(rows[k]);
                    // Skip if the pattern was removed or moved meanwhile.
                    if (row >= stored.size() || stored[row].def.raw_start != defs[k].raw_start
                        || stored[row].def.raw_end != defs[k].raw_end) continue;
                    stored[row].def = defs[k];      // keep the template/refine settings used
                    stored[row].res = (*results)[k];
                }
                const bool all_aligned = std::all_of(stored.begin(), stored.end(),
                    [](const Pattern& p) { return p.res.aligned; });
                if (strip && all_aligned) wsp->clearPipeline();
                wsp->patternsChanged(f);
                wsp->refreshStateIndicators();
                if (this_editor) rebuild();
            });
    };
    QObject::connect(btn_align, &QPushButton::clicked, dlg, [=]() {
        const int i = dsIndex();
        if (i < 0) return;
        std::vector<int> rows(tabPatterns().size());
        std::iota(rows.begin(), rows.end(), 0);
        alignRows(rows);
    });
    QObject::connect(btn_align_sel, &QPushButton::clicked, dlg, [=]() {
        std::vector<int> rows;
        for (const QModelIndex& m : tbl->selectionModel()->selectedRows()) rows.push_back(m.row());
        std::sort(rows.begin(), rows.end());
        alignRows(rows);
    });
    QObject::connect(tbl->selectionModel(), &QItemSelectionModel::selectionChanged, dlg, [=]() {
        btn_align_sel->setEnabled(dsIndex() >= 0 && !tbl->selectionModel()->selectedRows().isEmpty());
    });

    QObject::connect(btn_close, &QPushButton::clicked, dlg, &QDialog::close);
    // On close, not on destroyed: the dialog is also destroyed as a child
    // while MainWindow is being torn down, when datasets_ is already gone.
    QObject::connect(dlg, &QDialog::finished, dlg, [stopDrawing]() { stopDrawing(); });
    rebuild();
    dlg->show();
}

const RegisterAnalysis reg([] {
    AnalysisInfo a;
    a.id     = "patterns";
    a.listed = false;          // the main window has it in its Process menu
    a.run    = runPatternEditor;
    return a;
}());

}  // namespace
