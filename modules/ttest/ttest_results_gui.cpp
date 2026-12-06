// The t-test's result views: see ttest_results_gui.h.

#include "align.h"
#include "analysis_registry.h"
#include "bit_scan.h"
#include "chain.h"
#include "dcor.h"
#include "figure_dialog.h"
#include "file_format.h"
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
#include "ttest_threshold.h"
#include "workspace.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>

// ---------------------------------------------------------------------------
// Live t-test view — the result tab shown while a live t-test job runs.
// Everything here lives on the GUI thread; snapshots arrive through the
// latest-only mailbox (m / pending / posted) filled by the worker.
// ---------------------------------------------------------------------------
QString formatEta(double secs) {
    if (!(secs >= 0.0) || secs > 359999.0) return "–";
    const int s = static_cast<int>(secs + 0.5);
    return s >= 3600 ? QString("%1:%2:%3").arg(s / 3600).arg((s / 60) % 60, 2, 10, QChar('0'))
                                          .arg(s % 60, 2, 10, QChar('0'))
                     : QString("%1:%2").arg(s / 60).arg(s % 60, 2, 10, QChar('0'));
}

void finishLiveTTestView(LiveTTestView& v, bool ok, const QString& err) {
    v.finished = true;
    for (QPushButton* b : {v.btn_pause.data(), v.btn_stop.data(), v.btn_cancel.data()})
        if (b) b->setEnabled(false);
    if (!v.status) return;
    const QLocale l;
    QString head;
    if (!ok)
        head = (err == "Cancelled.") ? QString("<b>Cancelled</b> — nothing was kept.")
                                     : QString("<b>Failed:</b> %1").arg(err.toHtmlEscaped());
    else if (v.live && v.live->stopped_early)
        head = QString("<b>Stopped early</b> after %1 of %2 traces — the full result tab "
                       "covers those traces.")
                   .arg(l.toString(static_cast<qlonglong>(v.live->processed)))
                   .arg(l.toString(v.total));
    else
        head = QString("<b>Finished</b> — %1 traces. The full result opened in its own tab; "
                       "this tab keeps the history.").arg(l.toString(v.total));
    if (v.first_cross >= 0)
        head += QString("<br>|t| first exceeded %1 at ~%2 traces (indicative).")
                    .arg(v.threshold).arg(l.toString(static_cast<qlonglong>(v.first_cross)));
    v.status->setText(head);
    if (v.bar && ok && !(v.live && v.live->stopped_early)) v.bar->setValue(v.bar->maximum());
}

std::shared_ptr<LiveTTestView> createLiveTTestTab(Workspace& ws, const QString& title, int32_t total,
                                                               bool abs_value,
                                                               const std::shared_ptr<TTestLive>& live)
{
    Workspace* const wsp = &ws;
    QWidget* const win = ws.window();
    auto v = std::make_shared<LiveTTestView>();
    v->live      = live;
    v->total     = total;
    v->threshold = live->threshold;

    const QString value_label = abs_value ? "|t|-value" : "t-value";
    wsp->addResultTab(std::vector<float>{0.0f}, title, themeTraceColor(0), value_label);
    PlotWidget* pw = wsp->activePlot();
    pw->setAxisLabels("Sample Index", value_label);
    pw->setThresholds(true, v->threshold, -v->threshold);
    if (abs_value) pw->setThresholdOneSided(true);
    pw->setTitle("Waiting for the first snapshot…");
    v->curve = pw;

    auto* holder = new QWidget;
    auto* vl     = new QVBoxLayout(holder);
    vl->setContentsMargins(6, 4, 6, 2);
    vl->setSpacing(4);

    auto* row = new QWidget;
    auto* rl  = new FlowLayout(row, 0, 8, 4);
    auto* bar = new QProgressBar;
    bar->setRange(0, std::max(1, total));
    bar->setValue(0);
    bar->setFixedWidth(200);
    auto* btn_pause  = new QPushButton("Pause");
    auto* btn_stop   = new QPushButton("Stop && Keep Result");
    auto* btn_cancel = new QPushButton("Cancel");
    btn_pause->setToolTip("Hold the run between batches; Resume continues where it left off.");
    btn_stop->setToolTip("End now and open the full result for the traces processed so far.");
    btn_cancel->setToolTip("Abort and discard the run.");
    auto* chk_overlay = new QCheckBox("Show earlier snapshots");
    chk_overlay->setChecked(true);
    chk_overlay->setToolTip("Draw the previous three snapshots faded behind the current one, "
                            "so you can see peaks grow as traces accumulate.");
    rl->addWidget(bar);
    rl->addWidget(btn_pause);
    rl->addWidget(btn_stop);
    rl->addWidget(btn_cancel);
    rl->addWidget(chk_overlay);

    auto* status = new QLabel("Starting…");
    status->setTextFormat(Qt::RichText);
    status->setWordWrap(true);

    auto* hist = new PlotWidget(holder);
    hist->setFixedHeight(180);
    hist->setAxisLabels("Traces processed", "max |t|");
    hist->setTitle("max |t| vs traces processed");
    hist->setThresholds(true, v->threshold, -v->threshold);
    hist->setThresholdOneSided(true);

    auto* note = new QLabel(QString(
        "Checking against %1 after every update raises the false-positive rate, so the first "
        "crossing is only indicative. Judge the final result (Calc TH in the result tab).")
        .arg(v->threshold));
    note->setWordWrap(true);
    {
        QFont f = note->font();
        f.setPointSizeF(f.pointSizeF() * 0.9);
        note->setFont(f);
    }

    vl->addWidget(row);
    vl->addWidget(status);
    vl->addWidget(hist);
    vl->addWidget(note);

    v->holder = holder;  v->history = hist;  v->status = status;  v->bar = bar;
    v->btn_pause = btn_pause;  v->btn_stop = btn_stop;  v->btn_cancel = btn_cancel;
    v->chk_overlay = chk_overlay;

    std::weak_ptr<LiveTTestView> wv = v;
    QObject::connect(btn_pause, &QPushButton::clicked, holder, [wv]() {
        auto v = wv.lock();
        if (!v || !v->live) return;
        const bool now_paused = !v->live->paused.load();
        v->live->paused = now_paused;
        v->btn_pause->setText(now_paused ? "Resume" : "Pause");
        if (now_paused && v->status) v->status->setText("<b>Paused</b> — press Resume to continue.");
    });
    QObject::connect(btn_stop, &QPushButton::clicked, holder, [wv]() {
        auto v = wv.lock();
        if (!v || !v->live) return;
        v->live->stop_keep = true;
        v->live->paused    = false;
        v->btn_stop->setEnabled(false);
        v->btn_pause->setEnabled(false);
        if (v->status) v->status->setText("Stopping after the current batch…");
    });
    QObject::connect(btn_cancel, &QPushButton::clicked, holder, [wsp, win, wv]() {
        auto v = wv.lock();
        if (!v) return;
        if (v->live) v->live->paused = false;
        if (v->job_id >= 0) wsp->cancelJob(v->job_id);
        v->btn_cancel->setEnabled(false);
    });
    QObject::connect(chk_overlay, &QCheckBox::toggled, holder, [wsp, win, wv]() {
        auto v = wv.lock();
        if (v && v->last) {
            // Redraw the last snapshot without pushing it into the history again.
            v->current = {};
            applyLiveTTestSnapshot(*wsp, *v, v->last);
        }
    });

    wsp->setResultToolbar(holder);
    return v;
}

void applyLiveTTestSnapshot(Workspace& ws, LiveTTestView& v,
                                         const std::shared_ptr<const LiveTTestSnapshot>& snap) {
    if (!v.holder) return;   // tab was closed; the job just runs to completion
    const LiveTTestSnapshot& s = *snap;
    const QLocale l;

    if (v.bar) v.bar->setValue(static_cast<int>(std::min<int64_t>(s.done, v.total)));

    // --- t-curve ---
    if (!s.tstat.empty() && v.curve) {
        // Share the snapshot's own curve instead of copying it (133 MB at a
        // full 33M-sample trace). The aliasing pointer keeps the snapshot
        // alive; the const_cast is safe because PlotWidget only ever reads
        // in-memory trace data and nothing else holds the snapshot mutably.
        std::shared_ptr<std::vector<float>> cur(
            snap, const_cast<std::vector<float>*>(&snap->tstat));
        // Overlays cost a full copy of the curve each; past a couple of
        // million samples that is hundreds of MB for a cosmetic feature.
        if (s.tstat.size() > 500'000 && v.chk_overlay && v.chk_overlay->isEnabled()) {
            QSignalBlocker block(v.chk_overlay.data());   // don't re-enter via toggled()
            v.chk_overlay->setChecked(false);
            v.chk_overlay->setEnabled(false);
            v.chk_overlay->setToolTip("Turned off for traces this long, to save memory.");
            v.earlier.clear();
        }
        // The final snapshot can repeat the last periodic one's trace count;
        // replace instead of pushing a duplicate into the overlays.
        if (v.current.t && v.current.done != s.done
            && v.chk_overlay && v.chk_overlay->isEnabled()) {
            v.earlier.push_back(v.current);
            while (v.earlier.size() > 3) v.earlier.pop_front();
        }
        v.current = {cur, s.done};

        PlotWidget* pw = v.curve;
        const PlotViewState vs = pw->captureViewState();
        pw->clearTraces();
        if (v.chk_overlay && v.chk_overlay->isChecked()) {
            int k = 0;
            for (const auto& e : v.earlier) {
                const int alpha = 45 + 30 * k++;   // older = fainter
                pw->addTrace(e.t, [&]{ QColor c = themeTraceColor(0); c.setAlpha(alpha); return c; }(),
                             QString("after %1").arg(l.toString(static_cast<qlonglong>(e.done))));
            }
        }
        pw->addTrace(cur, themeTraceColor(0),
                     QString("after %1 traces").arg(l.toString(static_cast<qlonglong>(s.done))));
        // The current curve is drawn last, over the overlays: it's the one the
        // instruction timeline should score.
        pw->setPrimaryTrace(pw->traceCount() - 1);
        if (!v.curve_started) pw->resetView();
        else                  pw->restoreViewState(vs);
        pw->setTitle(QString("Welch t after %1 of %2 traces")
                         .arg(l.toString(static_cast<qlonglong>(s.done))).arg(l.toString(v.total)));
        v.curve_started = true;
    }

    // --- max|t| history: one value per trace processed (step-filled) ---
    const float value = s.tstat.empty() ? 0.0f : s.max_abs;
    if (s.done > static_cast<int64_t>(v.hist->size())) {
        v.hist->resize(static_cast<size_t>(s.done), value);
        if (PlotWidget* hp = v.history) {
            if (!v.history_started) {
                hp->addTrace(v.hist, themeTraceColor(3), "max |t|");
                hp->resetView();
                v.history_started = true;
            } else {
                // Keep following the growing range unless the user zoomed in.
                const bool following = hp->viewStart() == 0;
                hp->replaceMemTrace(0, v.hist);
                if (following) hp->setViewRange(0, static_cast<int64_t>(v.hist->size()));
            }
        }
    }
    if (v.first_cross < 0 && !s.tstat.empty() && s.max_abs > v.threshold)
        v.first_cross = s.done;

    // --- status line ---
    if (v.finished || !v.status) return;
    QString st;
    if (s.tstat.empty()) {
        st = QString("Waiting for both groups to reach 2 traces (G0: %1, G1: %2)…")
                 .arg(s.n0).arg(s.n1);
    } else {
        const double eta = s.traces_per_s > 0.0 ? (v.total - s.done) / s.traces_per_s : -1.0;
        st = QString("<b>%1 / %2</b> traces · G0 %3 · G1 %4 · %5 traces/s · ETA %6"
                     " · max |t| <b>%7</b> · %8 samples over %9")
                 .arg(l.toString(static_cast<qlonglong>(s.done))).arg(l.toString(v.total))
                 .arg(l.toString(static_cast<qlonglong>(s.n0)))
                 .arg(l.toString(static_cast<qlonglong>(s.n1)))
                 .arg(l.toString(s.traces_per_s, 'f', 0)).arg(formatEta(eta))
                 .arg(s.max_abs, 0, 'f', 2)
                 .arg(l.toString(static_cast<qlonglong>(s.n_exceed))).arg(v.threshold);
        if (v.first_cross >= 0)
            st += QString(" · first over %1 at ~%2 traces")
                      .arg(v.threshold).arg(l.toString(static_cast<qlonglong>(v.first_cross)));
    }
    if (v.live && v.live->paused.load()) st = "<b>Paused</b> · " + st;
    v.status->setText(st);
}

// Joins per-pattern t-test results side by side in one result tab, with
// the pattern bands drawn on it (dialog and Chain share this).
void showPatternTTestResult(Workspace& ws, const std::vector<Pattern>& pats,
                                        const std::vector<std::shared_ptr<TTestAccumulator>>& accs,
                                        std::vector<std::vector<float>> ts,
                                        const std::vector<std::vector<float>>& t1s,
                                        const std::vector<int64_t>& n0s,
                                        const std::vector<int64_t>& n1s,
                                        int32_t count, bool abs_value,
                                        const QString& run_kind, bool show_first)
{
    Workspace* const wsp = &ws;
    std::vector<float>  joined, joined1;
    std::vector<double> df_joined;
    std::vector<PlotWidget::PatternBand> bands;
    int64_t n0 = 0, n1 = 0;
    for (size_t k = 0; k < pats.size(); k++) {
        const int64_t off = static_cast<int64_t>(joined.size());
        joined.insert(joined.end(), ts[k].begin(), ts[k].end());
        if (k < t1s.size()) joined1.insert(joined1.end(), t1s[k].begin(), t1s[k].end());
        std::vector<double> df;
        accs[k]->computeWelchDf(df);
        df_joined.insert(df_joined.end(), df.begin(), df.end());
        bands.push_back({off, static_cast<int64_t>(joined.size()),
                         QString::fromStdString(pats[k].def.name),
                         themeTraceColor(static_cast<int>(k)), true});
        n0 = std::max(n0, n0s[k]);
        n1 = std::max(n1, n1s[k]);
    }
    const QString title = QString("%1 — %2 pattern%3 (G0:%4  G1:%5)%6")
        .arg(run_kind).arg(pats.size()).arg(pats.size() == 1 ? "" : "s").arg(n0).arg(n1)
        .arg(abs_value ? QString(" |t|") : QString());
    buildTTestResultTab(*wsp, accs.front(), std::move(joined), n0, n1, count,
                        abs_value, &df_joined, bands, title);
    PlotWidget* pw = wsp->activePlot();
    pw->setAxisLabels("Patterns (joined, raw samples)", abs_value ? "|t|-value" : "t-value");
    if (show_first && joined1.size() == df_joined.size()) addFirstOrderTrace(pw, std::move(joined1));
}

// Bivariate t-test result: the A × B map of t-values in the heatmap window.
// Hovering shows the raw sample positions of the pair.
void showBivariateResult(Workspace& ws, const BivariateResult& r, const BivariateWindow& a,
                                     const BivariateWindow& b,
                                     const std::vector<std::shared_ptr<ITransform>>& pipeline,
                                     const QString& file_name, bool sanity)
{
    QWidget* const win = ws.window();
    // Raw start of each processed sample, per window.
    auto rawPositions = [&](const BivariateWindow& w, int32_t n) {
        std::vector<int64_t> pos(static_cast<size_t>(n));
        for (int32_t i = 0; i < n; i++)
            pos[static_cast<size_t>(i)] = w.raw_start + rawStartForProcessedIndex(pipeline, i, w.raw_len);
        return pos;
    };
    auto pos_a = std::make_shared<std::vector<int64_t>>(rawPositions(a, r.rows));
    auto pos_b = std::make_shared<std::vector<int64_t>>(rawPositions(b, r.cols));
    const QLocale loc;
    auto at = [loc](const std::vector<int64_t>& p, int i) {
        return (i >= 0 && i < static_cast<int>(p.size()))
            ? loc.toString(static_cast<qlonglong>(p[static_cast<size_t>(i)])) : QString("?");
    };

    MatrixWindowOptions opt;
    opt.title = QString("Bivariate t-test%1 — %2 × %3 — %4  (G0:%5  G1:%6)  max |t| %7 at %8 × %9, "
                        "%10 over 4.5")
        .arg(sanity ? QString(" · SANITY SPLIT") : QString())
        .arg(a.name, b.name, file_name)
        .arg(r.n0).arg(r.n1)
        .arg(static_cast<double>(r.max_abs), 0, 'f', 2)
        .arg(at(*pos_a, r.max_row), at(*pos_b, r.max_col))
        .arg(r.n_exceed == 1 ? QString("1 pair")
                             : QString("%1 pairs").arg(loc.toString(static_cast<qlonglong>(r.n_exceed))));
    const QString na = a.name, nb = b.name;
    opt.hover = [pos_a, pos_b, at, na, nb](int row, int col, float v) {
        if (row < 0 || col < 0) return QString("Hover over the map: rows = %1, columns = %2").arg(na, nb);
        return QString("%1 sample %2  ×  %3 sample %4    t = %5")
            .arg(na, at(*pos_a, row), nb, at(*pos_b, col))
            .arg(static_cast<double>(v), 0, 'f', 2);
    };
    opt.threshold = 4.5f;
    showMatrixWindow(win, r.t, r.rows, r.cols, opt);
}

// Fixed-offset bivariate result: a t-test tab over the window with, per
// sample, the t-value of its strongest offset; with several offsets also the
// offset × sample map in the heatmap window (pooled to at most 4096 columns,
// each keeping its strongest value).
void showLagResult(Workspace& ws, const LagResult& r, const BivariateWindow& w,
                               const std::vector<std::shared_ptr<ITransform>>& pipeline,
                               const std::shared_ptr<TrsFile>& file, const QString& file_name,
                               int32_t trace_count, bool abs_value, bool sanity)
{
    Workspace* const wsp = &ws;
    QWidget* const win = ws.window();
    const QLocale loc;
    const int32_t best_lag = r.max_lag >= 0 ? r.lags[static_cast<size_t>(r.max_lag)] : 0;
    const QString lag_list = r.lags.size() == 1
        ? QString("Δ = %1").arg(r.lags.front())
        : QString("Δ = %1…%2 (%3 offsets)").arg(r.lags.front()).arg(r.lags.back()).arg(r.lags.size());
    const int64_t raw_max = w.raw_start + (r.max_t >= 0 ? rawStartForProcessedIndex(pipeline, r.max_t, w.raw_len) : 0);
    const QString title = QString("Bivariate t-test%1 — %2, %3 — %4 traces (G0:%5  G1:%6)%7, "
                                  "max |t| %8 at Δ %9")
        .arg(sanity ? QString(" · SANITY SPLIT") : QString())
        .arg(w.name, lag_list).arg(trace_count).arg(r.n0).arg(r.n1)
        .arg(abs_value ? QString(" |t|") : QString())
        .arg(static_cast<double>(r.max_abs), 0, 'f', 2).arg(best_lag);
    std::vector<double> df;
    r.best_acc->computeWelchDf(df);
    buildTTestResultTab(*wsp, r.best_acc, r.best, r.n0, r.n1, trace_count, abs_value, &df, {}, title);
    wsp->activePlot()->setAxisLabels(QString("Sample t of %1 (paired with t + Δ, strongest Δ per sample)").arg(w.name),
                                abs_value ? "|t|-value" : "t-value");
    if (keepsSamplePositions(pipeline))
        wsp->activePlot()->setAxisMeta(fileSampleInterval(file->header()), w.raw_start);
    wsp->showStatus(QString("Bivariate t-test (%1): max |t| %2 at sample %3 with Δ %4, %5 over 4.5")
        .arg(lag_list).arg(static_cast<double>(r.max_abs), 0, 'f', 2)
        .arg(loc.toString(static_cast<qlonglong>(raw_max))).arg(best_lag)
        .arg(loc.toString(static_cast<qlonglong>(r.n_exceed))), 15000);
    if (r.lags.size() < 2) return;

    // Offset × sample map, columns pooled by their strongest value.
    const int32_t rows = static_cast<int32_t>(r.lags.size());
    const int32_t pool = std::max<int32_t>(1, (r.len + 4095) / 4096);
    const int32_t cols = (r.len + pool - 1) / pool;
    std::vector<float> map(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);
    for (int32_t d = 0; d < rows; d++)
        for (int32_t t = 0; t < r.len; t++) {
            const float v = r.t[static_cast<size_t>(d) * static_cast<size_t>(r.len) + static_cast<size_t>(t)];
            float& m = map[static_cast<size_t>(d) * static_cast<size_t>(cols) + static_cast<size_t>(t / pool)];
            if (std::fabs(v) > std::fabs(m)) m = v;
        }
    auto pos = std::make_shared<std::vector<int64_t>>(static_cast<size_t>(r.len));
    for (int32_t t = 0; t < r.len; t++)
        (*pos)[static_cast<size_t>(t)] = w.raw_start + rawStartForProcessedIndex(pipeline, t, w.raw_len);
    auto lags = std::make_shared<std::vector<int32_t>>(r.lags);
    auto lag_max = std::make_shared<std::vector<float>>(r.lag_max_abs);
    MatrixWindowOptions opt;
    opt.title = QString("Bivariate t-test%1 — offset × sample — %2 — %3%4")
        .arg(sanity ? QString(" · SANITY SPLIT") : QString())
        .arg(w.name, file_name)
        .arg(pool > 1 ? QString(" (columns: strongest of %1 samples)").arg(pool) : QString());
    const int32_t len = r.len;
    opt.hover = [pos, lags, lag_max, pool, len, loc](int row, int col, float v) {
        if (row < 0 || col < 0 || row >= static_cast<int>(lags->size()))
            return QString("Hover over the map: rows = offsets Δ, columns = samples t");
        const int32_t t0 = col * pool, t1 = std::min(len, t0 + pool) - 1;
        const QString at = t0 == t1
            ? loc.toString(static_cast<qlonglong>((*pos)[static_cast<size_t>(t0)]))
            : QString("%1–%2").arg(loc.toString(static_cast<qlonglong>((*pos)[static_cast<size_t>(t0)])),
                                   loc.toString(static_cast<qlonglong>((*pos)[static_cast<size_t>(t1)])));
        return QString("Δ = %1    sample %2    t = %3    (max |t| at this Δ: %4)")
            .arg((*lags)[static_cast<size_t>(row)]).arg(at)
            .arg(static_cast<double>(v), 0, 'f', 2)
            .arg(static_cast<double>((*lag_max)[static_cast<size_t>(row)]), 0, 'f', 2);
    };
    opt.threshold = 4.5f;
    showMatrixWindow(win, std::move(map), rows, cols, opt);
}


// ---------------------------------------------------------------------------
// The full interactive t-test result view (threshold line, Calc TH, Style,
// Export PDF/PNG/NPY/TRS, trim controls) built from an already-computed
// result — the second half of showTTestDialog(*wsp, ), split out so the Chain
// "Run T-test" step gets the exact same rich result tab as the menu action.
// ---------------------------------------------------------------------------
QString ttestRunKind(const TTestOptions& o, const QString& group_note) {
    return QString("Welch t-test%1%2%3%4")
        .arg(group_note.isEmpty() ? QString() : " · " + group_note)
        .arg(o.order == 2 ? QString(" 2nd order") : QString())
        .arg(o.order == 2 && o.integrate > 1 ? QString(" (window %1)").arg(o.integrate) : QString())
        .arg(o.sanity_split ? QString(" · SANITY SPLIT") : QString());
}

void addFirstOrderTrace(PlotWidget* pw, std::vector<float> t1) {
    if (!pw || t1.empty()) return;
    QColor c = currentTheme().muted;
    c.setAlpha(150);
    pw->addTrace(std::make_shared<std::vector<float>>(std::move(t1)), c, "1st order");
}

void showTTestOutcome(Workspace& ws, const std::shared_ptr<TTestAccumulator>& acc, std::vector<float> t,
                      int64_t n0, int64_t n1, int32_t n_used, bool abs_value, const TTestOptions& o,
                      const QString& group_note, std::vector<float> t1,
                      const std::vector<std::shared_ptr<ITransform>>& pipeline, const TrsHeader& h,
                      int64_t first_sample) {
    const QString title = (o.order == 1 && !o.sanity_split && group_note.isEmpty()) ? QString()
        : QString("%1 — %2 traces (G0:%3  G1:%4)%5").arg(ttestRunKind(o, group_note)).arg(n_used)
              .arg(n0).arg(n1).arg(abs_value ? QString(" |t|") : QString());
    buildTTestResultTab(ws, acc, std::move(t), n0, n1, n_used, abs_value, nullptr, {}, title);
    addFirstOrderTrace(ws.activePlot(), std::move(t1));
    if (keepsSamplePositions(pipeline)) ws.activePlot()->setAxisMeta(fileSampleInterval(h), first_sample);
}

void buildTTestResultTab(Workspace& ws, const std::shared_ptr<TTestAccumulator>& acc_ptr,
                                      std::vector<float> tstat, int64_t n0, int64_t n1,
                                      int32_t eff_count, bool abs_value,
                                      const std::vector<double>* df_override,
                                      const std::vector<PlotWidget::PatternBand>& bands,
                                      const QString& title_override,
                                      const QString& value_label_override)
{
    Workspace* const wsp = &ws;
    QWidget* const win = ws.window();
    auto tstat_ptr  = std::make_shared<std::vector<float>>(std::move(tstat));
    auto current_ptr = std::make_shared<std::vector<float>>(*tstat_ptr);
    auto df_orig    = std::make_shared<std::vector<double>>();
    if (df_override)  *df_orig = *df_override;
    else if (acc_ptr) acc_ptr->computeWelchDf(*df_orig);
    auto current_df = std::make_shared<std::vector<double>>(*df_orig);

    const QString value_label = !value_label_override.isEmpty() ? value_label_override
                              : abs_value ? "|t|-value" : "t-value";
    QString tab_title = !title_override.isEmpty() ? title_override
                      : QString("Welch t-test — %1 traces (G0:%2  G1:%3)%4")
                            .arg(eff_count).arg(n0).arg(n1)
                            .arg(abs_value ? QString(" |t|") : QString());
    wsp->addResultTab(*current_ptr, tab_title, themeTraceColor(0), value_label);
    PlotWidget* pw = wsp->activePlot();
    if (!bands.empty()) pw->setPatternBands(bands);
    pw->setTraceFilled(0, true);
    pw->setAxisLabels("Sample Index", value_label);
    pw->setThresholds(true, 4.5, -4.5);
    pw->resetView();

    // Controls row
    auto* lbl_groups = new QLabel(
        QString("G0 <b>%1</b> · G1 <b>%2</b> traces")
            .arg(QLocale().toString(static_cast<qlonglong>(n0)))
            .arg(QLocale().toString(static_cast<qlonglong>(n1))));
    lbl_groups->setTextFormat(Qt::RichText);
    lbl_groups->setVisible(n0 + n1 > 0);   // a loaded curve doesn't know its groups

    auto* lbl_thr  = new QLabel("Threshold ±:");
    auto* spin_thr = new QDoubleSpinBox;
    spin_thr->setRange(0.1, 1000.0);
    spin_thr->setValue(4.5);
    spin_thr->setDecimals(2);
    spin_thr->setSingleStep(0.5);

    auto* chk_onesided = new QCheckBox("One-sided (+)");
    chk_onesided->setToolTip("Show only the positive threshold (use when signal is preprocessed with abs())");
    QObject::connect(chk_onesided, &QCheckBox::toggled, pw, [pw, lbl_thr](bool on) {
        pw->setThresholdOneSided(on);
        lbl_thr->setText(on ? "Threshold +:" : "Threshold ±:");
    });
    // |t| is never negative, so the lower threshold half is meaningless —
    // default to one-sided display when the result was rectified.
    if (abs_value) chk_onesided->setChecked(true);

    auto* btn_exp_trs = new QPushButton("Export TRS…");
    auto* btn_exp_npy = new QPushButton("Export .npz…");

    QObject::connect(spin_thr, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
            [pw](double v) { pw->setThresholds(true, v, -v); });

    QObject::connect(btn_exp_trs, &QPushButton::clicked, pw, [wsp, win, current_ptr]() {
        QString path = wsp->pickSaveFile(win, "Export t-test as TRS",
                                                    recentDir("trs"), "TRS files (*.trs)");
        if (path.isEmpty()) return;
        updateRecentDir("trs", path);
        QString err;
        if (!saveTrsMatrix(path, current_ptr->data(), 1, static_cast<int64_t>(current_ptr->size()), err)) {
            QMessageBox::critical(win, "Export failed", err);
            return;
        }
        QMessageBox::information(win, "Export complete", "Saved: " + path);
    });

    QObject::connect(btn_exp_npy, &QPushButton::clicked, pw, [wsp, win, current_ptr, current_df]() {
        QString path = wsp->pickSaveFile(win, "Export t-test as NumPy",
                                                    recentDir("npy"), "NumPy archive (*.npz)");
        if (path.isEmpty()) return;
        updateRecentDir("npy", path);
        std::vector<std::pair<std::string, std::vector<uint8_t>>> entries;
        entries.push_back({"tstat.npy", buildNpy("<f4", {static_cast<int64_t>(current_ptr->size())}, current_ptr->data(), current_ptr->size() * sizeof(float))});
        entries.push_back({"df.npy", buildNpy("<f8", {static_cast<int64_t>(current_df->size())}, current_df->data(), current_df->size() * sizeof(double))});
        QString err;
        if (!saveNpz(path, entries, err))
            QMessageBox::critical(win, "Export failed", err);
        else
            QMessageBox::information(win, "Export complete", "Saved: " + path);
    });

    auto* btn_calc_th = new QPushButton("Calc TH…");
    QObject::connect(btn_calc_th, &QPushButton::clicked, pw, [=]() {
        auto* cd = new QDialog(pw);
        cd->setAttribute(Qt::WA_DeleteOnClose);   // a new one per click
        cd->setWindowTitle("Threshold Calculator");
        cd->setWindowModality(Qt::WindowModal);
        auto* fl = new QFormLayout(cd);

        auto* sp_alpha = new QDoubleSpinBox;
        sp_alpha->setRange(1e-6, 0.5); sp_alpha->setDecimals(6);
        sp_alpha->setValue(0.001);      sp_alpha->setSingleStep(0.01);

        int64_t n_L = static_cast<int64_t>(tstat_ptr->size());
        auto* lbl_ath = new QLabel;
        auto* lbl_nu  = new QLabel;
        auto* lbl_th  = new QLabel;
        lbl_th->setTextFormat(Qt::RichText);

        // The median Welch df of the result (from the accumulator, or the
        // one the result brought). Without one — a curve loaded without
        // df.npy — the group sizes are asked for and ν approximated from
        // them as if both groups had the same variance.
        std::vector<double> df;
        if (acc_ptr) acc_ptr->computeWelchDf(df);
        else         df = *df_orig;
        const bool have_df = !df.empty();
        const double median_nu = medianDf(std::move(df));
        auto* sp_nA = new QSpinBox; sp_nA->setRange(2, 1000000000); sp_nA->setValue(n0 >= 2 ? int(n0) : 100);
        auto* sp_nB = new QSpinBox; sp_nB->setRange(2, 1000000000); sp_nB->setValue(n1 >= 2 ? int(n1) : 100);
        sp_nA->setEnabled(!have_df);
        sp_nB->setEnabled(!have_df);
        auto nu = [=]() {
            return have_df ? median_nu : welchDfEqualVariance(sp_nA->value(), sp_nB->value());
        };
        auto threshold = [=]() {
            const double a = sp_alpha->value();
            return std::make_pair(sidakAlpha(a, n_L), ttestThreshold(a, n_L, nu()));
        };
        auto recalc = [=]() {
            const auto [a_th, th] = threshold();
            lbl_ath->setText(QString::number(a_th, 'g', 4));
            lbl_nu ->setText(QString::number(nu(), 'f', 1));
            lbl_th ->setText(QString("<b>%1</b>").arg(th, 0, 'f', 4));
        };
        QObject::connect(sp_alpha, QOverload<double>::of(&QDoubleSpinBox::valueChanged), cd, [=](double) { recalc(); });
        QObject::connect(sp_nA, QOverload<int>::of(&QSpinBox::valueChanged), cd, [=](int) { recalc(); });
        QObject::connect(sp_nB, QOverload<int>::of(&QSpinBox::valueChanged), cd, [=](int) { recalc(); });
        recalc();

        auto* bb = new QDialogButtonBox(QDialogButtonBox::Apply | QDialogButtonBox::Close);
        QObject::connect(bb->button(QDialogButtonBox::Apply), &QPushButton::clicked, cd,
                         [=]() { spin_thr->setValue(threshold().second); });
        QObject::connect(bb, &QDialogButtonBox::rejected, cd, &QDialog::close);

        fl->addRow("Significance level α:", sp_alpha);
        fl->addRow("Trace length n_L:",      new QLabel(QString::number(n_L)));
        fl->addRow("Group A  n_A:",           sp_nA);
        fl->addRow("Group B  n_B:",           sp_nB);
        fl->addRow(new QLabel);
        fl->addRow("Šidák α_TH:",              lbl_ath);
        fl->addRow(have_df ? "Median Welch ν̂:" : "Approx. Welch ν̂:", lbl_nu);
        fl->addRow("Threshold TH:",           lbl_th);
        fl->addRow(bb);
        cd->show();
    });

    // Style dialog button
    auto* btn_style = new QPushButton("Style…");
    QObject::connect(btn_style, &QPushButton::clicked, pw, [=]() {
        auto* sd = new QDialog(pw);
        sd->setAttribute(Qt::WA_DeleteOnClose);   // a new one per click
        sd->setWindowTitle("Plot Style");
        sd->setWindowModality(Qt::NonModal);
        auto* fl2 = new QFormLayout(sd);

        auto* le_title = new QLineEdit(pw->windowTitle());
        le_title->setPlaceholderText("e.g. Welch t-test — AES-128 key byte 0");
        QObject::connect(le_title, &QLineEdit::textChanged, sd, [pw](const QString& t) { pw->setTitle(t); });

        auto* sp_width = new QDoubleSpinBox;
        sp_width->setRange(0.5, 6.0); sp_width->setValue(1.5); sp_width->setSingleStep(0.5);
        QObject::connect(sp_width, QOverload<double>::of(&QDoubleSpinBox::valueChanged), sd,
                [pw](double v) { pw->setTraceWidth(static_cast<float>(v)); });

        auto* btn_color = new QPushButton("Pick color…");
        btn_color->setStyleSheet(QString("background:%1").arg(themeTraceColor(0).name()));
        QObject::connect(btn_color, &QPushButton::clicked, sd, [=]() {
            QColor c = QColorDialog::getColor(pw->palette().color(QPalette::Window), sd);
            if (!c.isValid()) return;
            pw->setTraceColor(0, c);
            btn_color->setStyleSheet(QString("background:%1").arg(c.name()));
        });

        auto* btn_dark  = new QPushButton("Dark theme");
        auto* btn_light = new QPushButton("Light theme");
        QObject::connect(btn_dark,  &QPushButton::clicked, sd, [pw]() { pw->setTheme(PlotTheme::dark()); });
        QObject::connect(btn_light, &QPushButton::clicked, sd, [pw]() { pw->setTheme(PlotTheme::light()); });

        auto* bb2 = new QDialogButtonBox(QDialogButtonBox::Close);
        QObject::connect(bb2, &QDialogButtonBox::rejected, sd, &QDialog::close);

        fl2->addRow("Title:",      le_title);
        fl2->addRow("Line width:", sp_width);
        fl2->addRow("Trace color:", btn_color);
        auto* theme_row = new QWidget; auto* trl = new QHBoxLayout(theme_row);
        trl->setContentsMargins(0,0,0,0); trl->addWidget(btn_dark); trl->addWidget(btn_light);
        fl2->addRow("Theme:", theme_row);
        fl2->addRow(bb2);
        sd->show();
    });

    // PDF / PNG export buttons
    auto* btn_exp_pdf = makeFigureExportButton(pw, win);
    auto* btn_exp_png = new QPushButton("Copy Figure");
    QObject::connect(btn_exp_png, &QPushButton::clicked, pw, [pw]() { copyFigureToClipboard(pw); });

    auto* ctrl = new QWidget;
    // Wraps onto extra rows instead of forcing the window wider than the
    // screen once there are this many controls — see inc/flow_layout.h.
    auto* ctrl_l = new FlowLayout(ctrl, /*margin=*/0, /*h_spacing=*/6, /*v_spacing=*/4);
    ctrl_l->setContentsMargins(4, 2, 4, 2);

    // One row: the analysis controls on the left, Style/Export on the right.
    // Pan/Measure/Zoom/Reset/Amp come from the main toolbar (they act on
    // the active tab), so only Cut — a mode the main toolbar lacks — lives
    // here.
    auto* btn_cut = new QPushButton("Cut");
    btn_cut->setCheckable(true);
    btn_cut->setToolTip("Drag across the plot to cut a region out of the exported result");
    QObject::connect(btn_cut, &QPushButton::toggled, pw, [wsp, win, pw](bool on) {
        if (on) {
            // Clear the main toolbar's exclusive mode buttons while cutting.
            wsp->clearPlotMode();
            pw->setMode(InteractionMode::CropSelect);
        } else if (pw->mode() == InteractionMode::CropSelect) {
            wsp->resetPlotMode();
        }
    });
    wsp->onPlotModeChosen(btn_cut, [btn_cut]() {
        QSignalBlocker block(btn_cut);
        btn_cut->setChecked(false);
    });

    ctrl_l->addWidget(lbl_groups);
    ctrl_l->addItem(new QSpacerItem(10, 1, QSizePolicy::Fixed, QSizePolicy::Minimum));
    ctrl_l->addWidget(lbl_thr);
    ctrl_l->addWidget(spin_thr);
    ctrl_l->addWidget(chk_onesided);
    ctrl_l->addWidget(btn_calc_th);
    ctrl_l->addItem(new QSpacerItem(10, 1, QSizePolicy::Fixed, QSizePolicy::Minimum));
    ctrl_l->addWidget(btn_cut);

    // Trim: exclude samples at either end of the exported result. Lives in
    // a small popup instead of its own toolbar row.
    int64_t n_full_tt = static_cast<int64_t>(tstat_ptr->size());
    auto* trim_row = new QWidget;
    auto* trim_l   = new QFormLayout(trim_row);
    trim_l->setContentsMargins(8, 6, 8, 6);
    auto* sp_excl_start = new QSpinBox; sp_excl_start->setRange(0, static_cast<int>(n_full_tt / 2));
    auto* sp_excl_end   = new QSpinBox; sp_excl_end->setRange(0, static_cast<int>(n_full_tt / 2));
    sp_excl_start->setToolTip("Samples to exclude from the start");
    sp_excl_end->setToolTip("Samples to exclude from the end");
    auto* lbl_vis_tt = new QLabel; lbl_vis_tt->setTextFormat(Qt::RichText);

    auto* lbl_vis_tt_short = new QLabel;
    lbl_vis_tt_short->setTextFormat(Qt::RichText);
    auto upd_lbl_tt = [=]() {
        lbl_vis_tt->setText(QString("Exporting <b>%1</b> / %2 samples")
            .arg(current_ptr->size()).arg(n_full_tt));
        const bool trimmed = static_cast<int64_t>(current_ptr->size()) != n_full_tt;
        lbl_vis_tt_short->setVisible(trimmed);
        lbl_vis_tt_short->setText(QString("<b>%1</b> / %2 samples")
            .arg(current_ptr->size()).arg(n_full_tt));
    };
    auto skip_tt = std::make_shared<bool>(false);
    // Where the untrimmed curve starts in raw samples, taken before the first
    // trim or cut (the tab's axis is set after this toolbar is built). A trim
    // keeps positions known (start + excluded samples); a cut loses them.
    struct AxisBase { bool taken = false, known = false; double dt = 0.0; int64_t off = 0; };
    auto axis_base = std::make_shared<AxisBase>();
    auto take_axis_base = [=]() {
        if (axis_base->taken) return;
        *axis_base = {true, pw->axisPositionsKnown(), pw->axisSecondsPerSample(), pw->axisRawOffset()};
    };
    auto do_trim_tt = [=]() {
        take_axis_base();
        int ts = sp_excl_start->value(), te = sp_excl_end->value();
        int64_t s = ts, e = std::max<int64_t>(ts + 1, n_full_tt - te);
        *current_ptr = std::vector<float>(tstat_ptr->begin() + s, tstat_ptr->begin() + e);
        auto ds = std::min(s, (int64_t)df_orig->size());
        auto de = std::min(e, (int64_t)df_orig->size());
        *current_df = std::vector<double>(df_orig->begin() + ds, df_orig->begin() + de);
        *skip_tt = true; pw->clearCropRanges(); *skip_tt = false;
        pw->replaceMemTrace(0, current_ptr);
        if (axis_base->known) pw->setAxisMeta(axis_base->dt, axis_base->off + s);
        pw->setPatternBands({});   // positions moved; pattern labels no longer line up
        upd_lbl_tt();
    };
    QObject::connect(pw, &PlotWidget::cropRangesChanged, pw, [=]() {
        if (*skip_tt) return;
        const auto& cr = pw->cropRanges();
        if (cr.empty()) return;
        take_axis_base();
        std::vector<std::pair<int64_t,int64_t>> cuts(cr.begin(), cr.end());
        std::sort(cuts.begin(), cuts.end(),
                  [](const auto& a, const auto& b){ return a.first > b.first; });
        bool erased = false;
        for (const auto& r : cuts) {
            auto s = std::max<int64_t>(0, r.first);
            auto e = std::min<int64_t>((int64_t)current_ptr->size(), r.second);
            if (s < e) {
                current_ptr->erase(current_ptr->begin() + s, current_ptr->begin() + e);
                erased = true;
                auto ds = std::min(s,  (int64_t)current_df->size());
                auto de = std::min(e,  (int64_t)current_df->size());
                if (ds < de) current_df->erase(current_df->begin() + ds, current_df->begin() + de);
            }
        }
        *skip_tt = true; pw->clearCropRanges(); *skip_tt = false;
        pw->replaceMemTrace(0, current_ptr);
        // A cut joins samples from different places, so no single raw offset
        // describes the curve any more. Clear explicitly rather than rely on
        // replaceMemTrace() noticing the length change of the edited vector.
        if (erased) pw->clearAxisPositions();
        pw->setPatternBands({});   // positions moved; pattern labels no longer line up
        upd_lbl_tt();
    });
    QObject::connect(sp_excl_start, QOverload<int>::of(&QSpinBox::valueChanged), pw, [=](int){ do_trim_tt(); });
    QObject::connect(sp_excl_end,   QOverload<int>::of(&QSpinBox::valueChanged), pw, [=](int){ do_trim_tt(); });
    upd_lbl_tt();

    trim_l->addRow("Exclude at start:", sp_excl_start);
    trim_l->addRow("Exclude at end:",   sp_excl_end);
    trim_l->addRow(lbl_vis_tt);

    auto* btn_trim = new QToolButton;
    btn_trim->setText("Trim");
    btn_trim->setToolTip("Exclude samples at the start or end of the exported result");
    btn_trim->setPopupMode(QToolButton::InstantPopup);
    auto* trim_menu = new QMenu(btn_trim);
    auto* trim_act  = new QWidgetAction(trim_menu);
    trim_act->setDefaultWidget(trim_row);
    trim_menu->addAction(trim_act);
    btn_trim->setMenu(trim_menu);
    ctrl_l->addWidget(btn_trim);
    ctrl_l->addWidget(lbl_vis_tt_short);

    // Right-hand side: one Style button and one Export menu.
    ctrl_l->addWidget(btn_style);
    ctrl_l->addWidget(makeMenuButton("Export", ctrl, {
        {"Figure (PDF, SVG, PNG)…", btn_exp_pdf},
        {"Copy figure",        btn_exp_png},
        {"Curve as .npz…",     btn_exp_npy},
        {"Curve as TRS…",      btn_exp_trs}}));

    wsp->setResultToolbar(ctrl);
}


// The window of a t-test on every bit of a label: heatmap, table, saving.
void showBitScanResult(Workspace& ws, std::shared_ptr<BitScanResult> r, const QString& label,
                                   int64_t col0, const QString& fname, bool raw_positions, double dt) {
    Workspace* const wsp = &ws;
    QWidget* const win = ws.window();
    const int32_t M = r->n_bits, NS = r->n_samples;
    if (M <= 0 || NS <= 0) return;
    // A row's byte, within the label if it has a name, and bit.
    const int32_t byte_base = label.isEmpty() ? r->first_byte : 0;
    const auto rowByte = [byte_base](int32_t row) { return byte_base + row / 8; };
    const auto rowName = [=](int32_t row) {
        return (label.isEmpty() ? QString("byte %1").arg(rowByte(row)) : QString("%1[%2]").arg(label).arg(rowByte(row)))
             + QString(" bit %1").arg(row % 8);
    };
    int32_t best = 0;
    for (int32_t k = 1; k < M; k++)
        if (std::abs(r->peak_t[static_cast<size_t>(k)]) > std::abs(r->peak_t[static_cast<size_t>(best)])) best = k;

    // The result's own tab (Workspace::addResultView).
    auto* dlg = new QWidget;
    const QString view_title = QString("T-test on every bit — %1 — %2 traces, strongest: %3, |t| = %4 at sample %5")
        .arg(fname).arg(r->n_traces).arg(rowName(best))
        .arg(std::abs(r->peak_t[static_cast<size_t>(best)]), 0, 'f', 2)
        .arg(col0 + r->peak_sample[static_cast<size_t>(best)]);

    auto* lbl_hover = new QLabel;
    lbl_hover->setWordWrap(true);
    auto* ctrl = new QHBoxLayout;
    ctrl->addWidget(lbl_hover, 1);
    QWidget* view = nullptr;
    if (r->hasCurves()) {
        auto* hm = new HeatmapWidget(dlg);
        hm->setMatrix(r->t, M, NS);
        hm->setColorScheme(ColorScheme::Viridis);
        hm->setAbsValue(true);
        float lim = 0.0f;
        for (float p : r->peak_t) lim = std::max(lim, std::abs(p));
        hm->setColorRange(0.0f, std::max(lim, 4.5f));
        const QString idle = "|t| per bit (rows) and sample (columns). Hover to inspect.";
        lbl_hover->setText(idle);
        QObject::connect(hm, &HeatmapWidget::hoverInfo, dlg, [lbl_hover, col0, rowName, idle](int row, int col, float val) {
            lbl_hover->setText(row >= 0 && col >= 0
                ? QString("%1  sample %2  t = %3").arg(rowName(row)).arg(col0 + col).arg(val, 0, 'f', 2)
                : idle);
        });
        auto* sp_max = new QDoubleSpinBox;
        sp_max->setRange(0.1, 1e6);
        sp_max->setDecimals(2);
        sp_max->setValue(std::max(lim, 4.5f));
        sp_max->setToolTip("|t| at the top of the colour scale. Lower it to see the weaker bits.");
        QObject::connect(sp_max, QOverload<double>::of(&QDoubleSpinBox::valueChanged), hm,
                [hm](double v) { hm->setColorRange(0.0f, static_cast<float>(v)); });
        ctrl->addWidget(new QLabel("Colour max |t|:"));
        ctrl->addWidget(sp_max);
        view = hm;
    } else {
        lbl_hover->setText(QString("All %1 curves wouldn't fit in memory at %2 samples, so the table is what was "
                                   "kept. For a curve, run the t-test on that one bit, or narrow the sample range.")
                               .arg(M).arg(NS));
    }

    // Every bit, strongest first; click a header to sort by something else.
    auto* tbl = new QTableWidget(M, 7, dlg);
    tbl->setObjectName("bit_scan_table");
    tbl->setEditTriggers(QAbstractItemView::NoEditTriggers);
    tbl->setSelectionBehavior(QAbstractItemView::SelectRows);
    tbl->setSelectionMode(QAbstractItemView::SingleSelection);
    tbl->verticalHeader()->hide();
    tbl->setHorizontalHeaderLabels({"Byte", "Bit", "Max |t|", "Sample", "> 4.5", "G0", "G1"});
    auto numberItem = [](const QVariant& v, int32_t row) {
        auto* it = new QTableWidgetItem;
        it->setData(Qt::DisplayRole, v);
        it->setData(Qt::UserRole, row);
        it->setTextAlignment(Qt::AlignCenter);
        return it;
    };
    for (int32_t k = 0; k < M; k++) {
        const size_t i = static_cast<size_t>(k);
        tbl->setItem(k, 0, numberItem(rowByte(k), k));
        tbl->setItem(k, 1, numberItem(k % 8, k));
        tbl->setItem(k, 2, numberItem(std::round(std::abs(r->peak_t[i]) * 100.0) / 100.0, k));
        tbl->setItem(k, 3, numberItem(static_cast<qlonglong>(col0 + r->peak_sample[i]), k));
        tbl->setItem(k, 4, numberItem(static_cast<qlonglong>(r->n_over[i]), k));
        tbl->setItem(k, 5, numberItem(static_cast<qlonglong>(r->n0[i]), k));
        tbl->setItem(k, 6, numberItem(static_cast<qlonglong>(r->n1[i]), k));
    }
    tbl->setSortingEnabled(true);
    tbl->sortByColumn(2, Qt::DescendingOrder);
    tbl->resizeColumnsToContents();
    tbl->selectRow(0);

    auto* btn_curve = new QPushButton("Show curve");
    btn_curve->setEnabled(r->hasCurves());
    btn_curve->setToolTip(r->hasCurves() ? "The selected bit's t-curve in a result tab (or double-click its row)."
                                         : "The curves weren't kept.");
    auto* btn_npz = new QPushButton("Save all (.npz)…");
    btn_npz->setToolTip(r->hasCurves()
        ? QString("t (%1 bits × %2 samples, float32), plus byte, bit, peak_t, peak_sample, n_over, n0, n1 per bit "
                  "and first_sample. Row = 8 × byte + bit.").arg(M).arg(NS)
        : QString("byte, bit, peak_t, peak_sample, n_over, n0, n1 per bit, and first_sample."));
    auto* btn_csv = new QPushButton("Save table (.csv)…");

    auto showCurve = [wsp, win, r, tbl, rowName, col0, NS, raw_positions, dt]() {
        if (!r->hasCurves() || tbl->currentRow() < 0) return;
        const int32_t k = tbl->item(tbl->currentRow(), 0)->data(Qt::UserRole).toInt();
        const size_t i = static_cast<size_t>(k);
        const float* p = r->t.data() + i * static_cast<size_t>(NS);
        wsp->addResultTab(std::vector<float>(p, p + NS),
                     QString("Welch t-test · %1 — %2 traces (G0:%3  G1:%4)")
                         .arg(rowName(k)).arg(r->n_traces).arg(r->n0[i]).arg(r->n1[i]),
                     themeTraceColor(0), "t-value");
        PlotWidget* pw = wsp->activePlot();
        pw->setTraceFilled(0, true);
        pw->setAxisLabels("Sample Index", "t-value");
        pw->setThresholds(true, 4.5, -4.5);
        pw->setXScale(1.0, static_cast<double>(col0));
        if (raw_positions) pw->setAxisMeta(dt, col0);   // the timeline places its strip from it
    };
    QObject::connect(btn_curve, &QPushButton::clicked, dlg, showCurve);
    QObject::connect(tbl, &QTableWidget::cellDoubleClicked, dlg, showCurve);

    QObject::connect(btn_npz, &QPushButton::clicked, dlg, [=]() {
        QString path = wsp->pickSaveFile(dlg, "Save the t-test on every bit", recentDir("npy"), "NumPy archive (*.npz)");
        if (path.isEmpty()) return;
        if (!path.endsWith(".npz", Qt::CaseInsensitive)) path += ".npz";
        updateRecentDir("npy", path);
        std::vector<int32_t> bytes(static_cast<size_t>(M)), bits(static_cast<size_t>(M)), peak_at(static_cast<size_t>(M));
        for (int32_t k = 0; k < M; k++) {
            bytes[static_cast<size_t>(k)]   = rowByte(k);
            bits[static_cast<size_t>(k)]    = k % 8;
            peak_at[static_cast<size_t>(k)] = static_cast<int32_t>(col0 + r->peak_sample[static_cast<size_t>(k)]);
        }
        const int64_t first_sample = col0;
        std::vector<std::pair<std::string, std::vector<uint8_t>>> entries;
        if (r->hasCurves())
            entries.push_back({"t.npy", buildNpy("<f4", {M, NS}, r->t.data(), r->t.size() * sizeof(float))});
        entries.push_back({"byte.npy", buildNpy("<i4", {M}, bytes.data(), static_cast<size_t>(M) * 4)});
        entries.push_back({"bit.npy", buildNpy("<i4", {M}, bits.data(), static_cast<size_t>(M) * 4)});
        entries.push_back({"peak_t.npy", buildNpy("<f4", {M}, r->peak_t.data(), static_cast<size_t>(M) * 4)});
        entries.push_back({"peak_sample.npy", buildNpy("<i4", {M}, peak_at.data(), static_cast<size_t>(M) * 4)});
        entries.push_back({"n_over.npy", buildNpy("<i8", {M}, r->n_over.data(), static_cast<size_t>(M) * 8)});
        entries.push_back({"n0.npy", buildNpy("<i8", {M}, r->n0.data(), static_cast<size_t>(M) * 8)});
        entries.push_back({"n1.npy", buildNpy("<i8", {M}, r->n1.data(), static_cast<size_t>(M) * 8)});
        entries.push_back({"first_sample.npy", buildNpy("<i8", {1}, &first_sample, static_cast<size_t>(1) * 8)});
        QString err;
        if (!saveNpz(path, entries, err)) QMessageBox::critical(dlg, "Save failed", err);
        else wsp->showStatus("Saved " + path, 8000);
    });
    QObject::connect(btn_csv, &QPushButton::clicked, dlg, [=]() {
        QString path = wsp->pickSaveFile(dlg, "Save the table", recentDir("export"), "CSV (*.csv)");
        if (path.isEmpty()) return;
        if (!path.endsWith(".csv", Qt::CaseInsensitive)) path += ".csv";
        updateRecentDir("export", path);
        QFile f(path);
        if (!f.open(QIODevice::WriteOnly | QIODevice::Text)) {
            QMessageBox::critical(dlg, "Save failed", "Cannot write " + path);
            return;
        }
        QTextStream out(&f);
        out << "label,byte,bit,peak_t,peak_sample,n_over_4.5,n0,n1\n";
        for (int32_t k = 0; k < M; k++) {
            const size_t i = static_cast<size_t>(k);
            out << label << ',' << rowByte(k) << ',' << k % 8 << ',' << r->peak_t[i] << ','
                << col0 + r->peak_sample[i] << ',' << r->n_over[i] << ',' << r->n0[i] << ',' << r->n1[i] << '\n';
        }
        wsp->showStatus("Saved " + path, 8000);
    });

    auto* btns = new QHBoxLayout;
    btns->addStretch(1);
    for (QPushButton* b : {btn_curve, btn_npz, btn_csv}) btns->addWidget(b);
    auto* body = new QHBoxLayout;
    if (view) {
        body->addWidget(view, 1);
        tbl->setFixedWidth(430);
    }
    body->addWidget(tbl, view ? 0 : 1);
    auto* vl = new QVBoxLayout(dlg);
    vl->addLayout(ctrl);
    vl->addLayout(body, 1);
    vl->addLayout(btns);
    wsp->addResultView(dlg, view_title);
}

// ---------------------------------------------------------------------------
// File › Load Result › t-test Curve: a t-statistic saved as .npy (1-D float)
// or as the .npz the result tab exports (tstat.npy, df.npy), shown in the
// same result tab as a computed t-test.
// ---------------------------------------------------------------------------
namespace {
void loadTTestCurve(Workspace& ws) {
    QWidget* const win = ws.window();
    const QString path = ws.pickOpenFile(win, "Load t-test NPY/NPZ", recentDir("npy"),
                                         "NumPy files (*.npy *.npz);;All files (*)");
    if (path.isEmpty()) return;
    updateRecentDir("npy", path);

    std::vector<float> tstat;
    std::vector<double> df;
    std::vector<int64_t> shape;
    QString err;
    bool ok;
    if (path.endsWith(".npz", Qt::CaseInsensitive)) {
        std::map<std::string, std::vector<uint8_t>> entries;
        ok = loadNpz(path, entries, err);
        auto it = entries.find("tstat.npy");
        if (ok && it == entries.end()) { ok = false; err = "NPZ does not contain 'tstat.npy'."; }
        if (ok) ok = parseNpyBytes(it->second, tstat, shape, err);
        auto it_df = entries.find("df.npy");
        NpyArray a;
        QString df_err;
        if (ok && it_df != entries.end() && parseNpyArray(it_df->second, a, df_err))
            for (int64_t i = 0; i < npyElementCount(a); i++) df.push_back(npyElementAsDouble(a, i));
    } else {
        ok = loadNpyFile(path, tstat, shape, err);
    }
    if (ok && shape.size() != 1) { ok = false; err = QString("Expected a 1-D array, got %1-D.").arg(shape.size()); }
    if (!ok) { QMessageBox::critical(win, "Load failed", err); return; }

    const QString title = QString("T-test — %1 samples — %2").arg(tstat.size()).arg(QFileInfo(path).fileName());
    buildTTestResultTab(ws, nullptr, std::move(tstat), 0, 0, 0, false, &df, {}, title);
}

const RegisterAnalysis reg_load_curve([] {
    AnalysisInfo a;
    a.id     = "ttest_load_curve";
    a.menu_text = "&t-test Curve (NPY)…";
    a.tooltip   = "A t-test curve saved as .npy or .npz, with the threshold line.";
    a.menu      = AnalysisInfo::Menu::LoadResult;
    a.run    = loadTTestCurve;
    return a;
}());
}  // namespace
