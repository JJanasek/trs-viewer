// Analyze › Leakage vs Frequency: its dialog, job, result tab and the
// time-frequency map window. The computation is in spectral_leakage.cpp.

#include "spectral_leakage.h"

#include "align.h"
#include "analysis_registry.h"
#include "freq_entry.h"
#include "gui_common.h"
#include "heatmap_window.h"
#include "movable_dialog.h"
#include "plot_widget.h"
#include "theme.h"

#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QMessageBox>
#include <QPushButton>
#include <QSpinBox>

#include <algorithm>
#include <cmath>

namespace {

void runSpectralLeakage(Workspace& ws) {
    QWidget* const win = ws.window();
    TraceSource src = ws.activeTraces();
    if (!src.file) {
        QMessageBox::information(win, "Leakage vs Frequency", "No file loaded.");
        return;
    }
    // Held while the dialog is open: it isn't modal, so the tab can close meanwhile.
    const std::shared_ptr<TrsFile> run_file = src.file;
    const TrsHeader& h = run_file->header();
    if (h.data_length <= 0) {
        QMessageBox::critical(win, "Leakage vs Frequency",
            noDataBytesText(*run_file) + "\n"
            "A fixed-vs-random group label is needed, exactly as for the t-test.");
        return;
    }

    const int n_total = h.num_traces;
    QDialog cfg(win);
    cfg.setWindowTitle("Leakage vs Frequency — configuration");
    auto* fl = new QFormLayout(&cfg);

    auto* blurb = new QLabel(
        "Runs a Welch t-test at every (time window, frequency bin) of an STFT, "
        "then reports the largest |t| each frequency ever reached.<br><br>"
        "Use it to tell interference from signal before filtering anything: a "
        "tall spectral line with no t-statistic is safe to excise, whereas a "
        "band that lights up here is the leakage itself.");
    blurb->setWordWrap(true);
    fl->addRow(blurb);

    auto* sp_first = new QSpinBox; sp_first->setRange(0, std::max(0, n_total - 1));
    auto* sp_count = new QSpinBox; sp_count->setRange(2, n_total); sp_count->setValue(n_total);
    fl->addRow("First trace:", sp_first);
    fl->addRow("Count:", sp_count);
    addSelectAllTracesButton(fl, sp_first, sp_count, n_total);

    auto* sp_s_first = new QSpinBox;
    sp_s_first->setRange(0, std::max(0, static_cast<int>(h.num_samples) - 1));
    auto* sp_s_count = new QSpinBox;
    sp_s_count->setRange(0, static_cast<int>(h.num_samples));
    sp_s_count->setSpecialValueText("All");
    fl->addRow("First sample:", sp_s_first);
    fl->addRow("Sample count (0=all):", sp_s_count);

    const bool have_param = h.param_map.count("ttest") > 0;
    auto* picker = new GroupPicker(run_file);
    if (have_param) picker->selectField("ttest");
    picker->setEnabled(!have_param);
    fl->addRow(have_param ? "Group (from \"ttest\" param):" : "Group by:", picker);

    auto* sp_win = new QSpinBox;
    sp_win->setRange(8, 65536);
    sp_win->setValue(256);
    sp_win->setToolTip("STFT window length. Longer = finer frequency resolution but "
                        "coarser in time, and fewer windows to take a maximum over.");
    fl->addRow("STFT window:", sp_win);

    auto* sp_ov = new QDoubleSpinBox;
    sp_ov->setRange(0.0, 0.95);
    sp_ov->setDecimals(2);
    sp_ov->setValue(0.5);
    sp_ov->setToolTip("Window overlap. More overlap means more time windows, so a "
                       "short leakage event is less likely to straddle a boundary "
                       "and be split between two windows.");
    fl->addRow("Overlap:", sp_ov);

    auto* cmb_fn = new QComboBox;
    cmb_fn->addItems({"Rectangular", "Hann", "Hamming", "Blackman"});
    cmb_fn->setCurrentIndex(1);
    fl->addRow("Window function:", cmb_fn);

    RateEntry re = addSampleRateRow(fl, h);

    QSpinBox*  sp_tile  = nullptr;
    QCheckBox* chk_crop = nullptr;
    QCheckBox* chk_align = addAlignmentRows(fl, src.alignment, h.num_samples, sp_first, sp_count,
                                            &sp_tile, &chk_crop);

    // The one thing that most often makes this analysis lie. STFT magnitude
    // discards phase, and a time shift is a phase ramp, so misalignment
    // *smaller than the window* is largely absorbed — which is why
    // frequency-domain SCA is often sold as alignment-free. That only holds
    // while the leaking event stays inside the same window across traces.
    // Once the residual jitter pushes it over a window boundary, its energy
    // splits between two windows and both t-statistics are diluted.
    auto* jitter_note = new QLabel(
        "<b>With jittered traces, size the window for the jitter.</b> "
        "STFT magnitude absorbs a shift smaller than one window — that is why "
        "frequency-domain analysis tolerates misalignment at all — but only "
        "while the leaking event stays inside the same window in every trace. "
        "Aim for a window several times the residual shift spread, and raise "
        "the overlap to 0.75 so an event near a boundary is still well inside "
        "some window.<br><br>"
        "If you aligned on a single pattern, alignment holds near that anchor "
        "and decays away from it. Read the time-frequency map before trusting "
        "the time axis: |t| falling off symmetrically either side of the "
        "anchor is an alignment artefact, not a property of the device.");
    jitter_note->setWordWrap(true);
    jitter_note->setStyleSheet(themeNoteStyle());
    fl->addRow(jitter_note);

    DialogMemory mem("leakage_freq");
    if (!have_param) picker->remember(mem);
    mem.bind(sp_win, "stft_window");
    mem.bind(sp_ov, "overlap");
    mem.bind(cmb_fn, "window_fn");

    auto* bb = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    bb->button(QDialogButtonBox::Ok)->setText("Run");
    fl->addRow(bb);
    QObject::connect(bb, &QDialogButtonBox::accepted, &cfg, &QDialog::accept);
    QObject::connect(bb, &QDialogButtonBox::rejected, &cfg, &QDialog::reject);
    mem.restore();
    // A job finishing while the dialog is open can make its result tab the
    // active one: carry on with the file the dialog was opened for.
    if (execMovable(cfg) != QDialog::Accepted || !ws.returnToFile(run_file, win)) return;
    src = ws.activeTraces();   // the pipeline and alignment as they are now
    mem.save();

    const bool use_alignment = chk_align->isChecked();
    std::vector<int32_t> use_shifts;
    int64_t read_lo = 0, read_hi = 0;
    if (use_alignment) {
        ResolvedAlignment resolved =
            src.alignment.tile(sp_tile ? sp_tile->value() : 0, h.num_samples);
        use_shifts = resolved.shifts;
        // Tiled alignment: clamp reads to win tile's own bounds so a shift
        // cannot pull in a neighbouring tile's samples.
        if (src.alignment.tile_size > 0) {
            read_lo = resolved.first_sample;
            read_hi = resolved.first_sample + resolved.n_samples;
        }
    }
    const int32_t shifts_first_trace = src.alignment.first_trace;

    const int32_t first  = sp_first->value();
    const int32_t count  = sp_count->value();
    const GroupBy group_by = picker->groupBy();
    const int     wlen   = sp_win->value();
    const int     hop    = std::max(1, static_cast<int>(
                              std::llround(wlen * (1.0 - sp_ov->value()))));
    const int     win_fn = cmb_fn->currentIndex();
    const double  fs_hz  = re.effectiveHz();

    const int64_t eff_first_sample = sp_s_first->value();
    const int64_t raw_ns = (sp_s_count->value() == 0)
        ? (h.num_samples - eff_first_sample)
        : std::min<int64_t>(sp_s_count->value(), h.num_samples - eff_first_sample);

    const std::shared_ptr<TrsFile> job_file = src.file;
    const std::vector<std::shared_ptr<ITransform>> job_pipeline = src.pipeline;

    {
        // Every window's spectrum per trace: the t-test sums (32 bytes per
        // cell), the trace's STFT and its copy, and the t-plane shown. With
        // a large overlap this is many times the trace length.
        int64_t eff = raw_ns;
        for (const auto& t : job_pipeline) eff = t->transformedCount(eff);
        const int64_t n_windows = eff >= wlen ? (eff - wlen) / hop + 1 : 0;
        const int64_t cells = n_windows * (wlen / 2 + 1);
        if (!confirmMemory(win, cells * (32 + 4 + 4 + 4) + raw_ns * 4, "Leakage vs Frequency",
                           "Less overlap, a narrower sample range or a Window Resample step in "
                           "the pipeline needs less."))
            return;
    }

    auto out = std::make_shared<SpectralLeakageOut>();
    const QString title = QString("Leakage vs Frequency — %1 (%2 traces)")
                              .arg(src.name).arg(count);

    ws.submitJob(title,
        [=](JobContext& ctx) {
            return computeSpectralLeakageCore(
                job_file.get(), job_pipeline, first, count,
                eff_first_sample, raw_ns, group_by, wlen, hop, win_fn,
                use_shifts, shifts_first_trace, read_lo, read_hi,
                [&ctx](int64_t done, int64_t total) {
                    ctx.setProgress(done, total);
                    return !ctx.cancelled();
                }, *out);
        },
        [=, &ws](bool ok) {
            if (!ok) {
                if (!out->err.isEmpty() && out->err != "Cancelled.")
                    QMessageBox::critical(win, "Leakage vs Frequency failed", out->err);
                return;
            }
            if (out->skipped > 0 || out->discarded > 0)
                QMessageBox::warning(win, "Leakage vs Frequency",
                    QString("%1 trace(s) skipped, %2 excluded by the alignment.")
                        .arg(out->skipped).arg(out->discarded));

            // Say plainly whether the window was big enough for the residual
            // jitter. Getting win wrong does not fail loudly — it just
            // quietly lowers every t-statistic, which reads as "no leakage".
            if (out->shift_stddev > 0.0) {
                const double ratio = static_cast<double>(wlen) / out->shift_stddev;
                if (ratio < 4.0) {
                    QMessageBox::warning(win, "Leakage vs Frequency",
                        QString("Residual misalignment is large for this window.\n\n"
                                 "Shift spread: σ = %1 samples (full span %2), "
                                 "STFT window: %3 samples — only %4× σ.\n\n"
                                 "A leaking event will not stay inside the same window "
                                 "across traces, so its energy is split between "
                                 "neighbouring windows and every |t| here is diluted. "
                                 "A flat result does not mean the device does not leak.\n\n"
                                 "Try a window of at least %5 samples, raise the overlap "
                                 "to 0.75, or align per tile so the alignment holds across "
                                 "the whole region rather than only near one anchor.")
                            .arg(out->shift_stddev, 0, 'f', 1)
                            .arg(out->shift_span)
                            .arg(wlen)
                            .arg(ratio, 0, 'f', 1)
                            .arg(static_cast<int64_t>(std::ceil(out->shift_stddev * 8.0))));
                }
            }

            auto curve = std::make_shared<std::vector<float>>(out->max_abs_t);
            PlotWidget* pw = ws.addResultTab(*curve,
                QString("Leakage vs Frequency — %1/%2 traces, STFT %3, %4 windows%5")
                    .arg(out->n_group[0]).arg(out->n_group[1])
                    .arg(wlen).arg(out->n_windows)
                    .arg(out->shift_stddev > 0.0
                             ? QString(", shift σ=%1").arg(out->shift_stddev, 0, 'f', 1)
                             : QString()),
                themeTraceColor(0), "max |t|");

            pw->setTraceFilled(0, true);
            // One-sided threshold: this curve is already |t|, so the usual
            // symmetric +-4.5 pair would put a line below the axis floor.
            pw->setThresholdOneSided(true);
            pw->setThresholds(true, 4.5, -4.5);

            // Bin k of an STFT of length `wlen` sits at k * fs/wlen.
            if (fs_hz > 0.0) {
                const double df      = fs_hz / static_cast<double>(wlen);
                const double nyquist = fs_hz / 2.0;
                double  us = 1.0; QString un = "Hz";
                if      (nyquist >= 1e9) { us = 1e9; un = "GHz"; }
                else if (nyquist >= 1e6) { us = 1e6; un = "MHz"; }
                else if (nyquist >= 1e3) { us = 1e3; un = "kHz"; }
                pw->setXScale(df / us, 0.0);
                pw->setAxisLabels(QString("Frequency (%1)").arg(un), "max |t|");
            } else {
                pw->setAxisLabels("Frequency Bin", "max |t|");
            }
            pw->resetView();

            // The collapsed curve says *which* frequencies leak; the plane says
            // when. Both matter — a band that only lights up in one window is a
            // specific operation, whereas one lit throughout is more likely a
            // property of the whole capture.
            auto* btn_map = new QPushButton("Time-frequency map…");
            const int32_t nw = out->n_windows, nb = out->n_bins;
            auto plane = std::make_shared<std::vector<float>>(out->t_plane);
            QObject::connect(btn_map, &QPushButton::clicked, pw, [win, plane, nw, nb, wlen]() {
                auto* dlg = new QDialog(win);
                dlg->setAttribute(Qt::WA_DeleteOnClose);
                dlg->setWindowTitle(QString("Leakage t-plane — %1 windows × %2 bins")
                                        .arg(nw).arg(nb));
                dlg->resize(1100, 620);
                auto* hm = new HeatmapWidget(dlg);
                hm->setMatrix(*plane, nw, nb);
                hm->setAbsValue(true);        // sign is not informative here
                hm->setColorScheme(ColorScheme::Viridis);   // magnitudes: sequential map
                auto* lbl = new QLabel(QString(
                    "Rows: STFT time windows (0 = start of the region). "
                    "Columns: frequency bins, 0 = DC, %1 = Nyquist. "
                    "Brightness is |t|.").arg(nb - 1));
                lbl->setWordWrap(true);
                auto* bar   = new QWidget(dlg);
                auto* bar_l = new QHBoxLayout(bar);
                bar_l->setContentsMargins(4, 2, 4, 2);
                bar_l->addWidget(lbl, 1);
                layoutHeatmapWindow(dlg, hm, {bar}, bar_l, {
                    panelSection("Annotate", makeHeatmapAnnotateRow(hm, nw, nb, dlg)),
                });
                dlg->show();
            });
            // In the plot's corner: this result has no toolbar of its own.
            btn_map->setParent(pw);
            btn_map->move(8, 8);
            btn_map->show();
        });
}

const RegisterAnalysis reg([] {
    AnalysisInfo a;
    a.id        = "spectral_leakage";
    a.menu_text = "&Leakage vs Frequency…";
    a.tooltip   = "Welch t-test per (time window, frequency bin) — tells "
                  "which frequencies actually leak, as opposed to which "
                  "merely carry energy.";
    a.order     = 50;
    a.run       = runSpectralLeakage;
    return a;
}());

}  // namespace
