// Analyze › Average Trace: its dialog, job and result tabs. The computation
// is computeMeanTraces() in the core (inc/ttest_run.h).

#include "analysis_registry.h"
#include "gui_common.h"
#include "plot_widget.h"
#include "theme.h"
#include "ttest_run.h"

#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QFormLayout>
#include <QMessageBox>
#include <QPushButton>
#include <QSpinBox>

#include <algorithm>

namespace {

// ---------------------------------------------------------------------------
// Average Trace — the per-sample mean (± σ) over a range of traces, all
// together or per t-test group, read exactly as the t-test reads them
// (alignment shifts, pipeline) by computeMeanTraces(). The result is an
// ordinary result tab, so every plot tool, figure export and Tile Tabs work
// on it.
// ---------------------------------------------------------------------------
void runAverage(Workspace& ws) {
    QWidget* const win = ws.window();
    TraceSource src = ws.activeTraces();
    if (!src.file) {
        QMessageBox::information(win, "Average Trace", "No file loaded.");
        return;
    }
    // Held on its own: src is read again after the dialog.
    const std::shared_ptr<TrsFile> run_file = src.file;
    const TrsHeader& h = run_file->header();
    const int n_total = h.num_traces;

    QDialog cfg(win);
    cfg.setWindowTitle("Average Trace");
    auto* fl = new QFormLayout(&cfg);
    auto* sp_first   = new QSpinBox; sp_first->setRange(0, std::max(0, n_total - 1));
    auto* sp_count   = new QSpinBox; sp_count->setRange(1, std::max(1, n_total)); sp_count->setValue(n_total);
    auto* sp_s_first = new QSpinBox; sp_s_first->setRange(0, std::max(0, h.num_samples - 1));
    auto* sp_s_count = new QSpinBox; sp_s_count->setRange(0, h.num_samples);
    sp_s_count->setSpecialValueText("All");
    fl->addRow("First trace:", sp_first);
    fl->addRow("Count:", sp_count);
    addSelectAllTracesButton(fl, sp_first, sp_count, n_total);
    fl->addRow("First sample:", sp_s_first);
    fl->addRow("Sample count (0=all):", sp_s_count);

    // Alignment: the stored shifts (one tile's, when tiled), as in the t-test.
    const bool has_alignment = src.alignment.present();
    const bool ds_tiled = has_alignment && src.alignment.tile_size > 0;
    const int32_t n_tiles = ds_tiled ? static_cast<int32_t>(h.num_samples / src.alignment.tile_size) : 1;
    auto* chk_shifts = new QCheckBox("Apply last alignment shifts");
    chk_shifts->setChecked(has_alignment);
    chk_shifts->setEnabled(has_alignment);
    chk_shifts->setToolTip(has_alignment ? QString("Average the traces as aligned, so a jittered "
                                                   "feature stays sharp instead of smearing out.")
                                         : QString("No alignment has been applied yet."));
    fl->addRow(chk_shifts);
    QSpinBox* sp_tile = nullptr;
    if (ds_tiled) {
        sp_tile = new QSpinBox;
        sp_tile->setRange(0, std::max(0, n_tiles - 1));
        sp_tile->setValue(std::clamp(src.alignment.baked_tile, 0, std::max(0, n_tiles - 1)));
        fl->addRow("Tile:", sp_tile);
    }

    DialogMemory mem("average");
    auto* cmb_mode = mem.bind(new QComboBox, "mode");
    cmb_mode->addItems({"All traces together", "Each t-test group separately"});
    cmb_mode->setToolTip("Per group: the mean of group 0 and of group 1 (from the group data "
                         "byte, as in the t-test), and optionally their difference.");
    const bool have_ttest_param = h.param_map.count("ttest") > 0;
    auto* picker = new GroupPicker(run_file);
    if (have_ttest_param) picker->selectField("ttest");
    else                  picker->remember(mem);
    auto* chk_std  = mem.bind(new QCheckBox("Show ± 1 standard deviation"), "std");
    chk_std->setChecked(true);
    auto* chk_diff = mem.bind(new QCheckBox("Also the difference of the group means (G1 − G0)"), "diff");
    chk_diff->setChecked(true);
    chk_diff->setToolTip("In its own tab: where the groups' average power differs (a "
                         "difference-of-means view; the t-test adds the noise to win).");
    fl->addRow("Average:", cmb_mode);
    fl->addRow("Group by:", picker);
    fl->addRow(chk_std);
    fl->addRow(chk_diff);
    auto syncMode = [=]() {
        const bool groups = cmb_mode->currentIndex() == 1;
        picker->setEnabled(groups && h.data_length > 0);
        chk_diff->setEnabled(groups);
    };
    if (h.data_length <= 0) {
        cmb_mode->setCurrentIndex(0);
        cmb_mode->setEnabled(false);
        cmb_mode->setToolTip("This file has no per-trace data bytes, so no groups.");
    }
    QObject::connect(cmb_mode, QOverload<int>::of(&QComboBox::currentIndexChanged), &cfg, syncMode);

    auto* bb = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    bb->button(QDialogButtonBox::Ok)->setText("Run Average");
    fl->addRow(bb);
    QObject::connect(bb, &QDialogButtonBox::accepted, &cfg, &QDialog::accept);
    QObject::connect(bb, &QDialogButtonBox::rejected, &cfg, &QDialog::reject);
    mem.restore();
    if (h.data_length <= 0) cmb_mode->setCurrentIndex(0);
    syncMode();
    // A job finishing while the dialog is open can make its result tab the
    // active one: carry on with the file the dialog was opened for.
    if (cfg.exec() != QDialog::Accepted || !ws.returnToFile(run_file, win)) return;
    src = ws.activeTraces();   // the pipeline and alignment as they are now
    mem.save();

    const int32_t first = sp_first->value();
    const int32_t count = std::min(sp_count->value(), n_total - first);
    const int64_t s_first = sp_s_first->value();
    const int64_t s_count = sp_s_count->value();
    const bool groups  = cmb_mode->currentIndex() == 1 && h.data_length > 0;
    const GroupBy group_by = groups ? picker->groupBy() : GroupBy();
    const bool show_std  = chk_std->isChecked();
    const bool show_diff = groups && chk_diff->isChecked();
    const ResolvedAlignment resolved = src.alignment.tile(sp_tile ? sp_tile->value() : 0, h.num_samples);
    const bool use_shifts = chk_shifts->isChecked();
    const std::vector<int32_t> shifts = use_shifts ? resolved.shifts : std::vector<int32_t>{};
    const int32_t shifts_first = src.alignment.first_trace;
    const int64_t read_lo = ds_tiled && use_shifts ? resolved.first_sample : 0;
    const int64_t read_hi = ds_tiled && use_shifts ? resolved.first_sample + resolved.n_samples : h.num_samples;

    const std::shared_ptr<TrsFile> job_file = src.file;
    const std::vector<std::shared_ptr<ITransform>> job_pipeline = src.pipeline;
    const QString fname = src.name;
    {
        // Reading as the t-test does, the per-group sums, and the curves shown.
        const int64_t raw_ns = s_count == 0 ? h.num_samples - s_first
                                            : std::min<int64_t>(s_count, h.num_samples - s_first);
        int64_t eff = raw_ns;
        for (const auto& t : job_pipeline) eff = t->transformedCount(eff);
        const int64_t per_group = eff * (2 * 8 + 6 * 4);
        if (!confirmMemory(win, estimateTTestBytes(raw_ns, eff, 1, ws.plannedThreadBudget(),
                                                   peakCountForRaw(job_pipeline, raw_ns))
                                     + (groups ? 2 : 1) * per_group,
                           "The average"))
            return;
    }
    struct AvgOut { MeanTraceResult r; QString warn, err; };
    auto out = std::make_shared<AvgOut>();

    ws.submitJob(QString("Average — %1 traces of %2").arg(count).arg(fname),
        [=](JobContext& ctx) {
            return computeMeanTraces(job_file.get(), job_pipeline, first, count, s_first, s_count,
                                     group_by, shifts, shifts_first, read_lo, read_hi,
                                     [&ctx](int64_t done, int64_t total) {
                                         ctx.setProgress(done, total);
                                         return !ctx.cancelled();
                                     },
                                     out->r, out->warn, out->err);
        },
        [=, &ws](bool ok) {
            PlotWidget* tab = nullptr;   // the result tab being filled
            if (!ok) {
                if (!out->err.isEmpty() && out->err != "Cancelled.")
                    QMessageBox::critical(win, "Average failed", out->err);
                return;
            }
            if (!out->warn.isEmpty()) QMessageBox::warning(win, "Average Trace", out->warn);
            const MeanTraceResult& r = out->r;
            const bool keep_x = keepsSamplePositions(job_pipeline);
            auto finishTab = [&](const QString& y_label) {
                PlotWidget* pw = tab;
                pw->setAxisLabels("Sample Index", y_label);
                if (keep_x) pw->setAxisMeta(fileSampleInterval(job_file->header()), s_first);
                pw->resetView();
            };
            // ± σ as faint curves around a mean.
            auto addStd = [&](int g, const QColor& c) {
                if (!show_std || r.n[g] < 2) return;
                QColor faint = c;
                faint.setAlpha(110);
                auto hi = std::make_shared<std::vector<float>>(r.mean[g]);
                auto lo = std::make_shared<std::vector<float>>(r.mean[g]);
                for (size_t i = 0; i < hi->size(); i++) {
                    (*hi)[i] += r.stddev[g][i];
                    (*lo)[i] -= r.stddev[g][i];
                }
                const QString tag = groups ? QString("G%1 ").arg(g) : QString();
                tab->addTrace(hi, faint, tag + "mean + σ");
                tab->addTrace(lo, faint, tag + "mean − σ");
            };
            if (!groups) {
                tab = ws.addResultTab(r.mean[0], QString("Average — %1 traces of %2").arg(r.n[0]).arg(fname),
                             themeTraceColor(0), "Mean");
                addStd(0, themeTraceColor(0));
                finishTab("Mean");
                return;
            }
            if (r.n[0] == 0 || r.n[1] == 0) {
                QMessageBox::warning(win, "Average Trace",
                    QString("Only one group present (G0: %1, G1: %2 traces); showing it alone.")
                        .arg(r.n[0]).arg(r.n[1]));
            }
            const int g_first = r.n[0] > 0 ? 0 : 1;
            tab = ws.addResultTab(r.mean[g_first],
                         QString("Average per group — G0:%1  G1:%2 of %3").arg(r.n[0]).arg(r.n[1]).arg(fname),
                         themeTraceColor(g_first), QString("Group %1 mean").arg(g_first));
            if (g_first == 0 && r.n[1] > 0)
                tab->addTrace(std::make_shared<std::vector<float>>(r.mean[1]),
                                       themeTraceColor(1), "Group 1 mean");
            addStd(0, themeTraceColor(0));
            addStd(1, themeTraceColor(1));
            finishTab("Mean");
            if (show_diff && r.n[0] > 0 && r.n[1] > 0) {
                std::vector<float> diff(r.mean[1].size());
                for (size_t i = 0; i < diff.size(); i++) diff[i] = r.mean[1][i] - r.mean[0][i];
                tab = ws.addResultTab(diff, QString("Difference of means (G1 − G0) — G0:%1  G1:%2 of %3")
                                       .arg(r.n[0]).arg(r.n[1]).arg(fname),
                             themeTraceColor(2), "G1 − G0");
                tab->setTraceFilled(0, true);
                finishTab("G1 − G0");
            }
        });
}

const RegisterAnalysis reg([] {
    AnalysisInfo a;
    a.id        = "average";
    a.menu_text = "&Average Trace…";
    a.tooltip   = "Mean of a range of traces (± standard deviation), over all of them or "
                  "per t-test group with the difference of the group means.";
    a.order     = 90;
    a.run       = runAverage;
    return a;
}());

}  // namespace
