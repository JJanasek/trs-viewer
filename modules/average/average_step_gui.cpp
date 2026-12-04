// Chain step "Average Trace": the mean of a range of traces, as the pipeline
// (and optionally the last alignment) leaves them, in a result tab. The
// example of a module's chain step (inc/chain_step_registry.h).

#include "chain_step_registry.h"
#include "gui_common.h"
#include "param_dialog.h"
#include "plot_widget.h"
#include "theme.h"
#include "transform_registry.h"
#include "ttest_run.h"

#include <QApplication>
#include <QProgressDialog>

#include <algorithm>

namespace {

const std::vector<ParamSpec>& specs() {
    static const std::vector<ParamSpec> s = {
        ParamSpec::integer("first", "First trace:", 0, 0, 2147483647),
        ParamSpec::integer("count", "Traces:", 0, 0, 2147483647, "0 = to the end of the file."),
        ParamSpec::boolean("use_alignment", "Apply last alignment shifts", true,
                           "As aligned when the step runs, if the tab has an alignment then."),
    };
    return s;
}

bool editAverageStep(Workspace&, QWidget* parent, QJsonObject& params) {
    return editParams(parent, "Average Trace", "The mean of these traces, in a result tab.",
                      specs(), params);
}

QString averageStepSummary(const QJsonObject& params) {
    const int64_t count = paramInt(params, "count", 0);
    return QString("Average Trace — %1 from %2%3")
        .arg(count > 0 ? QString("%1 traces").arg(count) : QString("every trace"))
        .arg(paramInt(params, "first", 0))
        .arg(paramBool(params, "use_alignment", true) ? QString(", aligned") : QString());
}

bool runAverageStep(Workspace& ws, const QJsonObject& params, QWidget* parent, QString& err) {
    const TraceSource src = ws.activeTraces();
    if (!src.file) { err = "No file loaded."; return false; }
    const TrsHeader& h = src.file->header();
    const int32_t first = static_cast<int32_t>(paramInt(params, "first", 0));
    if (first >= h.num_traces) {
        err = QString("First trace %1 is past the end of the file (%2 traces).").arg(first).arg(h.num_traces);
        return false;
    }
    const int64_t asked = paramInt(params, "count", 0);
    const int32_t count = static_cast<int32_t>(
        std::min<int64_t>(asked > 0 ? asked : h.num_traces, h.num_traces - first));

    // The alignment as the Average Trace dialog uses it: the tile shown, when
    // it is tiled.
    const bool aligned = paramBool(params, "use_alignment", true) && src.alignment.present();
    const ResolvedAlignment resolved = src.alignment.tile(src.alignment.baked_tile, h.num_samples);
    const std::vector<int32_t> shifts = aligned ? resolved.shifts : std::vector<int32_t>{};
    const bool tiled = aligned && src.alignment.tiled();
    const int64_t read_lo = tiled ? resolved.first_sample : 0;
    const int64_t read_hi = tiled ? resolved.first_sample + resolved.n_samples : h.num_samples;

    {
        // The same memory check as the dialog, before anything is allocated,
        // with the workers this synchronous run will use.
        const int64_t raw_ns = h.num_samples;
        const int64_t eff = processedCountForRaw(src.pipeline, raw_ns);
        const int64_t per_group = eff * (2 * 8 + 6 * 4);
        if (!confirmMemory(parent, estimateTTestBytes(raw_ns, eff, 1, ttestWorkers(count),
                                                      peakCountForRaw(src.pipeline, raw_ns)) + per_group,
                           "The average")) {
            err = "Not enough memory for the average.";
            return false;
        }
    }

    QProgressDialog prog("Averaging traces…", "Cancel", 0, 100, parent);
    prog.setWindowModality(Qt::WindowModal);
    prog.setMinimumDuration(300);
    MeanTraceResult r;
    QString warn;
    const bool ok = computeMeanTraces(src.file.get(), src.pipeline, first, count, 0, 0, GroupBy(),
                                      shifts, src.alignment.first_trace, read_lo, read_hi,
                                      [&prog](int64_t done, int64_t total) {
                                          prog.setValue(total > 0 ? static_cast<int>(100 * done / total) : 0);
                                          QApplication::processEvents();
                                          return !prog.wasCanceled();
                                      },
                                      r, warn, err);
    prog.close();
    if (!ok) {
        if (err.isEmpty()) err = "Cancelled.";
        return false;
    }
    const int g = r.n[0] > 0 ? 0 : 1;
    if (r.n[g] == 0 || r.mean[g].empty()) { err = "No trace to average."; return false; }

    PlotWidget* tab = ws.addResultTab(r.mean[g], QString("Average of %1 traces — %2").arg(r.n[g]).arg(src.name),
                                      themeTraceColor(0), "Mean");
    if (tab) {
        tab->setAxisLabels("Sample Index", "Mean");
        if (keepsSamplePositions(src.pipeline)) tab->setAxisMeta(fileSampleInterval(h), 0);
        tab->resetView();
    }
    return true;
}

const RegisterChainStep reg([] {
    ChainStepInfo s;
    s.id        = "average";
    s.menu_text = "Average Trace…";
    s.order     = 100;
    s.edit      = editAverageStep;
    s.summary   = averageStepSummary;
    s.run       = runAverageStep;
    return s;
}());

}  // namespace
