#pragma once

// ---------------------------------------------------------------------------
// Workspace: what an analysis sees of the app.
//
// An analysis that lives outside the main window (a GUI module,
// docs/modules.md) gets a Workspace& and nothing else. Through it, it reads
// the active trace file, runs its work as a background job, and shows the
// result in a new tab. The main window implements it.
//
// The usual shape of an analysis:
//
//     TraceSource src = ws.activeTraces();           // what to analyse
//     if (!src.file) { ...tell the user...; return; }
//     ...configuration dialog...
//     if (!ws.returnToFile(src.file, ws.window())) return;
//     src = ws.activeTraces();                       // the pipeline as it is now
//     ws.submitJob(title,
//         [=](JobContext& ctx) { ...compute, no widgets... },
//         [=, &ws](bool ok)    { ...ws.addResultTab(...)... });
//
// Everything here is for the GUI thread. The work function of submitJob()
// runs on a worker thread and must only use what it captured: see
// job_manager.h.
// ---------------------------------------------------------------------------

#include "alignment_state.h"
#include "pattern_align.h"
#include "job_manager.h"
#include "processing.h"
#include "trs_file.h"

#include <QColor>
#include <QJsonObject>
#include <QString>

#include <functional>
#include <memory>
#include <vector>

class PlotWidget;
class QWidget;

// How many distinct trace colours a plot has; they repeat past that many
// traces, so it is the usual number of traces to show at once.
constexpr int kTraceColours = 8;

// The traces of the active tab, as a job can keep them: the file by
// shared_ptr, so closing its tab unmaps nothing under a running job, and the
// pipeline as clones, so later edits don't change what the job computes.
struct TraceSource {
    std::shared_ptr<TrsFile>                 file;      // null: no trace file is active
    std::vector<std::shared_ptr<ITransform>> pipeline;  // clones, in order
    // The tab's own stage objects, for describing the pipeline, measuring it
    // (transformedCount) and noticing an edit by comparing with an earlier
    // copy. Never apply() these: `pipeline` is the copy to run.
    std::vector<std::shared_ptr<ITransform>> stages;
    // The pipeline the tab's patterns were last aligned on (its own stage
    // objects, as `stages`); what pattern alignment uses when `stages` is empty.
    std::vector<std::shared_ptr<ITransform>> pattern_stages;
    // The first trace loaded into the tab's plot.
    int32_t loaded_first_trace = 0;
    QString                                  name;      // the tab's title
    TraceAlignment                           alignment; // the tab's stored alignment, if any
};

class Workspace {
public:
    virtual ~Workspace() = default;

    // The main window: the parent for dialogs and message boxes.
    virtual QWidget* window() = 0;

    // The active tab's traces. `file` is null when no tab is open or the
    // active one holds a result instead of a trace file.
    virtual TraceSource activeTraces() const = 0;

    // Threads the next submitted job would get: for sizing a memory estimate
    // before deciding to submit.
    virtual int plannedThreadBudget() const = 0;

    // After a dialog, during which a job's result tab may have become the
    // active one: makes the tab of `file` active again. False, after telling
    // the user, if that tab has been closed meanwhile.
    virtual bool returnToFile(const std::shared_ptr<TrsFile>& file, QWidget* parent) = 0;

    // Runs work() on a worker thread, then on_done(ok) on the GUI thread, ok
    // being work()'s return value. The job shows in the Jobs dock with its
    // progress (ctx.setProgress) and can be cancelled there (ctx.cancelled).
    // Returns the job's id.
    virtual int submitJob(const QString& title, std::function<bool(JobContext&)> work,
                          std::function<void(bool)> on_done) = 0;

    // Opens a new tab showing a curve and makes it the active tab. Returns
    // its plot, for axis labels, thresholds and so on.
    virtual PlotWidget* addResultTab(const std::vector<float>& curve, const QString& title,
                                     const QColor& color, const QString& trace_label) = 0;

    // Opens a new tab showing `view` (a matrix, a table of results: anything
    // that isn't curves) and makes it the active tab. Takes ownership; the
    // view goes when its tab is closed. Use showResultView() (result_view.h)
    // where there is no Workspace at hand.
    virtual void addResultView(QWidget* view, const QString& title) = 0;

    // The plot of the active tab: a trace file's, for selecting a range on
    // it, or a result's. Never null (an empty placeholder when no tab is open).
    virtual PlotWidget* activePlot() = 0;

    // The first trace the active tab is showing (the side panel's "First
    // trace"): a starting point for a dialog that asks for one trace.
    virtual int shownFirstTrace() const = 0;

    // A message in the window's status bar for `ms` milliseconds.
    virtual void showStatus(const QString& text, int ms) = 0;

    // The active tab's patterns (pattern_align.h); empty for a result tab.
    virtual std::vector<Pattern> activePatterns() const = 0;

    // What activeTraces() would give for the trace tab showing `file`, active
    // or not; file == nullptr in the result if no tab shows it.
    virtual TraceSource tracesOf(const std::shared_ptr<TrsFile>& file) const = 0;

    // Asks a job started with submitJob() to stop.
    virtual void cancelJob(int id) = 0;

    // The main toolbar's plot modes (Pan, Measure, Zoom, …), for a tool that
    // brings a mode of its own: clearPlotMode() unchecks them while the tool's
    // mode is on, resetPlotMode() goes back to Pan, and fn runs (while
    // `context` lives) whenever the user picks one of the toolbar's modes.
    virtual void clearPlotMode() = 0;
    virtual void resetPlotMode() = 0;
    virtual void onPlotModeChosen(QObject* context, std::function<void()> fn) = 0;

    // How many traces the active tab is showing (the side panel's "Count").
    virtual int shownTraceCount() const = 0;

    // Draws the active tab's traces, shifted as `alignment` says (its shifts
    // and the samples to read: one tile's, for a tiled alignment), into `plot`
    // (the tab's own or another), at most max_traces of them, through the
    // tab's pipeline. shifts[i] belongs to trace first_trace + i; output_mode
    // as in applyAlignment(). On success alignment's window is what was drawn
    // (narrower after a crop). False if nothing was drawn (the user was told
    // on `parent`).
    virtual bool drawAlignedTraces(PlotWidget* plot, ResolvedAlignment& alignment,
                                   int32_t first_trace, int output_mode, int max_traces,
                                   QWidget* parent) = 0;

    // Makes `shifts` the active tab's alignment (undoable) and redraws its
    // traces aligned. shifts[i] belongs to trace first_trace + i; with
    // tile_size > 0 there is one shift per (trace, tile) and tile_idx is the
    // tile to show. output_mode: 0 = pad with the average, 1 = pad with zero,
    // 2 = crop. False with err set on failure; `parent` is for its questions.
    virtual bool applyAlignment(const std::vector<int32_t>& shifts, int32_t first_trace,
                                int output_mode, int32_t tile_size, int32_t tile_idx,
                                QWidget* parent, QString& err) = 0;

    // File pickers that can be moved apart from the window (movable_dialog.h).
    // Opened with a trace tab active, they go back to it before returning the
    // path, as returnToFile() does; empty if cancelled or the tab is gone.
    virtual QString pickOpenFile(QWidget* parent, const QString& caption, const QString& dir,
                                 const QString& filter) = 0;
    virtual QString pickSaveFile(QWidget* parent, const QString& caption, const QString& dir,
                                 const QString& filter) = 0;

    // fn runs (while `context` lives) whenever a tab's pipeline list is
    // rebuilt: compare TraceSource::stages to see whether yours changed.
    virtual void onPipelineChanged(QObject* context, std::function<void()> fn) = 0;

    // --- Changing a tab (the Pattern editor, modules/patterns) ---
    // The patterns of the trace tab that shows `file`: the tab's own list, to
    // read and to change in place. nullptr if no tab shows the file. The
    // pointer is good until a tab is opened, closed or undone: ask again at
    // each use, and call patternsChanged() after a change.
    virtual std::vector<Pattern>* patternsOf(const std::shared_ptr<TrsFile>& file) = 0;
    // Redraws that tab's pattern bands from its list.
    virtual void patternsChanged(const std::shared_ptr<TrsFile>& file) = 0;
    // That tab's plot (nullptr if no tab shows the file).
    virtual PlotWidget* plotOf(const std::shared_ptr<TrsFile>& file) = 0;
    // Records the pipeline that tab's patterns were aligned on (TraceSource::pattern_stages).
    virtual void setPatternPipeline(const std::shared_ptr<TrsFile>& file,
                                    const std::vector<std::shared_ptr<ITransform>>& pipeline) = 0;
    // Makes the active tab's state as it is now a point Undo goes back to.
    // Call it before changing the tab.
    virtual void saveUndoPoint() = 0;
    // Updates the window's indicators of the active tab's state (aligned,
    // patterns, pipeline) after a change.
    virtual void refreshStateIndicators() = 0;
    // Removes every stage from the active tab's pipeline and reloads its traces.
    virtual void clearPipeline() = 0;

    // Makes the tab that owns `plot` the active one. False if no tab does.
    virtual bool activateTabOf(PlotWidget* plot) = 0;

    // Makes the tab of trace file `file` the active one. False, silently, if
    // it has been closed (returnToFile() is the one that tells the user).
    virtual bool activateTraceTab(const std::shared_ptr<TrsFile>& file) = 0;

    // Opens the trace file at `path` in a new tab, as File › Open does (its
    // errors are shown to the user).
    virtual void openTracePath(const QString& path) = 0;

    // Opens the editor of pipeline stage `id` (transform_registry.h) and, if
    // the user accepts, appends the stage to the active trace tab's pipeline.
    // `initial` seeds the editor where it supports that: "spectral_excise"
    // takes its "bands". False when cancelled or no trace tab is active.
    virtual bool addStageWithEditor(const QString& id, const QJsonObject& initial) = 0;

    // Puts a row of controls above the plot of the active tab: the result's
    // own buttons (export, options). Takes ownership of the widget.
    virtual void setResultToolbar(QWidget* toolbar) = 0;
};
