     #pragma once

#include "trs_file.h"
#include "processing.h"
#include "plot_widget.h"
#include "ttest.h"
#include "align.h"
#include "pattern_align.h"
#include "ttest_bivariate.h"
#include "workspace.h"
#include "alignment_state.h"

#include <QElapsedTimer>
#include <QJsonObject>
#include <QButtonGroup>
#include <QMenu>
#include <QComboBox>
#include <QLabel>
#include <QListWidget>
#include <QMainWindow>
#include <QPointer>
#include <QPushButton>
#include <QDialog>
#include <QSpinBox>
#include <QTabBar>

#include <deque>
#include <map>
#include <functional>
#include <memory>
#include <vector>

class QVBoxLayout;
class QDockWidget;
class QProgressBar;
class JobManager;
struct ChainStep;
struct TTestLive;
struct LiveTTestSnapshot;
struct LiveTTestView;

// ---------------------------------------------------------------------------
// Snapshot of mutable per-dataset state, used for undo.
// ---------------------------------------------------------------------------
struct DatasetSnapshot {
    std::vector<std::shared_ptr<ITransform>> pipeline; // each is clone()'d
    std::vector<int32_t> align_shifts;
    int32_t align_first_trace  = 0;
    int64_t align_first_sample = 0;
    int64_t align_n_samples    = 0;
    int32_t align_tile_size    = 0;
    int32_t align_baked_tile   = 0;
    std::vector<Pattern> patterns;
    std::vector<std::shared_ptr<ITransform>> pattern_pipeline;
    PlotViewState view;
};

// ---------------------------------------------------------------------------
// Per-file state bundle.  MainWindow keeps a vector of these.
// ---------------------------------------------------------------------------
struct Dataset {
    // shared_ptr, not unique_ptr: a background analysis job holds its own
    // reference to the file it is reading, so closing the tab (or the whole
    // dataset going away) while that job is still running unmaps nothing out
    // from under it — the file simply outlives the Dataset until the last
    // job using it finishes. See AnalysisJob in mainwindow.cpp.
    std::shared_ptr<TrsFile>                  file;
    std::vector<std::shared_ptr<ITransform>>  pipeline;
    QString                                   display_name;

    // True for a tab holding a derived result (t-test/SNR/... curve) rather
    // than a real trace file — file is null, and most file-dependent menu
    // actions refuse to run against it.
    bool                 is_result          = false;

    // This tab's own, persistent plot — every tab gets one so several can
    // be shown at once when tiled (see MainWindow::tiled_).
    PlotWidget*          plot_widget        = nullptr;

    // Optional analysis-specific toolbar (t-test/SNR/... controls) shown
    // above plot_widget when this tab holds a derived result.
    QWidget*             extra_toolbar      = nullptr;

    // A result that is more than curves (a matrix, CPA's guesses): its own
    // widget, shown instead of plot_widget (which stays, hidden, so the
    // plot actions always have a target). Owned by the tab.
    QWidget*             view               = nullptr;

    // Alignment state (populated by "Use Alignment for This Dataset" or drag-align)
    std::vector<int32_t> align_shifts;
    int32_t              align_first_trace  = 0;
    int64_t              align_first_sample = 0;
    int64_t              align_n_samples    = 0;
    // 0 = untiled (align_shifts[local_trace], today's exact behavior).
    // >0 = each trace is num_samples/align_tile_size independent tiles,
    // align_shifts[local_trace*n_tiles+tile_idx] — see resolveAlignmentTile().
    int32_t              align_tile_size    = 0;
    // Which tile the current baked preview (align_shifts + "Apply to Main
    // View") represents; used by rebakeAlignedView() on later pipeline
    // edits. Ignored untiled.
    int32_t              align_baked_tile   = 0;

    // Pattern alignment (Process › Patterns): named regions, each aligned on
    // its own; only the per-trace shifts are kept. See pattern_align.h.
    std::vector<Pattern> patterns;
    // The pipeline the patterns are aligned on (e.g. a Window Resample),
    // kept after the view's pipeline is cleared so re-aligning a pattern
    // later still runs on the reduced signal instead of the raw traces.
    std::vector<std::shared_ptr<ITransform>> pattern_pipeline;

    // Plot state
    int32_t              plot_first_trace   = 0;
    bool                 plot_file_backed   = false;

    // Undo stack (most-recent first); capped at kMaxUndo
    std::deque<DatasetSnapshot> undo_stack;
    static constexpr int kMaxUndo = 50;
};

// Tile-aware alignment resolution: ResolvedAlignment and sliceAlignmentTile()
// are in alignment_state.h. See Dataset::align_tile_size above.

// Thin Dataset-level wrapper around sliceAlignmentTile() — the form every
// consumer (t-test, export, the baked preview) actually calls.
ResolvedAlignment resolveAlignmentTile(const Dataset& ds, int32_t tile_idx);

struct CpaResult;
struct BitScanResult;

struct FileFormatInfo;

class MainWindow : public QMainWindow, public Workspace {
    Q_OBJECT
    // The GUI soak test (tests/gui_soak.cpp) drives the private slots and
    // inspects the state directly.
    friend struct GuiTestAccess;
public:
    explicit MainWindow(QWidget* parent = nullptr);
    ~MainWindow() override;

    // A .trs file, or a .trslist (several files as one set).
    void openFile(const QString& path);
    // Opens by extension: .npy/.npz as a trace matrix, anything else as TRS.
    void openAnyFile(const QString& path);

    // Runs an analysis from the analysis registry (analysis_registry.h), as
    // its Analyze menu entry does.
    void runAnalysis(const QString& id);

    // --- Workspace (workspace.h) ---
    QWidget* window() override { return this; }
    TraceSource activeTraces() const override;
    int plannedThreadBudget() const override;
    bool returnToFile(const std::shared_ptr<TrsFile>& file, QWidget* parent) override;
    int submitJob(const QString& title, std::function<bool(JobContext&)> work,
                  std::function<void(bool)> on_done) override;
    PlotWidget* addResultTab(const std::vector<float>& result, const QString& title,
                             const QColor& color, const QString& trace_label) override;
    void addResultView(QWidget* view, const QString& title) override;
    void setResultToolbar(QWidget* toolbar) override;
    PlotWidget* activePlot() override { return plotWidget(); }
    int shownFirstTrace() const override { return spin_first_->value(); }
    int shownTraceCount() const override { return spin_count_->value(); }
    bool drawAlignedTraces(PlotWidget* plot, ResolvedAlignment& alignment, int32_t first_trace,
                           int output_mode, int max_traces, QWidget* parent) override {
        return buildAlignedTraces(plot, alignment, first_trace, output_mode, max_traces, parent);
    }
    QString pickOpenFile(QWidget* parent, const QString& caption, const QString& dir,
                         const QString& filter) override;
    QString pickSaveFile(QWidget* parent, const QString& caption, const QString& dir,
                         const QString& filter) override;
    void onPipelineChanged(QObject* context, std::function<void()> fn) override;
    std::vector<Pattern>* patternsOf(const std::shared_ptr<TrsFile>& file) override;
    void patternsChanged(const std::shared_ptr<TrsFile>& file) override;
    PlotWidget* plotOf(const std::shared_ptr<TrsFile>& file) override;
    void setPatternPipeline(const std::shared_ptr<TrsFile>& file,
                            const std::vector<std::shared_ptr<ITransform>>& pipeline) override;
    void saveUndoPoint() override { saveSnapshot(); }
    void refreshStateIndicators() override { updateStateIndicators(); }
    void clearPipeline() override;
    bool applyAlignment(const std::vector<int32_t>& shifts, int32_t first_trace, int output_mode,
                        int32_t tile_size, int32_t tile_idx, QWidget* parent, QString& err) override {
        return computeAndStoreAlignment(shifts, first_trace, output_mode, tile_size, tile_idx, parent, err);
    }
    void showStatus(const QString& text, int ms) override;
    std::vector<Pattern> activePatterns() const override;
    TraceSource tracesOf(const std::shared_ptr<TrsFile>& file) const override;
    void cancelJob(int id) override;
    void clearPlotMode() override;
    void resetPlotMode() override { resetInteractionModeToPan(); }
    void onPlotModeChosen(QObject* context, std::function<void()> fn) override;
    bool activateTabOf(PlotWidget* plot) override;
    bool activateTraceTab(const std::shared_ptr<TrsFile>& file) override;
    void openTracePath(const QString& path) override { openFile(path); }
    bool addStageWithEditor(const QString& id, const QJsonObject& initial) override;

signals:
    void pipelineListChanged();

protected:
    // Drop .trs/.npy/.npz files anywhere on the window to open them.
    void dragEnterEvent(QDragEnterEvent* e) override;
    void dropEvent(QDropEvent* e) override;

private slots:
    void onOpenFile();
    void onOpenCombined();
    void onImportTraceSubset();
    void onWarmPageCache();
    void onShowFileDetails();
    void onCloseDataset();
    void onSwitchDataset(int idx);
    void onApplyTraces();
    void onAddTransform();
    void onRemoveTransform();
    void onMoveTransformUp();
    void onMoveTransformDown();
    void onResetView();
    void onViewChanged(int64_t start, int64_t end, int64_t total);
    void onMeasurementUpdated(int64_t s1, double v1,
                               int64_t s2, double v2, bool has_p2);
    void onThemeChanged(int index);
    void onAlignTraces();
    void onLoadNpyHeatmap();
    void onLoadSpectrumNpz();
    void onOpenNpyTraces();
    void onExportFormat(const QString& format_id);
    void onExportDataset();
    void onDragAlignChanged();
    void onUndoAction();
    void onToggleTile(bool on);
    void onTabMoved(int from, int to);
    void onChainEditor();

private:
    void setupMenuBar();
    void updateFileInfo();
    void updateTraceDataDisplay();
    void rebuildTransformList();
    void pipelineChanged(bool prepare = true);
    // A new stage of transform-registry entry `id`, with its own editor
    // (transform_editor.h) or the parameter dialog, starting from `initial`;
    // nullptr when cancelled. params_out (if given) receives the parameters,
    // as a chain step stores them.
    std::shared_ptr<ITransform> createTransformById(const QString& id,
                                                    QJsonObject* params_out = nullptr,
                                                    const QJsonObject& initial = {});
    // File › Export in `fmt`, for every format (file_format.h).
    void exportTraces(const FileFormatInfo& fmt);

    // Shared tail of onAddTransform() — see its definition.
    void addTransformToPipeline(std::shared_ptr<ITransform> tx);
    void saveSnapshot();
    void restoreSnapshot(DatasetSnapshot snap);
    void updateUndoButton();
    void syncViewButtons();
    // Computes the active plot's traces now, with a progress dialog when it
    // takes more than a moment (a long reload or a slow pipeline).
    void preparePlot(const QString& label);   // toolbar toggles follow the active tab's plot
    // Status bar, window title, tab labels and side-panel enablement — all
    // derived from the active dataset's state. Called from updateUndoButton().
    void updateStateIndicators();
    void onDiscardAlignment();
    void refreshPatternBands(Dataset& ds);
    Dataset* datasetOf(const std::shared_ptr<TrsFile>& file);
    // The t-test on every bit of a label: heatmap, table, saving.
    // Shows an opened trace file in a new tab; recent_path (if not empty)
    // goes to Recent files.
    void showTraceSet(std::shared_ptr<TrsFile> f, const QString& display_name,
                      const QString& recent_path);
    // Most-recently-opened files (QSettings "recentFiles"), newest first.
    static QStringList recentFiles();
    void addRecentFile(const QString& path);
    QWidget* buildStartPage();
    void refreshRecentLists();

    // Switches the active plot's interaction mode back to Pan and re-checks
    // the "Pan" toolbar button (unchecking "↔ Align"/Measure/Box Zoom via
    // their shared exclusive QButtonGroup) — called by both "⟳ Reset" and
    // "Load / Refresh"/"Un-apply Shifts" so a leftover Align/Measure/Box
    // Zoom mode from before doesn't silently carry over into the fresh view.
    void resetInteractionModeToPan();

    // Warms a freshly-opened (lazily memory-mapped) file's page cache with a
    // cancellable, byte-progress QProgressDialog. Only shows the dialog if
    // warming actually takes a while (small files finish before the dialog's
    // minimum duration elapses) — cancelling just stops early, the file is
    // already fully usable via on-demand page faults either way.
    void prefetchWithProgress(std::shared_ptr<TrsFile> file, const QString& label);

    // Opens a new tab holding a derived, pre-computed 1-D result (t-test/
    // SNR/... curve) — same mechanism as opening another trace file, just
    // with is_result=true and no backing TrsFile. Generic across analyses.

    // Creates a new, fully-wired PlotWidget for a tab (dataset or result).
    PlotWidget* createPlotWidgetForTab();
    // Arranges tab widgets in the view container: only the active tab's
    // widget when single-view, every tab's widget stacked when tiled_.
    void updateViewLayout();
    void closeDatasetAt(int idx);
    // Finds which dataset owns `pw` (its plot_widget), or -1.
    int  datasetIndexForWidget(PlotWidget* pw) const;
    // If `pw` belongs to a non-active tab, makes it active (side panel only
    // — does not touch any plot's content) so state-changing signals from a
    // tiled, non-selected panel land on the right dataset.
    void activateDatasetForWidget(PlotWidget* pw);
    // After a modal dialog or a nested event loop, during which a job's result
    // tab may have become the active one or tabs been closed: makes the tab of
    // `file` active again so activeDs() is the dataset the dialog was set up
    // for. False, after telling the user, if that file's tab has been closed.
    // A null file (an action on a result tab) needs nothing and returns true.
    // return to that file before handing back the path, as returnToFile does.

    // Re-applies the *current* pipeline to a tab's stored alignment (shifts +
    // window) and redraws it. Called whenever the pipeline changes on a tab
    // that is showing a static baked-in alignment result (plot_file_backed
    // == false, e.g. after Align Traces -> Apply to Main View) so pipeline
    // edits keep taking visible effect there instead of freezing at whatever
    // the pipeline was when alignment was applied. No-op for file-backed or
    // unaligned/result tabs.
    void rebakeAlignedView();
    // The main plot's axis meta (setAxisMeta) for what it shows: the file's
    // traces from raw sample 0, or a baked aligned preview from
    // baked_first_sample (unknown positions when the pipeline resamples).
    void syncMainAxisMeta(Dataset& ds, int64_t baked_first_sample = 0);
    bool requireTraceFile(QWidget* parent, const QString& title);
    bool addAlignedTraces(PlotWidget* pw, TrsFile* file, const Pipeline& pipeline,
                          const std::vector<int32_t>& shifts, int32_t first_tr,
                          int64_t out_start, int64_t out_len, int64_t read_lo, int64_t read_hi,
                          bool avg_pad, int max_traces, const QString& busy_text);


    // Build an aligned preview using the resolved shifts and source window.
    // On success, alignment's window reflects any applied edge crop.
    bool buildAlignedTraces(PlotWidget* pw, ResolvedAlignment& alignment,
                            int32_t first_tr, int output_mode, int max_display,
                            QWidget* msg_parent, bool replace_main_plot = false);

    // Commits an already-computed, possibly tile-flattened shifts vector as
    // the active dataset's alignment (saveSnapshot + align_first_trace/
    // align_shifts/align_tile_size/align_baked_tile) and bakes a
    // NUM_COLORS-trace preview of tile_idx into the main plot — exactly what
    // Align Traces' "Use Alignment for This Dataset" button does, factored out so the
    // Chain "Align" step can reuse it after running alignByPeak/alignByXCorr
    // (or runTiledAlignment) itself. tile_size==0/tile_idx==0 is the untiled
    // case (today's exact behavior). Returns false (with err set) if
    // buildAlignedTraces fails.
    bool computeAndStoreAlignment(const std::vector<int32_t>& shifts, int32_t first_tr,
                                   int output_mode, int32_t tile_size, int32_t tile_idx,
                                   QWidget* msg_parent, QString& err);

    // Executes one Chain step against the active dataset. Returns false
    // (with err set) on failure; the Chain Editor's Run loop stops there.
    bool runChainStep(const ChainStep& step, QWidget* msg_parent, QString& err);

    bool runAlignPatternsChainStep(const ChainStep& step, QWidget* msg_parent, QString& err);

    // --- Background jobs -------------------------------------------------
    // Long analyses run on worker threads via jobs_ so one dataset's t-test
    // (or CPA/SNR/...) doesn't freeze every other tab. refreshJobsDock()
    // mirrors jobs_'s current state into the dock, which shows itself while
    // anything is running and hides again when the last job finishes.
    void refreshJobsDock();

    JobManager*  jobs_      = nullptr;
    QDockWidget* jobs_dock_ = nullptr;
    QVBoxLayout* jobs_rows_ = nullptr;
    struct JobRow { QWidget* row; QProgressBar* bar; QLabel* label; };
    std::map<int, JobRow> job_rows_;

    // Multi-dataset state. A deque: adding a tab (a job's result can arrive
    // inside any dialog's event loop) never moves the others, so a Dataset&
    // or its pipeline held across a dialog stays valid; it also saves copying
    // every dataset, undo stack and all, whenever a vector would regrow.
    std::deque<Dataset>  datasets_;
    int                  active_idx_ = -1;
    bool                 tiled_      = false;

    bool     hasActiveDs() const { return active_idx_ >= 0; }
    Dataset& activeDs()          { return datasets_[static_cast<size_t>(active_idx_)]; }
    const Dataset& activeDs() const { return datasets_[static_cast<size_t>(active_idx_)]; }
    // The active tab when it shows a file's traces (not a result tab).
    bool     hasTraceDs() const { return hasActiveDs() && !activeDs().is_result; }
    // The widget that should currently receive toolbar actions (zoom, mode,
    // reset, ...): the active tab's own widget, or a persistent empty
    // placeholder when no tab is open yet.
    PlotWidget* plotWidget() const {
        return hasActiveDs() ? datasets_[static_cast<size_t>(active_idx_)].plot_widget
                              : placeholder_widget_;
    }

    // Widgets
    PlotWidget*  placeholder_widget_ = nullptr;  // shown only while datasets_ is empty
    QWidget*     view_container_  = nullptr;
    QVBoxLayout* view_layout_     = nullptr;
    QPushButton* btn_tile_        = nullptr;
    QTabBar*     tab_bar_         = nullptr;

    // Side panel
    QLabel*      lbl_file_        = nullptr;
    QLabel*      lbl_info_        = nullptr;
    QPushButton* btn_file_details_ = nullptr;
    QLabel*      lbl_trace_data_  = nullptr;
    QSpinBox*    spin_data_idx_   = nullptr;
    QSpinBox*    spin_first_      = nullptr;
    QSpinBox*    spin_count_      = nullptr;
    QPushButton* btn_apply_       = nullptr;
    QLabel*      lbl_view_        = nullptr;
    QLabel*      lbl_measure_     = nullptr;
    QComboBox*   combo_transform_ = nullptr;
    QListWidget* list_transforms_ = nullptr;
    QPushButton* btn_add_tx_      = nullptr;
    QPushButton* btn_rm_tx_       = nullptr;
    QPushButton* btn_up_tx_       = nullptr;
    QPushButton* btn_dn_tx_       = nullptr;

    // Toolbar (above plot)
    QPushButton*  btn_mode_pan_      = nullptr;
    QPushButton*  btn_mode_measure_  = nullptr;
    QPushButton*  btn_mode_box_zoom_ = nullptr;
    QPushButton*  btn_mode_align_    = nullptr;
    QPushButton*  btn_stack_        = nullptr;
    QPushButton*  btn_zoom_in_       = nullptr;
    QPushButton*  btn_zoom_out_     = nullptr;
    QPushButton*  btn_reset_        = nullptr;
    QPushButton*  btn_undo_         = nullptr;
    QLabel*       lbl_state_        = nullptr;   // status-bar state summary
    // Status-bar progress for work done on the GUI thread (drawing a long
    // reload, a slow pipeline, building aligned traces). showBusy() starts a
    // clock on its first call and shows the bar only after a moment;
    // hideBusy() ends it. Repaints without taking user input meanwhile.
    QLabel*       lbl_busy_         = nullptr;
    QProgressBar* bar_busy_         = nullptr;
    QElapsedTimer busy_clock_;
    qint64 busy_painted_ = -1000;   // busy_clock_ time of the last repaint
    bool          busy_active_      = false;
    void showBusy(const QString& label, int done, int total);
    void hideBusy();
    QWidget*      grp_trace_        = nullptr;   // disabled on result tabs
    QWidget*      grp_pipeline_     = nullptr;   // disabled on result tabs
    QLabel*       lbl_tx_help_      = nullptr;   // help for the selected pipeline stage
    QWidget*      grp_align_        = nullptr;   // alignment + live/baked state
    QLabel*       lbl_align_state_  = nullptr;
    QPushButton*  btn_align_discard_ = nullptr;
    QLabel*       lbl_view_state_   = nullptr;
    QPushButton*  btn_go_live_      = nullptr;
    QWidget*      start_page_       = nullptr;   // shown while no tab is open
    QListWidget*  list_recent_      = nullptr;   // on the start page
    QMenu*        recent_menu_      = nullptr;   // File › Open Recent
    int           theme_idx_        = 2;         // ThemeChoice: 0 dark, 1 light, 2 system; persisted
    QButtonGroup* mode_group_       = nullptr;

    static constexpr int NUM_COLORS = kTraceColours;
};
