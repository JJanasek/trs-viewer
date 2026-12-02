     #pragma once

#include "trs_file.h"
#include "processing.h"
#include "plot_widget.h"
#include "ttest.h"
#include "align.h"
#include "pattern_align.h"
#include "ttest_bivariate.h"
#include "workspace.h"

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

    // Alignment state (populated by "Apply to Main View" or drag-align)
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

// ---------------------------------------------------------------------------
// Tile-aware alignment resolution — see Dataset::align_tile_size above.
// ---------------------------------------------------------------------------

// Result of slicing one tile's plain per-trace shifts + sample window out of
// a (possibly tile-flattened) shifts array — see sliceAlignmentTile()/
// resolveAlignmentTile() in mainwindow.cpp.
struct ResolvedAlignment {
    std::vector<int32_t> shifts;      // plain shifts[local_trace], untiled shape
    int64_t first_sample = 0;         // this tile's (or the whole array's) own window start
    int64_t n_samples    = 0;         // ...and length
};

// Extracts tile_idx's plain per-trace shifts + sample window out of `shifts`.
// Untiled (tile_size <= 0): `shifts` is returned unchanged, with
// first_sample/n_samples taken from fallback_first_sample/fallback_n_samples
// (a dataset's own align_first_sample/align_n_samples, typically). Tiled:
// `shifts` is the flattened shifts[local_trace*n_tiles+tile_idx] array (size
// == num_traces*n_tiles, n_tiles == n_samples_total/tile_size); returns
// tile_idx's own per-trace slice, with first_sample/n_samples set to that
// tile's own [tile_idx*tile_size, +tile_size) window. Malformed/stale tiled
// data (n_tiles<=0, or shifts.size() not divisible by n_tiles) degrades to
// an empty shifts vector — the same "no alignment" fallback every consumer
// already handles — rather than misindexing.
ResolvedAlignment sliceAlignmentTile(const std::vector<int32_t>& shifts,
                                      int32_t tile_size, int64_t n_samples_total,
                                      int32_t tile_idx,
                                      int64_t fallback_first_sample,
                                      int64_t fallback_n_samples);

// Thin Dataset-level wrapper around sliceAlignmentTile() — the form every
// consumer (t-test, export, the baked preview) actually calls.
ResolvedAlignment resolveAlignmentTile(const Dataset& ds, int32_t tile_idx);

// Loops tile_idx over [0, n_samples_total/tile_size), calling alignByPeak/
// alignByXCorr once per tile — unmodified, serially (alignByXCorr already
// parallelises internally via OpenMP; nesting a parallel loop around this
// would oversubscribe) — with ref_first_sample offset by tile_idx*tile_size,
// assembling the per-tile results into one flattened
// out.shifts[local_trace*n_tiles+tile_idx] array (out.scores likewise, for
// XCorr). Requires file->header().num_samples % tile_size == 0 (clear error
// otherwise). progress is called with combined
// (tile_idx*num_traces+done, n_tiles*num_traces) so it spans the whole run;
// returns false (with error set) and leaves `out` untouched — not partially
// filled — on cancellation or a per-tile failure.
bool runTiledAlignment(
    TrsFile* file, const std::vector<std::shared_ptr<ITransform>>& pipeline,
    int32_t first_trace, int32_t num_traces, int32_t ref_trace_offset,
    int32_t ref_trace_count,
    int64_t ref_first_sample, int64_t ref_num_samples, int32_t search_half,
    int32_t tile_size, bool is_peak, bool peak_use_abs, float min_correlation,
    AlignResult& out, AlignProgress progress, std::string& error);

struct CpaResult;
struct BitScanResult;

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

    // Last directory used for a kind of file ("npy", "export", …), so file
    // dialogs reopen where the user was. Public for result windows built by
    // free functions.
    static QString recentDir(const QString& key);
    static void    updateRecentDir(const QString& key, const QString& file_path);

    // Runs an analysis from the analysis registry (analysis_registry.h), as
    // its Analyze menu entry does.
    void runAnalysis(const QString& id);

    // --- Workspace (workspace.h) ---
    QWidget* window() override { return this; }
    TraceSource activeTraces() const override;
    bool returnToFile(const std::shared_ptr<TrsFile>& file, QWidget* parent) override;
    int submitJob(const QString& title, std::function<bool(JobContext&)> work,
                  std::function<void(bool)> on_done) override;
    PlotWidget* addResultTab(const std::vector<float>& result, const QString& title,
                             const QColor& color, const QString& trace_label) override;
    void setResultToolbar(QWidget* toolbar) override;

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
    void onExportTrs();
    void onRunTTest();
    void onCropEdit();
    void onRunXCorr();
    void onAlignTraces();
    void onLoadNpyTTest();
    void onLoadNpyHeatmap();
    void onLoadSpectrumNpz();
    void onOpenNpyTraces();
    void onExportNpy();
    void onExportNpz();
    void onRunCpa();
    void onRunSpectralLeakage();
    void onRunFFT();
    void onRunAverage();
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
    // A new stage of transform-registry entry `id`, with its parameter dialog;
    // nullptr when cancelled. params_out (if given) receives the parameters, as
    // a chain step stores them.
    std::shared_ptr<ITransform> createTransformById(const QString& id,
                                                    QJsonObject* params_out = nullptr);
    // The built-in stages' own editors, by their original number
    // (TransformInfo::legacy_index).
    std::shared_ptr<ITransform> createTransform(int legacy_index);
    // Split out of createTransform()'s switch because, unlike the other
    // stages, these two are configured in real frequency units and so need
    // the sample-rate plumbing (and, for excision, a band table) that would
    // otherwise bloat that switch past reading.
    std::shared_ptr<ITransform> createHarmonicNotchTransform();
    std::shared_ptr<ITransform> createSpectralExciseTransform(
        const std::vector<SpectralBand>& initial = {});
    std::shared_ptr<ITransform> createPeriodicSubtractTransform();
    std::shared_ptr<ITransform> createDemodulateTransform();

    // Narrowband-line detection over an averaged spectrum, launched from the
    // FFT result window. Detection has to come before removal: notching an
    // assumed harmonic comb can delete leakage just as easily as interference,
    // so this reports what is measurably there and hands the chosen lines to
    // createSpectralExciseTransform().
    //
    // spec is the displayed spectrum (dB or linear per spec_is_db); fft_in_n
    // is the transform length behind it, needed to turn bins into Hz; fs_hz is
    // 0 when the sample rate is unknown, in which case bins are shown raw.
    void showSpectralLineDialog(QWidget* parent, PlotWidget* pw,
                                 std::shared_ptr<std::vector<float>> spec,
                                 bool spec_is_db, int64_t fft_in_n, double fs_hz);


    // An FFT Spectrum result, kept by its tab for the tools on its toolbar.
    struct FftResultInfo {
        std::shared_ptr<std::vector<float>> spectrum;    // the curve shown
        std::vector<float> spec_min, spec_max;           // envelope; empty = none
        std::vector<float> mean_trace;                   // average of the processed traces
        bool    of_mean = true;      // spectrum of mean_trace (else the average of spectra)
        int64_t n_traces = 0;        // traces that went in
        // How the traces were read, so a single one can be read again.
        std::shared_ptr<TrsFile> file;
        std::vector<std::shared_ptr<ITransform>> pipeline;
        std::vector<int32_t> shifts;                     // empty = unaligned
        int32_t shifts_first = 0;
        int64_t read_lo = 0, read_hi = 0;
        int32_t first = 0, count = 0;
        int64_t s_first = 0, raw_ns = 0;
        int64_t win_n = 0, fft_in_n = 0;                 // samples, and FFT length (padded)
        int     window_mode = 1, out_mode = 1;           // as in the dialog's combos
        QString window_name;
        double  fs_hz = 0.0;                             // 0 = unknown
        double  x_per_bin = 1.0;                         // axis units per bin
        QString x_label, x_unit;                         // x_unit empty: bins
    };
    void showFftResult(std::shared_ptr<FftResultInfo> info);
    // Remove frequency bands picked on the spectrum (drawn or typed) and show
    // the inverse FFT of the average trace, or of one trace, without them;
    // or add them to the pipeline as a Spectral Excise step.
    void showRemoveFrequenciesDialog(PlotWidget* pw, std::shared_ptr<const FftResultInfo> info);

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
    void onPatternEditor();
    void refreshPatternBands(Dataset& ds);
    void openNpyTraces(const QString& path);
    // A CPA run as configured in onRunCpa()'s dialog.
    struct CpaRun {
        std::shared_ptr<TrsFile> file;
        std::vector<std::shared_ptr<ITransform>> pipeline;
        int32_t first = 0, count = 0;      // traces
        int64_t s_first = 0, s_count = 0;  // raw samples (0 = to the end)
        int32_t M = 256;
        std::vector<int32_t> shifts;       // per trace of the run; empty = none
        QString model_code;                // what the model editor starts from; empty = its template
        int32_t outside_alignment = 0;     // traces left out: not covered by the alignment
    };
    void runCpa(const CpaRun& run);
    // The t-test on every bit of a label: heatmap, table, saving.
    void showBitScanResult(std::shared_ptr<BitScanResult> result, const QString& label,
                           int64_t col0, const QString& fname);
    void showCpaResult(std::shared_ptr<CpaResult> result, int64_t col0);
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

    // Re-applies the *current* pipeline to a tab's stored alignment (shifts +
    // window) and redraws it. Called whenever the pipeline changes on a tab
    // that is showing a static baked-in alignment result (plot_file_backed
    // == false, e.g. after Align Traces -> Apply to Main View) so pipeline
    // edits keep taking visible effect there instead of freezing at whatever
    // the pipeline was when alignment was applied. No-op for file-backed or
    // unaligned/result tabs.
    void rebakeAlignedView();

    // Builds and shows the Align Traces dialog — the actual implementation
    // behind the onAlignTraces() slot. Split out so the Chain Editor's
    // "Align Traces…" add-step action can open the very same interactive
    // dialog (drag-on-plot region, Run, results table) instead of a blind
    // parameter form: pass a non-null onAddToChain and "Apply to Main View"
    // additionally captures its just-used parameters into a ChainStep and
    // hands it to the callback, on top of its normal behavior. Passing
    // nullptr (the plain onAlignTraces() case) leaves that button unchanged.
    void showAlignDialog(std::function<void(const ChainStep&)> onAddToChain = nullptr);

    // Reads `shifts` into `count` (up to `max_display`) baked, aligned
    // traces on `pw` — raw sample window per shifts[i]/output_mode
    // (0=avg-pad,1=zero-pad,2=crop), pipeline applied same as the rest of
    // the app. base_sample/window_len (default 0/0, meaning "the whole
    // trace") bound both the output window and the raw read: 0 for
    // window_len means h.num_samples, otherwise the read is clamped to
    // [base_sample, base_sample+window_len) instead of the whole file — so
    // a tile's own bounds, passed by a tiled caller, stop a large shift from
    // pulling in a neighboring tile's samples. "Crop to common range"
    // (output_mode==2) is only honored when base_sample==0 and
    // window_len==h.num_samples (untiled); a tiled caller requesting it
    // silently falls back to the tile's own window instead. Shared by Align
    // Traces' "Show in New Window"/"Apply to Main View" and the Chain
    // "Align" step. Returns false (and shows a warning on msg_parent) if
    // crop mode leaves no common range, or the user declines a
    // large-allocation warning.
    bool buildAlignedTraces(PlotWidget* pw, const std::vector<int32_t>& shifts,
                             int32_t first_tr, int output_mode, int max_display,
                             QWidget* msg_parent,
                             int64_t base_sample = 0, int64_t window_len = 0);

    // Commits an already-computed, possibly tile-flattened shifts vector as
    // the active dataset's alignment (saveSnapshot + align_first_trace/
    // align_shifts/align_tile_size/align_baked_tile) and bakes a
    // NUM_COLORS-trace preview of tile_idx into the main plot — exactly what
    // Align Traces' "Apply to Main View" button does, factored out so the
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

    // Builds and shows the Welch t-test configuration dialog — the actual
    // implementation behind the onRunTTest() slot, split out the same way
    // showAlignDialog() is: a non-null onAddToChain adds an "Add to Chain"
    // checkbox that, alongside running the t-test as normal, captures the
    // just-used parameters into a ChainStep for the Chain Editor.
    void showTTestDialog(std::function<void(const ChainStep&)> onAddToChain = nullptr);

    // The parallelised accumulation + Welch computation core of the t-test,
    // shared by showTTestDialog() and the Chain "Run T-test" step. shifts
    // empty => no alignment; when non-empty, shifts[i] applies to absolute
    // trace index (shifts_first_trace + i) — eff_first need not equal
    // shifts_first_trace, so the shift can be applied to any subset of the
    // aligned traces, not just the whole aligned range starting at trace 0
    // of the window. Traces whose absolute index falls outside
    // [shifts_first_trace, shifts_first_trace + shifts.size()) are excluded
    // (counted alongside kAlignDiscardShift-marked ones), not run unshifted.
    // read_lo/read_hi bound the shift-adjusted raw-sample read — [0,
    // h.num_samples) untiled, one tile's own [tile_idx*tile_size,
    // +tile_size) when tiled, so a shift large enough to push the read past
    // a tile's own edge zero-pads there instead of silently pulling in a
    // neighboring tile's samples. abs_value reports |t| instead of the
    // signed t-statistic (each sample rectified after acc.compute()
    // succeeds). Returns false (with err set — "Cancelled." on user cancel,
    // empty on a declined memory warning) on failure.

    // Opens a new result tab with the full interactive t-test view (threshold
    // line, Calc TH, Style, Export PDF/PNG/NPY/TRS, trim controls) from an
    // already-computed result — the second half of showTTestDialog(), shared
    // with the Chain "Run T-test" step so a chain-driven run gets the same
    // rich result tab as running it from the menu. abs_value should match
    // what was passed to computeTTest(): it pre-checks "One-sided (+)" and
    // labels the tab/axis "|t|-value", since the negative threshold half is
    // meaningless once every value has been rectified to non-negative.
    // df_override / bands / title: used for pattern runs, whose result is
    // several patterns' curves joined side by side (see showTTestDialog).
    void buildTTestResultTab(const std::shared_ptr<TTestAccumulator>& acc_ptr,
                              std::vector<float> tstat, int64_t n0, int64_t n1,
                              int32_t eff_count, bool abs_value,
                              const std::vector<double>* df_override = nullptr,
                              const std::vector<PlotWidget::PatternBand>& bands = {},
                              const QString& title_override = {},
                              const QString& value_label_override = {});
    // Live t-test: a result tab that shows intermediate t-curves and the
    // max|t|-vs-traces history while the job runs. See ttest_run.h.
    void showLagResult(const LagResult& r, const BivariateWindow& w,
                       const std::vector<std::shared_ptr<ITransform>>& pipeline,
                       const std::shared_ptr<TrsFile>& file, const QString& file_name,
                       int32_t trace_count, bool abs_value, bool sanity);
    void showBivariateResult(const BivariateResult& r, const BivariateWindow& a,
                             const BivariateWindow& b,
                             const std::vector<std::shared_ptr<ITransform>>& pipeline,
                             const QString& file_name, bool sanity);
    void showPatternTTestResult(const std::vector<Pattern>& pats,
                                const std::vector<std::shared_ptr<TTestAccumulator>>& accs,
                                std::vector<std::vector<float>> ts,
                                const std::vector<std::vector<float>>& t1s,
                                const std::vector<int64_t>& n0s, const std::vector<int64_t>& n1s,
                                int32_t count, bool abs_value, const QString& run_kind,
                                bool show_first);
    bool runAlignPatternsChainStep(const ChainStep& step, QWidget* msg_parent, QString& err);
    std::shared_ptr<LiveTTestView> createLiveTTestTab(const QString& title, int32_t total,
                                                       bool abs_value,
                                                       const std::shared_ptr<TTestLive>& live);
    void applyLiveTTestSnapshot(LiveTTestView& v,
                                const std::shared_ptr<const LiveTTestSnapshot>& snap);

    // Chain "Run T-test" step: resolves the step's trace range (the last
    // alignment's range if use_last_alignment and one exists, else the
    // step's own first_trace/trace_count), then calls computeTTest() +
    // buildTTestResultTab(). Returns false (with err set) on failure.
    bool runTTestChainStep(const ChainStep& step, QWidget* msg_parent, QString& err);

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
    QPointer<QDialog> pattern_dlg_;              // Process › Patterns (one at a time)
    int           theme_idx_        = 2;         // ThemeChoice: 0 dark, 1 light, 2 system; persisted
    QButtonGroup* mode_group_       = nullptr;

    static constexpr int NUM_COLORS = 8;
};
