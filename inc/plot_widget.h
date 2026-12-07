#pragma once

#include <functional>

#include "trs_file.h"
#include "processing.h"

#include <QColor>
#include <QPoint>
#include <QTimer>
#include "figure.h"
#include <QWidget>
#include <limits>

#include <memory>
#include <vector>

// ---------------------------------------------------------------------------
// Snapshot of the plot's visual state (view window, Y zoom, crop ranges).
// Stored inside DatasetSnapshot for global undo.
// ---------------------------------------------------------------------------
struct PlotViewState {
    int64_t view_start = 0;
    int64_t view_end   = 0;
    float   y_scale    = 1.0f;
    float   sticky_ymin =  std::numeric_limits<float>::infinity();
    float   sticky_ymax = -std::numeric_limits<float>::infinity();
    std::vector<std::pair<int64_t,int64_t>> crop_ranges;
    std::vector<bool> crop_range_is_repeat; // parallel to crop_ranges; see PlotWidget::addCropRange
};

// ---------------------------------------------------------------------------
// Theme
// ---------------------------------------------------------------------------
struct PlotTheme {
    QColor bg_outer;    // widget background outside the plot area
    QColor bg_plot;     // plot area background
    QColor grid;        // grid lines
    QColor border;      // plot border
    QColor axis_text;   // tick labels
    QColor legend_text; // legend text

    static PlotTheme dark();
    static PlotTheme light();
    // Matches the app theme currently applied (see theme.h).
    static PlotTheme current();
};

// ---------------------------------------------------------------------------
// Interaction mode
// ---------------------------------------------------------------------------
enum class InteractionMode {
    Pan,        // left-drag to pan, scroll wheel to zoom (default)
    Measure,    // left-click sets P1 then P2; third click resets
    BoxZoom,    // left-drag to rubber-band zoom
    CropSelect, // left-drag to add a sample range to the crop list
    AlignDrag,  // left-drag a trace left/right to shift it in real time
};

// ---------------------------------------------------------------------------
// Per-trace render cache (rebuilt when view or widget width changes)
// ---------------------------------------------------------------------------
struct TraceCache {
    // Key — what the cache was built for
    int64_t view_start = -1;
    int64_t view_end   = -1;
    int     W          =  0;
    bool    valid      = false;

    // Zoomed-in path (view_len <= W): processed sample array
    std::vector<float> samples;   // length = out_count after pipeline
    int64_t            raw_read = 0;

    // Zoomed-out path (view_len > W): per-pixel min/max aggregates
    std::vector<float> pix_min;
    std::vector<float> pix_max;

    // Data range (no padding), used by computeYRange
    float ymin = 0;
    float ymax = 0;

    // Pipeline steps left out because the view was too long for them
    // (kWholeTraceViewLimit); named in a note on the plot.
    QString skipped;
};

// Pipeline steps that need a whole trace in one call (Spectral Excise, FFT,
// zero-phase filters, ...) are applied to the view only when it holds at
// most this many samples, in one piece; zoomed out further the traces are
// drawn without them, with a note. Applying them to a 62.5M-sample view on
// every repaint froze the window.
constexpr int64_t kWholeTraceViewLimit = 4'000'000;

// ---------------------------------------------------------------------------
// Trace entry
// ---------------------------------------------------------------------------
struct TraceEntry {
    TrsFile*  file      = nullptr;
    int32_t   trace_idx = 0;
    QColor    color;
    QString   label;
    bool      visible   = true;
    bool      filled    = false;  // render as filled min/max band (zoomed-out mode)
    int32_t   shift     = 0;      // sample shift applied during read (AlignDrag)
    // If true, this trace never gets the widget's shared pipeline (see
    // setTransforms()) — for pre-computed derived results (t-test/SNR
    // curves, etc.) added alongside raw traces, which must never be
    // reprocessed by a pipeline meant for raw samples.
    bool      no_pipeline = false;
    std::shared_ptr<std::vector<float>> mem_data; // non-null for in-memory traces
    // mem_data's length when the plot last took it. Callers may edit the
    // vector in place and hand the same pointer back to replaceMemTrace(), so
    // comparing against mem_data->size() would not see a trim or cut.
    size_t    mem_size  = 0;
    std::vector<std::shared_ptr<ITransform>> transforms;
    TraceCache cache;
};

// ---------------------------------------------------------------------------
// Instruction track: a strip under the plot showing what code ran where —
// function calls when zoomed out, single instructions when zoomed in. Built
// by modules/timeline from an emulator's timeline; the plot only draws it.
// Positions are in the plot's own sample units (as setViewRange()).
// ---------------------------------------------------------------------------
struct InstructionTrack {
    struct Span { double start = 0, end = 0; uint32_t row = 0; uint16_t color = 0; };
    std::vector<Span>   instructions;   // sorted by start, not overlapping
    std::vector<Span>   functions;      // one per call, sorted, not overlapping
    std::vector<QColor> palette;        // Span::color indexes it
    // Optional leakage per span (parallel to instructions / functions; empty =
    // colour by Span::color). Below heat_lo (or NaN) a span is drawn dim; from
    // heat_lo to heat_hi on an amber -> red -> magenta ramp.
    std::vector<float>  heat, heat_fn;
    float heat_lo = 0, heat_hi = 1;
    // Optional key-bit dependency per instruction, parallel to instructions
    // (any other size counts as none): 0 none, 1 a value, 2 an address,
    // 3 the control flow changes when a key bit is flipped. Drawn as an
    // underline on the instruction row, in instructionDepColour().
    std::vector<uint8_t> dep;
    // Parallel to dep (any other size: all tested); 1 = compared
    // (InstrTimeline::depTested). Kept apart from dep so a "not compared"
    // mark never reaches the underline drawing, which takes dep as a 0..3 code.
    std::vector<uint8_t> dep_tested;
    // Optional comparison with another timeline or another iteration of this
    // one (modules/timeline: diffTimelines, diffIterations), parallel to
    // instructions (any other size counts as none): 0 the same, 1 other
    // timing, 2 not in the other. Drawn as a band along the top of the
    // instruction row in instructionDiffColour(); zoomed out, each pixel
    // column shows the strongest in it, so one changed instruction stays seen.
    std::vector<uint8_t> diff;
    // Where the other has instructions this one lacks (plot samples, sorted):
    // a tick across the instruction row in instructionDiffColour(3). Drawn
    // with or without diff.
    std::vector<double> diff_gaps;
    // Optional, parallel to instructions (any other size counts as none): the
    // code location of each instruction (the same key for the same pc, or
    // file:line, in every iteration; see rankKey in modules/timeline) and the
    // ladder iteration it ran in (-1: none). iteration_bit[k] is the scalar
    // bit iteration k works on (empty when unknown). The Points of Interest
    // panel folds its points by them, per iteration.
    std::vector<uint64_t> site;
    std::vector<int16_t>  iteration;
    std::vector<int>      iteration_bit;
    // Optional: an instruction's code location as text ("file.S:118 ldr r3,
    // [r1, #4]", or its address), for lists of sites; empty = use label.
    std::function<QString(const Span&)> site_label;
    std::vector<double> anchors;        // pinned positions, drawn as markers
    // Optional, parallel to anchors (any other size: none): the tooltip of
    // each marker, e.g. "anchor: cycle C -> sample S".
    std::vector<QString> anchor_tips;
    // A value shows a little after the instruction that produces it: a curve
    // value at sample x belongs to the instruction at x - value_lag (samples).
    // The heat and the ranking use it; so must anything that names the
    // instruction behind a value (instructionSpanAt), or they disagree.
    double value_lag = 0;
    // Text inside a span (when it fits) and its tooltip; function = which list.
    std::function<QString(const Span&, bool function)> label;
    std::function<QString(const Span&, bool function)> tooltip;
};
// The underline colour of a key-bit dependency (InstructionTrack::dep).
QColor instructionDepColour(uint8_t dep);
// The colour of a difference (InstructionTrack::diff): 1 other timing,
// 2 not in the other, 3 only in the other (diff_gaps); invalid for 0.
QColor instructionDiffColour(uint8_t diff);
// Whether the track's site / iteration run parallel to its instructions (a
// list of another size counts as none, as for dep).
bool instructionTrackHasSites(const InstructionTrack& t);
bool instructionTrackHasIterations(const InstructionTrack& t);
// The plot samples whose values belong to iterations k0..k1 (inclusive): from
// the first instruction's start to the last one's end, shifted by value_lag
// (the curve shows an instruction's values that much later). False when the
// track has no iterations or none of them ran.
bool iterationSampleSpan(const InstructionTrack& t, int k0, int k1, double& s0, double& s1);
// The number of iterations the track knows (the highest + 1; 0 for none).
int iterationCount(const InstructionTrack& t);

// ---------------------------------------------------------------------------
// PlotWidget
// ---------------------------------------------------------------------------
class PlotWidget : public QWidget {
    Q_OBJECT
    // The GUI soak test (tests/gui_soak.cpp) drives the private slots and
    // inspects the state directly.
    friend struct GuiTestAccess;
public:
    explicit PlotWidget(QWidget* parent = nullptr);

    void addTrace(TrsFile* file, int32_t trace_idx,
                  QColor color, const QString& label = {});
    // no_pipeline=true excludes this trace from the shared pipeline set via
    // setTransforms() — for pre-computed derived results (e.g. a t-test/SNR
    // curve) added alongside raw, pipeline-processed traces.
    void addTrace(std::shared_ptr<std::vector<float>> data,
                  QColor color, const QString& label = {}, bool no_pipeline = false);
    void clearTraces();
    // How many traces are currently shown, and a way to drop a trailing run of
    // them. Needed by overlays that are added and removed repeatedly on top of
    // a plot someone else owns — the spectral-line detector's noise-floor
    // curve, which must not stack a new copy on every re-detect, and must not
    // take the underlying spectrum (or its min/max envelope) with it when it
    // goes. Out-of-range values are clamped, so removeTracesFrom(-1) is a
    // harmless no-op for callers whose "nothing added yet" marker is -1.
    int  traceCount() const { return static_cast<int>(traces_.size()); }
    void removeTracesFrom(int first);
    void setTransforms(const std::vector<std::shared_ptr<ITransform>>& tx);

    void setTheme(const PlotTheme& theme);
    void setMode(InteractionMode mode);
    InteractionMode mode() const { return mode_; }

    void resetView();       // resets view AND clears measurement points
    void clearMeasurement();
    void zoomIn();
    void zoomOut();
    // Y-axis (amplitude) zoom.  Also triggered by Ctrl+scroll.
    // y_scale_ < 1 → taller traces; y_scale_ > 1 → shorter traces.
    void zoomInY();         // shrink y range → taller traces
    void zoomOutY();        // expand y range → shorter traces
    float yScale() const { return y_scale_; }
    // Directly set the Y-zoom multiplier (clamped like zoomInY/zoomOutY).
    // Used to restore amplitude zoom after a trace-list reload.
    void setYScale(float s);
    // Shown lines are kept in view: the auto-fit Y range includes them.
    void setThresholds(bool show, double pos = 4.5, double neg = -4.5);
    // When one_sided=true only the positive threshold line is drawn (use after abs() preprocessing).
    void setThresholdOneSided(bool one_sided);
    // Optional title rendered above the plot area (empty = no title, no extra margin).
    void setTitle(const QString& title);
    // Trace line width in pixels (default 1.5).
    void setTraceWidth(float w);
    // Change the color of an already-added trace by index.
    void setTraceColor(int idx, const QColor& c);
    // Render trace as a filled min/max band (good for dense t-test signals).
    void setTraceFilled(int idx, bool filled);
    // Axis labels drawn outside the plot area (empty = none).
    void setAxisLabels(const QString& x_label, const QString& y_label);
    // The y label set above: says what a result curve is (the timeline's
    // ranking scales its threshold by it: a t-test, an SNR, a correlation).
    const QString& axisLabelY() const { return axis_label_y_; }

    // Stacked mode: draw each visible trace in its own non-overlapping
    // horizontal lane (independently auto-scaled) instead of overlaying them
    // all on a shared Y range. Good for comparing many similar-looking traces.
    void setStacked(bool on);
    bool isStacked() const { return stacked_; }

    // Computes what the next paint draws (reading the traces and running the
    // pipeline) now instead of during the paint, so a caller can show
    // progress. progress(done, total) per trace; false stops early (the rest
    // is then computed by the paint, as before).
    void prepareCaches(const std::function<bool(int, int)>& progress);

    // Scale applied to x-axis tick labels: displayed_value = bin_index * scale + offset.
    // Default scale=1, offset=0 (shows raw bin/sample indices).
    // Use e.g. scale=df (Hz/bin) to display frequency in Hz.
    void setXScale(double scale, double offset = 0.0);

    // View accessors
    int64_t viewStart()     const { return view_start_; }
    int64_t viewEnd()       const { return view_end_;   }
    int64_t totalSamples()  const { return total_samples_; }
    // Programmatically set the visible window (clamped to [0, total_samples]).
    void    setViewRange(int64_t start, int64_t end);

    // Crop ranges (used by CropSelect mode and crop dialog).
    // is_repeat marks a range added by the "repeat selected range" generator
    // (Crop & Merge dialog) so it can be highlighted distinctly from a
    // hand-drawn/hand-added one; purely cosmetic, doesn't affect export.
    void    addCropRange(int64_t start, int64_t end, bool is_repeat = false);
    void    removeCropRangeAt(int idx);
    void    clearCropRanges();
    const   std::vector<std::pair<int64_t,int64_t>>& cropRanges() const { return crop_ranges_; }

    // When true, a CropSelect drag commits straight to crop_ranges_ (and
    // fires cropRangesChanged()) on mouse release instead of staging as a
    // pending cut awaiting Enter/Escape. For single-shot "pick one region"
    // pickers (e.g. Align Traces' reference region) where there's nothing to
    // protect against re-drawing accidentally — unlike the crop/export tool,
    // which keeps the Enter-confirm step. Off by default; callers should
    // reset it to false once they leave CropSelect mode.
    void    setCropAutoConfirm(bool on) { crop_auto_confirm_ = on; }

    // Match-marker overlay: read-only sample ranges highlighted in amber, separate
    // from crop_ranges_ (which are user-editable and drive the crop/export tools).
    // Used e.g. to project template-match hits back onto the trace.
    void    setMatchMarkers(const std::vector<std::pair<int64_t,int64_t>>& ranges);
    void    clearMatchMarkers();
    // Pattern regions (Process › Patterns): tinted bands with a name label,
    // in raw sample positions. Read-only overlay.
    struct PatternBand { int64_t start = 0, end = 0; QString label; QColor color; bool aligned = false; };
    void    setPatternBands(const std::vector<PatternBand>& bands);

    // The visible range as a publication figure (see figure.h), sampled at
    // `columns` points across — exact samples when they fit, per-column
    // min/max envelopes when they don't. Colours are mapped to the light
    // palette, since figures go on white paper.
    FigureData figureData(int columns = 1600);

    // What the x axis means physically, for figures: seconds per raw sample
    // (0 = unknown) and the raw sample the plot's index 0 corresponds to;
    // and, for raw traces, the value scale and unit (e.g. V per ADC step).
    void setAxisMeta(double seconds_per_sample, int64_t raw_offset = 0,
                     double y_scale = 0.0, const QString& y_unit = {});

    // An in-memory trace's samples (a result curve); nullptr for file traces.
    std::shared_ptr<const std::vector<float>> memTrace(int idx) const {
        return idx >= 0 && idx < traceCount() ? traces_[static_cast<size_t>(idx)].mem_data : nullptr;
    }
    // The trace that stands for this plot's result (what the instruction
    // timeline scores and colours). 0 unless the tab says otherwise, e.g. the
    // live t-test draws faded earlier snapshots first and the current curve
    // last. Out-of-range values fall back to 0; clearTraces() resets it.
    void setPrimaryTrace(int idx) { primary_trace_ = idx; }
    int  primaryTrace() const {
        return primary_trace_ >= 0 && primary_trace_ < traceCount() ? primary_trace_ : 0;
    }
    double  axisSecondsPerSample() const { return meta_dt_; }
    int64_t axisRawOffset() const { return meta_raw_offset_; }
    // Whether setAxisMeta() was called: index + axisRawOffset() is then the
    // raw sample. False on result tabs whose x axis isn't raw samples (a
    // resampling pipeline, joined patterns), where the offset is just 0.
    bool    axisPositionsKnown() const { return meta_known_; }
    // The index no longer maps to raw samples (a resampled or cut curve):
    // axisPositionsKnown() turns false and the raw offset goes back to 0.
    // The seconds per sample and the value scale are kept.
    void    clearAxisPositions();

    // setViewRange() for a jump the user asked for (a click on a table row,
    // a function span), with an undo snapshot first, like a zoom gesture.
    void    jumpToRange(int64_t start, int64_t end);

    // The instruction strip (nullptr removes it) and a highlighted range
    // across the plot (start >= end: none), in plot sample units. The range
    // is on the curve, so it holds the values of an instruction (its span
    // shifted by value_lag); the strip outlines the instructions at
    // range - value_lag, the ones those values belong to.
    void    setInstructionTrack(std::shared_ptr<const InstructionTrack> track);
    const std::shared_ptr<const InstructionTrack>& instructionTrack() const { return track_; }
    void    setHighlightBand(double start, double end);
    double  highlightStart() const { return highlight_start_; }
    double  highlightEnd() const { return highlight_end_; }
    bool    hasHighlight() const { return highlight_end_ > highlight_start_; }
    // The span (instruction, or with `function` the call) a curve value at
    // plot sample x belongs to: the one at x - value_lag. nullptr without a
    // strip or outside every span.
    const InstructionTrack::Span* instructionSpanAt(double x, bool function = false) const;
    // As a click on that instruction (instructionClicked(row, false)), so
    // the timeline dialog selects it; false, with no signal, if none is there.
    bool    selectInstructionAt(double x);

    // Right-click on a plot: Export Figure… / Copy Figure (figure_dialog.h).

    // Per-trace sample shifts (set by AlignDrag; also settable programmatically)
    int32_t             traceShift(int idx) const;
    std::vector<int32_t> traceShifts() const;
    void    setTraceShift(int idx, int32_t shift);
    void    clearTraceShifts();  // reset all shifts to 0

    // View state snapshot (for undo)
    PlotViewState captureViewState() const;
    void          restoreViewState(const PlotViewState& s);

    // Replace the data of an existing in-memory trace without resetting the view.
    void replaceMemTrace(int idx, std::shared_ptr<std::vector<float>> data);

signals:
    void viewChanged(int64_t view_start, int64_t view_end, int64_t total_samples);
    // Emitted whenever measurement points change.
    // has_p2=false means only P1 is set.
    void measurementUpdated(int64_t s1, double v1,
                             int64_t s2, double v2, bool has_p2);
    // Emitted whenever the crop ranges list changes
    void cropRangesChanged();
    // Emitted when any trace shift changes (AlignDrag released or setTraceShift called)
    void traceShiftsChanged();
    // Emitted once when the user starts a drag-align (mouse press, before any shift)
    void alignDragStarted();
    // Emitted once per view-change gesture (debounced for wheel scroll).
    // Connect to saveSnapshot() for undo support.
    void beforeViewChange();
    // A click on the instruction strip: the span's row, and whether it was
    // on the function row or the instruction row.
    void instructionClicked(int row, bool function);
    // Left/Right (delta -1/+1) on the plot while a span is highlighted: step
    // to the neighbouring instruction, or with Shift (function) the call.
    void instructionStep(int delta, bool function);
    // Alt+Left/Right (delta -1/+1) on the plot while the strip is shown: the
    // same code in the previous or next iteration.
    void instructionSibling(int delta);
    // Esc on the plot cleared the highlighted range (setHighlightBand): what
    // made it (a selected instruction) is no longer shown.
    void highlightCleared();
    // A curve was added, replaced or removed, or the axis meta changed: what
    // reads memTrace() or the axis (the instruction ranking) should look again.
    void dataChanged();

protected:
    void paintEvent(QPaintEvent*) override;
    void mousePressEvent(QMouseEvent*) override;
    void mouseMoveEvent(QMouseEvent*) override;
    void mouseReleaseEvent(QMouseEvent*) override;
    void wheelEvent(QWheelEvent*) override;
    void resizeEvent(QResizeEvent*) override;
    void keyPressEvent(QKeyEvent*) override;
    void leaveEvent(QEvent*) override;
    void contextMenuEvent(QContextMenuEvent* e) override;

private:
    QRect   plotRect() const;
    // Build (or reuse) the per-pixel cache for one trace.
    void    buildTraceCache(TraceEntry& te, int W);
    void    renderTrace(const TraceEntry& te, QPainter& p,
                        const QRect& pr, float ymin, float ymax);
    void    computeYRange(float& ymin, float& ymax);
    void    drawMeasurement(QPainter& p, const QRect& pr,
                             float ymin, float ymax);

    int64_t pixelToSample(int px,  const QRect& pr) const;
    int     sampleToPixel(int64_t s, const QRect& pr) const;
    int     valueToPixel(float v, const QRect& pr, float ymin, float ymax) const;
    double  pixelToValue(int py,  const QRect& pr, float ymin, float ymax) const;

    int64_t readTraceSamples(const TraceEntry& te,
                              int64_t sample_offset, int64_t count,
                              float* buf) const;

    // View state
    int64_t view_start_    = 0;
    int64_t view_end_      = 0;
    int64_t total_samples_ = 0;

    // Traces & pipeline
    std::vector<TraceEntry>                  traces_;
    std::vector<std::shared_ptr<ITransform>> transforms_;

    // Theme
    PlotTheme theme_ = PlotTheme::dark();

    // Interaction
    InteractionMode mode_ = InteractionMode::Pan;

    // Pan state
    bool    dragging_            = false;
    QPoint  drag_origin_;
    int64_t drag_start_at_press_ = 0;
    int64_t drag_end_at_press_   = 0;

    // BoxZoom / CropSelect rubber-band state (shared)
    bool   rubber_band_active_  = false;
    QPoint rubber_band_start_;
    QPoint rubber_band_current_;

    // AlignDrag state
    int     align_drag_idx_           = -1;   // index of trace being dragged
    int64_t align_drag_sample_origin_ = 0;    // sample under cursor at press
    int32_t align_drag_shift_origin_  = 0;    // trace shift at press
    // Helper: find the trace index whose y-value is closest to (px,py).
    int     nearestTrace(int px, int py, const QRect& pr) const;
    // Helper: get cached data value for trace te at raw sample s.
    double  traceValueAt(const TraceEntry& te, int64_t s) const;

    // ---- Stacked-mode layout -----------------------------------------------
    struct LaneInfo {
        int   trace_idx;   // index into traces_
        QRect rect;        // this trace's non-overlapping sub-rect within the plot
        float ymin, ymax;  // this trace's own auto-scaled (padded) range
    };
    // One lane per currently-visible trace, evenly dividing pr vertically.
    std::vector<LaneInfo> computeLanes(const QRect& pr) const;
    // Trace index (into traces_) whose lane contains py, or -1.
    int     laneIndexAt(int py, const QRect& pr) const;

    // Crop ranges
    std::vector<std::pair<int64_t,int64_t>> crop_ranges_;
    std::vector<bool> crop_range_is_repeat_; // parallel to crop_ranges_; see addCropRange

    // Instruction strip (InstructionTrack) and the highlighted band
    std::shared_ptr<const InstructionTrack> track_;
    double  highlight_start_ = 0, highlight_end_ = 0;
    double  hover_start_ = 0, hover_end_ = 0;   // the span under the pointer
    bool    hover_fn_ = false;
    static constexpr int kTrackH = 40;
    int     trackH() const { return track_ ? kTrackH : 0; }
    // The whole strip; with both lists, a function row on top of an
    // instruction row, else the one list fills it.
    QRect   trackRect(const QRect& pr) const;
    QRect   trackFnRect(const QRect& pr) const;
    QRect   trackInsRect(const QRect& pr) const;
    // Which track span is under (x, y) (pixels), and from which row; nullptr if none.
    const InstructionTrack::Span* trackSpanAt(int x, int y, const QRect& pr, bool& function) const;
    void    drawTrack(QPainter& p, const QRect& pr);
    void    setHover(const InstructionTrack::Span* sp, bool function);
    // The cursor of the interaction mode (crosshair for Measure, BoxZoom, CropSelect).
    void    applyModeCursor();

    // Match-marker overlay (read-only, e.g. template-match hits)
    std::vector<std::pair<int64_t,int64_t>> match_markers_;
    std::vector<PatternBand> pattern_bands_;
    double  meta_dt_ = 0.0, meta_y_scale_ = 0.0;
    int64_t meta_raw_offset_ = 0;
    bool    meta_known_ = false;
    int     primary_trace_ = 0;   // see setPrimaryTrace()
    QString meta_y_unit_;

    // Pending cut selection (CropSelect mode: drag sets this, Enter confirms it)
    int64_t pending_cut_start_ = -1;
    int64_t pending_cut_end_   = -1;
    bool    crop_auto_confirm_ = false;

    // Debounce for beforeViewChange() signal (wheel scroll bursts)
    QTimer* wheel_debounce_  = nullptr;
    bool    wheel_snap_done_ = false;
    bool    restoring_view_  = false;  // suppress beforeViewChange during restore
    void    notifyBeforeViewChange();

    // Measurement state (up to 2 points)
    int     meas_count_ = 0;   // 0, 1, or 2
    int64_t meas_s1_ = 0, meas_s2_ = 0;
    double  meas_v1_ = 0, meas_v2_ = 0;

    // Cached y-range from last paint (needed to map click y → value)
    float last_ymin_ = -1.0f;
    float last_ymax_ =  1.0f;

    // Sticky auto-fit range: expands eagerly, never auto-shrinks.
    // Prevents flicker when panning causes the visible min/max to fluctuate.
    // Reset to "unset" (±inf) by clearTraces().
    float sticky_ymin_ =  std::numeric_limits<float>::infinity();
    float sticky_ymax_ = -std::numeric_limits<float>::infinity();

    // Y-axis zoom: multiplier on the auto-fit half-range.
    // 1.0 = auto-fit, >1 = zoomed out (more space), <1 = zoomed in.
    // Ctrl+scroll adjusts this; resetView() restores it to 1.0.
    float y_scale_ = 1.0f;

    bool   stacked_              = false;

    void refitForThresholds();
    bool   show_thresholds_      = false;
    bool   threshold_one_sided_  = false;
    double threshold_pos_        =  4.5;
    double threshold_neg_        = -4.5;

    // Visual style
    QString plot_title_;
    QString axis_label_x_;
    QString axis_label_y_;
    float   trace_width_ = 1.5f;

    // X-axis label scale: tick_label = bin_index * x_label_scale_ + x_label_offset_
    double  x_label_scale_  = 1.0;
    double  x_label_offset_ = 0.0;

    // Plot area margins (pixels)
    static constexpr int ML       = 65;
    static constexpr int ML_YLBL  = 83;  // left margin when y-axis label is set
    static constexpr int MR       = 12;
    static constexpr int MT       = 12;
    static constexpr int MB       = 36;
    static constexpr int MB_XLBL  = 52;  // bottom margin when x-axis label is set
    static constexpr int MT_TITLE = 30;  // top margin when title is set
};
