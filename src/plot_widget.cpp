#include "plot_widget.h"
#include "theme.h"
#include "figure_dialog.h"
#include "figure.h"
#include <QContextMenuEvent>
#include <QMenu>

#include <QKeyEvent>
#include <QMouseEvent>
#include <QPainter>
#include <QToolTip>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

static constexpr int64_t RENDER_CHUNK = 1 << 20;  // 1 M samples = 4 MB

// ---------------------------------------------------------------------------
// PlotTheme built-ins
// ---------------------------------------------------------------------------
PlotTheme PlotTheme::dark() {
    // "Graphite" dark — see theme.cpp.
    return {
        QColor("#1b1f24"),  // bg_outer
        QColor("#0f1215"),  // bg_plot
        QColor("#232931"),  // grid
        QColor("#3a424c"),  // border
        QColor("#9aa4af"),  // axis_text
        QColor("#cfd5db"),  // legend_text
    };
}

PlotTheme PlotTheme::light() {
    // "Graphite" light. The plot area stays pure white so PNG/PDF exports
    // drop cleanly onto a page.
    return {
        QColor("#f6f7f9"),  // bg_outer
        QColor("#ffffff"),  // bg_plot
        QColor("#e6e9ec"),  // grid
        QColor("#a9b1ba"),  // border
        QColor("#4d5660"),  // axis_text
        QColor("#1b1f24"),  // legend_text
    };
}

PlotTheme PlotTheme::current() {
    return currentThemeIsDark() ? dark() : light();
}

// ---------------------------------------------------------------------------
// Constructor
// ---------------------------------------------------------------------------
PlotWidget::PlotWidget(QWidget* parent)
    : QWidget(parent)
{
    setMouseTracking(true);
    setMinimumSize(400, 200);
    setFocusPolicy(Qt::StrongFocus);
    setTheme(PlotTheme::current());

    wheel_debounce_ = new QTimer(this);
    wheel_debounce_->setSingleShot(true);
    wheel_debounce_->setInterval(400);
    connect(wheel_debounce_, &QTimer::timeout,
            this, [this]() { wheel_snap_done_ = false; });
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

void PlotWidget::setTheme(const PlotTheme& theme) {
    theme_ = theme;
    QPalette pal = palette();
    pal.setColor(QPalette::Window, theme_.bg_outer);
    setPalette(pal);
    setAutoFillBackground(true);
    update();
}

void PlotWidget::setMode(InteractionMode mode) {
    mode_ = mode;
    applyModeCursor();
    dragging_           = false;
    rubber_band_active_ = false;
    pending_cut_start_  = -1;
    pending_cut_end_    = -1;
    update();
}

void PlotWidget::addCropRange(int64_t start, int64_t end, bool is_repeat) {
    if (end <= start) return;
    start = std::clamp(start, INT64_C(0), total_samples_);
    end   = std::clamp(end,   INT64_C(0), total_samples_);
    if (end <= start) return;
    notifyBeforeViewChange();
    crop_ranges_.push_back({start, end});
    crop_range_is_repeat_.push_back(is_repeat);
    emit cropRangesChanged();
    update();
}

void PlotWidget::removeCropRangeAt(int idx) {
    if (idx < 0 || idx >= static_cast<int>(crop_ranges_.size())) return;
    notifyBeforeViewChange();
    crop_ranges_.erase(crop_ranges_.begin() + idx);
    crop_range_is_repeat_.erase(crop_range_is_repeat_.begin() + idx);
    emit cropRangesChanged();
    update();
}

void PlotWidget::clearCropRanges() {
    if (crop_ranges_.empty()) return;
    notifyBeforeViewChange();
    crop_ranges_.clear();
    crop_range_is_repeat_.clear();
    emit cropRangesChanged();
    update();
}

void PlotWidget::setMatchMarkers(const std::vector<std::pair<int64_t,int64_t>>& ranges) {
    match_markers_ = ranges;
    update();
}

void PlotWidget::setPatternBands(const std::vector<PatternBand>& bands) {
    pattern_bands_ = bands;
    update();
}

void PlotWidget::clearMatchMarkers() {
    if (match_markers_.empty()) return;
    match_markers_.clear();
    update();
}

// ---------------------------------------------------------------------------
// Per-trace shifts
// ---------------------------------------------------------------------------

int32_t PlotWidget::traceShift(int idx) const {
    if (idx < 0 || idx >= static_cast<int>(traces_.size())) return 0;
    return traces_[static_cast<size_t>(idx)].shift;
}

std::vector<int32_t> PlotWidget::traceShifts() const {
    std::vector<int32_t> out;
    out.reserve(traces_.size());
    for (const auto& te : traces_) out.push_back(te.shift);
    return out;
}

void PlotWidget::setTraceShift(int idx, int32_t shift) {
    if (idx < 0 || idx >= static_cast<int>(traces_.size())) return;
    auto& te = traces_[static_cast<size_t>(idx)];
    if (te.shift == shift) return;
    te.shift       = shift;
    te.cache.valid = false;
    emit traceShiftsChanged();
    update();
}

void PlotWidget::clearTraceShifts() {
    bool changed = false;
    for (auto& te : traces_) {
        if (te.shift != 0) { te.shift = 0; te.cache.valid = false; changed = true; }
    }
    if (changed) { emit traceShiftsChanged(); update(); }
}

// ---------------------------------------------------------------------------
// View state snapshot helpers
// ---------------------------------------------------------------------------
void PlotWidget::notifyBeforeViewChange() {
    if (restoring_view_) return;
    emit beforeViewChange();
}

PlotViewState PlotWidget::captureViewState() const {
    PlotViewState s;
    s.view_start   = view_start_;
    s.view_end     = view_end_;
    s.y_scale      = y_scale_;
    s.sticky_ymin  = sticky_ymin_;
    s.sticky_ymax  = sticky_ymax_;
    s.crop_ranges  = crop_ranges_;
    s.crop_range_is_repeat = crop_range_is_repeat_;
    return s;
}

void PlotWidget::restoreViewState(const PlotViewState& s) {
    restoring_view_ = true;
    view_start_   = s.view_start;
    view_end_     = s.view_end;
    y_scale_      = s.y_scale;
    sticky_ymin_  = s.sticky_ymin;
    sticky_ymax_  = s.sticky_ymax;
    crop_ranges_  = s.crop_ranges;
    // Older snapshots (pre-dating this field) may be shorter/empty — pad with
    // false rather than desyncing the parallel vector.
    crop_range_is_repeat_ = s.crop_range_is_repeat;
    crop_range_is_repeat_.resize(crop_ranges_.size(), false);
    for (auto& te : traces_) te.cache.valid = false;
    emit viewChanged(view_start_, view_end_, total_samples_);
    emit cropRangesChanged();
    update();
    restoring_view_ = false;
}

void PlotWidget::setViewRange(int64_t start, int64_t end) {
    if (end <= start || total_samples_ <= 0) return;
    view_start_ = std::clamp(start, INT64_C(0), total_samples_);
    view_end_   = std::clamp(end,   INT64_C(0), total_samples_);
    if (view_end_ <= view_start_) {
        // The requested range clamped down to a single point — it was
        // entirely outside [0, total_samples_), which happens when
        // restoring a saved view after the underlying data got shorter
        // (e.g. reloading a smaller trace range). Fall back to a minimal
        // valid window anchored at that point instead of an empty [x, x).
        view_end_   = std::min(view_start_ + 1, total_samples_);
        view_start_ = std::max(INT64_C(0), view_end_ - 1);
    }
    emit viewChanged(view_start_, view_end_, total_samples_);
    update();
}

void PlotWidget::replaceMemTrace(int idx, std::shared_ptr<std::vector<float>> data) {
    if (idx < 0 || idx >= static_cast<int>(traces_.size())) return;
    auto& te = traces_[static_cast<size_t>(idx)];
    if (!te.mem_data) return;
    // A curve of another length (trimmed, cropped) no longer starts where the
    // axis meta says. Compare with the length stored when the plot last took
    // the curve: the caller may have edited this very vector in place.
    if (data && data->size() != te.mem_size) {
        meta_known_ = false;
        meta_raw_offset_ = 0;   // stale: figures would label the curve from the old start
    }
    te.mem_data    = std::move(data);
    if (te.mem_data) te.mem_size = te.mem_data->size();
    te.cache.valid = false;
    // Another curve (a POI method, a trimmed t-test) can be on another scale:
    // the sticky auto range, which only grows while panning, starts afresh
    // (else a small curve after a large one sits flat at the bottom).
    sticky_ymin_ =  std::numeric_limits<float>::infinity();
    sticky_ymax_ = -std::numeric_limits<float>::infinity();
    total_samples_ = 0;
    for (const auto& t : traces_)
        if (t.mem_data) total_samples_ = std::max(total_samples_, static_cast<int64_t>(t.mem_data->size()));
    view_end_   = std::min(view_end_, total_samples_);
    view_start_ = std::clamp(view_start_, INT64_C(0), std::max(INT64_C(0), view_end_ - 1));
    emit viewChanged(view_start_, view_end_, total_samples_);
    emit dataChanged();
    update();
}

// ---------------------------------------------------------------------------
// AlignDrag helpers
// ---------------------------------------------------------------------------

double PlotWidget::traceValueAt(const TraceEntry& te, int64_t s) const {
    if (!te.cache.valid) return std::numeric_limits<double>::quiet_NaN();
    if (!te.cache.samples.empty()) {
        int64_t out_count = static_cast<int64_t>(te.cache.samples.size());
        int64_t raw_read  = te.cache.raw_read;
        if (raw_read <= 0 || out_count <= 0) return std::numeric_limits<double>::quiet_NaN();
        int64_t i = (s - te.cache.view_start) * out_count / raw_read;
        i = std::clamp(i, INT64_C(0), out_count - 1);
        return te.cache.samples[static_cast<size_t>(i)];
    }
    if (!te.cache.pix_min.empty()) {
        int64_t view_len = te.cache.view_end - te.cache.view_start;
        int     W        = te.cache.W;
        if (view_len <= 0 || W <= 0) return std::numeric_limits<double>::quiet_NaN();
        int px = static_cast<int>((s - te.cache.view_start) * W / view_len);
        px = std::clamp(px, 0, W - 1);
        float mn = te.cache.pix_min[static_cast<size_t>(px)];
        if (mn == std::numeric_limits<float>::max()) return std::numeric_limits<double>::quiet_NaN();
        return (mn + te.cache.pix_max[static_cast<size_t>(px)]) * 0.5;
    }
    return std::numeric_limits<double>::quiet_NaN();
}

int PlotWidget::nearestTrace(int px, int py, const QRect& pr) const {
    if (traces_.empty()) return -1;
    int64_t s       = pixelToSample(px, pr);
    double  v_click = pixelToValue(py, pr, last_ymin_, last_ymax_);
    int     best    = -1;
    double  best_d  = std::numeric_limits<double>::max();
    for (int i = 0; i < static_cast<int>(traces_.size()); i++) {
        double v = traceValueAt(traces_[static_cast<size_t>(i)], s);
        if (std::isnan(v)) continue;
        double d = std::abs(v - v_click);
        if (d < best_d) { best_d = d; best = i; }
    }
    return best;
}

// ---------------------------------------------------------------------------
// Stacked-mode layout
// ---------------------------------------------------------------------------

void PlotWidget::setStacked(bool on) {
    if (stacked_ == on) return;
    stacked_ = on;
    update();
}

std::vector<PlotWidget::LaneInfo> PlotWidget::computeLanes(const QRect& pr) const {
    std::vector<LaneInfo> lanes;
    int n = 0;
    for (const auto& te : traces_) if (te.visible) n++;
    if (n == 0 || pr.height() <= 0) return lanes;
    lanes.reserve(static_cast<size_t>(n));

    constexpr int kGap = 2;
    const int lane_h = pr.height() / n;
    int lane_i = 0;
    for (int i = 0; i < static_cast<int>(traces_.size()); i++) {
        const auto& te = traces_[static_cast<size_t>(i)];
        if (!te.visible) continue;

        int top = pr.top() + lane_i * lane_h;
        // Last lane absorbs the rounding remainder so it reaches pr.bottom().
        int bottom = (lane_i == n - 1) ? pr.bottom() : (top + lane_h - 1);
        QRect rect(pr.left(), top, pr.width(),
                   std::max(1, bottom - top + 1 - kGap));

        float ymin = te.cache.valid ? te.cache.ymin : -1.0f;
        float ymax = te.cache.valid ? te.cache.ymax :  1.0f;
        if (!(ymax > ymin)) { ymin -= 1.0f; ymax += 1.0f; }
        else {
            float pad = (ymax - ymin) * 0.1f;
            ymin -= pad;
            ymax += pad;
        }

        lanes.push_back({i, rect, ymin, ymax});
        lane_i++;
    }
    return lanes;
}

int PlotWidget::laneIndexAt(int py, const QRect& pr) const {
    for (const auto& lane : computeLanes(pr))
        if (py >= lane.rect.top() && py <= lane.rect.bottom())
            return lane.trace_idx;
    return -1;
}

void PlotWidget::setThresholds(bool show, double pos, double neg) {
    if (show == show_thresholds_ && pos == threshold_pos_ && neg == threshold_neg_) return;
    show_thresholds_ = show;
    threshold_pos_   = pos;
    threshold_neg_   = neg;
    refitForThresholds();
}

void PlotWidget::setThresholdOneSided(bool one_sided) {
    if (one_sided == threshold_one_sided_) return;
    threshold_one_sided_ = one_sided;
    refitForThresholds();
}

// The auto-fit Y range includes the threshold lines (computeYRange), but it
// only ever grows while panning; refit it so a changed threshold is in view
// (and a lowered one doesn't leave the plot zoomed out).
void PlotWidget::refitForThresholds() {
    sticky_ymin_ =  std::numeric_limits<float>::infinity();
    sticky_ymax_ = -std::numeric_limits<float>::infinity();
    update();
}

void PlotWidget::setTitle(const QString& title) {
    plot_title_ = title;
    update();
}

void PlotWidget::setTraceWidth(float w) {
    trace_width_ = std::clamp(w, 0.5f, 8.0f);
    update();
}

void PlotWidget::setTraceColor(int idx, const QColor& c) {
    if (idx < 0 || idx >= static_cast<int>(traces_.size())) return;
    traces_[static_cast<size_t>(idx)].color = c;
    update();
}

void PlotWidget::setTraceFilled(int idx, bool filled) {
    if (idx < 0 || idx >= static_cast<int>(traces_.size())) return;
    traces_[static_cast<size_t>(idx)].filled = filled;
    update();
}

void PlotWidget::setAxisLabels(const QString& x_label, const QString& y_label) {
    axis_label_x_ = x_label;
    axis_label_y_ = y_label;
    // invalidate caches — plot rect size changed
    for (auto& te : traces_) te.cache.valid = false;
    update();
}

void PlotWidget::setXScale(double scale, double offset) {
    x_label_scale_  = (scale != 0.0) ? scale : 1.0;
    x_label_offset_ = offset;
    update();
}

void PlotWidget::addTrace(TrsFile* file, int32_t trace_idx,
                           QColor color, const QString& label)
{
    TraceEntry te;
    te.file       = file;
    te.trace_idx  = trace_idx;
    te.color      = color;
    te.label      = label.isEmpty() ? QString("Trace %1").arg(trace_idx) : label;
    te.transforms = clonePipeline(transforms_);
    traces_.push_back(std::move(te));

    if (file && total_samples_ == 0) {
        total_samples_ = file->header().num_samples;
        view_start_    = 0;
        view_end_      = total_samples_;
    }
    update();
}

void PlotWidget::addTrace(std::shared_ptr<std::vector<float>> data,
                           QColor color, const QString& label, bool no_pipeline)
{
    TraceEntry te;
    te.mem_data    = std::move(data);
    te.mem_size    = te.mem_data ? te.mem_data->size() : 0;
    te.color       = color;
    te.label       = label.isEmpty() ? QString("T-statistic") : label;
    te.no_pipeline = no_pipeline;
    if (!no_pipeline)
        te.transforms = clonePipeline(transforms_);
    traces_.push_back(std::move(te));

    if (total_samples_ == 0 && !traces_.back().mem_data->empty()) {
        total_samples_ = static_cast<int64_t>(traces_.back().mem_data->size());
        view_start_    = 0;
        view_end_      = total_samples_;
    }
    emit dataChanged();
    update();
}

void PlotWidget::clearTraces() {
    traces_.clear();
    primary_trace_ = 0;
    total_samples_ = view_start_ = view_end_ = 0;
    meas_count_ = 0;
    sticky_ymin_ =  std::numeric_limits<float>::infinity();
    sticky_ymax_ = -std::numeric_limits<float>::infinity();
    emit dataChanged();
    update();
}

void PlotWidget::removeTracesFrom(int first) {
    if (first < 0 || first >= static_cast<int>(traces_.size())) return;
    traces_.erase(traces_.begin() + first, traces_.end());
    // Deliberately leaves total_samples_ and the view/sticky-Y state alone:
    // this removes an overlay from a plot whose scale belongs to the traces
    // that remain, so resetting the view here would yank it out from under
    // the user every time an overlay is refreshed.
    update();
}

void PlotWidget::prepareCaches(const std::function<bool(int, int)>& progress) {
    const int W = plotRect().width();
    if (W <= 0 || view_end_ <= view_start_) return;
    const int total = static_cast<int>(traces_.size());
    for (int i = 0; i < total; i++) {
        buildTraceCache(traces_[static_cast<size_t>(i)], W);   // no-op when already fresh
        if (progress && !progress(i + 1, total)) break;
    }
    update();
}

void PlotWidget::setTransforms(const std::vector<std::shared_ptr<ITransform>>& tx) {
    transforms_ = tx;
    for (auto& te : traces_) {
        if (te.no_pipeline) continue;   // pre-computed result — never reprocessed
        te.transforms = clonePipeline(tx);
        te.cache.valid = false;
    }
    update();
}

void PlotWidget::resetView() {
    int64_t startup = 0;
    for (const auto& t : transforms_)
        startup = std::max(startup, t->startupSamples());
    view_start_ = std::min(startup, total_samples_);
    view_end_   = total_samples_;
    y_scale_    = 1.0f;
    sticky_ymin_ =  std::numeric_limits<float>::infinity();
    sticky_ymax_ = -std::numeric_limits<float>::infinity();
    clearMeasurement();
    emit viewChanged(view_start_, view_end_, total_samples_);
    update();
}

void PlotWidget::clearMeasurement() {
    meas_count_ = 0;
    emit measurementUpdated(0, 0, 0, 0, false);
    update();
}

static constexpr float kMinYScale = 0.05f, kMaxYScale = 200.0f;

// Slides [start, end) back inside [0, total), shortening it only if it is longer.
static void keepViewInside(int64_t& start, int64_t& end, int64_t total) {
    if (start < 0) { end -= start; start = 0; }
    if (end > total) { start -= end - total; end = total; }
    start = std::max(INT64_C(0), start);
    end   = std::min(total, end);
}

// The view becomes [centre - half, centre + half), cut at the trace ends.
static void zoomAboutCentre(int64_t& start, int64_t& end, int64_t total, int64_t half) {
    const int64_t c = (start + end) / 2;
    start = std::max(INT64_C(0), c - half);
    end   = std::min(total, c + half);
}

// A shaded full-height band between pixel columns x1 and x2, edged at both sides.
static void drawBand(QPainter& p, const QRect& pr, int x1, int x2, const QColor& fill, const QPen& edge) {
    p.fillRect(QRect(x1, pr.top(), x2 - x1, pr.height()), fill);
    p.setPen(edge);
    p.drawLine(x1, pr.top(), x1, pr.bottom());
    p.drawLine(x2, pr.top(), x2, pr.bottom());
}

void PlotWidget::zoomIn() {
    notifyBeforeViewChange();
    zoomAboutCentre(view_start_, view_end_, total_samples_,
                    std::max(INT64_C(5), (view_end_ - view_start_) / 4));
    emit viewChanged(view_start_, view_end_, total_samples_);
    update();
}

void PlotWidget::zoomOut() {
    notifyBeforeViewChange();
    zoomAboutCentre(view_start_, view_end_, total_samples_, view_end_ - view_start_);
    emit viewChanged(view_start_, view_end_, total_samples_);
    update();
}

void PlotWidget::zoomInY() {
    notifyBeforeViewChange();
    setYScale(y_scale_ * 0.75f);
}

void PlotWidget::zoomOutY() {
    notifyBeforeViewChange();
    setYScale(y_scale_ / 0.75f);
}

void PlotWidget::setYScale(float s) {
    y_scale_ = std::clamp(s, kMinYScale, kMaxYScale);
    update();
}

// ---------------------------------------------------------------------------
// Coordinate helpers
// ---------------------------------------------------------------------------

QRect PlotWidget::plotRect() const {
    int mt = plot_title_.isEmpty() ? MT : MT_TITLE;
    int ml = axis_label_y_.isEmpty() ? ML : ML_YLBL;
    int mb = (axis_label_x_.isEmpty() ? MB : MB_XLBL) + trackH();
    return QRect(ml, mt, width() - ml - MR, height() - mt - mb);
}

// ---------------------------------------------------------------------------
// Instruction track
// ---------------------------------------------------------------------------
void PlotWidget::setInstructionTrack(std::shared_ptr<const InstructionTrack> track) {
    track_ = std::move(track);
    // The spans may have moved; the next mouse move finds the one under the pointer.
    hover_start_ = hover_end_ = 0;
    if (!track_ && cursor().shape() == Qt::PointingHandCursor) applyModeCursor();
    update();
}

void PlotWidget::setHighlightBand(double start, double end) {
    highlight_start_ = start;
    highlight_end_   = end;
    update();
}

QRect PlotWidget::trackRect(const QRect& pr) const {
    return QRect(pr.left(), pr.bottom() + 3, pr.width(), kTrackH - 6);
}

// Calls on a thin row above the instructions: a peak needs both to be named
// ("eor inside fe_mul #37"), at any zoom.
static constexpr int kFnRowH = 12;

QRect PlotWidget::trackFnRect(const QRect& pr) const {
    if (!track_ || track_->functions.empty()) return {};
    const QRect tr = trackRect(pr);
    return track_->instructions.empty() ? tr : QRect(tr.left(), tr.top(), tr.width(), kFnRowH);
}

QRect PlotWidget::trackInsRect(const QRect& pr) const {
    if (!track_ || track_->instructions.empty()) return {};
    const QRect tr = trackRect(pr);
    return track_->functions.empty() ? tr : tr.adjusted(0, kFnRowH + 1, 0, 0);
}

namespace {
using TrackSpan = InstructionTrack::Span;
// First span ending after s, and the first starting at or after e.
std::pair<size_t, size_t> spansIn(const std::vector<TrackSpan>& v, double s, double e) {
    const auto a = std::partition_point(v.begin(), v.end(), [s](const TrackSpan& x) { return x.end <= s; });
    const auto b = std::partition_point(a, v.end(), [e](const TrackSpan& x) { return x.start < e; });
    return {static_cast<size_t>(a - v.begin()), static_cast<size_t>(b - v.begin())};
}
const TrackSpan* spanAt(const std::vector<TrackSpan>& v, double s) {
    const auto it = std::partition_point(v.begin(), v.end(), [s](const TrackSpan& x) { return x.start <= s; });
    if (it == v.begin()) return nullptr;
    const TrackSpan& x = *(it - 1);
    return s < x.end ? &x : nullptr;
}
// Zoomed out, a pixel column [c0, c1) of a heat-coloured row shows its
// hottest span (NaN counts as none), and hover and click pick that span too.
// Past this many spans in view the row is not pooled: each column shows, and
// picks, the span at its centre.
constexpr size_t kMaxPooledSpans = 2'000'000;
bool poolsHeat(const std::vector<TrackSpan>& list, const std::vector<float>& heat, size_t in_view, int width) {
    return !list.empty() && heat.size() == list.size() && static_cast<int64_t>(in_view) > width &&
           in_view <= kMaxPooledSpans;
}
// The hottest span in [c0, c1), and its heat in `hottest` (-inf if none in it
// has one). The span at the column centre wins a tie, and is the pick when no
// span has a heat. Null if the column holds no span.
const TrackSpan* hottestIn(const std::vector<TrackSpan>& list, const std::vector<float>& heat, double c0,
                           double c1, float& hottest) {
    const auto [i0, i1] = spansIn(list, c0, c1);
    hottest = -std::numeric_limits<float>::infinity();
    if (i0 == i1) return nullptr;
    const TrackSpan* best = nullptr;
    for (size_t i = i0; i < i1; i++)
        if (!std::isnan(heat[i]) && heat[i] > hottest) { hottest = heat[i]; best = &list[i]; }
    const TrackSpan* mid = spanAt(list, (c0 + c1) / 2);
    if (mid && (!best || heat[static_cast<size_t>(mid - list.data())] == hottest)) return mid;
    return best ? best : &list[i0];
}
// Leakage colour: `cold` below lo (and for NaN), then amber -> red -> magenta
// up to hi. No green in it, so it reads with red-green colour blindness.
QColor heatColour(float h, float lo, float hi, const QColor& cold) {
    if (!(h >= lo)) return cold;
    const float t = hi > lo ? std::clamp((h - lo) / (hi - lo), 0.0f, 1.0f) : 1.0f;
    static const QColor stops[3] = {QColor(245, 165, 36), QColor(220, 38, 38), QColor(200, 30, 150)};
    const int k = t < 0.5f ? 0 : 1;
    const float f = t * 2 - static_cast<float>(k);
    auto mix = [f](int a, int b) { return static_cast<int>(std::lround(a + (b - a) * f)); };
    return QColor(mix(stops[k].red(), stops[k + 1].red()), mix(stops[k].green(), stops[k + 1].green()),
                  mix(stops[k].blue(), stops[k + 1].blue()));
}
}  // namespace

const InstructionTrack::Span* PlotWidget::instructionSpanAt(double x, bool function) const {
    if (!track_) return nullptr;
    return spanAt(function ? track_->functions : track_->instructions, x - track_->value_lag);
}

bool PlotWidget::selectInstructionAt(double x) {
    const InstructionTrack::Span* sp = instructionSpanAt(x);
    if (!sp) return false;
    emit instructionClicked(static_cast<int>(sp->row), false);
    return true;
}

const InstructionTrack::Span* PlotWidget::trackSpanAt(int x, int y, const QRect& pr, bool& function) const {
    if (!track_ || pr.width() <= 0) return nullptr;
    // With both rows, everything above the instruction row (the hit margin too) is the function row.
    function = track_->instructions.empty() || (!track_->functions.empty() && y < trackInsRect(pr).top());
    const auto& list = function ? track_->functions : track_->instructions;
    const auto& heat = function ? track_->heat_fn : track_->heat;
    const double vs = static_cast<double>(view_start_), len = static_cast<double>(view_end_ - view_start_);
    const auto [a, b] = spansIn(list, vs, static_cast<double>(view_end_));
    const int col = x - pr.left();
    if (col >= 0 && col < pr.width() && poolsHeat(list, heat, b - a, pr.width())) {
        // The column as drawTrack draws it: its hottest span.
        float hottest;
        return hottestIn(list, heat, vs + col * len / pr.width(), vs + (col + 1) * len / pr.width(), hottest);
    }
    return spanAt(list, vs + (col + 0.5) * len / pr.width());
}

bool instructionTrackHasSites(const InstructionTrack& t) {
    return !t.site.empty() && t.site.size() == t.instructions.size();
}

bool instructionTrackHasIterations(const InstructionTrack& t) {
    return !t.iteration.empty() && t.iteration.size() == t.instructions.size();
}

bool iterationSampleSpan(const InstructionTrack& t, int k0, int k1, double& s0, double& s1) {
    if (!instructionTrackHasIterations(t) || k1 < k0) return false;
    bool any = false;
    for (size_t i = 0; i < t.instructions.size(); i++) {
        const int k = t.iteration[i];
        if (k < k0 || k > k1) continue;
        const auto& sp = t.instructions[i];
        if (!any) { s0 = sp.start; s1 = sp.end; any = true; }
        else { s0 = std::min(s0, sp.start); s1 = std::max(s1, sp.end); }
    }
    if (!any) return false;
    s0 += t.value_lag;
    s1 += t.value_lag;
    return true;
}

int iterationCount(const InstructionTrack& t) {
    if (!instructionTrackHasIterations(t)) return 0;
    int hi = -1;
    for (int16_t k : t.iteration) hi = std::max(hi, static_cast<int>(k));
    return hi + 1;
}

QColor instructionDepColour(uint8_t dep) {
    // Blue for a value, magenta for an address, orange for control flow: apart
    // from each other and from the heat ramp's amber and red on most spans.
    switch (dep) {
    case 1: return QColor(0x64, 0x8F, 0xFF);
    case 2: return QColor(0xDC, 0x26, 0x7F);
    case 3: return QColor(0xFE, 0x61, 0x00);
    default: return {};
    }
}

QColor instructionDiffColour(uint8_t diff) {
    // Yellow, green and cyan: apart from the heat ramp (amber to magenta) and
    // from the dependency underline (blue, magenta, orange).
    switch (diff) {
    case 1: return QColor(0xFF, 0xD6, 0x0A);
    case 2: return QColor(0x2D, 0xC6, 0x53);
    case 3: return QColor(0x00, 0xB4, 0xD8);
    default: return {};
    }
}

void PlotWidget::drawTrack(QPainter& p, const QRect& pr) {
    const QRect tr = trackRect(pr);
    p.fillRect(tr, theme_.bg_plot);
    const double vs = static_cast<double>(view_start_), len = static_cast<double>(view_end_ - view_start_);
    if (len <= 0 || pr.width() <= 0) return;
    const auto& pal = track_->palette;
    // Opaque, so the label colour below can be picked from its luminance.
    const QColor cold = QColor::fromRgbF(theme_.bg_plot.redF() * 0.7f + theme_.axis_text.redF() * 0.3f,
                                         theme_.bg_plot.greenF() * 0.7f + theme_.axis_text.greenF() * 0.3f,
                                         theme_.bg_plot.blueF() * 0.7f + theme_.axis_text.blueF() * 0.3f);
    auto toX = [&](double s) { return pr.left() + (s - vs) * pr.width() / len; };
    auto outline = [&](const QRect& r, double s, double e, const QPen& pen) {
        p.setPen(pen);
        p.setBrush(Qt::NoBrush);
        const double w = pen.widthF() / 2;
        p.drawRect(QRectF(toX(s), r.top() + w, toX(e) - toX(s), r.height() - 2 * w));
    };

    auto drawRow = [&](const std::vector<TrackSpan>& list, const std::vector<float>& heat, const QRect& r,
                       bool fn, int font_pt) {
        const bool by_heat = !list.empty() && heat.size() == list.size();
        auto colour = [&](size_t i) {
            if (by_heat) return heatColour(heat[i], track_->heat_lo, track_->heat_hi, cold);
            return list[i].color < pal.size() ? pal[list[i].color] : QColor(110, 110, 110);
        };
        const auto [a, b] = spansIn(list, vs, static_cast<double>(view_end_));
        if (static_cast<int64_t>(b - a) > pr.width()) {
            // More spans than pixels: one column per pixel. By kind, the span at
            // its centre; by heat, the hottest span in it, so a one-cycle leak
            // stays visible zoomed out (unless that means walking millions).
            // trackSpanAt picks the same span per column.
            const bool pool = poolsHeat(list, heat, b - a, pr.width());
            for (int x = 0; x < pr.width(); x++) {
                const double c0 = vs + x * len / pr.width(), c1 = vs + (x + 1) * len / pr.width();
                if (pool) {
                    float m;
                    if (!hottestIn(list, heat, c0, c1, m)) continue;
                    p.fillRect(r.left() + x, r.top(), 1, r.height(),
                               heatColour(m, track_->heat_lo, track_->heat_hi, cold));
                } else if (const TrackSpan* sp = spanAt(list, (c0 + c1) / 2)) {
                    p.fillRect(r.left() + x, r.top(), 1, r.height(), colour(static_cast<size_t>(sp - list.data())));
                }
            }
            return;
        }
        QFont f = font(); f.setPointSize(font_pt); p.setFont(f);
        const QFontMetrics fm(f);
        for (size_t i = a; i < b; i++) {
            const TrackSpan& x = list[i];
            const double x1 = std::max(toX(x.start), static_cast<double>(r.left()));
            const double x2 = std::min(toX(x.end), static_cast<double>(r.right() + 1));
            const double w = std::max(1.0, x2 - x1 - (x2 - x1 > 3 ? 1.0 : 0.0));
            const QColor c = colour(i);
            p.fillRect(QRectF(x1, r.top(), w, r.height()), c);
            if (track_->label && w > 14) {
                const QString t = fm.elidedText(track_->label(x, fn), Qt::ElideRight, static_cast<int>(w) - 4);
                if (t.isEmpty() || t == QStringLiteral("…")) continue;
                p.setPen(readableTextOn(c));
                p.drawText(QRectF(x1 + 2, r.top(), w - 4, r.height()), Qt::AlignVCenter | Qt::AlignLeft, t);
            }
        }
    };

    const QRect fr = trackFnRect(pr), ir = trackInsRect(pr);
    const bool both = !fr.isNull() && !ir.isNull();
    p.save();
    p.setClipRect(tr);
    if (!fr.isNull()) drawRow(track_->functions, track_->heat_fn, fr, true, both ? 7 : 8);
    if (!ir.isNull()) drawRow(track_->instructions, track_->heat, ir, false, 8);
    // Key-bit dependency: a 2 px underline on the instruction row; zoomed out,
    // each pixel column shows the strongest in it, so a dependent instruction
    // is not lost among the rest (unless that means walking millions).
    if (!ir.isNull() && !track_->dep.empty() && track_->dep.size() == track_->instructions.size()) {
        const auto& list = track_->instructions;
        const auto& dep = track_->dep;
        const QRect ul(ir.left(), ir.bottom() - 1, ir.width(), 2);
        const auto [a, b] = spansIn(list, vs, static_cast<double>(view_end_));
        if (static_cast<int64_t>(b - a) > pr.width()) {
            if (b - a <= 2'000'000)
                for (int x = 0; x < pr.width(); x++) {
                    const auto [i0, i1] = spansIn(list, vs + x * len / pr.width(), vs + (x + 1) * len / pr.width());
                    uint8_t m = 0;
                    for (size_t i = i0; i < i1; i++) m = std::max(m, dep[i]);
                    if (m) p.fillRect(ul.left() + x, ul.top(), 1, ul.height(), instructionDepColour(m));
                }
        } else {
            for (size_t i = a; i < b; i++) {
                if (!dep[i]) continue;
                const double x1 = std::max(toX(list[i].start), static_cast<double>(ul.left()));
                const double x2 = std::min(toX(list[i].end), static_cast<double>(ul.right() + 1));
                p.fillRect(QRectF(x1, ul.top(), std::max(1.0, x2 - x1 - (x2 - x1 > 3 ? 1.0 : 0.0)), ul.height()),
                           instructionDepColour(dep[i]));
            }
        }
    }
    // A comparison: a 3 px band along the top of the instruction row (the
    // function row when it is alone), pooled per pixel column as the dep
    // underline is, and a tick where the other has instructions this lacks.
    {
        const QRect dr = ir.isNull() ? fr : ir;
        const auto& list = track_->instructions;
        const auto& diff = track_->diff;
        if (!dr.isNull() && !diff.empty() && diff.size() == list.size()) {
            const QRect band(dr.left(), dr.top(), dr.width(), 3);
            const auto [a, b] = spansIn(list, vs, static_cast<double>(view_end_));
            if (static_cast<int64_t>(b - a) > pr.width()) {
                if (b - a <= 2'000'000)
                    for (int x = 0; x < pr.width(); x++) {
                        const auto [i0, i1] = spansIn(list, vs + x * len / pr.width(), vs + (x + 1) * len / pr.width());
                        uint8_t m = 0;
                        for (size_t i = i0; i < i1; i++) m = std::max(m, diff[i]);
                        if (m) p.fillRect(band.left() + x, band.top(), 1, band.height(), instructionDiffColour(m));
                    }
            } else {
                for (size_t i = a; i < b; i++) {
                    if (!diff[i]) continue;
                    const double x1 = std::max(toX(list[i].start), static_cast<double>(band.left()));
                    const double x2 = std::min(toX(list[i].end), static_cast<double>(band.right() + 1));
                    p.fillRect(QRectF(x1, band.top(), std::max(1.0, x2 - x1 - (x2 - x1 > 3 ? 1.0 : 0.0)), band.height()),
                               instructionDiffColour(diff[i]));
                }
            }
        }
        if (!dr.isNull())
            for (auto it = std::lower_bound(track_->diff_gaps.begin(), track_->diff_gaps.end(), vs);
                 it != track_->diff_gaps.end() && *it <= static_cast<double>(view_end_); ++it) {
                const double g = *it;
                const int x = static_cast<int>(std::floor(toX(g)));
                p.fillRect(QRect(std::min(x, dr.right() - 1), dr.top(), 2, dr.height()), instructionDiffColour(3));
            }
    }
    // The highlighted range, outlined on its row; with both rows, its call too.
    // The band is on the curve (lagged); on the strip it outlines the
    // instructions its values belong to, value_lag earlier.
    const QRect hr = ir.isNull() ? fr : ir;
    if (highlight_end_ > highlight_start_) {
        const double lag = track_->value_lag;
        // In the theme's text colour with a 1 px halo of the background on
        // each side: white alone vanished on the light theme (about 1.6:1),
        // and either colour alone vanishes on a span of its own lightness.
        auto haloed = [&](const QRect& r, double s, double e, int w) {
            outline(r, s, e, QPen(theme_.bg_plot, w + 2));
            outline(r, s, e, QPen(theme_.legend_text, w));
        };
        haloed(hr, highlight_start_ - lag, highlight_end_ - lag, 2);
        if (both)
            if (const TrackSpan* c = spanAt(track_->functions, highlight_start_ - lag))
                haloed(fr, c->start, c->end, 1);
    }
    // The span under the pointer.
    if (hover_end_ > hover_start_) {
        QColor c = theme_.legend_text;
        c.setAlpha(170);
        outline(hover_fn_ ? fr : ir, hover_start_, hover_end_, QPen(c, 1));
    }
    p.restore();

    // Anchors: small diamonds on the lower edge of the instruction row.
    p.save();
    p.setRenderHint(QPainter::Antialiasing, true);
    // A dark outline keeps the diamond apart from any span colour; the fill
    // is darker on the light theme, where the bright green had little contrast.
    p.setPen(QPen(QColor(20, 20, 20), 1));
    p.setBrush(theme_.bg_plot.lightness() < 128 ? QColor(61, 220, 151) : QColor(0, 150, 95));
    for (const double s : track_->anchors) {
        const double x = toX(s);
        if (x < pr.left() || x > pr.right()) continue;
        const double y = hr.bottom() - 3;   // inside the strip, clear of the axis ticks below
        const QPointF d[4] = {{x, y - 4}, {x + 3, y}, {x, y + 4}, {x - 3, y}};
        p.drawPolygon(d, 4);
    }
    p.restore();
}

void PlotWidget::setHover(const InstructionTrack::Span* sp, bool function) {
    const double s = sp ? sp->start : 0, e = sp ? sp->end : 0;
    if (s != hover_start_ || e != hover_end_ || function != hover_fn_) {
        hover_start_ = s;
        hover_end_ = e;
        hover_fn_ = function;
        update();
    }
    if (sp) setCursor(Qt::PointingHandCursor);
    else if (cursor().shape() == Qt::PointingHandCursor) applyModeCursor();
}

void PlotWidget::applyModeCursor() {
    if (mode_ == InteractionMode::Measure || mode_ == InteractionMode::BoxZoom ||
        mode_ == InteractionMode::CropSelect)
        setCursor(Qt::CrossCursor);
    else
        setCursor(Qt::ArrowCursor);
}

int64_t PlotWidget::pixelToSample(int px, const QRect& pr) const {
    int64_t len = view_end_ - view_start_;
    return view_start_ + static_cast<int64_t>(px - pr.left()) * len / pr.width();
}

int PlotWidget::sampleToPixel(int64_t s, const QRect& pr) const {
    int64_t len = view_end_ - view_start_;
    if (len <= 0) return pr.left();
    return pr.left() + static_cast<int>((s - view_start_) * pr.width() / len);
}

int PlotWidget::valueToPixel(float v, const QRect& pr, float ymin, float ymax) const {
    if (ymax == ymin) return pr.center().y();
    float t = (v - ymin) / (ymax - ymin);
    return pr.bottom() - static_cast<int>(t * pr.height());
}

double PlotWidget::pixelToValue(int py, const QRect& pr, float ymin, float ymax) const {
    if (pr.height() <= 0) return 0.0;
    double t = 1.0 - static_cast<double>(py - pr.top()) / pr.height();
    return ymin + t * (ymax - ymin);
}

// ---------------------------------------------------------------------------
// readTraceSamples helper
// ---------------------------------------------------------------------------

int64_t PlotWidget::readTraceSamples(const TraceEntry& te,
                                      int64_t sample_offset, int64_t count,
                                      float* buf) const {
    // Apply per-trace shift: positive shift → read from later raw samples
    //   (trace content moves left); negative → read from earlier (moves right).
    const int64_t adj = sample_offset + te.shift;

    // Zero-fill the output first so padding regions are silent.
    std::fill(buf, buf + static_cast<size_t>(count), 0.0f);

    if (count <= 0) return count;

    // Clamp the readable window into [0, total)
    int64_t total = 0;
    if (te.mem_data)
        total = static_cast<int64_t>(te.mem_data->size());
    else if (te.file)
        total = te.file->header().num_samples;
    else
        return count;   // all zeros

    int64_t src_start = std::max<int64_t>(0, adj);
    int64_t src_end   = std::min<int64_t>(total, adj + count);
    if (src_start >= src_end) return count; // entirely outside → all zeros

    int64_t dst_off = src_start - adj;      // leading zeros already filled
    int64_t n       = src_end - src_start;

    if (te.mem_data) {
        const auto& v = *te.mem_data;
        std::memcpy(buf + static_cast<size_t>(dst_off),
                    v.data() + static_cast<size_t>(src_start),
                    static_cast<size_t>(n) * sizeof(float));
    } else {
        te.file->readSamples(te.trace_idx, src_start, n,
                             buf + static_cast<size_t>(dst_off));
    }
    return count;   // always return the requested count (zeros pad the rest)
}

// ---------------------------------------------------------------------------
// Trace cache builder — called once per visible trace per frame.
// Re-uses the existing cache if (view_start, view_end, W) have not changed.
// ---------------------------------------------------------------------------

void PlotWidget::buildTraceCache(TraceEntry& te, int W)
{
    if (!te.visible || (!te.file && !te.mem_data)) return;

    if (te.cache.valid &&
        te.cache.view_start == view_start_ &&
        te.cache.view_end   == view_end_   &&
        te.cache.W          == W)
        return;   // cache is fresh

    const int64_t view_len = view_end_ - view_start_;
    if (view_len <= 0) { te.cache.valid = false; return; }

    te.cache.view_start = view_start_;
    te.cache.view_end   = view_end_;
    te.cache.W          = W;
    te.cache.valid      = true;
    te.cache.ymin       =  std::numeric_limits<float>::max();
    te.cache.ymax       =  std::numeric_limits<float>::lowest();

    // The steps applied to this view: all of them, unless it is too long for
    // the ones that need whole traces (see kWholeTraceViewLimit).
    std::vector<ITransform*> steps;
    bool whole = false;
    QStringList skipped;
    for (auto& t : te.transforms) {
        if (t->requiresWholeTrace() && view_len > kWholeTraceViewLimit) {
            skipped << QString::fromStdString(t->name());
            continue;
        }
        whole = whole || t->requiresWholeTrace();
        steps.push_back(t.get());
    }
    te.cache.skipped = skipped.join(", ");

    for (auto* t : steps) t->reset();

    // Expected output sample count after the full pipeline.
    int64_t expected_out = view_len;
    for (const auto* t : steps)
        expected_out = t->transformedCount(expected_out);

    // ------------------------------------------------------------------
    // ZOOMED-IN: read all view samples, apply full pipeline, keep array.
    // Use output count (not raw view_len) so decimating pipelines still
    // get the connected-polyline path when their output fits in the widget.
    // ------------------------------------------------------------------
    if (expected_out <= W) {
        te.cache.pix_min.clear();
        te.cache.pix_max.clear();
        // Size the buffer for both the raw read AND the post-pipeline output —
        // expanding transforms (e.g. STFT) can produce more samples than view_len.
        te.cache.samples.resize(static_cast<size_t>(std::max(view_len, expected_out)));
        int64_t raw_read  = readTraceSamples(te, view_start_, view_len,
                                             te.cache.samples.data());
        if (raw_read <= 0) { te.cache.valid = false; return; }
        int64_t out_count = raw_read;
        for (auto* t : steps)
            out_count = t->apply(te.cache.samples.data(), out_count, view_start_);
        te.cache.samples.resize(static_cast<size_t>(std::max(INT64_C(0), out_count)));
        // The read needed the whole view; what is drawn is at most W samples.
        te.cache.samples.shrink_to_fit();
        te.cache.raw_read = raw_read;

        for (float v : te.cache.samples) {
            if (!std::isnan(v)) {
                te.cache.ymin = std::min(te.cache.ymin, v);
                te.cache.ymax = std::max(te.cache.ymax, v);
            }
        }
        return;
    }

    // ------------------------------------------------------------------
    // ZOOMED-OUT: chunk-based processing → per-pixel min/max aggregates.
    // Never calls apply() on a single float — always passes full chunks.
    // ------------------------------------------------------------------
    te.cache.samples.clear();
    te.cache.raw_read = 0;
    te.cache.pix_min.assign(static_cast<size_t>(W),  std::numeric_limits<float>::max());
    te.cache.pix_max.assign(static_cast<size_t>(W),  std::numeric_limits<float>::lowest());

    // A step that needs the whole trace gets the whole view in one piece (it
    // is at most kWholeTraceViewLimit samples, or the step was left out).
    const int64_t chunk = whole ? view_len : RENDER_CHUNK;

    // Pre-compute the maximum buffer size needed for any chunk after transforms.
    // Expanding transforms (e.g. STFT) can produce more output than input.
    int64_t max_chunk_out = chunk;
    for (const auto* t : steps)
        max_chunk_out = t->transformedCount(max_chunk_out);
    const size_t buf_capacity = static_cast<size_t>(std::max(chunk, max_chunk_out));

    std::vector<float> buf;
    buf.reserve(buf_capacity);

    int64_t chunk_start = view_start_;
    while (chunk_start < view_end_) {
        int64_t chunk_end = std::min(chunk_start + chunk, view_end_);
        int64_t chunk_len = chunk_end - chunk_start;
        // Size for both input read and worst-case transformed output.
        int64_t chunk_out = chunk_len;
        for (const auto* t : steps)
            chunk_out = t->transformedCount(chunk_out);
        buf.resize(static_cast<size_t>(std::max(chunk_len, chunk_out)));
        int64_t raw_read  = readTraceSamples(te, chunk_start, chunk_len, buf.data());
        if (raw_read <= 0) break;
        int64_t out_count = raw_read;
        for (auto* t : steps)
            out_count = t->apply(buf.data(), out_count, chunk_start);

        for (int64_t i = 0; i < out_count; i++) {
            int64_t s  = chunk_start + i * raw_read / out_count;
            int     px = static_cast<int>((s - view_start_) * W / view_len);
            if (px >= 0 && px < W) {
                float v = buf[static_cast<size_t>(i)];
                auto& mn = te.cache.pix_min[static_cast<size_t>(px)];
                auto& mx = te.cache.pix_max[static_cast<size_t>(px)];
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
        }
        chunk_start = chunk_end;
    }

    for (int px = 0; px < W; px++) {
        float mn = te.cache.pix_min[static_cast<size_t>(px)];
        float mx = te.cache.pix_max[static_cast<size_t>(px)];
        if (mn != std::numeric_limits<float>::max()) {
            if (mn < te.cache.ymin) te.cache.ymin = mn;
            if (mx > te.cache.ymax) te.cache.ymax = mx;
        }
    }
}

// ---------------------------------------------------------------------------
// Y-range — trivially derived from the pre-built caches.
// ---------------------------------------------------------------------------

void PlotWidget::computeYRange(float& ymin, float& ymax) {
    ymin =  std::numeric_limits<float>::max();
    ymax =  std::numeric_limits<float>::lowest();

    for (const auto& te : traces_) {
        if (!te.visible || !te.cache.valid) continue;
        if (te.cache.ymin < ymin) ymin = te.cache.ymin;
        if (te.cache.ymax > ymax) ymax = te.cache.ymax;
    }

    if (ymin == std::numeric_limits<float>::max()) { ymin = -1; ymax = 1; return; }
    // Threshold lines are always in view: a t-curve that stays below them
    // shows how far below.
    if (show_thresholds_) {
        ymax = std::max(ymax, static_cast<float>(threshold_pos_));
        if (!threshold_one_sided_) ymin = std::min(ymin, static_cast<float>(threshold_neg_));
    }
    if (ymin == ymax) { ymin -= 1; ymax += 1; return; }

    float pad = (ymax - ymin) * 0.05f;
    ymin -= pad;
    ymax += pad;
}

// ---------------------------------------------------------------------------
// Trace rendering — reads exclusively from the pre-built cache.
// ---------------------------------------------------------------------------

void PlotWidget::renderTrace(const TraceEntry& te, QPainter& p,
                              const QRect& pr, float ymin, float ymax)
{
    if (!te.visible || !te.cache.valid) return;
    const int     W        = pr.width();
    const int64_t view_len = view_end_ - view_start_;
    if (W <= 0 || view_len <= 0) return;

    // ------------------------------------------------------------------
    // ZOOMED-IN: draw connected polyline from cached sample array.
    // ------------------------------------------------------------------
    if (!te.cache.samples.empty()) {
        const int64_t out_count = static_cast<int64_t>(te.cache.samples.size());
        const int64_t raw_read  = te.cache.raw_read;
        const float*  buf       = te.cache.samples.data();

        p.setRenderHint(QPainter::Antialiasing, true);
        p.setPen(QPen(te.color, trace_width_));

        auto sxf = [&](int64_t i) -> float {
            int64_t raw_s = (out_count > 1)
                ? view_start_ + i * raw_read / out_count
                : view_start_;
            return pr.left() + static_cast<float>(
                static_cast<double>(raw_s - view_start_) * W / view_len);
        };

        {
            // Split polyline at NaN gaps (used by the cut/exclude feature)
            std::vector<QPointF> pts;
            pts.reserve(static_cast<size_t>(out_count));
            for (int64_t i = 0; i < out_count; i++) {
                if (std::isnan(buf[i])) {
                    if (pts.size() > 1) p.drawPolyline(pts.data(), static_cast<int>(pts.size()));
                    pts.clear();
                } else {
                    pts.emplace_back(sxf(i), valueToPixel(buf[i], pr, ymin, ymax));
                }
            }
            if (pts.size() > 1) p.drawPolyline(pts.data(), static_cast<int>(pts.size()));
        }

        if (out_count > 0 && W / out_count >= 4) {
            p.setBrush(te.color);
            p.setPen(Qt::NoPen);
            for (int64_t i = 0; i < out_count; i++)
                if (!std::isnan(buf[i]))
                    p.drawEllipse(QPointF(sxf(i), valueToPixel(buf[i], pr, ymin, ymax)), 3.0, 3.0);
            p.setBrush(Qt::NoBrush);
        }
        p.setRenderHint(QPainter::Antialiasing, false);
        return;
    }

    // ------------------------------------------------------------------
    // ZOOMED-OUT filled band: build polygon from upper (max) envelope
    // going L→R, then lower (min) envelope going R→L, and fill it.
    // ------------------------------------------------------------------
    if (te.filled) {
        std::vector<QPointF> upper_pts, lower_pts;
        upper_pts.reserve(static_cast<size_t>(W));
        lower_pts.reserve(static_cast<size_t>(W));
        for (int px = 0; px < W; px++) {
            float mn = te.cache.pix_min[static_cast<size_t>(px)];
            float mx = te.cache.pix_max[static_cast<size_t>(px)];
            if (mn == std::numeric_limits<float>::max()) continue;
            upper_pts.emplace_back(pr.left() + px,
                                   valueToPixel(mx, pr, ymin, ymax));
            lower_pts.emplace_back(pr.left() + px,
                                   valueToPixel(mn, pr, ymin, ymax));
        }
        if (!upper_pts.empty()) {
            std::vector<QPointF> poly = upper_pts;
            poly.insert(poly.end(), lower_pts.rbegin(), lower_pts.rend());
            QColor fill = te.color;
            fill.setAlpha(80);
            p.setRenderHint(QPainter::Antialiasing, false);
            p.setBrush(fill);
            p.setPen(Qt::NoPen);
            p.drawPolygon(poly.data(), static_cast<int>(poly.size()));
            p.setBrush(Qt::NoBrush);
        }
        // Then the line on top: where a pixel column holds a single sample
        // the band has no height, and that sample (a peak, say) would not
        // show at all.
    }

    // ------------------------------------------------------------------
    // ZOOMED-OUT line: draw per-pixel min-max segments with gap bridging.
    // ------------------------------------------------------------------
    p.setPen(QPen(te.color, 1));
    int prev_top = INT_MAX, prev_bot = INT_MAX;

    for (int px = 0; px < W; px++) {
        float mn = te.cache.pix_min[static_cast<size_t>(px)];
        float mx = te.cache.pix_max[static_cast<size_t>(px)];
        if (mn == std::numeric_limits<float>::max()) {
            prev_top = prev_bot = INT_MAX;
            continue;
        }
        int top = valueToPixel(mx, pr, ymin, ymax);
        int bot = valueToPixel(mn, pr, ymin, ymax);

        if (prev_top != INT_MAX) {
            if      (bot < prev_top) bot = prev_top;
            else if (top > prev_bot) top = prev_bot;
        }
        prev_top = valueToPixel(mx, pr, ymin, ymax);
        prev_bot = valueToPixel(mn, pr, ymin, ymax);

        if (top > bot) std::swap(top, bot);
        if (top == bot) p.drawPoint(pr.left() + px, top);
        else            p.drawLine(pr.left() + px, top, pr.left() + px, bot);
    }
}

// ---------------------------------------------------------------------------
// Measurement overlay
// ---------------------------------------------------------------------------

void PlotWidget::drawMeasurement(QPainter& p, const QRect& pr,
                                  float ymin, float ymax)
{
    if (meas_count_ == 0) return;

    // Colors: P1 = yellow, P2 = cyan-green
    const QColor col1(255, 200,   0);
    const QColor col2(  0, 220, 140);

    auto drawMarker = [&](int64_t s, double v, QColor col, const QString& tag) {
        int x = sampleToPixel(s, pr);
        int y = valueToPixel(static_cast<float>(v), pr, ymin, ymax);
        y = std::clamp(y, pr.top(), pr.bottom());

        // Vertical dashed line
        QPen dpen(col, 1, Qt::DashLine);
        p.setPen(dpen);
        p.drawLine(x, pr.top(), x, pr.bottom());

        // Horizontal tick at the value
        p.setPen(QPen(col, 2));
        p.drawLine(x - 6, y, x + 6, y);

        // Label
        p.setPen(col);
        QFont f = font(); f.setPointSize(8); f.setBold(true); p.setFont(f);
        p.drawText(x + 4, pr.top() + 14, tag);
    };

    drawMarker(meas_s1_, meas_v1_, col1, "P1");

    if (meas_count_ == 2) {
        drawMarker(meas_s2_, meas_v2_, col2, "P2");

        // Horizontal distance line between the two marker x positions
        int x1 = sampleToPixel(meas_s1_, pr);
        int x2 = sampleToPixel(meas_s2_, pr);
        int ym = pr.top() + 24;
        p.setPen(QPen(QColor(180, 180, 60), 1, Qt::DotLine));
        p.drawLine(x1, ym, x2, ym);
    }
}

// ---------------------------------------------------------------------------
// paintEvent
// ---------------------------------------------------------------------------

void PlotWidget::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing, false);

    QRect pr = plotRect();

    p.fillRect(rect(), theme_.bg_outer);
    p.fillRect(pr,     theme_.bg_plot);

    // Title
    if (!plot_title_.isEmpty()) {
        QFont tf = font(); tf.setPointSize(10); tf.setBold(true); p.setFont(tf);
        p.setPen(theme_.legend_text);
        p.drawText(QRect(ML, 0, width() - ML - MR, MT_TITLE),
                   Qt::AlignHCenter | Qt::AlignVCenter, plot_title_);
    }

    if (traces_.empty() || view_end_ <= view_start_) {
        QColor tc = theme_.axis_text; tc.setAlpha(160);
        p.setPen(tc);
        p.drawText(pr, Qt::AlignCenter, "No traces loaded.\nFile › Open File… (Ctrl+O), or Open NPY/NPZ as Traces…");
        return;
    }

    // Build (or reuse) per-pixel min/max caches — one pass per trace per frame.
    const int W = pr.width();
    for (auto& te : traces_)
        buildTraceCache(te, W);

    float ymin = -1.0f, ymax = 1.0f;

    if (stacked_) {
        // Shared vertical grid (sample position reference lines span all lanes).
        p.setPen(QPen(theme_.grid, 1));
        for (int i = 1; i < 10; i++) {
            int x = pr.left() + pr.width() * i / 10;
            p.drawLine(x, pr.top(), x, pr.bottom());
        }

        QFont lane_f = font(); lane_f.setPointSize(8); p.setFont(lane_f);
        auto lanes = computeLanes(pr);
        for (size_t li = 0; li < lanes.size(); li++) {
            const LaneInfo& lane = lanes[li];
            const TraceEntry& te = traces_[static_cast<size_t>(lane.trace_idx)];

            // Divider between lanes
            if (li > 0) {
                p.setPen(theme_.border);
                p.drawLine(lane.rect.left(), lane.rect.top(), lane.rect.right(), lane.rect.top());
            }

            // Zero reference line within the lane
            int mid_y = valueToPixel(0.0f, lane.rect, lane.ymin, lane.ymax);
            if (mid_y >= lane.rect.top() && mid_y <= lane.rect.bottom()) {
                p.setPen(QPen(theme_.grid, 1, Qt::DotLine));
                p.drawLine(lane.rect.left(), mid_y, lane.rect.right(), mid_y);
            }

            renderTrace(te, p, lane.rect, lane.ymin, lane.ymax);

            // Per-lane label (trace name) + its own min/max range — drawn on
            // a translucent backing chip so they stay legible over dense
            // traces whose color would otherwise blend into the label text.
            QString range_lbl = QString("%1 / %2")
                .arg(static_cast<double>(lane.ymax), 0, 'g', 3)
                .arg(static_cast<double>(lane.ymin), 0, 'g', 3);
            QFontMetrics fm(lane_f);
            int name_w  = fm.horizontalAdvance(te.label);
            int range_w = fm.horizontalAdvance(range_lbl);

            QColor bg = theme_.bg_plot; bg.setAlpha(200);
            p.fillRect(QRect(lane.rect.left(), lane.rect.top(), name_w + 8, 15), bg);
            p.fillRect(QRect(lane.rect.right() - range_w - 7, lane.rect.top(), range_w + 7, 15), bg);

            p.setPen(te.color);
            p.drawText(QRect(lane.rect.left() + 4, lane.rect.top() + 1,
                             lane.rect.width() - 8, 14),
                       Qt::AlignLeft | Qt::AlignTop, te.label);
            p.setPen(theme_.axis_text);
            p.drawText(QRect(lane.rect.left() + 4, lane.rect.top() + 1,
                             lane.rect.width() - 8, 14),
                       Qt::AlignRight | Qt::AlignTop, range_lbl);
        }
    } else {
        computeYRange(ymin, ymax);
        // Sticky range: expand eagerly, never auto-shrink (prevents flicker while panning).
        // Reset by resetView() or clearTraces().
        if (ymin < sticky_ymin_) sticky_ymin_ = ymin;
        if (ymax > sticky_ymax_) sticky_ymax_ = ymax;
        ymin = sticky_ymin_;
        ymax = sticky_ymax_;
        // Apply Y-axis zoom (Ctrl+scroll): expand/contract range around centre.
        if (y_scale_ != 1.0f) {
            float center = (ymin + ymax) * 0.5f;
            float half   = (ymax - ymin) * 0.5f * y_scale_;
            ymin = center - half;
            ymax = center + half;
        }
        last_ymin_ = ymin;
        last_ymax_ = ymax;

        // Grid
        p.setPen(QPen(theme_.grid, 1));
        for (int i = 1; i < 5; i++) {
            int y = pr.top() + pr.height() * i / 5;
            p.drawLine(pr.left(), y, pr.right(), y);
        }
        for (int i = 1; i < 10; i++) {
            int x = pr.left() + pr.width() * i / 10;
            p.drawLine(x, pr.top(), x, pr.bottom());
        }

        // Traces
        for (auto& te : traces_)
            renderTrace(te, p, pr, ymin, ymax);
    }

    // Threshold lines (a single shared Y range — not meaningful per-lane)
    if (show_thresholds_ && !stacked_) {
        const QColor thr_color(214, 39, 40, 230);  // matplotlib red
        QPen thr_pen(thr_color, 1.2, Qt::DashLine);
        QFont tf = font(); tf.setPointSize(8); tf.setBold(true);
        auto drawThrLine = [&](double tv) {
            int ty = valueToPixel(static_cast<float>(tv), pr, ymin, ymax);
            if (ty >= pr.top() && ty <= pr.bottom()) {
                p.setPen(thr_pen);
                p.drawLine(pr.left(), ty, pr.right(), ty);
                p.setFont(tf);
                p.setPen(thr_color);
                p.drawText(pr.left() + 4, ty - 3, QString("%1").arg(tv, 0, 'f', 2));
            }
        };
        drawThrLine(threshold_pos_);
        if (!threshold_one_sided_) drawThrLine(threshold_neg_);
    }

    // Crop range overlays (drawn on top of traces)
    if (!crop_ranges_.empty()) {
        // Two alternating green hues for hand-picked ranges; two alternating
        // blue/violet hues for ranges added by the repeat generator (Crop &
        // Merge dialog), so a repeat set visibly stands apart from the rest.
        const QColor fill_colors[2]        = { QColor(60, 200,  80, 45),  QColor(60, 200, 160, 45)  };
        const QColor line_colors[2]        = { QColor(80, 220,  80, 200), QColor(80, 220, 160, 200) };
        const QColor repeat_fill_colors[2] = { QColor(70, 130, 230, 45),  QColor(140, 100, 230, 45) };
        const QColor repeat_line_colors[2] = { QColor(90, 150, 240, 200), QColor(160, 120, 240, 200) };
        QFont cf = font(); cf.setPointSize(8); cf.setBold(true);
        for (int i = 0; i < static_cast<int>(crop_ranges_.size()); i++) {
            int x1 = sampleToPixel(crop_ranges_[i].first,  pr);
            int x2 = sampleToPixel(crop_ranges_[i].second, pr);
            x1 = std::clamp(x1, pr.left(), pr.right());
            x2 = std::clamp(x2, pr.left(), pr.right());
            if (x1 >= x2) continue;
            bool is_repeat = i < static_cast<int>(crop_range_is_repeat_.size()) && crop_range_is_repeat_[i];
            const QColor& fc = is_repeat ? repeat_fill_colors[i & 1] : fill_colors[i & 1];
            const QColor& lc = is_repeat ? repeat_line_colors[i & 1] : line_colors[i & 1];
            drawBand(p, pr, x1, x2, fc, QPen(lc, 1));
            p.setFont(cf);
            p.setPen(lc);
            p.drawText(x1 + 3, pr.top() + 13,
                       is_repeat ? QString("#%1 rep").arg(i + 1) : QString("#%1").arg(i + 1));
        }
    }

    // Pattern bands — behind the measurement, labelled along the top.
    if (!pattern_bands_.empty()) {
        QFont bf = font(); bf.setPointSize(8); bf.setBold(true);
        p.setFont(bf);
        const QFontMetrics fm(bf);
        for (const auto& b : pattern_bands_) {
            int x1 = sampleToPixel(b.start, pr);
            int x2 = sampleToPixel(b.end,   pr);
            if (x2 < pr.left() || x1 > pr.right()) continue;
            x1 = std::clamp(x1, pr.left(), pr.right());
            x2 = std::clamp(x2, pr.left(), pr.right());
            if (x2 <= x1) x2 = x1 + 1;
            QColor fill = b.color; fill.setAlpha(b.aligned ? 34 : 22);
            QColor edge = b.color; edge.setAlpha(200);
            drawBand(p, pr, x1, x2, fill, QPen(edge, 1, b.aligned ? Qt::SolidLine : Qt::DashLine));
            const QString text = fm.elidedText(b.label + (b.aligned ? "  ✓" : ""),
                                               Qt::ElideRight, std::max(0, x2 - x1 - 6));
            if (!text.isEmpty()) {
                p.setPen(edge);
                p.drawText(x1 + 4, pr.top() + 13, text);
            }
        }
    }

    // The instruction strip's highlighted range, across the plot.
    if (highlight_end_ > highlight_start_) {
        const double len = static_cast<double>(view_end_ - view_start_);
        if (len > 0) {
            int x1 = pr.left() + static_cast<int>((highlight_start_ - view_start_) * pr.width() / len);
            int x2 = pr.left() + static_cast<int>(std::ceil((highlight_end_ - view_start_) * pr.width() / len));
            if (x2 >= pr.left() && x1 <= pr.right()) {
                x1 = std::clamp(x1, pr.left(), pr.right());
                x2 = std::clamp(std::max(x2, x1 + 1), pr.left(), pr.right());
                drawBand(p, pr, x1, x2, QColor(245, 165, 36, 40), QPen(QColor(245, 165, 36, 200), 1));
            }
        }
    }
    // The strip span under the pointer, faintly: which part of the curve it
    // covers is hard to tell from the strip alone at ~85 samples a cycle.
    // Its values show value_lag later, so the band is shifted by that, as the
    // highlight band is (which is already on the curve).
    const double hover_lag = track_ ? track_->value_lag : 0;
    if (hover_end_ > hover_start_ &&
        (hover_start_ + hover_lag != highlight_start_ || hover_end_ + hover_lag != highlight_end_)) {
        const double len = static_cast<double>(view_end_ - view_start_);
        if (len > 0) {
            int x1 = pr.left() + static_cast<int>((hover_start_ + hover_lag - view_start_) * pr.width() / len);
            int x2 = pr.left() + static_cast<int>(std::ceil((hover_end_ + hover_lag - view_start_) * pr.width() / len));
            if (x2 >= pr.left() && x1 <= pr.right()) {
                x1 = std::clamp(x1, pr.left(), pr.right());
                x2 = std::clamp(std::max(x2, x1 + 1), pr.left(), pr.right());
                QColor fill = theme_.axis_text;
                fill.setAlpha(28);
                drawBand(p, pr, x1, x2, fill, QPen(Qt::NoPen));
            }
        }
    }

    // Match-marker overlay (e.g. template-match hits) — amber, thin outline only
    // so many closely-spaced hits stay legible; read-only, no drag/edit affordance.
    if (!match_markers_.empty()) {
        const QColor fc(255, 176, 0, 40);
        const QColor lc(255, 176, 0, 200);
        QFont mf = font(); mf.setPointSize(8); mf.setBold(true);
        for (int i = 0; i < static_cast<int>(match_markers_.size()); i++) {
            int x1 = sampleToPixel(match_markers_[i].first,  pr);
            int x2 = sampleToPixel(match_markers_[i].second, pr);
            x1 = std::clamp(x1, pr.left(), pr.right());
            x2 = std::clamp(x2, pr.left(), pr.right());
            if (x1 >= x2) continue;
            drawBand(p, pr, x1, x2, fc, QPen(lc, 1, Qt::DashLine));
            p.setFont(mf);
            p.setPen(lc);
            p.drawText(x1 + 3, pr.bottom() - 5, QString("M%1").arg(i + 1));
        }
    }

    // Measurement overlay (drawn on top of traces) — a single shared Y range
    // isn't meaningful per-lane, so skip it in stacked mode.
    if (!stacked_) drawMeasurement(p, pr, ymin, ymax);

    // Border
    p.setPen(theme_.border);
    p.drawRect(pr);
    if (track_) drawTrack(p, pr);

    // Steps left out at this zoom (kWholeTraceViewLimit): say so, or the
    // traces look as if the pipeline did nothing.
    {
        QString skipped;
        for (const auto& te : traces_)
            if (te.visible && te.cache.valid && !te.cache.skipped.isEmpty()) { skipped = te.cache.skipped; break; }
        if (!skipped.isEmpty()) {
            QFont nf = font(); nf.setPointSize(9); p.setFont(nf);
            const QString note = QString("%1 not applied at this zoom — zoom in to %2M samples or fewer")
                                     .arg(skipped).arg(kWholeTraceViewLimit / 1'000'000);
            const QRect box = p.fontMetrics().boundingRect(note).adjusted(-6, -3, 6, 3)
                                  .translated(pr.left() + 8 - p.fontMetrics().boundingRect(note).left(),
                                              pr.top() + 22 - p.fontMetrics().boundingRect(note).top());
            QColor bg = theme_.bg_plot;
            bg.setAlpha(220);
            p.fillRect(box, bg);
            p.setPen(theme_.axis_text);
            p.drawRect(box);
            p.drawText(box, Qt::AlignCenter, note);
        }
    }

    // Axis name labels
    if (!axis_label_x_.isEmpty() || !axis_label_y_.isEmpty()) {
        QFont lf = font(); lf.setPointSize(9); lf.setBold(false); p.setFont(lf);
        p.setPen(theme_.axis_text);
        if (!axis_label_x_.isEmpty())
            p.drawText(QRect(pr.left(), height() - 18, pr.width(), 18),
                       Qt::AlignHCenter | Qt::AlignVCenter, axis_label_x_);
        if (!axis_label_y_.isEmpty()) {
            p.save();
            p.translate(12, pr.top() + pr.height() / 2);
            p.rotate(-90);
            p.drawText(QRect(-pr.height()/2, -14, pr.height(), 16),
                       Qt::AlignHCenter | Qt::AlignVCenter, axis_label_y_);
            p.restore();
        }
    }

    // X-axis labels
    p.setPen(theme_.axis_text);
    QFont f = font(); f.setPointSize(8); p.setFont(f);

    const int axis_y = pr.bottom() + trackH();   // below the instruction strip
    for (int i = 0; i <= 6; i++) {
        int64_t s = view_start_ + (view_end_ - view_start_) * i / 6;
        int     x = pr.left() + pr.width() * i / 6;
        p.drawLine(x, axis_y, x, axis_y + 4);

        // Label in the pipeline's own output domain — e.g. after a
        // decimating stage (Window/Stride Resample) the axis should read in
        // resampled-sample units, not raw-sample units, even though pixel
        // position (x, above) stays raw-sample-based so pan/zoom/crop keep
        // working in raw coordinates.
        int64_t label_idx = s;
        for (const auto& t : transforms_) label_idx = t->transformedCount(label_idx);

        double sv = static_cast<double>(label_idx) * x_label_scale_ + x_label_offset_;
        QString lbl;
        if (x_label_scale_ == 1.0 && x_label_offset_ == 0.0) {
            // Raw/resampled sample index — use integer formatting with k/M suffixes.
            if      (label_idx >= 1'000'000) lbl = QString("%1M").arg(label_idx / 1'000'000.0, 0, 'f', 2);
            else if (label_idx >= 1'000)     lbl = QString("%1k").arg(label_idx / 1'000.0,     0, 'f', 1);
            else                             lbl = QString::number(label_idx);
        } else {
            // Scaled axis (e.g. Hz) — use SI prefixes.
            double av = std::abs(sv);
            if      (av < 1e-12) lbl = "0";
            else if (av >= 1e9)  lbl = QString("%1G").arg(sv / 1e9,  0, 'f', 2);
            else if (av >= 1e6)  lbl = QString("%1M").arg(sv / 1e6,  0, 'f', 2);
            else if (av >= 1e3)  lbl = QString("%1k").arg(sv / 1e3,  0, 'f', 1);
            else if (av >= 1.0)  lbl = QString("%1").arg(sv,          0, 'f', 1);
            else if (av >= 1e-3) lbl = QString("%1m").arg(sv * 1e3,  0, 'f', 1);
            else                 lbl = QString("%1µ").arg(sv * 1e6,  0, 'f', 1);
        }
        p.drawText(x - 28, axis_y + 6, 56, 20, Qt::AlignCenter, lbl);
    }

    // Y-axis labels (a single shared Y range isn't meaningful per-lane —
    // each lane already shows its own min/max next to its name)
    if (!stacked_) {
        for (int i = 0; i <= 5; i++) {
            float v  = ymin + (ymax - ymin) * i / 5;
            int   py = pr.bottom() - pr.height() * i / 5;
            p.drawLine(pr.left() - 4, py, pr.left(), py);
            QString lbl = QString::number(static_cast<double>(v), 'g', 4);
            p.drawText(0, py - 9, ML - 6, 18, Qt::AlignRight | Qt::AlignVCenter, lbl);
        }
    }

    // Legend (skipped in stacked mode — each lane already carries its own label)
    if (!stacked_) {
        QFont lf = font(); lf.setPointSize(8); p.setFont(lf);
        int lx = pr.right() - 6;
        int ly = pr.top() + 8;

        // Count entries so we can draw a matching background rect first
        int n_legend = 0;
        for (const auto& te : traces_) if (te.visible) n_legend++;
        if (show_thresholds_) n_legend += threshold_one_sided_ ? 1 : 2;
        if (n_legend > 0) {
            QRect bg(lx - 168, ly - 6, 172, n_legend * 18 + 4);
            p.fillRect(bg, theme_.bg_plot);
            p.setPen(QPen(theme_.border, 1));
            p.drawRect(bg);
        }

        for (const auto& te : traces_) {
            if (!te.visible) continue;
            if (te.filled) {
                QColor swatch = te.color; swatch.setAlpha(80);
                p.fillRect(lx - 18, ly - 5, 18, 10, swatch);
                p.setPen(QPen(te.color, 1));
                p.drawRect(lx - 18, ly - 5, 18, 10);
            } else {
                p.setPen(QPen(te.color, 2));   // 2 px so the colour reads at a glance
                p.drawLine(lx - 18, ly, lx, ly);
            }
            p.setPen(theme_.legend_text);
            p.drawText(lx - 150, ly - 8, 128, 16, Qt::AlignRight, te.label);
            ly += 18;
        }
        if (show_thresholds_) {
            const QColor thr_color(220, 120, 0, 230);
            p.setPen(QPen(thr_color, 1, Qt::DashLine));
            p.drawLine(lx - 18, ly, lx, ly);
            p.setPen(theme_.legend_text);
            p.drawText(lx - 150, ly - 8, 128, 16, Qt::AlignRight,
                       threshold_one_sided_
                           ? QString("Threshold (%1)").arg(threshold_pos_, 0, 'f', 1)
                           : QString("Threshold (±%1)").arg(threshold_pos_, 0, 'f', 1));
            if (!threshold_one_sided_) ly += 18;  // no second line needed
        }
    }

    // Pending cut overlay (CropSelect mode: drag done, waiting for Enter)
    if (pending_cut_start_ >= 0) {
        int x1 = std::clamp(sampleToPixel(pending_cut_start_, pr), pr.left(), pr.right());
        int x2 = std::clamp(sampleToPixel(pending_cut_end_,   pr), pr.left(), pr.right());
        if (x1 > x2) std::swap(x1, x2);
        if (x2 > x1) {
            drawBand(p, pr, x1, x2, QColor(255, 140, 0, 60), QPen(QColor(255, 160, 0, 220), 1, Qt::DashLine));
            QFont cf = font(); cf.setPointSize(8); cf.setBold(true); p.setFont(cf);
            p.setPen(QColor(255, 160, 0, 220));
            p.drawText(x1 + 4, pr.top() + 14, "Cut? [↵ confirm  Esc cancel]");
        }
    }

    // BoxZoom / CropSelect rubber-band overlay
    if (rubber_band_active_) {
        int x1 = std::clamp(rubber_band_start_.x(),   pr.left(), pr.right());
        int x2 = std::clamp(rubber_band_current_.x(), pr.left(), pr.right());
        if (x1 > x2) std::swap(x1, x2);
        QRect band(x1, pr.top(), x2 - x1, pr.height());

        bool is_crop = (mode_ == InteractionMode::CropSelect);
        QColor fill_c = is_crop ? QColor( 60, 200,  80, 50) : QColor(100, 160, 255, 50);
        QColor edge_c = is_crop ? QColor( 80, 220,  80, 200) : QColor(120, 180, 255, 200);

        drawBand(p, pr, x1, x2, fill_c, QPen(edge_c, 1));
        p.setPen(QPen(edge_c, 1, Qt::DashLine));
        p.drawRect(band);
    }
}

// ---------------------------------------------------------------------------
// Mouse / wheel interaction
// ---------------------------------------------------------------------------

void PlotWidget::mousePressEvent(QMouseEvent* e) {
    if (e->button() != Qt::LeftButton) return;

    QRect pr = plotRect();

    if (track_ && trackRect(pr).adjusted(0, -2, 0, 4).contains(e->pos())) {
        bool fn = false;
        if (const auto* sp = trackSpanAt(e->pos().x(), e->pos().y(), pr, fn))
            emit instructionClicked(static_cast<int>(sp->row), fn);
        return;
    }

    if (mode_ == InteractionMode::Measure) {
        if (!pr.contains(e->pos())) return;
        int64_t s = pixelToSample(e->pos().x(), pr);
        double  v;
        if (stacked_) {
            // Read the value from whichever lane the cursor is over, using
            // that trace's own (independently auto-scaled) range.
            v = std::numeric_limits<double>::quiet_NaN();
            for (const auto& lane : computeLanes(pr)) {
                if (e->pos().y() >= lane.rect.top() && e->pos().y() <= lane.rect.bottom()) {
                    v = pixelToValue(e->pos().y(), lane.rect, lane.ymin, lane.ymax);
                    break;
                }
            }
        } else {
            v = pixelToValue(e->pos().y(), pr, last_ymin_, last_ymax_);
        }
        s = std::clamp(s, view_start_, view_end_);

        if (meas_count_ < 2) {
            if (meas_count_ == 0) { meas_s1_ = s; meas_v1_ = v; meas_count_ = 1; }
            else                  { meas_s2_ = s; meas_v2_ = v; meas_count_ = 2; }
        } else {
            // Third click: start a new pair
            meas_s1_ = s; meas_v1_ = v; meas_count_ = 1;
        }

        emit measurementUpdated(meas_s1_, meas_v1_, meas_s2_, meas_v2_,
                                 meas_count_ == 2);
        update();
        return;
    }

    if (mode_ == InteractionMode::BoxZoom ||
        mode_ == InteractionMode::CropSelect) {
        if (!pr.contains(e->pos())) return;
        notifyBeforeViewChange();
        rubber_band_active_  = true;
        rubber_band_start_   = e->pos();
        rubber_band_current_ = e->pos();
        update();
        return;
    }

    if (mode_ == InteractionMode::AlignDrag) {
        if (!pr.contains(e->pos())) return;
        int idx = stacked_ ? laneIndexAt(e->pos().y(), pr)
                            : nearestTrace(e->pos().x(), e->pos().y(), pr);
        if (idx < 0) return;
        align_drag_idx_          = idx;
        align_drag_sample_origin_ = pixelToSample(e->pos().x(), pr);
        align_drag_shift_origin_  = traces_[static_cast<size_t>(idx)].shift;
        emit alignDragStarted();
        setCursor(Qt::SizeHorCursor);
        return;
    }

    // Pan — snapshot before drag gesture begins
    notifyBeforeViewChange();
    dragging_            = true;
    drag_origin_         = e->pos();
    drag_start_at_press_ = view_start_;
    drag_end_at_press_   = view_end_;
    setCursor(Qt::ClosedHandCursor);
}

void PlotWidget::mouseMoveEvent(QMouseEvent* e) {
    // Hovering the strip, with no button held (a pan, box zoom or align drag
    // may pass over it and must keep going).
    if (track_ && e->buttons() == Qt::NoButton) {
        const QRect pr = plotRect();
        const QRect hit = trackRect(pr).adjusted(0, -2, 0, 4);
        if (hit.contains(e->pos())) {
            // An anchor's marker first: it sits on top of the instruction
            // row and says what it pins, which the span's tooltip doesn't.
            const QRect ar = (trackInsRect(pr).isNull() ? trackFnRect(pr) : trackInsRect(pr));
            if (track_->anchor_tips.size() == track_->anchors.size() && e->pos().y() >= ar.bottom() - 8) {
                const double vs = static_cast<double>(view_start_), len = static_cast<double>(view_end_ - view_start_);
                for (size_t i = 0; len > 0 && i < track_->anchors.size(); i++) {
                    const double x = pr.left() + (track_->anchors[i] - vs) * pr.width() / len;
                    if (std::fabs(x - e->pos().x()) > 4) continue;
                    setHover(nullptr, false);
                    QToolTip::showText(e->globalPosition().toPoint(), track_->anchor_tips[i], this,
                                       QRect(static_cast<int>(x) - 4, ar.bottom() - 8, 9, 10));
                    return;
                }
            }
            bool fn = false;
            const auto* sp = trackSpanAt(e->pos().x(), e->pos().y(), pr, fn);
            setHover(sp, fn);
            // With the row's rect, Qt hides the tip once the cursor leaves
            // that row, so the other row's tip shows when moving onto it.
            QRect row = hit;
            const QRect ir = trackInsRect(pr);
            if (!trackFnRect(pr).isNull() && !ir.isNull()) {
                if (fn) row.setBottom(ir.top() - 1);
                else    row.setTop(ir.top());
            }
            if (sp && track_->tooltip) QToolTip::showText(e->globalPosition().toPoint(), track_->tooltip(*sp, fn), this, row);
            else QToolTip::hideText();
            return;
        }
        setHover(nullptr, false);
    }
    if (mode_ == InteractionMode::BoxZoom ||
        mode_ == InteractionMode::CropSelect) {
        if (rubber_band_active_) {
            rubber_band_current_ = e->pos();
            update();
        }
        return;
    }

    if (mode_ == InteractionMode::AlignDrag && align_drag_idx_ >= 0) {
        QRect   pr      = plotRect();
        int64_t cur_s   = pixelToSample(e->pos().x(), pr);
        int64_t delta   = cur_s - align_drag_sample_origin_;
        auto&   te      = traces_[static_cast<size_t>(align_drag_idx_)];
        int32_t new_shift = align_drag_shift_origin_ - static_cast<int32_t>(delta);
        if (te.shift != new_shift) {
            te.shift       = new_shift;
            te.cache.valid = false;
            update();
        }
        return;
    }

    if (!dragging_ || mode_ != InteractionMode::Pan) return;

    QRect   pr    = plotRect();
    int64_t vlen  = drag_end_at_press_ - drag_start_at_press_;
    int     dx    = e->pos().x() - drag_origin_.x();
    int64_t delta = -static_cast<int64_t>(dx) * vlen / pr.width();

    view_start_ = drag_start_at_press_ + delta;
    view_end_   = drag_end_at_press_   + delta;

    keepViewInside(view_start_, view_end_, total_samples_);

    emit viewChanged(view_start_, view_end_, total_samples_);
    update();
}

void PlotWidget::mouseReleaseEvent(QMouseEvent* e) {
    if (e->button() != Qt::LeftButton) return;

    if ((mode_ == InteractionMode::BoxZoom ||
         mode_ == InteractionMode::CropSelect) && rubber_band_active_) {
        rubber_band_active_ = false;

        QRect pr = plotRect();
        int x1 = std::clamp(rubber_band_start_.x(),   pr.left(), pr.right());
        int x2 = std::clamp(rubber_band_current_.x(), pr.left(), pr.right());
        if (x1 > x2) std::swap(x1, x2);

        // Require a minimum drag width (5 px) to avoid accidental clicks
        if (x2 - x1 >= 5) {
            int64_t s1 = pixelToSample(x1, pr);
            int64_t s2 = pixelToSample(x2, pr);
            s1 = std::clamp(s1, INT64_C(0), total_samples_);
            s2 = std::clamp(s2, INT64_C(0), total_samples_);
            if (s2 > s1) {
                if (mode_ == InteractionMode::BoxZoom) {
                    view_start_ = s1;
                    view_end_   = s2;
                    emit viewChanged(view_start_, view_end_, total_samples_);
                } else if (crop_auto_confirm_) {
                    // Single-shot region pickers: commit immediately, no
                    // Enter needed (see setCropAutoConfirm()).
                    crop_ranges_.push_back({s1, s2});
                    crop_range_is_repeat_.push_back(false);
                    emit cropRangesChanged();
                } else {
                    // CropSelect: stage as pending — user presses Enter to confirm, Escape to cancel
                    pending_cut_start_ = s1;
                    pending_cut_end_   = s2;
                }
            }
        }
        update();
        return;
    }

    if (mode_ == InteractionMode::AlignDrag && align_drag_idx_ >= 0) {
        align_drag_idx_ = -1;
        applyModeCursor();
        emit traceShiftsChanged();
        return;
    }

    if (dragging_) {
        dragging_ = false;
        applyModeCursor();
    }
}

void PlotWidget::wheelEvent(QWheelEvent* e) {
    // One snapshot per scroll burst (debounced 400 ms)
    if (!wheel_snap_done_) {
        wheel_snap_done_ = true;
        notifyBeforeViewChange();
    }
    wheel_debounce_->start();

    // Ctrl+scroll or Shift+scroll → Y-axis zoom (expand/contract amplitude range)
    if (e->modifiers() & (Qt::ControlModifier | Qt::ShiftModifier)) {
        setYScale(y_scale_ * ((e->angleDelta().y() > 0) ? 0.75f : 1.0f / 0.75f));
        return;
    }

    QRect   pr   = plotRect();
    int64_t vlen = view_end_ - view_start_;

    double frac = (e->position().x() - pr.left()) / pr.width();
    frac = std::clamp(frac, 0.0, 1.0);

    int64_t pivot   = view_start_ + static_cast<int64_t>(frac * vlen);
    double  factor  = (e->angleDelta().y() > 0) ? 0.65 : 1.0 / 0.65;
    int64_t new_len = std::max(INT64_C(10), static_cast<int64_t>(vlen * factor));

    view_start_ = pivot - static_cast<int64_t>(frac * new_len);
    view_end_   = view_start_ + new_len;

    keepViewInside(view_start_, view_end_, total_samples_);

    emit viewChanged(view_start_, view_end_, total_samples_);
    update();
}

void PlotWidget::resizeEvent(QResizeEvent*) {
    update();
}

void PlotWidget::keyPressEvent(QKeyEvent* ev) {
    if (mode_ == InteractionMode::CropSelect && pending_cut_start_ >= 0) {
        if (ev->key() == Qt::Key_Return || ev->key() == Qt::Key_Enter) {
            crop_ranges_.push_back({pending_cut_start_, pending_cut_end_});
            crop_range_is_repeat_.push_back(false);
            pending_cut_start_ = pending_cut_end_ = -1;
            emit cropRangesChanged();
            update();
            ev->accept();
            return;
        }
        if (ev->key() == Qt::Key_Escape) {
            pending_cut_start_ = pending_cut_end_ = -1;
            update();
            ev->accept();
            return;
        }
    }
    // Esc drops the highlighted range, so the plot can be read without it.
    if (ev->key() == Qt::Key_Escape && hasHighlight()) {
        setHighlightBand(0, 0);
        emit highlightCleared();
        ev->accept();
        return;
    }
    // Before the plain arrows below, which would take Alt+arrow as a step too.
    if (track_ && (ev->modifiers() & Qt::AltModifier) &&
        (ev->key() == Qt::Key_Left || ev->key() == Qt::Key_Right)) {
        emit instructionSibling(ev->key() == Qt::Key_Right ? 1 : -1);
        ev->accept();
        return;
    }
    // Walking along the strip from the highlighted span, so the neighbours
    // of a peak are a key press away rather than a pixel-exact click.
    if (track_ && highlight_end_ > highlight_start_ &&
        (ev->key() == Qt::Key_Left || ev->key() == Qt::Key_Right)) {
        emit instructionStep(ev->key() == Qt::Key_Right ? 1 : -1, ev->modifiers() & Qt::ShiftModifier);
        ev->accept();
        return;
    }
    QWidget::keyPressEvent(ev);
}

void PlotWidget::leaveEvent(QEvent* e) {
    if (track_) setHover(nullptr, false);
    QWidget::leaveEvent(e);
}

// ---------------------------------------------------------------------------
// Publication figures
// ---------------------------------------------------------------------------

void PlotWidget::contextMenuEvent(QContextMenuEvent* e) {
    if (traces_.empty()) return;
    QMenu menu(this);
    QAction* exp  = menu.addAction("Export Figure…");
    QAction* copy = menu.addAction("Copy Figure");
    exp->setToolTip("PDF, SVG or PNG, sized for a paper, thesis or slide");
    copy->setToolTip("Copy the figure to the clipboard (for slides and documents)");
    QAction* chosen = menu.exec(e->globalPos());
    if (chosen == exp)  showFigureExportDialog(this, window());
    if (chosen == copy) copyFigureToClipboard(this);
}

void PlotWidget::setAxisMeta(double seconds_per_sample, int64_t raw_offset,
                             double y_scale, const QString& y_unit) {
    meta_dt_ = seconds_per_sample;
    meta_raw_offset_ = raw_offset;
    meta_y_scale_ = y_scale;
    meta_y_unit_ = y_unit;
    meta_known_ = true;
    emit dataChanged();
}

void PlotWidget::clearAxisPositions() {
    if (!meta_known_ && meta_raw_offset_ == 0) return;
    meta_known_ = false;
    meta_raw_offset_ = 0;
    emit dataChanged();
}

void PlotWidget::jumpToRange(int64_t start, int64_t end) {
    if (start == view_start_ && end == view_end_) return;
    notifyBeforeViewChange();
    setViewRange(start, end);
}

FigureData PlotWidget::figureData(int columns) {
    FigureData d;
    d.title   = plot_title_;
    d.x_label = axis_label_x_;
    d.y_label = axis_label_y_;
    if (traces_.empty() || view_end_ <= view_start_) return d;

    // Axis units. A plain sample axis is exported in raw sample positions
    // (so it can be converted to time); a scaled one (e.g. Hz) uses the same
    // mapping as the on-screen tick labels.
    const bool sample_axis = x_label_scale_ == 1.0 && x_label_offset_ == 0.0;
    d.x_samples = sample_axis;
    d.dt        = sample_axis ? meta_dt_ : 0.0;
    auto labelOf = [this, sample_axis](double raw) {
        if (sample_axis) return raw + static_cast<double>(meta_raw_offset_);
        const int64_t r = static_cast<int64_t>(std::llround(raw));
        int64_t idx = r;
        for (const auto& t : transforms_) idx = t->transformedCount(idx);
        const double frac = raw - static_cast<double>(r);   // keep sub-sample positions
        return (static_cast<double>(idx) + frac) * x_label_scale_ + x_label_offset_;
    };
    d.x0 = labelOf(static_cast<double>(view_start_));
    d.x1 = labelOf(static_cast<double>(view_end_));

    // Dark-theme colours are tuned for a dark background; on paper use the
    // light theme's equivalents.
    const ThemeTokens& dk = themeTokens(true);
    const ThemeTokens& lt = themeTokens(false);
    auto paperColor = [&](QColor c) {
        for (size_t k = 0; k < dk.traces.size(); k++)
            if (c.rgb() == dk.traces[k].rgb()) { QColor o = lt.traces[k]; o.setAlpha(c.alpha()); return o; }
        if (c.rgb() == dk.muted.rgb()) { QColor o = lt.muted; o.setAlpha(c.alpha()); return o; }
        return c;
    };

    const int64_t view_len = view_end_ - view_start_;
    float lo = std::numeric_limits<float>::max(), hi = std::numeric_limits<float>::lowest();
    for (const auto& te : traces_) {
        if (!te.visible) continue;
        TraceEntry t = te;          // own cache at figure resolution
        t.cache = TraceCache{};
        buildTraceCache(t, columns);
        if (!t.cache.valid) continue;
        FigureSeries se;
        se.label   = te.label;
        se.color   = paperColor(te.color);
        se.filled  = te.filled;
        se.overlay = te.color.alpha() < 255;
        if (!t.cache.samples.empty()) {
            const int64_t n = static_cast<int64_t>(t.cache.samples.size());
            const int64_t raw = std::max<int64_t>(1, t.cache.raw_read);
            for (int64_t i = 0; i < n; i++) {
                const float v = t.cache.samples[static_cast<size_t>(i)];
                if (std::isnan(v)) continue;
                se.x.push_back(labelOf(static_cast<double>(view_start_) + static_cast<double>(i) * raw / n));
                se.y.push_back(v);
                lo = std::min(lo, v); hi = std::max(hi, v);
            }
        } else {
            for (int c = 0; c < columns; c++) {
                const float mn = t.cache.pix_min[static_cast<size_t>(c)];
                const float mx = t.cache.pix_max[static_cast<size_t>(c)];
                if (mn == std::numeric_limits<float>::max()) continue;
                se.x.push_back(labelOf(static_cast<double>(view_start_) + (c + 0.5) * view_len / columns));
                se.ymin.push_back(mn);
                se.ymax.push_back(mx);
                lo = std::min(lo, mn); hi = std::max(hi, mx);
            }
        }
        if (!se.x.empty()) d.series.push_back(std::move(se));
    }

    // The y range on screen, if one has been drawn; otherwise the data's own.
    if (!stacked_ && last_ymax_ > last_ymin_) {
        d.y0 = last_ymin_; d.y1 = last_ymax_;
    } else if (hi > lo) {
        const float pad = (hi - lo) * 0.05f;
        d.y0 = lo - pad; d.y1 = hi + pad;
    } else {
        d.y0 = lo - 1; d.y1 = lo + 1;
    }

    bool raw_traces = !traces_.empty();
    for (const auto& te : traces_) if (!te.file) raw_traces = false;
    if (raw_traces && meta_y_scale_ > 0 && transforms_.empty()) {
        d.y_scale = meta_y_scale_;
        d.y_unit  = meta_y_unit_;
    }

    d.thresholds = show_thresholds_ && !stacked_;
    d.one_sided  = threshold_one_sided_;
    d.thr_pos    = threshold_pos_;
    d.thr_neg    = threshold_neg_;
    for (const auto& b : pattern_bands_)
        d.bands.push_back({labelOf(static_cast<double>(b.start)), labelOf(static_cast<double>(b.end)),
                           b.label, paperColor(b.color)});

    // The instruction strip, as on screen. A row with more spans than the
    // figure has columns would print as noise: it is left out.
    if (track_) {
        const double vs = static_cast<double>(view_start_), ve = static_cast<double>(view_end_);
        auto rowOf = [&](const std::vector<TrackSpan>& list, const std::vector<float>& heat, bool fn,
                         std::vector<FigureTrackSpan>& out) {
            const auto [a, b] = spansIn(list, vs, ve);
            if (a == b || b - a > static_cast<size_t>(columns)) return;
            const bool by_heat = heat.size() == list.size();
            const bool by_dep = !fn && track_->dep.size() == list.size();
            for (size_t i = a; i < b; i++) {
                const TrackSpan& sp = list[i];
                QColor c = sp.color < track_->palette.size() ? track_->palette[sp.color] : QColor(110, 110, 110);
                if (by_heat) c = heatColour(heat[i], track_->heat_lo, track_->heat_hi, QColor(0xD8, 0xD8, 0xD8));
                out.push_back({labelOf(std::max(sp.start, vs)), labelOf(std::min(sp.end, ve)),
                               track_->label ? track_->label(sp, fn) : QString(), c,
                               by_dep ? instructionDepColour(track_->dep[i]) : QColor()});
            }
        };
        rowOf(track_->functions, track_->heat_fn, true, d.track_fn);
        rowOf(track_->instructions, track_->heat, false, d.track_ins);
    }
    return d;
}
