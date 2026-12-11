// Analyze › Instruction Timeline: shows which firmware instruction ran at
// each sample, as a strip under the active plot (PlotWidget::
// setInstructionTrack). The timeline comes from sca-sim-trace, either a CSV
// it wrote or an ELF it is run on from here; instr_timeline.h maps its
// cycles onto the sample axis.

#include "instr_timeline.h"
#include "timeline_native_gui.h"

#include "analysis_registry.h"
#include "gui_common.h"
#include "plot_widget.h"

#include <QApplication>
#include <QCheckBox>
#include <QClipboard>
#include <QComboBox>
#include <QCryptographicHash>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QDateTime>
#include <QDoubleSpinBox>
#include <QSpinBox>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QJsonArray>
#include <QJsonDocument>
#include <QKeyEvent>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMenu>
#include <QMessageBox>
#include <QPointer>
#include <QProcess>
#include <QProcessEnvironment>
#include <QPushButton>
#include <QShortcut>
#include <QSignalBlocker>
#include <QStandardPaths>
#include <QTableWidget>
#include <QScrollArea>
#include <QScreen>
#include <QGuiApplication>
#include <QThreadPool>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <set>

namespace {

const char* kTargets[] = {"auto", "sam4s", "sam4s-refill", "stm32f3", "stm32f3-table", "sim-m3"};
const char* kWindows[] = {"auto", "trigger", "call", "gate"};

// Palette: the InstrKind colours first, then colours for function spans.
std::vector<QColor> trackPalette() {
    return {QColor(107, 114, 128),   // Other
            QColor(139, 124, 246),   // Multiply
            QColor(56, 189, 248),    // Load
            QColor(245, 158, 11),    // Store
            QColor(248, 113, 113),   // Branch
            QColor(75, 85, 99),      // ALU
            QColor(109, 95, 214), QColor(46, 134, 171), QColor(181, 120, 40), QColor(60, 140, 100),
            QColor(150, 80, 140), QColor(90, 110, 160), QColor(160, 100, 80), QColor(80, 130, 130)};
}
constexpr int kFunctionColours = 6, kNFunctionColours = 8;

// --- Placing and ranking, off the GUI thread ---
// A full 255-iteration timeline has millions of rows: reading it, building
// the strip, scoring the curve against it and ranking take seconds there,
// which would freeze the window on every lag or threshold change. Each step
// reads only copies made on the GUI thread (the timeline and the curve are
// shared and never changed once made), runs on the thread pool, and hands its
// result back only if nothing newer has started since: each job carries the
// generation it was started in, and a newer job bumps it.

// The decimals the Above box shows `v` with: two significant digits at
// least (a correlation's 0.045 would read 0.05 with two decimals, an SNR's
// 0.0021 as 0.00).
int thresholdDecimals(double v) {
    return v > 0 ? std::clamp(2 - static_cast<int>(std::floor(std::log10(v))), 2, 6) : 2;
}
// `v` as the Above box holds it once set: a ranking worked out on the pool
// before the box is set then uses the threshold the box will show.
double shownThreshold(double v) {
    const double scale = std::pow(10.0, thresholdDecimals(v));
    return std::round(v * scale) / scale;
}

// The scalar bit iteration k works on, -1 when neither the timeline nor the
// capture (first, last: the iterations it says it recorded) say which.
int iterationBitOf(const InstrTimeline* tl, int first, int last, int k) {
    if (tl) timelineIterations(*tl, first, last);
    if (first < 0) return -1;
    const int bit = first >= last ? first - k : first + k;
    return bit >= 0 ? bit : -1;   // more iterations than the capture said: unknown
}

int iterationCount(const std::vector<int>& iter) {
    return iter.empty() ? 0 : *std::max_element(iter.begin(), iter.end()) + 1;
}

// What a ranking is worked out from, read from the widgets on the GUI thread;
// the table is filled from the same values, so it matches what was ranked.
struct RankParams {
    std::shared_ptr<const InstrTimeline> tl;
    std::shared_ptr<const RowScores> scores;
    std::shared_ptr<const std::vector<int>> iter;   // null: not worked out yet (computeRank does)
    uint32_t period_fn = 0;
    bool gated = false;
    int n_iter = 0;                                 // set by computeRank
    RankBy by = RankBy::Pc;
    RankAgg agg = RankAgg::Best;
    double thr = 0;
    bool want_corrected = false;
    NullModel null;
    bool corrected() const { return want_corrected && null.valid(); }
    bool perIteration() const { return n_iter >= 2 && n_iter <= 1024; }
};
struct Ranked {
    RankParams p;
    std::vector<RankGroup> groups;
};

Ranked computeRank(RankParams p) {
    if (!p.iter) p.iter = std::make_shared<const std::vector<int>>(iterationOfRows(*p.tl, p.period_fn, p.gated));
    p.n_iter = iterationCount(*p.iter);
    Ranked r;
    // Per-iteration values (the sort and the consistency column use them) for
    // up to 1024 iterations, not for thousands: an array per group of each.
    r.groups = rankGroups(*p.tl, *p.scores, p.by, *p.iter, p.perIteration() ? p.n_iter : 0,
                          static_cast<float>(p.thr), p.agg, p.corrected() ? &p.null : nullptr);
    r.p = std::move(p);
    return r;
}

// What placing the timeline on the plot needs.
struct BuildJob {
    std::shared_ptr<const InstrTimeline> tl;
    TimelineMap map;
    double off = 0, lag = 0;
    std::shared_ptr<const std::vector<float>> curve;   // the plot's main curve
    CurveKind kind = CurveKind::Other;
    bool thr_auto = false, heat = false;
    int first = -1, last = -1;   // the capture's iterations (iterationBitOf)
    RankParams rank;             // scores and null model filled in by the build
    // The comparison drawn on the strip: 0 none, 1 with another timeline
    // (cmp_diff, of tl against cmp_tl, named cmp_name), 2 the iterations with
    // each other (the build's own iter_diff).
    int cmp_mode = 0;
    std::shared_ptr<const TimelineDiff> cmp_diff;
    std::shared_ptr<const InstrTimeline> cmp_tl;
    QString cmp_name;
    // The last build's iteration diff and the iterations it was made for:
    // reused while those are the same (a new lag or threshold doesn't change it).
    std::shared_ptr<const IterationDiff> iter_diff;
    std::shared_ptr<const std::vector<int>> iter_diff_of;
};
struct Built {
    std::shared_ptr<const InstrTimeline> tl;
    std::shared_ptr<const InstructionTrack> track;
    std::shared_ptr<const RowScores> scores;
    NullModel null;
    CurveKind kind = CurveKind::Other;
    double auto_thr = std::numeric_limits<double>::quiet_NaN();   // the automatic Above, NaN: leave it
    bool ranked = false;
    Ranked rank;   // rank.p.iter: the iterations, for the dialog's cache, even unranked
    std::shared_ptr<const IterationDiff> iter_diff;   // the iterations compared with each other
};

// The strip for the timeline, the curve scored against it (once: the strip's
// colours and the ranking both use it) and the ranking. Stops early, with an
// incomplete result, once `gen` has moved past `my`: that result is dropped.
Built computeBuild(BuildJob j, const std::atomic<int>& gen, int my) {
    Built b;
    b.tl = j.tl;
    b.kind = j.kind;
    const std::shared_ptr<const InstrTimeline> tl = j.tl;
    const TimelineMap& map = j.map;
    const double off = j.off;
    RankParams& p = j.rank;
    if (!p.iter) p.iter = std::make_shared<const std::vector<int>>(iterationOfRows(*tl, p.period_fn, p.gated));
    // Constant time across iterations: cheap when they agree (one hash per
    // iteration), so worked out for every timeline, not only when asked.
    b.iter_diff = j.iter_diff && j.iter_diff_of == p.iter
                      ? j.iter_diff
                      : std::make_shared<const IterationDiff>(diffIterations(*tl, *p.iter));
    if (j.curve && !j.curve->empty()) {
        const auto n = static_cast<int64_t>(j.curve->size());
        b.scores = std::make_shared<const RowScores>(scoreRows(*tl, map, j.curve->data(), n, off, j.lag));
        b.null = nullModelFor(j.kind, j.curve->data(), n);
        // An SNR or a correlation is nowhere near 4.5: without this the strip
        // stays dim and nothing counts as over the threshold on those tabs.
        if (j.thr_auto) {
            const double t = nullThreshold(b.null);
            if (std::isfinite(t) && t > 0) {
                b.auto_thr = t;
                p.thr = shownThreshold(t);
            }
        }
    }
    if (gen.load() != my) return b;
    auto track = std::make_shared<InstructionTrack>();
    track->palette = trackPalette();
    track->instructions.reserve(tl->rows.size());
    for (size_t i = 0; i < tl->rows.size(); i++) {
        const auto& r = tl->rows[i];
        track->instructions.push_back({map.sampleOf(static_cast<double>(r.cycle)) - off,
                                       map.sampleOf(static_cast<double>(r.cycle + r.cycles)) - off,
                                       static_cast<uint32_t>(i), static_cast<uint16_t>(r.kind)});
    }
    if (tl->hasDep()) {
        track->dep.reserve(tl->rows.size());
        for (const auto& r : tl->rows) track->dep.push_back(static_cast<uint8_t>(r.dep_kind));
        // Which rows were actually compared: with --dep-bits only the flipped
        // bits' iterations are, and the rest must not read as "no dependency".
        track->dep_tested.reserve(tl->rows.size());
        for (size_t i = 0; i < tl->rows.size(); i++) track->dep_tested.push_back(tl->depTested(i) ? 1 : 0);
    }
    for (const auto& [a, e] : tl->functionRuns()) {
        const auto& last = tl->rows[e - 1];
        track->functions.push_back({map.sampleOf(static_cast<double>(tl->rows[a].cycle)) - off,
                                    map.sampleOf(static_cast<double>(last.cycle + last.cycles)) - off,
                                    static_cast<uint32_t>(a),
                                    static_cast<uint16_t>(kFunctionColours + tl->rows[a].function % kNFunctionColours)});
    }
    // Code location and iteration per instruction, for the Points of Interest
    // panel's "code locations" list: the same ldr in every ladder step is one
    // site, and each step's bit says which variable should leak there. Keyed
    // as the ranking groups rows (by source line when it ranks by line, else
    // by address), so the two lists agree.
    {
        const auto by = p.by == RankBy::SourceLine ? RankBy::SourceLine : RankBy::Pc;
        const bool have_pc = timelineHasPc(*tl);
        track->site.reserve(tl->rows.size());
        for (size_t i = 0; i < tl->rows.size(); i++) track->site.push_back(rankKey(*tl, i, by, have_pc));
        const std::vector<int>& iter = *p.iter;
        int n_iter = 0;
        if (iter.size() == tl->rows.size()) {
            track->iteration.reserve(iter.size());
            for (const int k : iter) {
                // Past int16_t (a timeline of 32768 iterations) counts as none.
                const bool fits = k >= 0 && k <= std::numeric_limits<int16_t>::max();
                track->iteration.push_back(fits ? static_cast<int16_t>(k) : int16_t{-1});
                n_iter = std::max(n_iter, k + 1);
            }
        }
        if (n_iter > 0 && iterationBitOf(tl.get(), j.first, j.last, 0) >= 0) {
            n_iter = std::min(n_iter, std::numeric_limits<int16_t>::max() + 1);
            track->iteration_bit.reserve(static_cast<size_t>(n_iter));
            for (int k = 0; k < n_iter; k++) track->iteration_bit.push_back(iterationBitOf(tl.get(), j.first, j.last, k));
        }
    }
    // The comparison: which rows differ, and where the other has rows this one
    // lacks. For the iterations, each differing one against the reference;
    // the window's edges are left out (their extra rows aren't a finding).
    std::shared_ptr<DiffMarks> marks;
    std::shared_ptr<const InstrTimeline> other_tl;
    QString other_name;
    if (j.cmp_mode == 1 && j.cmp_diff && j.cmp_tl) {
        marks = std::make_shared<DiffMarks>();
        marks->resize(tl->rows.size());
        markDiff(*j.cmp_diff, *marks);
        other_tl = j.cmp_tl;
        other_name = j.cmp_name;
    } else if (j.cmp_mode == 2 && b.iter_diff && b.iter_diff->ref >= 0) {
        marks = std::make_shared<DiffMarks>();
        marks->resize(tl->rows.size());
        for (const auto& it : b.iter_diff->differing)
            if (!it.edge) markDiff(it.diff, *marks);
        std::sort(marks->gaps.begin(), marks->gaps.end());
        other_tl = tl;
        other_name = QString("iteration %1").arg(b.iter_diff->ref);
    }
    if (marks && !track->instructions.empty()) {
        track->diff.reserve(marks->op.size());
        for (const uint8_t op : marks->op)
            track->diff.push_back(op == static_cast<uint8_t>(DiffOp::OnlyA) ? 2 : op == static_cast<uint8_t>(DiffOp::Timing) ? 1 : 0);
        for (const auto& [row, n] : marks->gaps) {
            (void)n;
            track->diff_gaps.push_back(static_cast<size_t>(row) < track->instructions.size()
                                           ? track->instructions[static_cast<size_t>(row)].start
                                           : track->instructions.back().end);
        }
        std::sort(track->diff_gaps.begin(), track->diff_gaps.end());
    }
    for (const auto& an : map.anchors) {
        track->anchors.push_back(an.second - off);
        track->anchor_tips.push_back(QString("Anchor: cycle %1 → sample %2 (double-click it in the list to go there)")
                                         .arg(an.first).arg(an.second, 0, 'f', 1));
    }
    // The ranking's lag, so lookups of the instruction behind a value (POI) agree with it.
    track->value_lag = j.lag * map.samples_per_cycle;
    const std::shared_ptr<const RowScores> heat = j.heat ? b.scores : nullptr;
    if (heat) {
        track->heat = heat->score;
        track->heat_fn.reserve(track->functions.size());
        float top = 0;
        for (const float v : heat->score) top = std::max(top, std::isnan(v) ? top : v);
        for (size_t k = 0; k < track->functions.size(); k++) {
            const size_t a = track->functions[k].row;
            const size_t e = k + 1 < track->functions.size() ? track->functions[k + 1].row : heat->score.size();
            float m = std::numeric_limits<float>::quiet_NaN();
            for (size_t i = a; i < e; i++)
                if (!std::isnan(heat->score[i])) m = std::isnan(m) ? heat->score[i] : std::max(m, heat->score[i]);
            track->heat_fn.push_back(m);
        }
        track->heat_lo = static_cast<float>(p.thr);
        track->heat_hi = std::max(top, track->heat_lo);
    }
    track->label = [tl](const InstructionTrack::Span& s, bool function) {
        const auto& r = tl->rows[s.row];
        if (!function) return tl->str(r.mnemonic);
        const QString& f = tl->str(r.function);
        return (f.isEmpty() ? QString("?") : f) + (r.call > 0 ? QString(" #%1").arg(r.call) : QString());
    };
    track->site_label = [tl](const InstructionTrack::Span& s) {
        const auto& r = tl->rows[s.row];
        const QString ins = (tl->str(r.mnemonic) + " " + tl->str(r.operands)).trimmed();
        if (r.line > 0) return QString("%1:%2 %3").arg(QFileInfo(tl->str(r.file)).fileName()).arg(r.line).arg(ins);
        return QString("0x%1 %2").arg(r.pc, 8, 16, QChar('0')).arg(ins);
    };
    track->tooltip = [tl, off, heat, marks, other_tl, other_name](const InstructionTrack::Span& s, bool function) {
        const auto& r = tl->rows[s.row];
        const QString fn = tl->str(r.function).isEmpty() ? QString("?") : tl->str(r.function).toHtmlEscaped();
        auto value = [](float v) {
            return QString("<br>max |value| %1").arg(std::isnan(v) ? QString("–") : QString::number(v, 'f', 2));
        };
        if (function) {
            QString t = QString("<b>%1</b> (call %2)<br>from cycle %3, samples %4–%5")
                            .arg(fn).arg(r.call).arg(r.cycle)
                            .arg(static_cast<qint64>(s.start + off)).arg(static_cast<qint64>(s.end + off));
            if (heat) {
                float m = std::numeric_limits<float>::quiet_NaN();
                for (size_t i = s.row; i < tl->rows.size() && tl->rows[i].function == r.function &&
                                       tl->rows[i].call == r.call; i++)
                    if (!std::isnan(heat->score[i])) m = std::isnan(m) ? heat->score[i] : std::max(m, heat->score[i]);
                t += value(m);
            }
            return t + "<br><i>click to zoom in</i>";
        }
        QString t = QString("<b>%1</b> %2<br>0x%3 in %4 (call %5)<br>cycle %6 (%7 cycles), samples %8–%9")
                        .arg(tl->str(r.mnemonic).toHtmlEscaped(), tl->str(r.operands).toHtmlEscaped())
                        .arg(r.pc, 8, 16, QChar('0')).arg(fn).arg(r.call).arg(r.cycle).arg(r.cycles)
                        .arg(static_cast<qint64>(s.start + off)).arg(static_cast<qint64>(s.end + off));
        if (r.line > 0) t += QString("<br>%1:%2").arg(tl->str(r.file).toHtmlEscaped()).arg(r.line);
        if (r.inlined) t += QString("<br>inlined from %1").arg(tl->str(r.inlined).toHtmlEscaped());
        if (heat) t += value(heat->score[s.row]);
        if (const QString d = tl->depBits(s.row); !d.isEmpty()) t += "<br>" + d.toHtmlEscaped();
        for (const QString& v : rowValueLines(*tl, s.row, 4)) t += "<br>" + v.toHtmlEscaped();
        if (marks && s.row < marks->op.size()) {
            const QString o = other_name.toHtmlEscaped();
            const auto op = static_cast<DiffOp>(marks->op[s.row]);
            const int there = marks->other[s.row];
            if (op == DiffOp::Timing && other_tl && there >= 0 && static_cast<size_t>(there) < other_tl->rows.size())
                t += QString("<br><b>Compared with %1:</b> %2 cycles here, %3 there (row %4)")
                         .arg(o).arg(r.cycles).arg(other_tl->rows[static_cast<size_t>(there)].cycles).arg(there);
            else if (op == DiffOp::OnlyA)
                t += QString("<br><b>Compared with %1:</b> not there").arg(o);
            const auto g = std::lower_bound(marks->gaps.begin(), marks->gaps.end(),
                                            std::make_pair(static_cast<int>(s.row), 0));
            if (g != marks->gaps.end() && g->first == static_cast<int>(s.row))
                t += QString("<br><b>Compared with %1:</b> %2 instruction%3 there just before this one")
                         .arg(o).arg(g->second).arg(g->second == 1 ? "" : "s");
        }
        return t;
    };
    b.track = std::move(track);
    if (gen.load() != my) return b;
    if (b.scores) {
        p.scores = b.scores;
        p.null = b.null;
        b.rank = computeRank(std::move(p));
        b.ranked = true;
    } else {
        b.rank.p = std::move(p);
    }
    return b;
}


// The Find box: Enter (Shift+Enter back) is taken here, not passed on to the
// dialog, which would press its default button.
class FindEdit : public QLineEdit {
public:
    std::function<void(int dir)> on_enter;
protected:
    void keyPressEvent(QKeyEvent* e) override {
        if ((e->key() == Qt::Key_Return || e->key() == Qt::Key_Enter) && on_enter) {
            on_enter(e->modifiers() & Qt::ShiftModifier ? -1 : 1);
            e->accept();
            return;
        }
        QLineEdit::keyPressEvent(e);
    }
};

class TimelineDialog : public QDialog {
public:
    TimelineDialog(Workspace& ws, PlotWidget* plot);
    ~TimelineDialog() override;

    void attach(PlotWidget* plot);
    // When the active tab's file is in a capture folder (meta.json) not filled
    // in yet, fills the dialog from it.
    void followCapture();

private:
    Workspace& ws_;
    QPointer<PlotWidget> plot_;
    QMetaObject::Connection click_conn_, meas_conn_, data_conn_, step_conn_, sibling_conn_, clear_conn_;
    std::shared_ptr<const InstrTimeline> tl_;
    TimelineMap map_;
    std::shared_ptr<const RowScores> scores_;   // the plot's main curve against the timeline, as last placed
    // What that curve is (from its y label) and its values where nothing
    // leaks: the size-corrected score and the automatic threshold use them.
    CurveKind kind_ = CurveKind::Other;
    NullModel null_;
    int sel_ = -1;
    double p1_raw_ = std::nan("");

    QLineEdit *le_capture_, *le_csv_, *le_elf_, *le_args_, *le_python_, *le_scasim_;
    QComboBox *cb_func_, *cb_target_, *cb_window_, *cb_rank_by_, *cb_rank_agg_, *cb_period_, *cb_fit_on_, *cb_colour_, *cb_score_;
    QPushButton *btn_emulate_, *btn_pin_p1_, *btn_fit_, *btn_undo_fit_, *btn_lag_scan_;
    QCheckBox *chk_thr_auto_, *chk_values_, *chk_pred_;
    QComboBox* cb_pred_;
    QLabel* lbl_pred_;
    // The predicted-leakage curve this dialog added to pred_plot_ (its data,
    // to find it among the plot's traces again), and what it was computed
    // for, so a new mapping or lag redraws it but its own addition doesn't.
    std::shared_ptr<std::vector<float>> pred_data_;
    QPointer<PlotWidget> pred_plot_;
    bool pred_changing_ = false;   // adding/removing it: its dataChanged isn't a new curve
    QString pred_sig_;
    // One status line per step, so a fit's result isn't overwritten by the
    // next load summary: lbl_status_ for the source (emulating, loading),
    // lbl_align_ for the mapping (fit, clock, anchors), lbl_rank_ for the
    // ranking and moving around in it (lag scan, find, stepping).
    QLabel *lbl_status_, *lbl_align_, *lbl_rank_, *lbl_warn_, *lbl_axis_, *lbl_r_, *lbl_sel_, *lbl_scoring_;
    FindEdit* le_find_;
    QSpinBox* sp_trace_;
    QDoubleSpinBox *sp_clock_, *sp_rate_, *sp_origin_, *sp_latency_, *sp_pin_, *sp_lag_, *sp_thr_;
    QListWidget* lst_anchors_;
    QTableWidget* tbl_rank_;
    QTimer* rebuild_timer_;
    QProcess* proc_ = nullptr;
    QPointer<QProcess> list_proc_;
    // The native emulator's run (a workspace job), and its generation: a
    // stopped run's completion is ignored.
    QComboBox* cb_emulator_ = nullptr;   // Auto | Native | Python; null without the native emulator
    int native_job_ = -1;
    int native_gen_ = 0;
    QString fallback_why_;  // why Auto ran emulated_out_ with Python (empty: it didn't)
    QString emulated_out_;
    bool emulating() const { return proc_ || native_job_ >= 0; }
    QString listed_elf_;              // path and mtime of the ELF whose functions are listed
    QDateTime listed_mtime_;
    QString rank_tip_;
    // iterationOfRows for the timeline and Iterations of function they were
    // worked out for (iterations() recomputes them when either changes).
    std::shared_ptr<const std::vector<int>> iter_;
    std::weak_ptr<const InstrTimeline> iter_tl_;
    uint32_t iter_fn_ = 0;
    QString sha_path_, sha_;          // the ELF's SHA-256, kept per path and mtime
    QDateTime sha_mtime_;
    bool mapping_dirty_ = false;      // the clock, rate or origin changed: save the mapping
    bool emulate_fixes_ = false;      // a shown warning goes away by emulating again
    double latency_ = 0;              // what the trigger latency was, for its change
    double lead_ = 0;                 // the timeline's lead-in (leadInCycles) cycle 0 was moved by
    int capture_first_ = -1, capture_last_ = -1;   // iterations the capture says it recorded
    QString mapped_capture_;          // the capture folder the anchors and mapping belong to
    std::vector<std::pair<double, double>> undo_anchors_;   // before the last fit
    QString undo_key_;                                      // the mapping they were for
    QString err_buf_;                                       // the emulator's stderr so far
    // What select() last put in the pin box and the plot's band: a data update
    // moves them along only while they are still that.
    double last_pin_ = std::nan(""), last_band0_ = std::nan(""), last_band1_ = std::nan("");
    std::shared_ptr<const std::vector<float>> mean_;        // mean trace the fits ran on, per file and count
    QString mean_key_;
    int fit_job_ = -1;
    // What the mean trace being averaged is for: once it is in, that runs.
    enum class MeanFor { Fit, Clock };
    MeanFor mean_for_ = MeanFor::Fit;
    QPushButton* btn_clock_ = nullptr;
    // The last fit's match quality per anchor it pinned, (cycle, sample) ->
    // NCC: shown in the anchor list while the anchor is still where the fit put it.
    std::map<std::pair<double, double>, double> fit_ncc_;
    // Generations of the jobs on the thread pool (see computeBuild): a result
    // is shown only if its generation is still the latest. Shared with the
    // jobs, which outlive a closed dialog.
    std::shared_ptr<std::atomic<int>> load_gen_ = std::make_shared<std::atomic<int>>(0);
    std::shared_ptr<std::atomic<int>> build_gen_ = std::make_shared<std::atomic<int>>(0);
    std::shared_ptr<std::atomic<int>> rank_gen_ = std::make_shared<std::atomic<int>>(0);
    bool building_ = false;   // a build is on the pool: rank() leaves the ranking to it

    // Comparing: with another timeline (another build, input or emulator
    // version), or the iterations of this one with each other.
    enum class Compare { None, File, Iterations };
    Compare cmp_mode_ = Compare::None;
    QString cmp_path_;
    std::shared_ptr<const InstrTimeline> cmp_tl_;
    std::shared_ptr<const TimelineDiff> cmp_diff_;     // tl_ against cmp_tl_; null while worked out
    std::shared_ptr<const IterationDiff> iter_diff_;   // from the last build, for its iterations
    std::shared_ptr<const std::vector<int>> iter_diff_of_;
    // What tbl_diff_ lists (kept alive, so a new diff can't reuse its
    // address): refilled only when it changes, not on every rebuild.
    std::shared_ptr<const void> shown_diff_;
    std::shared_ptr<std::atomic<int>> cmp_gen_ = std::make_shared<std::atomic<int>>(0);
    QLabel *lbl_iters_, *lbl_cmp_, *lbl_legend_;
    QPushButton *btn_cmp_iter_, *btn_cmp_clear_;
    QTableWidget* tbl_diff_;
    // Reads `path` and compares the timeline with it.
    void openCompare(const QString& path);
    // Works out tl_ against cmp_tl_ again (a new timeline was loaded), on the pool.
    void recompare();
    // The verdict lines, the legend and the list of differences, as they are now.
    void showCompare();

    QString pythonPath() const;
    QString scasimDir() const;
    // The value lag in samples: the curve shows an instruction's values this
    // much after it (InstructionTrack::value_lag; scoreRows takes them there).
    double valueLag() const { return sp_lag_->value() * map_.samples_per_cycle; }
    // The raw sample of the plot's index 0; 0 when the plot doesn't know it
    // (axisPositionsKnown() false: lbl_axis_ then warns that the strip may be off).
    double rawOffset() const {
        return plot_ && plot_->axisPositionsKnown() ? static_cast<double>(plot_->axisRawOffset()) : 0.0;
    }
    void showAxisWarning();
    QProcessEnvironment emulatorEnv() const;
    void listFunctions();
    void fillFromCapture();
    // Puts `dir` in the capture box. When it is another capture than the one
    // the anchors were pinned for, those go (after a pending change to the
    // mapping is saved under the old capture), along with the undo of a fit
    // and the capture's iteration range, and the new capture's saved mapping
    // is restored. Returns restoreMapping()'s note, empty if nothing changed.
    QString switchCapture(const QString& dir);
    void syncTraceSpin();   // the Replay trace spin follows --trace in the arguments
    QString findElfFor(const QString& hex) const;
    void emulate();
    void loadCsv(const QString& path);
    void showTimeline(const QString& path, std::shared_ptr<const InstrTimeline> t, const QString& values_note = {});
    // The predicted curve (Hamming weight or distance of what each instruction
    // wrote, fitted onto the plot's main curve): drawn, redrawn when what it
    // depends on changed (or with `force`), or removed.
    void updatePredicted(bool force);
    void removePredicted();
    QString predictedSignature() const;
    void readMapping();
    // Places the timeline on the plot, scores the curve and ranks, on the
    // pool; applyBuild shows the result. rank() ranks again only.
    void rebuild();
    void applyBuild(Built b, int rank_my);
    RankParams rankParams();
    void rank();
    void showRank(const Ranked& rk);
    // Sets Above without turning its automatic setting off, with enough
    // decimals for a correlation's or an SNR's small values.
    void setThreshold(double v);
    // Lag scan: scores the curve at each lag from 0 to 6 cycles and sets the
    // one with the most consistent code locations (scanLag).
    void scanLagNow();
    void showLagScan(const LagScan& scan);
    const std::vector<int>& iterations();
    // The iterations if they are known for the timeline and Iterations of as
    // they are now, else null; cacheIterations keeps those a job worked out.
    std::shared_ptr<const std::vector<int>> cachedIterations() const;
    void cacheIterations(const std::shared_ptr<const InstrTimeline>& tl, uint32_t fn,
                         std::shared_ptr<const std::vector<int>> iter);
    // The row highlighted on the plot: the selection, or the instruction
    // under another tool's band (a POI point) that has replaced it.
    int highlightedRow() const;
    void stepSibling(int delta);
    void fillPeriods();
    QString iterationLabel(int k) const;
    // The scalar bit iteration k works on (as iterationLabel names it), -1
    // when the timeline and the capture don't say which iterations they hold.
    int iterationBit(int k) const;
    void select(int row, bool centre);
    void refreshSelection();
    void showSelection(int row, double s0, double s1);
    void dropUndoFit();
    void stopEmulation();
    void setEmulateText();
    void zoomToRun(int row);
    void refreshAnchors();
    QString elfSha();
    void checkWarnings();
    QString mappingsFile() const;
    void saveMappingNow();
    QString restoreMapping(double want_lead);
    void fitIterations();
    // Removes anchor i (the list's row; out of range: nothing), keeping the
    // list's selection on the next one so Delete can be pressed again.
    void removeAnchor(int i);
    // Selects the next (dir +1) or previous (-1) instruction matching the
    // Find box, from the highlighted one.
    void findNext(int dir);
    // The Align step's status line, shown once it has something to say.
    void setAlignStatus(const QString& text);
    // The trace the fit and the clock measurement work on (Fit on: this tab's
    // curve, or the mean of the capture's first traces), with the raw sample
    // of its index 0. Null when it isn't there yet: either the status says
    // why, or averaging has started and `then` runs again when it's done.
    std::shared_ptr<const std::vector<float>> fitReference(double& raw_offset, MeanFor then);
    void measureClockNow();
    void showR();
    void applyFit(const std::vector<float>& ref, double raw_offset, const std::vector<int64_t>& heads);
    void saveSettings() const;
    void stopProcess(QProcess* p);
#ifdef TRS_HAVE_NATIVE_EMU
    void emulateNative(const QStringList& args, const QString& out);
#endif
};

QString settingsKey(const char* k) { return QString("timeline/") + k; }

// Paths typed with a leading "~" (the shell would expand it, QProcess doesn't).
QString expandHome(QString p) {
    p = p.trimmed();
    if (p == "~" || p.startsWith("~/")) p.replace(0, 1, QDir::homePath());
    return p;
}


TimelineDialog::TimelineDialog(Workspace& ws, PlotWidget* plot) : QDialog(ws.window()), ws_(ws) {
    setWindowTitle("Instruction Timeline");
    setAttribute(Qt::WA_DeleteOnClose);
    // Everything but the buttons scrolls: the settings are taller than a laptop screen.
    auto* outer = new QVBoxLayout(this);
    auto* scroll = new QScrollArea;
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    auto* body = new QWidget;
    auto* top = new QVBoxLayout(body);
    top->setContentsMargins(0, 0, 0, 0);
    scroll->setWidget(body);
    outer->addWidget(scroll, 1);
    QSettings st = appSettings();

    // --- Where the timeline comes from ---
    auto* g_src = new QGroupBox("Timeline");
    auto* fl_src = new QFormLayout(g_src);
    le_capture_ = new QLineEdit(st.value(settingsKey("capture")).toString());
    le_capture_->setPlaceholderText("a capture folder with meta.json (filled in from the open file)");
    le_capture_->setToolTip("A pico_capture folder of the sca25519 firmware: its meta.json gives the "
                            "trigger region, iterations, presamples and sample rate, labels.npz the "
                            "point, and the firmware .hex beside it picks the matching ELF.");
    auto* btn_capture = new QPushButton("Browse…");
    auto* btn_fill = new QPushButton("Fill in");
    auto* row_cap = new QHBoxLayout;
    row_cap->addWidget(le_capture_, 1);
    mapped_capture_ = expandHome(le_capture_->text());
    row_cap->addWidget(btn_capture);
    row_cap->addWidget(btn_fill);
    fl_src->addRow("Capture:", row_cap);
    sp_trace_ = new QSpinBox;
    sp_trace_->setRange(-1, 99999999);
    sp_trace_->setSpecialValueText("first good");
    sp_trace_->setToolTip("Which captured trace the emulator replays (--trace N): its key, PRNG seed and "
                          "point, checked against labels.npz. \"first good\" is the first trace marked ok.\n"
                          "Only for arguments that replay a capture (--capture).");
    auto* row_trace = new QHBoxLayout;
    row_trace->addWidget(sp_trace_);
    row_trace->addStretch(1);
    fl_src->addRow("Replay trace:", row_trace);
    le_elf_ = new QLineEdit(st.value(settingsKey("elf")).toString());
    le_elf_->setPlaceholderText("the firmware the device runs (.elf)");
    le_elf_->setObjectName("timeline_elf");   // the object names: for tests/gui_soak.cpp
    auto* btn_elf = new QPushButton("Browse…");
    auto* row_elf = new QHBoxLayout;
    row_elf->addWidget(le_elf_, 1);
    row_elf->addWidget(btn_elf);
    fl_src->addRow("Firmware ELF:", row_elf);

    cb_func_ = new QComboBox;
    cb_func_->setObjectName("timeline_function");
    cb_func_->setEditable(true);
    cb_func_->setInsertPolicy(QComboBox::NoInsert);
    cb_func_->setEditText(st.value(settingsKey("function")).toString());
    cb_func_->setToolTip("The function to emulate, from the start of its call. With a trigger in "
                         "it, Window = trigger keeps only what runs while the trigger is high.");
    fl_src->addRow("Function:", cb_func_);
    le_args_ = new QLineEdit(st.value(settingsKey("args")).toString());
    le_args_->setObjectName("timeline_args");
    le_args_->setPlaceholderText("--buf 32 --buf 32 --arg 0x10");
    le_args_->setToolTip("Its arguments, in order: --arg INT for a register value, --buf N (N zero "
                         "bytes) or --buf HEX for a buffer whose address is passed.\nCode whose "
                         "timing depends on the data needs the attacked input here.\n"
                         "--set SYMBOL=VALUE:SIZE writes a global first, e.g. the trigger region.");
    fl_src->addRow("Arguments:", le_args_);
    cb_target_ = new QComboBox;
    cb_target_->setObjectName("timeline_target");
    for (const char* t : kTargets) cb_target_->addItem(t);
    cb_target_->setCurrentText(st.value(settingsKey("target"), "auto").toString());
    cb_target_->setToolTip("Board and cycle model; auto picks it from where the ELF is linked. sam4s-refill "
                           "also charges the pipeline refill on every return by pop {..,pc} or ldr pc, as "
                           "the SAM4S does: about 2 cycles per return.");
    cb_window_ = new QComboBox;
    cb_window_->setObjectName("timeline_window");
    for (const char* w : kWindows) cb_window_->addItem(w);
    cb_window_->setCurrentText(st.value(settingsKey("window"), "auto").toString());
    cb_window_->setToolTip("trigger: what runs while the firmware's trigger is high; call: all of "
                           "it; gate: like trigger, but only that part is recorded — for a short "
                           "window in a long call (one iteration of a whole scalar multiplication).");
    auto* row_tw = new QHBoxLayout;
    row_tw->addWidget(cb_target_);
    row_tw->addWidget(new QLabel("Window:"));
    row_tw->addWidget(cb_window_);
    row_tw->addStretch(1);
    fl_src->addRow("Target:", row_tw);
    btn_emulate_ = new QPushButton("Emulate");
    btn_emulate_->setObjectName("timeline_emulate");
    lbl_status_ = new QLabel;
    lbl_status_->setObjectName("timeline_status");
    lbl_status_->setWordWrap(true);
    auto* row_em = new QHBoxLayout;
    row_em->addWidget(btn_emulate_);
    chk_values_ = new QCheckBox("Record values");
    chk_values_->setChecked(st.value(settingsKey("record_values"), false).toBool());
    chk_values_->setToolTip("Also save what each instruction wrote (registers, memory, Hamming weight "
                            "and distance) in a .values.npz beside the timeline (sca-sim-trace "
                            "--values): shown when hovering the strip, and used for the predicted "
                            "curve. About 40 bytes per instruction.");
    row_em->addWidget(chk_values_);
#ifdef TRS_HAVE_NATIVE_EMU
    {
        cb_emulator_ = new QComboBox;
        cb_emulator_->setObjectName("timeline_emulator");
        cb_emulator_->addItems({"Auto", "Native", "Python"});
        cb_emulator_->setCurrentText(st.value(settingsKey("emulator"), "Auto").toString());
        QString why;
        if (nativeTimelineAvailable(&why)) {
            cb_emulator_->setToolTip("Auto: the built-in emulator (the same timeline as sca-sim-trace's, "
                                     "cycle for cycle) when it can do the run, else sca-sim-trace through "
                                     "Python. Native: only the built-in one. Python: only sca-sim-trace.");
        } else {
            cb_emulator_->setCurrentText("Python");
            cb_emulator_->setEnabled(false);
            cb_emulator_->setToolTip("The built-in emulator can't run here: " + why);
        }
        row_em->addWidget(new QLabel("Emulator:"));
        row_em->addWidget(cb_emulator_);
    }
#endif
    row_em->addWidget(lbl_status_, 1);
    fl_src->addRow(row_em);
    lbl_warn_ = new QLabel;
    lbl_warn_->setWordWrap(true);
    lbl_warn_->setStyleSheet("color: #b91c1c;");
    lbl_warn_->hide();
    fl_src->addRow(lbl_warn_);
    lbl_axis_ = new QLabel;
    lbl_axis_->setWordWrap(true);
    lbl_axis_->setStyleSheet("color: #b45309;");
    lbl_axis_->hide();
    fl_src->addRow(lbl_axis_);

    le_csv_ = new QLineEdit;
    le_csv_->setReadOnly(true);
    auto* btn_csv = new QPushButton("Open…");
    auto* row_csv = new QHBoxLayout;
    row_csv->addWidget(le_csv_, 1);
    row_csv->addWidget(btn_csv);
    fl_src->addRow("or a timeline file:", row_csv);

    le_scasim_ = new QLineEdit(st.value(settingsKey("scasim_dir"), qEnvironmentVariable("SCASIM_DIR")).toString());
    le_scasim_->setObjectName("timeline_scasim");
    le_scasim_->setPlaceholderText("the sca-sim-trace folder");
    auto* btn_scasim = new QPushButton("Browse…");
    auto* row_sc = new QHBoxLayout;
    row_sc->addWidget(le_scasim_, 1);
    row_sc->addWidget(btn_scasim);
    fl_src->addRow("sca-sim-trace:", row_sc);
    le_python_ = new QLineEdit(st.value(settingsKey("python")).toString());
    le_python_->setPlaceholderText("default: its .venv/bin/python, else python3");
    fl_src->addRow("Python:", le_python_);
    top->addWidget(g_src);

    // --- Cycles onto samples ---
    auto* g_map = new QGroupBox("Mapping onto the samples");
    auto* fl_map = new QFormLayout(g_map);
    sp_clock_ = new QDoubleSpinBox;
    sp_clock_->setRange(0.001, 100000);
    // 6 decimals (1 Hz): a measured clock 100 Hz off is 14 ppm, already 4
    // cycles over the 300k a long window runs.
    sp_clock_->setDecimals(6);
    sp_clock_->setSuffix(" MHz");
    sp_clock_->setValue(st.value(settingsKey("clock_mhz"), 7.37).toDouble());
    sp_rate_ = new QDoubleSpinBox;
    sp_rate_->setRange(0.000001, 1e6);
    sp_rate_->setDecimals(4);
    sp_rate_->setSuffix(" MS/s");
    sp_rate_->setValue(st.value(settingsKey("rate_msps"), 625.0).toDouble());
    sp_rate_->setToolTip("Taken from the plot's file when it has a sample interval.");
    lbl_r_ = new QLabel;
    auto* row_clk = new QHBoxLayout;
    row_clk->addWidget(sp_clock_);
    btn_clock_ = new QPushButton("Measure");
    btn_clock_->setToolTip("Measure the device's clock from the trace Fit iterations works on (Fit on, "
                           "below): the line in its spectrum within 3 % of this Clock, placed between FFT "
                           "bins. A crystal's nominal value can be 0.1 % off, which is about 5 cycles per "
                           "iteration of a ladder step. Needs a mean trace, not a t-test or SNR curve.");
    row_clk->addWidget(btn_clock_);
    row_clk->addWidget(new QLabel("Sample rate:"));
    row_clk->addWidget(sp_rate_);
    row_clk->addWidget(lbl_r_, 1);
    fl_map->addRow("Clock:", row_clk);
    sp_origin_ = new QDoubleSpinBox;
    sp_origin_->setRange(-1e12, 1e12);
    sp_origin_->setDecimals(1);
    sp_origin_->setValue(st.value(settingsKey("origin"), 0.0).toDouble());
    sp_origin_->setToolTip("The sample (of the file) where the timeline's cycle 0 starts. The code "
                           "usually starts some cycles after the trigger.");
    fl_map->addRow("Cycle 0 at sample:", sp_origin_);
    sp_latency_ = new QDoubleSpinBox;
    sp_latency_->setRange(-100000, 100000);
    sp_latency_->setDecimals(1);
    sp_latency_->setSuffix(" cycles");
    sp_latency_->setValue(st.value(settingsKey("latency_cycles"), 0.0).toDouble());
    latency_ = sp_latency_->value();
    lead_ = st.value(settingsKey("lead_cycles"), 0.0).toDouble();
    sp_latency_->setToolTip("How many cycles after the scope's trigger point the timeline's cycle 0 "
                            "really runs, the latency between the firmware raising the trigger pin and "
                            "the scope's trigger (about 15 measured on the CW308 SAM4S). Filling in a capture puts cycle 0 at the "
                            "presamples plus this many cycles; changing it moves cycle 0 (and the "
                            "anchors) by the difference. Kept with the alignment of each capture.");
    fl_map->addRow("Trigger latency:", sp_latency_);

    lst_anchors_ = new QListWidget;
    lst_anchors_->setMaximumHeight(70);
    lst_anchors_->setToolTip("Pinned instructions. Between two of them the timeline is stretched "
                             "to fit: the emulator's timing drifts a few % on long windows.\n"
                             "Double-click one to go to it; Delete removes the selected one.");
    sp_pin_ = new QDoubleSpinBox;
    sp_pin_->setRange(-1e12, 1e12);
    sp_pin_->setDecimals(1);
    auto* btn_pin = new QPushButton("Pin selected here");
    btn_pin_p1_ = new QPushButton("Pin selected to P1");
    btn_pin_p1_->setEnabled(false);
    btn_pin_p1_->setToolTip("Measure mode: click the plot where the selected instruction's leak or "
                            "start is, then pin it there.");
    auto* btn_unpin = new QPushButton("Remove");
    auto* btn_clear_anchors = new QPushButton("Clear");
    btn_clear_anchors->setToolTip("Remove all anchors. They are kept per capture and timeline, and come "
                                  "back when the same timeline is loaded for the same capture.");
    auto* row_pin = new QHBoxLayout;
    row_pin->addWidget(new QLabel("at sample"));
    row_pin->addWidget(sp_pin_);
    row_pin->addWidget(btn_pin);
    row_pin->addWidget(btn_pin_p1_);
    row_pin->addWidget(btn_unpin);
    row_pin->addWidget(btn_clear_anchors);
    fl_map->addRow("Anchors:", lst_anchors_);
    fl_map->addRow("", row_pin);
    cb_period_ = new QComboBox;
    cb_period_->setToolTip("The function called once per iteration (the ladder step): its calls split "
                           "the timeline into iterations. Guessed from the iterations the timeline "
                           "was emulated with. When the timeline says where each iteration starts, "
                           "those starts are used for its marked function.");
    // Here, with the fit that needs it; the ranking's iteration columns, the
    // lag scan and Alt+arrows use it too.
    fl_map->addRow("Iterations of:", cb_period_);
    cb_fit_on_ = new QComboBox;
    cb_fit_on_->addItems({"the mean of the first 64 traces", "this tab's curve (an average)"});
    cb_fit_on_->setToolTip("What the iterations are matched on: a mean trace repeats with the code. "
                           "Not a t-test or SNR curve: those don't repeat.");
    btn_fit_ = new QPushButton("Fit iterations");
    btn_fit_->setToolTip("Finds each later iteration (see Iterations of) in the trace by matching the "
                         "first one, and pins it there: the emulator runs a few % short of the "
                         "device. Iteration 0 is placed with the rate found, from cycle 0 (or the "
                         "last anchor before it); an anchor on it keeps it where it is. Set the "
                         "Trigger latency first: the matching can't see an offset of cycle 0.");
    btn_undo_fit_ = new QPushButton("Undo fit");
    btn_undo_fit_->setEnabled(false);
    auto* row_fit = new QHBoxLayout;
    row_fit->addWidget(btn_fit_);
    row_fit->addWidget(new QLabel("on"));
    row_fit->addWidget(cb_fit_on_, 1);
    row_fit->addWidget(btn_undo_fit_);
    fl_map->addRow("", row_fit);
    lbl_align_ = new QLabel;
    lbl_align_->setWordWrap(true);
    lbl_align_->hide();
    fl_map->addRow(lbl_align_);
    top->addWidget(g_map);

    // --- Comparing: another timeline, or the iterations with each other ---
    auto* g_cmp = new QGroupBox("Compare");
    auto* vl_cmp = new QVBoxLayout(g_cmp);
    lbl_iters_ = new QLabel;
    lbl_iters_->setWordWrap(true);
    lbl_iters_->setToolTip("Every iteration (see Iterations of) compared with the most common one: the same "
                           "instructions in the same cycles means the ladder step runs in constant time. "
                           "Rows the window's first or last iteration adds at its own end (the trigger code, "
                           "what follows the loop) don't count.");
    lbl_iters_->hide();
    vl_cmp->addWidget(lbl_iters_);
    auto* btn_cmp_file = new QPushButton("Compare with…");
    btn_cmp_file->setToolTip("Open another timeline (another build, another input, an older emulator) and "
                             "mark on the strip where the instructions or their timing differ. Rows are matched "
                             "by address for the same build, else by function, source line and mnemonic.");
    btn_cmp_iter_ = new QPushButton("Compare iterations");
    btn_cmp_iter_->setToolTip("Mark on the strip where an iteration differs from the most common one, and "
                              "list the differences.");
    btn_cmp_clear_ = new QPushButton("Stop comparing");
    btn_cmp_clear_->setEnabled(false);
    lbl_legend_ = new QLabel;
    lbl_legend_->setTextFormat(Qt::RichText);
    {
        auto swatch = [](uint8_t d, const char* what) {
            return QString("<span style=\"color:%1\">&#9632;</span> %2").arg(instructionDiffColour(d).name(), what);
        };
        lbl_legend_->setText(swatch(1, "other timing") + "&nbsp; " + swatch(2, "not in the other") + "&nbsp; " +
                             swatch(3, "only in the other (tick)"));
    }
    lbl_legend_->hide();
    auto* row_cmp = new QHBoxLayout;
    row_cmp->addWidget(btn_cmp_file);
    row_cmp->addWidget(btn_cmp_iter_);
    row_cmp->addWidget(btn_cmp_clear_);
    row_cmp->addWidget(lbl_legend_, 1);
    vl_cmp->addLayout(row_cmp);
    lbl_cmp_ = new QLabel;
    lbl_cmp_->setWordWrap(true);
    lbl_cmp_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    lbl_cmp_->hide();
    vl_cmp->addWidget(lbl_cmp_);
    tbl_diff_ = new QTableWidget(0, 4);
    tbl_diff_->setHorizontalHeaderLabels({"Iteration", "Where", "Difference", "There"});
    tbl_diff_->verticalHeader()->setVisible(false);
    tbl_diff_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    tbl_diff_->setSelectionBehavior(QAbstractItemView::SelectRows);
    tbl_diff_->horizontalHeader()->setStretchLastSection(true);
    tbl_diff_->setMaximumHeight(160);
    tbl_diff_->setToolTip("Each stretch where the two differ. Click one (or walk them with the arrow keys) "
                          "to show it on the plot.");
    tbl_diff_->hide();
    vl_cmp->addWidget(tbl_diff_);
    top->addWidget(g_cmp);

    // --- The selected instruction, and the ones under the largest values ---
    lbl_sel_ = new QLabel("Click an instruction on the strip under the plot.");
    lbl_sel_->setTextFormat(Qt::RichText);
    lbl_sel_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    lbl_sel_->setWordWrap(true);
    top->addWidget(lbl_sel_);
    chk_pred_ = new QCheckBox("Show predicted");
    chk_pred_->setEnabled(false);
    chk_pred_->setToolTip("Adds a curve to the plot: for each sample, the Hamming weight (or distance) "
                          "of what the instruction behind it wrote (see Lag), scaled onto the plot's "
                          "main curve by a least-squares fit. r is how well it follows the curve. "
                          "Needs a timeline emulated with Record values, and a curve on the tab "
                          "(a mean trace, a t-test…).");
    cb_pred_ = new QComboBox;
    cb_pred_->addItems({"Hamming weight", "Hamming distance"});
    cb_pred_->setCurrentIndex(std::clamp(st.value(settingsKey("predicted"), 0).toInt(), 0, 1));
    cb_pred_->setToolTip("Hamming weight: of the value written (the stored data for a store). Hamming "
                         "distance: from the registers' previous values (not known for a store).");
    lbl_pred_ = new QLabel("No emulated values: emulate with Record values.");
    lbl_pred_->setWordWrap(true);
    auto* row_pred = new QHBoxLayout;
    row_pred->addWidget(chk_pred_);
    row_pred->addWidget(cb_pred_);
    row_pred->addWidget(lbl_pred_, 1);
    top->addLayout(row_pred);
    cb_rank_by_ = new QComboBox;
    cb_rank_by_->addItems({"Each run", "Address (PC)", "Source line", "Function"});   // RankBy's order
    cb_rank_by_->setCurrentIndex(std::clamp(st.value(settingsKey("rank_by"), 1).toInt(), 0, 3));
    cb_rank_by_->setToolTip("Each run: every executed instruction on its own. Address, source line, "
                            "function: their runs together (the same code in every iteration), with "
                            "the best of each iteration in its own column.");
    cb_rank_agg_ = new QComboBox;
    cb_rank_agg_->addItems({"best run", "median iteration", "worst iteration"});   // RankAgg's order
    cb_rank_agg_->setCurrentIndex(std::clamp(st.value(settingsKey("rank_agg"), 0).toInt(), 0, 2));
    cb_rank_agg_->setToolTip("What the grouped code is sorted by, over its best value in each iteration. "
                             "best run: the largest, so a one-off spike or a badly fitted iteration can "
                             "come first. median, worst iteration: a leak seen in every iteration is real, "
                             "and these put it ahead of one that comes and goes.");
    sp_lag_ = new QDoubleSpinBox;
    sp_lag_->setRange(0, 6);
    sp_lag_->setDecimals(1);
    sp_lag_->setSingleStep(0.5);
    sp_lag_->setSuffix(" cycles");
    sp_lag_->setValue(st.value(settingsKey("lag"), 1.0).toDouble());
    sp_lag_->setToolTip("A value shows a little after the instruction that produces it: each sample "
                        "is credited to the instruction that ran this long before it. A wrong lag "
                        "points at a neighbour, so check the ones shown with the selection.");
    btn_lag_scan_ = new QPushButton("Scan");
    btn_lag_scan_->setToolTip("Score the curve at each lag from 0 to 6 cycles and keep the one whose "
                              "values over the leak threshold fall on the same code in every iteration (and, with "
                              "key-bit dependency, on code that depends on the key). Needs Iterations of.");
    sp_thr_ = new QDoubleSpinBox;
    sp_thr_->setRange(0, 1e9);
    sp_thr_->setDecimals(2);
    const double saved_thr = st.value(settingsKey("thr"), 4.5).toDouble();
    setThreshold(saved_thr);
    sp_thr_->setToolTip("A |value| counted as a leak (4.5 for a t-test): the last column counts the "
                        "runs at or above it, and the iteration columns show them in bold red.");
    chk_thr_auto_ = new QCheckBox("auto");
    // Settings from before this box: auto unless a threshold of one's own was kept.
    chk_thr_auto_->setChecked(st.value(settingsKey("thr_auto"), saved_thr == 4.5).toBool());
    chk_thr_auto_->setToolTip("Set the leak threshold from the curve: 4.5 on a t-test; on an SNR, a correlation or "
                              "another curve, 4.5 standard deviations of its noise (estimated from the "
                              "curve's median spread). Typing a value turns this off.");
    cb_score_ = new QComboBox;
    cb_score_->addItems({"max |value|", "size-corrected"});
    cb_score_->setCurrentIndex(std::clamp(st.value(settingsKey("score"), 0).toInt(), 0, 1));
    cb_score_->setToolTip("What the code is sorted by. max |value|: the largest value on its samples, "
                          "which favours long instructions and code that runs often (more samples, more "
                          "chances of a large one). size-corrected: how unlikely that maximum is by "
                          "chance for that many cycles (-log10 p, Sidak-corrected), so a short "
                          "instruction and a whole function are on one scale.");
    cb_colour_ = new QComboBox;
    cb_colour_->addItems({"kind", "|value|"});
    cb_colour_->setCurrentIndex(std::clamp(st.value(settingsKey("colour"), 1).toInt(), 0, 1));
    cb_colour_->setToolTip("Colour of the strip. kind: loads, stores, multiplies… |value|: each "
                           "instruction and call by the largest |value| of the plot's main curve on "
                           "its samples (as ranked below): dim under the leak threshold, amber to magenta up to "
                           "the largest. Zoomed out, a pixel shows the hottest instruction in it.");
    auto* row_rank = new QHBoxLayout;
    row_rank->addWidget(new QLabel("Rank by:"));
    row_rank->addWidget(cb_rank_by_);
    row_rank->addWidget(cb_rank_agg_);
    row_rank->addWidget(cb_score_);
    row_rank->addWidget(new QLabel("Lag:"));
    row_rank->addWidget(sp_lag_);
    row_rank->addWidget(btn_lag_scan_);
    row_rank->addWidget(new QLabel("Leak if |value| ≥"));
    row_rank->addWidget(sp_thr_);
    row_rank->addWidget(chk_thr_auto_);
    row_rank->addWidget(new QLabel("Colour:"));
    row_rank->addWidget(cb_colour_);
    row_rank->addStretch(1);
    top->addLayout(row_rank);
    le_find_ = new FindEdit;
    le_find_->setClearButtonEnabled(true);
    le_find_->setPlaceholderText("mnemonic, function, 0x address or file:line");
    le_find_->setToolTip("Find an instruction in the timeline and show it on the plot. Enter or F3: "
                         "the next match; Shift+Enter or Shift+F3: the previous one. Esc on the plot "
                         "clears the highlight.");
    lbl_rank_ = new QLabel;
    lbl_rank_->setWordWrap(true);
    auto* row_find = new QHBoxLayout;
    row_find->addWidget(new QLabel("Find:"));
    row_find->addWidget(le_find_);
    row_find->addWidget(lbl_rank_, 1);
    top->addLayout(row_find);
    le_find_->on_enter = [this](int dir) { findNext(dir); };
    {
        auto* f3 = new QShortcut(QKeySequence(Qt::Key_F3), this);
        connect(f3, &QShortcut::activated, this, [this] { findNext(1); });
        auto* sf3 = new QShortcut(QKeySequence(Qt::SHIFT | Qt::Key_F3), this);
        connect(sf3, &QShortcut::activated, this, [this] { findNext(-1); });
        // Ctrl+F, as in an editor: to the box, its text selected to type over.
        auto* cf = new QShortcut(QKeySequence::Find, this);
        connect(cf, &QShortcut::activated, this, [this] { le_find_->setFocus(); le_find_->selectAll(); });
    }
    // Why the table is empty, or what it ranks: a tooltip alone isn't seen.
    lbl_scoring_ = new QLabel;
    lbl_scoring_->setWordWrap(true);
    lbl_scoring_->hide();
    top->addWidget(lbl_scoring_);
    tbl_rank_ = new QTableWidget(0, 0);
    tbl_rank_->verticalHeader()->setVisible(false);
    tbl_rank_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    tbl_rank_->setSelectionBehavior(QAbstractItemView::SelectRows);
    tbl_rank_->setContextMenuPolicy(Qt::CustomContextMenu);
    tbl_rank_->setToolTip("Code ranked by the largest |value| of the plot's main curve on its "
                          "samples, each sample credited to one instruction (see Lag). Click a row "
                          "to show its best run, or an iteration's cell to show its run in that "
                          "iteration; right-click to copy the table. On the plot, Alt+Left/Right "
                          "goes to the same code in the previous or next iteration.");
    tbl_rank_->setMinimumHeight(220);   // inside the scroll area it would shrink to nothing
    top->addWidget(tbl_rank_, 1);

    auto* bb = new QDialogButtonBox;
    auto* btn_attach = bb->addButton("Move strip to active tab", QDialogButtonBox::ActionRole);
    btn_attach->setToolTip("Attach the strip to the active tab's plot; on a t-test, SNR or POI tab "
                           "this also ranks the code.");
    auto* btn_remove = bb->addButton("Remove strip", QDialogButtonBox::ActionRole);
    addTableExportButtons(bb, tbl_rank_, this, "timeline");
    bb->addButton(QDialogButtonBox::Close);
    outer->addWidget(bb);

    rebuild_timer_ = new QTimer(this);
    rebuild_timer_->setSingleShot(true);
    rebuild_timer_->setInterval(150);
    connect(rebuild_timer_, &QTimer::timeout, this, [this] {
        readMapping();
        if (mapping_dirty_) saveMappingNow();
        rebuild();
    });
    auto later = [this] { rebuild_timer_->start(); };
    auto moved = [this, later] { mapping_dirty_ = true; later(); };
    connect(sp_clock_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, moved);
    connect(sp_rate_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, moved);
    // Moving cycle 0 moves the pinned anchors with it (they'd override it otherwise).
    connect(sp_origin_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this, moved](double v) {
        const double d = v - map_.origin;
        map_.origin = v;
        for (auto& a : map_.anchors) a.second += d;
        if (!map_.anchors.empty()) refreshAnchors();
        moved();
    });
    // The latency moves cycle 0 by the difference (and the anchors with it, through the origin).
    connect(sp_latency_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this](double v) {
        const double d = v - latency_;
        latency_ = v;
        sp_origin_->setValue(sp_origin_->value() + d * sp_rate_->value() / sp_clock_->value());
        mapping_dirty_ = true;
        rebuild_timer_->start();
    });
    // The strip keeps each instruction's code key and iteration (for the POI
    // panel), so these rebuild it; rebuild() ranks again too.
    connect(cb_rank_by_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] { rebuild(); });
    connect(cb_rank_agg_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] { rank(); });
    connect(cb_period_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] { rebuild(); });
    connect(cb_colour_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] { rebuild(); });
    connect(sp_lag_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, later);
    connect(sp_thr_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this, later] {
        // setThreshold blocks this signal: a change here was typed.
        chk_thr_auto_->setChecked(false);
        later();
    });
    connect(chk_thr_auto_, &QCheckBox::toggled, this, [this](bool on) { if (on) rebuild(); });
    connect(cb_score_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] { rank(); });
    connect(btn_lag_scan_, &QPushButton::clicked, this, [this] { scanLagNow(); });
    connect(le_args_, &QLineEdit::textChanged, this, [this] { syncTraceSpin(); checkWarnings(); });
    connect(sp_trace_, qOverload<int>(&QSpinBox::valueChanged), this, [this](int v) {
        const QString a = withTraceArg(le_args_->text(), v);
        if (a != le_args_->text()) le_args_->setText(a);
    });
    connect(cb_func_, &QComboBox::currentTextChanged, this, [this] { checkWarnings(); });
    connect(cb_window_, &QComboBox::currentTextChanged, this, [this] { checkWarnings(); });
    connect(cb_target_, &QComboBox::currentTextChanged, this, [this] { checkWarnings(); });

    connect(btn_elf, &QPushButton::clicked, this, [this] {
        const QString p = QFileDialog::getOpenFileName(this, "Firmware ELF", QFileInfo(le_elf_->text()).path(),
                                                       "ELF files (*.elf *.axf *.out);;All files (*)");
        if (p.isEmpty()) return;
        le_elf_->setText(p);
        listFunctions();
    });
    connect(btn_capture, &QPushButton::clicked, this, [this] {
        const QString d = QFileDialog::getExistingDirectory(this, "Capture folder", expandHome(le_capture_->text()));
        if (d.isEmpty()) return;
        switchCapture(d);
        fillFromCapture();
    });
    connect(btn_fill, &QPushButton::clicked, this, [this] { fillFromCapture(); });
    // A capture typed in: its own anchors and saved mapping, not the last one's.
    connect(le_capture_, &QLineEdit::editingFinished, this, [this] {
        if (sameCaptureDir(expandHome(le_capture_->text()), mapped_capture_)) return;
        const bool had = !map_.anchors.empty();
        const QString restored = switchCapture(expandHome(le_capture_->text()));
        QString status = "Another capture: press Fill in to take its setup.";
        if (had) status += " The anchors pinned for the last capture don't apply to it.";
        lbl_status_->setText(status);   // a restored alignment: switchCapture said so under Align
    });
    connect(le_elf_, &QLineEdit::editingFinished, this, [this] { listFunctions(); checkWarnings(); });
    connect(btn_scasim, &QPushButton::clicked, this, [this] {
        const QString d = QFileDialog::getExistingDirectory(this, "sca-sim-trace folder", le_scasim_->text());
        if (!d.isEmpty()) le_scasim_->setText(d);
    });
    // The button stops a running emulation (a window that never closes can run for many minutes).
    connect(btn_emulate_, &QPushButton::clicked, this, [this] {
        if (emulating()) stopEmulation();
        else emulate();
    });
    connect(btn_csv, &QPushButton::clicked, this, [this] {
        const QString p = QFileDialog::getOpenFileName(this, "Instruction timeline", recentDir("timeline"),
                                                       "Timelines (*.csv);;All files (*)");
        if (p.isEmpty()) return;
        updateRecentDir("timeline", p);
        loadCsv(p);
    });
    connect(btn_pin, &QPushButton::clicked, this, [this] {
        if (sel_ < 0 || !tl_) return;
        if (!map_.addAnchor(static_cast<double>(tl_->rows[sel_].cycle), sp_pin_->value()))
            QMessageBox::warning(this, "Instruction Timeline", "That anchor would put a later instruction "
                                 "before an earlier one. Remove the anchor in the way first.");
        refreshAnchors();
        saveMappingNow();
        rebuild();
    });
    connect(btn_pin_p1_, &QPushButton::clicked, this, [this] {
        if (std::isnan(p1_raw_)) return;
        sp_pin_->setValue(p1_raw_);
        if (sel_ >= 0 && tl_ && !map_.addAnchor(static_cast<double>(tl_->rows[sel_].cycle), p1_raw_))
            QMessageBox::warning(this, "Instruction Timeline", "That anchor would put a later instruction "
                                 "before an earlier one. Remove the anchor in the way first.");
        refreshAnchors();
        saveMappingNow();
        rebuild();
    });
    connect(btn_unpin, &QPushButton::clicked, this, [this] { removeAnchor(lst_anchors_->currentRow()); });
    // The list is worked from the keyboard too: Delete (or Backspace, as on a Mac) removes.
    for (const QKeySequence& k : {QKeySequence(QKeySequence::Delete), QKeySequence(Qt::Key_Backspace)}) {
        auto* sc = new QShortcut(k, lst_anchors_);
        sc->setContext(Qt::WidgetShortcut);
        connect(sc, &QShortcut::activated, this, [this] { removeAnchor(lst_anchors_->currentRow()); });
    }
    // Double-click: select the pinned instruction and show it on the plot.
    connect(lst_anchors_, &QListWidget::itemDoubleClicked, this, [this](QListWidgetItem* it) {
        const int i = lst_anchors_->row(it);
        if (!tl_ || i < 0 || i >= static_cast<int>(map_.anchors.size())) return;
        const int row = tl_->rowAtCycle(map_.anchors[static_cast<size_t>(i)].first);
        if (row < 0) {
            setAlignStatus("That anchor's cycle is outside the timeline.");
            return;
        }
        select(row, true);
    });
    connect(btn_clear_anchors, &QPushButton::clicked, this, [this] {
        if (map_.anchors.empty()) return;
        map_.anchors.clear();
        dropUndoFit();
        refreshAnchors();
        saveMappingNow();
        rebuild();
    });
    connect(btn_fit_, &QPushButton::clicked, this, [this] { fitIterations(); });
    connect(btn_clock_, &QPushButton::clicked, this, [this] { measureClockNow(); });
    connect(btn_undo_fit_, &QPushButton::clicked, this, [this] {
        // Only onto the timeline and capture they were taken from: another's
        // anchors would be saved as its alignment.
        if (!tl_ || undo_key_ != mappingKey(expandHome(le_capture_->text()), *tl_, le_csv_->text())) {
            dropUndoFit();
            setAlignStatus("Nothing to undo: the fit was made on another timeline or capture.");
            return;
        }
        map_.anchors = undo_anchors_;
        dropUndoFit();
        refreshAnchors();
        saveMappingNow();
        rebuild();
        setAlignStatus("The anchors are back as they were before the fit.");
    });
    // The row a cell stands for: an iteration's cell holds the run in that
    // iteration, the others (and an iteration it didn't run in) the best run.
    auto rowOfCell = [this](int r, int c) {
        if (auto* it = tbl_rank_->item(r, c); it && it->data(Qt::UserRole).isValid()) {
            const int row = it->data(Qt::UserRole).toInt();
            if (row >= 0) return row;
        }
        auto* it0 = tbl_rank_->item(r, 0);
        return it0 ? it0->data(Qt::UserRole).toInt() : -1;
    };
    connect(tbl_rank_, &QTableWidget::cellClicked, this, [this, rowOfCell](int r, int c) {
        select(rowOfCell(r, c), true);
    });
    // The arrow keys in the table walk the peaks too (and along a row, its iterations).
    connect(tbl_rank_, &QTableWidget::currentCellChanged, this, [this, rowOfCell](int r, int c, int prev, int prev_c) {
        if ((r == prev && c == prev_c) || r < 0) return;
        select(rowOfCell(r, c), true);
    });
    connect(tbl_rank_, &QWidget::customContextMenuRequested, this, [this](const QPoint& pos) {
        QMenu menu(this);
        QAction* copy = menu.addAction("Copy table");
        copy->setEnabled(tbl_rank_->rowCount() > 0);
        if (menu.exec(tbl_rank_->viewport()->mapToGlobal(pos)) != copy) return;
        QApplication::clipboard()->setText(tableToCsv(tbl_rank_, true, '\t'));
    });
    connect(btn_cmp_file, &QPushButton::clicked, this, [this] {
        const QString p = QFileDialog::getOpenFileName(this, "Compare with timeline", recentDir("timeline"),
                                                       "Timelines (*.csv);;All files (*)");
        if (p.isEmpty()) return;
        updateRecentDir("timeline", p);
        openCompare(p);
    });
    connect(btn_cmp_iter_, &QPushButton::clicked, this, [this] {
        cmp_mode_ = Compare::Iterations;
        cmp_gen_->fetch_add(1);   // a file still being read or compared is dropped
        cmp_tl_.reset();
        cmp_diff_.reset();
        cmp_path_.clear();
        showCompare();
        rebuild();
    });
    connect(btn_cmp_clear_, &QPushButton::clicked, this, [this] {
        cmp_mode_ = Compare::None;
        cmp_gen_->fetch_add(1);
        cmp_tl_.reset();
        cmp_diff_.reset();
        cmp_path_.clear();
        showCompare();
        rebuild();
    });
    auto selectHunk = [this](int r) {
        if (auto* it = tbl_diff_->item(r, 1); it && it->data(Qt::UserRole).isValid() && tl_ && !tl_->rows.empty())
            select(std::min(it->data(Qt::UserRole).toInt(), static_cast<int>(tl_->rows.size()) - 1), true);
    };
    connect(tbl_diff_, &QTableWidget::cellClicked, this, [selectHunk](int r, int) { selectHunk(r); });
    connect(tbl_diff_, &QTableWidget::currentCellChanged, this, [selectHunk](int r, int, int prev, int) {
        if (r >= 0 && r != prev) selectHunk(r);
    });
    connect(btn_attach, &QPushButton::clicked, this, [this] { attach(ws_.activePlot()); });
    connect(btn_remove, &QPushButton::clicked, this, [this] {
        if (plot_) { plot_->setInstructionTrack(nullptr); plot_->setHighlightBand(0, 0); }
        chk_pred_->setChecked(false);   // removes the predicted curve too
    });
    connect(chk_pred_, &QCheckBox::toggled, this, [this](bool on) {
        if (on) updatePredicted(true);
        else removePredicted();
    });
    connect(cb_pred_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] {
        if (chk_pred_->isChecked()) updatePredicted(true);
    });
    connect(bb, &QDialogButtonBox::rejected, this, &QDialog::close);
    connect(this, &QDialog::finished, this, [this] { saveSettings(); });
    rank_tip_ = tbl_rank_->toolTip();

    {
        // At most the screen's free area (the parent window's screen).
        QSize sz(720, 860);
        if (const QScreen* scr = ws.window() ? ws.window()->screen() : QGuiApplication::primaryScreen()) {
            const QRect avail = scr->availableGeometry();
            sz = sz.boundedTo(QSize(avail.width() - 40, avail.height() - 60));
        }
        resize(sz);
    }
    attach(plot);
    syncTraceSpin();
    followCapture();
    if (!le_elf_->text().isEmpty()) listFunctions();
}

// The emulator processes go with the dialog, before its widgets: their
// finished() handlers must not run on a half-destroyed dialog.
TimelineDialog::~TimelineDialog() {
    // Jobs still on the pool stop early and show nothing.
    load_gen_->fetch_add(1);
    build_gen_->fetch_add(1);
    rank_gen_->fetch_add(1);
    saveSettings();
    // The predicted curve is this dialog's: it shouldn't outlive it on the
    // plot (or go into figure exports, or be added twice on reopening).
    if (data_conn_) disconnect(data_conn_);
    removePredicted();
    for (QProcess* p : findChildren<QProcess*>()) stopProcess(p);
    proc_ = nullptr;
    if (native_job_ >= 0) ws_.cancelJob(native_job_);   // its completion sees the dialog gone
    native_job_ = -1;
}

void TimelineDialog::stopProcess(QProcess* p) {
    if (!p) return;
    disconnect(p, nullptr, this, nullptr);
    if (p->state() != QProcess::NotRunning) {
        p->kill();
        p->waitForFinished(1000);
    }
    p->deleteLater();
}

void TimelineDialog::followCapture() {
    const auto file = ws_.activeTraces().file;
    if (!file) return;
    const QFileInfo fi(QString::fromStdString(file->path()));
    const QString dir = fi.isDir() ? fi.absoluteFilePath() : fi.absolutePath();
    if (!QFileInfo::exists(QDir(dir).filePath("meta.json"))) return;
    switchCapture(dir);   // says under Align whether an alignment was restored
    if (QDir(dir) == QDir(expandHome(appSettings().value(settingsKey("capture_filled")).toString())))
        return;
    // Fill in only over what was filled in before (or nothing): not over the user's own edits.
    const QString filled = appSettings().value(settingsKey("filled_args")).toString();
    if (!le_args_->text().trimmed().isEmpty() && withTraceArg(le_args_->text(), -1) != filled) {
        lbl_status_->setText("This tab is another capture: press Fill in to take its setup "
                             "(it replaces the arguments you edited).");
        return;
    }
    fillFromCapture();
}

QString TimelineDialog::switchCapture(const QString& dir) {
    if (le_capture_->text() != dir && expandHome(le_capture_->text()) != dir) le_capture_->setText(dir);
    if (sameCaptureDir(dir, mapped_capture_)) return {};
    // A change to the clock, rate or origin still waiting for the timer is the old capture's.
    rebuild_timer_->stop();
    if (mapping_dirty_ && tl_) {
        readMapping();
        saveMapping(mappingsFile(), mappingKey(mapped_capture_, *tl_, le_csv_->text()),
                    mappingToJson(map_, sp_clock_->value(), sp_rate_->value(), sp_latency_->value(), lead_));
    }
    mapping_dirty_ = false;
    mapped_capture_ = dir;
    dropUndoFit();
    map_.anchors.clear();
    refreshAnchors();
    capture_first_ = capture_last_ = -1;
    {
        CaptureSetup c;
        QString err;
        if (!dir.isEmpty() && readCaptureSetup(dir, c, err)) {
            capture_first_ = c.iter_first;
            capture_last_ = c.iter_last;
        }
    }
    const QString restored = restoreMapping(lead_);
    setAlignStatus(restored);   // the last capture's fit result is not this one's
    readMapping();
    if (tl_) fillPeriods();   // the period guess follows the capture's iterations
    rebuild();
    mapping_dirty_ = false;
    return restored;
}

void TimelineDialog::fillFromCapture() {
    // A capture typed in but not yet taken (the box still has the focus) is switched to first.
    switchCapture(expandHome(le_capture_->text()));
    CaptureSetup c;
    QString err;
    // An emulator that can replay a captured trace gets --capture: the exact key, seed and point.
    const QString capture = expandHome(le_capture_->text());
    const bool py_replay = QFileInfo::exists(QDir(scasimDir()).filePath("src/scasim/replay.py"));
    QString mode;            // no native emulator: what sca-sim-trace can do decides
    bool native_ok = false;  // the built-in emulator replays this capture (targets/sca25519)
#ifdef TRS_HAVE_NATIVE_EMU
    if (cb_emulator_ && cb_emulator_->isEnabled()) mode = cb_emulator_->currentText();
    if (mode == "Auto" && !py_replay) {
        // Auto runs natively whatever the native emulator accepts, so a Python
        // without replay.py (or none at all) only matters when it doesn't.
        CaptureSetup r;
        QString e, why;
        if (readCaptureSetup(capture, r, e, true))
            native_ok = nativeTimelineSupports(timelineRunArgs(expandHome(le_elf_->text()), r.function, "-",
                                                               r.window, cb_target_->currentText(), r.args,
                                                               false),
                                               why);
    }
#endif
    const bool replay = captureReplayWanted(mode, py_replay, native_ok);
    if (!readCaptureSetup(capture, c, err, replay)) {
        lbl_status_->setText(err);
        return;
    }
    // Another capture: the anchors pinned for the last one don't apply, nor its trace number.
    const bool same = QDir(expandHome(le_capture_->text())) ==
                      QDir(expandHome(appSettings().value(settingsKey("capture_filled")).toString()));
    if (!same) {
        dropUndoFit();
        if (!map_.anchors.empty()) {
            map_.anchors.clear();
            refreshAnchors();
        }
    }
    cb_func_->setEditText(c.function);
    le_args_->setText(withTraceArg(c.args, same ? sp_trace_->value() : -1));
    cb_window_->setCurrentText(c.window);
    // The rate first: the latency is converted to samples with it.
    if (!std::isnan(c.rate_msps)) sp_rate_->setValue(c.rate_msps);
    // And the loaded timeline's lead-in: a region 'full' call starts that long after the trigger.
    if (!tl_) lead_ = 0;
    if (!std::isnan(c.origin))
        sp_origin_->setValue(c.origin + (sp_latency_->value() + lead_) * sp_rate_->value() / sp_clock_->value());
    QString status = c.summary;
    if (!c.hex.isEmpty()) {
        const QString elf = findElfFor(c.hex);
        if (!elf.isEmpty()) {
            if (elf != expandHome(le_elf_->text())) {
                le_elf_->setText(elf);
                listFunctions();
            }
            status += QString(" ELF: %1 (same bytes as %2).").arg(QFileInfo(elf).fileName(), QFileInfo(c.hex).fileName());
        } else {
            status += QString(" No ELF found with the bytes of %1: pick it (it's looked for beside the "
                              "current ELF and the .hex).").arg(QFileInfo(c.hex).fileName());
        }
    }
    if (!c.hex_note.isEmpty()) status += " " + c.hex_note;
    capture_first_ = c.iter_first;
    capture_last_ = c.iter_last;
    QString restored;
    if (tl_) {
        restored = restoreMapping(lead_);
        fillPeriods();
        rebuild();
    }
    // meta.json has no clock, so the Clock stays whatever was last used; a saved mapping
    // brings its own, otherwise say which one R is about to be computed from.
    QString align = restored;
    if (!restored.startsWith("Restored"))
        align += QString("%1Clock: %2 MHz (not in meta.json; check it).")
                     .arg(align.isEmpty() ? "" : " ").arg(sp_clock_->value());
    setAlignStatus(align);
    lbl_status_->setText(status);
    appSettings().setValue(settingsKey("capture_filled"), le_capture_->text());
    appSettings().setValue(settingsKey("filled_args"), c.args);
    saveSettings();
}

void TimelineDialog::syncTraceSpin() {
    const QString a = le_args_->text();
    sp_trace_->setEnabled(withTraceArg(a, 0) != withTraceArg(a, -1));   // it replays a capture
    const QSignalBlocker block(sp_trace_);
    sp_trace_->setValue(traceArg(a));
}

QString TimelineDialog::findElfFor(const QString& hex) const {
    const QString current = expandHome(le_elf_->text());
    if (!current.isEmpty() && elfMatchesHex(current, hex)) return current;
    QStringList dirs;
    if (!current.isEmpty()) dirs << QFileInfo(current).absolutePath();
    dirs << QFileInfo(hex).absolutePath();
    for (const QString& d : dirs)
        for (const QFileInfo& f : QDir(d).entryInfoList({"*.elf", "*.axf"}, QDir::Files, QDir::Name))
            if (elfMatchesHex(f.absoluteFilePath(), hex)) return f.absoluteFilePath();
    return {};
}

void TimelineDialog::attach(PlotWidget* plot) {
    const bool moved = plot_ != plot;
    if (plot_ && plot_ != plot) { plot_->setInstructionTrack(nullptr); plot_->setHighlightBand(0, 0); }
    disconnect(click_conn_);
    disconnect(meas_conn_);
    disconnect(data_conn_);
    disconnect(step_conn_);
    disconnect(sibling_conn_);
    disconnect(clear_conn_);
    plot_ = plot;
    showAxisWarning();
    if (!plot_) return;
    if (plot_->axisSecondsPerSample() > 0) {
        const QSignalBlocker b(sp_rate_);
        sp_rate_->setValue(1e-6 / plot_->axisSecondsPerSample());
    }
    click_conn_ = connect(plot_, &PlotWidget::instructionClicked, this, [this](int row, bool function) {
        if (!tl_ || row < 0 || row >= static_cast<int>(tl_->rows.size())) return;
        if (function) zoomToRun(row);   // a call on the function row: zoom in on it
        select(row, false);
    });
    // Left/Right on the plot: the next instruction (kept in view); Shift: the next call, zoomed to.
    step_conn_ = connect(plot_, &PlotWidget::instructionStep, this, [this](int delta, bool function) {
        if (!tl_ || !plot_) return;
        // Step from what is highlighted: another tool's band (a POI point) can
        // have replaced this dialog's selection since it was made.
        const int row = tl_->stepRow(highlightedRow(), delta, function);
        if (row < 0) return;
        if (function) zoomToRun(row);
        select(row, !function);
    });
    // Alt+Left/Right on the plot: the same code in the previous or next iteration.
    sibling_conn_ = connect(plot_, &PlotWidget::instructionSibling, this, [this](int delta) { stepSibling(delta); });
    // Esc on the plot: nothing is selected any more (the arrows step from nothing).
    clear_conn_ = connect(plot_, &PlotWidget::highlightCleared, this, [this] {
        sel_ = -1;
        lbl_sel_->setText("Click an instruction on the strip under the plot.");
    });
    meas_conn_ = connect(plot_, &PlotWidget::measurementUpdated, this,
                         [this](int64_t s1, double, int64_t s2, double, bool has_p2) {
        if (!plot_) return;
        if (s1 == 0 && s2 == 0 && !has_p2) {   // cleared (clearMeasurement's signal), not a point at 0
            p1_raw_ = std::nan("");
            btn_pin_p1_->setEnabled(false);
            btn_pin_p1_->setText("Pin selected to P1");
            return;
        }
        p1_raw_ = static_cast<double>(s1) + rawOffset();
        btn_pin_p1_->setEnabled(true);
        btn_pin_p1_->setText(QString("Pin selected to P1 (%1)").arg(static_cast<qint64>(p1_raw_)));
    });
    // Another curve (a POI method, a trimmed t-test) or axis: place and rank again.
    data_conn_ = connect(plot_, &PlotWidget::dataChanged, this, [this] {
        if (pred_changing_) return;   // only the predicted curve came or went: nothing to place again
        rebuild_timer_->start();
    });
    readMapping();
    rebuild();
    // The selection's band goes along to the new plot (unless it has a band of its own).
    if (moved && tl_ && sel_ >= 0 && !plot_->hasHighlight()) {
        const auto& r = tl_->rows[static_cast<size_t>(sel_)];
        const double off = rawOffset() - valueLag();
        last_band0_ = map_.sampleOf(static_cast<double>(r.cycle)) - off;
        last_band1_ = map_.sampleOf(static_cast<double>(r.cycle + r.cycles)) - off;
        plot_->setHighlightBand(last_band0_, last_band1_);
    }
}

QString TimelineDialog::scasimDir() const { return expandHome(le_scasim_->text()); }

QString TimelineDialog::pythonPath() const {
    const QString py = expandHome(le_python_->text());
    if (!py.isEmpty()) return py;
    const QString venv = QDir(scasimDir()).filePath(".venv/bin/python");
    return !scasimDir().isEmpty() && QFileInfo::exists(venv) ? venv : QString("python3");
}

QProcessEnvironment TimelineDialog::emulatorEnv() const {
    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    const QString src = QDir(scasimDir()).filePath("src");
    const QString old = env.value("PYTHONPATH");
    env.insert("PYTHONPATH", old.isEmpty() ? src : src + QDir::listSeparator() + old);
    env.insert("UC_IGNORE_REG_BREAK", "1");
    return env;
}

void TimelineDialog::listFunctions() {
    const QString elf = expandHome(le_elf_->text());
    if (elf.isEmpty() || !QFileInfo::exists(elf)) return;
    const QDateTime mtime = QFileInfo(elf).lastModified();
    if (elf == listed_elf_ && mtime == listed_mtime_) return;   // already listed (focus changes call this too)
    auto fill = [this, elf, mtime](QStringList names) {
        names.sort(Qt::CaseInsensitive);
        const QString keep = cb_func_->currentText();
        cb_func_->clear();
        cb_func_->addItems(names);
        cb_func_->setEditText(keep);
        cb_func_->setToolTip(QString("%1 functions in %2. The function to emulate, from the start of its "
                                     "call.").arg(names.size()).arg(QFileInfo(elf).fileName()));
        listed_elf_ = elf;
        listed_mtime_ = mtime;
    };
#ifdef TRS_HAVE_NATIVE_EMU
    // Only ELF reading: native whenever it is built in.
    {
        stopProcess(list_proc_);
        QStringList names;
        QString err;
        if (!nativeListFunctions(elf, names, err)) {
            lbl_status_->setText("Couldn't list the ELF's functions: " + err);
            return;
        }
        fill(names);
        return;
    }
#endif
    if (scasimDir().isEmpty()) return;
    stopProcess(list_proc_);   // an older listing would overwrite this one
    auto* p = new QProcess(this);
    list_proc_ = p;
    p->setProcessEnvironment(emulatorEnv());
    connect(p, &QProcess::finished, this, [this, p, elf, fill](int code, QProcess::ExitStatus) {
        p->deleteLater();
        if (elf != expandHome(le_elf_->text())) return;   // the ELF changed meanwhile
        if (code != 0) {
            lbl_status_->setText("Couldn't list the ELF's functions: " +
                                 QString::fromUtf8(p->readAllStandardError()).trimmed().section('\n', -1));
            return;
        }
        const QJsonArray fns = QJsonDocument::fromJson(p->readAllStandardOutput()).array();
        QStringList names;
        for (const auto& f : fns) {
            const QJsonObject o = f.toObject();
            if (o.value("size").toInt() > 0) names << o.value("name").toString();
        }
        fill(names);
    });
    connect(p, &QProcess::errorOccurred, this, [this, p](QProcess::ProcessError e) {
        if (e != QProcess::FailedToStart) return;
        lbl_status_->setText("Couldn't start " + pythonPath() + " to list the ELF's functions.");
        p->deleteLater();
    });
    p->start(pythonPath(), {"-m", "scasim.timeline", elf, "--list-functions"});
}

void TimelineDialog::emulate() {
    const QString elf = expandHome(le_elf_->text()), fn = cb_func_->currentText().trimmed();
    if (elf.isEmpty() || fn.isEmpty()) {
        QMessageBox::information(this, "Instruction Timeline", "Pick the firmware ELF and the function to run.");
        return;
    }
    if (emulating()) return;
    if (const QString bad = timelineUserArgsProblem(le_args_->text()); !bad.isEmpty()) {
        QMessageBox::information(this, "Instruction Timeline", bad);
        return;
    }
    const QString dir = QStandardPaths::writableLocation(QStandardPaths::CacheLocation) + "/timelines";
    // Named for what it emulates too, so two captures (other iterations) keep their own file.
    auto outFor = [&](bool native) {
        return timelineCacheFile(dir, elf, fn, le_args_->text(), cb_window_->currentText(),
                                 cb_target_->currentText(), native);
    };
    QString python_why;   // why the native emulator doesn't do it (Auto falls back to Python)
    // Why the run goes to sca-sim-trace at all, for the message when it isn't set.
    QString no_native =
        "this trs-viewer was built without the built-in emulator (unicorn and capstone weren't found "
        "when it was built: run tools/setup_native_emu.sh, then configure and build again)";
#ifdef TRS_HAVE_NATIVE_EMU
    // Auto (the default) runs natively whenever the built-in emulator takes the run.
    const QString mode = cb_emulator_ && cb_emulator_->isEnabled() ? cb_emulator_->currentText() : QString();
    if (cb_emulator_ && !cb_emulator_->isEnabled())
        no_native = "the built-in emulator can't run here: " +
                    cb_emulator_->toolTip().section(": ", 1, -1);   // set with the why when it was disabled
    else if (mode == "Python")
        no_native = "Emulator is set to Python (set it to Auto to use the built-in one)";
    if (mode == "Auto" || mode == "Native") {
        const QString out = outFor(true);
        // Native runs record values whenever asked: no sca-sim-trace to ask.
        const QStringList args = timelineRunArgs(elf, fn, out, cb_window_->currentText(),
                                                 cb_target_->currentText(), le_args_->text(),
                                                 chk_values_->isChecked());
        QString why;
        const bool supports = nativeTimelineSupports(args, why);
        switch (pickTimelineEmulator(mode, supports)) {
        case TimelineEmulatorPick::Native:
            QDir().mkpath(dir);
            emulateNative(args, out);
            saveSettings();
            return;
        case TimelineEmulatorPick::Refuse:
            QMessageBox::information(this, "Instruction Timeline",
                                     "The built-in emulator can't do this run: " + why +
                                         "\nPick Emulator: Auto or Python to run it with sca-sim-trace.");
            return;
        case TimelineEmulatorPick::Python:
            python_why = why;
            break;
        }
    }
#endif
    if (!QFileInfo::exists(QDir(scasimDir()).filePath("src/scasim/timeline.py"))) {
        QString text = scasimDir().isEmpty()
                           ? QString("Set the sca-sim-trace folder: it does the emulation.")
                           : QString("%1 isn't a sca-sim-trace folder (no src/scasim/timeline.py).")
                                 .arg(scasimDir());
        if (!python_why.isEmpty()) text += "\n(The built-in emulator can't do this run: " + python_why + ")";
        else text += "\n(It's needed because " + no_native + ".)";
        QMessageBox::information(this, "Instruction Timeline", text);
        return;
    }
    QDir().mkpath(dir);
    const QString out = outFor(false);
    QStringList args{"-m", "scasim.timeline"};
    args << timelineRunArgs(elf, fn, out, cb_window_->currentText(), cb_target_->currentText(),
                            le_args_->text(), false);
    if (chk_values_->isChecked()) {
        // An older sca-sim-trace would stop on an option it doesn't know.
        QFile py(QDir(scasimDir()).filePath("src/scasim/timeline.py"));
        if (py.open(QIODevice::ReadOnly) && py.readAll().contains("\"--values\"")) {
            args << "--values";
        } else {
            QMessageBox::information(this, "Instruction Timeline",
                                     "This sca-sim-trace can't record values (no --values): emulating "
                                     "without them.");
        }
    }

    proc_ = new QProcess(this);
    proc_->setProcessEnvironment(emulatorEnv());
    err_buf_.clear();
    btn_emulate_->setText("Stop");
    lbl_status_->setText(python_why.isEmpty()
                             ? QString("Emulating… (Python emulator)")
                             : "Emulating… (Python emulator: the built-in one can't do this run: " + python_why + ")");
    // The emulator's progress lines, as they come.
    connect(proc_, &QProcess::readyReadStandardError, this, [this] {
        if (!proc_) return;
        err_buf_ += QString::fromUtf8(proc_->readAllStandardError());
        const QString last = err_buf_.trimmed().section('\n', -1).trimmed();
        if (!last.isEmpty()) lbl_status_->setText("Emulating (Python)… " + last);
    });
    connect(proc_, &QProcess::finished, this, [this, out, python_why](int code, QProcess::ExitStatus status) {
        // The progress reads have taken the earlier output already.
        const QString errs = (err_buf_ + QString::fromUtf8(proc_->readAllStandardError())).trimmed();
        err_buf_.clear();
        proc_->deleteLater();
        proc_ = nullptr;
        setEmulateText();
        if (status != QProcess::NormalExit || code != 0) {
            lbl_status_->setText("Emulation failed.");
            QMessageBox::warning(this, "Instruction Timeline", emulatorFailureText(status == QProcess::CrashExit,
                                                                                   code, errs));
            return;
        }
        lbl_status_->setText(errs.section('\n', -1));
        fallback_why_ = python_why;
        emulated_out_ = out;
        loadCsv(out);
    });
    connect(proc_, &QProcess::errorOccurred, this, [this](QProcess::ProcessError e) {
        if (e != QProcess::FailedToStart || !proc_) return;
        lbl_status_->setText("Couldn't start " + pythonPath() + ".");
        proc_->deleteLater();
        proc_ = nullptr;
        setEmulateText();
    });
    proc_->start(pythonPath(), args);
    saveSettings();
}

#ifdef TRS_HAVE_NATIVE_EMU
// The native emulator, as a workspace job: the same arguments and the same
// files as sca-sim-trace, its progress lines in the status, Stop cancels it
// (no file is written then).
void TimelineDialog::emulateNative(const QStringList& args, const QString& out) {
    const int gen = ++native_gen_;
    auto result = std::make_shared<NativeTimelineResult>();
    QPointer<TimelineDialog> self(this);
    btn_emulate_->setText("Stop");
    lbl_status_->setText("Emulating… (native emulator)");
    native_job_ = ws_.submitJob(
        "Timeline: native emulation",
        [self, gen, args, result](JobContext& ctx) {
            auto status = [self, gen](const QString& line) {
                QMetaObject::invokeMethod(QCoreApplication::instance(), [self, gen, line] {
                    if (!self || self->native_gen_ != gen) return;
                    self->lbl_status_->setText("Emulating (native)… " + line);
                }, Qt::QueuedConnection);
            };
            auto progress = [&ctx](int64_t done, int64_t total) { ctx.setProgress(done, total); };
            try {
                *result = runNativeTimeline(args, &ctx.cancel, status, progress);
            } catch (const std::bad_alloc&) {
                result->code = 1;
                result->errors = "Not enough memory to emulate this window: narrow it or lower --max-rows.";
            } catch (const std::exception& e) {
                result->code = 1;
                result->errors = QString("The native emulator failed: %1").arg(e.what());
            }
            return result->code == 0;
        },
        [self, gen, out, result](bool ok) {
            if (!self || self->native_gen_ != gen) return;   // stopped, or the dialog is gone
            self->native_job_ = -1;
            // A job that threw past the catches above never set code: not a success
            // (loadCsv would read a stale file of an earlier run).
            if (!ok && !result->cancelled && result->code == 0) {
                result->code = 1;
                if (result->errors.isEmpty()) result->errors = "The native emulation job failed.";
            }
            self->setEmulateText();
            if (result->cancelled) {
                self->lbl_status_->setText("Emulation stopped.");
                return;
            }
            if (result->code != 0) {
                self->lbl_status_->setText("Emulation failed.");
                QMessageBox::warning(self, "Instruction Timeline",
                                     emulatorFailureText(false, result->code, result->errors));
                return;
            }
            self->lbl_status_->setText(result->summary + " (native emulator)");
            self->fallback_why_.clear();
            self->emulated_out_ = out;
            self->loadCsv(out);
        });
}
#endif

void TimelineDialog::loadCsv(const QString& path) {
    // Reading a full 255-iteration timeline (millions of rows) takes seconds:
    // on the pool. Loading another file before it is done drops this one.
    const int my = load_gen_->fetch_add(1) + 1;
    lbl_status_->setText(QString("Reading %1…").arg(QFileInfo(path).fileName()));
    QPointer<TimelineDialog> self(this);
    auto gen = load_gen_;
    QThreadPool::globalInstance()->start([self, gen, my, path] {
        auto t = std::make_shared<InstrTimeline>();
        QString err;
        bool ok = false;
        QString values_note;
        // An exception escaping a pool job ends the program: out of memory is
        // reported instead.
        try {
            ok = loadTimeline(path, *t, err);
            // The values sidecar, when the timeline names one; a problem with it
            // is a note, the timeline itself is still good.
            if (ok) attachTimelineValues(path, *t, values_note);
        } catch (const std::bad_alloc&) {
            t = std::make_shared<InstrTimeline>();
            ok = false;
            err = "Not enough memory to read this timeline.";
        }
        if (gen->load() != my) return;
        QMetaObject::invokeMethod(QCoreApplication::instance(), [self, gen, my, path, ok, err, values_note,
                                                                  t = std::shared_ptr<const InstrTimeline>(t)] {
            if (!self || gen->load() != my) return;
            if (!ok) {
                self->lbl_status_->setText("Couldn't read the timeline.");
                QMessageBox::warning(self, "Instruction Timeline", err);
                return;
            }
            self->showTimeline(path, t, values_note);
        }, Qt::QueuedConnection);
    });
}

void TimelineDialog::showTimeline(const QString& path, std::shared_ptr<const InstrTimeline> t,
                                  const QString& values_note) {
    tl_ = std::move(t);
    // What was worked out for the last timeline indexes its rows: gone, so
    // nothing reads them against this one before the new build lands.
    scores_.reset();
    {
        const QSignalBlocker block(tbl_rank_);
        tbl_rank_->setRowCount(0);
    }
    le_csv_->setText(path);
    map_.anchors.clear();
    dropUndoFit();   // the anchors before a fit on another timeline
    sel_ = -1;
    // A call that starts after the trigger edge (region 'full': cmd_go raises it, then calls) puts
    // cycle 0 that much later. A restored alignment is brought to this lead-in by restoreMapping.
    const double lead = leadInCycles(*tl_);
    const QString restored = restoreMapping(lead);
    if (restored.startsWith("Restored")) {
        lead_ = lead;
    } else if (lead != lead_) {
        const double d = lead - lead_;
        lead_ = lead;
        sp_origin_->setValue(sp_origin_->value() + d * sp_rate_->value() / sp_clock_->value());
    }
    const QString lead_note =
        lead > 0 ? QString(" The call starts %1 cycles after the trigger (cmd_go raises it first): "
                           "cycle 0 is placed that much after the trigger.").arg(lead)
                 : QString();
    refreshAnchors();
    fillPeriods();
    const QJsonObject& m = tl_->meta;
    lbl_status_->setText(QString("%1 instructions, %2 cycles%3%4%5.")
                             .arg(tl_->rows.size()).arg(tl_->total_cycles)
                             .arg(m.contains("entry") ? ", " + m.value("entry").toString() : QString())
                             .arg(m.contains("cycle_model") ? " (" + m.value("cycle_model").toString() + ")"
                                                            : QString())
                             .arg(timelineEmulatorNote(timelineEmulator(m),
                                                       path == emulated_out_ ? fallback_why_ : QString())));
    setAlignStatus((restored + lead_note).trimmed());
    if (const QString r = replaySummary(*tl_); !r.isEmpty()) lbl_status_->setText(lbl_status_->text() + " " + r);
    if (tl_->hasValues())
        lbl_status_->setText(lbl_status_->text() + " With the emulated values (hover an instruction).");
    else if (!values_note.isEmpty())
        lbl_status_->setText(lbl_status_->text() + " " + values_note);
    chk_pred_->setEnabled(tl_->hasValues());
    if (!tl_->hasValues()) {
        chk_pred_->setChecked(false);
        lbl_pred_->setText("No emulated values: emulate with Record values.");
    } else if (!chk_pred_->isChecked()) {
        lbl_pred_->clear();
    }
    readMapping();
    // The last comparison was of the old timeline: worked out again for this one.
    cmp_diff_.reset();
    iter_diff_.reset();
    iter_diff_of_.reset();
    if (cmp_mode_ == Compare::File) recompare();
    showCompare();
    rebuild();
    checkWarnings();
}

void TimelineDialog::openCompare(const QString& path) {
    const int my = cmp_gen_->fetch_add(1) + 1;
    lbl_cmp_->setText(QString("Reading %1…").arg(QFileInfo(path).fileName()));
    lbl_cmp_->show();
    QPointer<TimelineDialog> self(this);
    auto gen = cmp_gen_;
    QThreadPool::globalInstance()->start([self, gen, my, path] {
        auto t = std::make_shared<InstrTimeline>();
        QString err;
        const bool ok = loadTimeline(path, *t, err);
        if (gen->load() != my) return;
        QMetaObject::invokeMethod(QCoreApplication::instance(), [self, gen, my, path, ok, err,
                                                                  t = std::shared_ptr<const InstrTimeline>(t)] {
            if (!self || gen->load() != my) return;
            if (!ok) {
                self->lbl_cmp_->setText("Couldn't read the timeline to compare with.");
                QMessageBox::warning(self, "Instruction Timeline", err);
                return;
            }
            self->cmp_mode_ = Compare::File;
            self->cmp_path_ = path;
            self->cmp_tl_ = t;
            self->recompare();
        }, Qt::QueuedConnection);
    });
}

void TimelineDialog::recompare() {
    cmp_diff_.reset();
    if (cmp_mode_ != Compare::File || !cmp_tl_ || !tl_) {
        showCompare();
        return;
    }
    const int my = cmp_gen_->fetch_add(1) + 1;
    lbl_cmp_->setText(QString("Comparing with %1…").arg(QFileInfo(cmp_path_).fileName()));
    lbl_cmp_->show();
    // Millions of rows each: on the pool.
    QPointer<TimelineDialog> self(this);
    auto gen = cmp_gen_;
    QThreadPool::globalInstance()->start([self, gen, my, a = tl_, b = cmp_tl_] {
        auto d = std::make_shared<const TimelineDiff>(diffTimelines(*a, *b));
        if (gen->load() != my) return;
        QMetaObject::invokeMethod(QCoreApplication::instance(), [self, gen, my, a, d] {
            if (!self || gen->load() != my || self->tl_ != a) return;
            self->cmp_diff_ = d;
            self->showCompare();
            self->rebuild();
        }, Qt::QueuedConnection);
    });
}

void TimelineDialog::showCompare() {
    // The iterations' verdict, whenever there are iterations to compare.
    const QString iv = iter_diff_ ? iterationDiffSummary(*iter_diff_) : QString();
    lbl_iters_->setVisible(!iv.isEmpty());
    lbl_iters_->setText(iv);
    lbl_iters_->setStyleSheet(iter_diff_ && !iter_diff_->constantTime() ? "color: #b91c1c;" : "");
    btn_cmp_iter_->setEnabled(iter_diff_ && iter_diff_->n_iter >= 2);
    btn_cmp_clear_->setEnabled(cmp_mode_ != Compare::None);
    lbl_legend_->setVisible(cmp_mode_ != Compare::None);

    const std::shared_ptr<const void> src = cmp_mode_ == Compare::File ? std::shared_ptr<const void>(cmp_diff_)
                                          : cmp_mode_ == Compare::Iterations ? std::shared_ptr<const void>(iter_diff_)
                                                                             : nullptr;
    constexpr int kMaxRows = 5000;
    int total = 0;   // stretches in all
    if (cmp_mode_ == Compare::File && cmp_diff_) total = static_cast<int>(cmp_diff_->hunks.size());
    if (cmp_mode_ == Compare::Iterations && iter_diff_)
        for (const auto& it : iter_diff_->differing) total += static_cast<int>(it.diff.hunks.size());
    if (cmp_mode_ == Compare::None) {
        lbl_cmp_->hide();
    } else if (cmp_mode_ == Compare::File && cmp_diff_) {
        lbl_cmp_->setText(diffSummary(*cmp_diff_, QFileInfo(cmp_path_).fileName()));
        lbl_cmp_->show();
    } else if (cmp_mode_ == Compare::Iterations) {
        lbl_cmp_->setText(!iter_diff_ ? QString("Comparing the iterations…")
                          : iter_diff_->n_iter < 2 ? QString("Comparing iterations needs at least two: pick the "
                                                             "function called once per iteration under Iterations of.")
                          : iter_diff_->differing.empty() ? QString("Every iteration is the same as iteration %1.").arg(iter_diff_->ref)
                          : QString("Marked on the strip: where an iteration differs from iteration %1.").arg(iter_diff_->ref));
        lbl_cmp_->show();
    }   // a file still being read or compared keeps its "…" line
    if (total > kMaxRows)
        lbl_cmp_->setText(lbl_cmp_->text() + QString(" The list shows the first %1 of %2 stretches.").arg(kMaxRows).arg(total));
    if (src == shown_diff_ && (src || tbl_diff_->isHidden())) return;
    shown_diff_ = src;

    // The list: one row per stretch, at most 5000.
    const QSignalBlocker block(tbl_diff_);
    tbl_diff_->setRowCount(0);
    auto add = [this](int iteration, const DiffHunk& h, const QString& other, const QString& there, bool edge) {
        if (tbl_diff_->rowCount() >= kMaxRows) return;
        const int r = tbl_diff_->rowCount();
        tbl_diff_->insertRow(r);
        QString where = QString("row %1").arg(h.a0);
        if (tl_ && h.a0 >= 0 && static_cast<size_t>(h.a0) < tl_->rows.size()) {
            const auto& row = tl_->rows[static_cast<size_t>(h.a0)];
            const QString fn = tl_->str(row.function);
            where += QString(", cycle %1, %2").arg(row.cycle).arg(fn.isEmpty() ? QString("?") : fn);
        } else if (tl_ && !tl_->rows.empty()) {
            where += " (after the end)";
        }
        auto* it_iter = new QTableWidgetItem(iteration >= 0 ? QString::number(iteration) : QString());
        auto* it_where = new QTableWidgetItem(where);
        it_where->setData(Qt::UserRole, h.a0);
        auto* it_what = new QTableWidgetItem(diffHunkText(h, other) + (edge ? " (window edge)" : ""));
        tbl_diff_->setItem(r, 0, it_iter);
        tbl_diff_->setItem(r, 1, it_where);
        tbl_diff_->setItem(r, 2, it_what);
        tbl_diff_->setItem(r, 3, new QTableWidgetItem(there));
    };
    auto rows = [](int b0, int b1) {
        return b1 > b0 ? (b1 - b0 == 1 ? QString("row %1").arg(b0) : QString("rows %1–%2").arg(b0).arg(b1 - 1))
                       : QString("before row %1").arg(b0);
    };
    if (cmp_mode_ == Compare::File && cmp_diff_) {
        const QString other = QFileInfo(cmp_path_).fileName();
        for (const DiffHunk& h : cmp_diff_->hunks) add(-1, h, other, rows(h.b0, h.b1), false);
    } else if (cmp_mode_ == Compare::Iterations && iter_diff_) {
        const QString other = QString("iteration %1").arg(iter_diff_->ref);
        for (const auto& it : iter_diff_->differing)
            for (const DiffHunk& h : it.diff.hunks) add(it.iter, h, other, rows(h.b0, h.b1), it.edge);
    }
    tbl_diff_->setColumnHidden(0, cmp_mode_ != Compare::Iterations);
    tbl_diff_->setVisible(tbl_diff_->rowCount() > 0);
    tbl_diff_->resizeColumnsToContents();
}

QString TimelineDialog::elfSha() {
    const QString elf = expandHome(le_elf_->text());
    const QFileInfo fi(elf);
    if (elf.isEmpty() || !fi.isFile()) return {};
    if (elf != sha_path_ || fi.lastModified() != sha_mtime_) {
        sha_path_ = elf;
        sha_mtime_ = fi.lastModified();
        sha_ = fileSha256(elf);
    }
    return sha_;
}

void TimelineDialog::showAxisWarning() {
    const QString w = plot_ ? axisPositionWarning(plot_->axisPositionsKnown()) : QString();
    lbl_axis_->setVisible(!w.isEmpty());
    lbl_axis_->setText(w);
}

void TimelineDialog::checkWarnings() {
    std::vector<TimelineWarning> w;
    if (tl_) {
        // The length check only where the plot's index is a raw sample.
        const bool raw = plot_ && plot_->axisPositionsKnown();
        w = checkTimelineKinds(*tl_, elfSha(), cb_func_->currentText().trimmed(), le_args_->text(),
                               cb_window_->currentText(), map_, raw ? plot_->totalSamples() : 0,
                               raw ? rawOffset() : 0.0, cb_target_->currentText());
    }
    // Most severe first (checkTimelineKinds sorts them); three at most, the
    // rest in the tooltip, so a long list doesn't push the dialog apart.
    constexpr size_t kShown = 3;
    QStringList shown, all;
    emulate_fixes_ = false;
    for (size_t i = 0; i < w.size(); i++) {
        all << w[i].text;
        if (i < kShown) shown << "• " + w[i].text;
        emulate_fixes_ = emulate_fixes_ || w[i].emulateFixes();
    }
    if (w.size() > kShown) shown << QString("(and %1 more: hover here)").arg(w.size() - kShown);
    lbl_warn_->setVisible(!w.empty());
    lbl_warn_->setText(shown.join('\n'));
    lbl_warn_->setToolTip(all.join('\n'));
    setEmulateText();
}

void TimelineDialog::setEmulateText() {
    if (emulating()) return;   // it is the Stop button while the emulator runs
    // A timeline made with another setup is one click from being remade; a
    // warning that emulating again can't change (a replay mismatch, the
    // mapping, a finding about the code) doesn't ask for it.
    btn_emulate_->setText(emulate_fixes_ ? "Emulate again" : "Emulate");
}

void TimelineDialog::stopEmulation() {
    if (native_job_ >= 0) {
        ws_.cancelJob(native_job_);   // it writes no file; its completion is ignored
        native_job_ = -1;
        ++native_gen_;
    }
    QProcess* p = proc_;
    proc_ = nullptr;
    stopProcess(p);   // its handlers go first: no "Emulation failed" box
    err_buf_.clear();
    setEmulateText();
    lbl_status_->setText("Emulation stopped.");
}

QString TimelineDialog::mappingsFile() const {
    return QStandardPaths::writableLocation(QStandardPaths::CacheLocation) + "/timelines/mappings.json";
}

void TimelineDialog::saveMappingNow() {
    mapping_dirty_ = false;
    if (!tl_) return;
    saveMapping(mappingsFile(), mappingKey(expandHome(le_capture_->text()), *tl_, le_csv_->text()),
                mappingToJson(map_, sp_clock_->value(), sp_rate_->value(), sp_latency_->value(), lead_));
}

QString TimelineDialog::restoreMapping(double want_lead) {
    if (!tl_) return {};
    const QJsonObject o = loadMapping(mappingsFile(), mappingKey(expandHome(le_capture_->text()), *tl_, le_csv_->text()));
    if (o.isEmpty()) return {};
    TimelineMap m;
    double clock = 0, rate = 0, latency = 0, saved_lead = 0;
    QString err;
    if (!mappingFromJson(o, m, clock, rate, err, &latency, &saved_lead))
        return "The saved alignment wasn't used: " + err;
    // The key doesn't cover the lead-in: the same timeline emulated again with one (or a mapping
    // saved before the lead-in was kept) finds an origin set for another lead. Slide it over.
    const double d = want_lead - saved_lead;
    if (d != 0) m.shift(d * rate / clock);
    {
        // Set together: the origin's handler would move the anchors along a second time.
        const QSignalBlocker b1(sp_clock_), b2(sp_rate_), b3(sp_origin_), b4(sp_latency_);
        sp_clock_->setValue(clock);
        sp_rate_->setValue(rate);
        sp_origin_->setValue(m.origin);
        sp_latency_->setValue(latency);
        latency_ = sp_latency_->value();
    }
    map_ = m;
    lead_ = want_lead;
    refreshAnchors();
    readMapping();
    const QDateTime saved = QDateTime::fromString(o.value("saved").toString(), Qt::ISODateWithMs);
    return QString("Restored the alignment (%1 anchor%2, saved %3%4).")
        .arg(m.anchors.size()).arg(m.anchors.size() == 1 ? "" : "s")
        .arg(saved.isValid() ? saved.toLocalTime().toString("yyyy-MM-dd HH:mm") : QString("before"))
        .arg(d != 0 ? QString("; moved by %1 cycles for the call's lead-in").arg(d) : QString());
}

void TimelineDialog::fitIterations() {
    if (!tl_) return;
    const std::vector<int64_t> heads = callStartCycles(*tl_, cb_period_->currentData().toUInt());
    if (heads.size() < 2) {
        setAlignStatus("Fitting needs at least two iterations: pick the function called once per "
                             "iteration under Iterations of.");
        return;
    }
    double raw_offset = 0;
    if (const auto ref = fitReference(raw_offset, MeanFor::Fit)) applyFit(*ref, raw_offset, heads);
}

std::shared_ptr<const std::vector<float>> TimelineDialog::fitReference(double& raw_offset, MeanFor then) {
    raw_offset = 0;
    if (cb_fit_on_->currentIndex() == 1) {
        auto data = plot_ ? plot_->memTrace(plot_->primaryTrace()) : nullptr;
        if (!data || data->empty() || !plot_->axisPositionsKnown()) {
            setAlignStatus("This tab has no curve in raw sample positions to work on: open an Average "
                                 "of the capture, or use the mean of its traces (Fit on).");
            return nullptr;
        }
        raw_offset = rawOffset();
        return data;
    }
    const auto file = ws_.activeTraces().file;
    if (!file || file->header().num_traces < 1) {
        setAlignStatus("Make the capture's traces the active tab to work on their mean.");
        return nullptr;
    }
    const int n = std::min(64, file->header().num_traces);
    const QString key = QString::fromStdString(file->path()) + '|' + QString::number(n);
    if (mean_ && mean_key_ == key) return mean_;
    mean_for_ = then;   // a second click while averaging only changes what follows
    if (fit_job_ >= 0) return nullptr;
    // One trace in memory at a time, and the float mean: ~11 MB for 1.4M samples.
    auto mean = std::make_shared<std::vector<float>>();
    btn_fit_->setEnabled(false);
    btn_clock_->setEnabled(false);
    setAlignStatus(QString("Averaging the first %1 traces to work on…").arg(n));
    QPointer<TimelineDialog> self(this);
    fit_job_ = ws_.submitJob(QString("Timeline: mean of %1 traces").arg(n), [file, n, mean](JobContext& ctx) {
        const int64_t ns = file->header().num_samples;
        std::vector<float> buf(static_cast<size_t>(ns));
        mean->assign(static_cast<size_t>(ns), 0.f);
        for (int t = 0; t < n; t++) {
            if (ctx.cancelled()) return false;
            const int64_t got = file->readSamples(t, 0, ns, buf.data());
            for (int64_t i = 0; i < got; i++) (*mean)[static_cast<size_t>(i)] += buf[static_cast<size_t>(i)];
            ctx.setProgress(t + 1, n);
        }
        for (float& v : *mean) v /= static_cast<float>(n);
        return true;
    }, [self, mean, key](bool ok) {
        if (!self) return;
        self->fit_job_ = -1;
        self->btn_fit_->setEnabled(true);
        self->btn_clock_->setEnabled(true);
        if (!ok) {
            self->setAlignStatus("Averaging the traces stopped: nothing fitted or measured.");
            return;
        }
        self->mean_ = mean;
        self->mean_key_ = key;
        // With what is set now, which may have changed meanwhile.
        if (self->mean_for_ == MeanFor::Clock) self->measureClockNow();
        else self->fitIterations();
    });
    return nullptr;
}

void TimelineDialog::measureClockNow() {
    double raw_offset = 0;
    const auto ref = fitReference(raw_offset, MeanFor::Clock);
    if (!ref) return;
    const double rate = sp_rate_->value(), was = sp_clock_->value();
    const ClockMeasure m = measureClock(ref->data(), static_cast<int64_t>(ref->size()), rate, was);
    if (std::isnan(m.mhz)) {
        setAlignStatus("No clock measured: " + m.why + ".");
        return;
    }
    // Under 10 dB the "line" may be noise or a leakage pattern: report, don't set.
    if (m.prominence_db < 10) {
        setAlignStatus(QString("No clear clock line near %1 MHz (the strongest, at %2 MHz, stands only "
                                     "%3 dB above the rest). The Clock is unchanged; is this a mean trace?")
                                 .arg(was).arg(m.mhz, 0, 'f', 6).arg(m.prominence_db, 0, 'f', 1));
        return;
    }
    sp_clock_->setValue(m.mhz);   // saved with the mapping, as a typed change is
    const double ppm = (m.mhz / was - 1) * 1e6;
    QString note = QString("Clock measured: %1 MHz (%2 ppm from %3; the line stands %4 dB out; "
                           "R = %5 samples/cycle).")
                       .arg(m.mhz, 0, 'f', 6).arg(ppm, 0, 'f', 0).arg(was, 0, 'f', 6)
                       .arg(m.prominence_db, 0, 'f', 1).arg(rate / m.mhz, 0, 'f', 4);
    if (map_.anchors.size() >= 2)
        note += " Between the anchors the Clock doesn't matter (they set the rate there): fit the iterations "
                "again, or clear the anchors, for it to take effect everywhere.";
    setAlignStatus(note);
}

void TimelineDialog::applyFit(const std::vector<float>& ref, double raw_offset, const std::vector<int64_t>& heads) {
    int64_t spacing = std::numeric_limits<int64_t>::max();
    for (size_t k = 1; k < heads.size(); k++) spacing = std::min(spacing, heads[k] - heads[k - 1]);
    // Iteration 0 is placed from the fitted rate (see fitRepeats) and pinned with the rest.
    RepeatFit head0;
    const std::vector<RepeatFit> fits = fitRepeats(ref.data(), static_cast<int64_t>(ref.size()), raw_offset, map_,
                                                   heads, std::min<int64_t>(800, spacing / 2), 0.05, &head0);
    const auto h0 = static_cast<double>(heads[0]);
    const double s0 = head0.sample;
    TimelineMap m = map_;
    // Checked before any fit is pinned: the fits were moved with head 0, so
    // pinned without it they would sit off the map by that shift.
    if (!m.addAnchor(h0, s0)) {
        setAlignStatus(QString("Iteration 0's fitted place (sample %1) conflicts with a pin; nothing fitted. "
                                     "Remove the pin or pin iteration 0 by hand.").arg(s0, 0, 'f', 1));
        return;
    }
    QStringList nccs, missing;
    std::map<std::pair<double, double>, double> ncc;
    const RepeatFit* last = nullptr;
    for (size_t k = 0; k < fits.size(); k++) {
        if (acceptFit(fits[k]) && m.addAnchor(fits[k].cycle, fits[k].sample)) {
            nccs << QString::number(fits[k].ncc, 'f', 2);
            ncc[{fits[k].cycle, fits[k].sample}] = fits[k].ncc;
            last = &fits[k];
        } else {
            missing << QString("%1 (NCC %2)").arg(iterationLabel(static_cast<int>(k) + 1))
                           .arg(fits[k].ncc, 0, 'f', 2);
        }
    }
    if (!last) {
        setAlignStatus(QString("No iteration found in the trace: %1. Check iteration 0's place, or pin "
                                     "by hand.").arg(missing.join(", ")));
        return;
    }
    undo_anchors_ = map_.anchors;
    undo_key_ = mappingKey(expandHome(le_capture_->text()), *tl_, le_csv_->text());
    btn_undo_fit_->setEnabled(true);
    map_.anchors = m.anchors;
    fit_ncc_ = std::move(ncc);
    refreshAnchors();
    saveMappingNow();
    rebuild();
    const double stretch = (last->sample - s0) / (last->predicted - head0.predicted) - 1;
    const double moved0 = s0 - head0.predicted;
    const QString head_moved = std::fabs(moved0) < 0.5 ? QString()
        : QString(" Iteration 0 moved %1 samples (%2 cycles) %3.")
              .arg(std::fabs(moved0), 0, 'f', 1).arg(std::fabs(moved0) / map_.samples_per_cycle, 0, 'f', 1)
              .arg(moved0 > 0 ? "later" : "earlier");
    setAlignStatus(QString("Fitted %1 of %2 iterations (NCC %3): the device runs %4 % %5 than the "
                                 "mapping had it; effective R %6.%7%8")
                             .arg(nccs.size()).arg(fits.size()).arg(nccs.join(", "))
                             .arg(std::fabs(stretch) * 100, 0, 'f', 1).arg(stretch >= 0 ? "slower" : "faster")
                             .arg((last->sample - s0) / (last->cycle - h0), 0, 'f', 2)
                             .arg(head_moved)
                             .arg(missing.isEmpty() ? QString() : " Not found, pin by hand: " + missing.join(", ") + "."));
    // The fit looks for iteration 0's stretch in every later one: an iteration
    // that runs other code or takes other cycles won't look like it.
    if (iter_diff_ && iter_diff_of_ == cachedIterations() && !iter_diff_->constantTime())
        lbl_align_->setText(lbl_align_->text() + " Careful: " + iterationDiffSummary(*iter_diff_) +
                             " The fit assumes every iteration runs the same code in the same cycles.");
}

void TimelineDialog::dropUndoFit() {
    fit_ncc_.clear();   // the fit's anchors are gone or no longer this capture's
    undo_anchors_.clear();
    undo_key_.clear();
    btn_undo_fit_->setEnabled(false);
}

void TimelineDialog::fillPeriods() {
    const QSignalBlocker b(cb_period_);
    cb_period_->clear();
    cb_period_->addItem("(none)", 0u);
    if (!tl_) return;
    // Functions called more than once, with their call counts.
    std::map<uint32_t, std::set<int32_t>> calls;
    for (const auto& r : tl_->rows)
        if (r.function) calls[r.function].insert(r.call);
    std::vector<std::pair<QString, uint32_t>> fns;
    for (const auto& [f, c] : calls)
        if (c.size() >= 2) fns.emplace_back(QString("%1 (%2 calls)").arg(tl_->str(f)).arg(c.size()), f);
    std::sort(fns.begin(), fns.end());
    for (const auto& [text, f] : fns) cb_period_->addItem(text, f);
    int first = capture_first_, last = capture_last_;
    timelineIterations(*tl_, first, last);
    const uint32_t guess = first >= 0 ? guessPeriodFunction(*tl_, std::abs(first - last) + 1) : 0;
    const int i = cb_period_->findData(guess);
    cb_period_->setCurrentIndex(i >= 0 ? i : 0);
}

int TimelineDialog::iterationBit(int k) const {
    return iterationBitOf(tl_.get(), capture_first_, capture_last_, k);
}

QString TimelineDialog::iterationLabel(int k) const {
    const int bit = iterationBit(k);
    return bit < 0 ? QString("#%1").arg(k) : QString("bit %1").arg(bit);
}

void TimelineDialog::readMapping() {
    map_.samples_per_cycle = sp_rate_->value() / sp_clock_->value();
    map_.origin = sp_origin_->value();
    showR();
}

void TimelineDialog::showR() {
    QString t = QString("R = %1 samples/cycle").arg(map_.samples_per_cycle, 0, 'f', 3);
    // Between anchors their own rate counts, not the Clock: say what that is,
    // so a Clock that no longer matters doesn't look like the one in use.
    const AnchorLine l = anchorLine(map_.anchors);
    if (!std::isnan(l.slope)) {
        t += QString("; the anchors: %1 (clock %2 MHz)").arg(l.slope, 0, 'f', 3)
                 .arg(sp_rate_->value() / l.slope, 0, 'f', 4);
        if (map_.anchors.size() >= 3)
            t += QString(", %1 cycles rms off a straight line").arg(l.rms / l.slope, 0, 'f', 1);
    }
    lbl_r_->setText(t);
    lbl_r_->setToolTip("R is the Sample rate over the Clock. With two anchors or more, the timeline is "
                       "stretched between them instead: their rate is the least-squares line through them, "
                       "and each anchor's distance from that line (listed with it) is what the stretching "
                       "takes up beyond a constant clock error: the emulator's timing off locally, or an "
                       "anchor in the wrong place.");
}

void TimelineDialog::removeAnchor(int i) {
    if (i < 0 || i >= static_cast<int>(map_.anchors.size())) return;
    map_.anchors.erase(map_.anchors.begin() + i);
    refreshAnchors();
    if (lst_anchors_->count() > 0) lst_anchors_->setCurrentRow(std::min(i, lst_anchors_->count() - 1));
    saveMappingNow();
    rebuild();
}

void TimelineDialog::findNext(int dir) {
    const QString q = le_find_->text().trimmed();
    if (q.isEmpty()) return;
    if (!tl_) {
        lbl_rank_->setText("Load or emulate a timeline to search it.");
        return;
    }
    lbl_rank_->setToolTip({});   // a lag scan's per-lag counts are not about this
    const int from = highlightedRow();
    const int row = findRow(*tl_, q, from, dir);
    if (row < 0) {
        lbl_rank_->setText(QString("No instruction matches \"%1\".").arg(q));
        return;
    }
    const bool wrapped = from >= 0 && (dir > 0 ? row <= from : row >= from);
    lbl_rank_->setText(QString("Found row %1%2. Enter or F3: next; Shift: previous.")
                           .arg(row).arg(wrapped ? " (from the other end)" : ""));
    select(row, true);
}

void TimelineDialog::setAlignStatus(const QString& text) {
    lbl_align_->setText(text);
    lbl_align_->setVisible(!text.isEmpty());
}

void TimelineDialog::refreshAnchors() {
    lst_anchors_->clear();
    // Residuals only mean something from 3 anchors on (2 always lie on their line).
    const AnchorLine line = anchorLine(map_.anchors);
    const bool resid = map_.anchors.size() >= 3 && !std::isnan(line.slope);
    for (size_t i = 0; i < map_.anchors.size(); i++) {
        const auto [c, s] = map_.anchors[i];
        QString what = QString("cycle %1").arg(c);
        if (tl_) {
            const int r = tl_->rowAtCycle(c);
            if (r >= 0) what = QString("%1 (#%2, cycle %3)").arg(tl_->str(tl_->rows[r].mnemonic)).arg(r).arg(c);
        }
        QString text = QString("%1 → sample %2").arg(what).arg(s, 0, 'f', 1);
        if (resid)
            text += QString(", %1%2 cycles off the line").arg(line.residual[i] >= 0 ? "+" : "")
                        .arg(line.residual[i] / line.slope, 0, 'f', 1);
        if (const auto it = fit_ncc_.find({c, s}); it != fit_ncc_.end())
            text += QString(", fit NCC %1").arg(it->second, 0, 'f', 2);
        lst_anchors_->addItem(text);
    }
    showR();
}

void TimelineDialog::rebuild() {
    if (!plot_ || !tl_) return;
    showAxisWarning();   // the axis may have changed (a trim, a cut)
    BuildJob j;
    j.tl = tl_;
    j.map = map_;
    j.off = rawOffset();
    j.lag = sp_lag_->value();
    // A copy: result tabs edit their curve in place on the GUI thread (the
    // t-test tab's trim and cut), which a pool job must never read halfway.
    if (const auto c = plot_->memTrace(plot_->primaryTrace()))
        j.curve = std::make_shared<const std::vector<float>>(*c);
    j.kind = curveKindOf(plot_->axisLabelY());
    j.thr_auto = chk_thr_auto_->isChecked();
    j.heat = cb_colour_->currentIndex() == 1;
    j.first = capture_first_;
    j.last = capture_last_;
    j.rank = rankParams();
    j.cmp_mode = cmp_mode_ == Compare::File ? 1 : cmp_mode_ == Compare::Iterations ? 2 : 0;
    j.cmp_diff = cmp_diff_;
    j.cmp_tl = cmp_tl_;
    j.cmp_name = QFileInfo(cmp_path_).fileName();
    if (iter_diff_of_ && iter_diff_of_ == j.rank.iter) {
        j.iter_diff = iter_diff_;
        j.iter_diff_of = iter_diff_of_;
    }
    const int my = build_gen_->fetch_add(1) + 1;
    // A ranking still running is of the old scores: the build ranks again.
    const int rank_my = rank_gen_->fetch_add(1) + 1;
    building_ = true;
    // Only when it takes a while: a quick rebuild (every lag step) shouldn't flicker the line.
    const auto rows = tl_->rows.size();
    QTimer::singleShot(300, this, [this, my, rows] {
        if (!building_ || build_gen_->load() != my) return;
        lbl_scoring_->setText(QString("Placing %1 instructions and scoring the curve…").arg(rows));
        lbl_scoring_->show();
    });
    QPointer<TimelineDialog> self(this);
    auto gen = build_gen_;
    QThreadPool::globalInstance()->start([self, gen, my, rank_my, j = std::move(j)]() mutable {
        Built b;
        try {
            b = computeBuild(std::move(j), *gen, my);
        } catch (const std::bad_alloc&) {
            QMetaObject::invokeMethod(QCoreApplication::instance(), [self, gen, my] {
                if (!self || gen->load() != my) return;
                self->building_ = false;
                self->lbl_scoring_->setText("Not enough memory to place and score this timeline.");
                self->lbl_scoring_->show();
            }, Qt::QueuedConnection);
            return;
        }
        if (gen->load() != my) return;
        QMetaObject::invokeMethod(QCoreApplication::instance(), [self, gen, my, rank_my, b = std::move(b)]() mutable {
            if (self && gen->load() == my) self->applyBuild(std::move(b), rank_my);
        }, Qt::QueuedConnection);
    });
}

void TimelineDialog::applyBuild(Built b, int rank_my) {
    building_ = false;
    if (!plot_ || b.tl != tl_) return;
    cacheIterations(b.tl, b.rank.p.period_fn, b.rank.p.iter);
    iter_diff_ = b.iter_diff;
    iter_diff_of_ = b.rank.p.iter;
    showCompare();
    kind_ = b.kind;
    null_ = b.null;
    scores_ = b.scores;
    if (std::isfinite(b.auto_thr)) setThreshold(b.auto_thr);
    plot_->setInstructionTrack(b.track);
    refreshSelection();
    if (chk_pred_->isChecked()) updatePredicted(false);
    // Settings that changed while it ran (Rank by, Above, …) need their own ranking.
    if (b.ranked && rank_gen_->load() == rank_my) showRank(b.rank);
    else rank();
    checkWarnings();
}

RankParams TimelineDialog::rankParams() {
    RankParams p;
    p.tl = tl_;
    p.scores = scores_;
    p.period_fn = cb_period_->currentData().toUInt();
    p.iter = cachedIterations();
    p.gated = tl_ && tl_->meta.value("gated").toBool();
    p.by = static_cast<RankBy>(cb_rank_by_->currentIndex());
    p.agg = static_cast<RankAgg>(cb_rank_agg_->currentIndex());
    p.thr = sp_thr_->value();
    p.want_corrected = cb_score_->currentIndex() == 1;
    p.null = null_;
    return p;
}

void TimelineDialog::rank() {
    const int my = rank_gen_->fetch_add(1) + 1;   // a ranking still running is of other settings
    auto clear = [this] {
        // Refilling must not select (and jump to) whatever row becomes current.
        const QSignalBlocker block(tbl_rank_);
        tbl_rank_->setRowCount(0);
    };
    if (!plot_ || !tl_) {
        clear();
        lbl_scoring_->hide();
        return;
    }
    // The build in flight ranks with its new scores when it lands (and sees
    // this newer generation, so it ranks with the settings as they are then).
    if (building_) return;
    if (!scores_ || scores_->score.size() != tl_->rows.size()) {
        clear();
        tbl_rank_->setToolTip("Ranking needs a result curve (a t-test, SNR or POI tab) as the plot.");
        lbl_scoring_->setText(scores_ ? QString("No ranking: the scored curve doesn't match the timeline.")
                                      : QString("No ranking: this tab shows raw traces. Make a t-test, SNR or "
                                                "POI tab the active tab, then press Move strip to active tab."));
        lbl_scoring_->show();
        return;
    }
    QPointer<TimelineDialog> self(this);
    auto gen = rank_gen_;
    QThreadPool::globalInstance()->start([self, gen, my, p = rankParams()]() mutable {
        Ranked r;
        try {
            r = computeRank(std::move(p));
        } catch (const std::bad_alloc&) {
            QMetaObject::invokeMethod(QCoreApplication::instance(), [self, gen, my] {
                if (self && gen->load() == my) self->lbl_rank_->setText("Not enough memory to rank.");
            }, Qt::QueuedConnection);
            return;
        }
        if (gen->load() != my) return;
        QMetaObject::invokeMethod(QCoreApplication::instance(), [self, gen, my, r = std::move(r)] {
            if (self && gen->load() == my) self->showRank(r);
        }, Qt::QueuedConnection);
    });
}

void TimelineDialog::showRank(const Ranked& rk) {
    if (!plot_ || rk.p.tl != tl_ || rk.p.scores != scores_) return;   // a newer build is on its way
    cacheIterations(rk.p.tl, rk.p.period_fn, rk.p.iter);
    // Refilling must not select (and jump to) whatever row becomes current.
    const QSignalBlocker block(tbl_rank_);
    tbl_rank_->setRowCount(0);
    tbl_rank_->setToolTip(rank_tip_);
    const InstrTimeline& tl = *rk.p.tl;
    const std::vector<int>& iter = *rk.p.iter;
    const std::vector<RankGroup>& groups = rk.groups;
    const NullModel& null = rk.p.null;
    const int n_iter = rk.p.n_iter;
    const RankBy by = rk.p.by;
    const RankAgg agg = rk.p.agg;
    const auto thr = static_cast<float>(rk.p.thr);
    // Only up to 8 iterations get a column each.
    const bool iter_cols = n_iter >= 2 && n_iter <= 8;
    const bool per_iter = rk.p.perIteration();
    const bool want_corrected = rk.p.want_corrected;
    const bool corrected = rk.p.corrected();
    // What chance alone reaches, so a max |value| can be read against it: for
    // one cycle, and for the typical group's size here (the median of their looks).
    QString line = QString("Ranking the plot's main curve (%1).").arg(curveKindName(kind_));
    if (null.valid() && !groups.empty()) {
        std::vector<double> looks;
        looks.reserve(groups.size());
        for (const RankGroup& g : groups) looks.push_back(g.looks);
        auto mid = looks.begin() + static_cast<std::ptrdiff_t>(looks.size() / 2);
        std::nth_element(looks.begin(), mid, looks.end());
        line += QString(" By chance alone a typical group here (%1 cycles) reaches about %2, a single "
                        "cycle %3.")
                    .arg(*mid, 0, 'f', 0)
                    .arg(nullMax(null, *mid), 0, 'g', 3)
                    .arg(nullMax(null, 1), 0, 'g', 3);
        if (corrected) line += " Grey rows: not significant (size-corrected p over 0.01).";
    }
    if (want_corrected && !corrected)
        line += " No size correction: the curve's noise level can't be estimated from it (sorted by max |value|).";
    lbl_scoring_->setText(line);
    lbl_scoring_->show();
    // The consistency column: in how many of the iterations it ran in it was
    // over the threshold. Each run has one iteration only: no column.
    const bool cons_col = per_iter && by != RankBy::Execution;
    const bool agg_col = per_iter && agg != RankAgg::Best;
    // Size-corrected, rankGroups puts the median/worst iteration's -log10 p in
    // g.agg (shown in that column): the value column then stays max |value|.
    const bool agg_val = agg_col && !corrected;
    QStringList hdr{by == RankBy::Function ? "function" : by == RankBy::SourceLine ? "source line" : "instruction",
                    by == RankBy::Function ? "best at" : "function",
                    agg_val ? (agg == RankAgg::Median ? "median |value|" : "worst |value|") : "max |value|",
                    "raw sample"};
    if (corrected) hdr << "-log10 p";
    if (cons_col) hdr << "iterations above";
    if (iter_cols)
        for (int k = 0; k < n_iter; k++) hdr << iterationLabel(k);
    const bool dep_col = tl.hasDep();
    if (dep_col) hdr << "key dep";
    hdr << "runs above";
    tbl_rank_->setColumnCount(static_cast<int>(hdr.size()));
    tbl_rank_->setHorizontalHeaderLabels(hdr);
    tbl_rank_->horizontalHeader()->setSectionResizeMode(0, QHeaderView::Stretch);

    const int shown = static_cast<int>(std::min<size_t>(groups.size(), 200));
    tbl_rank_->setRowCount(shown);
    for (int k = 0; k < shown; k++) {
        const RankGroup& g = groups[static_cast<size_t>(k)];
        const auto& r = tl.rows[static_cast<size_t>(g.best_row)];
        const QString instr = tl.str(r.mnemonic) + "  " + tl.str(r.operands);
        const QString fn = tl.str(r.function).isEmpty() ? QString("?") : tl.str(r.function);
        QString where = instr, second = fn;
        if (by == RankBy::Execution) second = fn + (r.call > 0 ? QString(" #%1").arg(r.call) : QString());
        if (by == RankBy::SourceLine && r.line > 0)
            where = QString("%1:%2").arg(QFileInfo(tl.str(r.file)).fileName()).arg(r.line);
        if (by == RankBy::Function) { where = fn; second = instr; }
        auto* c0 = new QTableWidgetItem(where);
        c0->setData(Qt::UserRole, g.best_row);
        c0->setToolTip(QString("best run: %1 at 0x%2, cycle %3%4")
                           .arg(instr).arg(r.pc, 8, 16, QChar('0')).arg(r.cycle)
                           .arg(r.line > 0 ? QString(", %1:%2").arg(tl.str(r.file)).arg(r.line) : QString()));
        tbl_rank_->setItem(k, 0, c0);
        tbl_rank_->setItem(k, 1, new QTableWidgetItem(second));
        auto* score = new QTableWidgetItem(QString::number(agg_val ? g.agg : g.best, 'f', 2));
        if (agg_val) score->setToolTip(QString("best run %1").arg(g.best, 0, 'f', 2));
        tbl_rank_->setItem(k, 2, score);
        tbl_rank_->setItem(k, 3, new QTableWidgetItem(QString::number(g.peak)));
        int col = 4;
        if (corrected) {
            // agg is the corrected score of the median or worst iteration when
            // sorted so; sig that of the best over all its cycles.
            const float v = agg_col ? g.agg : g.sig;
            auto* it = new QTableWidgetItem(QString::number(v, 'f', 1));
            it->setToolTip(QString("How unlikely its max |value| is by chance over the %1 cycles it covers "
                                   "(-log10 of the Sidak-corrected p; 2 = p 0.01).%2")
                               .arg(g.looks, 0, 'f', 0)
                               .arg(agg_col ? QString(" Of its %1 iteration; best over all: %2.")
                                                  .arg(agg == RankAgg::Median ? "median" : "worst")
                                                  .arg(g.sig, 0, 'f', 1)
                                            : QString()));
            tbl_rank_->setItem(k, col++, it);
        }
        if (cons_col) {
            auto* it = new QTableWidgetItem(g.iters_run > 0 ? QString("%1/%2").arg(g.iters_above).arg(g.iters_run)
                                                            : QString("–"));
            if (g.iters_run > 0 && g.iters_above == g.iters_run) {
                QFont f = it->font();
                f.setBold(true);
                it->setFont(f);
            }
            it->setToolTip("Iterations in which its best run is at or over the leak threshold, of those it ran in.");
            tbl_rank_->setItem(k, col++, it);
        }
        if (iter_cols) {
            // Each run has no per-iteration values (it ran in one iteration
            // only): its value goes in its own iteration's column.
            const auto bi = static_cast<size_t>(g.best_row);
            const int run_iter = bi < iter.size() ? iter[bi] : -1;
            for (int i = 0; i < n_iter; i++) {
                const float v = static_cast<size_t>(i) < g.per_iter.size() ? g.per_iter[static_cast<size_t>(i)]
                                : i == run_iter ? g.best : std::numeric_limits<float>::quiet_NaN();
                auto* it = new QTableWidgetItem(std::isnan(v) ? QString("–") : QString::number(v, 'f', 2));
                // A click on the cell shows the run in this iteration.
                if (static_cast<size_t>(i) < g.per_iter_row.size() && g.per_iter_row[static_cast<size_t>(i)] >= 0)
                    it->setData(Qt::UserRole, g.per_iter_row[static_cast<size_t>(i)]);
                if (v >= thr) {
                    it->setForeground(QColor(185, 28, 28));
                    QFont f = it->font();
                    f.setBold(true);
                    it->setFont(f);
                }
                tbl_rank_->setItem(k, col++, it);
            }
        }
        if (dep_col) {
            // What flipping a key bit changed in its rows. A peak with no
            // dependency is a lag or alignment error, or a leak of something
            // other than the flipped bits; a dependent row with no peak is
            // protected (masked) or not seen by the probe.
            const QString d = g.dep_c ? "control" : g.dep_a ? "addr" : g.dep_v ? "value" : g.dep_tested ? "–" : "";
            auto* it = new QTableWidgetItem(d);
            if (g.dep_c || g.dep_a) it->setForeground(QColor(185, 28, 28));
            if (d.isEmpty()) {
                it->setToolTip("Not compared: it ran outside the iterations of the flipped key bits.");
            } else if (d == "–" && g.best >= thr) {
                it->setForeground(QColor(128, 128, 128));
                it->setToolTip("no dep: lag? Its peak is over the threshold, but flipping the key bits changed "
                               "nothing here: the lag or alignment may be off, or it leaks something else.");
            } else if (d != "–") {
                it->setToolTip(tl.depBits(static_cast<uint32_t>(g.best_row)).isEmpty()
                                   ? QString("Some of its runs depend on a key bit (%1).").arg(d)
                                   : "best run " + tl.depBits(static_cast<uint32_t>(g.best_row)));
            }
            tbl_rank_->setItem(k, col++, it);
        }
        tbl_rank_->setItem(k, col, new QTableWidgetItem(QString("%1/%2").arg(g.above).arg(g.runs)));
        // Not significant once corrected for its size: grey, so the eye goes
        // to the rows that are (the red of the iteration cells stays).
        if (corrected && (agg_col ? g.agg : g.sig) < 2)
            for (int c = 0; c <= col; c++)
                if (auto* it = tbl_rank_->item(k, c); it && it->foreground() == QBrush())
                    it->setForeground(QColor(140, 140, 140));
    }
}

void TimelineDialog::setThreshold(double v) {
    if (!std::isfinite(v) || v < 0) return;
    const QSignalBlocker block(sp_thr_);
    const int dec = thresholdDecimals(v);
    sp_thr_->setDecimals(dec);
    sp_thr_->setSingleStep(std::pow(10.0, 1 - dec));
    sp_thr_->setValue(v);
}

void TimelineDialog::scanLagNow() {
    if (!plot_ || !tl_) return;
    const auto live = plot_->memTrace(plot_->primaryTrace());
    if (!live || live->empty() || !scores_) {
        lbl_rank_->setText("Lag scan needs a result curve (a t-test, SNR or POI tab) as the plot.");
        return;
    }
    iterations();
    const std::shared_ptr<const std::vector<int>> iter = iter_;
    const int n_iter = iterationCount(*iter);
    if (n_iter < 2) {
        lbl_rank_->setText("Lag scan compares iterations: pick the function in Iterations of first.");
        return;
    }
    // Scoring and ranking at each of the lags takes seconds on a long
    // timeline: on the pool, with the button off until it is done.
    btn_lag_scan_->setEnabled(false);
    lbl_rank_->setText("Scanning lags…");
    QPointer<TimelineDialog> self(this);
    const std::shared_ptr<const InstrTimeline> tl = tl_;
    const TimelineMap map = map_;
    const double off = rawOffset();
    const auto by = static_cast<RankBy>(cb_rank_by_->currentIndex());
    const auto thr = static_cast<float>(sp_thr_->value());
    // A copy, as in rebuild(): the tab may trim or cut its curve meanwhile.
    const auto data = std::make_shared<const std::vector<float>>(*live);
    const int build_my = build_gen_->load();   // any rebuild since = the curve or lag moved
    auto bgen = build_gen_;
    QThreadPool::globalInstance()->start([self, tl, map, data, off, iter, n_iter, by, thr, build_my, bgen] {
        LagScan scan;
        try {
            scan = scanLag(*tl, map, data->data(), static_cast<int64_t>(data->size()), off, *iter,
                           std::min(n_iter, 1024), by, thr);
        } catch (const std::bad_alloc&) {
            QMetaObject::invokeMethod(QCoreApplication::instance(), [self] {
                if (!self) return;
                self->btn_lag_scan_->setEnabled(true);
                self->lbl_rank_->setText("Not enough memory for the lag scan.");
            }, Qt::QueuedConnection);
            return;
        }
        QMetaObject::invokeMethod(QCoreApplication::instance(), [self, tl, build_my, bgen, scan = std::move(scan)] {
            if (!self) return;
            self->btn_lag_scan_->setEnabled(true);
            if (self->tl_ != tl) {   // another timeline was loaded meanwhile
                self->lbl_rank_->setText("Lag scan dropped: another timeline was loaded while it ran.");
                return;
            }
            if (bgen->load() != build_my) {   // the curve, lag or mapping changed meanwhile
                self->lbl_rank_->setText("Lag scan dropped: the curve or mapping changed while it ran. Scan again.");
                return;
            }
            self->showLagScan(scan);
        }, Qt::QueuedConnection);
    });
}

void TimelineDialog::showLagScan(const LagScan& scan) {
    const bool dep = tl_->hasDep();
    QStringList rows;
    for (const LagScore& l : scan.lags)
        rows << QString("lag %1: %2 consistent%3, %4 hits")
                    .arg(l.lag, 0, 'f', 1)
                    .arg(l.consistent)
                    .arg(dep ? QString(" (%1 key-dependent)").arg(l.dep_consistent) : QString())
                    .arg(l.hits);
    lbl_rank_->setToolTip(rows.join('\n'));
    if (scan.best < 0) {
        lbl_rank_->setText("Lag scan: nothing over the leak threshold repeats in every iteration at any lag; Lag unchanged. "
                             "Lower the leak threshold, or check the alignment.");
        return;
    }
    const LagScore& b = scan.lags[static_cast<size_t>(scan.best)];
    int ties = 0;
    for (const LagScore& l : scan.lags)
        ties += l.dep_consistent == b.dep_consistent && l.consistent == b.consistent && l.hits == b.hits;
    QString text = QString("Lag scan: %1 cycles, with %2 code locations over the threshold in every iteration%3.")
                       .arg(b.lag, 0, 'f', 1)
                       .arg(b.consistent)
                       .arg(dep ? QString(", %1 of them key-dependent").arg(b.dep_consistent) : QString());
    if (ties > 1)
        text += QString(" %1 lags score the same (the smallest is kept): in straight-line code a wrong lag "
                        "moves a peak to the same neighbour every time.%2")
                    .arg(ties)
                    .arg(dep ? QString() : QString(" Emulate with key-bit dependency to tell them apart."));
    lbl_rank_->setText(text + " Hover for each lag.");
    sp_lag_->setValue(b.lag);   // rebuilds and ranks again
}

const std::vector<int>& TimelineDialog::iterations() {
    if (!cachedIterations()) {
        const uint32_t fn = cb_period_->currentData().toUInt();
        cacheIterations(tl_, fn, std::make_shared<const std::vector<int>>(
                                     tl_ ? iterationOfRows(*tl_, fn, tl_->meta.value("gated").toBool())
                                         : std::vector<int>{}));
    }
    return *iter_;
}

std::shared_ptr<const std::vector<int>> TimelineDialog::cachedIterations() const {
    const bool valid = iter_ && iter_tl_.lock() == tl_ && iter_fn_ == cb_period_->currentData().toUInt();
    return valid ? iter_ : nullptr;
}

void TimelineDialog::cacheIterations(const std::shared_ptr<const InstrTimeline>& tl, uint32_t fn,
                                     std::shared_ptr<const std::vector<int>> iter) {
    if (!iter || tl != tl_) return;
    iter_ = std::move(iter);
    iter_tl_ = tl;
    iter_fn_ = fn;
}

int TimelineDialog::highlightedRow() const {
    if (!tl_ || !plot_ || !plot_->hasHighlight()) return sel_;
    // Bands sit on the curve, Lag after the instruction they belong to (select(), POI points).
    const double off = rawOffset() - valueLag();
    const bool ours = sel_ >= 0 &&
        std::fabs(map_.sampleOf(static_cast<double>(tl_->rows[static_cast<size_t>(sel_)].cycle)) - off -
                  plot_->highlightStart()) < 0.5;
    if (ours) return sel_;
    // Half a sample in, so a band starting exactly on an instruction isn't read as the one before.
    const int at = tl_->rowAtCycle(map_.cycleOf(plot_->highlightStart() + 0.5 + off));
    return at >= 0 ? at : sel_;
}

void TimelineDialog::stepSibling(int delta) {
    if (!tl_ || !plot_) return;
    const int from = highlightedRow();
    if (from < 0) return;
    const std::vector<int>& iter = iterations();
    const auto at = static_cast<size_t>(from);
    if (at >= iter.size() || iter[at] < 0) {
        lbl_rank_->setText(cb_period_->currentData().toUInt() == 0
                                 ? QString("Pick the function in Iterations of to step between iterations.")
                                 : QString("This instruction runs outside the iterations."));
        return;
    }
    // Each run has no key of its own: step by the pc then.
    const auto by = static_cast<RankBy>(cb_rank_by_->currentIndex());
    const int row = siblingRow(*tl_, iter, from, delta, by);
    const int to = iter[at] + delta, n_iter = *std::max_element(iter.begin(), iter.end()) + 1;
    if (row < 0 && (to < 0 || to >= n_iter)) {
        lbl_rank_->setText(QString("There is no iteration %1 this one.").arg(delta < 0 ? "before" : "after"));
        return;
    }
    // siblingRow steps Execution by the pc too, so it needs addresses as well.
    if (row < 0 && (by == RankBy::Pc || by == RankBy::Execution) && !timelineHasPc(*tl_)) {
        lbl_rank_->setText("Stepping to the same code needs addresses: this timeline has none (emulate again).");
        return;
    }
    if (row < 0) {
        lbl_rank_->setText("No such instruction in " + iterationLabel(to) + ".");
        return;
    }
    select(row, true);
}

void TimelineDialog::zoomToRun(int row) {
    if (!plot_ || !tl_) return;
    int end = row;
    while (end < static_cast<int>(tl_->rows.size()) && tl_->rows[end].function == tl_->rows[row].function &&
           tl_->rows[end].call == tl_->rows[row].call)
        end++;
    const double off = rawOffset();
    const auto& last = tl_->rows[end - 1];
    const double s0 = map_.sampleOf(static_cast<double>(tl_->rows[row].cycle)) - off;
    const double s1 = map_.sampleOf(static_cast<double>(last.cycle + last.cycles)) - off;
    const double pad = (s1 - s0) * 0.05;
    plot_->jumpToRange(static_cast<int64_t>(std::floor(s0 - pad)), static_cast<int64_t>(std::ceil(s1 + pad)));
}

void TimelineDialog::select(int row, bool centre) {
    if (!tl_ || row < 0 || row >= static_cast<int>(tl_->rows.size())) return;
    sel_ = row;
    const auto& r = tl_->rows[row];
    const double s0 = map_.sampleOf(static_cast<double>(r.cycle));
    const double s1 = map_.sampleOf(static_cast<double>(r.cycle + r.cycles));
    sp_pin_->setValue(s0);
    last_pin_ = sp_pin_->value();   // as the box rounds it
    if (plot_) {
        // The band goes on the curve: the instruction's values show value_lag
        // after it, where the ranking took them from (the strip outlines the
        // instruction itself). The view check and the centring follow the band.
        const double off = rawOffset() - valueLag();
        plot_->setHighlightBand(s0 - off, s1 - off);
        last_band0_ = s0 - off;
        last_band1_ = s1 - off;
        if (centre) {
            // Keep the zoom when the instruction is visible and readable (at most ~200 cycles
            // across); else centre on it, keeping the span if it is readable, else ~40 cycles.
            const double R = map_.samples_per_cycle;
            const double v0 = static_cast<double>(plot_->viewStart()), v1 = static_cast<double>(plot_->viewEnd());
            const bool readable = v1 - v0 <= 200 * R;
            if (!(readable && s0 - off >= v0 && s1 - off <= v1)) {
                const double half = readable ? std::max((v1 - v0) / 2, 20 * R) : 20 * R;
                const double mid = (s0 + s1) / 2 - off;
                plot_->jumpToRange(static_cast<int64_t>(std::floor(mid - half)), static_cast<int64_t>(std::ceil(mid + half)));
            }
        }
    }
    showSelection(row, s0, s1);
}

// The selected instruction moved along with the mapping or the plot (a rebuild):
// its label follows, and the pin box and the band too unless they have been
// changed since (a sample typed in, a POI point's band).
void TimelineDialog::refreshSelection() {
    if (!tl_ || sel_ < 0 || sel_ >= static_cast<int>(tl_->rows.size())) return;
    const auto& r = tl_->rows[static_cast<size_t>(sel_)];
    const double s0 = map_.sampleOf(static_cast<double>(r.cycle));
    const double s1 = map_.sampleOf(static_cast<double>(r.cycle + r.cycles));
    if (std::fabs(sp_pin_->value() - last_pin_) < 0.05) {
        sp_pin_->setValue(s0);
        last_pin_ = sp_pin_->value();   // as the box rounds it
    }
    if (plot_ && plot_->hasHighlight() && std::fabs(plot_->highlightStart() - last_band0_) < 0.5 &&
        std::fabs(plot_->highlightEnd() - last_band1_) < 0.5) {
        const double off = rawOffset() - valueLag();
        plot_->setHighlightBand(s0 - off, s1 - off);
        last_band0_ = s0 - off;
        last_band1_ = s1 - off;
    }
    showSelection(sel_, s0, s1);
}

void TimelineDialog::showSelection(int row, double s0, double s1) {
    const auto& r = tl_->rows[static_cast<size_t>(row)];
    const QString fn = tl_->str(r.function).isEmpty() ? QString("?") : tl_->str(r.function).toHtmlEscaped();
    QString text = QString("<b>%1</b> %2 &nbsp; <span style='color:gray'>0x%3</span><br>"
                           "#%4 · %5 (call %6) · cycles %7–%8 · samples %9–%10")
                       .arg(tl_->str(r.mnemonic).toHtmlEscaped(), tl_->str(r.operands).toHtmlEscaped())
                       .arg(r.pc, 8, 16, QChar('0')).arg(row).arg(fn).arg(r.call)
                       .arg(r.cycle).arg(r.cycle + r.cycles)
                       .arg(static_cast<qint64>(s0)).arg(static_cast<qint64>(s1));
    if (r.line > 0) text += QString("<br>%1:%2").arg(tl_->str(r.file).toHtmlEscaped()).arg(r.line);
    if (r.inlined) text += QString("<br>inlined from %1").arg(tl_->str(r.inlined).toHtmlEscaped());
    if (tl_->hasDep()) {
        const QString d = tl_->depBits(static_cast<uint32_t>(row));
        text += "<br>" + (!d.isEmpty() ? d.toHtmlEscaped()
                          : tl_->depTested(static_cast<size_t>(row))
                              ? QString("<span style='color:gray'>no key-bit dependency</span>")
                              : QString("<span style='color:gray'>key-bit dependency not compared here</span>"));
    }
    for (const QString& v : rowValueLines(*tl_, static_cast<size_t>(row))) text += "<br>" + v.toHtmlEscaped();
    // Neighbours: a value is often seen at a later store or reload rather than where it is computed.
    text += "<br><span style='color:gray'>";
    for (int k = std::max(0, row - 2); k <= std::min(static_cast<int>(tl_->rows.size()) - 1, row + 3); k++) {
        const QString m = tl_->str(tl_->rows[k].mnemonic).toHtmlEscaped();
        text += (k == row ? "<b>" + m + "</b>" : m) + "&nbsp; ";
    }
    text += "</span>";
    lbl_sel_->setText(text);
}

QString TimelineDialog::predictedSignature() const {
    if (!plot_ || !tl_) return {};
    QString sig = QString("%1|%2|%3|%4|%5|%6|%7|%8")
                      .arg(reinterpret_cast<quintptr>(tl_.get()))
                      .arg(reinterpret_cast<quintptr>(plot_->memTrace(plot_->primaryTrace()).get()))
                      .arg(map_.samples_per_cycle, 0, 'g', 17).arg(map_.origin, 0, 'g', 17)
                      .arg(sp_lag_->value(), 0, 'g', 17).arg(rawOffset(), 0, 'g', 17)
                      .arg(cb_pred_->currentIndex()).arg(reinterpret_cast<quintptr>(plot_.data()));
    for (const auto& [c, smp] : map_.anchors) sig += QString("|%1:%2").arg(c, 0, 'g', 17).arg(smp, 0, 'g', 17);
    return sig;
}

void TimelineDialog::removePredicted() {
    // Only while it is still the plot's last curve: one added after it would
    // go with it (removeTracesFrom drops the tail), so then it stays.
    if (pred_plot_ && pred_data_) {
        const int last = pred_plot_->traceCount() - 1;
        if (last > 0 && pred_plot_->memTrace(last) == pred_data_) {
            pred_changing_ = true;
            pred_plot_->removeTracesFrom(last);
            pred_changing_ = false;
        }
    }
    pred_data_.reset();
    pred_plot_.clear();
    pred_sig_.clear();
}

void TimelineDialog::updatePredicted(bool force) {
    if (!plot_ || !tl_ || !tl_->hasValues()) return;
    const QString sig = predictedSignature();
    // A curve of its own still on the plot, computed for the same inputs: nothing to do.
    if (!force && sig == pred_sig_ && pred_plot_ == plot_ && pred_data_ && plot_->traceCount() > 1 &&
        plot_->memTrace(plot_->traceCount() - 1) == pred_data_)
        return;
    removePredicted();
    const auto curve = plot_->memTrace(plot_->primaryTrace());
    if (!curve || curve->empty()) {
        lbl_pred_->setText("This tab's curve isn't in memory (raw traces): open a mean trace or a result "
                           "tab to compare with.");
        return;
    }
    const bool distance = cb_pred_->currentIndex() == 1;
    const auto n = static_cast<int64_t>(curve->size());
    std::vector<float> pred = predictedLeakage(*tl_, map_, n, rawOffset(), sp_lag_->value(), distance);
    const PredictedFit fit = fitPredicted(pred, curve->data(), n);
    if (fit.samples < 2) {
        lbl_pred_->setText("The timeline doesn't reach this curve's samples: check the mapping.");
        return;
    }
    // Drawn on the curve's scale; a flat prediction (scale 0) sits at its mean.
    for (float& v : pred)
        if (std::isfinite(v)) v = static_cast<float>(fit.offset + fit.scale * v);
    const QString what = distance ? "HD" : "HW";
    pred_data_ = std::make_shared<std::vector<float>>(std::move(pred));
    pred_plot_ = plot_;
    pred_sig_ = sig;
    pred_changing_ = true;
    plot_->addTrace(pred_data_, QColor(0x0e, 0xa5, 0xe9), "Predicted " + what, true);
    pred_changing_ = false;
    lbl_pred_->setText(std::isfinite(fit.r)
                           ? QString("r = %1 over %2 samples (%3 × %4 %5 %6)")
                                 .arg(fit.r, 0, 'f', 3).arg(fit.samples).arg(what)
                                 .arg(fit.scale, 0, 'g', 3).arg(fit.offset < 0 ? "−" : "+")
                                 .arg(std::fabs(fit.offset), 0, 'g', 3)
                           : QString("No correlation: the %1 or the curve is constant there.").arg(what));
}

void TimelineDialog::saveSettings() const {
    QSettings st = appSettings();
    st.setValue(settingsKey("capture"), le_capture_->text());
    st.setValue(settingsKey("elf"), le_elf_->text());
    st.setValue(settingsKey("function"), cb_func_->currentText());
    st.setValue(settingsKey("args"), le_args_->text());
    st.setValue(settingsKey("target"), cb_target_->currentText());
    st.setValue(settingsKey("window"), cb_window_->currentText());
    st.setValue(settingsKey("scasim_dir"), le_scasim_->text());
    st.setValue(settingsKey("python"), le_python_->text());
    st.setValue(settingsKey("clock_mhz"), sp_clock_->value());
    st.setValue(settingsKey("rate_msps"), sp_rate_->value());
    st.setValue(settingsKey("origin"), sp_origin_->value());
    st.setValue(settingsKey("latency_cycles"), sp_latency_->value());
    st.setValue(settingsKey("lead_cycles"), lead_);
    st.setValue(settingsKey("rank_by"), cb_rank_by_->currentIndex());
    st.setValue(settingsKey("rank_agg"), cb_rank_agg_->currentIndex());
    st.setValue(settingsKey("colour"), cb_colour_->currentIndex());
    st.setValue(settingsKey("lag"), sp_lag_->value());
    st.setValue(settingsKey("thr"), sp_thr_->value());
    st.setValue(settingsKey("thr_auto"), chk_thr_auto_->isChecked());
    st.setValue(settingsKey("score"), cb_score_->currentIndex());
    st.setValue(settingsKey("record_values"), chk_values_->isChecked());
    if (cb_emulator_ && cb_emulator_->isEnabled()) st.setValue(settingsKey("emulator"), cb_emulator_->currentText());
    st.setValue(settingsKey("predicted"), cb_pred_->currentIndex());
}

QPointer<TimelineDialog> g_dialog;

void runTimeline(Workspace& ws) {
    if (g_dialog) {
        g_dialog->attach(ws.activePlot());
        g_dialog->followCapture();
        g_dialog->raise();
        g_dialog->activateWindow();
        return;
    }
    g_dialog = new TimelineDialog(ws, ws.activePlot());
    g_dialog->show();
}

const RegisterAnalysis reg([] {
    AnalysisInfo a;
    a.id        = "instruction_timeline";
    a.menu_text = "&Instruction Timeline…";
    a.tooltip   = "Which firmware instruction ran at each sample: a strip under the plot, from "
                  "the ELF emulated by sca-sim-trace, with the instructions under the largest "
                  "values of a result curve.";
    a.order     = 160;
    a.run       = runTimeline;
    return a;
}());

}  // namespace
