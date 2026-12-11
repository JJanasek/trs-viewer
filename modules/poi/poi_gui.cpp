// Analyze › Points of Interest: SNR / SOST / SOSD / t / correlation / F per
// label variable, from the same statistics as `trs-cli ta poi`, with the
// points chosen live (k, minimum distance) and, when the instruction strip is
// on the result's plot, the instruction under each point. Opens and saves the
// CLI's poi.npz and stats.npz.

#include "poi_result.h"
#include "model_weights.h"

#include "align.h"
#include "analysis_registry.h"
#include "draw_on_plot.h"
#include "figure_dialog.h"
#include "file_format.h"
#include "gui_common.h"
#include "movable_dialog.h"
#include "plot_widget.h"
#include "theme.h"

#include <QComboBox>
#include <QCoreApplication>
#include <QDialog>
#include <QDialogButtonBox>
#include <QFileInfo>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPointer>
#include <QPushButton>
#include <QRegularExpression>
#include <QSpinBox>
#include <QStandardItemModel>
#include <QTableWidget>
#include <QThreadPool>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>

namespace {

constexpr int64_t kMemBudget = int64_t(512) << 20;   // blocks of traces read at once
constexpr int kMaxRows = 500;                         // points listed
constexpr int kMaxBands = 40;                         // points marked on the plot

// The instruction and the call under plot sample x, from the strip's labels.
std::pair<QString, QString> instructionAt(const PlotWidget* plot, double x) {
    const auto& t = plot ? plot->instructionTrack() : nullptr;
    if (!t || !t->label) return {};
    const auto* i = plot->instructionSpanAt(x);
    const auto* f = plot->instructionSpanAt(x, true);
    return {i ? t->label(*i, false) : QString(), f ? t->label(*f, true) : QString()};
}

// What one scoring gives: the curve shown and the points, best first.
struct Scored {
    using Point = PoiPoint;
    std::shared_ptr<std::vector<float>> curve;
    std::vector<Point> points;
    QStringList failed;
};

Scored scoreAll(const PoiResult& r, ta::PoiMethod m, int sel, int k, int dist, int minc,
                const std::atomic<int>& gen, int my_gen) {
    Scored out;
    out.curve = std::make_shared<std::vector<float>>(static_cast<size_t>(r.L), 0.0f);
    std::vector<float> s;
    for (size_t v = 0; v < r.vars.size(); v++) {
        if (gen.load() != my_gen) return out;   // superseded: stop early
        if (sel >= 0 && static_cast<size_t>(sel) != v) continue;
        std::string err;
        if (!r.score(v, m, minc, s, err)) {
            out.failed << QString::fromStdString(r.vars[v].name + ": " + err);
            continue;
        }
        auto& c = *out.curve;
        for (size_t i = 0; i < s.size(); i++)
            if (std::isfinite(s[i]) && s[i] > c[i]) c[i] = s[i];
        for (int32_t at : ta::topK(s, k, dist)) out.points.push_back({v, at, s[static_cast<size_t>(at)]});
    }
    std::stable_sort(out.points.begin(), out.points.end(),
                     [](const Scored::Point& a, const Scored::Point& b) { return a.score > b.score; });
    return out;
}

class PoiPanel : public QDialog {
public:
    PoiPanel(Workspace& ws, std::shared_ptr<PoiResult> r, PlotWidget* plot, const QString& title);
    ~PoiPanel() override;

private:
    Workspace& ws_;
    std::shared_ptr<PoiResult> r_;
    QPointer<PlotWidget> plot_;
    std::vector<ta::PoiMethod> methods_;
    std::vector<Scored::Point> points_;
    std::shared_ptr<const InstructionTrack> seen_track_;
    // Bumped by every recompute: a scoring still running for an older one is dropped.
    std::shared_ptr<std::atomic<int>> gen_ = std::make_shared<std::atomic<int>>(0);

    QComboBox *cb_method_, *cb_var_, *cb_group_;
    QSpinBox *sp_k_, *sp_dist_, *sp_min_;
    QLabel* lbl_info_;
    QTableWidget* tbl_;
    QTimer* timer_;
    DialogMemory mem_{"poi_panel"};

    void recompute();
    void showScored(Scored s, ta::PoiMethod m, int sel);
    void fillTable();
    // The "code locations" list (the strip has sites); returns the raw sample's column.
    int fillSites();
    void savePoints();
    void saveStats();
    int64_t rawOf(int32_t at) const { return r_->keeps_positions ? r_->first_sample + at : at; }
    // Whether the plot's samples are raw samples, so the strip's instructions apply.
    bool positionsMatch() const { return plot_ && r_->keeps_positions && plot_->axisPositionsKnown(); }
};

PoiPanel::PoiPanel(Workspace& ws, std::shared_ptr<PoiResult> r, PlotWidget* plot, const QString& title)
    : QDialog(ws.window()), ws_(ws), r_(std::move(r)), plot_(plot), methods_(r_->methods()) {
    setWindowTitle("Points — " + title);
    setAttribute(Qt::WA_DeleteOnClose);
    auto* top = new QVBoxLayout(this);
    auto* fl = new QFormLayout;
    top->addLayout(fl);

    cb_method_ = new QComboBox;
    for (ta::PoiMethod m : methods_) cb_method_->addItem(QString(ta::poiMethodName(m)).toUpper());
    cb_method_->setToolTip("SNR: Var(class means) / mean class variance. SOST: sum of squared pairwise "
                           "t-values. SOSD: sum of squared differences of class means. T: Welch t "
                           "(two classes). CORR: |correlation| with the class value. F: ANOVA F.");
    cb_var_ = new QComboBox;
    cb_var_->addItem(QString("All %1 variables (best of them)").arg(r_->vars.size()));
    for (const auto& v : r_->vars) cb_var_->addItem(QString::fromStdString(v.name));
    auto* row1 = new QHBoxLayout;
    row1->addWidget(cb_method_);
    row1->addWidget(cb_var_, 1);
    fl->addRow("Score:", row1);

    sp_k_ = new QSpinBox;
    sp_k_->setRange(1, 1000);
    sp_k_->setValue(10);
    sp_k_->setToolTip("Points per variable: the highest scores, at least the minimum distance apart.");
    sp_dist_ = new QSpinBox;
    sp_dist_->setRange(1, 1 << 30);
    sp_dist_->setValue(5);
    sp_dist_->setToolTip("Samples between two chosen points of one variable (neighbours of a peak "
                         "carry the same leak).");
    sp_min_ = new QSpinBox;
    sp_min_->setRange(1, 1 << 30);
    sp_min_->setValue(5);
    sp_min_->setToolTip("Classes with fewer traces are left out of the score.");
    mem_.bind(sp_k_, "k");
    mem_.bind(sp_dist_, "min_dist");
    mem_.bind(sp_min_, "min_count");
    cb_group_ = new QComboBox;
    cb_group_->addItems({"points", "instructions", "code locations"});
    mem_.bind(cb_group_, "group");
    mem_.restore();
    auto* row2 = new QHBoxLayout;
    row2->addWidget(new QLabel("k"));
    row2->addWidget(sp_k_);
    row2->addWidget(new QLabel("min. distance"));
    row2->addWidget(sp_dist_);
    row2->addWidget(new QLabel("min. traces per class"));
    row2->addWidget(sp_min_);
    row2->addWidget(new QLabel("list"));
    row2->addWidget(cb_group_);
    row2->addStretch(1);
    fl->addRow("Points:", row2);

    lbl_info_ = new QLabel;
    lbl_info_->setWordWrap(true);
    lbl_info_->setTextFormat(Qt::RichText);
    top->addWidget(lbl_info_);

    tbl_ = new QTableWidget(0, 0);
    tbl_->verticalHeader()->setVisible(false);
    tbl_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    tbl_->setSelectionBehavior(QAbstractItemView::SelectRows);
    tbl_->setToolTip("Click a point to go to it, and to its instruction in the Instruction Timeline when "
                     "that is open. The instruction columns need the instruction strip on this plot "
                     "(Analyze › Instruction Timeline, Show on active plot).");
    top->addWidget(tbl_, 1);

    auto* bb = new QDialogButtonBox;
    auto* btn_save = bb->addButton("Save points (poi.npz)…", QDialogButtonBox::ActionRole);
    btn_save->setToolTip("The shown method's scores and points of every variable, as `trs-cli ta poi --out` "
                         "writes them.");
    auto* btn_stats = bb->addButton("Save statistics…", QDialogButtonBox::ActionRole);
    btn_stats->setToolTip("The class statistics, as `trs-cli ta poi --stats-out` writes them: reopen "
                          "here, or merge more traces with --stats-in (when the tab had no pipeline).");
    btn_stats->setEnabled(r_->have_stats);
    addTableExportButtons(bb, tbl_, this, "poi");
    bb->addButton(QDialogButtonBox::Close);
    top->addWidget(bb);

    timer_ = new QTimer(this);
    timer_->setSingleShot(true);
    timer_->setInterval(150);
    connect(timer_, &QTimer::timeout, this, [this] { recompute(); });
    auto later = [this] { timer_->start(); };
    connect(cb_method_, qOverload<int>(&QComboBox::currentIndexChanged), this, later);
    connect(cb_var_, qOverload<int>(&QComboBox::currentIndexChanged), this, later);
    for (QSpinBox* s : {sp_k_, sp_dist_, sp_min_}) connect(s, qOverload<int>(&QSpinBox::valueChanged), this, later);
    connect(cb_group_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] { fillTable(); });

    // The strip can be put on the plot after this opens: look for it now and then.
    auto* poll = new QTimer(this);
    poll->setInterval(800);
    connect(poll, &QTimer::timeout, this, [this] {
        const auto t = plot_ ? plot_->instructionTrack() : nullptr;
        if (t != seen_track_) fillTable();
    });
    poll->start();

    connect(tbl_, &QTableWidget::cellClicked, this, [this](int row, int col) {
        // A cell with a point of its own (an iteration's, in code locations)
        // goes there; any other goes to the row's (best) point, in column 0.
        const QTableWidgetItem* it = tbl_->item(row, col);
        if (!it || !it->data(Qt::UserRole).isValid()) it = tbl_->item(row, 0);
        if (!plot_ || !it) return;
        const int64_t at = it->data(Qt::UserRole).toLongLong();   // in plot samples
        const int64_t v0 = plot_->viewStart(), v1 = plot_->viewEnd();
        if (!(at > v0 && at < v1 && v1 - v0 <= 20000)) {
            const int64_t half = std::clamp<int64_t>((v1 - v0) / 2, 50, 2000);
            plot_->jumpToRange(std::max<int64_t>(0, at - half), at + half);
        }
        plot_->setHighlightBand(static_cast<double>(at), static_cast<double>(at + 1));
        // An open Instruction Timeline takes this as a click on the strip: it
        // selects the instruction (details, neighbours, Pin) and highlights
        // it instead, a range that holds the point.
        if (positionsMatch()) plot_->selectInstructionAt(static_cast<double>(at) + 0.5);
    });
    connect(btn_save, &QPushButton::clicked, this, [this] { savePoints(); });
    connect(btn_stats, &QPushButton::clicked, this, [this] { saveStats(); });
    connect(bb, &QDialogButtonBox::rejected, this, &QDialog::close);
    if (plot_) connect(plot_, &QObject::destroyed, this, &QDialog::close);

    resize(660, 560);
    timer_->start();   // the first scoring once the panel is up
}

PoiPanel::~PoiPanel() {
    gen_->fetch_add(1);   // a scoring still running stops at its next variable
    mem_.save();
}

void PoiPanel::recompute() {
    if (!plot_ || methods_.empty()) return;
    const ta::PoiMethod m = methods_[static_cast<size_t>(std::max(0, cb_method_->currentIndex()))];
    const int sel = cb_var_->currentIndex() - 1;   // -1: all
    const int k = sp_k_->value(), dist = sp_dist_->value(), minc = sp_min_->value();
    const int my = gen_->fetch_add(1) + 1;
    lbl_info_->setText(QString("Scoring %1…").arg(sel < 0 ? QString("%1 variables").arg(r_->vars.size())
                                                         : cb_var_->currentText()));
    // Off the GUI thread: all variables of a long trace take seconds. r_ is
    // only read, and kept alive by the copy of the pointer.
    QPointer<PoiPanel> self(this);
    auto r = r_;
    auto gen = gen_;
    QThreadPool::globalInstance()->start([self, r, gen, m, sel, k, dist, minc, my] {
        Scored s = scoreAll(*r, m, sel, k, dist, minc, *gen, my);
        if (gen->load() != my) return;
        QMetaObject::invokeMethod(QCoreApplication::instance(), [self, gen, my, s = std::move(s), m, sel]() mutable {
            if (self && gen->load() == my) self->showScored(std::move(s), m, sel);
        }, Qt::QueuedConnection);
    });
}

void PoiPanel::showScored(Scored s, ta::PoiMethod m, int sel) {
    if (!plot_) return;
    points_ = std::move(s.points);
    plot_->replaceMemTrace(0, s.curve);
    plot_->setAxisLabels("Sample Index", QString(ta::poiMethodName(m)).toUpper());

    std::vector<PlotWidget::PatternBand> bands;
    for (size_t i = 0; i < points_.size() && i < static_cast<size_t>(kMaxBands); i++)
        bands.push_back({points_[i].at, points_[i].at + 1,
                         sel >= 0 ? QString("#%1").arg(i + 1) : QString::fromStdString(r_->vars[points_[i].var].name),
                         themeTraceColor(3), true});
    plot_->setPatternBands(bands);
    plot_->update();

    QString info = QString("%1 traces, %2 samples").arg(r_->traces).arg(r_->L);
    if (r_->keeps_positions && r_->first_sample) info += QString(" from raw sample %1").arg(r_->first_sample);
    QStringList left;
    if (r_->dropped_require) left << QString("%1 by “Only where”").arg(r_->dropped_require);
    if (r_->dropped_shift) left << QString("%1 outside the alignment").arg(r_->dropped_shift);
    if (r_->drops.total()) left << QString::fromStdString(r_->drops.describe());
    if (!left.isEmpty()) info += "; left out: " + left.join(", ").toHtmlEscaped();
    if (!r_->have_stats) info += "<br>Scores from the file only (its methods).";
    if (!s.failed.isEmpty())
        info += QString("<br><span style='color:#c66'>%1 variable(s) not scored, e.g. %2</span>")
                    .arg(s.failed.size()).arg(s.failed.first().toHtmlEscaped());
    lbl_info_->setText(info);
    fillTable();
}

void PoiPanel::fillTable() {
    seen_track_ = plot_ ? plot_->instructionTrack() : nullptr;
    const bool instr = positionsMatch() && seen_track_;
    // Code locations also need each instruction's site from the strip (a
    // strip of another size than its instructions counts as none).
    const bool sites = instr && instructionTrackHasSites(*seen_track_);
    cb_group_->setEnabled(instr);
    if (auto* m = qobject_cast<QStandardItemModel*>(cb_group_->model()))
        if (QStandardItem* item = m->item(2)) item->setEnabled(sites);
    cb_group_->setToolTip(instr ? "points: every chosen point on its own.\n"
                                  "instructions: one row per executed instruction of the strip, with the points "
                                  "in it (neighbouring samples, the bits of a byte).\n"
                                  "code locations: one row per address (or source line, when the Instruction "
                                  "Timeline ranks by line) across all iterations, with a column per iteration and "
                                  "whether each bit variable leaks in the iteration working on that bit."
                                : "Listing by instruction or code location needs the instruction strip on this "
                                  "plot, with the trace's raw samples (no resampling pipeline).");
    const bool by_site = sites && cb_group_->currentIndex() == 2;
    const bool by_instr = instr && cb_group_->currentIndex() == 1;
    tbl_->clearContents();
    auto number = [](auto v) {
        auto* it = new QTableWidgetItem;
        it->setData(Qt::DisplayRole, v);
        return it;
    };
    // Column 0 keeps the plot sample of the row's point, for the click.
    auto first = [](const QString& text, int32_t at) {
        auto* it = new QTableWidgetItem(text);
        it->setData(Qt::UserRole, static_cast<qlonglong>(at));
        return it;
    };
    auto var = [this](size_t v) { return QString::fromStdString(r_->vars[v].name); };

    int raw_col = by_instr ? 6 : 1;
    if (by_site) {
        raw_col = fillSites();
    } else if (by_instr) {
        // With a timeline that says which instructions depend on a key bit
        // (the strip's dep), a column for it: a strong point on an instruction
        // with no dependency is suspect (lag, alignment), as in the ranking.
        const bool dep = seen_track_->dep.size() == seen_track_->instructions.size() && !seen_track_->dep.empty();
        QStringList hdr{"instruction", "function", "best score", "best variable", "points", "variables",
                        "raw sample"};
        if (dep) hdr << "key dep";
        tbl_->setColumnCount(static_cast<int>(hdr.size()));
        tbl_->setHorizontalHeaderLabels(hdr);
        std::vector<std::pair<double, double>> spans;
        spans.reserve(seen_track_->instructions.size());
        // Where each instruction's values show: its span, value_lag later (as instructionSpanAt).
        const double lag = seen_track_->value_lag;
        for (const auto& sp : seen_track_->instructions) spans.emplace_back(sp.start + lag, sp.end + lag);
        const auto groups = groupPointsBySpan(points_, spans);
        const int n = static_cast<int>(std::min<size_t>(groups.size(), kMaxRows));
        tbl_->setRowCount(n);
        for (int i = 0; i < n; i++) {
            const PointGroup& g = groups[static_cast<size_t>(i)];
            const auto& p = points_[g.best];
            const auto [ins, fn] = instructionAt(plot_, p.at + 0.5);
            QStringList names;
            for (size_t k = 0; k < g.vars.size() && k < 4; k++) names << var(g.vars[k]);
            if (g.vars.size() > 4) names << "…";
            tbl_->setItem(i, 0, first(g.span < 0 ? QString("(no instruction)") : ins, p.at));
            tbl_->setItem(i, 1, new QTableWidgetItem(fn));
            tbl_->setItem(i, 2, number(static_cast<double>(p.score)));
            tbl_->setItem(i, 3, new QTableWidgetItem(var(p.var)));
            tbl_->setItem(i, 4, number(g.count));
            tbl_->setItem(i, 5, new QTableWidgetItem(names.join(", ")));
            tbl_->setItem(i, 6, number(static_cast<qlonglong>(rawOf(p.at))));
            if (dep) {
                static const char* kDep[] = {"–", "value", "addr", "control"};
                // Empty when never compared (outside the flipped bits'
                // iterations), as in the timeline ranking; – only when it was
                // compared and nothing changed.
                const size_t s = static_cast<size_t>(g.span);
                const bool tested = g.span >= 0 && (seen_track_->dep_tested.size() != seen_track_->dep.size() ||
                                                    seen_track_->dep_tested[s]);
                const uint8_t d = g.span >= 0 ? seen_track_->dep[s] : 0;
                tbl_->setItem(i, 7, new QTableWidgetItem(!tested ? QString() : QString(kDep[std::min<int>(d, 3)])));
            }
        }
    } else {
        tbl_->setColumnCount(6);
        tbl_->setHorizontalHeaderLabels({"variable", "raw sample", "score", "rank", "instruction", "function"});
        const int n = static_cast<int>(std::min<size_t>(points_.size(), kMaxRows));
        tbl_->setRowCount(n);
        std::vector<int> rank_in_var(r_->vars.size(), 0);
        for (int i = 0; i < n; i++) {
            const auto& p = points_[static_cast<size_t>(i)];
            const auto [ins, fn] = instr ? instructionAt(plot_, p.at + 0.5) : std::pair<QString, QString>();
            tbl_->setItem(i, 0, first(var(p.var), p.at));
            tbl_->setItem(i, 1, number(static_cast<qlonglong>(rawOf(p.at))));
            tbl_->setItem(i, 2, number(static_cast<double>(p.score)));
            tbl_->setItem(i, 3, number(++rank_in_var[p.var]));
            tbl_->setItem(i, 4, new QTableWidgetItem(ins));
            tbl_->setItem(i, 5, new QTableWidgetItem(fn));
        }
    }
    if (by_instr && tbl_->columnCount() > 7)
        tbl_->horizontalHeaderItem(7)->setToolTip(
            "What flipping a key bit changed in the instruction, from the timeline's dep column: a value, an "
            "address, or the control flow. – = compared, nothing changed; empty = not compared (it ran "
            "outside the flipped bits' iterations).");
    tbl_->horizontalHeaderItem(raw_col)->setToolTip("The sample in the trace file (the plot's x axis counts from "
                                                    "the start of the computed window).");
    if (!instr)
        for (int c : {4, 5})
            tbl_->horizontalHeaderItem(c)->setToolTip(
                "Only with the instruction strip on this plot, when this result's samples are the trace's raw "
                "samples (no resampling pipeline).");
    tbl_->resizeColumnsToContents();
    tbl_->horizontalHeader()->setSectionResizeMode(by_instr || by_site ? 0 : 4, QHeaderView::Stretch);
}

int PoiPanel::fillSites() {
    const InstructionTrack& t = *seen_track_;
    const size_t ni = t.instructions.size();
    std::vector<std::pair<double, double>> spans;
    spans.reserve(ni);
    const double lag = t.value_lag;   // as in the instructions list
    for (const auto& sp : t.instructions) spans.emplace_back(sp.start + lag, sp.end + lag);
    int n_iter = 0;
    if (instructionTrackHasIterations(t))
        for (const int16_t k : t.iteration) n_iter = std::max(n_iter, k + 1);
    // Per-iteration values for up to 1024 iterations (as the ranking): an
    // array of each per group. Columns for 8 at most.
    n_iter = std::min(n_iter, 1024);
    const bool iter_cols = n_iter >= 1 && n_iter <= 8;
    const std::vector<int> var_bit = variableBits(*r_);
    const auto groups = groupPointsBySite(points_, spans, t.site, t.iteration, n_iter, var_bit, t.iteration_bit);
    auto bitOf = [&t](int k) { return k >= 0 && static_cast<size_t>(k) < t.iteration_bit.size() ? t.iteration_bit[static_cast<size_t>(k)] : -1; };
    auto var = [this](size_t v) { return QString::fromStdString(r_->vars[v].name); };
    auto score = [](float v) { return QString::number(static_cast<double>(v), 'g', 4); };

    QStringList hdr{"code location", "function", "best score", "best variable", "variables"};
    const int first_iter = static_cast<int>(hdr.size());
    if (iter_cols)
        for (int k = 0; k < n_iter; k++) hdr << (bitOf(k) >= 0 ? QString("bit %1").arg(bitOf(k)) : QString("#%1").arg(k));
    const int own_col = static_cast<int>(hdr.size());
    hdr << "own/other" << "raw sample";
    tbl_->setColumnCount(static_cast<int>(hdr.size()));
    tbl_->setHorizontalHeaderLabels(hdr);
    tbl_->horizontalHeaderItem(0)->setToolTip("The instruction (file:line and instruction when the timeline has "
                                              "lines), the same in every iteration.");
    if (iter_cols)
        for (int k = 0; k < n_iter; k++)
            tbl_->horizontalHeaderItem(first_iter + k)->setToolTip(
                "The best point at this code location in this iteration, and its variable; bold when the "
                "variable is this iteration's own bit. Click to go there.");
    tbl_->horizontalHeaderItem(own_col)->setToolTip(
        "Points of a bit variable in the iteration working on that bit (own) / in an iteration working on "
        "another bit (other). A bit variable that leaks only in other iterations shows state carried over from "
        "an earlier iteration, or a misaligned timeline. Needs \"x.bN\" variables and a timeline that says "
        "which bits it ran.");

    const QColor amber(255, 176, 0, 90);
    const QString kElsewhere = "Peaks outside its own iteration: state carried over or misaligned.";
    const int n = static_cast<int>(std::min<size_t>(groups.size(), kMaxRows));
    tbl_->setRowCount(n);
    for (int i = 0; i < n; i++) {
        const SiteGroup& g = groups[static_cast<size_t>(i)];
        const PoiPoint& p = points_[g.best];
        QString where = "(no instruction)";
        QString fn;
        if (g.best_span >= 0) {
            const auto& sp = t.instructions[static_cast<size_t>(g.best_span)];
            where = t.site_label ? t.site_label(sp) : t.label ? t.label(sp, false) : QString();
            fn = instructionAt(plot_, p.at + 0.5).second;
        }
        QStringList names;
        for (size_t k = 0; k < g.vars.size() && k < 6; k++) names << var(g.vars[k]) + " " + score(g.var_best[k]);
        if (g.vars.size() > 6) names << "…";
        auto* c0 = new QTableWidgetItem(where);
        c0->setData(Qt::UserRole, static_cast<qlonglong>(p.at));
        tbl_->setItem(i, 0, c0);
        tbl_->setItem(i, 1, new QTableWidgetItem(fn));
        auto* sc = new QTableWidgetItem;
        sc->setData(Qt::DisplayRole, static_cast<double>(p.score));
        tbl_->setItem(i, 2, sc);
        tbl_->setItem(i, 3, new QTableWidgetItem(var(p.var)));
        tbl_->setItem(i, 4, new QTableWidgetItem(names.join(", ")));
        if (iter_cols) {
            for (int k = 0; k < n_iter; k++) {
                const size_t b = g.per_iter_best[static_cast<size_t>(k)];
                auto* it = new QTableWidgetItem;
                if (b != SiteGroup::kNone) {
                    const PoiPoint& q = points_[b];
                    it->setText(score(q.score) + " " + var(q.var));
                    // Its own point: a click goes to this iteration's run.
                    it->setData(Qt::UserRole, static_cast<qlonglong>(q.at));
                    const int vb = q.var < var_bit.size() ? var_bit[q.var] : -1;
                    if (vb >= 0 && vb == bitOf(k)) {
                        QFont f = it->font();
                        f.setBold(true);
                        it->setFont(f);
                    }
                }
                tbl_->setItem(i, first_iter + k, it);
            }
        }
        auto* own = new QTableWidgetItem(g.own_hits + g.other_hits > 0
                                             ? QString("%1/%2").arg(g.own_hits).arg(g.other_hits) : QString());
        tbl_->setItem(i, own_col, own);
        auto* raw = new QTableWidgetItem;
        raw->setData(Qt::DisplayRole, static_cast<qlonglong>(rawOf(p.at)));
        tbl_->setItem(i, own_col + 1, raw);
        if (g.peaksElsewhere())
            for (QTableWidgetItem* it : {c0, own}) {
                it->setBackground(amber);
                it->setToolTip(kElsewhere);
            }
    }
    return own_col + 1;
}

void PoiPanel::savePoints() {
    if (methods_.empty()) return;
    const ta::PoiMethod m = methods_[static_cast<size_t>(std::max(0, cb_method_->currentIndex()))];
    // The scores of every variable, and the file's copy of them.
    const int64_t bytes = static_cast<int64_t>(r_->vars.size()) * r_->L * 4 * 2;
    if (!confirmMemory(this, bytes, "Saving the points", "Fewer variables or a narrower sample range need less."))
        return;
    const QString p = ws_.pickSaveFile(this, "Save points", recentDir("npy") + "/poi.npz", "NumPy archive (*.npz)");
    if (p.isEmpty()) return;
    updateRecentDir("npy", p);
    auto r = r_;
    const int k = sp_k_->value(), dist = sp_dist_->value(), minc = sp_min_->value();
    auto err = std::make_shared<std::string>();
    QWidget* win = ws_.window();
    ws_.submitJob("Save points — " + QFileInfo(p).fileName(),
        [r, m, k, dist, minc, p, err](JobContext&) {
            return savePoiFile(p.toStdString(), *r, {m}, k, dist, minc, *err);
        },
        [win, err](bool ok) { jobFailed(ok, win, "Save points", *err); });
}

void PoiPanel::saveStats() {
    // The statistics, a copy of them and the file's buffers while writing.
    const int64_t bytes = ta::ClassStats::bytes(r_->vars, r_->L) * 2;
    if (!confirmMemory(this, bytes, "Saving the statistics")) return;
    const QString p = ws_.pickSaveFile(this, "Save statistics", recentDir("npy") + "/stats.npz", "NumPy archive (*.npz)");
    if (p.isEmpty()) return;
    updateRecentDir("npy", p);
    auto r = r_;
    auto err = std::make_shared<std::string>();
    QWidget* win = ws_.window();
    ws_.submitJob("Save statistics — " + QFileInfo(p).fileName(),
        [r, p, err](JobContext&) { return savePoiStats(p.toStdString(), *r, *err); },
        [win, err](bool ok) { jobFailed(ok, win, "Save statistics", *err); });
}

// A result tab for r, with its panel; the toolbar's button brings the panel back.
void showPoiResult(Workspace& ws, std::shared_ptr<PoiResult> r, const QString& title, double dt) {
    PlotWidget* pw = ws.addResultTab(std::vector<float>(static_cast<size_t>(r->L), 0.0f), title,
                                     themeTraceColor(1), "score");
    pw->setTraceFilled(0, true);
    pw->setThresholds(false, 0.0, 0.0);
    if (r->keeps_positions) pw->setAxisMeta(dt, r->first_sample);
    pw->resetView();
    // One panel per tab: two would fight over the plot's curve.
    auto panel = std::make_shared<QPointer<PoiPanel>>();
    auto open_panel = [wsp = &ws, r, pw, title, panel] {
        if (*panel) {
            (*panel)->raise();
            (*panel)->activateWindow();
            return;
        }
        *panel = new PoiPanel(*wsp, r, pw, title);
        (*panel)->show();
    };
    auto* btn = new QPushButton("Points…");
    btn->setToolTip("The score method, the variable, and the chosen points.");
    QObject::connect(btn, &QPushButton::clicked, pw, open_panel);
    ws.setResultToolbar(resultBar({btn, nullptr, makeFigureExportButton(pw, ws.window())}));
    open_panel();
}

void runPoiAnalysis(Workspace& ws) {
    QWidget* const win = ws.window();
    TraceSource src = ws.activeTraces();
    if (!requireFile(src.file, win, "Points of Interest")) return;
    const std::shared_ptr<TrsFile> file = src.file;
    const TrsHeader& h = file->header();

    QDialog cfg(win);
    cfg.setWindowTitle("Points of Interest — configuration");
    auto* fl = new QFormLayout(&cfg);
    const RangeFields range = addRangeFields(fl, h, 2);
    AlignmentGroupOptions opt;
    opt.purpose = "Read each trace shifted as aligned.";
    opt.allow_tiled = false;
    opt.s_first = range.s_first;   // ticking fills in the range every aligned trace has
    opt.s_count = range.s_count;
    const AlignmentGroup ag = addAlignmentGroup(fl, src.alignment, h.num_samples, range.first, range.count, opt);

    QStringList labels;
    for (const auto& kv : h.param_map)
        if (kv.second.length > 0 && kv.first != "LEGACY_DATA") labels << QString::fromStdString(kv.first);
    auto* le_targets = new QLineEdit;
    le_targets->setPlaceholderText(labels.isEmpty() ? "data[0]:byte" : labels.first() + "[0]:bits");
    le_targets->setToolTip("Targets as trs-cli takes them, separated by spaces:\n"
                           "  r_prep:bits          every bit of the label (one variable each)\n"
                           "  r_prep[7]:bits       the bits of byte 7\n"
                           "  r_prep[7]:bits[5]    bit 5 of byte 7 (= r_prep.b61; 0 = least significant)\n"
                           "  r_prep[7]:bits[0:4]  its bits 0 to 3\n"
                           "  itoh64[0]:byte       byte 0, 256 classes\n"
                           "  itoh64[0:4]:hw32     Hamming weight of a 32-bit word\n"
                           "  key[0]:low4          the low 4 bits\n"
                           "  data[3]:hw           the raw data bytes\n"
                           "  SPEC@+A:+B           points only in raw samples [A, B) of the window");
    auto* cb_label = new QComboBox;
    cb_label->addItems(labels);
    auto* sp_byte = new QSpinBox;
    sp_byte->setRange(-1, 4095);
    sp_byte->setSpecialValueText("all bytes");
    sp_byte->setValue(0);
    sp_byte->setToolTip("Which byte of the label (all: the whole label, one variable per bit or byte).");
    auto* cb_kind = new QComboBox;
    cb_kind->addItems({"bits", "byte", "hw", "hw16", "hw32", "low4"});
    auto* le_bits = new QLineEdit;
    le_bits->setPlaceholderText("all");
    le_bits->setMaximumWidth(60);
    le_bits->setToolTip("Bits: which bits of the byte, 0 = least significant: 5, or 0:4 for bits 0 to 3 "
                        "(empty: all 8). Bit b of byte i is the label's bit 8·i + b.");
    QObject::connect(cb_kind, &QComboBox::currentTextChanged, le_bits,
                     [le_bits](const QString& k) { le_bits->setEnabled(k == "bits"); });
    auto* btn_add = new QPushButton("Add");
    auto* row_add = new QHBoxLayout;
    row_add->addWidget(cb_label, 1);
    row_add->addWidget(new QLabel("byte"));
    row_add->addWidget(sp_byte);
    row_add->addWidget(cb_kind);
    row_add->addWidget(le_bits);
    row_add->addWidget(btn_add);
    fl->addRow("Targets:", le_targets);
    fl->addRow("", row_add);
    QObject::connect(btn_add, &QPushButton::clicked, &cfg, [=] {
        if (cb_label->currentText().isEmpty()) return;
        const QString sel = sp_byte->value() < 0 ? QString() : QString("[%1]").arg(sp_byte->value());
        QString kind = cb_kind->currentText();
        const QString bits = le_bits->text().trimmed();
        if (kind == "bits" && !bits.isEmpty()) kind += "[" + bits + "]";
        const QString t = cb_label->currentText() + sel + ":" + kind;
        le_targets->setText((le_targets->text().trimmed() + " " + t).trimmed());
    });
    auto* cb_require = new QComboBox;
    cb_require->addItem("(all traces)");
    cb_require->addItems(labels);
    cb_require->setToolTip("Leave out traces where this label is 0 (a capture's \"ok\").");
    if (labels.contains("ok")) cb_require->setCurrentText("ok");
    fl->addRow("Only where:", cb_require);

    // Start from what the plot shows, when it is a part of the trace.
    const QPointer<PlotWidget> tab_plot = ws.activePlot();   // the tab can close while the dialog is up
    auto* btn_view = new QPushButton("Use the visible samples");
    btn_view->setEnabled(keepsSamplePositions(src.pipeline) && tab_plot && tab_plot->axisPositionsKnown());
    btn_view->setToolTip("The sample range the plot shows now: statistics of a whole long trace are large.");
    fl->addRow("", btn_view);
    // Or drag it on the plot (raw samples, as the boxes).
    fl->addRow("", makeDrawOnPlotButton(ws, &cfg, file,
        "Drag the region on the main plot — releasing the mouse sets First sample and Count.",
        [s_first = range.s_first, s_count = range.s_count](int64_t a, int64_t b) {
            s_first->setValue(static_cast<int>(a));
            s_count->setValue(static_cast<int>(std::max<int64_t>(1, b - a)));
        }));
    QObject::connect(btn_view, &QPushButton::clicked, &cfg, [=] {
        if (!tab_plot) return;
        const int64_t off = tab_plot->axisRawOffset();
        range.s_first->setValue(static_cast<int>(tab_plot->viewStart() + off));
        range.s_count->setValue(static_cast<int>(tab_plot->viewEnd() - tab_plot->viewStart()));
    });

    // Or iterations of the instruction timeline on this plot (Analyze ›
    // Instruction Timeline, with "Iterations of" set): score only those, not
    // the whole trace.
    const std::shared_ptr<const InstructionTrack> track = tab_plot ? tab_plot->instructionTrack() : nullptr;
    const int n_iter = track ? iterationCount(*track) : 0;
    if (n_iter > 0) {
        auto* sp_it0 = new QSpinBox;
        auto* sp_it1 = new QSpinBox;
        for (QSpinBox* sb : {sp_it0, sp_it1}) sb->setRange(0, n_iter - 1);
        sp_it1->setValue(0);
        auto* lbl_it = new QLabel;
        auto* btn_it = new QPushButton("Use");
        auto describe = [=] {
            const int k0 = sp_it0->value(), k1 = std::max(sp_it0->value(), sp_it1->value());
            QString t;
            if (static_cast<int>(track->iteration_bit.size()) > k1)
                t = k0 == k1 ? QString("bit %1").arg(track->iteration_bit[static_cast<size_t>(k0)])
                             : QString("bits %1–%2").arg(track->iteration_bit[static_cast<size_t>(k0)])
                                                    .arg(track->iteration_bit[static_cast<size_t>(k1)]);
            double s0 = 0, s1 = 0;
            if (iterationSampleSpan(*track, k0, k1, s0, s1))
                t += QString("%1%2 samples").arg(t.isEmpty() ? "" : ", ")
                         .arg(static_cast<qint64>(std::ceil(s1) - std::floor(s0)));
            lbl_it->setText(t);
        };
        QObject::connect(sp_it0, qOverload<int>(&QSpinBox::valueChanged), &cfg, describe);
        QObject::connect(sp_it1, qOverload<int>(&QSpinBox::valueChanged), &cfg, describe);
        describe();
        auto* row_it = new QHBoxLayout;
        row_it->addWidget(new QLabel("from"));
        row_it->addWidget(sp_it0);
        row_it->addWidget(new QLabel("to"));
        row_it->addWidget(sp_it1);
        row_it->addWidget(lbl_it, 1);
        row_it->addWidget(btn_it);
        btn_it->setEnabled(btn_view->isEnabled());
        btn_it->setToolTip("The samples of these iterations of the timeline on the plot (with the timeline's "
                           "value lag): only they are scored.");
        fl->addRow("Timeline iterations:", row_it);
        QObject::connect(btn_it, &QPushButton::clicked, &cfg, [=] {
            double s0 = 0, s1 = 0;
            const int k0 = sp_it0->value(), k1 = std::max(sp_it0->value(), sp_it1->value());
            if (!tab_plot || !iterationSampleSpan(*track, k0, k1, s0, s1)) return;
            const int64_t off = tab_plot->axisRawOffset();
            const auto a = static_cast<int64_t>(std::floor(s0)), b = static_cast<int64_t>(std::ceil(s1));
            range.s_first->setValue(static_cast<int>(std::max<int64_t>(0, a + off)));
            range.s_count->setValue(static_cast<int>(std::max<int64_t>(1, b - a)));
        });
    }

    DialogMemory mem("poi");
    mem.bind(le_targets, "targets");
    mem.bind(cb_kind, "kind");
    addOkCancel(fl, &cfg, "Compute");
    mem.restore();
    // Non-modal, so the plot takes the drawing; Compute goes back to this file.
    if (execMovable(cfg) != QDialog::Accepted || !ws.returnToFile(file, win)) return;
    src = ws.activeTraces();
    mem.save();

    PoiRun run;
    const auto parts = file->parts();
    if (parts.size() > 1)
        for (const auto& p : parts) run.paths.push_back(p.path);   // a combined set: all of it, not its first file
    else
        run.paths = {file->path()};
    run.expect_traces = h.num_traces;
    run.pipeline = clonePipeline(src.pipeline);
    run.first = range.first->value();
    run.count = range.count->value();
    run.first_sample = range.s_first->value();
    run.raw_ns = rawWindowLength(h.num_samples, run.first_sample, range.s_count->value());
    for (const QString& t : le_targets->text().split(QRegularExpression("[\\s,;]+"), Qt::SkipEmptyParts))
        run.targets.push_back(t.toStdString());
    if (run.targets.empty()) {
        QMessageBox::information(win, "Points of Interest", "Give at least one target, e.g. " +
                                 le_targets->placeholderText() + ".");
        return;
    }
    if (cb_require->currentIndex() > 0) run.require = cb_require->currentText().toStdString();
    if (ag.apply && ag.apply->isChecked() && src.alignment.present() && !src.alignment.tiled()) {
        const ResolvedAlignment res = src.alignment.tile(0, h.num_samples);
        run.shifts.assign(static_cast<size_t>(h.num_traces), kAlignDiscardShift);
        for (size_t i = 0; i < res.shifts.size(); i++) {
            const int64_t t = src.alignment.first_trace + static_cast<int64_t>(i);
            if (t >= 0 && t < h.num_traces) run.shifts[static_cast<size_t>(t)] = res.shifts[i];
        }
    }
    std::string err;
    // From the tab's header: reopening the file just to size the statistics
    // would read a .npz or .csv whole on the GUI thread.
    const int64_t need = poiStatsBytes(run, h, err);
    if (need < 0) {
        QMessageBox::warning(win, "Points of Interest", QString::fromStdString(err));
        return;
    }
    // The job reopens the file: a format read whole (an .npz, a .trslist of
    // them) holds a second copy of it while the tab keeps its own.
    int64_t reopen = 0;
    for (const auto& p : run.paths)
        if (const FileFormatInfo* fmt = FileFormatRegistry::instance().forPath(QString::fromStdString(p));
            fmt && fmt->open_memory)
            reopen += fmt->open_memory(QString::fromStdString(p));
    if (!confirmMemory(win, need + reopen + kMemBudget, "The class statistics",
                       "Fewer variables (one byte's bits instead of the whole label), or a narrower "
                       "sample range (Use the visible samples) need less."))
        return;

    struct Out { PoiResult r; std::string err; };
    auto out = std::make_shared<Out>();
    const QString targets = le_targets->text().simplified();
    const double dt = fileSampleInterval(h);
    ws.submitJob(QString("Points of Interest — %1").arg(targets),
        [run, out](JobContext& ctx) {
            return computePoi(run, ctx.threadBudget(), kMemBudget, ctx.progressFn(), out->r, out->err);
        },
        [wsp = &ws, win, out, targets, dt](bool ok) {
            if (jobFailed(ok, win, "Points of Interest", out->err)) return;
            showPoiResult(*wsp, std::make_shared<PoiResult>(std::move(out->r)), targets, dt);
        });
}

void openPoiFile(Workspace& ws) {
    QWidget* const win = ws.window();
    const QString p = ws.pickOpenFile(win, "Open trs-cli points or statistics", recentDir("npy"),
                                      "trs-cli poi / stats (*.npz);;All files (*)");
    if (p.isEmpty()) return;
    updateRecentDir("npy", p);
    // Read whole, then converted: about twice the file.
    if (!confirmMemory(win, QFileInfo(p).size() * 2, "Opening " + QFileInfo(p).fileName())) return;
    const auto file = ws.activeTraces().file;   // for the class values, when it is the data the file was made from
    auto r = std::make_shared<PoiResult>();
    std::string err;
    if (!loadPoiFile(p.toStdString(), file ? &file->header() : nullptr, *r, err)) {
        QMessageBox::warning(win, "Points of Interest", QString::fromStdString(err));
        return;
    }
    showPoiResult(ws, r, QFileInfo(p).fileName(), file ? fileSampleInterval(file->header()) : 0.0);
}

// A trs-cli ta profile model as a result tab: each variable's |PCA/LDA weight|
// per sample (model_weights.h), with its points as bands, so the instruction
// timeline on the tab names the instructions a component draws on.
void showModelWeights(Workspace& ws, std::shared_ptr<const ModelWeights> w, const QString& title, double dt) {
    auto curve_of = [w](int v) {
        return v < 0 ? maxOverVariables(*w) : w->weight[static_cast<size_t>(v)];
    };
    PlotWidget* pw = ws.addResultTab(curve_of(-1), title, themeTraceColor(1), "|weight|");
    pw->setTraceFilled(0, true);
    if (w->keeps_positions) pw->setAxisMeta(dt, w->first_sample);
    pw->resetView();

    auto* cb_var = new QComboBox;
    cb_var->addItem("all variables (largest)");
    int fitted = 0;
    for (size_t v = 0; v < w->names.size(); v++) {
        if (w->weight[v].empty()) continue;
        fitted++;
        cb_var->addItem(QString("%1  (%2 points → %3 dims)")
                            .arg(QString::fromStdString(w->names[v]))
                            .arg(w->points[v].size()).arg(w->dims[v]),
                        static_cast<int>(v));
    }
    cb_var->setToolTip("The weights of one variable's template, or the largest of any variable at each sample. "
                       "A weight is the length of the point's row of the projection, scaled to the variable's "
                       "largest: how much the template draws on that sample.");
    QPointer<PlotWidget> ppw(pw);
    auto show = [w, ppw, cb_var, curve_of] {
        if (!ppw) return;
        const int v = cb_var->currentData().isValid() ? cb_var->currentData().toInt() : -1;
        ppw->replaceMemTrace(0, std::make_shared<std::vector<float>>(curve_of(v)));
        std::vector<PlotWidget::PatternBand> bands;
        if (v >= 0) {
            const auto& pts = w->points[static_cast<size_t>(v)];
            for (size_t i = 0; i < pts.size() && i < static_cast<size_t>(kMaxBands); i++)
                bands.push_back({pts[i], pts[i] + 1, QString("#%1").arg(i + 1), themeTraceColor(3), true});
        }
        ppw->setPatternBands(bands);
        ppw->update();
    };
    QObject::connect(cb_var, qOverload<int>(&QComboBox::currentIndexChanged), pw, show);
    auto* lbl = new QLabel(QString("%1 of %2 variables fitted%3%4")
                               .arg(fitted).arg(w->names.size())
                               .arg(w->reduce.empty() ? QString() : QString(", reduce %1").arg(QString::fromStdString(w->reduce)))
                               .arg(w->keeps_positions ? QString()
                                                       : QString(", window samples (the pipeline moved them: "
                                                                 "no instruction timeline)")));
    ws.setResultToolbar(resultBar({cb_var, lbl, nullptr, makeFigureExportButton(pw, ws.window())}));
}

void openModelWeights(Workspace& ws) {
    QWidget* const win = ws.window();
    const QString p = ws.pickOpenFile(win, "Open a trs-cli template model", recentDir("npy"),
                                      "trs-cli ta profile model (*.npz);;All files (*)");
    if (p.isEmpty()) return;
    updateRecentDir("npy", p);
    // Read whole, then decoded: about three times the file.
    if (!confirmMemory(win, QFileInfo(p).size() * 3, "Opening " + QFileInfo(p).fileName())) return;
    const auto file = ws.activeTraces().file;
    const double dt = file ? fileSampleInterval(file->header()) : 0.0;
    auto w = std::make_shared<ModelWeights>();
    auto err = std::make_shared<std::string>();
    Workspace* wsp = &ws;
    const QString title = QFileInfo(p).fileName();
    ws.submitJob("Template model — " + title,
        [w, err, path = p.toStdString()](JobContext&) {
            try {
                ta::ModelFile m;
                if (!ta::loadModel(path, m, *err)) return false;
                return modelWeights(m, *w, *err);
            } catch (const std::bad_alloc&) {
                *err = "not enough memory to read the model";
                return false;
            }
        },
        [wsp, win, w, err, title, dt](bool ok) {
            if (!ok) { jobFailed(ok, win, "Template model", *err); return; }
            showModelWeights(*wsp, w, title, dt);
        });
}

const RegisterAnalysis reg_poi([] {
    AnalysisInfo a;
    a.id        = "points_of_interest";
    a.menu_text = "P&oints of Interest (SNR, SOST)…";
    a.tooltip   = "Per label variable: SNR, SOST, SOSD, t, correlation or F per sample, and the "
                  "points a template attack would use; the same statistics as trs-cli ta poi.";
    a.order     = 115;
    a.run       = runPoiAnalysis;
    return a;
}());

const RegisterAnalysis reg_poi_open([] {
    AnalysisInfo a;
    a.id        = "points_of_interest_open";
    a.menu      = AnalysisInfo::Menu::LoadResult;
    a.menu_text = "trs-cli Points / Statistics (.npz)…";
    a.tooltip   = "A poi.npz or stats.npz written by trs-cli ta poi (or saved here), as a result tab with its points.";
    a.order     = 200;
    a.run       = openPoiFile;
    return a;
}());

const RegisterAnalysis reg_model_weights([] {
    AnalysisInfo a;
    a.id        = "template_model_weights";
    a.menu      = AnalysisInfo::Menu::LoadResult;
    a.menu_text = "trs-cli Template Model Weights (.npz)…";
    a.tooltip   = "A model from trs-cli ta profile: per variable, how much its template (PCA, LDA or plain "
                  "samples) draws on each sample, on the sample axis where the instruction timeline works.";
    a.order     = 210;
    a.run       = openModelWeights;
    return a;
}());

}  // namespace
