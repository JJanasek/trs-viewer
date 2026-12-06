// Analyze › Instruction Timeline: shows which firmware instruction ran at
// each sample, as a strip under the active plot (PlotWidget::
// setInstructionTrack). The timeline comes from sca-sim-trace, either a CSV
// it wrote or an ELF it is run on from here; instr_timeline.h maps its
// cycles onto the sample axis.

#include "instr_timeline.h"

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
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QJsonArray>
#include <QJsonDocument>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMenu>
#include <QMessageBox>
#include <QPointer>
#include <QProcess>
#include <QProcessEnvironment>
#include <QPushButton>
#include <QSignalBlocker>
#include <QStandardPaths>
#include <QTableWidget>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <set>

namespace {

const char* kTargets[] = {"auto", "sam4s", "stm32f3", "stm32f3-table", "sim-m3"};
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
    QMetaObject::Connection click_conn_, meas_conn_, data_conn_, step_conn_;
    std::shared_ptr<const InstrTimeline> tl_;
    TimelineMap map_;
    std::shared_ptr<const RowScores> scores_;   // the plot's first curve against the timeline, as last placed
    int sel_ = -1;
    double p1_raw_ = std::nan("");

    QLineEdit *le_capture_, *le_csv_, *le_elf_, *le_args_, *le_python_, *le_scasim_;
    QComboBox *cb_func_, *cb_target_, *cb_window_, *cb_rank_by_, *cb_period_, *cb_fit_on_, *cb_colour_;
    QPushButton *btn_emulate_, *btn_pin_p1_, *btn_fit_, *btn_undo_fit_;
    QLabel *lbl_status_, *lbl_warn_, *lbl_r_, *lbl_sel_;
    QSpinBox* sp_trace_;
    QDoubleSpinBox *sp_clock_, *sp_rate_, *sp_origin_, *sp_pin_, *sp_lag_, *sp_thr_;
    QListWidget* lst_anchors_;
    QTableWidget* tbl_rank_;
    QTimer* rebuild_timer_;
    QProcess* proc_ = nullptr;
    QPointer<QProcess> list_proc_;
    QString listed_elf_;              // path and mtime of the ELF whose functions are listed
    QDateTime listed_mtime_;
    QString rank_tip_;
    QString sha_path_, sha_;          // the ELF's SHA-256, kept per path and mtime
    QDateTime sha_mtime_;
    bool mapping_dirty_ = false;      // the clock, rate or origin changed: save the mapping
    int capture_first_ = -1, capture_last_ = -1;   // iterations the capture says it recorded
    std::vector<std::pair<double, double>> undo_anchors_;   // before the last fit
    std::shared_ptr<const std::vector<float>> mean_;        // mean trace the fits ran on, per file and count
    QString mean_key_;
    int fit_job_ = -1;

    QString pythonPath() const;
    QString scasimDir() const;
    QProcessEnvironment emulatorEnv() const;
    void listFunctions();
    void fillFromCapture();
    void syncTraceSpin();   // the Replay trace spin follows --trace in the arguments
    QString findElfFor(const QString& hex) const;
    void emulate();
    void loadCsv(const QString& path);
    void readMapping();
    void rebuild();
    void rank();
    void fillPeriods();
    QString iterationLabel(int k) const;
    void select(int row, bool centre);
    void zoomToRun(int row);
    void refreshAnchors();
    QString elfSha();
    void checkWarnings();
    QString mappingsFile() const;
    void saveMappingNow();
    QString restoreMapping();
    void fitIterations();
    void applyFit(const std::vector<float>& ref, double raw_offset, const std::vector<int64_t>& heads);
    void saveSettings() const;
    void stopProcess(QProcess* p);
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
    auto* top = new QVBoxLayout(this);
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
    auto* btn_elf = new QPushButton("Browse…");
    auto* row_elf = new QHBoxLayout;
    row_elf->addWidget(le_elf_, 1);
    row_elf->addWidget(btn_elf);
    fl_src->addRow("Firmware ELF:", row_elf);

    cb_func_ = new QComboBox;
    cb_func_->setEditable(true);
    cb_func_->setInsertPolicy(QComboBox::NoInsert);
    cb_func_->setEditText(st.value(settingsKey("function")).toString());
    cb_func_->setToolTip("The function to emulate, from the start of its call. With a trigger in "
                         "it, Window = trigger keeps only what runs while the trigger is high.");
    fl_src->addRow("Function:", cb_func_);
    le_args_ = new QLineEdit(st.value(settingsKey("args")).toString());
    le_args_->setPlaceholderText("--buf 32 --buf 32 --arg 0x10");
    le_args_->setToolTip("Its arguments, in order: --arg INT for a register value, --buf N (N zero "
                         "bytes) or --buf HEX for a buffer whose address is passed.\nCode whose "
                         "timing depends on the data needs the attacked input here.\n"
                         "--set SYMBOL=VALUE:SIZE writes a global first, e.g. the trigger region.");
    fl_src->addRow("Arguments:", le_args_);
    cb_target_ = new QComboBox;
    for (const char* t : kTargets) cb_target_->addItem(t);
    cb_target_->setCurrentText(st.value(settingsKey("target"), "auto").toString());
    cb_target_->setToolTip("Board and cycle model; auto picks it from where the ELF is linked.");
    cb_window_ = new QComboBox;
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
    lbl_status_ = new QLabel;
    lbl_status_->setWordWrap(true);
    auto* row_em = new QHBoxLayout;
    row_em->addWidget(btn_emulate_);
    row_em->addWidget(lbl_status_, 1);
    fl_src->addRow(row_em);
    lbl_warn_ = new QLabel;
    lbl_warn_->setWordWrap(true);
    lbl_warn_->setStyleSheet("color: #b91c1c;");
    lbl_warn_->hide();
    fl_src->addRow(lbl_warn_);

    le_csv_ = new QLineEdit;
    le_csv_->setReadOnly(true);
    auto* btn_csv = new QPushButton("Open…");
    auto* row_csv = new QHBoxLayout;
    row_csv->addWidget(le_csv_, 1);
    row_csv->addWidget(btn_csv);
    fl_src->addRow("or a timeline file:", row_csv);

    le_scasim_ = new QLineEdit(st.value(settingsKey("scasim_dir"), qEnvironmentVariable("SCASIM_DIR")).toString());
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
    sp_clock_->setDecimals(4);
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

    lst_anchors_ = new QListWidget;
    lst_anchors_->setMaximumHeight(70);
    lst_anchors_->setToolTip("Pinned instructions. Between two of them the timeline is stretched "
                             "to fit: the emulator's timing drifts a few % on long windows.");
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
    row_pin->addWidget(sp_pin_);
    row_pin->addWidget(btn_pin);
    row_pin->addWidget(btn_pin_p1_);
    row_pin->addWidget(btn_unpin);
    row_pin->addWidget(btn_clear_anchors);
    fl_map->addRow("Anchors:", lst_anchors_);
    fl_map->addRow("", row_pin);
    cb_fit_on_ = new QComboBox;
    cb_fit_on_->addItems({"the mean of the first 64 traces", "this tab's curve (an average)"});
    cb_fit_on_->setToolTip("What the iterations are matched on: a mean trace repeats with the code. "
                           "Not a t-test or SNR curve: those don't repeat.");
    btn_fit_ = new QPushButton("Fit iterations");
    btn_fit_->setToolTip("Finds each later iteration (see Iterations of) in the trace by matching the "
                         "first one, and pins it there: the emulator runs a few % short of the "
                         "device. Iteration 0 stays where the mapping puts it: place it first.");
    btn_undo_fit_ = new QPushButton("Undo fit");
    btn_undo_fit_->setEnabled(false);
    auto* row_fit = new QHBoxLayout;
    row_fit->addWidget(btn_fit_);
    row_fit->addWidget(new QLabel("on"));
    row_fit->addWidget(cb_fit_on_, 1);
    row_fit->addWidget(btn_undo_fit_);
    fl_map->addRow("", row_fit);
    top->addWidget(g_map);

    // --- The selected instruction, and the ones under the largest values ---
    lbl_sel_ = new QLabel("Click an instruction on the strip under the plot.");
    lbl_sel_->setTextFormat(Qt::RichText);
    lbl_sel_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    lbl_sel_->setWordWrap(true);
    top->addWidget(lbl_sel_);
    cb_rank_by_ = new QComboBox;
    cb_rank_by_->addItems({"Each run", "Address (PC)", "Source line", "Function"});   // RankBy's order
    cb_rank_by_->setCurrentIndex(std::clamp(st.value(settingsKey("rank_by"), 1).toInt(), 0, 3));
    cb_rank_by_->setToolTip("Each run: every executed instruction on its own. Address, source line, "
                            "function: their runs together (the same code in every iteration), with "
                            "the best of each iteration in its own column.");
    sp_lag_ = new QDoubleSpinBox;
    sp_lag_->setRange(0, 4);
    sp_lag_->setDecimals(1);
    sp_lag_->setSingleStep(0.5);
    sp_lag_->setSuffix(" cycles");
    sp_lag_->setValue(st.value(settingsKey("lag"), 1.0).toDouble());
    sp_lag_->setToolTip("A value shows a little after the instruction that produces it: each sample "
                        "is credited to the instruction that ran this long before it. A wrong lag "
                        "points at a neighbour, so check the ones shown with the selection.");
    sp_thr_ = new QDoubleSpinBox;
    sp_thr_->setRange(0, 1e9);
    sp_thr_->setDecimals(2);
    sp_thr_->setValue(st.value(settingsKey("thr"), 4.5).toDouble());
    sp_thr_->setToolTip("A |value| counted as a leak (4.5 for a t-test): the last column counts the "
                        "runs at or above it, and the iteration columns show them in bold red.");
    cb_colour_ = new QComboBox;
    cb_colour_->addItems({"kind", "|value|"});
    cb_colour_->setCurrentIndex(std::clamp(st.value(settingsKey("colour"), 1).toInt(), 0, 1));
    cb_colour_->setToolTip("Colour of the strip. kind: loads, stores, multiplies… |value|: each "
                           "instruction and call by the largest |value| of the plot's first curve on "
                           "its samples (as ranked below): dim under Above, amber to magenta up to "
                           "the largest. Zoomed out, a pixel shows the hottest instruction in it.");
    cb_period_ = new QComboBox;
    cb_period_->setToolTip("The function called once per iteration (the ladder step): its calls split "
                           "the timeline into iterations. Guessed from the iterations the timeline "
                           "was emulated with.");
    auto* row_rank = new QHBoxLayout;
    row_rank->addWidget(new QLabel("Rank by:"));
    row_rank->addWidget(cb_rank_by_);
    row_rank->addWidget(new QLabel("Lag:"));
    row_rank->addWidget(sp_lag_);
    row_rank->addWidget(new QLabel("Above:"));
    row_rank->addWidget(sp_thr_);
    row_rank->addWidget(new QLabel("Colour:"));
    row_rank->addWidget(cb_colour_);
    row_rank->addWidget(new QLabel("Iterations of:"));
    row_rank->addWidget(cb_period_, 1);
    top->addLayout(row_rank);
    tbl_rank_ = new QTableWidget(0, 0);
    tbl_rank_->verticalHeader()->setVisible(false);
    tbl_rank_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    tbl_rank_->setSelectionBehavior(QAbstractItemView::SelectRows);
    tbl_rank_->setContextMenuPolicy(Qt::CustomContextMenu);
    tbl_rank_->setToolTip("Code ranked by the largest |value| of the plot's first curve on its "
                          "samples, each sample credited to one instruction (see Lag). Click a row "
                          "to show its best run; right-click to copy the table.");
    top->addWidget(tbl_rank_, 1);

    auto* bb = new QDialogButtonBox;
    auto* btn_attach = bb->addButton("Show on active plot", QDialogButtonBox::ActionRole);
    auto* btn_remove = bb->addButton("Remove strip", QDialogButtonBox::ActionRole);
    addTableExportButtons(bb, tbl_rank_, this, "timeline");
    bb->addButton(QDialogButtonBox::Close);
    top->addWidget(bb);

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
    connect(cb_rank_by_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] { rank(); });
    connect(cb_period_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] { rank(); });
    connect(cb_colour_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] { rebuild(); });
    connect(sp_lag_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, later);
    connect(sp_thr_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, later);
    connect(le_args_, &QLineEdit::textChanged, this, [this] { syncTraceSpin(); checkWarnings(); });
    connect(sp_trace_, qOverload<int>(&QSpinBox::valueChanged), this, [this](int v) {
        const QString a = withTraceArg(le_args_->text(), v);
        if (a != le_args_->text()) le_args_->setText(a);
    });
    connect(cb_func_, &QComboBox::currentTextChanged, this, [this] { checkWarnings(); });
    connect(cb_window_, &QComboBox::currentTextChanged, this, [this] { checkWarnings(); });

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
        le_capture_->setText(d);
        fillFromCapture();
    });
    connect(btn_fill, &QPushButton::clicked, this, [this] { fillFromCapture(); });
    connect(le_elf_, &QLineEdit::editingFinished, this, [this] { listFunctions(); checkWarnings(); });
    connect(btn_scasim, &QPushButton::clicked, this, [this] {
        const QString d = QFileDialog::getExistingDirectory(this, "sca-sim-trace folder", le_scasim_->text());
        if (!d.isEmpty()) le_scasim_->setText(d);
    });
    connect(btn_emulate_, &QPushButton::clicked, this, [this] { emulate(); });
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
    connect(btn_unpin, &QPushButton::clicked, this, [this] {
        const int i = lst_anchors_->currentRow();
        if (i < 0 || i >= static_cast<int>(map_.anchors.size())) return;
        map_.anchors.erase(map_.anchors.begin() + i);
        refreshAnchors();
        saveMappingNow();
        rebuild();
    });
    connect(btn_clear_anchors, &QPushButton::clicked, this, [this] {
        if (map_.anchors.empty()) return;
        map_.anchors.clear();
        refreshAnchors();
        saveMappingNow();
        rebuild();
    });
    connect(btn_fit_, &QPushButton::clicked, this, [this] { fitIterations(); });
    connect(btn_undo_fit_, &QPushButton::clicked, this, [this] {
        map_.anchors = undo_anchors_;
        btn_undo_fit_->setEnabled(false);
        refreshAnchors();
        saveMappingNow();
        rebuild();
        lbl_status_->setText("The anchors are back as they were before the fit.");
    });
    connect(tbl_rank_, &QTableWidget::cellClicked, this, [this](int r, int) {
        if (auto* it = tbl_rank_->item(r, 0)) select(it->data(Qt::UserRole).toInt(), true);
    });
    // The arrow keys in the table walk the peaks too.
    connect(tbl_rank_, &QTableWidget::currentCellChanged, this, [this](int r, int, int prev, int) {
        if (r == prev || r < 0) return;
        if (auto* it = tbl_rank_->item(r, 0)) select(it->data(Qt::UserRole).toInt(), true);
    });
    connect(tbl_rank_, &QWidget::customContextMenuRequested, this, [this](const QPoint& pos) {
        QMenu menu(this);
        QAction* copy = menu.addAction("Copy table");
        copy->setEnabled(tbl_rank_->rowCount() > 0);
        if (menu.exec(tbl_rank_->viewport()->mapToGlobal(pos)) != copy) return;
        QApplication::clipboard()->setText(tableToCsv(tbl_rank_, true, '\t'));
    });
    connect(btn_attach, &QPushButton::clicked, this, [this] { attach(ws_.activePlot()); });
    connect(btn_remove, &QPushButton::clicked, this, [this] {
        if (plot_) { plot_->setInstructionTrack(nullptr); plot_->setHighlightBand(0, 0); }
    });
    connect(bb, &QDialogButtonBox::rejected, this, &QDialog::close);
    connect(this, &QDialog::finished, this, [this] { saveSettings(); });
    rank_tip_ = tbl_rank_->toolTip();

    resize(720, 860);
    attach(plot);
    syncTraceSpin();
    followCapture();
    if (!le_elf_->text().isEmpty()) listFunctions();
}

// The emulator processes go with the dialog, before its widgets: their
// finished() handlers must not run on a half-destroyed dialog.
TimelineDialog::~TimelineDialog() {
    saveSettings();
    for (QProcess* p : findChildren<QProcess*>()) stopProcess(p);
    proc_ = nullptr;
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
    if (QDir(dir) == QDir(expandHome(appSettings().value(settingsKey("capture_filled")).toString()))) {
        le_capture_->setText(dir);
        return;
    }
    le_capture_->setText(dir);
    // Fill in only over what was filled in before (or nothing): not over the user's own edits.
    const QString filled = appSettings().value(settingsKey("filled_args")).toString();
    if (!le_args_->text().trimmed().isEmpty() && withTraceArg(le_args_->text(), -1) != filled) {
        lbl_status_->setText("This tab is another capture: press Fill in to take its setup "
                             "(it replaces the arguments you edited).");
        return;
    }
    fillFromCapture();
}

void TimelineDialog::fillFromCapture() {
    CaptureSetup c;
    QString err;
    // An sca-sim-trace that can replay a captured trace gets --capture: the exact key, seed and point.
    const bool replay = QFileInfo::exists(QDir(scasimDir()).filePath("src/scasim/replay.py"));
    if (!readCaptureSetup(expandHome(le_capture_->text()), c, err, replay)) {
        lbl_status_->setText(err);
        return;
    }
    // Another capture: the anchors pinned for the last one don't apply, nor its trace number.
    const bool same = QDir(expandHome(le_capture_->text())) ==
                      QDir(expandHome(appSettings().value(settingsKey("capture_filled")).toString()));
    if (!same && !map_.anchors.empty()) {
        map_.anchors.clear();
        refreshAnchors();
    }
    cb_func_->setEditText(c.function);
    le_args_->setText(withTraceArg(c.args, same ? sp_trace_->value() : -1));
    cb_window_->setCurrentText(c.window);
    if (!std::isnan(c.origin)) sp_origin_->setValue(c.origin);
    if (!std::isnan(c.rate_msps)) sp_rate_->setValue(c.rate_msps);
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
    if (tl_) {
        const QString restored = restoreMapping();
        if (!restored.isEmpty()) status += " " + restored;
        fillPeriods();
        rebuild();
    }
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
    if (plot_ && plot_ != plot) { plot_->setInstructionTrack(nullptr); plot_->setHighlightBand(0, 0); }
    disconnect(click_conn_);
    disconnect(meas_conn_);
    disconnect(data_conn_);
    disconnect(step_conn_);
    plot_ = plot;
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
        int from = sel_;
        if (plot_->hasHighlight()) {
            const double off = static_cast<double>(plot_->axisRawOffset());
            const bool ours = sel_ >= 0 &&
                std::fabs(map_.sampleOf(static_cast<double>(tl_->rows[static_cast<size_t>(sel_)].cycle)) - off -
                          plot_->highlightStart()) < 0.5;
            if (!ours) {
                const int at = tl_->rowAtCycle(map_.cycleOf(plot_->highlightStart() + off));
                if (at >= 0) from = at;
            }
        }
        const int row = tl_->stepRow(from, delta, function);
        if (row < 0) return;
        if (function) zoomToRun(row);
        select(row, !function);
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
        p1_raw_ = static_cast<double>(s1 + plot_->axisRawOffset());
        btn_pin_p1_->setEnabled(true);
        btn_pin_p1_->setText(QString("Pin selected to P1 (%1)").arg(static_cast<qint64>(p1_raw_)));
    });
    // Another curve (a POI method, a trimmed t-test) or axis: place and rank again.
    data_conn_ = connect(plot_, &PlotWidget::dataChanged, this, [this] { rebuild_timer_->start(); });
    readMapping();
    rebuild();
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
    if (elf.isEmpty() || !QFileInfo::exists(elf) || scasimDir().isEmpty()) return;
    const QDateTime mtime = QFileInfo(elf).lastModified();
    if (elf == listed_elf_ && mtime == listed_mtime_) return;   // already listed (focus changes call this too)
    stopProcess(list_proc_);   // an older listing would overwrite this one
    auto* p = new QProcess(this);
    list_proc_ = p;
    p->setProcessEnvironment(emulatorEnv());
    connect(p, &QProcess::finished, this, [this, p, elf, mtime](int code, QProcess::ExitStatus) {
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
        names.sort(Qt::CaseInsensitive);
        const QString keep = cb_func_->currentText();
        cb_func_->clear();
        cb_func_->addItems(names);
        cb_func_->setEditText(keep);
        cb_func_->setToolTip(QString("%1 functions in %2. The function to emulate, from the start of its "
                                     "call.").arg(names.size()).arg(QFileInfo(elf).fileName()));
        listed_elf_ = elf;
        listed_mtime_ = mtime;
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
    if (!QFileInfo::exists(QDir(scasimDir()).filePath("src/scasim/timeline.py"))) {
        QMessageBox::information(this, "Instruction Timeline",
                                 scasimDir().isEmpty()
                                     ? QString("Set the sca-sim-trace folder: it does the emulation.")
                                     : QString("%1 isn't a sca-sim-trace folder (no src/scasim/timeline.py).")
                                           .arg(scasimDir()));
        return;
    }
    if (proc_) return;
    const QString dir = QStandardPaths::writableLocation(QStandardPaths::CacheLocation) + "/timelines";
    QDir().mkpath(dir);
    // Named for what it emulates too, so two captures (other iterations) keep their own file.
    const QByteArray what = (le_args_->text().simplified() + '|' + cb_window_->currentText() + '|' +
                             cb_target_->currentText()).toUtf8();
    const QString out = QString("%1/%2_%3_%4.timeline.csv")
                            .arg(dir, QFileInfo(elf).completeBaseName(), fn,
                                 QString::fromLatin1(QCryptographicHash::hash(what, QCryptographicHash::Sha1)
                                                         .toHex().left(8)));
    QStringList args{"-m", "scasim.timeline", elf, fn, "--out", out,
                     "--window", cb_window_->currentText()};
    if (cb_target_->currentText() != "auto") args << "--target" << cb_target_->currentText();
    args << QProcess::splitCommand(le_args_->text());

    proc_ = new QProcess(this);
    proc_->setProcessEnvironment(emulatorEnv());
    btn_emulate_->setEnabled(false);
    lbl_status_->setText("Emulating…");
    connect(proc_, &QProcess::finished, this, [this, out](int code, QProcess::ExitStatus status) {
        const QString errs = QString::fromUtf8(proc_->readAllStandardError()).trimmed();
        proc_->deleteLater();
        proc_ = nullptr;
        btn_emulate_->setEnabled(true);
        if (status != QProcess::NormalExit || code != 0) {
            lbl_status_->setText("Emulation failed.");
            QMessageBox::warning(this, "Instruction Timeline", "The emulator stopped with an error:\n\n" +
                                 errs.right(1500));
            return;
        }
        lbl_status_->setText(errs.section('\n', -1));
        loadCsv(out);
    });
    connect(proc_, &QProcess::errorOccurred, this, [this](QProcess::ProcessError e) {
        if (e != QProcess::FailedToStart || !proc_) return;
        lbl_status_->setText("Couldn't start " + pythonPath() + ".");
        proc_->deleteLater();
        proc_ = nullptr;
        btn_emulate_->setEnabled(true);
    });
    proc_->start(pythonPath(), args);
    saveSettings();
}

void TimelineDialog::loadCsv(const QString& path) {
    auto t = std::make_shared<InstrTimeline>();
    QString err;
    if (!loadTimeline(path, *t, err)) {
        QMessageBox::warning(this, "Instruction Timeline", err);
        return;
    }
    tl_ = std::move(t);
    le_csv_->setText(path);
    map_.anchors.clear();
    sel_ = -1;
    const QString restored = restoreMapping();
    refreshAnchors();
    fillPeriods();
    const QJsonObject& m = tl_->meta;
    lbl_status_->setText(QString("%1 instructions, %2 cycles%3%4.%5")
                             .arg(tl_->rows.size()).arg(tl_->total_cycles)
                             .arg(m.contains("entry") ? ", " + m.value("entry").toString() : QString())
                             .arg(m.contains("cycle_model") ? " (" + m.value("cycle_model").toString() + ")"
                                                            : QString())
                             .arg(restored.isEmpty() ? QString() : " " + restored));
    if (const QString r = replaySummary(*tl_); !r.isEmpty()) lbl_status_->setText(lbl_status_->text() + " " + r);
    readMapping();
    rebuild();
    checkWarnings();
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

void TimelineDialog::checkWarnings() {
    QStringList w;
    if (tl_) {
        // The length check only where the plot's index is a raw sample.
        const bool raw = plot_ && plot_->axisPositionsKnown();
        w = checkTimeline(*tl_, elfSha(), cb_func_->currentText().trimmed(), le_args_->text(),
                          cb_window_->currentText(), map_, raw ? plot_->totalSamples() : 0,
                          raw ? static_cast<double>(plot_->axisRawOffset()) : 0.0);
    }
    lbl_warn_->setVisible(!w.isEmpty());
    lbl_warn_->setText(w.isEmpty() ? QString() : w.size() == 1 ? w[0] : QString("%1 (and %2 more)").arg(w[0]).arg(w.size() - 1));
    lbl_warn_->setToolTip(w.join('\n'));
    // A timeline that doesn't match the setup is one click from being remade.
    btn_emulate_->setText(w.isEmpty() ? "Emulate" : "Emulate again");
}

QString TimelineDialog::mappingsFile() const {
    return QStandardPaths::writableLocation(QStandardPaths::CacheLocation) + "/timelines/mappings.json";
}

void TimelineDialog::saveMappingNow() {
    mapping_dirty_ = false;
    if (!tl_) return;
    saveMapping(mappingsFile(), mappingKey(expandHome(le_capture_->text()), *tl_, le_csv_->text()),
                mappingToJson(map_, sp_clock_->value(), sp_rate_->value()));
}

QString TimelineDialog::restoreMapping() {
    if (!tl_) return {};
    const QJsonObject o = loadMapping(mappingsFile(), mappingKey(expandHome(le_capture_->text()), *tl_, le_csv_->text()));
    if (o.isEmpty()) return {};
    TimelineMap m;
    double clock = 0, rate = 0;
    QString err;
    if (!mappingFromJson(o, m, clock, rate, err)) return "The saved alignment wasn't used: " + err;
    {
        // Set together: the origin's handler would move the anchors along a second time.
        const QSignalBlocker b1(sp_clock_), b2(sp_rate_), b3(sp_origin_);
        sp_clock_->setValue(clock);
        sp_rate_->setValue(rate);
        sp_origin_->setValue(m.origin);
    }
    map_ = m;
    refreshAnchors();
    readMapping();
    const QDateTime saved = QDateTime::fromString(o.value("saved").toString(), Qt::ISODateWithMs);
    return QString("Restored the alignment (%1 anchor%2, saved %3).")
        .arg(m.anchors.size()).arg(m.anchors.size() == 1 ? "" : "s")
        .arg(saved.isValid() ? saved.toLocalTime().toString("yyyy-MM-dd HH:mm") : QString("before"));
}

void TimelineDialog::fitIterations() {
    if (!tl_) return;
    const std::vector<int64_t> heads = callStartCycles(*tl_, cb_period_->currentData().toUInt());
    if (heads.size() < 2) {
        lbl_status_->setText("Fitting needs at least two iterations: pick the function called once per "
                             "iteration under Iterations of.");
        return;
    }
    if (cb_fit_on_->currentIndex() == 1) {
        const auto data = plot_ ? plot_->memTrace(0) : nullptr;
        if (!data || data->empty() || !plot_->axisPositionsKnown()) {
            lbl_status_->setText("This tab has no curve in raw sample positions to fit on: open an Average "
                                 "of the capture, or fit on the mean of its traces.");
            return;
        }
        applyFit(*data, static_cast<double>(plot_->axisRawOffset()), heads);
        return;
    }
    const auto file = ws_.activeTraces().file;
    if (!file || file->header().num_traces < 1) {
        lbl_status_->setText("Make the capture's traces the active tab to fit on their mean.");
        return;
    }
    const int n = std::min(64, file->header().num_traces);
    const QString key = QString::fromStdString(file->path()) + '|' + QString::number(n);
    if (mean_ && mean_key_ == key) {
        applyFit(*mean_, 0, heads);
        return;
    }
    if (fit_job_ >= 0) return;
    // One trace in memory at a time, and the float mean: ~11 MB for 1.4M samples.
    auto mean = std::make_shared<std::vector<float>>();
    btn_fit_->setEnabled(false);
    lbl_status_->setText(QString("Averaging the first %1 traces to fit on…").arg(n));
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
        if (!ok) {
            self->lbl_status_->setText("Averaging the traces stopped: nothing fitted.");
            return;
        }
        self->mean_ = mean;
        self->mean_key_ = key;
        self->fitIterations();   // with what is set now, which may have changed meanwhile
    });
}

void TimelineDialog::applyFit(const std::vector<float>& ref, double raw_offset, const std::vector<int64_t>& heads) {
    int64_t spacing = std::numeric_limits<int64_t>::max();
    for (size_t k = 1; k < heads.size(); k++) spacing = std::min(spacing, heads[k] - heads[k - 1]);
    const std::vector<RepeatFit> fits = fitRepeats(ref.data(), static_cast<int64_t>(ref.size()), raw_offset, map_,
                                                   heads, std::min<int64_t>(800, spacing / 2));
    // Iteration 0 is the reference: pin it where it is, so the fits don't move it.
    const auto h0 = static_cast<double>(heads[0]);
    const double s0 = map_.sampleOf(h0);
    TimelineMap m = map_;
    m.addAnchor(h0, s0);
    QStringList nccs, missing;
    const RepeatFit* last = nullptr;
    for (size_t k = 0; k < fits.size(); k++) {
        if (acceptFit(fits[k]) && m.addAnchor(fits[k].cycle, fits[k].sample)) {
            nccs << QString::number(fits[k].ncc, 'f', 2);
            last = &fits[k];
        } else {
            missing << QString("%1 (NCC %2)").arg(iterationLabel(static_cast<int>(k) + 1))
                           .arg(fits[k].ncc, 0, 'f', 2);
        }
    }
    if (!last) {
        lbl_status_->setText(QString("No iteration found in the trace: %1. Check iteration 0's place, or pin "
                                     "by hand.").arg(missing.join(", ")));
        return;
    }
    undo_anchors_ = map_.anchors;
    btn_undo_fit_->setEnabled(true);
    map_.anchors = m.anchors;
    refreshAnchors();
    saveMappingNow();
    rebuild();
    const double stretch = (last->sample - s0) / (last->predicted - s0) - 1;
    lbl_status_->setText(QString("Fitted %1 of %2 iterations (NCC %3): the device runs %4 % %5 than the "
                                 "mapping had it; effective R %6.%7")
                             .arg(nccs.size()).arg(fits.size()).arg(nccs.join(", "))
                             .arg(std::fabs(stretch) * 100, 0, 'f', 1).arg(stretch >= 0 ? "slower" : "faster")
                             .arg((last->sample - s0) / (last->cycle - h0), 0, 'f', 2)
                             .arg(missing.isEmpty() ? QString() : " Not found, pin by hand: " + missing.join(", ") + "."));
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

QString TimelineDialog::iterationLabel(int k) const {
    int first = capture_first_, last = capture_last_;
    if (tl_) timelineIterations(*tl_, first, last);
    if (first < 0) return QString("#%1").arg(k);
    return QString("bit %1").arg(first >= last ? first - k : first + k);
}

void TimelineDialog::readMapping() {
    map_.samples_per_cycle = sp_rate_->value() / sp_clock_->value();
    map_.origin = sp_origin_->value();
    lbl_r_->setText(QString("R = %1 samples/cycle").arg(map_.samples_per_cycle, 0, 'f', 3));
}

void TimelineDialog::refreshAnchors() {
    lst_anchors_->clear();
    for (const auto& [c, s] : map_.anchors) {
        QString what = QString("cycle %1").arg(c);
        if (tl_) {
            const int r = tl_->rowAtCycle(c);
            if (r >= 0) what = QString("%1 (#%2, cycle %3)").arg(tl_->str(tl_->rows[r].mnemonic)).arg(r).arg(c);
        }
        lst_anchors_->addItem(QString("%1 → sample %2").arg(what).arg(s, 0, 'f', 1));
    }
}

void TimelineDialog::rebuild() {
    if (!plot_ || !tl_) return;
    if (!plot_->axisPositionsKnown())
        lbl_status_->setText("This plot's x axis isn't in raw samples (a resampling pipeline, joined "
                             "patterns, a trimmed curve): the strip is placed as if index 0 were raw sample 0.");
    const double off = static_cast<double>(plot_->axisRawOffset());
    const std::shared_ptr<const InstrTimeline> tl = tl_;
    // Scored once here: the strip's colours and the ranking both use it.
    scores_.reset();
    if (const auto data = plot_->memTrace(0); data && !data->empty())
        scores_ = std::make_shared<const RowScores>(
            scoreRows(*tl, map_, data->data(), static_cast<int64_t>(data->size()), off, sp_lag_->value()));
    auto track = std::make_shared<InstructionTrack>();
    track->palette = trackPalette();
    track->instructions.reserve(tl->rows.size());
    for (size_t i = 0; i < tl->rows.size(); i++) {
        const auto& r = tl->rows[i];
        track->instructions.push_back({map_.sampleOf(static_cast<double>(r.cycle)) - off,
                                       map_.sampleOf(static_cast<double>(r.cycle + r.cycles)) - off,
                                       static_cast<uint32_t>(i), static_cast<uint16_t>(r.kind)});
    }
    for (const auto& [a, b] : tl->functionRuns()) {
        const auto& last = tl->rows[b - 1];
        track->functions.push_back({map_.sampleOf(static_cast<double>(tl->rows[a].cycle)) - off,
                                    map_.sampleOf(static_cast<double>(last.cycle + last.cycles)) - off,
                                    static_cast<uint32_t>(a),
                                    static_cast<uint16_t>(kFunctionColours + tl->rows[a].function % kNFunctionColours)});
    }
    for (const auto& an : map_.anchors) track->anchors.push_back(an.second - off);
    // The ranking's lag, so lookups of the instruction behind a value (POI) agree with it.
    track->value_lag = sp_lag_->value() * map_.samples_per_cycle;
    const std::shared_ptr<const RowScores> heat = cb_colour_->currentIndex() == 1 ? scores_ : nullptr;
    if (heat) {
        track->heat = heat->score;
        track->heat_fn.reserve(track->functions.size());
        float top = 0;
        for (const float v : heat->score) top = std::max(top, std::isnan(v) ? top : v);
        for (size_t k = 0; k < track->functions.size(); k++) {
            const size_t a = track->functions[k].row;
            const size_t b = k + 1 < track->functions.size() ? track->functions[k + 1].row : heat->score.size();
            float m = std::numeric_limits<float>::quiet_NaN();
            for (size_t i = a; i < b; i++)
                if (!std::isnan(heat->score[i])) m = std::isnan(m) ? heat->score[i] : std::max(m, heat->score[i]);
            track->heat_fn.push_back(m);
        }
        track->heat_lo = static_cast<float>(sp_thr_->value());
        track->heat_hi = std::max(top, track->heat_lo);
    }
    track->label = [tl](const InstructionTrack::Span& s, bool function) {
        const auto& r = tl->rows[s.row];
        if (!function) return tl->str(r.mnemonic);
        const QString& f = tl->str(r.function);
        return (f.isEmpty() ? QString("?") : f) + (r.call > 0 ? QString(" #%1").arg(r.call) : QString());
    };
    const TimelineMap map = map_;
    track->tooltip = [tl, map, off, heat](const InstructionTrack::Span& s, bool function) {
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
        if (heat) t += value(heat->score[s.row]);
        return t;
    };
    plot_->setInstructionTrack(track);
    if (sel_ >= 0) select(sel_, false);
    rank();
    checkWarnings();
}

void TimelineDialog::rank() {
    // Refilling must not select (and jump to) whatever row becomes current.
    const QSignalBlocker block(tbl_rank_);
    tbl_rank_->setRowCount(0);
    if (!plot_ || !tl_) return;
    if (!scores_ || scores_->score.size() != tl_->rows.size()) {
        tbl_rank_->setToolTip("Ranking needs a result curve (a t-test, SNR or POI tab) as the plot.");
        return;
    }
    tbl_rank_->setToolTip(rank_tip_);
    const RowScores& sc = *scores_;
    const std::vector<int> iter = iterationOfRows(*tl_, cb_period_->currentData().toUInt(),
                                                  tl_->meta.value("gated").toBool());
    const int n_iter = iter.empty() ? 0 : *std::max_element(iter.begin(), iter.end()) + 1;
    const auto by = static_cast<RankBy>(cb_rank_by_->currentIndex());
    const auto thr = static_cast<float>(sp_thr_->value());
    const std::vector<RankGroup> groups = rankGroups(*tl_, sc, by, iter, n_iter, thr);

    const bool iter_cols = n_iter >= 2 && n_iter <= 8;
    QStringList hdr{by == RankBy::Function ? "function" : by == RankBy::SourceLine ? "source line" : "instruction",
                    by == RankBy::Function ? "best at" : "function", "max |value|", "raw sample"};
    if (iter_cols)
        for (int k = 0; k < n_iter; k++) hdr << iterationLabel(k);
    hdr << "runs above";
    tbl_rank_->setColumnCount(static_cast<int>(hdr.size()));
    tbl_rank_->setHorizontalHeaderLabels(hdr);
    tbl_rank_->horizontalHeader()->setSectionResizeMode(0, QHeaderView::Stretch);

    const int shown = static_cast<int>(std::min<size_t>(groups.size(), 200));
    tbl_rank_->setRowCount(shown);
    for (int k = 0; k < shown; k++) {
        const RankGroup& g = groups[static_cast<size_t>(k)];
        const auto& r = tl_->rows[static_cast<size_t>(g.best_row)];
        const QString instr = tl_->str(r.mnemonic) + "  " + tl_->str(r.operands);
        const QString fn = tl_->str(r.function).isEmpty() ? QString("?") : tl_->str(r.function);
        QString where = instr, second = fn;
        if (by == RankBy::Execution) second = fn + (r.call > 0 ? QString(" #%1").arg(r.call) : QString());
        if (by == RankBy::SourceLine && r.line > 0)
            where = QString("%1:%2").arg(QFileInfo(tl_->str(r.file)).fileName()).arg(r.line);
        if (by == RankBy::Function) { where = fn; second = instr; }
        auto* c0 = new QTableWidgetItem(where);
        c0->setData(Qt::UserRole, g.best_row);
        c0->setToolTip(QString("best run: %1 at 0x%2, cycle %3%4")
                           .arg(instr).arg(r.pc, 8, 16, QChar('0')).arg(r.cycle)
                           .arg(r.line > 0 ? QString(", %1:%2").arg(tl_->str(r.file)).arg(r.line) : QString()));
        tbl_rank_->setItem(k, 0, c0);
        tbl_rank_->setItem(k, 1, new QTableWidgetItem(second));
        tbl_rank_->setItem(k, 2, new QTableWidgetItem(QString::number(g.best, 'f', 2)));
        tbl_rank_->setItem(k, 3, new QTableWidgetItem(QString::number(g.peak)));
        int col = 4;
        if (iter_cols) {
            for (float v : g.per_iter) {
                auto* it = new QTableWidgetItem(std::isnan(v) ? QString("–") : QString::number(v, 'f', 2));
                if (v >= thr) {
                    it->setForeground(QColor(185, 28, 28));
                    QFont f = it->font();
                    f.setBold(true);
                    it->setFont(f);
                }
                tbl_rank_->setItem(k, col++, it);
            }
        }
        tbl_rank_->setItem(k, col, new QTableWidgetItem(QString("%1/%2").arg(g.above).arg(g.runs)));
    }
}

void TimelineDialog::zoomToRun(int row) {
    if (!plot_ || !tl_) return;
    int end = row;
    while (end < static_cast<int>(tl_->rows.size()) && tl_->rows[end].function == tl_->rows[row].function &&
           tl_->rows[end].call == tl_->rows[row].call)
        end++;
    const double off = static_cast<double>(plot_->axisRawOffset());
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
    if (plot_) {
        const double off = static_cast<double>(plot_->axisRawOffset());
        plot_->setHighlightBand(s0 - off, s1 - off);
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
    const QString fn = tl_->str(r.function).isEmpty() ? QString("?") : tl_->str(r.function).toHtmlEscaped();
    QString text = QString("<b>%1</b> %2 &nbsp; <span style='color:gray'>0x%3</span><br>"
                           "#%4 · %5 (call %6) · cycles %7–%8 · samples %9–%10")
                       .arg(tl_->str(r.mnemonic).toHtmlEscaped(), tl_->str(r.operands).toHtmlEscaped())
                       .arg(r.pc, 8, 16, QChar('0')).arg(row).arg(fn).arg(r.call)
                       .arg(r.cycle).arg(r.cycle + r.cycles)
                       .arg(static_cast<qint64>(s0)).arg(static_cast<qint64>(s1));
    if (r.line > 0) text += QString("<br>%1:%2").arg(tl_->str(r.file).toHtmlEscaped()).arg(r.line);
    // Neighbours: a value is often seen at a later store or reload rather than where it is computed.
    text += "<br><span style='color:gray'>";
    for (int k = std::max(0, row - 2); k <= std::min(static_cast<int>(tl_->rows.size()) - 1, row + 3); k++) {
        const QString m = tl_->str(tl_->rows[k].mnemonic).toHtmlEscaped();
        text += (k == row ? "<b>" + m + "</b>" : m) + "&nbsp; ";
    }
    text += "</span>";
    lbl_sel_->setText(text);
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
    st.setValue(settingsKey("rank_by"), cb_rank_by_->currentIndex());
    st.setValue(settingsKey("colour"), cb_colour_->currentIndex());
    st.setValue(settingsKey("lag"), sp_lag_->value());
    st.setValue(settingsKey("thr"), sp_thr_->value());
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
