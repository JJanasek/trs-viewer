// Analyze › Instruction Timeline: shows which firmware instruction ran at
// each sample, as a strip under the active plot (PlotWidget::
// setInstructionTrack). The timeline comes from sca-sim-trace, either a CSV
// it wrote or an ELF it is run on from here; instr_timeline.h maps its
// cycles onto the sample axis.

#include "instr_timeline.h"

#include "analysis_registry.h"
#include "gui_common.h"
#include "plot_widget.h"

#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QDateTime>
#include <QDoubleSpinBox>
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
#include <QMessageBox>
#include <QPointer>
#include <QProcess>
#include <QProcessEnvironment>
#include <QPushButton>
#include <QStandardPaths>
#include <QTableWidget>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <memory>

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
    QMetaObject::Connection click_conn_, meas_conn_, data_conn_;
    std::shared_ptr<const InstrTimeline> tl_;
    TimelineMap map_;
    int sel_ = -1;
    double p1_raw_ = std::nan("");

    QLineEdit *le_capture_, *le_csv_, *le_elf_, *le_args_, *le_python_, *le_scasim_;
    QComboBox *cb_func_, *cb_target_, *cb_window_;
    QPushButton *btn_emulate_, *btn_pin_p1_;
    QLabel *lbl_status_, *lbl_r_, *lbl_sel_;
    QDoubleSpinBox *sp_clock_, *sp_rate_, *sp_origin_, *sp_pin_;
    QListWidget* lst_anchors_;
    QTableWidget* tbl_rank_;
    QTimer* rebuild_timer_;
    QProcess* proc_ = nullptr;
    QPointer<QProcess> list_proc_;
    QString listed_elf_;              // path and mtime of the ELF whose functions are listed
    QDateTime listed_mtime_;
    QString rank_tip_;

    QString pythonPath() const;
    QString scasimDir() const;
    QProcessEnvironment emulatorEnv() const;
    void listFunctions();
    void fillFromCapture();
    QString findElfFor(const QString& hex) const;
    void emulate();
    void loadCsv(const QString& path);
    void readMapping();
    void rebuild();
    void rank();
    void select(int row, bool centre);
    void refreshAnchors();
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
    auto* row_pin = new QHBoxLayout;
    row_pin->addWidget(sp_pin_);
    row_pin->addWidget(btn_pin);
    row_pin->addWidget(btn_pin_p1_);
    row_pin->addWidget(btn_unpin);
    fl_map->addRow("Anchors:", lst_anchors_);
    fl_map->addRow("", row_pin);
    top->addWidget(g_map);

    // --- The selected instruction, and the ones under the largest values ---
    lbl_sel_ = new QLabel("Click an instruction on the strip under the plot.");
    lbl_sel_->setTextFormat(Qt::RichText);
    lbl_sel_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    lbl_sel_->setWordWrap(true);
    top->addWidget(lbl_sel_);
    tbl_rank_ = new QTableWidget(0, 4);
    tbl_rank_->setHorizontalHeaderLabels({"cycle", "instruction", "function", "max |value|"});
    tbl_rank_->horizontalHeader()->setSectionResizeMode(1, QHeaderView::Stretch);
    tbl_rank_->verticalHeader()->setVisible(false);
    tbl_rank_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    tbl_rank_->setSelectionBehavior(QAbstractItemView::SelectRows);
    tbl_rank_->setToolTip("Instructions ranked by the largest |value| of the plot's first curve "
                          "inside them, one cycle after included: a leak shows a little later.");
    top->addWidget(tbl_rank_, 1);

    auto* bb = new QDialogButtonBox;
    auto* btn_attach = bb->addButton("Show on active plot", QDialogButtonBox::ActionRole);
    auto* btn_remove = bb->addButton("Remove strip", QDialogButtonBox::ActionRole);
    bb->addButton(QDialogButtonBox::Close);
    top->addWidget(bb);

    rebuild_timer_ = new QTimer(this);
    rebuild_timer_->setSingleShot(true);
    rebuild_timer_->setInterval(150);
    connect(rebuild_timer_, &QTimer::timeout, this, [this] { readMapping(); rebuild(); });
    auto later = [this] { rebuild_timer_->start(); };
    connect(sp_clock_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, later);
    connect(sp_rate_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, later);
    // Moving cycle 0 moves the pinned anchors with it (they'd override it otherwise).
    connect(sp_origin_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this, later](double v) {
        const double d = v - map_.origin;
        map_.origin = v;
        for (auto& a : map_.anchors) a.second += d;
        if (!map_.anchors.empty()) refreshAnchors();
        later();
    });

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
    connect(le_elf_, &QLineEdit::editingFinished, this, [this] { listFunctions(); });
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
        rebuild();
    });
    connect(btn_pin_p1_, &QPushButton::clicked, this, [this] {
        if (std::isnan(p1_raw_)) return;
        sp_pin_->setValue(p1_raw_);
        if (sel_ >= 0 && tl_ && !map_.addAnchor(static_cast<double>(tl_->rows[sel_].cycle), p1_raw_))
            QMessageBox::warning(this, "Instruction Timeline", "That anchor would put a later instruction "
                                 "before an earlier one. Remove the anchor in the way first.");
        refreshAnchors();
        rebuild();
    });
    connect(btn_unpin, &QPushButton::clicked, this, [this] {
        const int i = lst_anchors_->currentRow();
        if (i < 0 || i >= static_cast<int>(map_.anchors.size())) return;
        map_.anchors.erase(map_.anchors.begin() + i);
        refreshAnchors();
        rebuild();
    });
    connect(tbl_rank_, &QTableWidget::cellClicked, this, [this](int r, int) {
        if (auto* it = tbl_rank_->item(r, 0)) select(it->data(Qt::UserRole).toInt(), true);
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
    if (!le_args_->text().trimmed().isEmpty() && le_args_->text() != filled) {
        lbl_status_->setText("This tab is another capture: press Fill in to take its setup "
                             "(it replaces the arguments you edited).");
        return;
    }
    fillFromCapture();
}

void TimelineDialog::fillFromCapture() {
    CaptureSetup c;
    QString err;
    if (!readCaptureSetup(expandHome(le_capture_->text()), c, err)) {
        lbl_status_->setText(err);
        return;
    }
    // Another capture: the anchors pinned for the last one don't apply.
    if (QDir(expandHome(le_capture_->text())) != QDir(expandHome(appSettings().value(settingsKey("capture_filled")).toString()))
        && !map_.anchors.empty()) {
        map_.anchors.clear();
        refreshAnchors();
    }
    cb_func_->setEditText(c.function);
    le_args_->setText(c.args);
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
    lbl_status_->setText(status);
    appSettings().setValue(settingsKey("capture_filled"), le_capture_->text());
    appSettings().setValue(settingsKey("filled_args"), c.args);
    saveSettings();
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
    plot_ = plot;
    if (!plot_) return;
    if (plot_->axisSecondsPerSample() > 0) {
        const QSignalBlocker b(sp_rate_);
        sp_rate_->setValue(1e-6 / plot_->axisSecondsPerSample());
    }
    click_conn_ = connect(plot_, &PlotWidget::instructionClicked, this, [this](int row, bool function) {
        if (!tl_ || row < 0 || row >= static_cast<int>(tl_->rows.size())) return;
        if (function && plot_) {
            // A function call, zoomed out: zoom in on it.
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
        select(row, false);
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
    const QString out = QString("%1/%2_%3.timeline.csv").arg(dir, QFileInfo(elf).completeBaseName(), fn);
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
    refreshAnchors();
    const QJsonObject& m = tl_->meta;
    lbl_status_->setText(QString("%1 instructions, %2 cycles%3%4")
                             .arg(tl_->rows.size()).arg(tl_->total_cycles)
                             .arg(m.contains("entry") ? ", " + m.value("entry").toString() : QString())
                             .arg(m.contains("cycle_model") ? " (" + m.value("cycle_model").toString() + ")"
                                                            : QString()));
    readMapping();
    rebuild();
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
    track->label = [tl](const InstructionTrack::Span& s, bool function) {
        const auto& r = tl->rows[s.row];
        if (!function) return tl->str(r.mnemonic);
        const QString& f = tl->str(r.function);
        return (f.isEmpty() ? QString("?") : f) + (r.call > 0 ? QString(" #%1").arg(r.call) : QString());
    };
    const TimelineMap map = map_;
    track->tooltip = [tl, map, off](const InstructionTrack::Span& s, bool function) {
        const auto& r = tl->rows[s.row];
        const QString fn = tl->str(r.function).isEmpty() ? QString("?") : tl->str(r.function).toHtmlEscaped();
        if (function)
            return QString("<b>%1</b> (call %2)<br>from cycle %3, samples %4–%5<br><i>click to zoom in</i>")
                .arg(fn).arg(r.call).arg(r.cycle)
                .arg(static_cast<qint64>(s.start + off)).arg(static_cast<qint64>(s.end + off));
        QString t = QString("<b>%1</b> %2<br>0x%3 in %4 (call %5)<br>cycle %6 (%7 cycles), samples %8–%9")
                        .arg(tl->str(r.mnemonic).toHtmlEscaped(), tl->str(r.operands).toHtmlEscaped())
                        .arg(r.pc, 8, 16, QChar('0')).arg(fn).arg(r.call).arg(r.cycle).arg(r.cycles)
                        .arg(static_cast<qint64>(s.start + off)).arg(static_cast<qint64>(s.end + off));
        if (r.line > 0) t += QString("<br>%1:%2").arg(tl->str(r.file).toHtmlEscaped()).arg(r.line);
        return t;
    };
    plot_->setInstructionTrack(track);
    if (sel_ >= 0) select(sel_, false);
    rank();
}

void TimelineDialog::rank() {
    tbl_rank_->setRowCount(0);
    if (!plot_ || !tl_) return;
    const auto data = plot_->memTrace(0);
    if (!data || data->empty()) {
        tbl_rank_->setToolTip("Ranking needs a result curve (a t-test, SNR or POI tab) as the plot.");
        return;
    }
    tbl_rank_->setToolTip(rank_tip_);
    const double off = static_cast<double>(plot_->axisRawOffset());
    const auto n = static_cast<int64_t>(data->size());
    std::vector<std::pair<float, int>> peaks;
    peaks.reserve(tl_->rows.size());
    for (size_t i = 0; i < tl_->rows.size(); i++) {
        const auto& r = tl_->rows[i];
        // One cycle past the instruction too: a value shows a little after it is produced.
        auto lo = static_cast<int64_t>(std::floor(map_.sampleOf(static_cast<double>(r.cycle)) - off));
        auto hi = static_cast<int64_t>(std::ceil(map_.sampleOf(static_cast<double>(r.cycle + r.cycles + 1)) - off));
        lo = std::max<int64_t>(lo, 0);
        hi = std::min(hi, n);
        if (hi <= lo) continue;
        float m = 0;
        for (int64_t k = lo; k < hi; k++) m = std::max(m, std::fabs((*data)[static_cast<size_t>(k)]));
        if (std::isfinite(m)) peaks.emplace_back(m, static_cast<int>(i));
    }
    const size_t top = std::min<size_t>(peaks.size(), 50);
    std::partial_sort(peaks.begin(), peaks.begin() + static_cast<std::ptrdiff_t>(top), peaks.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    tbl_rank_->setRowCount(static_cast<int>(top));
    for (size_t k = 0; k < top; k++) {
        const auto& r = tl_->rows[static_cast<size_t>(peaks[k].second)];
        auto* c0 = new QTableWidgetItem(QString::number(r.cycle));
        c0->setData(Qt::UserRole, peaks[k].second);
        tbl_rank_->setItem(static_cast<int>(k), 0, c0);
        tbl_rank_->setItem(static_cast<int>(k), 1, new QTableWidgetItem(
            tl_->str(r.mnemonic) + "  " + tl_->str(r.operands)));
        tbl_rank_->setItem(static_cast<int>(k), 2, new QTableWidgetItem(
            tl_->str(r.function) + (r.call > 0 ? QString(" #%1").arg(r.call) : QString())));
        tbl_rank_->setItem(static_cast<int>(k), 3, new QTableWidgetItem(QString::number(peaks[k].first, 'f', 2)));
    }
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
