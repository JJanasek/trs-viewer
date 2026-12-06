#pragma once

// ---------------------------------------------------------------------------
// What the app's dialogs and analyses share: remembering a dialog's settings,
// picking the label that splits traces into groups, the memory check before a
// large run, and a few small helpers. For the main window and for GUI modules
// (docs/modules.md). Header-only.
// ---------------------------------------------------------------------------

#include "alignment_state.h"
#include "memory_info.h"
#include "npz.h"
#include "processing.h"
#include "trs_file.h"
#include "ttest.h"

#include <QAbstractButton>
#include <QGroupBox>
#include <QApplication>
#include <QClipboard>
#include <QElapsedTimer>
#include <QByteArray>
#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDoubleSpinBox>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPointer>
#include <QProgressDialog>
#include <QPushButton>
#include <QRadioButton>
#include <QSettings>
#include <QSpinBox>
#include <QString>
#include <QStringList>
#include <QTableWidget>
#include <QVBoxLayout>

#include <functional>
#include <QVariant>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// The app's settings store.
inline QSettings appSettings() { return QSettings("trs-viewer", "trs-viewer"); }

// Last directory used for a kind of file ("npy", "export", …), so file
// dialogs reopen where the user was.
inline QString recentDir(const QString& key) {
    return appSettings().value("recentDir/" + key).toString();
}
inline void updateRecentDir(const QString& key, const QString& file_path) {
    appSettings()
        .setValue("recentDir/" + key, QFileInfo(file_path).absolutePath());
}

inline const QString kNpyFilter = QStringLiteral("NumPy files (*.npy)");

// Writes a float32 array of `shape` to `path`, picked in a save dialog (empty
// = cancelled, nothing happens), and tells the user how it went.
inline void saveNpyReport(QWidget* parent, const QString& path, const std::vector<int64_t>& shape,
                          const float* data) {
    if (path.isEmpty()) return;
    updateRecentDir("npy", path);
    size_t n = 1;
    for (int64_t d : shape) n *= static_cast<size_t>(d);
    QString err;
    if (!saveNpy(path, "<f4", shape, data, n * sizeof(float), err))
        QMessageBox::critical(parent, "Export failed", err);
    else
        QMessageBox::information(parent, "Saved", "Saved: " + path);
}
inline void saveNpyReport(QWidget* parent, const QString& path, const std::vector<float>& v) {
    saveNpyReport(parent, path, {static_cast<int64_t>(v.size())}, v.data());
}

// A row of widgets for Workspace::setResultToolbar; a nullptr is a stretch.
inline QWidget* resultBar(std::initializer_list<QWidget*> items) {
    auto* bar = new QWidget;
    auto* hl  = new QHBoxLayout(bar);
    hl->setContentsMargins(4, 2, 4, 2);
    for (QWidget* w : items) {
        if (w) hl->addWidget(w);
        else   hl->addStretch();
    }
    return bar;
}

// ---------------------------------------------------------------------------
// DialogMemory — remembers an analysis dialog's *method* settings between
// runs, in QSettings under "dialogs/<dialog>/<field>". Bind only method
// parameters (grouping byte, window sizes, output modes, …) — never trace or
// sample ranges or "apply alignment": those depend on the file that happens
// to be open, and silently reusing a range from a different file would
// analyse the wrong part of it.
//
// bind() registers fields as they are built; restore() applies the stored
// values once the dialog's signal connections exist, so dependent labels
// and enable-states update; save() is called on Run.
// ---------------------------------------------------------------------------
class DialogMemory {
public:
    explicit DialogMemory(const QString& dialog) : prefix_("dialogs/" + dialog + "/") {}

    template <class W> W* bind(W* w, const QString& key) {
        if (w) fields_.push_back({QPointer<QWidget>(w), key});
        return w;
    }

    void restore() const {
        QSettings st = appSettings();
        for (const auto& f : fields_) {
            if (!f.w || !st.contains(prefix_ + f.key)) continue;
            const QVariant v = st.value(prefix_ + f.key);
            if (auto* sp = qobject_cast<QSpinBox*>(f.w))            sp->setValue(v.toInt());
            else if (auto* dsp = qobject_cast<QDoubleSpinBox*>(f.w)) dsp->setValue(v.toDouble());
            else if (auto* cb = qobject_cast<QComboBox*>(f.w)) {
                const int i = v.toInt();
                if (i >= 0 && i < cb->count()) cb->setCurrentIndex(i);
            }
            else if (auto* rb = qobject_cast<QRadioButton*>(f.w)) {
                // Only ever *select* one: unchecking an auto-exclusive radio
                // could leave the group with nothing chosen.
                if (v.toBool()) rb->setChecked(true);
            }
            else if (auto* ab = qobject_cast<QAbstractButton*>(f.w)) ab->setChecked(v.toBool());
            else if (auto* le = qobject_cast<QLineEdit*>(f.w)) le->setText(v.toString());
        }
    }

    void save() const {
        QSettings st = appSettings();
        for (const auto& f : fields_) {
            if (!f.w) continue;
            QVariant v;
            if (auto* sp = qobject_cast<QSpinBox*>(f.w))            v = sp->value();
            else if (auto* dsp = qobject_cast<QDoubleSpinBox*>(f.w)) v = dsp->value();
            else if (auto* cb = qobject_cast<QComboBox*>(f.w))       v = cb->currentIndex();
            else if (auto* ab = qobject_cast<QAbstractButton*>(f.w)) v = ab->isChecked();
            else if (auto* le = qobject_cast<QLineEdit*>(f.w))       v = le->text();
            if (v.isValid()) st.setValue(prefix_ + f.key, v);
        }
    }

private:
    struct Field { QPointer<QWidget> w; QString key; };
    QString prefix_;
    std::vector<Field> fields_;
};

// Chooses what splits the traces into two groups: a data byte, found through
// the file's named labels if it has any, and optionally one bit of it. When
// the data is in memory it also says how many traces each group would get.
class GroupPicker : public QWidget {
public:
    explicit GroupPicker(const std::shared_ptr<TrsFile>& file, bool with_bit = true, bool with_scan = false)
        : file_(file), with_bit_(with_bit) {
        const TrsHeader& h = file->header();
        for (const auto& kv : h.param_map) {
            const uint8_t type = kv.second.type;
            if (kv.first != "LEGACY_DATA" && kv.second.length > 0 && type != TrsParamType::FLOAT
                && type != TrsParamType::DOUBLE && type != TrsParamType::STRING)
                fields_.push_back(kv);
        }
        std::stable_sort(fields_.begin(), fields_.end(),
                         [](const auto& a, const auto& b) { return a.second.offset < b.second.offset; });

        cmb_field_ = new QComboBox;
        cmb_field_->setObjectName("group_field");
        cmb_field_->setToolTip("The label to use, from the file's named per-trace data.");
        for (const auto& [name, p] : fields_)
            cmb_field_->addItem(p.length > 1 ? QString("%1 (%2 bytes)").arg(QString::fromStdString(name)).arg(p.length)
                                             : QString::fromStdString(name));
        cmb_field_->setVisible(!fields_.empty());
        lbl_byte_ = new QLabel("byte");
        sp_byte_ = new QSpinBox;
        sp_byte_->setObjectName("group_byte");
        sp_byte_->setRange(0, std::max(0, static_cast<int>(h.data_length) - 1));
        sp_byte_->setToolTip(fields_.empty() ? "Index of the data byte used." : "Byte of the label, from 0.");

        auto* row = new QHBoxLayout;
        row->setContentsMargins(0, 0, 0, 0);
        row->addWidget(cmb_field_, 1);
        row->addWidget(lbl_byte_);
        row->addWidget(sp_byte_);
        if (with_bit_) {
            cmb_bit_ = new QComboBox;
            cmb_bit_->setObjectName("group_bit");
            cmb_bit_->addItem("any bit (byte ≠ 0)");
            for (int b = 0; b < 8; b++)
                cmb_bit_->addItem(QString("bit %1%2").arg(b).arg(b == 0 ? " (LSB)" : b == 7 ? " (MSB)" : ""));
            if (with_scan) cmb_bit_->addItem("every bit (one test each)");
            cmb_bit_->setToolTip("Group 1: the traces where this bit of the byte is set, group 0: the "
                                 "others.\n\"any bit\" (zero or not) is for a byte that flags fixed vs "
                                 "random. For a random value such as a key, split on one bit.\n"
                                 "\"every bit\": a 1st-order t-test on each bit of the label (or of this "
                                 "byte, if the file has no named labels), with all results in one window.");
            row->addWidget(new QLabel("bit"));
            row->addWidget(cmb_bit_);
        }
        auto* vl = new QVBoxLayout(this);
        vl->setContentsMargins(0, 0, 0, 0);
        vl->addLayout(row);
        if (with_bit_ && file->dataInMemory() && h.num_traces <= kMaxTracesToCount) {
            lbl_counts_ = new QLabel;
            lbl_counts_->setObjectName("group_counts");
            lbl_counts_->setWordWrap(true);
            vl->addWidget(lbl_counts_);
        }

        connect(cmb_field_, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this]() { syncField(); });
        connect(sp_byte_, QOverload<int>::of(&QSpinBox::valueChanged), this, [this]() { updateCounts(); });
        if (cmb_bit_)
            connect(cmb_bit_, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this]() { updateCounts(); });
        syncField();
    }

    void selectField(const std::string& name) {
        for (size_t i = 0; i < fields_.size(); i++)
            if (fields_[i].first == name) cmb_field_->setCurrentIndex(static_cast<int>(i));
    }
    int32_t byteIndex() const {
        const int i = cmb_field_->currentIndex();
        return (i >= 0 ? fields_[static_cast<size_t>(i)].second.offset : 0) + sp_byte_->value();
    }
    GroupBy groupBy() const {
        const int bit = cmb_bit_ ? cmb_bit_->currentIndex() - 1 : -1;
        return GroupBy(byteIndex(), bit < 0 || bit > 7 ? uint8_t(0xFF) : static_cast<uint8_t>(1u << bit));
    }
    QComboBox* bitCombo() const { return cmb_bit_; }
    // Back to a single test: "every bit" isn't what a next run should start from.
    void clearScan() {
        if (!scanAll()) return;
        cmb_bit_->setCurrentIndex(0);
        syncField();
    }
    // "every bit" chosen: the bytes it covers, and the label's name if it has one.
    bool scanAll() const { return cmb_bit_ && cmb_bit_->currentIndex() == 9; }
    int32_t scanFirstByte() const {
        const int i = cmb_field_->currentIndex();
        return i >= 0 ? fields_[static_cast<size_t>(i)].second.offset : sp_byte_->value();
    }
    int32_t scanBytes() const {
        const int i = cmb_field_->currentIndex();
        return i >= 0 ? fields_[static_cast<size_t>(i)].second.length : 1;
    }
    QString scanLabel() const {
        const int i = cmb_field_->currentIndex();
        return i >= 0 ? QString::fromStdString(fields_[static_cast<size_t>(i)].first) : QString();
    }
    // In this order, so the restored byte fits the restored label's range.
    void remember(DialogMemory& mem, const QString& byte_key = "group_byte") {
        mem.bind(cmb_field_, "group_field");
        mem.bind(sp_byte_, byte_key);
        mem.bind(cmb_bit_, "group_bit");
    }

private:
    static constexpr int32_t kMaxTracesToCount = 1'000'000;

    void countGroups(const GroupBy& g, int64_t& n0, int64_t& n1) const {
        n0 = n1 = 0;
        for (int32_t t = 0; t < file_->header().num_traces; t++) {
            const int group = g.groupOf(file_->readData(t));
            if (group == 0) n0++;
            else if (group == 1) n1++;
        }
    }
    void syncField() {
        const int i = cmb_field_->currentIndex();
        if (i >= 0) {
            const int len = fields_[static_cast<size_t>(i)].second.length;
            sp_byte_->setRange(0, len - 1);
            lbl_byte_->setVisible(len > 1);
            sp_byte_->setVisible(len > 1);
        }
        // Zero or not only makes sense for a flag: on a random byte nearly
        // every trace lands in group 1.
        if (lbl_counts_ && cmb_bit_->currentIndex() == 0) {
            int64_t n0, n1;
            countGroups(GroupBy(byteIndex()), n0, n1);
            if (std::min(n0, n1) * 10 < n0 + n1) cmb_bit_->setCurrentIndex(1);
        }
        updateCounts();
    }
    void updateCounts() {
        sp_byte_->setEnabled(!scanAll() || fields_.empty());
        if (!lbl_counts_) return;
        if (scanAll()) {
            lbl_counts_->setText(QString("A 1st-order t-test on each of the %1 bits, all in one window.")
                                     .arg(scanBytes() * 8));
            return;
        }
        int64_t n0, n1;
        countGroups(groupBy(), n0, n1);
        lbl_counts_->setText(QString("Of all traces: group 0 has %1, group 1 has %2.%3").arg(n0).arg(n1)
            .arg(n0 == 0 || n1 == 0 ? QString(" One group is empty: this never changes, pick another.") : QString()));
    }

    std::shared_ptr<TrsFile> file_;
    bool with_bit_;
    std::vector<std::pair<std::string, TrsTraceParam>> fields_;
    QComboBox* cmb_field_ = nullptr;
    QComboBox* cmb_bit_   = nullptr;
    QLabel*    lbl_byte_  = nullptr;
    QLabel*    lbl_counts_ = nullptr;
    QSpinBox*  sp_byte_   = nullptr;
};

// For the dialogs that need per-trace data when a file has none.
inline QString noDataBytesText(const TrsFile& f) {
    return QString::fromStdString(f.path()).endsWith(".npy", Qt::CaseInsensitive)
        ? QString("This file has no per-trace data bytes.\n"
                  "To give a .npy labels, put them next to it in labels.npz and open it again.")
        : QString("This TRS file has no per-trace data bytes.");
}

// Physical axis metadata from a TRS header, for figure export: seconds per
// sample and value scale, when the file carries them (SCALE_X / SCALE_Y,
// usually with LABEL_X "s" / LABEL_Y "V"; absent tags read as 1.0).
inline double fileSampleInterval(const TrsHeader& h) {
    return (!h.label_x.empty() || h.scale_x != 1.0f) && h.scale_x > 0 ? static_cast<double>(h.scale_x) : 0.0;
}
inline double fileValueScale(const TrsHeader& h) {
    return (!h.label_y.empty() || h.scale_y != 1.0f) && h.scale_y > 0 ? static_cast<double>(h.scale_y) : 0.0;
}
inline QString gigabytes(int64_t bytes) {
    return QString("%1 GB").arg(static_cast<double>(bytes) / (1024.0 * 1024 * 1024), 0, 'f', 1);
}

// Before a run that needs about `bytes`, compared with the memory free now:
// silent below half of it, a question up to 90 %, and a refusal above —
// running out takes the whole app down, with the work in every other tab.
// `what` names the run ("The t-test"); `advice` says how to need less.
inline bool confirmMemory(QWidget* parent, int64_t bytes, const QString& what,
                          const QString& advice = QString(
                              "A narrower sample range, fewer traces, or a Window Resample "
                              "step in the pipeline needs less."))
{
    const int64_t avail = memoryAvailableBytes();
    if (avail <= 0) {   // unknown: ask above a fixed size, as before
        if (bytes <= 2LL * 1024 * 1024 * 1024) return true;
        return QMessageBox::warning(parent, "Memory",
                   QString("%1 will need about %2.\n\n%3\n\nContinue?")
                       .arg(what, gigabytes(bytes), advice),
                   QMessageBox::Yes | QMessageBox::No) == QMessageBox::Yes;
    }
    if (bytes <= avail / 2) return true;
    if (bytes > avail / 10 * 9) {
        QMessageBox::warning(parent, "Not enough memory",
            QString("%1 would need about %2, but only %3 is free.\n\n%4")
                .arg(what, gigabytes(bytes), gigabytes(avail), advice));
        return false;
    }
    return QMessageBox::warning(parent, "Memory",
               QString("%1 will need about %2 of the %3 free.\n\n%4\n\nContinue?")
                   .arg(what, gigabytes(bytes), gigabytes(avail), advice),
               QMessageBox::Yes | QMessageBox::No) == QMessageBox::Yes;
}

// A modal progress dialog for work done on the GUI thread. fn() is the
// progress callback the core functions take: (done, total), false to cancel.
// A Cancel is kept even when it arrives on the last step.
class ModalProgress {
public:
    ModalProgress(QWidget* parent, const QString& label, int min_ms = 400,
                  const QString& cancel_text = "Cancel")
        : dlg_(label, cancel_text, 0, 1, parent) {
        dlg_.setWindowModality(Qt::WindowModal);
        dlg_.setMinimumDuration(min_ms);
        dlg_.setAutoReset(false);
    }
    // Called per trace, so it repaints and handles events at most every
    // 50 ms (and at the end): a loop of fast traces would otherwise spend
    // more time in processEvents() than in its work.
    bool report(int64_t done, int64_t total) {
        const bool finished = done >= total;
        if (!finished && since_.isValid() && since_.elapsed() < 50) return !cancelled_;
        since_.start();
        dlg_.setMaximum(static_cast<int>(std::clamp<int64_t>(total, 1, INT32_MAX)));
        dlg_.setValue(static_cast<int>(std::clamp<int64_t>(done, 0, INT32_MAX)));
        QApplication::processEvents();
        cancelled_ |= dlg_.wasCanceled();
        if (finished) dlg_.reset();   // finished: hide it
        return !cancelled_;
    }
    auto fn() { return [this](auto done, auto total) { return report(done, total); }; }
    bool cancelled() const { return cancelled_; }
    QProgressDialog& dialog() { return dlg_; }

private:
    QProgressDialog dlg_;
    QElapsedTimer since_;
    bool cancelled_ = false;
};

// A table's visible text as CSV (RFC 4180: a cell with the separator, a
// quote or a line break is quoted, quotes doubled), the header first. With
// sep = '\t' it pastes into a spreadsheet or notes as columns.
inline QString tableToCsv(const QTableWidget* t, bool header = true, QChar sep = ',') {
    auto cell = [sep](QString v) {
        if (v.contains(sep) || v.contains('"') || v.contains('\n') || v.contains('\r'))
            v = '"' + v.replace('"', "\"\"") + '"';
        return v;
    };
    QStringList lines, cells;
    if (header) {
        for (int c = 0; c < t->columnCount(); c++)
            cells << cell(t->horizontalHeaderItem(c) ? t->horizontalHeaderItem(c)->text() : QString());
        lines << cells.join(sep);
    }
    for (int r = 0; r < t->rowCount(); r++) {
        cells.clear();
        for (int c = 0; c < t->columnCount(); c++) cells << cell(t->item(r, c) ? t->item(r, c)->text() : QString());
        lines << cells.join(sep);
    }
    return lines.join('\n') + '\n';
}

// "Copy" (tab-separated, for pasting into notes) and "Save CSV…" buttons
// for a result table, in `bb`; `recent_key` is the recentDir() kind.
inline void addTableExportButtons(QDialogButtonBox* bb, QTableWidget* t, QWidget* parent,
                                  const QString& recent_key) {
    auto* copy = bb->addButton("Copy", QDialogButtonBox::ActionRole);
    copy->setToolTip("The table, tab-separated, to paste into a spreadsheet or notes.");
    auto* save = bb->addButton("Save CSV…", QDialogButtonBox::ActionRole);
    QObject::connect(copy, &QPushButton::clicked, parent, [t] {
        QApplication::clipboard()->setText(tableToCsv(t, true, '\t'));
    });
    QObject::connect(save, &QPushButton::clicked, parent, [t, parent, recent_key] {
        const QString p = QFileDialog::getSaveFileName(parent, "Save table", recentDir(recent_key) + "/table.csv",
                                                       "CSV files (*.csv);;All files (*)");
        if (p.isEmpty()) return;
        updateRecentDir(recent_key, p);
        QFile f(p);
        if (!f.open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text) ||
            f.write(tableToCsv(t).toUtf8()) < 0)
            QMessageBox::warning(parent, "Save table", "Could not write " + p + ": " + f.errorString());
    });
}

// False, after telling the user, when no trace file is open: the first
// check of every analysis dialog.
inline bool requireFile(const std::shared_ptr<TrsFile>& file, QWidget* parent, const QString& title) {
    if (file) return true;
    QMessageBox::information(parent, title, "No file loaded.");
    return false;
}

// OK and Cancel at the foot of a form dialog, accepting or rejecting `d`;
// ok_text renames OK ("Run SNR").
inline QDialogButtonBox* addOkCancel(QFormLayout* fl, QDialog* d, const QString& ok_text = {}) {
    auto* bb = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    if (!ok_text.isEmpty()) bb->button(QDialogButtonBox::Ok)->setText(ok_text);
    fl->addRow(bb);
    QObject::connect(bb, &QDialogButtonBox::accepted, d, &QDialog::accept);
    QObject::connect(bb, &QDialogButtonBox::rejected, d, &QDialog::reject);
    return bb;
}

// Adds a small "Select All Traces" button after First trace/Count in `fl`,
// wired to set sp_first to 0 and sp_count to n_total in one click — so
// picking "every trace" doesn't mean typing the exact count by hand. Safe
// to call even if sp_count's range doesn't go up to n_total (e.g. an
// alignment-derived cap) — setValue() clamps.
inline void addSelectAllTracesButton(QFormLayout* fl, QSpinBox* sp_first,
                                      QSpinBox* sp_count, int32_t n_total)
{
    auto* btn_all = new QPushButton("Select All Traces");
    btn_all->setToolTip("First trace = 0, Count = every trace in the file.");
    QObject::connect(btn_all, &QPushButton::clicked, sp_count,
        [sp_first, sp_count, n_total]() {
            sp_first->setValue(0);
            sp_count->setValue(n_total);
        });
    fl->addRow(btn_all);
}

// Shows a job's error, unless there is none or the job was cancelled.
inline void reportJobError(QWidget* parent, const QString& title, const QString& err) {
    if (!err.isEmpty() && err != "Cancelled.") QMessageBox::critical(parent, title, err);
}
inline void reportJobError(QWidget* parent, const QString& title, const std::string& err) {
    reportJobError(parent, title, QString::fromStdString(err));
}
// For a job's done callback: true (after reporting the error) when it failed.
//   if (jobFailed(ok, win, "CPA failed", out->err)) return;
template <typename Err>
bool jobFailed(bool ok, QWidget* parent, const QString& title, const Err& err) {
    if (ok) return false;
    reportJobError(parent, title, err);
    return true;
}

// The trace range rows of an analysis dialog: "First trace:", "Count:" (at
// least min_count, all traces to start with) and Select All.
struct TraceRangeFields {
    QSpinBox* first = nullptr;
    QSpinBox* count = nullptr;
};
inline TraceRangeFields addTraceRangeFields(QFormLayout* fl, int n_traces, int min_count = 1) {
    TraceRangeFields r;
    const int n = std::max(1, n_traces);
    r.first = new QSpinBox;
    r.first->setRange(0, std::max(0, n_traces - 1));
    r.count = new QSpinBox;
    r.count->setRange(std::min(min_count, n), n);
    r.count->setValue(n);
    fl->addRow("First trace:", r.first);
    fl->addRow("Count:", r.count);
    addSelectAllTracesButton(fl, r.first, r.count, n_traces);
    return r;
}

// The sample window rows: "First sample:" and "Sample count (0=all):"
// (0, shown as "All": to the end of the trace).
struct SampleRangeFields {
    QSpinBox* first = nullptr;
    QSpinBox* count = nullptr;
};
inline SampleRangeFields addSampleRangeFields(QFormLayout* fl, int64_t num_samples) {
    SampleRangeFields r;
    const int ns = static_cast<int>(std::min<int64_t>(num_samples, INT32_MAX));
    r.first = new QSpinBox;
    r.first->setRange(0, std::max(0, ns - 1));
    r.count = new QSpinBox;
    r.count->setRange(0, ns);
    r.count->setSpecialValueText("All");
    fl->addRow("First sample:", r.first);
    fl->addRow("Sample count (0=all):", r.count);
    return r;
}

// Both of the above in one form; without samples s_first / s_count stay null.
struct RangeFields {
    QSpinBox* first = nullptr;
    QSpinBox* count = nullptr;
    QSpinBox* s_first = nullptr;
    QSpinBox* s_count = nullptr;
};
inline RangeFields addRangeFields(QFormLayout* fl, const TrsHeader& h, int min_count, bool samples = true) {
    RangeFields r;
    const TraceRangeFields t = addTraceRangeFields(fl, h.num_traces, min_count);
    r.first = t.first;
    r.count = t.count;
    if (samples) {
        const SampleRangeFields sr = addSampleRangeFields(fl, h.num_samples);
        r.s_first = sr.first;
        r.s_count = sr.count;
    }
    return r;
}

// How addAlignmentGroup() fits a dialog.
struct AlignmentGroupOptions {
    // What applying the shifts does here; leads the checkbox's tooltip.
    QString purpose;
    // False: a tiled alignment is offered as unavailable (CPA, xcorr).
    bool allow_tiled = true;
    // Offer "Crop to common range" (untiled only; the trace exports).
    bool crop = false;
    // Ticking fills First trace/Count with the aligned traces.
    bool seed_traces = true;
    // If given, ticking (or picking a tile) also fills these with the
    // aligned sample window, one tile's when tiled.
    QSpinBox* s_first = nullptr;
    QSpinBox* s_count = nullptr;
    // The alignment as it is when the fields are filled, for a dialog that
    // outlives the tab state it opened with; default: the one given.
    std::function<TraceAlignment()> current;
};

struct AlignmentGroup {
    QGroupBox* box   = nullptr;
    QCheckBox* apply = nullptr;   // "Apply last alignment shifts": read isChecked() after
    QSpinBox*  tile  = nullptr;   // only when the alignment is tiled
    QCheckBox* crop  = nullptr;   // only with options.crop, untiled
    int32_t tile_index() const { return tile ? tile->value() : 0; }
};

// Adds the "Alignment" group to a dialog: an "Apply last alignment shifts"
// checkbox, a "Tile:" spin box for a tiled alignment and optionally the crop
// checkbox. `al` is the tab's alignment (TraceSource::alignment);
// num_samples the file's samples per trace. The ranges it fills stay
// editable: each trace's shift is looked up by its own index, and traces
// outside the alignment are left out. fl null: the caller places g.box.
AlignmentGroup addAlignmentGroup(QFormLayout* fl, const TraceAlignment& al, int64_t num_samples,
                                 QSpinBox* sp_first, QSpinBox* sp_count,
                                 const AlignmentGroupOptions& opt = {});

// addAlignmentGroup() with the defaults, for the dialogs that only need the
// checkbox and the tile.
inline QCheckBox* addAlignmentRows(QFormLayout* fl, const TraceAlignment& al, int64_t num_samples,
                                   QSpinBox* sp_first, QSpinBox* sp_count,
                                   QSpinBox** sp_tile_out = nullptr) {
    const AlignmentGroup g = addAlignmentGroup(fl, al, num_samples, sp_first, sp_count);
    if (sp_tile_out) *sp_tile_out = g.tile;
    return g.apply;
}

// What a split is, for result titles: "lam[3] bit 1", "ok", "byte 2 bit 0".
// Empty for the usual flag byte of a file without names.
inline QString groupNote(const TrsHeader& h, const GroupBy& g) {
    QString what;
    for (const auto& [name, p] : h.param_map) {
        if (name == "LEGACY_DATA" || g.byte < p.offset || g.byte >= p.offset + p.length) continue;
        if (name == "ttest") return {};
        what = QString::fromStdString(name);
        if (p.length > 1) what += QString("[%1]").arg(g.byte - p.offset);
        break;
    }
    if (g.mask == 0xFF) return what;
    if (what.isEmpty()) what = QString("byte %1").arg(g.byte);
    int bit = 0;
    while (bit < 7 && !((g.mask >> bit) & 1)) bit++;
    return what + QString(" bit %1").arg(bit);
}

// The window functions by name, in WindowKind order: for every window combo.
inline QStringList windowNameList() {
    QStringList names;
    for (int k = 0; k < kWindowKinds; k++) names << windowName(static_cast<WindowKind>(k));
    return names;
}

// The stages of a pipeline by name: "Abs → Moving Average (8)".
inline QString describePipeline(const std::vector<std::shared_ptr<ITransform>>& pipeline) {
    QStringList names;
    for (const auto& stage : pipeline) names << QString::fromStdString(stage->name());
    return names.join(" → ");
}
