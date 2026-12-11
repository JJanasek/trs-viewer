// Analyze › SNR and Static SNR: their dialogs, jobs and result tabs.
//
// This is also the example of an analysis as a module (docs/modules.md). The
// computation is in the core (inc/snr.h), where trs-cli and the tests reach
// it; this file is the GUI around it, and sees the app only through the
// Workspace (inc/workspace.h). Nothing else in the tree names it: the two
// RegisterAnalysis entries at the end put it in the Analyze menu.

#include "analysis_registry.h"
#include "draw_on_plot.h"
#include "figure_dialog.h"
#include "gui_common.h"
#include "movable_dialog.h"
#include "plot_widget.h"
#include "snr.h"
#include "theme.h"

#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QFormLayout>
#include <QLabel>
#include <QMessageBox>
#include <QPushButton>
#include <QSpinBox>

#include <algorithm>
#include <numeric>

namespace {

// An SNR curve as a filled result tab, with .npy and figure export; `lead`
// (if any) heads the toolbar, the buttons then sit at its right end.
// raw_first: the raw sample of index 0, or -1 when the curve's index isn't a
// raw sample (a pipeline that resamples); dt: seconds per raw sample.
void showSnrTab(Workspace& ws, std::vector<float> snr, const QString& title, int color,
                const QString& y_label, const QString& npy_caption, int64_t raw_first, double dt,
                QWidget* lead = nullptr) {
    QWidget* const win = ws.window();
    auto snr_ptr = std::make_shared<std::vector<float>>(std::move(snr));
    PlotWidget* pw = ws.addResultTab(*snr_ptr, title, themeTraceColor(color), y_label);
    pw->setTraceFilled(0, true);
    pw->setAxisLabels("Sample Index", y_label);
    pw->setThresholds(false, 0.0, 0.0);
    if (raw_first >= 0) pw->setAxisMeta(dt, raw_first);   // the timeline places its strip from it
    pw->resetView();

    auto* btn_exp_npy = new QPushButton("Export .npy…");
    QObject::connect(btn_exp_npy, &QPushButton::clicked, pw, [win, snr_ptr, npy_caption, wsp = &ws]() {
        saveNpyReport(win, wsp->pickSaveFile(win, npy_caption, recentDir("npy"), kNpyFilter), *snr_ptr);
    });
    QWidget* btn_exp_pdf = makeFigureExportButton(pw, win);
    ws.setResultToolbar(lead ? resultBar({lead, nullptr, btn_exp_npy, btn_exp_pdf})
                             : resultBar({btn_exp_npy, btn_exp_pdf, nullptr}));
}

// ---------------------------------------------------------------------------
// SNR  Var(E[T|class]) / E[Var(T|class)], classes from a data byte
// ---------------------------------------------------------------------------
void runSnr(Workspace& ws) {
    QWidget* const win = ws.window();
    TraceSource src = ws.activeTraces();
    if (!requireFile(src.file, win, "SNR")) return;
    // Held on its own: src is read again after the dialog.
    const std::shared_ptr<TrsFile> file = src.file;
    const TrsHeader& h = file->header();
    if (h.data_length <= 0) {
        QMessageBox::critical(win, "SNR",
            noDataBytesText(*file) + "\n"
            "SNR requires at least 1 data byte per trace for class labels.");
        return;
    }

    // --- Configuration dialog ---
    QDialog cfg(win);
    cfg.setWindowTitle("SNR — configuration");
    auto* fl       = new QFormLayout(&cfg);

    const RangeFields range = addRangeFields(fl, h, 2);
    QSpinBox* sp_first = range.first;
    QSpinBox* sp_count = range.count;
    QSpinBox* sp_s_first = range.s_first;
    QSpinBox* sp_s_count = range.s_count;
    // "Draw on plot": drag the sample range on the main plot (raw samples, as the boxes).
    fl->addRow(makeDrawOnPlotButton(ws, &cfg, file,
        "Drag the region on the main plot — releasing the mouse sets First sample and Count.",
        [s_first = range.s_first, s_count = range.s_count](int64_t a, int64_t b) {
            s_first->setValue(static_cast<int>(a));
            s_count->setValue(static_cast<int>(std::max<int64_t>(1, b - a)));
        }));
    QSpinBox* sp_tile = nullptr;
    QCheckBox* chk_align = addAlignmentRows(fl, src.alignment, h.num_samples, sp_first, sp_count, &sp_tile);

    auto* picker = new GroupPicker(file, false);
    picker->setToolTip("Data byte used to derive the class label.");
    fl->addRow("Data byte:", picker);

    auto* cmb_mode = new QComboBox;
    cmb_mode->addItem("Raw byte value  (256 classes, 0–255)");
    cmb_mode->addItem("Hamming weight  (9 classes, 0–8)");
    cmb_mode->addItem("AES S-box output  (256 classes)");
    cmb_mode->addItem("AES S-box output — Hamming weight  (9 classes)");
    fl->addRow("Class mode:", cmb_mode);

    auto* sp_key = new QSpinBox;
    sp_key->setRange(0, 255);
    sp_key->setValue(0);
    sp_key->setEnabled(false);
    sp_key->setToolTip("Key byte hypothesis used as XOR input to the S-box.");
    fl->addRow("Key byte hypothesis:", sp_key);

    QObject::connect(cmb_mode, QOverload<int>::of(&QComboBox::currentIndexChanged), [=](int idx) {
        sp_key->setEnabled(idx == 2 || idx == 3);
    });

    DialogMemory mem("snr");
    picker->remember(mem, "data_byte");
    mem.bind(cmb_mode, "class_mode");
    mem.bind(sp_key, "key_byte");

    addOkCancel(fl, &cfg, "Run SNR");
    mem.restore();
    // Shown non-modal (the plot takes the drawing). A job finishing or a tab
    // switch meanwhile can make another tab the active one: carry on with the
    // file the dialog was opened for.
    if (execMovable(cfg) != QDialog::Accepted || !ws.returnToFile(file, win)) return;
    src = ws.activeTraces();   // the pipeline and alignment as they are now
    mem.save();
    const ShiftedReads reads = src.alignment.reads(chk_align->isChecked(), sp_tile ? sp_tile->value() : 0,
                                                   h.num_samples);

    const int32_t first    = sp_first->value();
    const int32_t count    = sp_count->value();
    const int32_t byte_idx = picker->byteIndex();
    const int     mode     = cmb_mode->currentIndex();
    const uint8_t key_byte = static_cast<uint8_t>(sp_key->value());
    const bool    use_hw   = (mode == 1 || mode == 3);
    const bool    use_sbox = (mode == 2 || mode == 3);
    const int32_t n_classes = use_hw ? 9 : 256;

    const int64_t eff_first_sample = sp_s_first->value();
    const int64_t eff_n_samples    = sp_s_count->value();
    const int64_t raw_ns = rawWindowLength(h.num_samples, eff_first_sample, eff_n_samples);

    const int64_t effective_samples = processedCountForRaw(src.pipeline, raw_ns);

    // Memory warning: n_classes * 2 * effective_samples * sizeof(double)
    int64_t mem_bytes = static_cast<int64_t>(n_classes) * 2LL
                      * effective_samples * static_cast<int64_t>(sizeof(double));
    if (!confirmMemory(win, mem_bytes, "The SNR",
                       "Fewer classes (Hamming weight instead of byte value), a narrower "
                       "sample range or a Window Resample step in the pipeline need less."))
        return;

    // Captured now, on the GUI thread: the file by shared_ptr so closing win
    // tab can't unmap it mid-run, and the pipeline as clones so later edits
    // don't change what win run sees.
    const std::shared_ptr<TrsFile> job_file = src.file;
    const std::vector<std::shared_ptr<ITransform>> job_pipeline = clonePipeline(src.pipeline);

    struct SNROut {
        std::vector<float> snr;
        int64_t total = 0;
        int32_t skipped = 0;
        std::string err;
    };
    auto out = std::make_shared<SNROut>();
    const QString job_title = QString("SNR — %1 (%2 traces)")
                                  .arg(src.name).arg(count);

    ws.submitJob(job_title,
        [=](JobContext& ctx) {
            return computeSNR(job_file.get(), job_pipeline, first, count,
                                   eff_first_sample, raw_ns, effective_samples,
                                   byte_idx, use_hw, use_sbox, key_byte, n_classes,
                                   ctx.progressFn(),
                                   out->snr, out->total, out->skipped, out->err, reads);
        },
        [=, &ws](bool ok) {
            if (jobFailed(ok, win, "SNR failed", out->err)) return;
            if (out->skipped > 0)
                QMessageBox::warning(win, "SNR",
                    QString("%1 traces skipped (data byte out of range, or samples unreadable).").arg(out->skipped));

            // --- Result tab ---
            QString mode_str;
            if      (mode == 0) mode_str = "raw byte";
            else if (mode == 1) mode_str = "HW(byte)";
            else if (mode == 2) mode_str = QString("SBox(byte⊕0x%1)").arg(key_byte, 2, 16, QChar('0'));
            else                mode_str = QString("HW(SBox(byte⊕0x%1))").arg(key_byte, 2, 16, QChar('0'));
            QString tab_title = QString("SNR — %1 traces, %2 (%3 classes)")
                                    .arg(out->total)
                                    .arg(mode_str)
                                    .arg(n_classes);
            showSnrTab(ws, std::move(out->snr), tab_title, 1, "SNR", "Export SNR as NumPy",
                       keepsSamplePositions(job_pipeline) ? eff_first_sample : -1,
                       fileSampleInterval(job_file->header()));
        });
}

// ---------------------------------------------------------------------------
// Static SNR  |μ[s] / σ[s]|
// Run the same operation N times; σ is purely electronic/thermal noise.
// ---------------------------------------------------------------------------
void runStaticSnr(Workspace& ws) {
    QWidget* const win = ws.window();
    TraceSource src = ws.activeTraces();
    if (!requireFile(src.file, win, "Static SNR")) return;
    // Held on its own: src is read again after the dialog.
    const std::shared_ptr<TrsFile> file = src.file;
    const TrsHeader& h = file->header();

    // --- Configuration dialog ---
    QDialog cfg(win);
    cfg.setWindowTitle("Static SNR |μ/σ| — configuration");
    auto* fl = new QFormLayout(&cfg);

    const RangeFields range = addRangeFields(fl, h, 2);
    QSpinBox* sp_first = range.first;
    QSpinBox* sp_count = range.count;
    QSpinBox* sp_s_first = range.s_first;
    QSpinBox* sp_s_count = range.s_count;
    // "Draw on plot": drag the sample range on the main plot (raw samples, as the boxes).
    fl->addRow(makeDrawOnPlotButton(ws, &cfg, file,
        "Drag the region on the main plot — releasing the mouse sets First sample and Count.",
        [s_first = range.s_first, s_count = range.s_count](int64_t a, int64_t b) {
            s_first->setValue(static_cast<int>(a));
            s_count->setValue(static_cast<int>(std::max<int64_t>(1, b - a)));
        }));
    QSpinBox* sp_tile = nullptr;
    QCheckBox* chk_align = addAlignmentRows(fl, src.alignment, h.num_samples, sp_first, sp_count, &sp_tile);

    addOkCancel(fl, &cfg, "Run Static SNR");
    // Shown non-modal (the plot takes the drawing). A job finishing or a tab
    // switch meanwhile can make another tab the active one: carry on with the
    // file the dialog was opened for.
    if (execMovable(cfg) != QDialog::Accepted || !ws.returnToFile(file, win)) return;
    src = ws.activeTraces();   // the pipeline and alignment as they are now
    const ShiftedReads reads = src.alignment.reads(chk_align->isChecked(), sp_tile ? sp_tile->value() : 0,
                                                   h.num_samples);

    const int32_t first = sp_first->value();
    const int32_t count = sp_count->value();
    const int64_t eff_first_sample = sp_s_first->value();
    const int64_t eff_n_samples    = sp_s_count->value();
    const int64_t raw_ns = rawWindowLength(h.num_samples, eff_first_sample, eff_n_samples);

    const int64_t effective_samples = processedCountForRaw(src.pipeline, raw_ns);

    // Two sums per sample, the trace being read, and the curve shown.
    if (!confirmMemory(win, effective_samples * (2 * 8 + 3 * 4) + raw_ns * 4, "The static SNR"))
        return;

    const std::shared_ptr<TrsFile> job_file = src.file;
    const std::vector<std::shared_ptr<ITransform>> job_pipeline = clonePipeline(src.pipeline);

    struct StaticSNROut { std::vector<float> snr; int64_t total = 0; std::string err; };
    auto out = std::make_shared<StaticSNROut>();
    const QString job_title = QString("Static SNR — %1 (%2 traces)")
                                  .arg(src.name).arg(count);

    ws.submitJob(job_title,
        [=](JobContext& ctx) {
            return computeStaticSNR(job_file.get(), job_pipeline, first, count,
                                         eff_first_sample, raw_ns, effective_samples,
                                         ctx.progressFn(),
                                         out->snr, out->total, out->err, reads);
        },
        [=, &ws](bool ok) {
            if (jobFailed(ok, win, "Static SNR", out->err)) return;

            // --- Result window ---
            if (out->snr.empty()) return;
            float snr_min = *std::min_element(out->snr.begin(), out->snr.end());
            float snr_max = *std::max_element(out->snr.begin(), out->snr.end());
            double snr_sum = std::accumulate(out->snr.begin(), out->snr.end(), 0.0);
            float snr_avg = out->snr.empty() ? 0.f : static_cast<float>(snr_sum / out->snr.size());

            QString tab_title = QString("Static SNR |μ/σ| — %1 traces").arg(out->total);
            auto* lbl_stats = new QLabel(
                QString("Min: <b>%1</b>  Max: <b>%2</b>  Avg: <b>%3</b>")
                    .arg(static_cast<double>(snr_min), 0, 'f', 4)
                    .arg(static_cast<double>(snr_max), 0, 'f', 4)
                    .arg(static_cast<double>(snr_avg), 0, 'f', 4));
            lbl_stats->setTextFormat(Qt::RichText);
            showSnrTab(ws, std::move(out->snr), tab_title, 0, "|μ/σ|", "Export static SNR as NumPy",
                       keepsSamplePositions(job_pipeline) ? eff_first_sample : -1,
                       fileSampleInterval(job_file->header()), lbl_stats);
        });
}

const RegisterAnalysis reg_snr([] {
    AnalysisInfo a;
    a.id        = "snr";
    a.menu_text = "&SNR…";
    a.tooltip   = "Signal-to-noise ratio per sample, with classes from a label (byte value, Hamming weight, AES S-box out).";
    a.order     = 100;
    a.run       = runSnr;
    return a;
}());

const RegisterAnalysis reg_static_snr([] {
    AnalysisInfo a;
    a.id        = "static_snr";
    a.menu_text = "Static SN&R |μ/σ|…";
    a.tooltip   = "|mean / standard deviation| per sample: where the traces are stable, without labels.";
    a.order     = 110;
    a.run       = runStaticSnr;
    return a;
}());

}  // namespace
