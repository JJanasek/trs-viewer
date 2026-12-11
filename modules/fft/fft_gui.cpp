// Analyze › FFT Spectrum: the dialog, the jobs, the result tab, and the tools
// on its toolbar: Detect spectral lines, and Remove frequencies (inverse FFT
// without chosen bands, or the bands as a Spectral Excise pipeline stage).

#include "align.h"
#include "analysis_registry.h"
#include "fft_spectrum.h"
#include "file_format.h"
#include "figure_dialog.h"
#include "freq_entry.h"
#include "draw_on_plot.h"
#include "gui_common.h"
#include "transform_registry.h"   // pipelineConfig
#include "movable_dialog.h"
#include "plot_widget.h"
#include "spectral.h"
#include "theme.h"
#include "ttest_run.h"

#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDoubleSpinBox>
#include <QFileInfo>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QMessageBox>
#include <QPointer>
#include <QPushButton>
#include <QRadioButton>
#include <QSpinBox>
#include <QTableWidget>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <complex>
#include <numeric>

#include <unsupported/Eigen/FFT>

namespace {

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

void showFftResult(Workspace& ws, std::shared_ptr<FftResultInfo> info);

// Bands are fractions of Nyquist of the spectrum's processed traces: before
// adding them to its file's pipeline, that file's tab must be the active one
// and its pipeline the one the spectrum was taken with.
bool returnToSpectrumSource(Workspace& ws, QWidget* parent, const FftResultInfo& info) {
    if (!info.file || !ws.activateTraceTab(info.file)) {
        QMessageBox::information(parent, "Remove frequencies",
                                 "The trace file this spectrum came from is no longer open.");
        return false;
    }
    if (pipelineConfig(ws.activeTraces().pipeline) != pipelineConfig(info.pipeline)) {
        QMessageBox::information(parent, "Remove frequencies",
            "The pipeline of the file has changed since this spectrum was taken, so its "
            "frequencies no longer match. Take the FFT again.");
        return false;
    }
    return true;
}

void showRemoveFrequenciesDialog(Workspace& ws, PlotWidget* pw, std::shared_ptr<const FftResultInfo> info);

// Each trace of the spectrum's range as its own magnitude spectrum, in a new
// TRS file (data bytes and labels kept) opened as a trace tab: CPA, t-test,
// SNR and the rest then run on the spectra. The same traces, sample window,
// pipeline, shifts and window function as the spectrum; one FFT per trace of
// the window's own length (no zero padding), magnitude (not dB).
void saveSpectraAsTraces(Workspace& ws, QWidget* parent, const FftResultInfo& info) {
    if (!info.file) return;
    const FileFormatInfo* fmt = FileFormatRegistry::instance().find("trs");
    if (!fmt || !fmt->create) {
        QMessageBox::critical(parent, "Spectra as traces", "This build can't write TRS files.");
        return;
    }
    auto pipeline = clonePipeline(info.pipeline);
    pipeline.push_back(std::make_shared<FFTMagnitudeTransform>(static_cast<WindowKind>(info.window_mode)));
    const int64_t bins = processedCountForRaw(pipeline, info.raw_ns);
    const QString base = QFileInfo(QString::fromStdString(info.file->path())).completeBaseName();
    QString path = ws.pickSaveFile(parent,
        QString("Save %1 spectra of %2 bins as traces").arg(info.count).arg(bins),
        recentDir("trs") + "/" + base + QString("_fft_%1_%2.trs").arg(info.s_first).arg(info.raw_ns),
        "TRS files (*.trs)");
    if (path.isEmpty()) return;
    if (!path.endsWith(".trs", Qt::CaseInsensitive)) path += ".trs";
    updateRecentDir("trs", path);

    TraceExportRange range;
    range.first_trace        = info.first;
    range.count              = info.count;
    range.shifts             = info.shifts;        // only the average-trace spectrum takes them
    range.shifts_first_trace = info.shifts_first;
    range.first_sample       = info.s_first;
    range.num_samples        = info.raw_ns;
    range.read_lo            = info.read_lo;
    range.read_hi            = info.read_hi;
    range.float_samples      = true;   // spectra don't fit an int8/int16 capture's coding
    QString err, note;
    int32_t n_written = 0;
    {
        ModalProgress prog(parent, "Writing the spectra…");
        if (!exportTracesWith(*fmt, path, info.file.get(), range, pipeline, prog.fn(), err, &n_written, &note)) {
            if (err != kExportCancelled) QMessageBox::critical(parent, "Spectra as traces", err);
            return;
        }
    }
    ws.openTracePath(path);
    ws.showStatus(QString("%1 spectra of %2 bins (%3 window) written to %4%5")
                      .arg(n_written).arg(bins).arg(info.window_name, QFileInfo(path).fileName(),
                                                    note.isEmpty() ? QString() : " — " + note),
                  10000);
}

// ---------------------------------------------------------------------------
// Spectral line detection over an averaged spectrum.
//
// Launched from the FFT result window. The order matters and the UI enforces
// it: detect first, look at what came back, then excise. Notching an assumed
// harmonic comb without measuring is how you delete the leakage you were
// hunting — the literature is explicit that side-channel leakage is not
// confined to clock harmonics, and that non-harmonic frequencies routinely
// carry more of it than the harmonics do.
// ---------------------------------------------------------------------------
void showSpectralLineDialog(Workspace& ws, QWidget* parent, PlotWidget* pw,
                                         std::shared_ptr<std::vector<float>> spec,
                                         bool spec_is_db, int64_t fft_in_n,
                                         double fs_hz, std::shared_ptr<const FftResultInfo> source)
{
    Workspace* const wsp = &ws;
    if (!spec || spec->size() < 8) {
        QMessageBox::information(parent, "Spectral lines",
                                  "Spectrum too short to analyse.");
        return;
    }
    const int64_t n_bins = static_cast<int64_t>(spec->size());

    auto* d = new QDialog(parent);
    d->setAttribute(Qt::WA_DeleteOnClose);
    d->setWindowTitle("Spectral lines");
    d->resize(820, 620);
    auto* vl = new QVBoxLayout(d);

    auto* blurb = new QLabel(
        "A line is flagged when it stands above the <i>local</i> median floor "
        "by more than the excess threshold <b>and</b> is narrower than the "
        "width limit. The width limit is what separates interference from "
        "signal: a carrier is a few bins wide on a smooth floor, whereas real "
        "leakage is broadband and moves the floor itself. Both can be tall.");
    blurb->setWordWrap(true);
    vl->addWidget(blurb);

    // --- Detection parameters --------------------------------------------
    auto* form = new QFormLayout;
    vl->addLayout(form);

    auto* sp_win = new QSpinBox;
    sp_win->setRange(5, 8191);
    sp_win->setSingleStep(32);
    sp_win->setValue(static_cast<int>(std::min<int64_t>(257, std::max<int64_t>(5, n_bins / 8))));
    sp_win->setToolTip(
        "Width of the running-median window that estimates the noise floor, in "
        "bins. Must be comfortably wider than any line you want to find — a "
        "line wide enough to fill this window pulls its own baseline up and "
        "disappears — but narrower than real structure in the floor.");
    form->addRow("Baseline window (bins):", sp_win);

    auto* sp_exc = new QDoubleSpinBox;
    sp_exc->setRange(0.5, 120.0);
    sp_exc->setDecimals(1);
    sp_exc->setValue(6.0);
    sp_exc->setToolTip("How far above the local floor a peak must stand to count.");
    form->addRow("Min excess (dB):", sp_exc);

    auto* sp_wid = new QSpinBox;
    sp_wid->setRange(1, 4096);
    sp_wid->setValue(24);
    sp_wid->setToolTip(
        "Peaks wider than this are treated as broadband features and ignored. "
        "This is the guard that stops the detector — and anything you excise on "
        "its advice — from eating genuine leakage.");
    form->addRow("Max width (bins):", sp_wid);

    auto* sp_min = new QSpinBox;
    sp_min->setRange(0, static_cast<int>(std::min<int64_t>(n_bins - 1, INT_MAX)));
    sp_min->setValue(static_cast<int>(std::min<int64_t>(2, n_bins - 1)));
    sp_min->setToolTip("Bins below this are skipped. The first few carry trace "
                        "offset and drift, which are not lines in any useful sense.");
    form->addRow("Ignore bins below:", sp_min);

    auto* chk_base = new QCheckBox("Overlay the estimated noise floor on the plot");
    chk_base->setChecked(true);
    chk_base->setToolTip("Seeing the baseline the detector worked from is how you "
                          "tell a sensible excess threshold from a silly one.");
    form->addRow("", chk_base);

    // --- Results ----------------------------------------------------------
    auto* tbl = new QTableWidget(0, 5);
    tbl->setHorizontalHeaderLabels({"", "Frequency", "Bin", "Excess (dB)", "Width (bins)"});
    tbl->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    tbl->horizontalHeader()->setSectionResizeMode(0, QHeaderView::ResizeToContents);
    tbl->setSelectionBehavior(QAbstractItemView::SelectRows);
    tbl->setEditTriggers(QAbstractItemView::NoEditTriggers);
    tbl->setSortingEnabled(false);
    vl->addWidget(tbl, 1);

    auto* status = new QLabel("Press Detect to analyse the spectrum.");
    status->setWordWrap(true);
    vl->addWidget(status);

    auto lines = std::make_shared<std::vector<SpectralLine>>();
    // Where this dialog's noise-floor overlay sits in its plot's trace list,
    // so a re-detect replaces it instead of stacking another copy (-1: none).
    // Per dialog: each FFT tab can have its own.
    auto baseline_marker = std::make_shared<int>(-1);

    // A spectrum in dB and one in linear magnitude need different excess
    // arithmetic; the detector is told which it got rather than guessing.
    auto run = [=]() {
        LineDetectParams prm;
        prm.baseline_window = sp_win->value();
        prm.min_excess_db   = static_cast<float>(sp_exc->value());
        prm.max_width_bins  = sp_wid->value();
        prm.min_bin         = sp_min->value();
        prm.input_is_db     = spec_is_db;

        std::vector<float> baseline;
        std::string err;
        if (!detectSpectralLines(*spec, prm, *lines, &baseline, err)) {
            status->setText(QString("<span style='color:%1'>%2</span>")
                                .arg(currentTheme().danger.name(),
                                     QString::fromStdString(err).toHtmlEscaped()));
            return;
        }

        tbl->setRowCount(static_cast<int>(lines->size()));
        for (int i = 0; i < static_cast<int>(lines->size()); ++i) {
            const SpectralLine& ln = (*lines)[static_cast<size_t>(i)];

            auto* chk = new QTableWidgetItem();
            chk->setFlags(Qt::ItemIsUserCheckable | Qt::ItemIsEnabled | Qt::ItemIsSelectable);
            chk->setCheckState(Qt::Checked);
            tbl->setItem(i, 0, chk);

            QString freq = QString("bin %1").arg(ln.bin);
            if (fs_hz > 0.0) {
                const double hz = binToHz(ln.bin, fft_in_n, fs_hz);
                if      (hz >= 1e9) freq = QString("%1 GHz").arg(hz / 1e9, 0, 'f', 6);
                else if (hz >= 1e6) freq = QString("%1 MHz").arg(hz / 1e6, 0, 'f', 4);
                else if (hz >= 1e3) freq = QString("%1 kHz").arg(hz / 1e3, 0, 'f', 3);
                else                freq = QString("%1 Hz").arg(hz, 0, 'f', 2);
            }
            tbl->setItem(i, 1, new QTableWidgetItem(freq));
            tbl->setItem(i, 2, new QTableWidgetItem(QString::number(ln.bin)));
            tbl->setItem(i, 3, new QTableWidgetItem(QString::number(ln.excess_db, 'f', 1)));
            tbl->setItem(i, 4, new QTableWidgetItem(QString::number(ln.widthBins())));
        }

        // Mark every detected line's extent on the spectrum plot. The plot's
        // x-axis is in bins here, which is exactly the marker unit.
        std::vector<std::pair<int64_t, int64_t>> marks;
        marks.reserve(lines->size());
        for (const auto& ln : *lines) marks.emplace_back(ln.lo_bin, ln.hi_bin + 1);
        pw->setMatchMarkers(marks);

        if (chk_base->isChecked()) {
            // Trace 0 is the spectrum itself; re-adding the baseline each run
            // would stack copies, so the previous one is dropped first.
            pw->removeTracesFrom(*baseline_marker);
            auto base_ptr = std::make_shared<std::vector<float>>(std::move(baseline));
            *baseline_marker = pw->traceCount();
            pw->addTrace(base_ptr, currentTheme().muted, "Noise floor");
        }

        if (lines->empty()) {
            status->setText(
                "No narrowband lines found. Either the capture is clean, or the "
                "thresholds are too strict — try a lower excess or a wider "
                "baseline window.");
        } else {
            status->setText(QString(
                "<b>%1 line%2 found</b>, strongest first. Everything checked "
                "below is what \"Excise checked\" will remove. The band list is "
                "in <i>pipeline-processed</i> frequency units, matching this "
                "spectrum, so the excision stage belongs at the end of the "
                "pipeline — which is where Add puts it.")
                .arg(lines->size()).arg(lines->size() == 1 ? "" : "s"));
        }
    };

    auto* btn_run    = new QPushButton("Detect");
    auto* btn_excise = new QPushButton("Excise checked…");
    auto* btn_none   = new QPushButton("Uncheck all");
    auto* btn_close  = new QPushButton("Close");
    btn_run->setDefault(true);
    btn_run->setProperty("primary", true);

    QObject::connect(btn_run, &QPushButton::clicked, d, run);
    QObject::connect(btn_none, &QPushButton::clicked, d, [tbl]() {
        for (int i = 0; i < tbl->rowCount(); ++i)
            if (auto* it = tbl->item(i, 0)) it->setCheckState(Qt::Unchecked);
    });
    QObject::connect(btn_close, &QPushButton::clicked, d, &QDialog::close);

    QObject::connect(btn_excise, &QPushButton::clicked, d, [=]() {
        std::vector<SpectralBand> bands;
        for (int i = 0; i < tbl->rowCount() &&
                        i < static_cast<int>(lines->size()); ++i) {
            auto* it = tbl->item(i, 0);
            if (!it || it->checkState() != Qt::Checked) continue;
            const SpectralLine& ln = (*lines)[static_cast<size_t>(i)];

            // Bin -> fraction of Nyquist. The last bin *is* Nyquist, so the
            // divisor is n_bins-1. Half-width comes from the line's measured
            // extent plus a one-bin margin, because an interferer that does
            // not sit exactly on a bin has sinc skirts reaching past where its
            // excess fell below the detection threshold.
            const double centre = normalizedOfBin(static_cast<double>(ln.bin), fft_in_n);
            const double half   =
                normalizedOfBin(static_cast<double>(ln.hi_bin - ln.lo_bin) / 2.0 + 1.0, fft_in_n);
            bands.push_back(SpectralBand{centre, std::max(half, normalizedOfBin(1.0, fft_in_n))});
        }
        if (bands.empty()) {
            QMessageBox::information(d, "Excise", "Nothing is checked.");
            return;
        }
        if (!returnToSpectrumSource(*wsp, d, *source)) return;
        // Hand them to the normal excision dialog rather than applying blind:
        // the user still gets to see, widen, trim or extend the band list, and
        // to pick the phase mode.
        wsp->addStageWithEditor("spectral_excise",
                {{"bands", QString::fromStdString(encodeSpectralBands(bands))}});
    });

    auto* hl = new QHBoxLayout;
    hl->addWidget(btn_run);
    hl->addWidget(btn_excise);
    hl->addWidget(btn_none);
    hl->addStretch();
    hl->addWidget(btn_close);
    vl->addLayout(hl);

    // Clean the overlay up on close — leaving amber markers and a stray
    // baseline trace on someone's spectrum after the dialog is gone is
    // confusing, and the markers mean nothing without the table.
    QObject::connect(d, &QDialog::finished, d, [pw, baseline_marker](int) {
        pw->clearMatchMarkers();
        pw->removeTracesFrom(*baseline_marker);
        *baseline_marker = -1;
    });

    run();          // detect once up front with the defaults
    d->show();
}

// ---------------------------------------------------------------------------
// FFT Spectrum
// ---------------------------------------------------------------------------

void runFft(Workspace& ws) {
    Workspace* const wsp = &ws;      // by value into the dialog's lambdas
    QWidget* const win = ws.window();
    // One snapshot of the file for the dialog's controls (each activeTraces()
    // copies the pipeline and the alignment).
    const TraceSource src0 = wsp->activeTraces();
    if (!requireFile(src0.file, win, "FFT")) return;
    // A non-modal dialog: by the time a button here is pressed another tab
    // may be active. Its actions go back to this file first (returnToFile).
    const std::shared_ptr<TrsFile> dlg_file = src0.file;
    const TrsHeader& h = dlg_file->header();

    // --- Configuration dialog ---
    // Non-modal (unlike most of this app's simple config dialogs) — same
    // reason as showAlignDialog(): "Draw on plot" below needs to interact
    // with the main plot while this dialog stays open, which a modal
    // exec()-shown dialog blocks entirely (that's exactly why the button
    // silently did nothing when this used to be modal). The Ok button's
    // handler below runs the whole computation and only closes this dialog
    // (cfg->accept()) once a result window is actually shown — a failed or
    // cancelled run leaves it open so the user can adjust and retry.
    const int n_total = h.num_traces;
    auto* cfg = new QDialog(win);
    cfg->setAttribute(Qt::WA_DeleteOnClose);
    cfg->setWindowTitle("FFT Spectrum — configuration");
    auto* fl = new QFormLayout(cfg);

    const RangeFields range = addRangeFields(fl, h, 1);
    QSpinBox* sp_first = range.first;
    QSpinBox* sp_count = range.count;
    QSpinBox* sp_s_first = range.s_first;
    QSpinBox* sp_s_count = range.s_count;

    // "Draw on plot": crop ranges are raw samples, the spin boxes' units.
    fl->addRow(makeDrawOnPlotButton(*wsp, cfg, dlg_file,
        "Switch the main plot to crop-select mode.\n"
        "Drag to mark the region to run the FFT over — releasing the mouse "
        "confirms it immediately, no Enter needed.",
        [=](int64_t s, int64_t e) {
            sp_s_first->setValue(static_cast<int>(s));
            sp_s_count->setValue(static_cast<int>(std::max<int64_t>(1, e - s)));
        }));

    // What the spectrum is of. The average trace keeps only what repeats in
    // every trace at the same place — the operation itself and lines locked
    // to the trigger — and takes one FFT instead of one per trace. The
    // average of the traces' spectra also shows what doesn't line up from
    // trace to trace, such as a free-running radio carrier or converter.
    auto* cmb_source = new QComboBox;
    cmb_source->addItem("The average trace (one FFT)");
    cmb_source->addItem("Each trace, spectra averaged");
    cmb_source->setToolTip(
        "The average trace: average the traces first, then one FFT. Fast, and "
        "noise that differs from trace to trace averages out, so what is left "
        "is what every trace has in common.\n\n"
        "Each trace: one FFT per trace and the average of the spectra. Slower, "
        "but it also shows lines that are not locked to the trigger, which "
        "average out of the average trace.");
    fl->addRow("Spectrum of:", cmb_source);

    // Alignment: the stored shifts (one tile's, when tiled), as in Average
    // Trace. Only the average trace needs them: a magnitude spectrum doesn't
    // depend on where in the window a feature sits.
    const bool has_alignment = src0.alignment.present();
    AlignmentGroupOptions al_opt;
    al_opt.purpose = "Average the traces as aligned, so a jittered feature stays sharp instead of smearing out.";
    al_opt.seed_traces = false;
    const AlignmentGroup al_group = addAlignmentGroup(fl, src0.alignment, h.num_samples, sp_first, sp_count, al_opt);
    QCheckBox* chk_shifts = al_group.apply;
    QSpinBox* sp_tile = al_group.tile;

    auto* cmb_window = new QComboBox;
    cmb_window->addItems(windowNameList());   // index = WindowKind
    cmb_window->setCurrentIndex(1);  // default: Hann
    fl->addRow("Window function:", cmb_window);

    auto* cmb_output = new QComboBox;
    cmb_output->addItem("Magnitude");
    cmb_output->addItem("Magnitude (dB)");
    cmb_output->addItem("Phase (rad)");
    cmb_output->setCurrentIndex(1);  // default: dB — lines and floor both readable
    fl->addRow("Output:", cmb_output);

    // Sample rate: the frequency axis comes from the file's scale_x, but
    // plenty of TRS files (and every .npy) don't carry one, and the axis then
    // shows bin indices. A rate typed here wins over the file's, for the axis
    // only (the FFT itself doesn't change).
    const RateEntry rate = addSampleRateRow(fl, h,
        "This file has no usable sample-rate metadata — the frequency axis shows "
        "plain bin indices unless you set a rate here.");

    auto* chk_pad = new QCheckBox("Zero-pad to next power of 2");
    chk_pad->setToolTip(
        "Pad the selected region with zeros up to the next power-of-two "
        "length before the FFT, instead of running it on the region's own "
        "(usually non-power-of-two) length.\n\n"
        "Zero-padding after windowing doesn't add information — it "
        "interpolates a finer, smoother frequency axis (more bins) without "
        "moving or changing the height of existing peaks, and radix-2 FFTs "
        "of power-of-two lengths run faster than arbitrary-length ones.");
    fl->addRow("", chk_pad);

    auto* chk_envelope = new QCheckBox("Show min/max envelope");
    chk_envelope->setChecked(false);
    fl->addRow("", chk_envelope);

    auto syncSource = [=]() {
        const bool of_mean = cmb_source->currentIndex() == 0;
        al_group.box->setEnabled(of_mean);
        al_group.box->setToolTip(of_mean ? QString()
                                         : QString("Only used for the average trace: a magnitude "
                                                   "spectrum doesn't depend on where in the window "
                                                   "a feature sits."));
        chk_envelope->setEnabled(!of_mean);
        chk_envelope->setToolTip(of_mean ? QString("The average trace has one spectrum, so there "
                                                   "is no per-trace minimum or maximum.")
                                         : QString());
    };
    QObject::connect(cmb_source, QOverload<int>::of(&QComboBox::currentIndexChanged), cfg, syncSource);

    auto mem = std::make_shared<DialogMemory>("fft");
    mem->bind(cmb_source, "source");
    mem->bind(cmb_window, "window_fn");
    // Key renamed when dB became the default, so a "Magnitude" stored by
    // earlier versions doesn't keep overriding it.
    mem->bind(cmb_output, "output_v2");
    mem->bind(chk_pad, "zero_pad");
    mem->bind(chk_envelope, "envelope");
    mem->restore();
    syncSource();

    auto* cfg_bb = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    cfg_bb->button(QDialogButtonBox::Ok)->setText("Run FFT");
    fl->addRow(cfg_bb);
    QObject::connect(cfg_bb, &QDialogButtonBox::rejected, cfg, &QDialog::reject);
    QObject::connect(cfg_bb, &QDialogButtonBox::accepted, cfg, [=]() {
        if (!wsp->returnToFile(dlg_file, cfg)) return;
        mem->save();
        auto info = std::make_shared<FftResultInfo>();
        const TraceSource now = wsp->activeTraces();   // one snapshot for the run
        info->file        = now.file;
        info->pipeline = clonePipeline(now.pipeline);
        info->first       = sp_first->value();
        info->count       = std::min(sp_count->value(), n_total - info->first);
        info->s_first     = sp_s_first->value();
        info->of_mean     = cmb_source->currentIndex() == 0;
        info->window_mode = cmb_window->currentIndex();
        info->window_name = cmb_window->currentText();
        info->out_mode    = cmb_output->currentIndex();
        const int64_t eff_n_samples = sp_s_count->value();
        const bool show_env = !info->of_mean && chk_envelope->isChecked();
        const bool pad_pow2 = chk_pad->isChecked();

        info->raw_ns = rawWindowLength(h.num_samples, info->s_first, eff_n_samples);
        const int64_t effective_samples = processedCountForRaw(info->pipeline, info->raw_ns);
        if (effective_samples < 2) {
            QMessageBox::critical(cfg, "FFT", "Too few samples after pipeline.");
            return;
        }

        // win_n: the real (unpadded) number of samples the window/data
        // actually covers. fft_in_n: what's actually handed to the FFT —
        // the next power-of-two >= win_n when pad_pow2 is set, otherwise
        // identical to win_n.
        info->win_n    = effective_samples;
        info->fft_in_n = pad_pow2 ? nextPow2(info->win_n) : info->win_n;
        const int64_t fft_out_n = info->fft_in_n / 2 + 1;

        info->fs_hz = rate.effectiveHz();
        if (info->fs_hz > 0.0) {
            const double df      = info->fs_hz / static_cast<double>(info->fft_in_n); // Hz per bin
            const double nyquist = info->fs_hz / 2.0;
            // Pick one consistent unit for the *whole* axis from the top of
            // its range (Nyquist) instead of letting PlotWidget's generic
            // per-tick k/M/G formatter pick a different prefix for every
            // tick — a mix of "12.3k" and "450" on one axis reads as
            // inconsistent units.
            const FreqUnit u = freqUnitFor(nyquist);
            info->x_unit    = u.name;
            info->x_per_bin = df / u.scale;
            info->x_label   = QString("Frequency (%1)").arg(info->x_unit);
        } else {
            info->x_label = "Frequency Bin";
        }

        {
            // The FFT (input, output, plan scratch), the average trace kept for
            // Remove frequencies, the spectrum and the plot's copy of it; plus
            // the reading: as the t-test's for the average, or per trace.
            const int64_t bins = fft_out_n;
            int64_t bytes = info->fft_in_n * 4 + bins * 8 * 3 + info->win_n * 4 * 2 + bins * 4 * 2;
            if (info->of_mean)
                bytes += estimateTTestBytes(info->raw_ns, info->win_n, 1, wsp->plannedThreadBudget(),
                                            peakCountForRaw(info->pipeline, info->raw_ns));
            else
                bytes += info->win_n * (4 + 8 + 4) + bins * (8 + 4 * 4) + info->raw_ns * 4;
            if (!confirmMemory(cfg, bytes, "The FFT")) return;
        }

        if (info->of_mean) {
            // Average in the background like Average Trace, then one FFT —
            // still on the worker, since a whole long trace is a big FFT.
            ShiftedReads reads = now.alignment.reads(has_alignment && chk_shifts->isChecked(),
                                                     sp_tile ? sp_tile->value() : 0, h.num_samples);
            info->shifts       = std::move(reads.shifts);
            info->shifts_first = reads.shifts_first_trace;
            info->read_lo      = reads.read_lo;
            info->read_hi      = reads.read_hi;
            struct Out { QString warn, err; };
            auto out = std::make_shared<Out>();
            wsp->submitJob(QString("FFT of the average — %1 traces of %2").arg(info->count).arg(now.name),
                [=](JobContext& ctx) {
                    MeanTraceResult r;
                    if (!computeMeanTraces(info->file.get(), info->pipeline, info->first, info->count,
                                           info->s_first, info->raw_ns, -1, info->shifts, info->shifts_first,
                                           info->read_lo, info->read_hi,
                                           ctx.progressFn(),
                                           r, out->warn, out->err))
                        return false;
                    if (r.n[0] == 0 || static_cast<int64_t>(r.mean[0].size()) < 2) {
                        out->err = "No traces could be read.";
                        return false;
                    }
                    info->mean_trace = std::move(r.mean[0]);
                    info->n_traces   = r.n[0];
                    Fft fft;
                    auto spec = std::make_shared<std::vector<float>>();
                    spectrumOf(info->mean_trace.data(), static_cast<int64_t>(info->mean_trace.size()),
                               windowCoeffs(static_cast<WindowKind>(info->window_mode), info->win_n), info->fft_in_n,
                               static_cast<SpectrumOut>(info->out_mode), fft, *spec);
                    info->spectrum = spec;
                    return true;
                },
                [=](bool ok) {
                    if (jobFailed(ok, win, "FFT failed", out->err)) return;
                    if (!out->warn.isEmpty()) QMessageBox::warning(win, "FFT", out->warn);
                    showFftResult(*wsp, info);
                });
            cfg->accept();   // the result tab opens when the job is done
            return;
        }

        // Each trace: one FFT per trace, averaged — and the average trace
        // alongside, for the inverse-FFT tool. In the background: a long
        // trace is a big FFT, and there may be thousands.
        struct PerTraceOut { QString err; };
        auto out = std::make_shared<PerTraceOut>();
        wsp->submitJob(QString("FFT of each trace — %1 traces of %2").arg(info->count).arg(now.name),
            [info, show_env, fft_out_n, out](JobContext& ctx) {
                const std::vector<float> window = windowCoeffs(static_cast<WindowKind>(info->window_mode), info->win_n);
                SpectrumAverage avg(fft_out_n);
                std::vector<double> mean_sum(static_cast<size_t>(info->win_n), 0.0);

                // Read, run through the pipeline and transformed on several
                // threads; summed in trace order, so the result is the same
                // as on one. A row: the spectrum, then the trace's first
                // win_n samples for the mean.
                const int64_t num_samples = info->file->header().num_samples;
                const int threads = workerThreads(ctx.threadBudget());
                auto pipelines = pipelinePerThread(info->pipeline, threads);
                std::vector<std::vector<float>> bufs(static_cast<size_t>(threads)), specs(bufs.size());
                std::vector<Fft> engines(static_cast<size_t>(threads));
                const int64_t bins = fft_out_n, keep = info->win_n;
                const bool done = readInParallel(info->count, bins + keep, threads,
                    [&](int tid, int32_t k, float* row) -> int64_t {
                        const size_t t = static_cast<size_t>(tid);
                        int64_t n_out = 0;
                        if (loadProcessedTrace(info->file.get(), pipelines[t], info->first + k, info->s_first,
                                               info->raw_ns, {}, 0, 0, num_samples, bufs[t], n_out)
                                != TraceLoad::Ok || n_out < 2)
                            return -1;
                        spectrumOf(bufs[t].data(), n_out, window, info->fft_in_n,
                                   static_cast<SpectrumOut>(info->out_mode), engines[t], specs[t]);
                        const int64_t nb = std::min<int64_t>(bins, static_cast<int64_t>(specs[t].size()));
                        std::copy(specs[t].begin(), specs[t].begin() + nb, row);
                        std::copy(bufs[t].begin(), bufs[t].begin() + std::min(n_out, keep), row + bins);
                        return n_out;
                    },
                    [&](int32_t, int64_t n_out, const float* row) {
                        if (n_out < 0) return true;
                        for (int64_t s = 0; s < n_out && s < keep; ++s)
                            mean_sum[static_cast<size_t>(s)] += row[bins + s];
                        avg.add(row, bins);
                        return true;
                    },
                    [&](int32_t d, int32_t total) { ctx.setProgress(d, total); return !ctx.cancelled(); });
                if (!done) return false;
                const int64_t n_ok = avg.count();
                if (n_ok == 0) {
                    out->err = "No traces could be processed.";
                    return false;
                }
                info->n_traces = n_ok;
                info->spectrum = std::make_shared<std::vector<float>>(avg.mean());
                info->mean_trace.resize(static_cast<size_t>(info->win_n));
                for (int64_t s = 0; s < info->win_n; ++s)
                    info->mean_trace[static_cast<size_t>(s)] =
                        static_cast<float>(mean_sum[static_cast<size_t>(s)] / static_cast<double>(n_ok));
                if (show_env && n_ok > 1) {
                    info->spec_min = avg.min();
                    info->spec_max = avg.max();
                }
                return true;
            },
            [wsp, win, info, out](bool ok) {
                if (!ok) {
                    if (!out->err.isEmpty()) QMessageBox::critical(win, "FFT failed", out->err);
                    return;
                }
                showFftResult(*wsp, info);
            });
        cfg->accept();   // the result tab opens when the job is done
    });

    cfg->show();
}

// The FFT Spectrum result tab, in the main window like every other result, so
// the plot tools, Tile Tabs (next to a t-test, say) and figure export all
// work on it.
void showFftResult(Workspace& ws, std::shared_ptr<FftResultInfo> info) {
    Workspace* const wsp = &ws;
    QWidget* const win = ws.window();
    const QString title = QString("FFT Spectrum — %1 %2 traces, %3, N=%4%5")
                              .arg(info->of_mean ? "average of" : "")
                              .arg(info->n_traces)
                              .arg(info->window_name)
                              .arg(info->fft_in_n)
                              .arg(info->fft_in_n != info->win_n
                                       ? QString(" (padded from %1)").arg(info->win_n) : QString())
                              .simplified();
    if (!info->spec_min.empty()) {
        // Envelope first, so the average is drawn on top of it.
        wsp->addResultTab(info->spec_min, title, themeTraceColor(0), "Min");
        wsp->activePlot()->addTrace(std::make_shared<std::vector<float>>(info->spec_max), themeTraceColor(0), "Max");
        wsp->activePlot()->addTrace(info->spectrum, themeTraceColor(1), "Average");
    } else {
        wsp->addResultTab(*info->spectrum, title, themeTraceColor(1),
                     info->of_mean ? "Spectrum of the average" : "Average");
        wsp->activePlot()->setTraceFilled(0, true);
    }
    PlotWidget* pw = wsp->activePlot();
    // Ticks in frequency (x_label's unit) instead of bin indices.
    if (info->fs_hz > 0.0) pw->setXScale(info->x_per_bin, 0.0);
    pw->setAxisLabels(info->x_label, info->out_mode == 0 ? "Amplitude"
                                     : info->out_mode == 1 ? "Magnitude (dB)" : "Phase (rad)");
    pw->resetView();

    auto spec = info->spectrum;
    auto* btn_exp_npy = new QPushButton("Export .npy…");
    QObject::connect(btn_exp_npy, &QPushButton::clicked, pw, [wsp, win, spec]() {
        saveNpyReport(win, wsp->pickSaveFile(win, "Export FFT spectrum as NumPy", recentDir("npy"), kNpyFilter),
                      *spec);
    });

    auto* btn_exp_pdf = makeFigureExportButton(pw, win);

    // Phase output has no magnitude floor to stand a line against, so
    // detection is only offered for the magnitude modes.
    auto* btn_lines = new QPushButton("Detect spectral lines…");
    btn_lines->setToolTip(
        info->out_mode == 2
            ? QString("Not available on a phase spectrum — re-run with a "
                      "magnitude output.")
            : QString("Find narrowband interference (radio carriers, "
                      "switching-converter harmonics, reference clocks) "
                      "standing above the local noise floor, and optionally "
                      "excise it."));
    btn_lines->setEnabled(info->out_mode != 2);
    // The line dialog draws on this tab's plot, so it belongs to it and
    // closes with the tab.
    QObject::connect(btn_lines, &QPushButton::clicked, pw, [=]() {
        showSpectralLineDialog(*wsp, pw, pw, spec, /*spec_is_db=*/info->out_mode == 1,
                                info->fft_in_n, info->fs_hz, info);
    });

    auto* btn_remove = new QPushButton("Remove frequencies…");
    btn_remove->setToolTip("Pick bands on this spectrum — drag across them or type them — and see "
                           "the inverse FFT without them, or remove them from every trace.");
    QObject::connect(btn_remove, &QPushButton::clicked, pw, [=]() { showRemoveFrequenciesDialog(*wsp, pw, info); });

    auto* btn_traces = new QPushButton("Spectra as traces…");
    btn_traces->setToolTip(
        "Save each trace's magnitude spectrum of this region as a new trace file (data bytes and "
        "labels kept) and open it as a tab: CPA, t-test, SNR and the rest then run on the "
        "frequency bins. Same traces, window and pipeline; no zero padding, not in dB.");
    btn_traces->setEnabled(info->file != nullptr);
    QObject::connect(btn_traces, &QPushButton::clicked, pw, [wsp, win, info]() { saveSpectraAsTraces(*wsp, win, *info); });

    wsp->setResultToolbar(resultBar({btn_lines, btn_remove, btn_traces, btn_exp_npy, btn_exp_pdf, nullptr}));
}

void showRemoveFrequenciesDialog(Workspace& ws, PlotWidget* pw, std::shared_ptr<const FftResultInfo> info) {
    Workspace* const wsp = &ws;
    QWidget* const win = ws.window();
    const int64_t n_bins = info->spectrum ? static_cast<int64_t>(info->spectrum->size()) : 0;
    if (n_bins < 8 || info->mean_trace.size() < 8) {
        QMessageBox::information(pw, "Remove frequencies", "Spectrum too short to work on.");
        return;
    }
    // Bands are kept as fractions of Nyquist, like the Spectral Excise step
    // that does the removal (the same bin mapping, dsp.h: Nyquist is bin
    // fft_in_n / 2, which for an odd length lies past the last bin).
    const double last_bin = static_cast<double>(n_bins - 1);
    const double nyq_bin  = binOfNormalized(1.0, info->fft_in_n);
    const double nyq_disp = nyq_bin * info->x_per_bin;   // Nyquist in axis units
    const QString unit = info->x_unit.isEmpty() ? QString("bins") : info->x_unit;
    auto toDisp = [=](double norm) { return norm * nyq_disp; };

    auto* d = new QDialog(pw);
    d->setAttribute(Qt::WA_DeleteOnClose);
    d->setWindowTitle("Remove frequencies");
    d->resize(560, 600);
    auto* vl = new QVBoxLayout(d);

    auto* blurb = new QLabel(
        "Drag across a line on the spectrum, or type it below, to remove it; "
        "<b>Show inverse FFT</b> then draws the signal without it. A removed "
        "band is filled with the level of the spectrum either side of it (as "
        "the <i>Spectral Excise</i> step does), so the noise floor stays and "
        "nothing rings. <b>Add to pipeline</b> removes the bands from every trace.");
    blurb->setWordWrap(true);
    vl->addWidget(blurb);

    auto bands = std::make_shared<std::vector<SpectralBand>>();

    auto* btn_draw = new QPushButton("Draw on spectrum →");
    btn_draw->setCheckable(true);
    btn_draw->setToolTip("Each drag across the spectrum adds a band. Zoom in first to pick a "
                         "narrow line. Click again to stop.");
    vl->addWidget(btn_draw);

    // Typed entry, in the axis's own unit.
    auto* add_row = new QHBoxLayout;
    auto* sp_c = new QDoubleSpinBox;
    sp_c->setDecimals(6);
    sp_c->setRange(0.0, nyq_disp);
    sp_c->setSuffix(" " + unit);
    auto* sp_w = new QDoubleSpinBox;
    sp_w->setDecimals(6);
    sp_w->setRange(info->x_per_bin, nyq_disp);
    sp_w->setValue(3.0 * info->x_per_bin);
    sp_w->setSuffix(" " + unit);
    sp_w->setToolTip("Full width of the band. A line between two bins spreads over a few of them.");
    auto* btn_add = new QPushButton("Add");
    add_row->addWidget(new QLabel("Centre:"));
    add_row->addWidget(sp_c, 1);
    add_row->addWidget(new QLabel("Width:"));
    add_row->addWidget(sp_w, 1);
    add_row->addWidget(btn_add);
    vl->addLayout(add_row);

    auto* tbl = new QTableWidget(0, 2);
    tbl->setHorizontalHeaderLabels({QString("From (%1)").arg(unit), QString("To (%1)").arg(unit)});
    tbl->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    tbl->setSelectionBehavior(QAbstractItemView::SelectRows);
    tbl->setEditTriggers(QAbstractItemView::NoEditTriggers);
    vl->addWidget(tbl, 1);
    auto* tbl_btns = new QHBoxLayout;
    auto* btn_del   = new QPushButton("Remove selected");
    auto* btn_clear = new QPushButton("Clear");
    tbl_btns->addWidget(btn_del);
    tbl_btns->addWidget(btn_clear);
    tbl_btns->addStretch();
    vl->addLayout(tbl_btns);

    // Which signal to show without the bands.
    auto* grp_sig = new QGroupBox("Inverse FFT of");
    auto* gl = new QGridLayout(grp_sig);
    auto* rb_mean  = new QRadioButton(QString("The average trace (%1 traces%2)")
                                          .arg(info->n_traces)
                                          .arg(info->shifts.empty() ? "" : ", aligned"));
    auto* rb_trace = new QRadioButton("Trace");
    auto* sp_trace = new QSpinBox;
    sp_trace->setRange(info->first, info->first + std::max(0, info->count - 1));
    rb_mean->setChecked(true);
    sp_trace->setEnabled(false);
    gl->addWidget(rb_mean, 0, 0, 1, 2);
    gl->addWidget(rb_trace, 1, 0);
    gl->addWidget(sp_trace, 1, 1);
    gl->setColumnStretch(2, 1);
    QObject::connect(rb_trace, &QRadioButton::toggled, sp_trace, &QWidget::setEnabled);
    vl->addWidget(grp_sig);

    auto* status = new QLabel;
    status->setWordWrap(true);
    vl->addWidget(status);

    auto* hl = new QHBoxLayout;
    auto* btn_show  = new QPushButton("Show inverse FFT");
    auto* btn_pipe  = new QPushButton("Add to pipeline…");
    auto* btn_close = new QPushButton("Close");
    btn_show->setProperty("primary", true);
    btn_pipe->setToolTip("Add a Spectral Excise step with these bands to the trace file's "
                         "pipeline, so the main view and every analysis use the traces "
                         "without them.");
    hl->addWidget(btn_show);
    hl->addWidget(btn_pipe);
    hl->addStretch();
    hl->addWidget(btn_close);
    vl->addLayout(hl);

    auto refresh = [=]() {
        tbl->setRowCount(static_cast<int>(bands->size()));
        std::vector<std::pair<int64_t, int64_t>> marks;
        for (int i = 0; i < static_cast<int>(bands->size()); ++i) {
            const SpectralBand& b = (*bands)[static_cast<size_t>(i)];
            tbl->setItem(i, 0, new QTableWidgetItem(QString::number(toDisp(std::max(0.0, b.lo())), 'g', 8)));
            tbl->setItem(i, 1, new QTableWidgetItem(QString::number(toDisp(std::min(1.0, b.hi())), 'g', 8)));
            marks.emplace_back(static_cast<int64_t>(std::floor(b.lo() * nyq_bin)),
                               static_cast<int64_t>(std::ceil(b.hi() * nyq_bin)) + 1);
        }
        pw->setMatchMarkers(marks);
    };
    // A band over spectrum bins [lo, hi], inclusive.
    auto addBins = [=](double lo, double hi) {
        lo = std::clamp(lo, 0.0, last_bin);
        hi = std::clamp(hi, lo, last_bin);
        bands->push_back(SpectralBand{normalizedOfBin((lo + hi) / 2.0, info->fft_in_n),
                                      normalizedOfBin((hi - lo) / 2.0, info->fft_in_n)});
        refresh();
    };

    QObject::connect(btn_add, &QPushButton::clicked, d, [=]() {
        const double c = sp_c->value() / info->x_per_bin, half = sp_w->value() / info->x_per_bin / 2.0;
        addBins(c - half, c + half);
    });
    QObject::connect(btn_del, &QPushButton::clicked, d, [=]() {
        std::vector<int> rows;
        for (const auto& r : tbl->selectionModel()->selectedRows()) rows.push_back(r.row());
        std::sort(rows.rbegin(), rows.rend());
        for (int r : rows)
            if (r < static_cast<int>(bands->size())) bands->erase(bands->begin() + r);
        refresh();
    });
    QObject::connect(btn_clear, &QPushButton::clicked, d, [=]() { bands->clear(); refresh(); });

    // Drawing: every drag on the spectrum adds a band; the crop range it
    // makes is only the carrier and is cleared straight away.
    auto stopDrawing = [=]() {
        pw->setCropAutoConfirm(false);
        if (pw->mode() == InteractionMode::CropSelect) pw->setMode(InteractionMode::Pan);
        btn_draw->setText("Draw on spectrum →");
    };
    QObject::connect(btn_draw, &QPushButton::toggled, d, [=](bool on) {
        if (!on) { stopDrawing(); return; }
        wsp->activateTabOf(pw);
        pw->clearCropRanges();
        pw->setCropAutoConfirm(true);
        pw->setMode(InteractionMode::CropSelect);
        btn_draw->setText("Drawing… (drag across a line; click to stop)");
    });
    auto* crop_guard = new QObject(d);
    QObject::connect(pw, &PlotWidget::cropRangesChanged, crop_guard, [=]() {
        if (!btn_draw->isChecked()) return;
        const auto ranges = pw->cropRanges();
        if (ranges.empty()) return;
        const auto [a, b] = ranges.back();
        pw->clearCropRanges();
        addBins(static_cast<double>(a), static_cast<double>(b - 1));
    });

    QObject::connect(btn_show, &QPushButton::clicked, d, [=]() {
        const int32_t ti = rb_trace->isChecked() ? sp_trace->value() : -1;   // -1: the average trace
        const QString what = ti >= 0 ? QString("trace %1").arg(ti)
                                     : QString("average of %1 traces").arg(info->n_traces);
        // The signal before and after, the FFT scratch, and the tab's copy.
        if (!confirmMemory(d, info->win_n * 4 * 5, "The inverse FFT")) return;
        const std::vector<SpectralBand> bs = *bands;
        auto before = std::make_shared<std::vector<float>>();
        auto after  = std::make_shared<std::vector<float>>();
        auto err    = std::make_shared<QString>();
        // On a worker: reading one long trace through the pipeline and two
        // FFTs of it can take a while.
        wsp->submitJob(QString("Inverse FFT — %1").arg(what),
            [info, ti, bs, before, after, err](JobContext& ctx) {
                ctx.setProgress(0, 2);
                if (ti >= 0) {
                    // The trace, read the way the spectrum's traces were read.
                    std::vector<std::shared_ptr<ITransform>> pl = clonePipeline(info->pipeline);
                    std::vector<float> buf;
                    int64_t n_out = 0;
                    const TraceLoad got = loadProcessedTrace(
                        info->file.get(), pl, ti, info->s_first, info->raw_ns, info->shifts,
                        info->shifts_first, info->read_lo,
                        info->read_hi > 0 ? info->read_hi : info->file->header().num_samples, buf, n_out);
                    if (got != TraceLoad::Ok || n_out < 8) {
                        *err = got == TraceLoad::Discarded
                                   ? QString("Trace %1 is outside the alignment or was discarded by it.").arg(ti)
                                   : QString("Trace %1 could not be read.").arg(ti);
                        return false;
                    }
                    before->assign(buf.begin(), buf.begin() + n_out);
                } else {
                    *before = info->mean_trace;
                }
                if (ctx.cancelled()) return false;
                ctx.setProgress(1, 2);
                *after = *before;
                SpectralExciseTransform ex(bs, SpectralExciseTransform::PhaseMode::Preserve);
                after->resize(static_cast<size_t>(
                    ex.apply(after->data(), static_cast<int64_t>(after->size()), 0)));
                ctx.setProgress(2, 2);
                return true;
            },
            [=](bool ok) {
                if (!ok) {
                    if (!err->isEmpty()) QMessageBox::warning(win, "Inverse FFT", *err);
                    return;
                }
                const int nb = static_cast<int>(bs.size());
                wsp->addResultTab(*before, QString("Inverse FFT — %1, %2 band%3 removed")
                                          .arg(what).arg(nb).arg(nb == 1 ? "" : "s"),
                             currentTheme().muted, "Before");
                wsp->activePlot()->addTrace(after, themeTraceColor(0),
                                       nb ? QString("Without the %1 band%2").arg(nb).arg(nb == 1 ? "" : "s")
                                          : QString("Inverse FFT"));
                wsp->activePlot()->setAxisLabels("Sample Index", "Value");
                if (keepsSamplePositions(info->pipeline))
                    wsp->activePlot()->setAxisMeta(fileSampleInterval(info->file->header()), info->s_first);
                wsp->activePlot()->resetView();
            });
        status->setText(QString("Inverse FFT of the %1 opens in a new tab.").arg(what));
    });

    QObject::connect(btn_pipe, &QPushButton::clicked, d, [=]() {
        if (bands->empty()) {
            status->setText("No bands yet — draw or type one first.");
            return;
        }
        if (!returnToSpectrumSource(*wsp, d, *info)) return;
        btn_draw->setChecked(false);
        // The excision dialog shows the bands to check or adjust first. They
        // are fractions of Nyquist of the processed traces, so the step goes
        // at the end of the pipeline, which is where it is added.
        wsp->addStageWithEditor("spectral_excise",
                {{"bands", QString::fromStdString(encodeSpectralBands(*bands))}});
    });

    QObject::connect(btn_close, &QPushButton::clicked, d, &QDialog::close);
    // The amber band markers mean nothing without the table.
    QObject::connect(d, &QDialog::finished, d, [=](int) {
        stopDrawing();
        pw->clearMatchMarkers();
    });

    refresh();
    d->show();
}

const RegisterAnalysis reg([] {
    AnalysisInfo a;
    a.id        = "fft";
    a.menu_text = "&FFT Spectrum…";
    a.tooltip   = "The spectrum of a trace, of every trace averaged, or of the mean trace; finds spectral lines to remove.";
    a.order     = 200;
    a.run       = runFft;
    return a;
}());

}  // namespace
