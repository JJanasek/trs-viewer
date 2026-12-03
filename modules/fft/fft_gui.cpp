// Analyze › FFT Spectrum: the dialog, the jobs, the result tab, and the tools
// on its toolbar: Detect spectral lines, and Remove frequencies (inverse FFT
// without chosen bands, or the bands as a Spectral Excise pipeline stage).

#include "align.h"
#include "analysis_registry.h"
#include "figure_dialog.h"
#include "freq_entry.h"
#include "gui_common.h"
#include "movable_dialog.h"
#include "plot_widget.h"
#include "spectral.h"
#include "theme.h"
#include "ttest_run.h"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QJsonObject>
#include <QLabel>
#include <QLineEdit>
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
    if (describePipeline(ws.activeTraces().pipeline) != describePipeline(info.pipeline)) {
        QMessageBox::information(parent, "Remove frequencies",
            "The pipeline of the file has changed since this spectrum was taken, so its "
            "frequencies no longer match. Take the FFT again.");
        return false;
    }
    return true;
}

void showRemoveFrequenciesDialog(Workspace& ws, PlotWidget* pw, std::shared_ptr<const FftResultInfo> info);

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
            const double denom  = static_cast<double>(n_bins - 1);
            const double centre = static_cast<double>(ln.bin) / denom;
            const double half   =
                (static_cast<double>(ln.hi_bin - ln.lo_bin) / 2.0 + 1.0) / denom;
            bands.push_back(SpectralBand{centre, std::max(half, 1.0 / denom)});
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

// Smallest power of two >= n (n <= 1 -> 1).
static int64_t nextPow2(int64_t n) {
    if (n <= 1) return 1;
    int64_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

// Coefficients of the FFT dialog's window functions: 0 none, 1 Hann,
// 2 Hamming, 3 Blackman.
static std::vector<float> fftWindow(int mode, int64_t n) {
    std::vector<float> w(static_cast<size_t>(n), 1.0f);
    const double N1 = static_cast<double>(std::max<int64_t>(1, n - 1));
    for (int64_t i = 0; i < n; ++i) {
        const double phi = 2.0 * M_PI * static_cast<double>(i) / N1;
        double v = 1.0;
        if (mode == 1)      v = 0.5 * (1.0 - std::cos(phi));
        else if (mode == 2) v = 0.54 - 0.46 * std::cos(phi);
        else if (mode == 3) v = 0.42 - 0.5 * std::cos(phi) + 0.08 * std::cos(2.0 * phi);
        w[static_cast<size_t>(i)] = static_cast<float>(v);
    }
    return w;
}

// The one-sided spectrum of x[0..n) as the FFT tab shows it: windowed, then
// zero-padded to fft_in_n (padding after windowing never changes what the
// window tapered), as amplitude (out_mode 0), dB (1) or phase (2). `fft` must
// only ever see one length — Eigen's plan cache breaks on a size change.
static void spectrumOf(const float* x, int64_t n, const std::vector<float>& window,
                       int64_t fft_in_n, int out_mode, Eigen::FFT<float>& fft,
                       std::vector<float>& out)
{
    std::vector<float> in(static_cast<size_t>(fft_in_n), 0.0f);
    const int64_t m = std::min<int64_t>({n, fft_in_n, static_cast<int64_t>(window.size())});
    for (int64_t s = 0; s < m; ++s) in[static_cast<size_t>(s)] = x[s] * window[static_cast<size_t>(s)];
    std::vector<std::complex<float>> f;
    fft.SetFlag(Eigen::FFT<float>::HalfSpectrum);
    fft.fwd(f, in);
    const int64_t bins = fft_in_n / 2 + 1;
    out.assign(static_cast<size_t>(bins), 0.0f);
    const float norm = 1.0f / static_cast<float>(std::max<int64_t>(1, n));
    for (int64_t k = 0; k < bins && k < static_cast<int64_t>(f.size()); ++k) {
        const std::complex<float> c = f[static_cast<size_t>(k)];
        if (out_mode == 2) { out[static_cast<size_t>(k)] = std::arg(c); continue; }
        float mag = std::abs(c) * norm;
        if (k > 0 && k < bins - 1) mag *= 2.0f;   // one-sided: all but DC and Nyquist
        out[static_cast<size_t>(k)] = out_mode == 1 ? (mag > 0.0f ? 20.0f * std::log10(mag) : -200.0f)
                                                    : mag;
    }
}

void runFft(Workspace& ws) {
    Workspace* const wsp = &ws;      // by value into the dialog's lambdas
    QWidget* const win = ws.window();
    // One snapshot of the file for the dialog's controls (each activeTraces()
    // copies the pipeline and the alignment).
    const TraceSource src0 = wsp->activeTraces();
    if (!src0.file) {
        QMessageBox::information(win, "FFT", "No file loaded.");
        return;
    }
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

    auto* sp_first   = new QSpinBox; sp_first->setRange(0, std::max(0, n_total-1)); sp_first->setValue(0);
    auto* sp_count   = new QSpinBox; sp_count->setRange(1, n_total);                sp_count->setValue(n_total);
    auto* sp_s_first = new QSpinBox; sp_s_first->setRange(0, std::max(0,(int)h.num_samples-1)); sp_s_first->setValue(0);
    auto* sp_s_count = new QSpinBox; sp_s_count->setRange(0, (int)h.num_samples);  sp_s_count->setValue(0);
    sp_s_count->setSpecialValueText("All");

    fl->addRow("First trace:",          sp_first);
    fl->addRow("Count:",                sp_count);
    addSelectAllTracesButton(fl, sp_first, sp_count, n_total);
    fl->addRow("First sample:",         sp_s_first);
    fl->addRow("Sample count (0=all):", sp_s_count);

    // "Draw on plot" — same crop-select convenience Align Traces' reference
    // region uses: drag a region on the main plot instead of typing sample
    // indices by hand. Crop ranges are already in raw sample units (the
    // plot's own coordinate system), same domain as sp_s_first/sp_s_count
    // here, so no unit conversion is needed (unlike Align's reference
    // region, which is in pipeline-processed units).
    auto* btn_draw = new QPushButton("Draw on plot →");
    btn_draw->setToolTip("Switch the main plot to crop-select mode.\n"
                         "Drag to mark the region to run the FFT over — "
                         "releasing the mouse confirms it immediately, no "
                         "Enter needed.");
    fl->addRow(btn_draw);
    // The plot of the file this dialog was opened for, not whichever is active later.
    const QPointer<PlotWidget> draw_plot = wsp->activePlot();
    QObject::connect(btn_draw, &QPushButton::clicked, cfg, [=]() {
        if (!draw_plot || !wsp->returnToFile(dlg_file, cfg)) return;   // draw on this dialog's file
        draw_plot->clearCropRanges();
        draw_plot->setCropAutoConfirm(true);
        draw_plot->setMode(InteractionMode::CropSelect);
        btn_draw->setText("Drawing… (drag on plot)");
        btn_draw->setEnabled(false);
    });
    auto* crop_guard = new QObject(cfg);
    QObject::connect(draw_plot, &PlotWidget::cropRangesChanged, crop_guard, [=]() {
        if (!draw_plot) return;
        const auto& ranges = draw_plot->cropRanges();
        if (ranges.empty()) return;
        auto [s, e] = ranges.back();
        sp_s_first->setValue(static_cast<int>(s));
        sp_s_count->setValue(static_cast<int>(std::max<int64_t>(1, e - s)));
        draw_plot->setCropAutoConfirm(false);
        draw_plot->setMode(InteractionMode::Pan);
        btn_draw->setText("Draw on plot →");
        btn_draw->setEnabled(true);
    });
    QObject::connect(cfg, &QDialog::finished, cfg, [=](int) {
        if (!draw_plot || btn_draw->isEnabled()) return;   // only a drawing this dialog started
        draw_plot->setCropAutoConfirm(false);
        if (draw_plot->mode() == InteractionMode::CropSelect)
            draw_plot->setMode(InteractionMode::Pan);
    });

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
    const bool ds_tiled = has_alignment && src0.alignment.tile_size > 0;
    const int32_t n_tiles = ds_tiled ? static_cast<int32_t>(h.num_samples / src0.alignment.tile_size) : 1;
    auto* chk_shifts = new QCheckBox("Apply last alignment shifts");
    chk_shifts->setChecked(has_alignment);
    fl->addRow("", chk_shifts);
    QSpinBox* sp_tile = nullptr;
    if (ds_tiled) {
        sp_tile = new QSpinBox;
        sp_tile->setRange(0, std::max(0, n_tiles - 1));
        sp_tile->setValue(std::clamp(src0.alignment.baked_tile, 0, std::max(0, n_tiles - 1)));
        fl->addRow("Tile:", sp_tile);
    }

    auto* cmb_window = new QComboBox;
    cmb_window->addItem("None (rectangular)");
    cmb_window->addItem("Hann");
    cmb_window->addItem("Hamming");
    cmb_window->addItem("Blackman");
    cmb_window->setCurrentIndex(1);  // default: Hann
    fl->addRow("Window function:", cmb_window);

    auto* cmb_output = new QComboBox;
    cmb_output->addItem("Magnitude");
    cmb_output->addItem("Magnitude (dB)");
    cmb_output->addItem("Phase (rad)");
    cmb_output->setCurrentIndex(1);  // default: dB — lines and floor both readable
    fl->addRow("Output:", cmb_output);

    // Sample rate override — the frequency axis is normally derived from the
    // file's own scale_x (seconds/sample) TLV field, but plenty of TRS files
    // (and every openNpy()/openFromArray() dataset) simply don't carry it, in
    // which case scale_x sits at its default of 1.0f and the axis falls back
    // to plain bin indices with no way to know the real sample rate. This
    // lets you supply one by hand instead of being stuck with bin indices.
    const bool file_has_freq_axis = (h.scale_x > 0.0f && h.scale_x < 1.0f);
    QString file_rate_hint = file_has_freq_axis
        ? QString("File metadata implies %1 samples/sec.")
              .arg(1.0 / static_cast<double>(h.scale_x), 0, 'g', 6)
        : QString("This file has no usable sample-rate metadata — the "
                   "frequency axis shows plain bin indices unless you set "
                   "a rate below.");
    auto* sp_rate = new QDoubleSpinBox;
    sp_rate->setRange(0.0, 1e7);
    sp_rate->setDecimals(3);
    sp_rate->setValue(0.0);
    sp_rate->setSpecialValueText("Use file metadata");
    auto* cmb_rate_unit = new QComboBox;
    cmb_rate_unit->addItem("Hz");
    cmb_rate_unit->addItem("kHz");
    cmb_rate_unit->addItem("MHz");
    cmb_rate_unit->addItem("GHz");
    cmb_rate_unit->setCurrentIndex(2);  // MHz — typical SCA capture range
    sp_rate->setToolTip(
        "Only needed when the file's own sample-rate metadata (below) is "
        "missing or wrong — leave at 0 to keep using it. When set above 0, "
        "this overrides it for the frequency axis only (doesn't change the "
        "FFT itself).");
    auto* rate_row = new QWidget;
    auto* rate_hl  = new QHBoxLayout(rate_row);
    rate_hl->setContentsMargins(0, 0, 0, 0);
    rate_hl->addWidget(sp_rate);
    rate_hl->addWidget(cmb_rate_unit);
    fl->addRow("Sample rate override:", rate_row);
    auto* lbl_rate_hint = new QLabel(file_rate_hint);
    lbl_rate_hint->setWordWrap(true);
    lbl_rate_hint->setStyleSheet(themeHintStyle());
    fl->addRow("", lbl_rate_hint);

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
        chk_shifts->setEnabled(of_mean && has_alignment);
        if (sp_tile) sp_tile->setEnabled(of_mean && has_alignment);
        chk_shifts->setToolTip(!has_alignment ? QString("No alignment has been applied yet.")
                               : of_mean ? QString("Average the traces as aligned, so a jittered "
                                                   "feature stays sharp instead of smearing out.")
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
        info->pipeline = now.pipeline;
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

        info->raw_ns = (eff_n_samples == 0)
            ? (h.num_samples - info->s_first)
            : std::min<int64_t>(eff_n_samples, h.num_samples - info->s_first);
        int64_t effective_samples = info->raw_ns;
        for (const auto& t : info->pipeline)
            effective_samples = t->transformedCount(effective_samples);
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

        // Sample rate: the override spinbox (if set > 0) wins over the
        // file's own scale_x metadata — see the comment where sp_rate is
        // built for why an override exists at all.
        static const double kRateUnitMul[4] = {1.0, 1e3, 1e6, 1e9};
        double rate_override_hz = 0.0;
        if (sp_rate->value() > 0.0) {
            int ui = cmb_rate_unit->currentIndex();
            rate_override_hz = sp_rate->value() * kRateUnitMul[(ui >= 0 && ui < 4) ? ui : 0];
        }
        info->fs_hz = (rate_override_hz > 0.0)
            ? rate_override_hz
            : (file_has_freq_axis ? 1.0 / static_cast<double>(h.scale_x) : 0.0);
        if (info->fs_hz > 0.0) {
            const double df      = info->fs_hz / static_cast<double>(info->fft_in_n); // Hz per bin
            const double nyquist = info->fs_hz / 2.0;
            // Pick one consistent unit for the *whole* axis from the top of
            // its range (Nyquist) instead of letting PlotWidget's generic
            // per-tick k/M/G formatter pick a different prefix for every
            // tick — a mix of "12.3k" and "450" on one axis reads as
            // inconsistent units.
            double unit_scale = 1.0;
            info->x_unit = "Hz";
            if      (nyquist >= 1e9) { unit_scale = 1e9; info->x_unit = "GHz"; }
            else if (nyquist >= 1e6) { unit_scale = 1e6; info->x_unit = "MHz"; }
            else if (nyquist >= 1e3) { unit_scale = 1e3; info->x_unit = "kHz"; }
            info->x_per_bin = df / unit_scale;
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
                bytes += estimateTTestBytes(info->raw_ns, info->win_n, 1, wsp->plannedThreadBudget());
            else
                bytes += info->win_n * (4 + 8 + 4) + bins * (8 + 4 * 4) + info->raw_ns * 4;
            if (!confirmMemory(cfg, bytes, "The FFT")) return;
        }

        if (info->of_mean) {
            // Average in the background like Average Trace, then one FFT —
            // still on the worker, since a whole long trace is a big FFT.
            const ResolvedAlignment resolved = now.alignment.tile(sp_tile ? sp_tile->value() : 0, h.num_samples);
            const bool use_shifts = has_alignment && chk_shifts->isChecked();
            if (use_shifts) {
                info->shifts       = resolved.shifts;
                info->shifts_first = now.alignment.first_trace;
            }
            info->read_lo = ds_tiled && use_shifts ? resolved.first_sample : 0;
            info->read_hi = ds_tiled && use_shifts ? resolved.first_sample + resolved.n_samples : h.num_samples;
            struct Out { QString warn, err; };
            auto out = std::make_shared<Out>();
            wsp->submitJob(QString("FFT of the average — %1 traces of %2").arg(info->count).arg(now.name),
                [=](JobContext& ctx) {
                    MeanTraceResult r;
                    if (!computeMeanTraces(info->file.get(), info->pipeline, info->first, info->count,
                                           info->s_first, info->raw_ns, -1, info->shifts, info->shifts_first,
                                           info->read_lo, info->read_hi,
                                           [&ctx](int64_t done, int64_t total) {
                                               ctx.setProgress(done, total);
                                               return !ctx.cancelled();
                                           },
                                           r, out->warn, out->err))
                        return false;
                    if (r.n[0] == 0 || static_cast<int64_t>(r.mean[0].size()) < 2) {
                        out->err = "No traces could be read.";
                        return false;
                    }
                    info->mean_trace = std::move(r.mean[0]);
                    info->n_traces   = r.n[0];
                    Eigen::FFT<float> fft;
                    auto spec = std::make_shared<std::vector<float>>();
                    spectrumOf(info->mean_trace.data(), static_cast<int64_t>(info->mean_trace.size()),
                               fftWindow(info->window_mode, info->win_n), info->fft_in_n,
                               info->out_mode, fft, *spec);
                    info->spectrum = spec;
                    return true;
                },
                [=](bool ok) {
                    if (!ok) {
                        if (!out->err.isEmpty() && out->err != "Cancelled.")
                            QMessageBox::critical(win, "FFT failed", out->err);
                        return;
                    }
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
                const std::vector<float> window = fftWindow(info->window_mode, info->win_n);
                std::vector<double> acc_sum(static_cast<size_t>(fft_out_n), 0.0);
                std::vector<float>  acc_min(static_cast<size_t>(fft_out_n),  std::numeric_limits<float>::max());
                std::vector<float>  acc_max(static_cast<size_t>(fft_out_n), -std::numeric_limits<float>::max());
                std::vector<double> mean_sum(static_cast<size_t>(info->win_n), 0.0);
                int64_t n_ok = 0;

                std::vector<float> trace_buf;
                Eigen::FFT<float>  fft_engine;
                std::vector<float> spec;
                const int64_t num_samples = info->file->header().num_samples;
                for (int32_t ti = 0; ti < info->count; ++ti) {
                    if (ctx.cancelled()) return false;
                    ctx.setProgress(ti, info->count);
                    int64_t n_out = 0;
                    if (loadProcessedTrace(info->file.get(), info->pipeline, info->first + ti, info->s_first,
                                           info->raw_ns, {}, 0, 0, num_samples, trace_buf, n_out)
                            != TraceLoad::Ok || n_out < 2)
                        continue;
                    for (int64_t s = 0; s < n_out && s < info->win_n; ++s)
                        mean_sum[static_cast<size_t>(s)] += trace_buf[static_cast<size_t>(s)];
                    spectrumOf(trace_buf.data(), n_out, window, info->fft_in_n, info->out_mode, fft_engine, spec);
                    for (int64_t k = 0; k < fft_out_n; ++k) {
                        const float val = spec[static_cast<size_t>(k)];
                        acc_sum[static_cast<size_t>(k)] += static_cast<double>(val);
                        acc_min[static_cast<size_t>(k)] = std::min(acc_min[static_cast<size_t>(k)], val);
                        acc_max[static_cast<size_t>(k)] = std::max(acc_max[static_cast<size_t>(k)], val);
                    }
                    ++n_ok;
                }
                if (n_ok == 0) {
                    out->err = "No traces could be processed.";
                    return false;
                }
                info->n_traces = n_ok;
                info->spectrum = std::make_shared<std::vector<float>>(static_cast<size_t>(fft_out_n));
                for (int64_t k = 0; k < fft_out_n; ++k)
                    (*info->spectrum)[static_cast<size_t>(k)] =
                        static_cast<float>(acc_sum[static_cast<size_t>(k)] / static_cast<double>(n_ok));
                info->mean_trace.resize(static_cast<size_t>(info->win_n));
                for (int64_t s = 0; s < info->win_n; ++s)
                    info->mean_trace[static_cast<size_t>(s)] =
                        static_cast<float>(mean_sum[static_cast<size_t>(s)] / static_cast<double>(n_ok));
                if (show_env && n_ok > 1) {
                    info->spec_min = std::move(acc_min);
                    info->spec_max = std::move(acc_max);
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
        QString path = wsp->pickSaveFile(win, "Export FFT spectrum as NumPy",
                                                    recentDir("npy"), "NumPy files (*.npy)");
        if (path.isEmpty()) return;
        updateRecentDir("npy", path);
        QString e;
        if (!saveNpy(path, spec->data(), static_cast<int64_t>(spec->size()), e))
            QMessageBox::critical(win, "Export failed", e);
        else
            QMessageBox::information(win, "Export complete", "Saved: " + path);
    });

    auto* btn_exp_pdf = new QPushButton("Export Figure…");
    QObject::connect(btn_exp_pdf, &QPushButton::clicked, pw, [wsp, win, pw]() { showFigureExportDialog(pw, win); });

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

    auto* extra = new QWidget;
    auto* hl = new QHBoxLayout(extra);
    hl->setContentsMargins(4, 2, 4, 2);
    hl->addWidget(btn_lines);
    hl->addWidget(btn_remove);
    hl->addWidget(btn_exp_npy);
    hl->addWidget(btn_exp_pdf);
    hl->addStretch();
    wsp->setResultToolbar(extra);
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
    // that does the removal; the last bin is Nyquist.
    const double last_bin = static_cast<double>(n_bins - 1);
    const double nyq_disp = last_bin * info->x_per_bin;   // Nyquist in axis units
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
            marks.emplace_back(static_cast<int64_t>(std::floor(b.lo() * last_bin)),
                               static_cast<int64_t>(std::ceil(b.hi() * last_bin)) + 1);
        }
        pw->setMatchMarkers(marks);
    };
    // A band over spectrum bins [lo, hi], inclusive.
    auto addBins = [=](double lo, double hi) {
        lo = std::clamp(lo, 0.0, last_bin);
        hi = std::clamp(hi, lo, last_bin);
        bands->push_back(SpectralBand{(lo + hi) / 2.0 / last_bin, (hi - lo) / 2.0 / last_bin});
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
                    std::vector<std::shared_ptr<ITransform>> pl;
                    for (const auto& t : info->pipeline) pl.push_back(t->clone());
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
    a.order     = 200;
    a.run       = runFft;
    return a;
}());

}  // namespace
