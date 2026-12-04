// The built-in frequency-domain cleaners' own editors (transform_editor.h):
// they take frequencies in Hz against the file's sample rate, and Spectral
// Excise a table of bands, which the generic ParamSpec dialog can't ask for.

#include "transform_editor.h"

#include "freq_entry.h"
#include "gui_common.h"
#include "processing.h"
#include "spectral.h"
#include "theme.h"

#include <QAbstractItemView>
#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QInputDialog>
#include <QLabel>
#include <QMessageBox>
#include <QPushButton>
#include <QSpinBox>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QVBoxLayout>

TransformEditorRegistry& TransformEditorRegistry::instance() {
    static TransformEditorRegistry r;
    return r;
}

namespace {

// ---------------------------------------------------------------------------
// Harmonic Notch — a comb of notches at f0, 2·f0, …
// ---------------------------------------------------------------------------
std::shared_ptr<ITransform> editHarmonicNotch(QWidget* parent, const TrsHeader& h) {

    QDialog d(parent);
    d.setWindowTitle("Harmonic Notch — parameters");
    auto* fl = new QFormLayout(&d);

    auto* warn = new QLabel(
        "<b>Measure before and after.</b> Leakage is not confined to clock "
        "harmonics, so a comb can remove signal as easily as interference. "
        "Run SNR or a t-test both ways rather than assuming this helped.");
    warn->setWordWrap(true);
    warn->setStyleSheet(themeNoteStyle());
    fl->addRow(warn);

    RateEntry re = addSampleRateRow(fl, h);
    FreqEntry f0 = addFreqRow(fl, "Fundamental f0:", re, 1.0, 3,
        "The interferer's fundamental frequency. Notches land on this and its "
        "multiples.");

    auto* sp_n = new QSpinBox;
    sp_n->setRange(1, 64);
    sp_n->setValue(5);
    sp_n->setToolTip("How many multiples of f0 to notch. Multiples at or past "
                     "Nyquist are dropped rather than aliased, so asking for "
                     "more than fit costs nothing.");
    fl->addRow("Harmonics:", sp_n);

    auto* chk_odd = new QCheckBox("Odd harmonics only (f0, 3·f0, 5·f0, …)");
    chk_odd->setToolTip(
        "A square-ish clock or a switching converter puts most of its energy "
        "into odd multiples of f0. Notching the even ones then spends passband "
        "— which is where the leakage lives — for very little return.");
    fl->addRow("", chk_odd);

    auto* sp_q = new QDoubleSpinBox;
    sp_q->setRange(0.5, 200.0);
    sp_q->setDecimals(1);
    sp_q->setValue(25.0);
    sp_q->setToolTip("Higher Q = narrower notch = less passband sacrificed, but "
                     "it must still be wide enough to cover the line, and a very "
                     "high Q rings for a long time in causal mode.");
    fl->addRow("Q (notch sharpness):", sp_q);

    auto* chk_zp = new QCheckBox("Zero-phase (recommended)");
    chk_zp->setChecked(true);
    chk_zp->setToolTip(
        "A notch has the steepest phase slope of any second-order section, "
        "right where you are operating. Causal, that delays nearby frequencies "
        "by a varying amount and smears leakage along the sample axis, which "
        "every analysis here indexes by. Forward-backward filtering cancels "
        "the phase exactly.\n\n"
        "Uncheck only if the trace is too long to process in one piece.");
    fl->addRow("", chk_zp);

    addOkCancel(fl, &d);
    if (d.exec() != QDialog::Accepted) return nullptr;

    const double nrm = f0.normalized(re.effectiveHz());
    if (nrm <= 0.0) {
        QMessageBox::critical(parent, "Harmonic Notch",
            "f0 could not be resolved to a frequency.\n\n"
            "Either set a sample rate, or enter f0 in × Nyquist units.");
        return nullptr;
    }
    if (nrm >= 1.0) {
        QMessageBox::critical(parent, "Harmonic Notch",
            QString("f0 works out to %1 × Nyquist, which is at or above the "
                     "highest frequency this data can represent.\n\n"
                     "Check the sample rate.").arg(nrm, 0, 'f', 4));
        return nullptr;
    }

    auto tx = std::make_shared<HarmonicNotchTransform>(
        static_cast<float>(nrm), sp_n->value(), static_cast<float>(sp_q->value()),
        chk_odd->isChecked(), chk_zp->isChecked());
    if (tx->activeNotches() == 0) {
        QMessageBox::critical(parent, "Harmonic Notch",
                              "No notch fits below Nyquist at that f0.");
        return nullptr;
    }
    return tx;
}

// ---------------------------------------------------------------------------
// Spectral Line Excision — edit the spectrum directly
// ---------------------------------------------------------------------------
std::shared_ptr<ITransform> editSpectralExcise(QWidget* parent, const TrsHeader& h, const std::vector<SpectralBand>& initial)
{

    QDialog d(parent);
    d.setWindowTitle("Spectral Line Excision — bands");
    d.resize(640, 520);
    auto* vl = new QVBoxLayout(&d);

    auto* blurb = new QLabel(
        "Replaces the magnitude inside each band with the floor either side of "
        "it, leaving phase untouched — so unlike a notch filter this costs "
        "<i>no</i> phase distortion and no time-axis smearing, and can be as "
        "narrow as a single bin. Needs the whole trace per pass.");
    blurb->setWordWrap(true);
    vl->addWidget(blurb);

    auto* form = new QFormLayout;
    vl->addLayout(form);
    RateEntry re = addSampleRateRow(form, h);

    auto* tbl = new QTableWidget(0, 3);
    tbl->setHorizontalHeaderLabels({"Centre (× Nyquist)", "Half-width (× Nyquist)",
                                     "Centre (Hz)"});
    tbl->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    tbl->setSelectionBehavior(QAbstractItemView::SelectRows);
    tbl->setEditTriggers(QAbstractItemView::NoEditTriggers);
    vl->addWidget(tbl, 1);

    // The table is the single source of truth; this vector mirrors it so the
    // Hz column can be recomputed whenever the sample rate changes without
    // re-parsing display strings.
    auto bands = std::make_shared<std::vector<SpectralBand>>(initial);

    auto refresh = [&, bands, tbl]() {
        const double fs = re.effectiveHz();
        tbl->setRowCount(static_cast<int>(bands->size()));
        for (int i = 0; i < static_cast<int>(bands->size()); ++i) {
            const SpectralBand& b = (*bands)[static_cast<size_t>(i)];
            tbl->setItem(i, 0, new QTableWidgetItem(QString::number(b.center, 'f', 6)));
            tbl->setItem(i, 1, new QTableWidgetItem(QString::number(b.halfwidth, 'f', 6)));
            QString hz = "—";
            if (fs > 0.0) hz = formatHz(b.center * fs / 2.0);
            tbl->setItem(i, 2, new QTableWidgetItem(hz));
        }
    };
    QObject::connect(re.spin, QOverload<double>::of(&QDoubleSpinBox::valueChanged), &d, [&]() { refresh(); });
    QObject::connect(re.unit, QOverload<int>::of(&QComboBox::currentIndexChanged),
            &d, [&]() { refresh(); });

    // --- Add one band -----------------------------------------------------
    auto* add_form = new QFormLayout;
    vl->addLayout(add_form);
    FreqEntry fe_c = addFreqRow(add_form, "Add — centre:", re, 1.0, 3,
        "Centre frequency of the line to remove.");
    auto* sp_hw = new QDoubleSpinBox;
    sp_hw->setRange(1e-7, 0.5);
    sp_hw->setDecimals(7);
    sp_hw->setValue(0.001);
    sp_hw->setToolTip(
        "Half-width, in fractions of Nyquist. Err on the generous side: an "
        "interferer that does not land exactly on an FFT bin has its energy "
        "spread across neighbours by the window's sinc skirts, and too narrow "
        "a band leaves a visible residue.");
    add_form->addRow("Add — half-width (× Nyquist):", sp_hw);

    auto* btn_add   = new QPushButton("Add band");
    auto* btn_comb  = new QPushButton("Add harmonic comb…");
    auto* btn_del   = new QPushButton("Remove selected");
    auto* btn_clear = new QPushButton("Clear all");
    auto* hl_btn = new QHBoxLayout;
    hl_btn->addWidget(btn_add);
    hl_btn->addWidget(btn_comb);
    hl_btn->addWidget(btn_del);
    hl_btn->addWidget(btn_clear);
    hl_btn->addStretch();
    vl->addLayout(hl_btn);

    QObject::connect(btn_add, &QPushButton::clicked, &d, [&, bands]() {
        const double nrm = fe_c.normalized(re.effectiveHz());
        if (nrm <= 0.0 || nrm >= 1.0) {
            QMessageBox::warning(&d, "Spectral Excision",
                "That centre frequency isn't usable — it must resolve to "
                "somewhere strictly between DC and Nyquist.");
            return;
        }
        bands->push_back(SpectralBand{nrm, sp_hw->value()});
        refresh();
    });

    QObject::connect(btn_comb, &QPushButton::clicked, &d, [&, bands]() {
        const double nrm = fe_c.normalized(re.effectiveHz());
        if (nrm <= 0.0 || nrm >= 1.0) {
            QMessageBox::warning(&d, "Spectral Excision",
                "Set a usable centre frequency first — it is taken as the "
                "comb's fundamental.");
            return;
        }
        bool ok = false;
        const int n = QInputDialog::getInt(&d, "Harmonic comb",
            "How many multiples of the centre frequency?\n"
            "(Multiples at or past Nyquist are dropped.)", 5, 1, 64, 1, &ok);
        if (!ok) return;
        const bool odd = QMessageBox::question(&d, "Harmonic comb",
            "Odd harmonics only?\n\n"
            "A square-ish clock or switching converter puts most of its energy "
            "into odd multiples, so skipping the even ones preserves passband.",
            QMessageBox::Yes | QMessageBox::No, QMessageBox::No) == QMessageBox::Yes;
        auto comb = harmonicComb(nrm, sp_hw->value(), n, odd);
        bands->insert(bands->end(), comb.begin(), comb.end());
        refresh();
    });

    QObject::connect(btn_del, &QPushButton::clicked, &d, [&, bands, tbl]() {
        auto rows = tbl->selectionModel()->selectedRows();
        std::vector<int> idx;
        for (const auto& r : rows) idx.push_back(r.row());
        std::sort(idx.rbegin(), idx.rend());
        for (int i : idx)
            if (i >= 0 && i < static_cast<int>(bands->size()))
                bands->erase(bands->begin() + i);
        refresh();
    });

    QObject::connect(btn_clear, &QPushButton::clicked, &d, [&, bands]() {
        bands->clear();
        refresh();
    });

    auto* cmb_phase = new QComboBox;
    cmb_phase->addItem("Keep original phase");
    cmb_phase->addItem("Randomise phase");
    cmb_phase->setToolTip(
        "Keeping the phase rewrites only each bin's magnitude, which leaves "
        "the rest of the trace untouched and is the least surprising choice.\n\n"
        "Randomising decorrelates the replacement from the interferer, which "
        "matters when the line is strong enough that even a floor-level "
        "residue at its original phase would still correlate across traces.");
    auto* phase_form = new QFormLayout;
    phase_form->addRow("Phase:", cmb_phase);
    vl->addLayout(phase_form);

    auto* bb = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    vl->addWidget(bb);
    QObject::connect(bb, &QDialogButtonBox::accepted, &d, &QDialog::accept);
    QObject::connect(bb, &QDialogButtonBox::rejected, &d, &QDialog::reject);

    refresh();
    if (d.exec() != QDialog::Accepted) return nullptr;
    if (bands->empty()) {
        QMessageBox::information(parent, "Spectral Excision",
            "No bands were listed, so this stage would do nothing — not added.");
        return nullptr;
    }
    return std::make_shared<SpectralExciseTransform>(
        *bands,
        cmb_phase->currentIndex() == 1 ? SpectralExciseTransform::PhaseMode::Randomize
                                       : SpectralExciseTransform::PhaseMode::Preserve);
}



// ---------------------------------------------------------------------------
// Periodic Subtract — synchronous averaging of a periodic interferer
// ---------------------------------------------------------------------------
std::shared_ptr<ITransform> editPeriodicSubtract(QWidget* parent, const TrsHeader& h) {
    const double fs = fileSampleRateHz(h);

    QDialog d(parent);
    d.setWindowTitle("Periodic Subtract — parameters");
    auto* fl = new QFormLayout(&d);

    auto* blurb = new QLabel(
        "Folds the trace at the interferer's period, averages to recover its "
        "waveform, and subtracts that. Removes the fundamental <i>and every "
        "harmonic</i> in one pass, including whatever was never sinusoidal — "
        "and unlike a comb of notches it leaves no holes in the spectrum.<br><br>"
        "This works because the crypto operation is triggered and so repeats at "
        "the <i>trace</i> rate, while a free-running interferer repeats at its "
        "own. If the two are locked together — a converter clocked by the "
        "device, say — this will remove signal, so check SNR or a t-test both "
        "ways.");
    blurb->setWordWrap(true);
    fl->addRow(blurb);

    RateEntry re = addSampleRateRow(fl, h);

    auto* cmb_mode = new QComboBox;
    cmb_mode->addItem("Detect the period automatically");
    cmb_mode->addItem("Period, in samples");
    cmb_mode->addItem("Interferer frequency");
    fl->addRow("Specify by:", cmb_mode);

    auto* sp_period = new QDoubleSpinBox;
    sp_period->setRange(2.0, 1e9);
    sp_period->setDecimals(4);
    sp_period->setValue(1000.0);
    sp_period->setToolTip("Period in samples. Fractional values are supported and "
                          "often necessary — a switcher's period rarely lands on a "
                          "whole number of samples.");
    fl->addRow("Period (samples):", sp_period);

    FreqEntry fe = addFreqRow(fl, "Interferer frequency:", re, 2.0, 3,
        "The interferer's fundamental. Converted to a period using the sample "
        "rate above.");

    auto* sp_lo = new QSpinBox;
    sp_lo->setRange(2, 10000000);
    sp_lo->setValue(8);
    auto* sp_hi = new QSpinBox;
    sp_hi->setRange(3, 10000000);
    sp_hi->setValue(std::max(16, static_cast<int>(std::min<int64_t>(h.num_samples / 2, 100000))));
    sp_lo->setToolTip("Shortest period the automatic search will consider, in samples.");
    sp_hi->setToolTip("Longest period the automatic search will consider. Capped at "
                       "half the trace either way — a longer period leaves too few "
                       "repetitions to average.");
    fl->addRow("Auto: min period (samples):", sp_lo);
    fl->addRow("Auto: max period (samples):", sp_hi);

    auto* sp_corr = new QDoubleSpinBox;
    sp_corr->setRange(0.0, 1.0);
    sp_corr->setDecimals(2);
    sp_corr->setValue(0.30);
    sp_corr->setToolTip("How convincing the periodicity must be before anything is "
                         "subtracted. Below this, the trace is left untouched — "
                         "subtracting a template built from a period that isn't "
                         "really there would just add shaped noise.");
    fl->addRow("Auto: min correlation:", sp_corr);

    auto sync = [&]() {
        const int m = cmb_mode->currentIndex();
        sp_period->setEnabled(m == 1);
        fe.spin->setEnabled(m == 2);
        fe.unit->setEnabled(m == 2);
        fe.echo->setVisible(m == 2);
        sp_lo->setEnabled(m == 0);
        sp_hi->setEnabled(m == 0);
        sp_corr->setEnabled(m == 0);
    };
    QObject::connect(cmb_mode, QOverload<int>::of(&QComboBox::currentIndexChanged), &d,
            [&](int) { sync(); });
    sync();

    addOkCancel(fl, &d);
    if (d.exec() != QDialog::Accepted) return nullptr;

    double period = 0.0;      // 0 = auto
    const int mode = cmb_mode->currentIndex();
    if (mode == 1) {
        period = sp_period->value();
    } else if (mode == 2) {
        const double eff_fs = re.effectiveHz() > 0.0 ? re.effectiveHz() : fs;
        const double nrm = fe.normalized(eff_fs);
        if (nrm <= 0.0 || eff_fs <= 0.0) {
            QMessageBox::critical(parent, "Periodic Subtract",
                "Converting a frequency to a period needs a sample rate.\n\n"
                "Set one, or specify the period in samples instead.");
            return nullptr;
        }
        // period = fs / f, and f = nrm * fs/2, so period = 2 / nrm.
        period = 2.0 / nrm;
        if (period < 2.0) {
            QMessageBox::critical(parent, "Periodic Subtract",
                "That frequency is at or above Nyquist — its period would be "
                "under two samples, which this data cannot represent.");
            return nullptr;
        }
    }

    if (sp_hi->value() <= sp_lo->value() && mode == 0) {
        QMessageBox::critical(parent, "Periodic Subtract",
                              "The maximum period must exceed the minimum.");
        return nullptr;
    }
    return std::make_shared<PeriodicSubtractTransform>(
        period, sp_lo->value(), sp_hi->value(), sp_corr->value());
}

// ---------------------------------------------------------------------------
// Demodulate — shift a band to baseband and take its envelope
// ---------------------------------------------------------------------------
std::shared_ptr<ITransform> editDemodulate(QWidget* parent, const TrsHeader& h) {

    QDialog d(parent);
    d.setWindowTitle("Demodulate — parameters");
    auto* fl = new QFormLayout(&d);

    auto* blurb = new QLabel(
        "For when a carrier is not interference but the <i>transport</i>. On a "
        "mixed-signal chip, switching noise couples into the RF front end and is "
        "amplified, modulated onto the carrier and broadcast — notching it there "
        "would delete the signal. This selects the band around the carrier, "
        "shifts it to baseband and reports its envelope.<br><br>"
        "The same applies to clock-harmonic sidebands, where the activity is at "
        "f<sub>clk</sub> ± n/T rather than at f<sub>clk</sub> itself — so centre "
        "on the sideband, and make the bandwidth wide enough to contain it.");
    blurb->setWordWrap(true);
    fl->addRow(blurb);

    RateEntry re = addSampleRateRow(fl, h);
    FreqEntry fc = addFreqRow(fl, "Centre frequency:", re, 0.5, 0,
        "Centre of the band to bring down to baseband — the carrier, or the "
        "sideband you are after.");
    FreqEntry bw = addFreqRow(fl, "Half-bandwidth:", re, 0.05, 0,
        "How far either side of the centre to keep. Too narrow clips the "
        "modulation and flattens the envelope; too wide lets neighbouring "
        "interference back in. Start around the modulation bandwidth you expect.");

    auto* cmb_out = new QComboBox;
    cmb_out->addItem("Envelope (magnitude)");
    cmb_out->addItem("Baseband (real part)");
    cmb_out->setToolTip(
        "Envelope is the usual choice and is what an AM demodulator produces — "
        "the information rides on the carrier's amplitude.\n\n"
        "Baseband keeps the band shifted down but still oscillating, which is "
        "occasionally what you want to correlate against.");
    fl->addRow("Output:", cmb_out);

    addOkCancel(fl, &d);
    if (d.exec() != QDialog::Accepted) return nullptr;

    const double fs   = re.effectiveHz();
    const double c    = fc.normalized(fs);
    const double band = bw.normalized(fs);
    if (c < 0.0 || band <= 0.0) {
        QMessageBox::critical(parent, "Demodulate",
            "Centre and bandwidth could not both be resolved.\n\n"
            "Either set a sample rate, or enter them in × Nyquist units.");
        return nullptr;
    }
    if (c > 1.0) {
        QMessageBox::critical(parent, "Demodulate",
            QString("The centre works out to %1 × Nyquist, above the highest "
                     "frequency this data can represent.").arg(c, 0, 'f', 4));
        return nullptr;
    }
    return std::make_shared<ComplexDemodulateTransform>(
        static_cast<float>(c), static_cast<float>(band),
        cmb_out->currentIndex() == 1 ? ComplexDemodulateTransform::Output::Baseband
                                     : ComplexDemodulateTransform::Output::Envelope);
}

const RegisterTransformEditor reg_notch({"harmonic_notch",
    [](QWidget* parent, const TrsHeader& h, const Params&) { return editHarmonicNotch(parent, h); }});

const RegisterTransformEditor reg_excise({"spectral_excise",
    [](QWidget* parent, const TrsHeader& h, const Params& initial) {
        std::vector<SpectralBand> bands;
        decodeSpectralBands(paramText(initial, "bands").toStdString(), bands);
        return editSpectralExcise(parent, h, bands);
    }});

const RegisterTransformEditor reg_periodic({"periodic_subtract",
    [](QWidget* parent, const TrsHeader& h, const Params&) { return editPeriodicSubtract(parent, h); }});

const RegisterTransformEditor reg_demod({"demodulate",
    [](QWidget* parent, const TrsHeader& h, const Params&) { return editDemodulate(parent, h); }});

}  // namespace
