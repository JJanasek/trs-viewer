#pragma once

// Sample-rate and frequency inputs for dialogs that work in real frequency
// units. Header-only; for the main window and GUI modules.

#include "spectral.h"
#include "theme.h"
#include "trs_file.h"

#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QString>
#include <QWidget>

#include <algorithm>
#include <cmath>

// ---------------------------------------------------------------------------
// Frequency-domain dialog plumbing
//
// Everything that removes narrowband interference is configured in real
// frequency units, because that is how the interference is known: "the BLE
// carrier", "the switcher runs at 2 MHz", "13.56 MHz reader field". But the
// transforms themselves only ever see fractions of Nyquist (TRS files can't be
// relied on to carry a sample rate — see BiquadFilterTransform::cutoff), so
// every such dialog needs the same two pieces: a way to establish the sample
// rate, and a frequency entry that converts through it while showing the user
// both numbers. These helpers are that, shared rather than re-typed three
// times.
// ---------------------------------------------------------------------------
inline const double kRateUnitMul[4] = {1.0, 1e3, 1e6, 1e9};
inline const char*  kRateUnitName[4] = {"Hz", "kHz", "MHz", "GHz"};

// One unit for a whole frequency axis that reaches `top_hz`, so the ticks
// don't mix prefixes ("12.3k" next to "450").
struct FreqUnit { double scale; const char* name; };
inline FreqUnit freqUnitFor(double top_hz) {
    for (int i = 3; i > 0; i--)
        if (top_hz >= kRateUnitMul[i]) return {kRateUnitMul[i], kRateUnitName[i]};
    return {1.0, "Hz"};
}

struct RateEntry {
    QDoubleSpinBox* spin = nullptr;
    QComboBox*      unit = nullptr;
    double          file_rate_hz = 0.0;   // 0 when the file doesn't say

    // The rate to actually use: an explicit override beats file metadata,
    // and 0 means "unknown", which callers must handle rather than divide by.
    double effectiveHz() const {
        if (spin && spin->value() > 0.0) {
            const int ui = unit ? unit->currentIndex() : 0;
            return spin->value() * kRateUnitMul[(ui >= 0 && ui < 4) ? ui : 0];
        }
        return file_rate_hz;
    }
};

// scale_x is seconds/sample in TRS. A value of exactly 1.0 is the field's
// default, i.e. "not set" — treating that as 1 sample/second would put every
// frequency axis in the wrong place, so it counts as unknown.
inline double fileSampleRateHz(const TrsHeader& h) {
    return (h.scale_x > 0.0f && h.scale_x < 1.0f)
               ? 1.0 / static_cast<double>(h.scale_x) : 0.0;
}

// `no_rate_hint`: what to tell the user when the file has no sample rate.
inline RateEntry addSampleRateRow(QFormLayout* fl, const TrsHeader& h,
                                  const QString& no_rate_hint = QString()) {
    RateEntry re;
    re.file_rate_hz = fileSampleRateHz(h);

    re.spin = new QDoubleSpinBox;
    re.spin->setRange(0.0, 1e7);
    re.spin->setDecimals(4);
    re.spin->setValue(0.0);
    re.spin->setSpecialValueText(re.file_rate_hz > 0.0 ? "Use file metadata" : "Not set");
    re.unit = new QComboBox;
    for (const char* u : kRateUnitName) re.unit->addItem(u);
    re.unit->setCurrentIndex(2);   // MHz — the usual SCA capture range

    auto* row = new QWidget;
    auto* hl  = new QHBoxLayout(row);
    hl->setContentsMargins(0, 0, 0, 0);
    hl->addWidget(re.spin);
    hl->addWidget(re.unit);
    fl->addRow("Sample rate:", row);

    auto* hint = new QLabel(
        re.file_rate_hz > 0.0
            ? QString("File metadata implies %1 samples/sec — leave at 0 to use it.")
                  .arg(re.file_rate_hz, 0, 'g', 6)
            : !no_rate_hint.isEmpty() ? no_rate_hint
            : QString("This file carries no sample rate. Set one here to enter "
                       "frequencies in Hz; otherwise use × Nyquist."));
    hint->setWordWrap(true);
    hint->setStyleSheet(themeHintStyle());
    fl->addRow("", hint);
    return re;
}

// A frequency the user types, in whichever unit they pick. Unit index 0 is
// "× Nyquist" (the transforms' native unit, always available); 1-4 are real
// frequencies and need a sample rate.
struct FreqEntry {
    QDoubleSpinBox* spin = nullptr;
    QComboBox*      unit = nullptr;
    QLabel*         echo = nullptr;

    // Fraction of Nyquist, or -1 when the user asked for Hz and no sample
    // rate is available to convert with.
    double normalized(double fs_hz) const {
        if (!spin || !unit) return -1.0;
        const int ui = unit->currentIndex();
        if (ui == 0) return spin->value();
        if (fs_hz <= 0.0) return -1.0;
        return hzToNormalized(spin->value() * kRateUnitMul[ui - 1], fs_hz);
    }
};

// Keeps a live "= 0.1234 × Nyquist (= 12.3 MHz)" readout under a frequency
// entry. Showing both numbers is the point: normalised frequency is what the
// transform stores and what a saved chain replays, so the user needs to see it
// even while typing MHz.
inline void wireFreqEcho(FreqEntry& fe, const RateEntry& re) {
    auto update = [fe, re]() {   // by value: the handles may be locals of the caller
        const double fs = re.effectiveHz();
        const double nrm = fe.normalized(fs);
        if (nrm < 0.0) {
            fe.echo->setText("needs a sample rate to convert");
            fe.echo->setStyleSheet(themeErrorStyle());
            return;
        }
        QString txt = QString("= %1 × Nyquist").arg(nrm, 0, 'f', 6);
        if (fs > 0.0) {
            const double hz = nrm * fs / 2.0;
            int u = 0;
            if      (hz >= 1e9) u = 3;
            else if (hz >= 1e6) u = 2;
            else if (hz >= 1e3) u = 1;
            txt += QString("  (= %1 %2)").arg(hz / kRateUnitMul[u], 0, 'f', 4)
                                          .arg(kRateUnitName[u]);
        }
        if (nrm >= 1.0) txt += "  — at or past Nyquist, will be ignored";
        fe.echo->setText(txt);
        fe.echo->setStyleSheet(nrm >= 1.0 ? themeErrorStyle() : themeHintStyle());
    };
    QObject::connect(fe.spin, QOverload<double>::of(&QDoubleSpinBox::valueChanged), fe.echo, update);
    QObject::connect(fe.unit, QOverload<int>::of(&QComboBox::currentIndexChanged),
                     fe.echo, update);
    QObject::connect(re.spin, QOverload<double>::of(&QDoubleSpinBox::valueChanged), fe.echo, update);
    QObject::connect(re.unit, QOverload<int>::of(&QComboBox::currentIndexChanged),
                     fe.echo, update);
    update();
}

inline FreqEntry addFreqRow(QFormLayout* fl, const QString& label,
                            const RateEntry& re, double default_value,
                            int default_unit, const QString& tooltip) {
    FreqEntry fe;
    fe.spin = new QDoubleSpinBox;
    fe.spin->setRange(0.0, 1e9);
    fe.spin->setDecimals(6);
    fe.spin->setValue(default_value);
    fe.spin->setToolTip(tooltip);
    fe.unit = new QComboBox;
    fe.unit->addItem("× Nyquist");
    for (const char* u : kRateUnitName) fe.unit->addItem(u);
    fe.unit->setCurrentIndex(default_unit);

    auto* row = new QWidget;
    auto* hl  = new QHBoxLayout(row);
    hl->setContentsMargins(0, 0, 0, 0);
    hl->addWidget(fe.spin);
    hl->addWidget(fe.unit);
    fl->addRow(label, row);

    fe.echo = new QLabel;
    fe.echo->setWordWrap(true);
    fl->addRow("", fe.echo);
    wireFreqEcho(fe, re);
    return fe;
}
