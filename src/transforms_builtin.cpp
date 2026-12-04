// The built-in pipeline stages (processing.h), as registry entries.
//
// Their order is the order of the pipeline drop-down. legacy_index is the
// number chain files stored before stages had ids, and from_legacy reads the
// fixed fields those files used: both must stay exactly as they are, or old
// chain files stop loading as what they were saved as.
//
// None of them lists params: each has its own editor in the GUI
// (MainWindow::createTransform), which returns the stage itself; describe()
// reads its parameters back.

#include "transform_registry.h"

namespace {

Params noParams(const ITransform&) { return {}; }
Params noLegacyParams(const QJsonObject&) { return {}; }

template <class T>
const T& as(const ITransform& tx) {
    // The caller knows which entry built tx (it asked that entry's editor for
    // it), so the concrete type is known: no RTTI needed.
    return static_cast<const T&>(tx);
}

}  // namespace

void registerBuiltinTransforms(TransformRegistry& r) {
    // ---- 0: Absolute Value ----
    {
        TransformInfo t;
        t.id = "abs";
        t.name = "Absolute Value";
        t.summary = "|x| for every sample.";
        t.use_for =
            "Rectifying before smoothing or resampling, so positive and negative swings "
            "don't cancel. Absolute Value → Moving Average gives an energy-like envelope "
            "that makes operations easy to spot and to align on.";
        t.watch_out =
            "The sign is gone, so don't keep it for analyses where the sign of the "
            "leakage matters.";
        t.doc_anchor = "absolute-value";
        t.make = [](const Params&) { return std::make_shared<AbsTransform>(); };
        t.describe = noParams;
        t.detail = [](const Params&) { return QString(); };
        t.legacy_index = 0;
        t.from_legacy = noLegacyParams;
        r.add(std::move(t));
    }
    // ---- 1: Negate ----
    {
        TransformInfo t;
        t.id = "negate";
        t.name = "Negate";
        t.summary = "−x for every sample.";
        t.use_for = "Flipping probe polarity so the peaks you align on point upwards.";
        t.watch_out = "Doesn't change t-test or SNR magnitudes; it only flips signs.";
        t.doc_anchor = "negate";
        t.make = [](const Params&) { return std::make_shared<NegateTransform>(); };
        t.describe = noParams;
        t.detail = [](const Params&) { return QString(); };
        t.legacy_index = 1;
        t.from_legacy = noLegacyParams;
        r.add(std::move(t));
    }
    // ---- 2: Moving Average ----
    {
        TransformInfo t;
        t.id = "moving_average";
        t.name = "Moving Average";
        t.summary = "Mean of the last w samples (causal smoothing).";
        t.use_for =
            "Removing high-frequency noise; combined with Absolute Value it gives an envelope.";
        t.watch_out =
            "Delays features by about w/2 samples, and the first w−1 output samples are a "
            "start-up transient. A large w blurs short leakage peaks.";
        t.doc_anchor = "moving-average";
        t.make = [](const Params& p) {
            return std::make_shared<MovingAverageTransform>(static_cast<int>(paramInt(p, "window")));
        };
        t.describe = [](const ITransform& tx) {
            return Params{{"window", as<MovingAverageTransform>(tx).windowSize()}};
        };
        t.detail = [](const Params& p) { return QString("window=%1").arg(paramInt(p, "window")); };
        t.legacy_index = 2;
        t.from_legacy = [](const QJsonObject& o) {
            return Params{{"window", o.value("i_window").toInt()}};
        };
        r.add(std::move(t));
    }
    // ---- 3: Window Resample ----
    {
        TransformInfo t;
        t.id = "window_resample";
        t.name = "Window Resample (avg)";
        t.stage_prefix = "Window Resample";
        t.summary = "Average blocks of w samples — shrinks traces, keeps the energy.";
        t.use_for =
            "Making long, oversampled captures smaller so every analysis runs faster and "
            "needs less memory.";
        t.watch_out = "Lowers time resolution; averaging also acts as a low-pass filter.";
        t.doc_anchor = "window-resample";
        t.make = [](const Params& p) {
            return std::make_shared<WindowResampleTransform>(
                static_cast<int>(paramInt(p, "window")),
                static_cast<float>(paramReal(p, "overlap")));
        };
        t.describe = [](const ITransform& tx) {
            const auto& w = as<WindowResampleTransform>(tx);
            return Params{{"window", w.windowSize()}, {"overlap", w.overlap()}};
        };
        t.detail = [](const Params& p) {
            return QString("window=%1, overlap=%2")
                .arg(paramInt(p, "window")).arg(paramReal(p, "overlap"), 0, 'f', 2);
        };
        t.legacy_index = 3;
        t.from_legacy = [](const QJsonObject& o) {
            return Params{{"window", o.value("i_window").toInt()},
                          {"overlap", o.value("d_overlap").toDouble()}};
        };
        r.add(std::move(t));
    }
    // ---- 4: Stride Resample ----
    {
        TransformInfo t;
        t.id = "stride_resample";
        t.name = "Stride Resample (pick every Nth)";
        t.short_name = "Stride Resample";
        t.summary = "Keep every N-th sample, drop the rest.";
        t.use_for = "Quick decimation of data that is already band-limited.";
        t.watch_out =
            "No averaging, so high-frequency noise aliases (folds down) into the result. "
            "Prefer Window Resample, or a lowpass Filter first.";
        t.doc_anchor = "stride-resample";
        t.make = [](const Params& p) {
            return std::make_shared<StrideResampleTransform>(static_cast<int>(paramInt(p, "stride")));
        };
        t.describe = [](const ITransform& tx) {
            return Params{{"stride", as<StrideResampleTransform>(tx).stride()}};
        };
        t.detail = [](const Params& p) { return QString("stride=%1").arg(paramInt(p, "stride")); };
        t.legacy_index = 4;
        t.from_legacy = [](const QJsonObject& o) {
            return Params{{"stride", o.value("i_stride").toInt()}};
        };
        r.add(std::move(t));
    }
    // ---- 5: Offset ----
    {
        TransformInfo t;
        t.id = "offset";
        t.name = "Offset  (add constant)";
        t.short_name = "Offset";
        t.summary = "Add a constant to every sample.";
        t.use_for = "Removing a DC level or lining up baselines for display.";
        t.watch_out = "Has no effect on t-test, SNR or correlation results.";
        t.doc_anchor = "offset";
        t.make = [](const Params& p) {
            return std::make_shared<OffsetTransform>(static_cast<float>(paramReal(p, "value")));
        };
        t.describe = [](const ITransform& tx) {
            return Params{{"value", as<OffsetTransform>(tx).offset()}};
        };
        t.detail = [](const Params& p) { return QString("+%1").arg(paramReal(p, "value")); };
        t.legacy_index = 5;
        t.from_legacy = [](const QJsonObject& o) {
            return Params{{"value", o.value("d_value").toDouble()}};
        };
        r.add(std::move(t));
    }
    // ---- 6: Scale ----
    {
        TransformInfo t;
        t.id = "scale";
        t.name = "Scale   (multiply by constant)";
        t.short_name = "Scale";
        t.summary = "Multiply every sample by a constant.";
        t.use_for = "Converting ADC codes to volts, or normalising for display.";
        t.watch_out =
            "Has no effect on t-test or correlation results (a negative factor only flips the sign).";
        t.doc_anchor = "scale";
        t.make = [](const Params& p) {
            return std::make_shared<ScaleTransform>(static_cast<float>(paramReal(p, "factor")));
        };
        t.describe = [](const ITransform& tx) {
            return Params{{"factor", as<ScaleTransform>(tx).scale()}};
        };
        t.detail = [](const Params& p) { return QString("×%1").arg(paramReal(p, "factor")); };
        t.legacy_index = 6;
        t.from_legacy = [](const QJsonObject& o) {
            return Params{{"factor", o.value("d_value").toDouble()}};
        };
        r.add(std::move(t));
    }
    // ---- 7: FFT Magnitude ----
    {
        TransformInfo t;
        t.id = "fft_magnitude";
        t.name = "FFT Magnitude";
        t.summary = "Replace each trace by its amplitude spectrum.";
        t.use_for =
            "Frequency-domain analysis of misaligned traces: magnitude ignores time "
            "shifts, so a t-test or CPA then shows which frequencies leak.";
        t.watch_out = "All timing is lost. To see when and at which frequency, use STFT Magnitude.";
        t.doc_anchor = "fft-magnitude";
        t.make = [](const Params& p) {
            return std::make_shared<FFTMagnitudeTransform>(
                static_cast<FFTMagnitudeTransform::Window>(paramInt(p, "window_fn")));
        };
        t.describe = [](const ITransform& tx) {
            return Params{{"window_fn", static_cast<int>(as<FFTMagnitudeTransform>(tx).window())}};
        };
        t.detail = [](const Params& p) {
            return QString("window fn #%1").arg(paramInt(p, "window_fn"));
        };
        t.legacy_index = 7;
        t.from_legacy = [](const QJsonObject& o) {
            return Params{{"window_fn", o.value("i_choice").toInt()}};
        };
        r.add(std::move(t));
    }
    // ---- 8: STFT Magnitude ----
    {
        TransformInfo t;
        t.id = "stft_magnitude";
        t.name = "STFT Magnitude";
        t.summary = "Spectra of sliding windows, concatenated (short-time FFT).";
        t.use_for =
            "Frequency-domain t-test/CPA that keeps coarse timing and tolerates jitter "
            "smaller than one window.";
        t.watch_out =
            "Size the window for the jitter, not the frequency resolution. The output is "
            "windows × bins long, window after window.";
        t.doc_anchor = "stft-magnitude";
        t.make = [](const Params& p) {
            return std::make_shared<STFTMagnitudeTransform>(
                static_cast<int>(paramInt(p, "window")), static_cast<int>(paramInt(p, "hop")),
                static_cast<STFTMagnitudeTransform::Window>(paramInt(p, "window_fn")));
        };
        t.describe = [](const ITransform& tx) {
            const auto& s = as<STFTMagnitudeTransform>(tx);
            return Params{{"window", s.windowSize()},
                          {"hop", s.hopSize()},
                          {"window_fn", static_cast<int>(s.window())}};
        };
        t.detail = [](const Params& p) {
            return QString("window=%1, hop=%2").arg(paramInt(p, "window")).arg(paramInt(p, "hop"));
        };
        t.legacy_index = 8;
        t.from_legacy = [](const QJsonObject& o) {
            return Params{{"window", o.value("i_window").toInt()},
                          {"hop", o.value("i_hop").toInt()},
                          {"window_fn", o.value("i_choice").toInt()}};
        };
        r.add(std::move(t));
    }
    // ---- 9: Gaussian Noise ----
    {
        TransformInfo t;
        t.id = "gaussian_noise";
        t.name = "Gaussian Noise";
        t.summary = "Add random noise scaled to each trace's standard deviation.";
        t.use_for = "Robustness checks: how much extra noise before the leakage disappears.";
        t.watch_out = "Never leave it in for a real assessment — it is random on every run.";
        t.doc_anchor = "gaussian-noise";
        t.make = [](const Params& p) {
            return std::make_shared<GaussianNoiseTransform>(static_cast<float>(paramReal(p, "std")));
        };
        t.describe = [](const ITransform& tx) {
            return Params{{"std", as<GaussianNoiseTransform>(tx).noiseStd()}};
        };
        t.detail = [](const Params& p) { return QString("σ=%1").arg(paramReal(p, "std")); };
        t.legacy_index = 9;
        t.from_legacy = [](const QJsonObject& o) {
            return Params{{"std", o.value("d_value").toDouble()}};
        };
        r.add(std::move(t));
    }
    // ---- 10: Filter ----
    {
        TransformInfo t;
        t.id = "filter";
        t.name = "Filter (Lowpass/Highpass/Bandpass/Notch)";
        t.short_name = "Filter";
        t.summary = "2nd-order lowpass / highpass / bandpass / notch filter.";
        t.use_for =
            "Lowpass to remove HF noise, highpass to remove drift, bandpass to isolate a "
            "clock band, notch for one interfering tone.";
        t.watch_out =
            "A causal filter shifts features in time. Tick Zero-phase to avoid that "
            "(the filter then needs the whole trace at once).";
        t.doc_anchor = "filter";
        t.make = [](const Params& p) {
            auto f = std::make_shared<BiquadFilterTransform>(
                static_cast<BiquadFilterTransform::FilterType>(paramInt(p, "type")),
                static_cast<float>(paramReal(p, "cutoff")), static_cast<float>(paramReal(p, "q")));
            f->setZeroPhase(paramBool(p, "zero_phase"));
            return f;
        };
        t.describe = [](const ITransform& tx) {
            const auto& f = as<BiquadFilterTransform>(tx);
            return Params{{"type", static_cast<int>(f.type())},
                          {"cutoff", f.cutoff()},
                          {"q", f.q()},
                          {"zero_phase", f.zeroPhase()}};
        };
        t.detail = [](const Params& p) {
            return QString("type#%1, cutoff=%2, Q=%3%4")
                .arg(paramInt(p, "type")).arg(paramReal(p, "cutoff")).arg(paramReal(p, "q"))
                .arg(paramBool(p, "zero_phase") ? ", zero-phase" : "");
        };
        // The stage is called "<Type> Filter (…)".
        t.matches = [](const QString& n) { return n.contains(" Filter ("); };
        t.legacy_index = 10;
        t.from_legacy = [](const QJsonObject& o) {
            return Params{{"type", o.value("i_choice").toInt()},
                          {"cutoff", o.value("d_cutoff").toDouble()},
                          {"q", o.value("d_q").toDouble()},
                          {"zero_phase", o.value("zero_phase").toBool(false)}};
        };
        r.add(std::move(t));
    }
    // ---- 11: Harmonic Notch ----
    {
        TransformInfo t;
        t.id = "harmonic_notch";
        t.name = "Harmonic Notch (comb at f0, 2·f0, …)";
        t.short_name = "Harmonic Notch";
        t.summary = "Notches at f0, 2·f0, 3·f0, … — removes a known interferer and its harmonics.";
        t.use_for = "A clock or DC-DC converter at a known frequency.";
        t.watch_out =
            "Leakage can live at those harmonics too — measure SNR or a t-test before and after.";
        t.doc_anchor = "harmonic-notch";
        t.make = [](const Params& p) {
            return std::make_shared<HarmonicNotchTransform>(
                static_cast<float>(paramReal(p, "f0")), static_cast<int>(paramInt(p, "harmonics", 1)),
                static_cast<float>(paramReal(p, "q")), paramBool(p, "odd_only"),
                paramBool(p, "zero_phase"));
        };
        t.describe = [](const ITransform& tx) {
            const auto& h = as<HarmonicNotchTransform>(tx);
            return Params{{"f0", h.f0()},
                          {"harmonics", h.harmonics()},
                          {"q", h.q()},
                          {"odd_only", h.oddOnly()},
                          {"zero_phase", h.zeroPhase()}};
        };
        t.detail = [](const Params& p) {
            return QString("f0=%1, %2%3, Q=%4, %5")
                .arg(paramReal(p, "f0")).arg(paramInt(p, "harmonics", 1))
                .arg(paramBool(p, "odd_only") ? " odd" : "").arg(paramReal(p, "q"))
                .arg(paramBool(p, "zero_phase") ? "zero-phase" : "causal");
        };
        t.legacy_index = 11;
        t.from_legacy = [](const QJsonObject& o) {
            return Params{{"f0", o.value("d_cutoff").toDouble()},
                          {"harmonics", o.value("n_harmonics").toInt(1)},
                          {"q", o.value("d_q").toDouble()},
                          {"odd_only", o.value("odd_only").toBool(false)},
                          {"zero_phase", o.value("zero_phase").toBool(false)}};
        };
        r.add(std::move(t));
    }
    // ---- 12: Spectral Excise ----
    {
        TransformInfo t;
        t.id = "spectral_excise";
        t.name = "Spectral Line Excision";
        t.short_name = "Spectral Excise";
        t.summary = "Flatten listed narrowband lines to the surrounding noise floor.";
        t.use_for =
            "The best general way to remove spectral lines found with Analyze › FFT "
            "Spectrum › Detect spectral lines. No phase distortion.";
        t.watch_out =
            "Needs the whole trace. Widen the band for a carrier that sits between FFT bins.";
        t.doc_anchor = "spectral-line-excision";
        t.make = [](const Params& p) {
            std::vector<SpectralBand> b;
            // A band list that fails to parse would silently become a no-op stage,
            // which is the safe direction: an excision that does nothing is far
            // better than one applied to bands nobody asked for.
            decodeSpectralBands(paramText(p, "bands").toStdString(), b);
            return std::make_shared<SpectralExciseTransform>(
                std::move(b),
                paramInt(p, "phase") == 1 ? SpectralExciseTransform::PhaseMode::Randomize
                                          : SpectralExciseTransform::PhaseMode::Preserve);
        };
        t.describe = [](const ITransform& tx) {
            const auto& s = as<SpectralExciseTransform>(tx);
            return Params{
                {"bands", QString::fromStdString(encodeSpectralBands(s.bands()))},
                {"phase", s.phaseMode() == SpectralExciseTransform::PhaseMode::Randomize ? 1 : 0}};
        };
        t.detail = [](const Params& p) {
            std::vector<SpectralBand> b;
            decodeSpectralBands(paramText(p, "bands").toStdString(), b);
            return QString("%1 band%2, %3 phase")
                .arg(b.size()).arg(b.size() == 1 ? "" : "s")
                .arg(paramInt(p, "phase") == 1 ? "random" : "keep");
        };
        t.legacy_index = 12;
        t.from_legacy = [](const QJsonObject& o) {
            return Params{{"bands", o.value("bands").toString()},
                          {"phase", o.value("phase_mode").toInt(0)}};
        };
        r.add(std::move(t));
    }
    // ---- 13: Periodic Subtract ----
    {
        TransformInfo t;
        t.id = "periodic_subtract";
        t.name = "Periodic Subtract (remove a periodic interferer)";
        t.short_name = "Periodic Subtract";
        t.summary = "Learn the interferer's repeating waveform and subtract it.";
        t.use_for =
            "Periodic but non-sinusoidal interference such as a switching converter; "
            "removes every harmonic without punching notches.";
        t.watch_out =
            "If the interferer is locked to the device's clock or trigger, this removes signal.";
        t.doc_anchor = "periodic-subtract";
        t.make = [](const Params& p) {
            return std::make_shared<PeriodicSubtractTransform>(
                paramReal(p, "period"), paramInt(p, "period_min", 8),
                paramInt(p, "period_max", 100000), paramReal(p, "min_corr", 0.3));
        };
        t.describe = [](const ITransform& tx) {
            const auto& s = as<PeriodicSubtractTransform>(tx);
            return Params{{"period", s.period()},
                          {"period_min", static_cast<double>(s.autoMin())},
                          {"period_max", static_cast<double>(s.autoMax())},
                          {"min_corr", s.autoMinCorrelation()}};
        };
        t.detail = [](const Params& p) {
            const double period = paramReal(p, "period");
            return period > 0.0
                ? QString("T=%1 samples").arg(period)
                : QString("auto T in [%1, %2]")
                      .arg(paramInt(p, "period_min", 8)).arg(paramInt(p, "period_max", 100000));
        };
        t.legacy_index = 13;
        t.from_legacy = [](const QJsonObject& o) {
            return Params{{"period", o.value("d_period").toDouble(0.0)},
                          {"period_min", o.value("period_min").toDouble(8)},
                          {"period_max", o.value("period_max").toDouble(100000)},
                          {"min_corr", o.value("d_period_corr").toDouble(0.3)}};
        };
        r.add(std::move(t));
    }
    // ---- 14: Demodulate ----
    {
        TransformInfo t;
        t.id = "demodulate";
        t.name = "Demodulate (band → baseband envelope)";
        t.short_name = "Demodulate";
        t.summary = "Shift a band down to baseband and take its envelope (AM demodulation).";
        t.use_for =
            "When the leakage rides on a carrier — RF coupling, clock sidebands — instead "
            "of the carrier being noise.";
        t.watch_out =
            "Notching that carrier would delete the signal; make the bandwidth wide enough "
            "for the modulation.";
        t.doc_anchor = "demodulate";
        t.make = [](const Params& p) {
            return std::make_shared<ComplexDemodulateTransform>(
                static_cast<float>(paramReal(p, "center")),
                static_cast<float>(paramReal(p, "bandwidth")),
                paramInt(p, "output") == 1 ? ComplexDemodulateTransform::Output::Baseband
                                           : ComplexDemodulateTransform::Output::Envelope);
        };
        t.describe = [](const ITransform& tx) {
            const auto& d = as<ComplexDemodulateTransform>(tx);
            return Params{
                {"center", d.center()},
                {"bandwidth", d.bandwidth()},
                {"output", d.output() == ComplexDemodulateTransform::Output::Baseband ? 1 : 0}};
        };
        t.detail = [](const Params& p) {
            return QString("f=%1, BW=±%2, %3")
                .arg(paramReal(p, "center")).arg(paramReal(p, "bandwidth"))
                .arg(paramInt(p, "output") == 1 ? "baseband" : "envelope");
        };
        t.legacy_index = 14;
        t.from_legacy = [](const QJsonObject& o) {
            return Params{{"center", o.value("d_cutoff").toDouble()},
                          {"bandwidth", o.value("d_bandwidth").toDouble(0.0)},
                          {"output", o.value("i_choice").toInt()}};
        };
        r.add(std::move(t));
    }
}
