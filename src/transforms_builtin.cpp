// The built-in pipeline stages (processing.h), as registry entries.
//
// Their order is the order of the pipeline drop-down.
//
// Most list their params, and the GUI asks for them with the generic
// parameter dialog. The frequency-domain cleaners (Harmonic Notch onwards)
// take frequencies in Hz through their own editors instead, picked by
// editor_index (MainWindow::createTransform), which return the stage itself.
// describe() reads a stage's parameters back either way.

#include "transform_registry.h"

#include "dsp.h"

#include <algorithm>
#include <cmath>

namespace {

Params noParams(const ITransform&) { return {}; }

QStringList windowChoices() {
    QStringList names;
    for (int k = 0; k < kWindowKinds; k++) names << windowName(static_cast<WindowKind>(k));
    return names;
}

// "123 samples/trace (hop = 4)" for `window` and `hop` over n input samples.
QString windowsOut(int64_t n, int64_t window, int64_t hop, int64_t per_window) {
    if (n < window) return "Window larger than trace — no output";
    const int64_t nw = (n - window) / std::max<int64_t>(1, hop) + 1;
    return per_window == 1
        ? QString("%1 samples/trace  (hop = %2)").arg(nw).arg(hop)
        : QString("%1 windows × %2 bins = %3 samples/trace  (hop = %4)")
              .arg(nw).arg(per_window).arg(nw * per_window).arg(hop);
}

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
        t.params = {ParamSpec::integer("window", "Window size (samples)", 64, 2, 1'000'000)};
        t.make = [](const Params& p) {
            return std::make_shared<MovingAverageTransform>(static_cast<int>(paramInt(p, "window")));
        };
        t.describe = [](const ITransform& tx) {
            return Params{{"window", as<MovingAverageTransform>(tx).windowSize()}};
        };
        t.detail = [](const Params& p) { return QString("window=%1").arg(paramInt(p, "window")); };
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
        t.params = {
            ParamSpec::integer("window", "Window size (samples)", 64, 2, 1'000'000,
                               "Samples averaged into each output point."),
            ParamSpec::real("overlap", "Overlap (0-1)", 0.0, 0.0, 1.0, 2,
                            "Fraction of each window reused by the next one (0 = non-overlapping "
                            "blocks, closer to 1 = windows slide by just a few samples at a time)."),
        };
        t.preview = [](const Params& p, int64_t n) {
            const int64_t w = paramInt(p, "window");
            return windowsOut(n, w, std::max<int64_t>(1, std::llround(w * (1.0 - paramReal(p, "overlap")))), 1);
        };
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
        t.params = {ParamSpec::integer("stride", "Stride (keep every Nth sample)", 4, 2, 1'000'000)};
        t.make = [](const Params& p) {
            return std::make_shared<StrideResampleTransform>(static_cast<int>(paramInt(p, "stride")));
        };
        t.describe = [](const ITransform& tx) {
            return Params{{"stride", as<StrideResampleTransform>(tx).stride()}};
        };
        t.detail = [](const Params& p) { return QString("stride=%1").arg(paramInt(p, "stride")); };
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
        t.params = {ParamSpec::real("value", "Value added to every sample", 0.0, -1e9, 1e9, 6)};
        t.make = [](const Params& p) {
            return std::make_shared<OffsetTransform>(static_cast<float>(paramReal(p, "value")));
        };
        t.describe = [](const ITransform& tx) {
            return Params{{"value", as<OffsetTransform>(tx).offset()}};
        };
        t.detail = [](const Params& p) { return QString("+%1").arg(paramReal(p, "value")); };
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
        t.params = {ParamSpec::real("factor", "Factor multiplied with every sample", 1.0, -1e9, 1e9, 6)};
        t.make = [](const Params& p) {
            return std::make_shared<ScaleTransform>(static_cast<float>(paramReal(p, "factor")));
        };
        t.describe = [](const ITransform& tx) {
            return Params{{"factor", as<ScaleTransform>(tx).scale()}};
        };
        t.detail = [](const Params& p) { return QString("×%1").arg(paramReal(p, "factor")); };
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
        t.params = {ParamSpec::choice("window_fn", "Window function", windowChoices(),
                                      static_cast<int>(WindowKind::Hann))};
        t.make = [](const Params& p) {
            return std::make_shared<FFTMagnitudeTransform>(
                static_cast<FFTMagnitudeTransform::Window>(paramInt(p, "window_fn")));
        };
        t.describe = [](const ITransform& tx) {
            return Params{{"window_fn", static_cast<int>(as<FFTMagnitudeTransform>(tx).window())}};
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
        t.params = {
            ParamSpec::integer("window", "Window size (samples)", 256, 4, 1 << 20,
                               "Samples per FFT window. Powers of 2 are fastest."),
            ParamSpec::integer("hop", "Hop (samples)", 128, 1, 1 << 20,
                               "How far each window moves on from the last one; half the window "
                               "size is the usual choice."),
            ParamSpec::choice("window_fn", "Window function", windowChoices(),
                              static_cast<int>(WindowKind::Hann)),
        };
        t.preview = [](const Params& p, int64_t n) {
            const int64_t w = paramInt(p, "window");
            return windowsOut(n, w, paramInt(p, "hop"), w / 2 + 1);
        };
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
        t.params = {ParamSpec::real("std", "Noise level (× the trace's std)", 0.1, 0.0, 1e6, 4,
                                    "0.1 adds noise with σ = 10 % of each trace's own standard deviation.")};
        t.make = [](const Params& p) {
            return std::make_shared<GaussianNoiseTransform>(static_cast<float>(paramReal(p, "std")));
        };
        t.describe = [](const ITransform& tx) {
            return Params{{"std", as<GaussianNoiseTransform>(tx).noiseStd()}};
        };
        t.detail = [](const Params& p) { return QString("σ=%1").arg(paramReal(p, "std")); };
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
        t.params = {
            ParamSpec::choice("type", "Type", {"Lowpass", "Highpass", "Bandpass", "Notch"}),
            ParamSpec::real("cutoff", "Cutoff (× Nyquist, 0-1)", 0.1, 0.001, 0.999, 3,
                            "Fraction of Nyquist (half the sample rate) — TRS files don't reliably "
                            "carry a real sample rate, so the cutoff is relative to it instead of Hz.\n"
                            "0.1 = 10% of Nyquist. Lower = more smoothing (lowpass) or more "
                            "high-frequency content removed (highpass)."),
            ParamSpec::real("q", "Q", 0.707, 0.05, 20.0, 3,
                            "Lowpass/Highpass: 0.707 (1/√2) is the maximally-flat response; higher "
                            "peaks near the cutoff.\nBandpass/Notch: higher Q = narrower band/notch."),
            ParamSpec::boolean("zero_phase", "Zero-phase (forwards, then backwards)", false,
                               "A causal filter delays different frequencies by different amounts, "
                               "which smears leakage along the time axis. Running it forwards and "
                               "then backwards cancels the phase exactly. The stop band gets twice "
                               "as deep in dB, and the whole trace is needed at once, so a chunked "
                               "export switches to whole-trace reads."),
        };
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
            static const char* const kTypes[] = {"Lowpass", "Highpass", "Bandpass", "Notch"};
            return QString("%1, cutoff=%2, Q=%3%4")
                .arg(kTypes[std::clamp<int64_t>(paramInt(p, "type"), 0, 3)])
                .arg(paramReal(p, "cutoff")).arg(paramReal(p, "q"))
                .arg(paramBool(p, "zero_phase") ? ", zero-phase" : "");
        };
        // The stage is called "<Type> Filter (…)".
        t.matches = [](const QString& n) { return n.contains(" Filter ("); };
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
        t.editor_index = 11;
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
        t.editor_index = 12;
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
        t.editor_index = 13;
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
        t.editor_index = 14;
        r.add(std::move(t));
    }
}
