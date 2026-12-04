#pragma once

// ---------------------------------------------------------------------------
// Leakage vs Frequency — a t-test run per (time window, frequency bin)
//
// The counterpart to spectral line detection, and the reason the detector can
// afford to be conservative. The detector answers "what narrowband energy is
// in this capture"; this answers "which of it actually leaks". A tall line
// that shows no t-statistic is interference, and excising it costs nothing;
// a band that lights up here is signal, and filtering it away would be the
// expensive mistake.
//
// It is also the frequency scan described in the screaming-channel literature,
// where exploitable leakage was found spread over hundreds of MHz — and where
// non-harmonic frequencies regularly beat the clock harmonics that
// interference-focused hardening assumes are the only thing worth protecting.
//
// The STFT is applied here rather than being left to the pipeline, so the
// window/bin geometry is known exactly and the result can be reshaped back
// into a time-frequency plane instead of arriving as one flat vector.
// ---------------------------------------------------------------------------

#include "processing.h"
#include "trs_file.h"
#include "ttest.h"

#include <QString>

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

struct SpectralLeakageOut {
    std::vector<float> t_plane;     // n_windows x n_bins, row-major
    std::vector<float> max_abs_t;   // per bin, reduced over all windows
    int32_t n_windows = 0;
    int32_t n_bins    = 0;
    int64_t n_group[2] = {0, 0};
    int32_t skipped   = 0;
    int32_t discarded = 0;
    QString err;

    // Every shift actually applied. Its spread is the *residual* misalignment
    // this run had to live with, and that is the number which decides whether
    // the time axis of the result means anything — see the warning that
    // the analysis builds from it.
    std::vector<int32_t> shift_seen;
    double  shift_stddev = 0.0;
    int32_t shift_span   = 0;
};

// Traces [first, first+count), raw samples [eff_first_sample, +raw_ns), put
// through `pipeline`, then an STFT of stft_window samples every stft_hop
// (win_fn: STFTMagnitudeTransform::Window), and a Welch t-test per cell.
// shifts (empty: none) are per trace from shifts_first_trace; reads are kept
// inside [read_lo, read_hi) when read_hi > read_lo. progress(done, total)
// returns false to cancel. False with out.err set on failure.

bool computeSpectralLeakageCore(
    TrsFile* file,
    const std::vector<std::shared_ptr<ITransform>>& pipeline,
    int32_t first, int32_t count,
    int64_t eff_first_sample, int64_t raw_ns,
    GroupBy group_by, int stft_window, int stft_hop, int win_fn,
    const std::vector<int32_t>& shifts, int32_t shifts_first_trace,
    int64_t read_lo, int64_t read_hi,
    const std::function<bool(int64_t, int64_t)>& progress,
    SpectralLeakageOut& out);

// The window is too short for the residual shift spread when it is under 4 σ:
// a leaking event then crosses window boundaries and every |t| is diluted. A
// warning saying so (with a window of 8 σ to try), or empty when it is fine.
QString jitterWarning(const SpectralLeakageOut& out, int stft_window);
