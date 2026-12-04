#include "spectral_leakage.h"
#include "trace_window.h"

#include "align.h"

#include <algorithm>
#include <cmath>
#include <numeric>

bool computeSpectralLeakageCore(
    TrsFile* file,
    const std::vector<std::shared_ptr<ITransform>>& pipeline,
    int32_t first, int32_t count,
    int64_t eff_first_sample, int64_t raw_ns,
    GroupBy group_by, int stft_window, int stft_hop, int win_fn,
    const std::vector<int32_t>& shifts, int32_t shifts_first_trace,
    int64_t read_lo, int64_t read_hi,
    const std::function<bool(int64_t, int64_t)>& progress,
    SpectralLeakageOut& out)
{
    // Traces past the end of the file are not there to read.
    first = std::max(0, first);
    count = std::min<int32_t>(count, file->header().num_traces - first);
    if (count <= 0) { out.err = "No traces in the range."; return false; }
    // Geometry is fixed up front from the *processed* sample count, so every
    // trace contributes the same shape and the flat accumulator can be folded
    // back into a plane at the end.
    const int64_t processed = processedCountForRaw(pipeline, raw_ns);

    STFTMagnitudeTransform stft(stft_window, stft_hop,
                                 static_cast<STFTMagnitudeTransform::Window>(win_fn));
    const int64_t n_bins    = stft_window / 2 + 1;
    const int64_t total     = stft.transformedCount(processed);
    const int64_t n_windows = (n_bins > 0) ? total / n_bins : 0;
    if (n_windows < 1) {
        out.err = "The selected region is shorter than one STFT window after "
                   "the pipeline. Use a smaller window or a wider region.";
        return false;
    }

    TTestAccumulator acc(static_cast<int32_t>(total));
    // Read, through the pipeline and the STFT on several threads; counted
    // and accumulated in trace order. A row has room for the raw read, every
    // pipeline stage and the STFT's output.
    constexpr int64_t kReadFailed = -1, kDiscarded = -2;
    const int threads = workerThreads();
    auto pipelines = pipelinePerThread(pipeline, threads);
    std::vector<STFTMagnitudeTransform> stfts(static_cast<size_t>(threads), stft);
    const bool done = readInParallel(count, std::max(peakCountForRaw(pipeline, raw_ns), total), threads,
        [&](int tid, int32_t k, float* buf) -> int64_t {
            const size_t t = static_cast<size_t>(tid);
            // Same contract as the t-test: a trace outside the alignment, or
            // one it discarded, is left out rather than used unshifted.
            const auto shift = shiftOf(shifts, shifts_first_trace, first + k);
            if (!shift) return kDiscarded;
            if (!readShiftedWindow(file, first + k, eff_first_sample + *shift, raw_ns, read_lo, read_hi, buf))
                return kReadFailed;
            const int64_t n = applyPipeline(pipelines[t], buf, raw_ns);
            stfts[t].reset();
            return stfts[t].apply(buf, n, 0);
        },
        [&](int32_t k, int64_t n, const float* buf) {
            const int32_t src_idx = first + k;
            const int group = group_by.groupOf(file->readData(src_idx));
            if (group < 0) { out.skipped++; return true; }
            if (n == kDiscarded) { out.discarded++; return true; }
            out.shift_seen.push_back(*shiftOf(shifts, shifts_first_trace, src_idx));
            if (n != total) { out.skipped++; return true; }
            acc.addTrace(group, buf, static_cast<int32_t>(total));
            return true;
        },
        [&](int32_t d, int32_t n_all) { return !progress || progress(d, n_all); });
    if (!done) { out.err = "Cancelled."; return false; }

    std::vector<float> tv;
    std::string cerr;
    if (!acc.compute(tv, cerr)) { out.err = QString::fromStdString(cerr); return false; }

    // Residual-misalignment summary. A spread comparable to (or larger than)
    // the STFT window means an event does not stay inside one window across
    // traces, so its energy is split between neighbouring windows and both
    // t-statistics are diluted.
    if (!out.shift_seen.empty()) {
        double mean = 0.0;
        for (int32_t v : out.shift_seen) mean += v;
        mean /= static_cast<double>(out.shift_seen.size());
        double var = 0.0;
        for (int32_t v : out.shift_seen) { const double d = v - mean; var += d * d; }
        out.shift_stddev = std::sqrt(var / static_cast<double>(out.shift_seen.size()));
        const auto mm = std::minmax_element(out.shift_seen.begin(), out.shift_seen.end());
        out.shift_span = *mm.second - *mm.first;
    }

    out.n_windows  = static_cast<int32_t>(n_windows);
    out.n_bins     = static_cast<int32_t>(n_bins);
    out.n_group[0] = acc.countGroup(0);
    out.n_group[1] = acc.countGroup(1);
    out.t_plane    = std::move(tv);

    // Collapse time away: the largest |t| any window reached at each
    // frequency. Max rather than mean because leakage is usually confined to a
    // few windows — the moment the operation of interest happens — and
    // averaging over a long quiet capture would bury it.
    out.max_abs_t.assign(static_cast<size_t>(n_bins), 0.0f);
    for (int64_t w = 0; w < n_windows; ++w)
        for (int64_t b = 0; b < n_bins; ++b) {
            const float v = std::abs(out.t_plane[static_cast<size_t>(w * n_bins + b)]);
            if (v > out.max_abs_t[static_cast<size_t>(b)])
                out.max_abs_t[static_cast<size_t>(b)] = v;
        }
    return true;
}

QString jitterWarning(const SpectralLeakageOut& out, int wlen) {
    if (out.shift_stddev <= 0.0) return {};
    const double ratio = static_cast<double>(wlen) / out.shift_stddev;
    if (ratio >= 4.0) return {};
    return QString("Residual misalignment is large for this window.\n\n"
                   "Shift spread: σ = %1 samples (full span %2), "
                   "STFT window: %3 samples — only %4× σ.\n\n"
                   "A leaking event will not stay inside the same window "
                   "across traces, so its energy is split between "
                   "neighbouring windows and every |t| here is diluted. "
                   "A flat result does not mean the device does not leak.\n\n"
                   "Try a window of at least %5 samples, raise the overlap "
                   "to 0.75, or align per tile so the alignment holds across "
                   "the whole region rather than only near one anchor.")
        .arg(out.shift_stddev, 0, 'f', 1)
        .arg(out.shift_span)
        .arg(wlen)
        .arg(ratio, 0, 'f', 1)
        .arg(static_cast<int64_t>(std::ceil(out.shift_stddev * 8.0)));
}
