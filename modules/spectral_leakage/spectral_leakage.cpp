#include "spectral_leakage.h"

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
    const TrsHeader& h = file->header();
    if (read_hi <= read_lo) { read_lo = 0; read_hi = h.num_samples; }

    // Geometry is fixed up front from the *processed* sample count, so every
    // trace contributes the same shape and the flat accumulator can be folded
    // back into a plane at the end.
    int64_t processed = raw_ns;
    for (const auto& t : pipeline) processed = t->transformedCount(processed);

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
    std::vector<float> buf(static_cast<size_t>(std::max<int64_t>(raw_ns, total)));

    for (int32_t ti = 0; ti < count; ++ti) {
        if (progress && !progress(ti, count)) { out.err = "Cancelled."; return false; }

        const int32_t src_idx = first + ti;
        auto data_bytes = file->readData(src_idx);
        const int group = group_by.groupOf(data_bytes);
        if (group < 0) { out.skipped++; continue; }

        // Per-trace alignment shift, looked up by the trace's position in the
        // *alignment's own* range rather than by ti — `first` may start
        // anywhere inside it. Same contract as the t-test: a trace outside
        // that range, or one the aligner marked discarded, is excluded
        // entirely rather than used unshifted.
        int32_t shift = 0;
        if (!shifts.empty()) {
            const int64_t si = static_cast<int64_t>(src_idx) - shifts_first_trace;
            if (si < 0 || si >= static_cast<int64_t>(shifts.size())) {
                out.discarded++; continue;
            }
            shift = shifts[static_cast<size_t>(si)];
            if (shift == kAlignDiscardShift) { out.discarded++; continue; }
        }
        out.shift_seen.push_back(shift);

        const int64_t adj_start = eff_first_sample + shift;
        std::fill(buf.begin(), buf.end(), 0.0f);
        if (adj_start < read_hi && adj_start + raw_ns > read_lo) {
            const int64_t s0  = std::max<int64_t>(read_lo, adj_start);
            const int64_t s1  = std::min<int64_t>(read_hi, adj_start + raw_ns);
            const int64_t off = s0 - adj_start;
            if (file->readSamples(src_idx, s0, s1 - s0, buf.data() + off) <= 0) {
                out.skipped++; continue;
            }
        }

        for (const auto& t : pipeline) t->reset();
        int64_t n = raw_ns;
        for (const auto& t : pipeline) n = t->apply(buf.data(), n, 0);

        stft.reset();
        n = stft.apply(buf.data(), n, 0);
        if (n != total) { out.skipped++; continue; }
        acc.addTrace(group, buf.data(), static_cast<int32_t>(total));
    }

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
