#include "trace_window.h"

#include "align.h"
#include "trs_file.h"

#include <algorithm>

std::optional<int32_t> shiftOf(const std::vector<int32_t>& shifts, int32_t shifts_first_trace,
                               int32_t trace) {
    if (shifts.empty()) return 0;
    const int64_t i = static_cast<int64_t>(trace) - shifts_first_trace;
    if (i < 0 || i >= static_cast<int64_t>(shifts.size())) return std::nullopt;
    const int32_t s = shifts[static_cast<size_t>(i)];
    if (s == kAlignDiscardShift) return std::nullopt;
    return s;
}

std::vector<int32_t> keptTraces(const std::vector<int32_t>& shifts, int32_t shifts_first_trace,
                                int32_t first_trace, int32_t count) {
    std::vector<int32_t> kept;
    kept.reserve(static_cast<size_t>(std::max(0, count)));
    for (int32_t i = 0; i < count; i++)
        if (shiftOf(shifts, shifts_first_trace, first_trace + i)) kept.push_back(first_trace + i);
    return kept;
}

bool readShiftedWindow(TrsFile* file, int32_t trace, int64_t start, int64_t len,
                       int64_t read_lo, int64_t read_hi, float* out, bool mean_pad) {
    if (len <= 0) return true;
    std::fill(out, out + len, 0.0f);
    const int64_t ns = file->header().num_samples;
    if (read_hi <= read_lo) { read_lo = 0; read_hi = ns; }
    const int64_t lo = std::max({read_lo, start, int64_t{0}});
    const int64_t hi = std::min({read_hi, start + len, ns});
    if (lo >= hi) return true;   // nothing of the window is readable: all zero
    float* got = out + (lo - start);
    if (file->readSamples(trace, lo, hi - lo, got) <= 0) return false;
    if (mean_pad) {
        double sum = 0.0;
        for (int64_t i = 0; i < hi - lo; i++) sum += got[i];
        const float mean = static_cast<float>(sum / static_cast<double>(hi - lo));
        std::fill(out, got, mean);
        std::fill(got + (hi - lo), out + len, mean);
    }
    return true;
}

int64_t applyPipeline(const Pipeline& pipeline, float* buf, int64_t n) {
    for (const auto& t : pipeline) t->reset();
    for (const auto& t : pipeline) n = t->apply(buf, n, 0);
    return n;
}

TraceLoad loadProcessedTrace(TrsFile* file, const Pipeline& pipeline,
                             int32_t src_idx, int64_t first_sample, int64_t raw_ns,
                             const std::vector<int32_t>& shifts, int32_t shifts_first_trace,
                             int64_t read_lo, int64_t read_hi,
                             std::vector<float>& buf, int64_t& n_out) {
    const auto shift = shiftOf(shifts, shifts_first_trace, src_idx);
    if (!shift) return TraceLoad::Discarded;
    const int64_t need = peakCountForRaw(pipeline, raw_ns);
    if (static_cast<int64_t>(buf.size()) < need) buf.resize(static_cast<size_t>(need));
    std::fill(buf.begin() + raw_ns, buf.end(), 0.0f);
    if (!readShiftedWindow(file, src_idx, first_sample + *shift, raw_ns, read_lo, read_hi, buf.data()))
        return TraceLoad::Skipped;
    n_out = applyPipeline(pipeline, buf.data(), raw_ns);
    return TraceLoad::Ok;
}
