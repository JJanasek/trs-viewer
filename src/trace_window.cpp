#include "trace_window.h"

#include "align.h"
#include "pattern_align.h"   // rawStartForProcessedIndex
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

std::vector<int32_t> shiftsForRange(const std::vector<int32_t>& shifts, int32_t shifts_first_trace,
                                    int32_t first, int32_t count, int32_t* outside) {
    if (shifts.empty()) return {};
    std::vector<int32_t> out(static_cast<size_t>(std::max(0, count)), kAlignDiscardShift);
    const int64_t base = int64_t(first) - shifts_first_trace;
    for (int32_t i = 0; i < count; i++) {
        if (base + i >= 0 && base + i < static_cast<int64_t>(shifts.size()))
            out[static_cast<size_t>(i)] = shifts[static_cast<size_t>(base + i)];
        else if (outside)
            ++*outside;
    }
    return out;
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
    const int64_t need = peakCountForRaw(pipeline, raw_ns);
    if (static_cast<int64_t>(buf.size()) < need) buf.resize(static_cast<size_t>(need));
    return loadProcessedTrace(file, pipeline, src_idx, first_sample, raw_ns, shifts, shifts_first_trace,
                              read_lo, read_hi, buf.data(), n_out);
}

TraceLoad loadProcessedTrace(TrsFile* file, const Pipeline& pipeline,
                             int32_t src_idx, int64_t first_sample, int64_t raw_ns,
                             const std::vector<int32_t>& shifts, int32_t shifts_first_trace,
                             int64_t read_lo, int64_t read_hi, float* buf, int64_t& n_out) {
    const auto shift = shiftOf(shifts, shifts_first_trace, src_idx);
    if (!shift) return TraceLoad::Discarded;
    std::fill(buf + raw_ns, buf + peakCountForRaw(pipeline, raw_ns), 0.0f);
    if (!readShiftedWindow(file, src_idx, first_sample + *shift, raw_ns, read_lo, read_hi, buf))
        return TraceLoad::Skipped;
    n_out = applyPipeline(pipeline, buf, raw_ns);
    return TraceLoad::Ok;
}

bool readInParallel(int32_t n, int64_t row_len, int threads,
                    const std::function<int64_t(int, int32_t, float*)>& load,
                    const std::function<bool(int32_t, int64_t, const float*)>& use,
                    const std::function<bool(int32_t, int32_t)>& progress) {
    threads = std::max(1, threads);
    row_len = std::max<int64_t>(1, row_len);
    // A few traces per worker, so a slow one doesn't idle the rest, but at
    // most ~64 MB of rows however long the traces are.
    const int64_t cap = std::max<int64_t>(threads, (int64_t{64} << 20) / (row_len * sizeof(float)));
    const int32_t batch = static_cast<int32_t>(std::clamp<int64_t>(int64_t{8} * threads, 1, cap));
    std::vector<float> rows(static_cast<size_t>(std::min<int32_t>(batch, std::max(n, 1)))
                            * static_cast<size_t>(row_len));
    std::vector<int64_t> status(static_cast<size_t>(batch));
    for (int32_t b0 = 0; b0 < n; b0 += batch) {
        if (progress && !progress(b0, n)) return false;
        const int32_t m = std::min(batch, n - b0);
        #pragma omp parallel for schedule(dynamic) num_threads(threads) if(threads > 1 && m > 1)
        for (int32_t i = 0; i < m; i++) {
            const int tid = workerIndex();
            status[static_cast<size_t>(i)] = load(tid, b0 + i, rows.data() + static_cast<size_t>(i) * row_len);
        }
        for (int32_t i = 0; i < m; i++)
            if (!use(b0 + i, status[static_cast<size_t>(i)], rows.data() + static_cast<size_t>(i) * row_len))
                return false;
    }
    return !progress || progress(n, n);
}

BlockSpan blockSpan(const Pipeline& pipeline, int64_t raw_len, int64_t L, int64_t p0, int64_t len) {
    constexpr int64_t kMargin = 4096;
    BlockSpan b;
    b.margin = pipeline.empty() ? 0 : std::min(p0, kMargin);
    b.raw_start = rawStartForProcessedIndex(pipeline, p0 - b.margin, raw_len);
    const int64_t end = p0 + len >= L ? raw_len
                      : std::min(raw_len, rawCountForProcessedCount(pipeline, p0 + len, raw_len));
    b.raw_len = end - b.raw_start;
    return b;
}

bool planSampleBlocks(const Pipeline& pipeline, int64_t n_traces, int64_t L, int64_t block,
                      int64_t& n_blocks, std::string& err) {
    block = std::clamp<int64_t>(block, 1, std::max<int64_t>(1, L));
    n_blocks = (L + block - 1) / block;
    if (n_blocks > 1 && pipelineRequiresWholeTrace(pipeline)) {
        err = "The pipeline has a stage that needs whole traces, but " + std::to_string(n_traces)
            + " traces × " + std::to_string(L) + " samples don't fit in memory at once. Shorten "
              "the range to at most " + std::to_string(block) + " samples (after the pipeline), or "
              "remove that stage.";
        return false;
    }
    return true;
}

bool loadBlockRows(TrsFile* file, const Pipeline& pipeline, const std::vector<int32_t>& traces,
                   int64_t first_sample, const BlockSpan& span, int64_t len,
                   const ShiftedReads& reads, float* out,
                   const std::function<bool(int64_t)>& progress,
                   std::vector<TraceLoad>* loads, std::vector<uint8_t>* short_rows) {
    const int threads = workerThreads(8);
    auto pls = pipelinePerThread(pipeline, threads);
    std::vector<std::vector<float>> bufs(static_cast<size_t>(threads));
    const int64_t n = static_cast<int64_t>(traces.size());
    if (loads) loads->assign(static_cast<size_t>(n), TraceLoad::Ok);
    if (short_rows) short_rows->assign(static_cast<size_t>(n), 0);
    const int64_t batch = std::max<int64_t>(threads * 8, 64);
    for (int64_t b0 = 0; b0 < n; b0 += batch) {
        const int64_t b1 = std::min(n, b0 + batch);
        #pragma omp parallel for schedule(dynamic) num_threads(threads)
        for (int64_t k = b0; k < b1; k++) {
            const size_t tid = static_cast<size_t>(workerIndex());
            float* row = out + k * len;
            int64_t n_out = 0;
            const TraceLoad ld = loadProcessedTrace(file, pls[tid], traces[static_cast<size_t>(k)],
                                                    first_sample + span.raw_start, span.raw_len,
                                                    reads.shifts, reads.shifts_first_trace,
                                                    reads.read_lo, reads.read_hi, bufs[tid], n_out);
            const float* src = bufs[tid].data();
            const int64_t have = ld == TraceLoad::Ok ? std::clamp<int64_t>(n_out - span.margin, 0, len) : 0;
            if (have > 0) std::copy(src + span.margin, src + span.margin + have, row);
            std::fill(row + have, row + len, 0.0f);
            if (loads) (*loads)[static_cast<size_t>(k)] = ld;
            if (short_rows && ld == TraceLoad::Ok && have < len) (*short_rows)[static_cast<size_t>(k)] = 1;
        }
        if (progress && !progress(b1)) return false;
    }
    return true;
}

std::vector<Pipeline> pipelinePerThread(const Pipeline& pipeline, int threads) {
    std::vector<Pipeline> out;
    out.reserve(static_cast<size_t>(std::max(1, threads)));
    for (int t = 0; t < std::max(1, threads); t++) out.push_back(clonePipeline(pipeline));
    return out;
}
