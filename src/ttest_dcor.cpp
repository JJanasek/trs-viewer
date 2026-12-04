#include "ttest_dcor.h"
#include "align.h"
#include "dcor.h"
#include "pattern_align.h"
#include "trace_window.h"
#include "ttest_run.h"

#include <QStringList>

#include <algorithm>
#include <cmath>


namespace {

// Whether trace src_idx has a usable shift in window w (always, without shifts).
bool usable(const BivariateWindow& w, int32_t src_idx) {
    return shiftOf(w.shifts, w.shifts_first_trace, src_idx).has_value();
}

// The traces of the run that take part in window w, with their classes.
struct Classes {
    std::vector<int32_t> traces;
    std::vector<uint8_t> cls;
    int64_t n0 = 0, n1 = 0;
    int32_t no_byte = 0;      // data byte out of range
    int32_t no_shift = 0;     // no usable shift in this window
};

Classes classify(TrsFile* file, int32_t first, int32_t count, GroupBy groups,
                 bool sanity_split, const BivariateWindow& w) {
    Classes c;
    for (int32_t t = first; t < first + count; t++) {
        if (!usable(w, t)) { c.no_shift++; continue; }
        int g = groups.groupOf(file->readData(t));
        if (g < 0) { c.no_byte++; continue; }
        if (sanity_split) g = sanitySplitGroup(g, t);
        if (g < 0) continue;
        c.traces.push_back(t);
        c.cls.push_back(static_cast<uint8_t>(g));
        (g ? c.n1 : c.n0)++;
    }
    return c;
}

// The block's rows for `traces` through the pipeline with the window's
// shifts (loadBlockRows); rows that fail to load are zeros, counted in failed.
bool loadRows(TrsFile* file, const std::vector<std::shared_ptr<ITransform>>& pipeline,
              const std::vector<int32_t>& traces, const BivariateWindow& w, const BlockSpan& span,
              int64_t len, int64_t read_lo, int64_t read_hi, float* out, int32_t& failed,
              const std::function<bool(int64_t)>& progress)
{
    std::vector<TraceLoad> loads;
    if (!loadBlockRows(file, pipeline, traces, w.raw_start, span, len,
                       ShiftedReads{w.shifts, w.shifts_first_trace, read_lo, read_hi}, out, progress, &loads))
        return false;
    failed = static_cast<int32_t>(std::count_if(loads.begin(), loads.end(),
                                                [](TraceLoad l) { return l != TraceLoad::Ok; }));
    return true;
}

QString classWarnings(const Classes& c, int32_t failed, bool sanity_split, const QString& where) {
    QStringList msg;
    if (c.no_byte > 0) msg << QString("%1 traces skipped (data byte out of range).").arg(c.no_byte);
    if (c.no_shift > 0 && !sanity_split)
        msg << QString("%1 traces excluded (no usable shift in %2).").arg(c.no_shift).arg(where);
    if (failed > 0) msg << QString("%1 traces could not be read and count as zeros.").arg(failed);
    return msg.join("\n");
}

bool enoughTraces(const Classes& c, const QString& where, QString& err) {
    if (c.n0 >= 2 && c.n1 >= 2) return true;
    err = QString("Need ≥ 2 traces per group%1 (group 0: %2, group 1: %3).")
              .arg(where.isEmpty() ? QString() : " in " + where).arg(c.n0).arg(c.n1);
    return false;
}

}  // namespace

bool computeDcorCurve(TrsFile* file,
                      const std::vector<std::shared_ptr<ITransform>>& pipeline,
                      int32_t first_trace, int32_t trace_count,
                      const BivariateWindow& range, GroupBy groups,
                      int64_t read_lo, int64_t read_hi, bool sanity_split,
                      const std::function<bool(int64_t, int64_t)>& progress,
                      DcorCurveResult& out, QString& warn, QString& err,
                      int64_t memory_bytes)
{
    out = DcorCurveResult{};
    const Classes c = classify(file, first_trace, trace_count, groups, sanity_split, range);
    if (!enoughTraces(c, QString(), err)) return false;
    const int64_t n = static_cast<int64_t>(c.traces.size());
    const int64_t L = processedCountForRaw(pipeline, range.raw_len);
    if (L <= 0) { err = "The sample range is empty."; return false; }

    // Blocks of samples whose values for every trace fit the memory budget.
    const int64_t block = std::clamp<int64_t>(memory_bytes / (n * static_cast<int64_t>(sizeof(float))), 1, L);
    int64_t n_blocks = 0;
    std::string plan_err;
    if (!planSampleBlocks(pipeline, n, L, block, n_blocks, plan_err)) {
        err = QString::fromStdString(plan_err);
        return false;
    }
    // Raw 8-bit samples with no pipeline: integers −128…127, binned in O(n).
    const bool int8 = pipeline.empty() && file->header().sample_type == SampleType::INT8;

    out.z.assign(static_cast<size_t>(L), 0.0f);
    out.n0 = c.n0;
    out.n1 = c.n1;
    std::vector<float> mat;
    const int threads = workerThreads();
    const int64_t total = n_blocks * 2 * n;
    int32_t failed_total = 0;
    for (int64_t bi = 0; bi < n_blocks; bi++) {
        const int64_t p0 = bi * block, len = std::min(block, L - p0);
        mat.assign(static_cast<size_t>(n * len), 0.0f);
        int32_t failed = 0;
        const int64_t base = bi * 2 * n;
        if (!loadRows(file, pipeline, c.traces, range, blockSpan(pipeline, range.raw_len, L, p0, len),
                      len, read_lo, read_hi, mat.data(), failed,
                      [&](int64_t done) { return !progress || progress(base + done, total); })) {
            err = "Cancelled.";
            return false;
        }
        failed_total += failed;

        // Each sample on its own: its column of n values and the classes.
        const int64_t chunk = std::max<int64_t>(64, len / 64);
        for (int64_t c0 = 0; c0 < len; c0 += chunk) {
            const int64_t c1 = std::min(len, c0 + chunk);
            #pragma omp parallel num_threads(threads)
            {
                std::vector<float> col(static_cast<size_t>(n));
                std::vector<std::pair<float, uint8_t>> scratch;
                std::vector<uint32_t> h0(256), h1(256);
                #pragma omp for schedule(dynamic, 16)
                for (int64_t s = c0; s < c1; s++) {
                    DistanceSums ds;
                    if (int8) {
                        std::fill(h0.begin(), h0.end(), 0u);
                        std::fill(h1.begin(), h1.end(), 0u);
                        for (int64_t k = 0; k < n; k++) {
                            const long v = std::clamp(std::lround(mat[static_cast<size_t>(k * len + s)]) + 128L, 0L, 255L);
                            (c.cls[static_cast<size_t>(k)] ? h1 : h0)[static_cast<size_t>(v)]++;
                        }
                        ds = distanceSumsHistogram(h0.data(), h1.data(), 256, -128.0);
                    } else {
                        for (int64_t k = 0; k < n; k++) col[static_cast<size_t>(k)] = mat[static_cast<size_t>(k * len + s)];
                        ds = distanceSums1D(col.data(), c.cls.data(), n, scratch);
                    }
                    out.z[static_cast<size_t>(p0 + s)] = dcorZ(ds);
                }
            }
            if (progress && !progress(base + n + n * c1 / len, total)) {
                err = "Cancelled.";
                return false;
            }
        }
    }
    warn = classWarnings(c, failed_total, sanity_split, "the alignment");
    return true;
}

int64_t maxDcorWindow(int64_t n_traces) {
    return kDcorMemoryBytes / (std::max<int64_t>(1, n_traces) * static_cast<int64_t>(sizeof(float)));
}

bool computeWindowDcor(TrsFile* file,
                       const std::vector<std::shared_ptr<ITransform>>& pipeline,
                       int32_t first_trace, int32_t trace_count,
                       const std::vector<BivariateWindow>& windows, GroupBy groups,
                       int64_t read_lo, int64_t read_hi, bool sanity_split, bool standardize,
                       const std::function<bool(int64_t, int64_t)>& progress,
                       DcorWindowResult& out, QString& warn, QString& err)
{
    out = DcorWindowResult{};
    if (windows.empty()) { err = "No windows to test."; return false; }
    const int64_t nw = static_cast<int64_t>(windows.size());
    const int64_t total = nw * 2 * std::max<int32_t>(1, trace_count);
    QStringList msg;
    std::vector<float> mat;
    for (int64_t wi = 0; wi < nw; wi++) {
        const BivariateWindow& w = windows[static_cast<size_t>(wi)];
        const Classes c = classify(file, first_trace, trace_count, groups, sanity_split, w);
        if (!enoughTraces(c, w.name, err)) return false;
        const int64_t n = static_cast<int64_t>(c.traces.size());
        const int64_t len = processedCountForRaw(pipeline, w.raw_len);
        if (len <= 0) { err = QString("Window %1 is empty.").arg(w.name); return false; }
        if (len > maxDcorWindow(n)) {
            err = QString("Window %1: %2 traces × %3 samples don't fit in memory (at most %4 samples "
                          "for this many traces). Use shorter windows or a resampling stage.")
                      .arg(w.name).arg(n).arg(len).arg(maxDcorWindow(n));
            return false;
        }
        mat.assign(static_cast<size_t>(n * len), 0.0f);
        int32_t failed = 0;
        const int64_t base = wi * 2 * trace_count;
        if (!loadRows(file, pipeline, c.traces, w, BlockSpan{0, w.raw_len, 0},
                      len, read_lo, read_hi, mat.data(), failed,
                      [&](int64_t done) { return !progress || progress(base + done, total); })) {
            err = "Cancelled.";
            return false;
        }
        if (standardize) {
            // Unit variance per sample (constant samples are left alone).
            #pragma omp parallel for schedule(static) num_threads(workerThreads())
            for (int64_t s = 0; s < len; s++) {
                double sum = 0, sum2 = 0;
                for (int64_t k = 0; k < n; k++) {
                    const double v = mat[static_cast<size_t>(k * len + s)];
                    sum += v; sum2 += v * v;
                }
                const double mean = sum / static_cast<double>(n);
                const double var  = sum2 / static_cast<double>(n) - mean * mean;
                if (var <= 0) continue;
                const float inv = static_cast<float>(1.0 / std::sqrt(var));
                for (int64_t k = 0; k < n; k++) mat[static_cast<size_t>(k * len + s)] *= inv;
            }
        }
        const DistanceSums ds = distanceSumsRows(mat.data(), n, len, c.cls.data(), workerThreads());
        out.z.push_back(dcorZ(ds));
        out.r2.push_back(dcorSquared(ds));
        out.n0.push_back(c.n0);
        out.n1.push_back(c.n1);
        const QString wmsg = classWarnings(c, failed, sanity_split, "window " + w.name);
        if (!wmsg.isEmpty() && !msg.contains(wmsg)) msg << wmsg;
        if (progress && !progress(base + 2 * trace_count, total)) {
            err = "Cancelled.";
            return false;
        }
    }
    warn = msg.join("\n");
    return true;
}
