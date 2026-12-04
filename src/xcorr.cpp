#include "xcorr.h"
#include "memory_info.h"
#include "dsp.h"
#include "trace_window.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

#ifdef __linux__
#  include <fstream>
#  include <string>
#endif

namespace {

// Per-sample mean and variance over the traces, by Welford's online update:
// no cancellation from E[X²]-E[X]² when the traces carry a large DC offset.
struct WelfordColumns {
    std::vector<double> mean, m2;
    int64_t n = 0;
    explicit WelfordColumns(int m) : mean(static_cast<size_t>(m), 0.0), m2(static_cast<size_t>(m), 0.0) {}
    void add(const float* x) {
        n++;
        for (size_t j = 0; j < mean.size(); j++) {
            const double d = x[j] - mean[j];
            mean[j] += d / static_cast<double>(n);
            m2[j]   += d * (x[j] - mean[j]);
        }
    }
    // The means, and 1/std (0 where a sample doesn't vary), for normalising.
    void normalisers(Eigen::VectorXd& m, Eigen::VectorXd& inv_std) const {
        const auto k = static_cast<Eigen::Index>(mean.size());
        m.resize(k);
        inv_std.resize(k);
        for (Eigen::Index j = 0; j < k; j++) {
            const double var = m2[static_cast<size_t>(j)] / static_cast<double>(n);
            m[j] = mean[static_cast<size_t>(j)];
            inv_std[j] = var > 1e-30 ? 1.0 / std::sqrt(var) : 0.0;
        }
    }
};

}  // namespace


#ifdef _OPENMP
#  include <omp.h>
#endif

// Number of rows/columns processed per block when upcasting float→double for BLAS calls.
// Controls the trade-off between peak memory and BLAS efficiency.
static constexpr int XCORR_BLOCK = 512;

// The traces of [first_trace, first_trace + num_traces) to correlate, shifts
// being per trace of the run (shifts[i] is trace first_trace + i's), each
// with its shift. Traces the alignment discards or doesn't cover are left out.
struct KeptTrace { int32_t trace; int32_t shift; };
static std::vector<KeptTrace> keptWithShifts(const std::vector<int32_t>& shifts,
                                             int32_t first_trace, int32_t num_traces) {
    std::vector<KeptTrace> kept;
    for (int32_t t : keptTraces(shifts, first_trace, first_trace, num_traces))
        kept.push_back({t, *shiftOf(shifts, first_trace, t)});
    return kept;
}

// One trace's window [first_sample, first_sample + num_samples), moved by
// its shift, through the pipeline in work (peak-sized), then every
// stride-th sample into out[0, M_out). False (with error set) when the read fails.
static bool loadStrided(TrsFile* file, const Pipeline& pipeline, const KeptTrace& kt,
                        int64_t first_sample, int64_t num_samples, int32_t stride, int32_t M_out,
                        std::vector<float>& work, float* out, std::string& error) {
    if (!readShiftedWindow(file, kt.trace, first_sample + kt.shift, num_samples, 0, 0, work.data())) {
        error = "Cannot read trace " + std::to_string(kt.trace) + ".";
        return false;
    }
    const int64_t n_out = applyPipeline(pipeline, work.data(), num_samples);
    for (int32_t j = 0; j < M_out; j++) {
        const int64_t idx = static_cast<int64_t>(j) * stride;
        out[j] = idx < n_out ? work[static_cast<size_t>(idx)] : 0.0f;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Main entry point
// ---------------------------------------------------------------------------
bool computeXCorr(
    TrsFile*       file,
    int32_t        first_trace,
    int32_t        num_traces,
    int64_t        first_sample,
    int64_t        num_samples,
    int32_t        stride,
    XCorrMethod    method,
    const std::vector<std::shared_ptr<ITransform>>& pipeline,
    const std::vector<int32_t>& shifts,
    XCorrResult&   out,
    XCorrProgress  progress,
    std::string&   error,
    double         mp_threshold_scale)
{
    out = XCorrResult{};
    const TrsHeader& h = file->header();

    // Clamp ranges
    if (first_trace + num_traces > h.num_traces)
        num_traces = h.num_traces - first_trace;
    if (num_traces < 2) { error = "Need at least 2 traces."; return false; }

    if (num_samples <= 0 || first_sample + num_samples > h.num_samples)
        num_samples = h.num_samples - first_sample;
    if (num_samples <= 0) { error = "No samples in range."; return false; }

    if (stride < 1) stride = 1;

    // Effective sample count after pipeline transforms
    int64_t effective_n = num_samples;
    for (const auto& t : pipeline)
        effective_n = t->transformedCount(effective_n);
    if (effective_n <= 0) { error = "Pipeline produces 0 samples."; return false; }

    const int32_t M = static_cast<int32_t>((effective_n + stride - 1) / stride);
    if (M < 2) { error = "Stride too large, fewer than 2 output samples."; return false; }

    // Traces the alignment discards are left out entirely, not zero-shifted,
    // so a bad alignment match doesn't pollute the stats.
    const std::vector<KeptTrace> kept = keptWithShifts(shifts, first_trace, num_traces);
    const int n = static_cast<int>(kept.size());
    if (n < 2) { error = "Need at least 2 traces after excluding discarded ones."; return false; }

    // Memory guard.
    // Baseline peak: C (M×M doubles) + output (M×M floats).
    // Dual/MP: A stored as float (M×n×4). Chunked double blocks (XCORR_BLOCK rows) used for G and AV.
    //   Phase G:   A_float(M*n*4) + G(n*n*8) + block_tmp(XCORR_BLOCK*n*8)
    //   Phase AV:  A_float(M*n*4) + AV(M*k*8, k≤n) + block_tmp(XCORR_BLOCK*n*8)
    //   Phase C:   AV(M*n*8, worst) + C_eig(M*M*8) + output(M*M*4)  [A freed before C]
    {
        double peak_mb;
        if (method == XCorrMethod::Baseline) {
            peak_mb = (static_cast<double>(M) * M * 8.0   // C doubles
                     + static_cast<double>(M) * M * 4.0)  // output floats
                    / (1024.0 * 1024.0);
        } else {
            double phase_G  = static_cast<double>(M)*n*4 + static_cast<double>(n)*n*8
                            + XCORR_BLOCK*static_cast<double>(n)*8;
            double phase_AV = static_cast<double>(M)*n*4 + static_cast<double>(M)*n*8
                            + XCORR_BLOCK*static_cast<double>(n)*8;
            double phase_C  = static_cast<double>(M)*n*8   // AV (k≤n worst case)
                            + static_cast<double>(M)*M*8    // C_eig doubles
                            + static_cast<double>(M)*M*4;   // output floats
            peak_mb = std::max({phase_G, phase_AV, phase_C}) / (1024.0 * 1024.0);
        }
        // Use 80% of actual available memory as limit; fall back to 4 GB on unknown platforms.
        const int64_t avail_b = memoryAvailableBytes();
        const double avail = avail_b > 0 ? static_cast<double>(avail_b) / (1024.0 * 1024.0) : -1.0;
        double limit = (avail > 0) ? avail * 0.80 : 4096.0;
        if (peak_mb > limit) {
            int peak_i  = static_cast<int>(peak_mb);
            int avail_i = (avail > 0) ? static_cast<int>(avail) : -1;
            error = "Estimated peak memory " + std::to_string(peak_i) + " MB exceeds "
                  + (avail_i > 0 ? std::to_string(static_cast<int>(limit)) + " MB (80% of "
                                   + std::to_string(avail_i) + " MB available)"
                                 : "4 GB limit")
                  + ". Increase stride or reduce trace/sample count.";
            return false;
        }
    }

    // -----------------------------------------------------------------------
    // loadTrace: read raw samples for the `pos`-th kept trace, apply
    //            pipeline, sub-sample at xcorr stride → M floats in out_m.
    // -----------------------------------------------------------------------
    std::vector<float> raw_full(static_cast<size_t>(peakCountForRaw(pipeline, num_samples)));
    auto loadTrace = [&](int pos, float* out_m) {
        return loadStrided(file, pipeline, kept[static_cast<size_t>(pos)], first_sample, num_samples,
                           stride, M, raw_full, out_m, error);
    };

    const int total_phases = (method == XCorrMethod::Baseline) ? 2 : 4;
    int phase_done = 0;

    std::vector<float> raw(static_cast<size_t>(M));

    // -----------------------------------------------------------------------
    // Phase 1: Welford's online algorithm for per-sample mean and variance.
    // Avoids catastrophic cancellation from E[X²]-E[X]² when DC offset is large.
    // -----------------------------------------------------------------------
    WelfordColumns wf(M);

    for (int ti = 0; ti < n; ti++) {
        if (progress && !progress(phase_done * n + ti, total_phases * n)) {
            error = "Cancelled."; return false;
        }
        if (!loadTrace(ti, raw.data())) return false;
        wf.add(raw.data());
    }
    phase_done++;

    Eigen::VectorXd mean_v, inv_std_v;
    wf.normalisers(mean_v, inv_std_v);

    // -----------------------------------------------------------------------
    // Phase 2a (Baseline): per-trace rank-1 update.
    // C accumulated in double; mirrored via triangularView; cast to float at output.
    // -----------------------------------------------------------------------
    if (method == XCorrMethod::Baseline) {
        try {
            Eigen::MatrixXd C = Eigen::MatrixXd::Zero(M, M);

            for (int ti = 0; ti < n; ti++) {
                if (progress && !progress(phase_done * n + ti, total_phases * n)) {
                    error = "Cancelled."; return false;
                }
                if (!loadTrace(ti, raw.data())) return false;
                Eigen::Map<Eigen::VectorXf> rv(raw.data(), M);
                Eigen::VectorXd xn = (rv.cast<double>() - mean_v).cwiseProduct(inv_std_v);
                C.selfadjointView<Eigen::Lower>().rankUpdate(xn, 1.0 / n);
            }

            C.triangularView<Eigen::StrictlyUpper>() = C.transpose();

            out.matrix.resize(static_cast<size_t>(M) * static_cast<size_t>(M));
            Eigen::Map<Eigen::MatrixXf>(out.matrix.data(), M, M) = C.cast<float>();
        } catch (const std::bad_alloc&) {
            error = "Out of memory. Increase stride or reduce sample/trace count.";
            return false;
        }
        out.M        = M;
        out.rows     = M;
        out.cols     = M;
        out.n_traces = n;
        out.method   = method;
        return true;
    }

    // -----------------------------------------------------------------------
    // Phase 2b (Dual / MPCleaned): load all traces into A (M×n, col = trace).
    // Stored as float to halve memory; double precision used only for the
    // Welford-normalised per-column fill.
    // -----------------------------------------------------------------------
    Eigen::MatrixXf A_eig;
    try { A_eig.resize(M, n); }
    catch (const std::bad_alloc&) {
        error = "Out of memory allocating trace matrix. Increase stride or reduce count.";
        return false;
    }

    for (int ti = 0; ti < n; ti++) {
        if (progress && !progress(phase_done * n + ti, total_phases * n)) {
            error = "Cancelled."; return false;
        }
        if (!loadTrace(ti, raw.data())) return false;
        Eigen::Map<Eigen::VectorXf> rv(raw.data(), M);
        A_eig.col(ti) = ((rv.cast<double>() - mean_v).cwiseProduct(inv_std_v)).cast<float>();
    }
    phase_done++;

    // -----------------------------------------------------------------------
    // Phase 3a: Gram matrix G = A^T A / M
    // Computed in double via 512-row blocks to avoid materialising a full
    // double copy of A (peak extra = XCORR_BLOCK × n × 8 bytes).
    // -----------------------------------------------------------------------
    Eigen::MatrixXd G_eig = Eigen::MatrixXd::Zero(n, n);
    for (int r = 0; r < M; r += XCORR_BLOCK) {
        int len = std::min(XCORR_BLOCK, M - r);
        Eigen::MatrixXd blk = A_eig.middleRows(r, len).cast<double>();
        G_eig.noalias() += blk.transpose() * blk;
    }
    G_eig /= static_cast<double>(M);

    if (progress && !progress(phase_done * n, total_phases * n)) {
        error = "Cancelled."; return false;
    }

    // -----------------------------------------------------------------------
    // Phase 3b: Eigendecompose G
    // -----------------------------------------------------------------------
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(G_eig);
    if (solver.info() != Eigen::Success) {
        error = "Eigendecomposition failed."; return false;
    }
    G_eig.resize(0, 0);   // free memory
    phase_done++;

    if (progress && !progress(phase_done * n, total_phases * n)) {
        error = "Cancelled."; return false;
    }

    // Eigenvalues ascending; compute Marchenko-Pastur upper edge
    double gamma       = static_cast<double>(n) / M;
    double lambda_plus = (1.0 + std::sqrt(gamma)) * (1.0 + std::sqrt(gamma));
    double threshold   = lambda_plus * std::max(mp_threshold_scale, 1.0);

    int n_signal = 0;
    for (int k = n - 1; k >= 0; k--)
        if (solver.eigenvalues()[k] > threshold) n_signal++;

    // -----------------------------------------------------------------------
    // Phase 4: C = (A * V_sel) * (A * V_sel)^T / n  — two DGEMMs
    // -----------------------------------------------------------------------
    int k_select;
    Eigen::MatrixXd V_sel;
    if (method == XCorrMethod::MPCleaned) {
        k_select = n_signal;
        if (k_select == 0) {
            out.matrix.assign(static_cast<size_t>(M) * static_cast<size_t>(M), 0.0f);
            out.M = M; out.rows = M; out.cols = M;
            out.n_traces = n; out.method = method;
            out.lambda_plus = lambda_plus;
            out.mp_threshold_scale = mp_threshold_scale;
            out.n_signal = 0;
            return true;
        }
        V_sel = solver.eigenvectors().rightCols(k_select);
    } else {
        k_select = 0;
        for (int k = 0; k < n; k++)
            if (solver.eigenvalues()[k] > 0.0) k_select++;
        V_sel = solver.eigenvectors().rightCols(k_select);
    }

    Eigen::MatrixXd AV, C_eig;
    try {
        // AV: same block strategy — avoids a full double copy of A_eig.
        AV.resize(M, k_select);
        for (int r = 0; r < M; r += XCORR_BLOCK) {
            int len = std::min(XCORR_BLOCK, M - r);
            AV.middleRows(r, len).noalias() =
                A_eig.middleRows(r, len).cast<double>() * V_sel;
        }
        A_eig.resize(0, 0);   // free float A before allocating C_eig

        C_eig = AV * AV.transpose() / static_cast<double>(n);
        out.matrix.resize(static_cast<size_t>(M) * static_cast<size_t>(M));
        Eigen::Map<Eigen::MatrixXf>(out.matrix.data(), M, M) = C_eig.cast<float>();
    } catch (const std::bad_alloc&) {
        error = "Out of memory during correlation matrix computation. Increase stride.";
        return false;
    }

    if (progress && !progress(total_phases * n - 1, total_phases * n)) {
        error = "Cancelled."; return false;
    }
    out.M                   = M;
    out.rows                = M;
    out.cols                = M;
    out.n_traces            = n;
    out.method              = method;
    out.lambda_plus         = lambda_plus;
    out.mp_threshold_scale  = mp_threshold_scale;
    out.n_signal            = n_signal;
    return true;
}


// ---------------------------------------------------------------------------
// Two-window normalised cross-correlation: C (M_search × M_ref)
// ---------------------------------------------------------------------------

bool computeTwoWindowCorr(
    TrsFile*       file,
    int32_t        first_trace,
    int32_t        num_traces,
    int64_t        ref_first_sample,
    int64_t        ref_num_samples,
    int64_t        search_first_sample,
    int64_t        search_num_samples,
    int32_t        stride,
    const std::vector<std::shared_ptr<ITransform>>& pipeline,
    const std::vector<int32_t>& shifts,
    XCorrResult&   out,
    XCorrProgress  progress,
    std::string&   error)
{
    out = XCorrResult{};
    const TrsHeader& h = file->header();

    if (first_trace + num_traces > h.num_traces)
        num_traces = h.num_traces - first_trace;
    if (num_traces < 2) { error = "Need at least 2 traces."; return false; }

    if (stride < 1) stride = 1;

    // Effective sample counts after pipeline
    int64_t ref_eff    = ref_num_samples;
    int64_t search_eff = search_num_samples;
    for (const auto& t : pipeline) {
        ref_eff    = t->transformedCount(ref_eff);
        search_eff = t->transformedCount(search_eff);
    }
    if (ref_eff <= 0 || search_eff <= 0) {
        error = "Pipeline produces 0 samples."; return false;
    }

    const int32_t M_ref    = static_cast<int32_t>((ref_eff    + stride - 1) / stride);
    const int32_t M_search = static_cast<int32_t>((search_eff + stride - 1) / stride);

    // Traces the alignment discards are left out entirely, not zero-shifted,
    // so a bad alignment match doesn't pollute the stats.
    const std::vector<KeptTrace> kept = keptWithShifts(shifts, first_trace, num_traces);
    const int n = static_cast<int>(kept.size());
    if (n < 2) { error = "Need at least 2 traces after excluding discarded ones."; return false; }

    // Memory check:
    //   A_ref (M_ref×n floats) + A_search (M_search×n floats)
    //   + block_tmp (512×max(M_ref,M_search) doubles) + C (M_search×M_ref doubles)
    {
        double mem_mb = (static_cast<double>(M_ref)    * n * 4.0
                       + static_cast<double>(M_search) * n * 4.0
                       + 512.0 * std::max(M_ref, M_search) * 8.0
                       + static_cast<double>(M_search) * M_ref * 8.0) / (1024.0 * 1024.0);
        if (mem_mb > 4096.0) {
            error = "Estimated memory " + std::to_string(static_cast<int>(mem_mb))
                  + " MB exceeds 4 GB. Reduce ranges or increase stride.";
            return false;
        }
    }

    // Per-trace work buffers (sized to max of raw and pipeline-expanded counts)
    std::vector<float> work_r(static_cast<size_t>(peakCountForRaw(pipeline, ref_num_samples)));
    std::vector<float> work_s(static_cast<size_t>(peakCountForRaw(pipeline, search_num_samples)));
    std::vector<float> raw_r(static_cast<size_t>(M_ref));
    std::vector<float> raw_s(static_cast<size_t>(M_search));

    // -----------------------------------------------------------------------
    // Phase 1: Welford's online mean+variance for both windows.
    // -----------------------------------------------------------------------
    WelfordColumns ref_wf(M_ref), sea_wf(M_search);

    for (int pos = 0; pos < n; pos++) {
        if (progress && !progress(pos, 3 * n)) { error = "Cancelled."; return false; }

        const KeptTrace& kt = kept[static_cast<size_t>(pos)];
        if (!loadStrided(file, pipeline, kt, ref_first_sample, ref_num_samples, stride,
                         M_ref, work_r, raw_r.data(), error))
            return false;
        ref_wf.add(raw_r.data());

        if (!loadStrided(file, pipeline, kt, search_first_sample, search_num_samples, stride,
                         M_search, work_s, raw_s.data(), error))
            return false;
        sea_wf.add(raw_s.data());
    }

    Eigen::VectorXd ref_mean, ref_inv_std, sea_mean, sea_inv_std;
    ref_wf.normalisers(ref_mean, ref_inv_std);
    sea_wf.normalisers(sea_mean, sea_inv_std);

    // -----------------------------------------------------------------------
    // Phase 2: build A_ref (M_ref × n) and A_search (M_search × n) as float.
    // -----------------------------------------------------------------------
    Eigen::MatrixXf A_ref(M_ref, n), A_search(M_search, n);

    for (int pos = 0; pos < n; pos++) {
        if (progress && !progress(n + pos, 3 * n)) { error = "Cancelled."; return false; }

        const KeptTrace& kt = kept[static_cast<size_t>(pos)];
        if (!loadStrided(file, pipeline, kt, ref_first_sample, ref_num_samples, stride,
                         M_ref, work_r, raw_r.data(), error))
            return false;
        Eigen::Map<Eigen::VectorXf> vr(raw_r.data(), M_ref);
        A_ref.col(pos) = ((vr.cast<double>() - ref_mean).cwiseProduct(ref_inv_std)).cast<float>();

        if (!loadStrided(file, pipeline, kt, search_first_sample, search_num_samples, stride,
                         M_search, work_s, raw_s.data(), error))
            return false;
        Eigen::Map<Eigen::VectorXf> vs(raw_s.data(), M_search);
        A_search.col(pos) = ((vs.cast<double>() - sea_mean).cwiseProduct(sea_inv_std)).cast<float>();
    }

    if (progress && !progress(2 * n, 3 * n)) { error = "Cancelled."; return false; }

    // -----------------------------------------------------------------------
    // Phase 3: C = A_search * A_ref^T / n  (DGEMM, M_search × M_ref)
    // Accumulated in double via 512-column (trace) blocks to avoid a full
    // double copy of either A matrix.
    // -----------------------------------------------------------------------
    Eigen::MatrixXd C = Eigen::MatrixXd::Zero(M_search, M_ref);
    for (int c = 0; c < n; c += XCORR_BLOCK) {
        int len = std::min(XCORR_BLOCK, n - c);
        C.noalias() += A_search.middleCols(c, len).cast<double>()
                     * A_ref.middleCols(c, len).cast<double>().transpose();
    }
    C /= static_cast<double>(n);

    if (progress && !progress(3 * n - 1, 3 * n)) { error = "Cancelled."; return false; }

    out.matrix.resize(static_cast<size_t>(M_search) * M_ref);
    // Row-major storage: row = search sample, col = ref sample; cast to float at boundary.
    Eigen::Map<Eigen::MatrixXf>(out.matrix.data(), M_search, M_ref) = C.cast<float>();
    out.M        = 0;
    out.rows     = M_search;
    out.cols     = M_ref;
    out.n_traces = n;
    out.method   = XCorrMethod::TwoWindow;
    return true;
}

// ---------------------------------------------------------------------------
// Template matching: fixed template slid across each trace's search window.
// out.matrix is row-major n_traces × n_lags: matrix[ti * n_lags + lag].
// ---------------------------------------------------------------------------
bool computeTemplateMatch(
    TrsFile*       file,
    int32_t        template_trace,
    int64_t        template_first_sample,
    int64_t        template_num_samples,
    int32_t        first_trace,
    int32_t        num_traces,
    int64_t        search_first_sample,
    int64_t        search_num_samples,
    int32_t        lag_stride,
    const std::vector<std::shared_ptr<ITransform>>& pipeline,
    const std::vector<int32_t>& shifts,
    XCorrResult&   out,
    XCorrProgress  progress,
    std::string&   error)
{
    out = XCorrResult{};
    const TrsHeader& h = file->header();

    if (template_trace < 0 || template_trace >= h.num_traces) {
        error = "Template trace index out of range."; return false;
    }
    if (first_trace + num_traces > h.num_traces)
        num_traces = h.num_traces - first_trace;
    if (num_traces < 1) { error = "Need at least 1 trace to scan."; return false; }

    if (lag_stride < 1) lag_stride = 1;

    template_first_sample = std::max<int64_t>(0, template_first_sample);
    template_num_samples  = std::min(template_num_samples, h.num_samples - template_first_sample);
    if (template_num_samples < 2) { error = "Template region too short (need >= 2 samples)."; return false; }

    if (search_num_samples <= 0 || search_first_sample + search_num_samples > h.num_samples)
        search_num_samples = h.num_samples - search_first_sample;
    if (search_num_samples <= 0) { error = "Search region is empty or outside trace bounds."; return false; }

    // Effective lengths after pipeline
    int64_t template_eff = template_num_samples;
    int64_t search_eff   = search_num_samples;
    for (const auto& t : pipeline) {
        template_eff = t->transformedCount(template_eff);
        search_eff   = t->transformedCount(search_eff);
    }
    if (template_eff < 2 || search_eff < 2) { error = "Pipeline produces too few samples."; return false; }
    if (template_eff > search_eff) { error = "Template is longer than the search window."; return false; }

    const int64_t n_lags = (search_eff - template_eff) / lag_stride + 1;
    if (n_lags < 1) { error = "No valid lag positions."; return false; }

    // Traces the alignment leaves out get no row, as in the other methods.
    const std::vector<KeptTrace> kept = keptWithShifts(shifts, first_trace, num_traces);
    const int n = static_cast<int>(kept.size());
    if (n < 1) { error = "Every trace in the range is discarded by the alignment."; return false; }

    // Memory guard: output matrix only (n_traces × n_lags floats); per-trace
    // work buffers are tiny in comparison.
    {
        double mem_mb = (static_cast<double>(n) * static_cast<double>(n_lags) * 4.0)
                       / (1024.0 * 1024.0);
        if (mem_mb > 4096.0) {
            error = "Estimated output matrix " + std::to_string(static_cast<int>(mem_mb))
                  + " MB exceeds 4 GB. Increase lag stride or reduce ranges.";
            return false;
        }
    }

    // ---- Build the normalised (mean-centred) template ----
    std::vector<float> tmpl_raw(static_cast<size_t>(peakCountForRaw(pipeline, template_num_samples)), 0.0f);
    if (!readShiftedWindow(file, template_trace, template_first_sample, template_num_samples, 0, 0,
                           tmpl_raw.data())) {
        error = "Cannot read the template trace."; return false;
    }
    applyPipeline(pipeline, tmpl_raw.data(), template_num_samples);   // template_eff samples
    // The same NCC as Align Traces and Patterns (dsp.h).
    const NccTemplate tmpl(tmpl_raw.data(), template_eff);
    if (tmpl.flat()) { error = "Template has zero variance."; return false; }

    out.matrix.assign(static_cast<size_t>(n) * static_cast<size_t>(n_lags), 0.0f);

    std::vector<float> raw_full(static_cast<size_t>(peakCountForRaw(pipeline, search_num_samples)));

    for (int row_i = 0; row_i < n; row_i++) {
        if (progress && !progress(row_i, n)) { error = "Cancelled."; return false; }

        const KeptTrace& kt = kept[static_cast<size_t>(row_i)];
        if (!readShiftedWindow(file, kt.trace, search_first_sample + kt.shift, search_num_samples, 0, 0,
                               raw_full.data())) {
            error = "Cannot read trace " + std::to_string(kt.trace) + ".";
            return false;
        }
        const int64_t n_out = applyPipeline(pipeline, raw_full.data(), search_num_samples);

        float* row = out.matrix.data() + static_cast<size_t>(row_i) * static_cast<size_t>(n_lags);
        // Lags whose placement fits in what the pipeline returned; the rest stay 0.
        const int64_t n_fit = n_out < template_eff ? 0
            : std::min<int64_t>(n_lags, (n_out - template_eff) / lag_stride + 1);
        // Lags per task: a few tasks per thread even for a short search, at
        // most 4096 so the running sums are refreshed often.
        const int64_t chunk = std::clamp<int64_t>((n_fit + 4 * workerThreads() - 1) / (4 * workerThreads()),
                                                  64, 4096);
        #pragma omp parallel for schedule(static)
        for (int64_t c0 = 0; c0 < n_fit; c0 += chunk)
            tmpl.scan(raw_full.data() + c0 * lag_stride, std::min(chunk, n_fit - c0), lag_stride, row + c0);
    }

    if (progress) progress(n, n);

    out.M                      = 0;
    out.rows                   = n;
    out.cols                   = static_cast<int32_t>(n_lags);
    out.n_traces               = n;
    out.method                 = XCorrMethod::TemplateMatch;
    out.tm_template_len        = template_eff;
    out.tm_search_first_sample = search_first_sample;
    out.tm_lag_stride          = lag_stride;
    out.tm_traces.reserve(kept.size());
    for (const KeptTrace& kt : kept) out.tm_traces.push_back(kt.trace);
    return true;
}

std::vector<std::pair<int64_t, int64_t>> findMatchRanges(const XCorrResult& r, int32_t row, float thr) {
    std::vector<std::pair<int64_t, int64_t>> ranges;
    if (row < 0 || row >= r.rows || r.cols <= 0) return ranges;
    const float* v = r.matrix.data() + static_cast<size_t>(row) * static_cast<size_t>(r.cols);
    const int64_t stride  = std::max<int32_t>(1, r.tm_lag_stride);
    const int64_t min_sep = std::max<int64_t>(1, r.tm_template_len / stride);   // in lag columns
    int64_t lag = 0;
    while (lag < r.cols) {
        if (!(v[lag] >= thr)) { lag++; continue; }
        int64_t best = lag;
        const int64_t end = std::min<int64_t>(r.cols, lag + min_sep);
        for (int64_t j = lag + 1; j < end; j++)
            if (v[j] > v[best]) best = j;
        const int64_t start = r.tm_search_first_sample + best * stride;
        ranges.push_back({start, start + r.tm_template_len});
        lag = best + min_sep;
    }
    return ranges;
}
