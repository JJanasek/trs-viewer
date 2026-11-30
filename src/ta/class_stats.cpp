#include "ta/class_stats.h"

#include "cpa.h"   // loadSampleBlock

#include <algorithm>
#include <cmath>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace ta {

namespace {
int64_t rowsFor(int32_t nc) { return nc == 2 ? 1 : nc; }
}

ClassStats::ClassStats(const std::vector<Variable>& vars, int64_t n_samples) : ns_(n_samples) {
    int64_t rows = 0;
    for (const Variable& v : vars) {
        n_classes_.push_back(v.n_classes);
        row_of_.push_back(rows);
        rows += rowsFor(v.n_classes);
    }
    counts_.assign(static_cast<size_t>(rows), 0);
    shift_.assign(static_cast<size_t>(ns_), 0.0);
    sum_.assign(static_cast<size_t>(ns_), 0.0);
    sumsq_.assign(static_cast<size_t>(ns_), 0.0);
    rsum_.assign(static_cast<size_t>(rows * ns_), 0.0);
    rsumsq_.assign(static_cast<size_t>(rows * ns_), 0.0);
}

int64_t ClassStats::bytes(const std::vector<Variable>& vars, int64_t n_samples) {
    int64_t rows = 0;
    for (const Variable& v : vars) rows += rowsFor(v.n_classes);
    return (rows + 2) * n_samples * 16;
}

void ClassStats::add(const float* x, int64_t nb, const uint16_t* classes) {
    if (nb <= 0) return;
    const size_t V = n_classes_.size();
    if (!have_shift_) {
        // The first block's mean: keeps the sums of squares well conditioned.
        for (int64_t s = 0; s < ns_; s++) {
            double m = 0;
            for (int64_t i = 0; i < nb; i++) m += x[i * ns_ + s];
            shift_[static_cast<size_t>(s)] = m / static_cast<double>(nb);
        }
        have_shift_ = true;
    }
    for (int64_t i = 0; i < nb; i++) {
        const uint16_t* c = classes + i * static_cast<int64_t>(V);
        for (size_t v = 0; v < V; v++) {
            if (binary(v)) { if (c[v] == 1) counts_[static_cast<size_t>(row_of_[v])]++; }
            else counts_[static_cast<size_t>(row_of_[v] + c[v])]++;
        }
    }
    n_ += nb;
    // Threads own sample ranges: the result is the same for any thread count.
    #pragma omp parallel
    {
#ifdef _OPENMP
        const int64_t nt = omp_get_num_threads(), tid = omp_get_thread_num();
#else
        const int64_t nt = 1, tid = 0;
#endif
        const int64_t chunk = (ns_ + nt - 1) / nt;
        const int64_t s0 = std::min(ns_, tid * chunk), s1 = std::min(ns_, s0 + chunk);
        std::vector<double> d(static_cast<size_t>(std::max<int64_t>(0, s1 - s0)));
        for (int64_t i = 0; i < nb && s0 < s1; i++) {
            const float* r = x + i * ns_;
            for (int64_t s = s0; s < s1; s++) {
                const double y = r[s] - shift_[static_cast<size_t>(s)];
                d[static_cast<size_t>(s - s0)] = y;
                sum_[static_cast<size_t>(s)] += y;
                sumsq_[static_cast<size_t>(s)] += y * y;
            }
            const uint16_t* c = classes + i * static_cast<int64_t>(V);
            for (size_t v = 0; v < V; v++) {
                int64_t row;
                if (binary(v)) { if (c[v] != 1) continue; row = row_of_[v]; }
                else row = row_of_[v] + c[v];
                double* rs = rsum_.data() + row * ns_;
                double* rq = rsumsq_.data() + row * ns_;
                for (int64_t s = s0; s < s1; s++) {
                    const double y = d[static_cast<size_t>(s - s0)];
                    rs[s] += y;
                    rq[s] += y * y;
                }
            }
        }
    }
}

bool ClassStats::merge(const ClassStats& o, std::string& err) {
    if (o.ns_ != ns_ || o.n_classes_ != n_classes_) {
        err = "The statistics are of different variables or samples.";
        return false;
    }
    if (o.n_ == 0) return true;
    if (n_ == 0) { *this = o; return true; }
    // Re-express o's sums around this shift: Σ(x−a) = Σ(x−b) + n(b−a).
    auto addShifted = [&](double n, const double* s, const double* q, double* ds, double* dq) {
        for (int64_t k = 0; k < ns_; k++) {
            const double delta = o.shift_[static_cast<size_t>(k)] - shift_[static_cast<size_t>(k)];
            ds[k] += s[k] + n * delta;
            dq[k] += q[k] + 2 * delta * s[k] + n * delta * delta;
        }
    };
    addShifted(static_cast<double>(o.n_), o.sum_.data(), o.sumsq_.data(), sum_.data(), sumsq_.data());
    for (size_t r = 0; r < counts_.size(); r++) {
        addShifted(static_cast<double>(o.counts_[r]), o.rsum_.data() + r * ns_, o.rsumsq_.data() + r * ns_,
                   rsum_.data() + r * ns_, rsumsq_.data() + r * ns_);
        counts_[r] += o.counts_[r];
    }
    n_ += o.n_;
    return true;
}

void ClassStats::sums(size_t v, int32_t c, int64_t s, double& n, double& sx, double& sxx) const {
    const int64_t row = row_of_[v] + (binary(v) ? 0 : c);
    const size_t at = static_cast<size_t>(row * ns_ + s);
    if (binary(v) && c == 0) {
        n   = static_cast<double>(n_ - counts_[static_cast<size_t>(row)]);
        sx  = sum_[static_cast<size_t>(s)] - rsum_[at];
        sxx = sumsq_[static_cast<size_t>(s)] - rsumsq_[at];
    } else {
        n   = static_cast<double>(counts_[static_cast<size_t>(row)]);
        sx  = rsum_[at];
        sxx = rsumsq_[at];
    }
}

int64_t ClassStats::count(size_t v, int32_t c) const {
    const int64_t row = row_of_[v] + (binary(v) ? 0 : c);
    const int64_t n1 = counts_[static_cast<size_t>(row)];
    return binary(v) && c == 0 ? n_ - n1 : n1;
}

double ClassStats::mean(size_t v, int32_t c, int64_t s) const {
    double n, sx, sxx;
    sums(v, c, s, n, sx, sxx);
    return n > 0 ? shift_[static_cast<size_t>(s)] + sx / n : 0.0;
}

double ClassStats::var(size_t v, int32_t c, int64_t s) const {
    double n, sx, sxx;
    sums(v, c, s, n, sx, sxx);
    return n > 1 ? std::max(0.0, (sxx - sx * sx / n) / (n - 1)) : 0.0;
}

ClassStats::Raw ClassStats::raw() const {
    return Raw{n_classes_, row_of_, counts_, shift_, sum_, sumsq_, rsum_, rsumsq_, n_, ns_};
}

bool ClassStats::fromRaw(Raw r, ClassStats& out, std::string& err) {
    int64_t rows = 0;
    for (int32_t nc : r.n_classes) rows += rowsFor(nc);
    if (static_cast<int64_t>(r.counts.size()) != rows || static_cast<int64_t>(r.row_sum.size()) != rows * r.ns
        || static_cast<int64_t>(r.shift.size()) != r.ns || r.row_of.size() != r.n_classes.size()) {
        err = "The statistics file is inconsistent.";
        return false;
    }
    out = ClassStats{};
    out.ns_ = r.ns;
    out.n_ = r.n;
    out.n_classes_ = std::move(r.n_classes);
    out.row_of_ = std::move(r.row_of);
    out.counts_ = std::move(r.counts);
    out.shift_ = std::move(r.shift);
    out.sum_ = std::move(r.sum);
    out.sumsq_ = std::move(r.sumsq);
    out.rsum_ = std::move(r.row_sum);
    out.rsumsq_ = std::move(r.row_sumsq);
    out.have_shift_ = out.n_ > 0;
    return true;
}

bool accumulate(const Dataset& ds, const VariableSet& vs, ClassStats& stats, int64_t mem_budget,
                const std::function<bool(int64_t, int64_t)>& progress, std::string& err) {
    const int64_t n = static_cast<int64_t>(ds.traces.size());
    const size_t V = vs.vars.size();
    // Traces with a label missing for any variable are left out (the class-0
    // sums of binary variables come from the totals).
    std::vector<int32_t> traces;
    std::vector<uint16_t> classes;
    traces.reserve(static_cast<size_t>(n));
    classes.reserve(static_cast<size_t>(n) * V);
    for (int64_t t = 0; t < n; t++) {
        const uint16_t* c = vs.classes.data() + t * static_cast<int64_t>(V);
        if (std::find(c, c + V, kUnknownClass) != c + V) continue;
        traces.push_back(ds.traces[static_cast<size_t>(t)]);
        classes.insert(classes.end(), c, c + V);
    }
    if (traces.size() < 2) { err = "Fewer than 2 traces with every label known."; return false; }
    const int64_t L = ds.L;
    const int64_t block = std::clamp<int64_t>(mem_budget / std::max<int64_t>(1, L * 4 * 2), 16, 4096);
    std::vector<float> buf;
    const int64_t nk = static_cast<int64_t>(traces.size());
    for (int64_t b0 = 0; b0 < nk; b0 += block) {
        const int64_t nb = std::min(block, nk - b0);
        buf.assign(static_cast<size_t>(nb * L), 0.0f);
        const std::vector<int32_t> slice(traces.begin() + b0, traces.begin() + b0 + nb);
        if (!loadSampleBlock(ds.file.get(), ds.pipeline, 0, slice, ds.shifts, ds.first_sample, ds.raw_ns, L, 0, L,
                             buf.data(), [&](int64_t done) { return !progress || progress(b0 + done, nk); })) {
            err = "Cancelled.";
            return false;
        }
        stats.add(buf.data(), nb, classes.data() + b0 * static_cast<int64_t>(V));
        if (progress && !progress(b0 + nb, nk)) { err = "Cancelled."; return false; }
    }
    return true;
}

}  // namespace ta
