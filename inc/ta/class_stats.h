#pragma once
// Pass 1 of a template attack: for every class of every variable, the count,
// sum and sum of squares of each sample of the window, streamed over the
// traces in blocks. Every point-of-interest score comes from these, so trying
// another score or k needs no new pass over the traces; and statistics of more
// traces can be merged in later.

#include "ta/dataset.h"
#include "ta/target.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ta {

class ClassStats {
public:
    ClassStats() = default;
    ClassStats(const std::vector<Variable>& vars, int64_t n_samples);

    // A block of nb traces' samples (rows of n_samples floats) with their
    // classes (nb × vars, kUnknownClass rows left out by the caller).
    void add(const float* x, int64_t nb, const uint16_t* classes);
    // Statistics of other traces with the same variables and samples.
    bool merge(const ClassStats& o, std::string& err);

    int64_t samples() const { return ns_; }
    size_t  variables() const { return n_classes_.size(); }
    int32_t classes(size_t v) const { return n_classes_[v]; }
    int64_t total() const { return n_; }
    int64_t count(size_t v, int32_t c) const;
    // Mean and unbiased variance of class c of variable v at sample s.
    double mean(size_t v, int32_t c, int64_t s) const;
    double var(size_t v, int32_t c, int64_t s) const;
    double totalMean(int64_t s) const { return shift_[s] + sum_[s] / static_cast<double>(n_); }

    static int64_t bytes(const std::vector<Variable>& vars, int64_t n_samples);

    // For saving and loading (stats .npz).
    struct Raw {
        std::vector<int32_t> n_classes;
        std::vector<int64_t> row_of, counts;   // per variable: first row; per row: count
        std::vector<double>  shift, sum, sumsq, row_sum, row_sumsq;
        int64_t n = 0, ns = 0;
    };
    Raw raw() const;
    static bool fromRaw(Raw r, ClassStats& out, std::string& err);

private:
    // Binary variables keep class 1 only: class 0 is the total minus class 1.
    bool binary(size_t v) const { return n_classes_[v] == 2; }
    void sums(size_t v, int32_t c, int64_t s, double& n, double& sx, double& sxx) const;

    int64_t ns_ = 0, n_ = 0;
    std::vector<int32_t> n_classes_;
    std::vector<int64_t> row_of_;           // first row of each variable
    std::vector<int64_t> counts_;           // per row
    std::vector<double>  shift_;            // per sample: values are summed minus this
    std::vector<double>  sum_, sumsq_;      // all traces, per sample
    std::vector<double>  rsum_, rsumsq_;    // rows × samples
    bool have_shift_ = false;
};

// Streams the dataset through `stats` (one pass). progress(done, total) → false cancels.
bool accumulate(const Dataset& ds, const VariableSet& vs, ClassStats& stats, int64_t mem_budget,
                const std::function<bool(int64_t, int64_t)>& progress, DropCounts& drops, std::string& err);

// Positions (into ds.traces) of the traces with every label known.
std::vector<int64_t> knownRows(const VariableSet& vs, size_t n);

// Streams the traces with every label known (at least min_traces of them) to
// sink(rows, nb, classes): nb rows of ds.L samples and their nb × V classes.
bool streamKnown(const Dataset& ds, const VariableSet& vs, size_t min_traces, int64_t mem_budget,
                 const std::function<bool(int64_t, int64_t)>& progress,
                 const std::function<void(const float*, int64_t, const uint16_t*)>& sink,
                 DropCounts& drops, std::string& err);

}  // namespace ta
