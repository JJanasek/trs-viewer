#pragma once
// How good the posteriors are: per variable (accuracy, rank of the truth,
// guessing entropy, perceived information) and per group of variables (the
// rank of the whole group's true value among all combinations, estimated by
// histogram convolution, Glowacz et al. 2015).

#include <cstdint>
#include <string>
#include <vector>

namespace ta {

struct VarMetrics {
    int64_t n = 0;              // traces with a known true class
    double accuracy = 0, wilson_lo = 0, wilson_hi = 0;   // top-1, 95 % interval
    double top5 = 0;
    double mean_rank = 0;       // 0 = first; ties count half
    double mean_log2_rank = 0;  // mean log2(rank + 1) (often called guessing entropy)
    double mean_log2p = 0;      // mean log2 p(true), clamped at log2(1e-12)
    double pi = 0;              // H(prior) + mean log2 p(true): bits per trace
    int64_t clamped = 0;        // log p(true) that were below the clamp (or −inf)
};

// logp: n × stride, the variable's C classes at offset; truth per trace (−1 = unknown).
// A NaN p(true) counts as the worst rank. `valid` (n, optional) skips traces.
VarMetrics evalVariable(const float* logp, int64_t n, int64_t stride, int32_t C, const int32_t* truth,
                        int64_t truth_stride, const std::vector<double>& log_prior,
                        const uint8_t* valid = nullptr);

// The same from each trace's rank of the truth and log p(true) (top-K posteriors).
VarMetrics evalRanks(const int32_t* rank, const float* truth_logp, int64_t n, int64_t stride, int32_t C,
                     const int32_t* truth, const std::vector<double>& log_prior, const uint8_t* valid = nullptr);

// The mean log2(rank + 1) of a uniform guess among C classes.
double chanceLog2Rank(int32_t C);

struct RankBounds { double lo = 0, est = 0, hi = 0; };   // log2(rank + 1)

// The rank of the true combination of `vars` (each logp row has C_v classes)
// among all combinations, for one trace. Impossible classes (−inf, NaN) rank
// below every possible one.
RankBounds groupRank(const std::vector<const float*>& logp, const std::vector<int32_t>& C,
                     const std::vector<int32_t>& truth, int n_bins = 4000);

// For tests: exact rank by enumeration (product of C at most 2^22).
double exactLog2Rank(const std::vector<const float*>& logp, const std::vector<int32_t>& C,
                     const std::vector<int32_t>& truth);

}  // namespace ta
