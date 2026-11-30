#include "ta/metrics.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace ta {

namespace {
constexpr double kClamp = -27.631021115928547;   // ln(1e-12)
}

namespace {

struct Acc {
    double ok = 0, top5 = 0, rank = 0, l2r = 0, lp = 0;
    void add(VarMetrics& m, double r, bool first, double l) {
        ok += first;
        top5 += r < 5;
        rank += r;
        l2r += std::log2(r + 1);
        if (!(l >= kClamp)) { l = kClamp; m.clamped++; }   // also NaN
        lp += l / std::log(2.0);
        m.n++;
    }
    void finish(VarMetrics& m, int32_t C, const std::vector<double>& log_prior) const {
        if (m.n == 0) return;
        const double N = static_cast<double>(m.n);
        m.accuracy = ok / N;
        m.top5 = top5 / N;
        m.mean_rank = rank / N;
        m.mean_log2_rank = l2r / N;
        m.mean_log2p = lp / N;
        // Wilson score interval, z = 1.96
        const double z = 1.96, ph = m.accuracy;
        const double den = 1 + z * z / N, mid = (ph + z * z / (2 * N)) / den;
        const double half = z * std::sqrt(ph * (1 - ph) / N + z * z / (4 * N * N)) / den;
        m.wilson_lo = std::max(0.0, mid - half);
        m.wilson_hi = std::min(1.0, mid + half);
        double h = 0;
        for (int32_t c = 0; c < C && c < static_cast<int32_t>(log_prior.size()); c++)
            if (std::isfinite(log_prior[static_cast<size_t>(c)]))
                h -= std::exp(log_prior[static_cast<size_t>(c)]) * log_prior[static_cast<size_t>(c)] / std::log(2.0);
        m.pi = h + m.mean_log2p;
    }
};

}  // namespace

VarMetrics evalVariable(const float* logp, int64_t n, int64_t stride, int32_t C, const int32_t* truth,
                        int64_t truth_stride, const std::vector<double>& log_prior, const uint8_t* valid) {
    VarMetrics m;
    Acc acc;
    for (int64_t t = 0; t < n; t++) {
        const int32_t y = truth[t * truth_stride];
        if (y < 0 || y >= C || (valid && !valid[t])) continue;
        const float* p = logp + t * stride;
        const float py = p[y];
        if (std::isnan(py)) { acc.add(m, C - 1, false, py); continue; }
        int64_t above = 0, ties = 0;
        for (int32_t c = 0; c < C; c++) {
            if (c == y) continue;
            if (p[c] > py) above++;
            else if (p[c] == py) ties++;
        }
        acc.add(m, static_cast<double>(above) + 0.5 * static_cast<double>(ties), above == 0 && ties == 0, py);
    }
    acc.finish(m, C, log_prior);
    return m;
}

VarMetrics evalRanks(const int32_t* rank, const float* truth_logp, int64_t n, int64_t stride, int32_t C,
                     const int32_t* truth, const std::vector<double>& log_prior, const uint8_t* valid) {
    VarMetrics m;
    Acc acc;
    for (int64_t t = 0; t < n; t++) {
        const int64_t i = t * stride;
        if (truth[i] < 0 || truth[i] >= C || rank[i] < 0 || (valid && !valid[t])) continue;
        const float l = truth_logp[i];
        const double r = std::isnan(l) ? C - 1 : rank[i];
        acc.add(m, r, r == 0, l);
    }
    acc.finish(m, C, log_prior);
    return m;
}

double chanceLog2Rank(int32_t C) {
    double s = 0;
    for (int32_t r = 0; r < C; r++) s += std::log2(r + 1.0);
    return C > 0 ? s / C : 0;
}

RankBounds groupRank(const std::vector<const float*>& logp, const std::vector<int32_t>& C,
                     const std::vector<int32_t>& truth, int n_bins) {
    RankBounds rb;
    const size_t V = logp.size();
    if (V == 0) return rb;
    auto possible = [](float l) { return std::isfinite(l); };   // logp ≤ 0; +inf doesn't occur
    // Impossible classes form their own bucket below everything.
    double all = 1, finite_all = 1;
    bool truth_possible = true;
    std::vector<double> lo(V), range(V);
    double total = 0;
    for (size_t v = 0; v < V; v++) {
        double mn = std::numeric_limits<double>::infinity(), mx = -mn;
        int64_t f = 0;
        for (int32_t c = 0; c < C[v]; c++) {
            if (!possible(logp[v][c])) continue;
            mn = std::min(mn, static_cast<double>(logp[v][c]));
            mx = std::max(mx, static_cast<double>(logp[v][c]));
            f++;
        }
        if (!f) mn = mx = 0;
        all *= C[v];
        finite_all *= static_cast<double>(f);
        truth_possible = truth_possible && possible(logp[v][truth[v]]);
        lo[v] = mn;
        range[v] = mx - mn;
        total += range[v];
    }
    if (!truth_possible) {
        // Below every possible combination, tied with the other impossible ones.
        rb.lo = rb.est = rb.hi = std::log2(finite_all + 0.5 * std::max(0.0, all - finite_all - 1) + 1);
        return rb;
    }
    const double w = total > 0 ? total / n_bins : 1.0;
    std::vector<double> hist{1.0};
    int64_t true_bin = 0;
    for (size_t v = 0; v < V; v++) {
        const int64_t nb = static_cast<int64_t>(std::floor(range[v] / w)) + 1;
        auto bin = [&](double l) { return std::clamp<int64_t>(static_cast<int64_t>((l - lo[v]) / w), 0, nb - 1); };
        std::vector<std::pair<int64_t, double>> h;   // bin → count (classes in it)
        {
            std::vector<double> dense(static_cast<size_t>(nb), 0.0);
            for (int32_t c = 0; c < C[v]; c++)
                if (possible(logp[v][c])) dense[static_cast<size_t>(bin(logp[v][c]))] += 1;
            for (int64_t b = 0; b < nb; b++) if (dense[static_cast<size_t>(b)] > 0) h.push_back({b, dense[static_cast<size_t>(b)]});
        }
        true_bin += bin(logp[v][truth[v]]);
        std::vector<double> next(hist.size() + static_cast<size_t>(nb) - 1, 0.0);
        for (size_t i = 0; i < hist.size(); i++) {
            if (hist[i] == 0) continue;
            for (const auto& [b, cnt] : h) next[i + static_cast<size_t>(b)] += hist[i] * cnt;
        }
        hist.swap(next);
    }
    // Keys scoring above the truth's bin; each variable's rounding moves a key
    // by less than one bin, so V bins either side bound the rank.
    auto above = [&](int64_t from) {
        double s = 0;
        for (int64_t b = std::max<int64_t>(0, from); b < static_cast<int64_t>(hist.size()); b++) s += hist[static_cast<size_t>(b)];
        return s;
    };
    const int64_t Vb = static_cast<int64_t>(V);
    const double est = above(true_bin + 1) + 0.5 * std::max(0.0, hist[static_cast<size_t>(true_bin)] - 1);
    rb.lo = std::log2(above(true_bin + Vb + 1) + 1);
    rb.est = std::log2(est + 1);
    rb.hi = std::log2(above(true_bin - Vb) + 1);
    return rb;
}

double exactLog2Rank(const std::vector<const float*>& logp, const std::vector<int32_t>& C,
                     const std::vector<int32_t>& truth) {
    const size_t V = logp.size();
    double truth_score = 0;
    for (size_t v = 0; v < V; v++) truth_score += logp[v][truth[v]];
    std::vector<int32_t> idx(V, 0);
    double above = 0, ties = 0;
    while (true) {
        double s = 0;
        bool same = true;
        for (size_t v = 0; v < V; v++) { s += logp[v][idx[v]]; same = same && idx[v] == truth[v]; }
        if (!same) {
            if (s > truth_score) above++;
            else if (s == truth_score) ties++;
        }
        size_t v = 0;
        while (v < V && ++idx[v] == C[v]) idx[v++] = 0;
        if (v == V) break;
    }
    return std::log2(above + 0.5 * ties + 1);
}

}  // namespace ta
