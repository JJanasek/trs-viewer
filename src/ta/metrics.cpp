#include "ta/metrics.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace ta {

namespace {
constexpr double kClamp = -27.631021115928547;   // ln(1e-12)
}

VarMetrics evalVariable(const float* logp, int64_t n, int64_t stride, int32_t C, const int32_t* truth,
                        int64_t truth_stride, const std::vector<double>& log_prior) {
    VarMetrics m;
    double ok = 0, top5 = 0, rank = 0, ge = 0, lp = 0;
    for (int64_t t = 0; t < n; t++) {
        const int32_t y = truth[t * truth_stride];
        if (y < 0 || y >= C) continue;
        const float* p = logp + t * stride;
        const float py = p[y];
        int64_t above = 0, ties = 0;
        for (int32_t c = 0; c < C; c++) {
            if (c == y) continue;
            if (p[c] > py) above++;
            else if (p[c] == py) ties++;
        }
        const double r = static_cast<double>(above) + 0.5 * static_cast<double>(ties);
        ok += above == 0 && ties == 0;
        top5 += r < 5;
        rank += r;
        ge += std::log2(r + 1);
        double l = py;
        if (!(l >= kClamp)) { l = kClamp; m.clamped++; }
        lp += l / std::log(2.0);
        m.n++;
    }
    if (m.n == 0) return m;
    const double N = static_cast<double>(m.n);
    m.accuracy = ok / N;
    m.top5 = top5 / N;
    m.mean_rank = rank / N;
    m.ge = ge / N;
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
    return m;
}

RankBounds groupRank(const std::vector<const float*>& logp, const std::vector<int32_t>& C,
                     const std::vector<int32_t>& truth, int n_bins) {
    RankBounds rb;
    const size_t V = logp.size();
    if (V == 0) return rb;
    // A common bin width over the group's whole score range.
    std::vector<double> lo(V), range(V);
    double total = 0;
    for (size_t v = 0; v < V; v++) {
        double mn = 0, mx = kClamp;
        for (int32_t c = 0; c < C[v]; c++) {
            const double l = std::max(kClamp, static_cast<double>(logp[v][c]));
            mn = std::min(mn, l);
            mx = std::max(mx, l);
        }
        lo[v] = mn;
        range[v] = mx - mn;
        total += range[v];
    }
    const double w = total > 0 ? total / n_bins : 1.0;
    std::vector<double> hist{1.0};
    int64_t true_bin = 0;
    for (size_t v = 0; v < V; v++) {
        const int64_t nb = static_cast<int64_t>(std::floor(range[v] / w)) + 1;
        std::vector<std::pair<int64_t, double>> h;   // bin → count (classes in it)
        {
            std::vector<double> dense(static_cast<size_t>(nb), 0.0);
            for (int32_t c = 0; c < C[v]; c++) {
                const double l = std::max(kClamp, static_cast<double>(logp[v][c]));
                dense[static_cast<size_t>(std::min<int64_t>(nb - 1, static_cast<int64_t>((l - lo[v]) / w)))] += 1;
            }
            for (int64_t b = 0; b < nb; b++) if (dense[static_cast<size_t>(b)] > 0) h.push_back({b, dense[static_cast<size_t>(b)]});
        }
        const double ly = std::max(kClamp, static_cast<double>(logp[v][truth[v]]));
        true_bin += std::min<int64_t>(nb - 1, static_cast<int64_t>((ly - lo[v]) / w));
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
