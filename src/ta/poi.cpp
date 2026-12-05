#include "ta/poi.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace ta {

bool parsePoiMethod(const std::string& s, PoiMethod& m, std::string& err) {
    if (s == "snr") m = PoiMethod::SNR;
    else if (s == "sosd") m = PoiMethod::SOSD;
    else if (s == "sost") m = PoiMethod::SOST;
    else if (s == "t") m = PoiMethod::T;
    else if (s == "corr") m = PoiMethod::Corr;
    else if (s == "f") m = PoiMethod::F;
    else if (s == "r2") m = PoiMethod::R2;
    else { err = "unknown POI method '" + s + "' (snr, sosd, sost, t, corr, f; r2 for linear models)"; return false; }
    return true;
}

const char* poiMethodName(PoiMethod m) {
    switch (m) {
    case PoiMethod::SNR:  return "snr";
    case PoiMethod::SOSD: return "sosd";
    case PoiMethod::SOST: return "sost";
    case PoiMethod::T:    return "t";
    case PoiMethod::Corr: return "corr";
    case PoiMethod::F:    return "f";
    case PoiMethod::R2:   return "r2";
    }
    return "?";
}

bool scoreVariable(const ClassStats& st, size_t v, PoiMethod m, int min_count,
                   const std::vector<double>& class_value, std::vector<float>& out, std::string& err) {
    const int32_t C = st.classes(v);
    const int64_t ns = st.samples();
    if (m == PoiMethod::T && C != 2) { err = "the t score needs two classes; use sost"; return false; }
    if (m == PoiMethod::R2) { err = "r2 scores linear models (--model-kind linear)"; return false; }
    std::vector<int32_t> cls;
    std::vector<double> nc;
    for (int32_t c = 0; c < C; c++) {
        const int64_t n = st.count(v, c);
        if (n >= std::max(1, min_count)) { cls.push_back(c); nc.push_back(static_cast<double>(n)); }
    }
    out.assign(static_cast<size_t>(ns), 0.0f);
    const size_t K = cls.size();
    if (K < 2) return true;   // nothing to compare
    const double N = std::accumulate(nc.begin(), nc.end(), 0.0);
    std::vector<double> mu(K), var(K);
    for (int64_t s = 0; s < ns; s++) {
        for (size_t k = 0; k < K; k++) {
            mu[k]  = st.mean(v, cls[k], s);
            var[k] = st.var(v, cls[k], s);
        }
        double score = 0;
        switch (m) {
        case PoiMethod::SNR: {
            double gm = 0;
            for (size_t k = 0; k < K; k++) gm += nc[k] * mu[k];
            gm /= N;
            // As SNRAccumulator: signal over every class, noise the mean
            // variance of the classes of two or more traces.
            double sig = 0, noise = 0, n_noise = 0;
            for (size_t k = 0; k < K; k++) {
                sig += nc[k] * (mu[k] - gm) * (mu[k] - gm);
                if (nc[k] >= 2) { noise += nc[k] * var[k]; n_noise += nc[k]; }
            }
            score = noise > 0 ? (sig / N) / (noise / n_noise) : 0;
            break;
        }
        case PoiMethod::SOSD: {
            double s1 = 0, s2 = 0;
            for (size_t k = 0; k < K; k++) { s1 += mu[k]; s2 += mu[k] * mu[k]; }
            score = static_cast<double>(K) * s2 - s1 * s1;   // Σ_{i<j} (μi − μj)²
            break;
        }
        case PoiMethod::SOST:
            for (size_t i = 0; i < K; i++)
                for (size_t j = i + 1; j < K; j++) {
                    const double d = var[i] / nc[i] + var[j] / nc[j];
                    if (d > 0) score += (mu[i] - mu[j]) * (mu[i] - mu[j]) / d;
                }
            break;
        case PoiMethod::T: {
            const double d = std::sqrt(var[0] / nc[0] + var[1] / nc[1]);
            score = d > 0 ? std::fabs(mu[0] - mu[1]) / d : 0;
            break;
        }
        case PoiMethod::Corr: {
            // Pearson of the sample with the class's value, from the class sums.
            double sy = 0, syy = 0, sx = 0, sxy = 0, sxx = 0;
            for (size_t k = 0; k < K; k++) {
                const double y = class_value[static_cast<size_t>(cls[k])];
                sy  += nc[k] * y;
                syy += nc[k] * y * y;
                sx  += nc[k] * mu[k];
                sxy += nc[k] * mu[k] * y;
                sxx += (nc[k] - 1) * var[k] + nc[k] * mu[k] * mu[k];
            }
            const double cov = sxy - sx * sy / N, vx = sxx - sx * sx / N, vy = syy - sy * sy / N;
            score = vx > 0 && vy > 0 ? std::fabs(cov) / std::sqrt(vx * vy) : 0;
            break;
        }
        case PoiMethod::R2:
            break;
        case PoiMethod::F: {
            double gm = 0;
            for (size_t k = 0; k < K; k++) gm += nc[k] * mu[k];
            gm /= N;
            double between = 0, within = 0;
            for (size_t k = 0; k < K; k++) {
                between += nc[k] * (mu[k] - gm) * (mu[k] - gm);
                within  += (nc[k] - 1) * var[k];
            }
            const double dfb = static_cast<double>(K - 1), dfw = N - static_cast<double>(K);
            score = within > 0 && dfw > 0 ? (between / dfb) / (within / dfw) : 0;
            break;
        }
        }
        out[static_cast<size_t>(s)] = static_cast<float>(score);
    }
    return true;
}

void keepRange(std::vector<float>& score, int64_t lo, int64_t hi) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const int64_t n = static_cast<int64_t>(score.size());
    for (int64_t i = 0; i < std::min(lo, n); i++) score[static_cast<size_t>(i)] = nan;
    for (int64_t i = std::max<int64_t>(hi, 0); i < n; i++) score[static_cast<size_t>(i)] = nan;
}

std::vector<int32_t> topK(const std::vector<float>& score, int k, int min_dist) {
    // NaN or ±inf scores (a constant sample, too few traces) never win.
    std::vector<int32_t> order;
    order.reserve(score.size());
    for (int32_t i = 0; i < static_cast<int32_t>(score.size()); i++) if (std::isfinite(score[static_cast<size_t>(i)])) order.push_back(i);
    // Highest first, ties by position: the order a stable sort of the positions gives.
    auto before = [&](int32_t a, int32_t b) {
        const float sa = score[static_cast<size_t>(a)], sb = score[static_cast<size_t>(b)];
        return sa > sb || (sa == sb && a < b);
    };
    const int dist = std::max(1, min_dist);
    std::vector<int32_t> out;
    if (k <= 0 || order.empty()) return out;
    // Only the best few candidates are ever looked at: sort just those, and
    // more of them when too many fall within min_dist of a chosen point.
    const size_t n = order.size();
    size_t m = std::min(n, std::max<size_t>(256, static_cast<size_t>(k) * static_cast<size_t>(dist) * 4));
    for (;;) {
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(m), order.end(), before);
        out.clear();
        for (size_t c = 0; c < m && static_cast<int>(out.size()) < k; c++) {
            const int32_t s = order[c];
            bool ok = true;
            for (int32_t p : out) if (std::abs(p - s) < dist) { ok = false; break; }
            if (ok) out.push_back(s);
        }
        if (static_cast<int>(out.size()) >= k || m == n) return out;
        m = std::min(n, m * 4);
    }
}

}  // namespace ta
