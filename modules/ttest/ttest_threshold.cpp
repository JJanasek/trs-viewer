#include "ttest_threshold.h"

#include <algorithm>
#include <cmath>

double invNormCdf(double p) {
    if (p <= 0.0) return -1e300;
    if (p >= 1.0) return  1e300;
    const bool upper = p > 0.5;
    const double q = upper ? 1.0 - p : p;
    const double t = std::sqrt(-2.0 * std::log(q));
    const double z = t - (2.515517 + t * (0.802853 + t * 0.010328))
                         / (1.0 + t * (1.432788 + t * (0.189269 + t * 0.001308)));
    return upper ? z : -z;
}

double invTCdf(double p, double df) {
    const double z = invNormCdf(p);
    if (df >= 200.0) return z;
    const double g = (z * z * z + z) / (4.0 * df);
    const double h = (5.0 * z * z * z * z * z + 16.0 * z * z * z + 3.0 * z) / (96.0 * df * df);
    return z + g + h;
}

double sidakAlpha(double alpha, int64_t n_tests) {
    return 1.0 - std::pow(1.0 - alpha, 1.0 / static_cast<double>(std::max<int64_t>(1, n_tests)));
}

double ttestThreshold(double alpha, int64_t n_tests, double df) {
    return invTCdf(1.0 - sidakAlpha(alpha, n_tests) / 2.0, df);
}

double welchDfEqualVariance(double a, double b) {
    const double num = (1.0 / a + 1.0 / b) * (1.0 / a + 1.0 / b);
    const double den = 1.0 / (a * a * (a - 1.0)) + 1.0 / (b * b * (b - 1.0));
    return den > 0.0 ? num / den : a + b - 2.0;
}

double medianDf(std::vector<double> df) {
    if (df.empty()) return 0.0;
    auto mid = df.begin() + static_cast<std::ptrdiff_t>(df.size() / 2);
    std::nth_element(df.begin(), mid, df.end());
    return *mid;
}
