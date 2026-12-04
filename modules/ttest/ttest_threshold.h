#pragma once
// The t-test's significance threshold (Calc TH in the result tab).
//
//   Zhang, Ding, Durvaux, Standaert, Fei — "Towards Sound and Optimal Leakage
//   Detection Procedure", IACR ePrint 2017/287 (EuroS&P 2018).
//
// For an overall type I error rate α over n_L tests (samples), each sample is
// tested at the Šidák level α_TH = 1 − (1 − α)^(1/n_L) (Section 3.1), so the
// threshold is TH = CDF_t⁻¹(1 − α_TH/2, ν), with ν the Welch degrees of
// freedom. For large ν it converges to the standard normal quantile.

#include <cstdint>
#include <vector>

// Φ⁻¹(p), Abramowitz & Stegun 26.2.17: |error| ≤ 4.5·10⁻⁴.
double invNormCdf(double p);

// The t distribution's quantile, Cornish-Fisher expansion (good for ν > 5);
// the normal quantile from ν ≥ 200.
double invTCdf(double p, double df);

// α_TH for n_tests tests at an overall level alpha.
double sidakAlpha(double alpha, int64_t n_tests);

// TH = CDF_t⁻¹(1 − α_TH/2, ν).
double ttestThreshold(double alpha, int64_t n_tests, double df);

// Welch ν for groups of n_a and n_b traces of equal variance: what is left
// to go on when a curve comes without its per-sample df.
double welchDfEqualVariance(double n_a, double n_b);

// The median of a per-sample df (0 when there is none).
double medianDf(std::vector<double> df);
