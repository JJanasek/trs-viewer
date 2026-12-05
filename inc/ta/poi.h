#pragma once
// Point-of-interest scores per variable and sample, all from ClassStats.

#include "ta/class_stats.h"

#include <string>
#include <vector>

namespace ta {

enum class PoiMethod { SNR, SOSD, SOST, T, Corr, F, R2 };   // R2: linear models only

bool parsePoiMethod(const std::string& s, PoiMethod& m, std::string& err);
const char* poiMethodName(PoiMethod m);

// Score of variable v at every sample. Classes with fewer than min_count
// traces are left out. T needs a binary variable (false otherwise).
bool scoreVariable(const ClassStats& st, size_t v, PoiMethod m, int min_count,
                   const std::vector<double>& class_value, std::vector<float>& out, std::string& err);

// Scores outside samples [lo, hi) become NaN, so no point is chosen there
// (a target's own window).
void keepRange(std::vector<float>& score, int64_t lo, int64_t hi);

// The k highest scores at least min_dist samples apart, highest first.
std::vector<int32_t> topK(const std::vector<float>& score, int k, int min_dist);

}  // namespace ta
