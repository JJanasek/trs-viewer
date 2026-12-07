#pragma once
// The weights a trs-cli ta profile model (ModelFile) gives each sample of its
// window: per variable, for each of its points, the length of the point's row
// of the projection (PCA, LDA, or the identity for plain samples), scaled so
// the variable's largest is 1. A component mixes samples, so it has no single
// time; these weights put it back on the sample axis, where the instruction
// timeline names the instructions behind it.

#include "ta/io.h"

#include <cstdint>
#include <string>
#include <vector>

struct ModelWeights {
    int64_t L = 0;                              // window samples (meta "samples", else last point + 1)
    int64_t first_sample = 0;                   // raw sample of window index 0
    bool keeps_positions = true;                // window index i is raw sample first_sample + i
    std::vector<std::string> names;             // per variable
    std::vector<std::vector<float>> weight;     // per variable: L values, 0 where it has no point
    std::vector<std::vector<int32_t>> points;   // per variable: its points (window indices), by weight, largest first
    std::vector<int> dims;                      // per variable: the projection's output size (0 = not fitted)
    std::string reduce;                         // meta fit.reduce (samples, pca, lda) if given
};

bool modelWeights(const ta::ModelFile& m, ModelWeights& out, std::string& err);
// The largest weight of any variable at each sample.
std::vector<float> maxOverVariables(const ModelWeights& w);
