#pragma once
// Helpers shared by the tests (tests/ and modules/<m>/tests/): a set of
// traces in memory that owns its samples, a progress callback that never
// cancels, and reproducible noise.
//
//     trs_test::TraceSet s(200, 64, 1);          // 200 traces × 64 samples, 1 data byte
//     for (int t = 0; t < s.n; t++) {
//         s.data(t)[0] = t % 2;                   // the group
//         s.at(t, 10) = s.data(t)[0] ? 1.f : 0.f; // the leak
//     }
//     TrsFile& f = s.open();

#include "trs_file.h"

#include <cstdint>
#include <random>
#include <vector>

namespace trs_test {

// For the core runs' progress(done, total) parameter.
inline bool noProgress(int64_t, int64_t) { return true; }

// One trace of a file as it is stored (no pipeline).
inline std::vector<float> rowOf(const TrsFile& f, int32_t trace) {
    std::vector<float> r(static_cast<size_t>(f.header().num_samples));
    f.readSamples(trace, 0, f.header().num_samples, r.data());
    return r;
}

// n traces of ns samples and dl data bytes each, zero to start with; open()
// gives the TrsFile that reads them (from this object's own memory, so keep
// it alive as long as the file is used).
struct TraceSet {
    int32_t n, ns, dl;
    std::vector<float>   samples;
    std::vector<uint8_t> bytes;
    TrsFile              file;

    TraceSet(int32_t n_traces, int32_t n_samples, int32_t data_length = 0)
        : n(n_traces), ns(n_samples), dl(data_length),
          samples(static_cast<size_t>(n_traces) * static_cast<size_t>(n_samples), 0.0f),
          bytes(static_cast<size_t>(n_traces) * static_cast<size_t>(data_length), 0) {}
    TraceSet(const TraceSet&) = delete;
    TraceSet& operator=(const TraceSet&) = delete;

    float& at(int32_t trace, int32_t sample) {
        return samples[static_cast<size_t>(trace) * static_cast<size_t>(ns) + static_cast<size_t>(sample)];
    }
    float* row(int32_t trace) { return &at(trace, 0); }
    uint8_t* data(int32_t trace) { return bytes.data() + static_cast<size_t>(trace) * static_cast<size_t>(dl); }

    // Gaussian noise of sd `sigma` on every sample, reproducible by seed.
    void addNoise(float sigma, uint32_t seed = 1) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> g(0.0f, sigma);
        for (float& v : samples) v += g(rng);
    }

    TrsFile& open(const char* name = "synthetic") {
        file.openFromArray(samples.data(), n, ns, name, dl > 0 ? bytes.data() : nullptr,
                           static_cast<int16_t>(dl));
        return file;
    }
};

}  // namespace trs_test
