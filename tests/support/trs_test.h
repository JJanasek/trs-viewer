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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace trs_test {

// For the core runs' progress(done, total) parameter.
inline bool noProgress(int64_t, int64_t) { return true; }

// Deterministic noise from a seed (splitmix64): uniform in [0, 1), and
// standard normal (Box–Muller). The same values on every platform.
inline double u01(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return static_cast<double>(x >> 11) / 9007199254740992.0;
}
inline double gauss(uint64_t seed) {
    const double a = std::max(1e-12, u01(seed * 2 + 1)), b = u01(seed * 2 + 2);
    return std::sqrt(-2 * std::log(a)) * std::cos(6.283185307179586 * b);
}
// Hash noise in [-0.5, 0.5) for trace t, sample s.
inline float hashNoise(int t, int s) {
    const double x = std::sin((t * 131 + s * 17) * 12.9898) * 43758.5453;
    return static_cast<float>(x - std::floor(x)) - 0.5f;
}

// One trace of a file as it is stored (no pipeline).
inline std::vector<float> rowOf(const TrsFile& f, int32_t trace) {
    std::vector<float> r(static_cast<size_t>(f.header().num_samples));
    f.readSamples(trace, 0, f.header().num_samples, r.data());
    return r;
}

// n traces of ns samples and dl data bytes each, zero to start with; open()
// gives the TrsFile that reads them (a copy: change the samples, open again).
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
    float at(int32_t trace, int32_t sample) const {
        return samples[static_cast<size_t>(trace) * static_cast<size_t>(ns) + static_cast<size_t>(sample)];
    }
    const float* row(int32_t trace) const { return samples.data() + static_cast<size_t>(trace) * static_cast<size_t>(ns); }
    const uint8_t* data(int32_t trace) const { return bytes.data() + static_cast<size_t>(trace) * static_cast<size_t>(dl); }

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

// Bytes of a file being built by hand, little-endian.
struct Bytes {
    std::vector<uint8_t> b;
    Bytes& u8(int v) { b.push_back(static_cast<uint8_t>(v)); return *this; }
    Bytes& u16(int v) { u8(v & 0xFF); return u8((v >> 8) & 0xFF); }
    Bytes& u32(uint32_t v) { for (int i = 0; i < 4; i++) u8(static_cast<int>((v >> (8 * i)) & 0xFF)); return *this; }
    Bytes& raw(const void* p, size_t n) { auto* c = static_cast<const uint8_t*>(p); b.insert(b.end(), c, c + n); return *this; }
    Bytes& str(const std::string& s) { u16(static_cast<int>(s.size())); return raw(s.data(), s.size()); }
    // A TRS header tag: short length form below 0x80, else 0x82 + 2 bytes.
    Bytes& tag(int t, const Bytes& v) {
        u8(t);
        if (v.b.size() < 0x80) u8(static_cast<int>(v.b.size()));
        else { u8(0x82); u16(static_cast<int>(v.b.size())); }
        return raw(v.b.data(), v.b.size());
    }
    Bytes& endHeader() { return u8(0x5F).u8(0); }   // TRACE_BLOCK: the traces follow
};

// The usual TRS header tags: traces (0x41), samples (0x42), sample coding
// (0x43: 0x01 int8, 0x02 int16, 0x14 float) and data bytes per trace (0x44).
// More tags may follow; then endHeader() and the traces.
inline Bytes trsHeader(int32_t traces, int32_t samples, int coding, int data_len) {
    Bytes h;
    h.tag(0x41, Bytes().u32(static_cast<uint32_t>(traces)));
    h.tag(0x42, Bytes().u32(static_cast<uint32_t>(samples)));
    h.tag(0x43, Bytes().u8(coding));
    h.tag(0x44, Bytes().u16(data_len));
    return h;
}

inline void saveBytes(const std::string& path, const Bytes& bytes) {
    std::ofstream(path, std::ios::binary | std::ios::trunc)
        .write(reinterpret_cast<const char*>(bytes.b.data()), static_cast<std::streamsize>(bytes.b.size()));
}

}  // namespace trs_test
