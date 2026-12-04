#include "fft_spectrum.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>

int64_t nextPow2(int64_t n) {
    int64_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

void spectrumOf(const float* x, int64_t n, const std::vector<float>& window, int64_t fft_in_n,
                SpectrumOut out, Fft& fft, std::vector<float>& spectrum) {
    std::vector<float> in(static_cast<size_t>(fft_in_n), 0.0f);
    const int64_t m = std::min<int64_t>({n, fft_in_n, static_cast<int64_t>(window.size())});
    for (int64_t s = 0; s < m; ++s) in[static_cast<size_t>(s)] = x[s] * window[static_cast<size_t>(s)];
    std::vector<std::complex<float>> f;
    fft.forwardReal(in, f);
    const int64_t bins = fft_in_n / 2 + 1;
    spectrum.assign(static_cast<size_t>(bins), 0.0f);
    if (static_cast<int64_t>(f.size()) < bins) return;
    if (out == SpectrumOut::Phase) {
        for (int64_t k = 0; k < bins; ++k) spectrum[static_cast<size_t>(k)] = std::arg(f[static_cast<size_t>(k)]);
        return;
    }
    oneSidedAmplitude(f.data(), fft_in_n, spectrum.data());
    const float rescale = static_cast<float>(fft_in_n) / static_cast<float>(std::max<int64_t>(1, n));
    for (float& v : spectrum) {
        v *= rescale;
        if (out == SpectrumOut::Decibel) v = v > 0.0f ? 20.0f * std::log10(v) : -200.0f;
    }
}

SpectrumAverage::SpectrumAverage(int64_t bins)
    : sum_(static_cast<size_t>(bins), 0.0),
      min_(static_cast<size_t>(bins), std::numeric_limits<float>::max()),
      max_(static_cast<size_t>(bins), -std::numeric_limits<float>::max()) {}

void SpectrumAverage::add(const std::vector<float>& spectrum) {
    add(spectrum.data(), static_cast<int64_t>(spectrum.size()));
}

void SpectrumAverage::add(const float* spectrum, int64_t n) {
    const size_t bins = std::min(sum_.size(), static_cast<size_t>(std::max<int64_t>(0, n)));
    for (size_t k = 0; k < bins; ++k) {
        const float v = spectrum[k];
        sum_[k] += static_cast<double>(v);
        min_[k] = std::min(min_[k], v);
        max_[k] = std::max(max_[k], v);
    }
    ++n_;
}

std::vector<float> SpectrumAverage::mean() const {
    std::vector<float> m(sum_.size(), 0.0f);
    if (n_ > 0)
        for (size_t k = 0; k < m.size(); ++k) m[k] = static_cast<float>(sum_[k] / static_cast<double>(n_));
    return m;
}
