#pragma once
// The FFT Spectrum analysis without its window: one trace's spectrum, and the
// average (with min/max envelope) of many.

#include "dsp.h"

#include <cstdint>
#include <vector>

// Smallest power of two ≥ n (n ≤ 1 → 1).
int64_t nextPow2(int64_t n);

// What spectrumOf() reports per bin.
enum class SpectrumOut { Amplitude = 0, Decibel = 1, Phase = 2 };

// The one-sided spectrum of x[0..n) as the FFT tab shows it: windowed, then
// zero-padded to fft_in_n (padding after windowing never changes what the
// window tapered), fft_in_n / 2 + 1 bins. Amplitude is that of the n samples,
// not of the padded length; dB is 20·log10 of it (−200 for 0). The window,
// FFT and amplitude scaling are those of the FFT Magnitude stage (dsp.h).
void spectrumOf(const float* x, int64_t n, const std::vector<float>& window, int64_t fft_in_n,
                SpectrumOut out, Fft& fft, std::vector<float>& spectrum);

// The per-bin mean, minimum and maximum of spectra of one length.
class SpectrumAverage {
public:
    explicit SpectrumAverage(int64_t bins);
    void add(const std::vector<float>& spectrum);
    void add(const float* spectrum, int64_t bins);
    int64_t count() const { return n_; }
    std::vector<float> mean() const;
    const std::vector<float>& min() const { return min_; }
    const std::vector<float>& max() const { return max_; }

private:
    std::vector<double> sum_;
    std::vector<float>  min_, max_;
    int64_t n_ = 0;
};
