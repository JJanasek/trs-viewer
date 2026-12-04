// The FFT Spectrum analysis' math (modules/fft/fft_spectrum.h).
#include <gtest/gtest.h>
#include "fft_spectrum.h"

#include <cmath>
#include <vector>

namespace {
const double kPi = 3.14159265358979323846;

// A cosine of amplitude a at bin k of an n-point FFT.
std::vector<float> tone(int64_t n, double k, double a) {
    std::vector<float> x(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) x[static_cast<size_t>(i)] = static_cast<float>(a * std::cos(2.0 * kPi * k * i / n));
    return x;
}
}  // namespace

TEST(FftSpectrum, NextPow2) {
    EXPECT_EQ(nextPow2(0), 1);
    EXPECT_EQ(nextPow2(1), 1);
    EXPECT_EQ(nextPow2(2), 2);
    EXPECT_EQ(nextPow2(3), 4);
    EXPECT_EQ(nextPow2(1000), 1024);
    EXPECT_EQ(nextPow2(1024), 1024);
}

TEST(FftSpectrum, AToneShowsItsAmplitudeAtItsBin) {
    const int64_t n = 256;
    const auto x = tone(n, 16, 3.0);
    Fft fft;
    std::vector<float> s;
    spectrumOf(x.data(), n, windowCoeffs(WindowKind::Rectangular, n), n, SpectrumOut::Amplitude, fft, s);
    ASSERT_EQ(s.size(), 129u);
    EXPECT_NEAR(s[16], 3.0f, 1e-3f);
    EXPECT_NEAR(s[10], 0.0f, 1e-3f);

    spectrumOf(x.data(), n, windowCoeffs(WindowKind::Rectangular, n), n, SpectrumOut::Decibel, fft, s);
    EXPECT_NEAR(s[16], 20.0 * std::log10(3.0), 1e-3);
}

TEST(FftSpectrum, ZeroPaddingKeepsTheAmplitude) {
    // 128 samples of a tone at bin 8, padded to 256: the tone lands on bin 16
    // and keeps the amplitude of the 128 samples.
    const int64_t n = 128;
    const auto x = tone(n, 8, 3.0);
    Fft fft;
    std::vector<float> s;
    spectrumOf(x.data(), n, windowCoeffs(WindowKind::Rectangular, n), 256, SpectrumOut::Amplitude, fft, s);
    ASSERT_EQ(s.size(), 129u);
    EXPECT_NEAR(s[16], 3.0f, 1e-3f);
}

TEST(FftSpectrum, PhaseOfASine) {
    const int64_t n = 64;
    std::vector<float> x(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) x[static_cast<size_t>(i)] = static_cast<float>(std::sin(2.0 * kPi * 4 * i / n));
    Fft fft;
    std::vector<float> s;
    spectrumOf(x.data(), n, windowCoeffs(WindowKind::Rectangular, n), n, SpectrumOut::Phase, fft, s);
    EXPECT_NEAR(std::abs(s[4]), kPi / 2, 1e-3);   // sin = cos shifted by a quarter turn
}

TEST(FftSpectrum, AverageMinMax) {
    SpectrumAverage avg(3);
    avg.add({1.0f, 5.0f, -1.0f});
    avg.add({3.0f, 1.0f, -3.0f});
    EXPECT_EQ(avg.count(), 2);
    const auto m = avg.mean();
    EXPECT_FLOAT_EQ(m[0], 2.0f);
    EXPECT_FLOAT_EQ(m[1], 3.0f);
    EXPECT_FLOAT_EQ(m[2], -2.0f);
    EXPECT_FLOAT_EQ(avg.min()[1], 1.0f);
    EXPECT_FLOAT_EQ(avg.max()[2], -1.0f);
    EXPECT_EQ(SpectrumAverage(2).mean(), std::vector<float>(2, 0.0f));
}
