#pragma once
// The signal-processing building blocks every analysis shares, so the same
// question gets the same answer wherever it is asked:
//
//   windowCoeffs      the taper windows (pipeline FFT/STFT stages, the FFT
//                     Spectrum analysis);
//   Fft               the one FFT (Eigen's), with its plan-cache trap handled
//                     once: a plan is per length;
//   oneSidedAmplitude the amplitude spectrum as every magnitude output shows it;
//   binOfNormalized / normalizedOfBin
//                     fractions of Nyquist <-> FFT bins;
//   NccTemplate       normalised cross-correlation of a template slid along a
//                     signal (Align Traces, Patterns, Cross-Correlation's
//                     template match).

#include <complex>
#include <cstdint>
#include <vector>

#include <unsupported/Eigen/FFT>

enum class WindowKind { Rectangular = 0, Hann = 1, Hamming = 2, Blackman = 3 };
constexpr int kWindowKinds = 4;   // WindowKind values 0 .. kWindowKinds − 1

const char* windowName(WindowKind k);

// n coefficients of the symmetric window (n − 1 in the denominator).
std::vector<float> windowCoeffs(WindowKind kind, int64_t n);

// windowCoeffs() of the last (window, n) asked for, kept for the next call.
class WindowCache {
public:
    const std::vector<float>& get(WindowKind w, int64_t n) {
        if (n != n_ || w != w_) { coeffs_ = windowCoeffs(w, n); n_ = n; w_ = w; }
        return coeffs_;
    }
private:
    std::vector<float> coeffs_;
    int64_t n_ = -1;
    WindowKind w_ = WindowKind::Rectangular;
};

// Forward and inverse FFTs of one length at a time. Eigen's FFT corrupts its
// plan cache when one instance sees a new length, so the plan is rebuilt
// whenever the length changes. Not thread-safe: one instance per thread.
class Fft {
public:
    // Real input of length n → its n/2 + 1 non-negative-frequency bins.
    void forwardReal(const std::vector<float>& in, std::vector<std::complex<float>>& half);
    // The inverse of forwardReal: n real samples (n given, so odd n comes back whole).
    void inverseReal(const std::vector<std::complex<float>>& half, int64_t n, std::vector<float>& out);
    // Full complex transforms of length n.
    void forward(const std::vector<std::complex<float>>& in, std::vector<std::complex<float>>& out);
    void inverse(const std::vector<std::complex<float>>& in, std::vector<std::complex<float>>& out);

private:
    void plan(int64_t n);
    Eigen::FFT<float> fft_;
    int64_t n_ = -1;
};

// |X_k| / n, doubled for every bin that stands for two (a positive and a
// negative frequency): all but DC and, for even n, Nyquist. half has
// n/2 + 1 bins; out gets as many.
// Smallest power of two ≥ n (n ≤ 1 → 1).
int64_t nextPow2(int64_t n);

void oneSidedAmplitude(const std::complex<float>* half, int64_t n, float* out);

// A frequency as a fraction of Nyquist (0..1) and bin k of an n-point FFT:
// bin k is k / (n / 2) of Nyquist, for odd n as well.
double binOfNormalized(double f, int64_t n);
double normalizedOfBin(double k, int64_t n);

// Pearson correlation of a template with every placement of it in a signal:
// r in [-1, 1], 0 where either is flat. The template is centred and
// normalised once; each placement's mean and spread come from running sums
// taken relative to the signal's first sample, so a large DC offset doesn't
// cost precision.
class NccTemplate {
public:
    NccTemplate() = default;
    NccTemplate(const float* t, int64_t m);
    int64_t size() const { return static_cast<int64_t>(t_.size()); }
    // A template with no variance matches nothing (every r is 0).
    bool flat() const { return flat_; }
    // r at offsets 0, stride, 2·stride, … (n_offsets of them) of x, which must
    // hold (n_offsets − 1)·stride + size() samples.
    void scan(const float* x, int64_t n_offsets, int64_t stride, float* out) const;
    // r at one placement: x[0 .. size()).
    double at(const float* x) const;

    // Whether scan() takes the dot products by FFT (a long template over
    // many offsets) rather than one by one; the result is the same to
    // rounding.
    static bool usesFft(int64_t m, int64_t n_offsets, int64_t stride);

private:
    void fftDots(const float* x, int64_t n_offsets, int64_t stride, double* dots) const;

    std::vector<double> t_;   // centred, unit L2 norm
    bool flat_ = true;
};
