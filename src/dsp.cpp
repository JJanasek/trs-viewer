#include "dsp.h"

#include <algorithm>
#include <cmath>

const char* windowName(WindowKind k) {
    switch (k) {
    case WindowKind::Hann:     return "Hann";
    case WindowKind::Hamming:  return "Hamming";
    case WindowKind::Blackman: return "Blackman";
    default:                   return "Rectangular";
    }
}

std::vector<float> windowCoeffs(WindowKind kind, int64_t n) {
    std::vector<float> w(static_cast<size_t>(std::max<int64_t>(0, n)), 1.0f);
    if (kind == WindowKind::Rectangular || n <= 1) return w;
    const double n1 = static_cast<double>(n - 1);
    for (int64_t i = 0; i < n; ++i) {
        const double phi = 2.0 * M_PI * static_cast<double>(i) / n1;
        double v = 1.0;
        switch (kind) {
        case WindowKind::Hann:     v = 0.5 * (1.0 - std::cos(phi)); break;
        case WindowKind::Hamming:  v = 0.54 - 0.46 * std::cos(phi); break;
        case WindowKind::Blackman: v = 0.42 - 0.5 * std::cos(phi) + 0.08 * std::cos(2.0 * phi); break;
        default: break;
        }
        w[static_cast<size_t>(i)] = static_cast<float>(v);
    }
    return w;
}

void Fft::plan(int64_t n) {
    if (n == n_) return;
    fft_ = Eigen::FFT<float>();
    n_ = n;
}

void Fft::forwardReal(const std::vector<float>& in, std::vector<std::complex<float>>& half) {
    plan(static_cast<int64_t>(in.size()));
    fft_.SetFlag(Eigen::FFT<float>::HalfSpectrum);
    fft_.fwd(half, in);
}

void Fft::inverseReal(const std::vector<std::complex<float>>& half, int64_t n, std::vector<float>& out) {
    plan(n);
    fft_.SetFlag(Eigen::FFT<float>::HalfSpectrum);
    out.assign(static_cast<size_t>(n), 0.0f);
    fft_.inv(out, half, static_cast<Eigen::Index>(n));
}

void Fft::forward(const std::vector<std::complex<float>>& in, std::vector<std::complex<float>>& out) {
    plan(static_cast<int64_t>(in.size()));
    fft_.ClearFlag(Eigen::FFT<float>::HalfSpectrum);
    fft_.fwd(out, in);
}

void Fft::inverse(const std::vector<std::complex<float>>& in, std::vector<std::complex<float>>& out) {
    plan(static_cast<int64_t>(in.size()));
    fft_.ClearFlag(Eigen::FFT<float>::HalfSpectrum);
    fft_.inv(out, in, static_cast<Eigen::Index>(in.size()));
}

void oneSidedAmplitude(const std::complex<float>* half, int64_t n, float* out) {
    const int64_t bins = n / 2 + 1;
    const float norm = 1.0f / static_cast<float>(std::max<int64_t>(1, n));
    for (int64_t k = 0; k < bins; ++k) {
        float mag = std::abs(half[k]) * norm;
        const bool nyquist = (n % 2 == 0) && k == n / 2;
        if (k > 0 && !nyquist) mag *= 2.0f;
        out[k] = mag;
    }
}

double binOfNormalized(double f, int64_t n) { return f * static_cast<double>(n) / 2.0; }
double normalizedOfBin(double k, int64_t n) { return n > 0 ? 2.0 * k / static_cast<double>(n) : 0.0; }

NccTemplate::NccTemplate(const float* t, int64_t m) : t_(static_cast<size_t>(std::max<int64_t>(0, m))) {
    if (m < 2) return;
    double mean = 0;
    for (int64_t i = 0; i < m; i++) mean += t[i];
    mean /= static_cast<double>(m);
    double ss = 0;
    for (int64_t i = 0; i < m; i++) {
        const double v = t[i] - mean;
        t_[static_cast<size_t>(i)] = v;
        ss += v * v;
    }
    // flat: no spread beyond rounding of the values themselves (relative to
    // their size, so a template of small values still counts)
    flat_ = !(ss > 0.0 && ss > 1e-24 * mean * mean * static_cast<double>(m));
    if (flat_) return;
    const double inv = 1.0 / std::sqrt(ss);
    for (double& v : t_) v *= inv;
}

namespace {

// r from the template dot product and the placement's (shifted) sums.
inline double nccOf(double dot, double s, double ss, int64_t m) {
    const double var = ss - s * s / static_cast<double>(m);   // Σ(x − mean)²
    // flat placement: no spread beyond rounding, relative to its own sums
    if (!(var > 0.0 && var > 1e-24 * ss)) return 0.0;
    // t is centred, so Σ t·(x − mean) = Σ t·x = Σ t·(x − shift)
    return std::clamp(dot / std::sqrt(var), -1.0, 1.0);
}

}  // namespace

double NccTemplate::at(const float* x) const {
    const int64_t m = size();
    if (flat_ || m < 2) return 0.0;
    const double shift = x[0];
    double s = 0, ss = 0, dot = 0;
    for (int64_t i = 0; i < m; i++) {
        const double v = x[i] - shift;
        s += v;
        ss += v * v;
        dot += t_[static_cast<size_t>(i)] * v;
    }
    return nccOf(dot, s, ss, m);
}

void NccTemplate::scan(const float* x, int64_t n_offsets, int64_t stride, float* out) const {
    const int64_t m = size();
    if (n_offsets <= 0) return;
    if (flat_ || m < 2) { std::fill(out, out + n_offsets, 0.0f); return; }
    stride = std::max<int64_t>(1, stride);
    double shift = x[0];
    // Running sums of the placement, updated by `stride` samples per step and
    // summed afresh every kExact placements so rounding can't build up.
    constexpr int64_t kExact = 1024;
    double s = 0, ss = 0;
    for (int64_t o = 0; o < n_offsets; o++) {
        const float* w = x + o * stride;
        if (o % kExact == 0) {
            shift = w[0];
            s = ss = 0;
            for (int64_t i = 0; i < m; i++) {
                const double v = w[i] - shift;
                s += v;
                ss += v * v;
            }
        }
        double dot = 0;
        for (int64_t i = 0; i < m; i++) dot += t_[static_cast<size_t>(i)] * (w[i] - shift);
        // The sums are about the block's origin. A placement far from it
        // relative to its own spread has lost its variance to rounding: score
        // it about its own first sample instead.
        const double var = ss - s * s / static_cast<double>(m);
        out[o] = static_cast<float>(var > 1e-8 * ss ? nccOf(dot, s, ss, m) : at(w));
        if (o + 1 < n_offsets && (o + 1) % kExact != 0) {
            for (int64_t q = 0; q < stride; q++) {
                const double a = w[q] - shift, b = w[m + q] - shift;
                s += b - a;
                ss += b * b - a * a;
            }
        }
    }
}
