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

int64_t nextPow2(int64_t n) {
    int64_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

namespace {

// The FFT length of fftDots() for a template of m samples, and how many
// offsets one FFT covers.
void fftBlock(int64_t m, int64_t n_offsets, int64_t stride, int64_t& N, int64_t& per_block) {
    N = nextPow2(std::max<int64_t>(2 * m, 8192));
    const int64_t span = (n_offsets - 1) * stride + m;   // samples all offsets need
    if (span < N) N = nextPow2(span);
    per_block = (N - m) / stride + 1;
}

}  // namespace

bool NccTemplate::usesFft(int64_t m, int64_t n_offsets, int64_t stride) {
    if (m < 64 || n_offsets < 2) return false;
    stride = std::max<int64_t>(1, stride);
    int64_t N = 0, per_block = 0;
    fftBlock(m, n_offsets, stride, N, per_block);
    // Direct: m multiply-adds per offset. FFT: three transforms of N points
    // (~5 N log2 N each) per block of offsets.
    const double direct = static_cast<double>(std::min(per_block, n_offsets)) * static_cast<double>(m);
    const double fft = 15.0 * static_cast<double>(N) * std::log2(static_cast<double>(N));
    return direct > fft;
}

// Σ t·x over each placement, by blocks of offsets: the cross-correlation of
// the signal with the template as one FFT product per block. The template is
// centred, so subtracting the block's first sample from the signal (for
// precision) doesn't change a dot product.
void NccTemplate::fftDots(const float* x, int64_t n_offsets, int64_t stride, double* dots) const {
    const int64_t m = size();
    int64_t N = 0, per_block = 0;
    fftBlock(m, n_offsets, stride, N, per_block);
    Eigen::FFT<double> fft;
    std::vector<double> tp(static_cast<size_t>(N), 0.0), y(static_cast<size_t>(N)), c(static_cast<size_t>(N));
    std::copy(t_.begin(), t_.end(), tp.begin());
    std::vector<std::complex<double>> T, Y;
    fft.fwd(T, tp);
    for (int64_t o0 = 0; o0 < n_offsets; o0 += per_block) {
        const int64_t b = std::min(per_block, n_offsets - o0);
        const float* w = x + o0 * stride;
        const int64_t len = (b - 1) * stride + m;
        const double shift = w[0];
        for (int64_t i = 0; i < len; i++) y[static_cast<size_t>(i)] = w[i] - shift;
        std::fill(y.begin() + len, y.end(), 0.0);
        fft.fwd(Y, y);
        // y ⋆ t: c[j] = Σ_i y[j + i]·t[i], exact (no wrap-around) for j <= N - m.
        for (size_t k = 0; k < Y.size(); k++) Y[k] *= std::conj(T[k]);
        fft.inv(c, Y);
        for (int64_t k = 0; k < b; k++) dots[o0 + k] = c[static_cast<size_t>(k * stride)];
    }
}

void NccTemplate::scan(const float* x, int64_t n_offsets, int64_t stride, float* out) const {
    const int64_t m = size();
    if (n_offsets <= 0) return;
    if (flat_ || m < 2) { std::fill(out, out + n_offsets, 0.0f); return; }
    stride = std::max<int64_t>(1, stride);
    // A long template: the dot products by FFT, the sums below as always.
    std::vector<double> dots;
    if (usesFft(m, n_offsets, stride)) {
        dots.resize(static_cast<size_t>(n_offsets));
        fftDots(x, n_offsets, stride, dots.data());
    }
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
        if (!dots.empty()) dot = dots[static_cast<size_t>(o)];
        else for (int64_t i = 0; i < m; i++) dot += t_[static_cast<size_t>(i)] * (w[i] - shift);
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
