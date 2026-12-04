// The shared signal-processing pieces (dsp.h) and that the analyses using
// them agree with each other.
#include <gtest/gtest.h>

#include "align.h"
#include "dsp.h"
#include "processing.h"
#include "trs_file.h"
#include "xcorr.h"

#include <cmath>
#include <random>

namespace {

// Pearson r of a and b, directly, in long double.
double pearson(const float* a, const float* b, int64_t m) {
    long double ma = 0, mb = 0;
    for (int64_t i = 0; i < m; i++) { ma += a[i]; mb += b[i]; }
    ma /= m;
    mb /= m;
    long double sab = 0, saa = 0, sbb = 0;
    for (int64_t i = 0; i < m; i++) {
        sab += (a[i] - ma) * (b[i] - mb);
        saa += (a[i] - ma) * (a[i] - ma);
        sbb += (b[i] - mb) * (b[i] - mb);
    }
    return saa > 0 && sbb > 0 ? static_cast<double>(sab / std::sqrt(saa * sbb)) : 0.0;
}

}  // namespace

TEST(Dsp, NccMatchesPearsonAtEveryOffsetAndStride) {
    std::mt19937 rng(3);
    std::normal_distribution<float> g(0, 1);
    const int64_t m = 37, n = 5000;
    std::vector<float> t(m), x(n);
    for (auto& v : t) v = g(rng);
    // a large DC offset and a slow drift: what traces look like
    for (int64_t i = 0; i < n; i++) x[i] = 30000.0f + 0.01f * i + g(rng);
    for (int64_t i = 0; i < m; i++) x[1234 + i] += 3 * t[i];
    const NccTemplate tm(t.data(), m);
    ASSERT_FALSE(tm.flat());
    for (int64_t stride : {1, 3}) {
        const int64_t n_off = (n - m) / stride + 1;
        std::vector<float> r(n_off);
        tm.scan(x.data(), n_off, stride, r.data());
        for (int64_t o = 0; o < n_off; o++)
            ASSERT_NEAR(r[o], pearson(t.data(), x.data() + o * stride, m), 2e-4) << stride << " " << o;
        if (stride == 1) {
            EXPECT_EQ(std::max_element(r.begin(), r.end()) - r.begin(), 1234);
            EXPECT_NEAR(tm.at(x.data() + 1234), r[1234], 1e-6);
        }
    }
    // flat template or flat placement: 0
    std::vector<float> flat(m, 5.0f), r(3);
    EXPECT_TRUE(NccTemplate(flat.data(), m).flat());
    tm.scan(flat.data(), 1, 1, r.data());
    EXPECT_EQ(r[0], 0.0f);
}

TEST(Dsp, OneSidedAmplitudeOfOddAndEvenLengths) {
    for (int64_t n : {64, 63}) {
        // amplitude 2 at bin 5, 0.5 at DC
        std::vector<float> x(n);
        for (int64_t i = 0; i < n; i++) x[i] = 0.5f + 2.0f * std::cos(2 * M_PI * 5 * i / n);
        Fft fft;
        std::vector<std::complex<float>> half;
        fft.forwardReal(x, half);
        ASSERT_EQ(static_cast<int64_t>(half.size()), n / 2 + 1);
        std::vector<float> a(n / 2 + 1);
        oneSidedAmplitude(half.data(), n, a.data());
        EXPECT_NEAR(a[0], 0.5, 1e-4);
        EXPECT_NEAR(a[5], 2.0, 1e-4);
        // the last bin of an odd length is a real frequency: doubled like the rest
        std::vector<float> y(n);
        const int64_t k = n / 2;
        for (int64_t i = 0; i < n; i++) y[i] = std::cos(2 * M_PI * k * i / n);
        fft.forwardReal(y, half);
        oneSidedAmplitude(half.data(), n, a.data());
        EXPECT_NEAR(a[k], 1.0, 1e-3) << n;
        // and the FFT Magnitude stage shows the same
        FFTMagnitudeTransform stage(FFTMagnitudeTransform::Window::Rectangular);
        std::vector<float> buf = y;
        ASSERT_EQ(stage.apply(buf.data(), n, 0), n / 2 + 1);
        EXPECT_NEAR(buf[k], a[k], 1e-6);
    }
    EXPECT_DOUBLE_EQ(normalizedOfBin(binOfNormalized(0.3, 63), 63), 0.3);
    EXPECT_DOUBLE_EQ(binOfNormalized(1.0, 64), 32.0);
}

// Excising a band leaves the rest of the spectrum alone: the Nyquist
// component keeps its sign.
TEST(Dsp, ExciseKeepsANegativeNyquistComponent) {
    const int64_t n = 256;
    std::vector<float> x(n);
    std::mt19937 rng(1);
    std::normal_distribution<float> g(0, 0.01f);
    for (int64_t i = 0; i < n; i++)
        x[i] = -1.0f * ((i % 2) ? -1.0f : 1.0f)                    // Nyquist, negative
             + 3.0f * std::cos(2 * M_PI * 40 * i / n) + g(rng);    // a line at bin 40
    SpectralExciseTransform ex({SpectralBand{normalizedOfBin(40, n), normalizedOfBin(2, n)}});
    std::vector<float> y = x;
    ASSERT_EQ(ex.apply(y.data(), n, 0), n);
    // what is left is the Nyquist component (the line went to the floor)
    double nyq = 0;
    for (int64_t i = 0; i < n; i++) nyq += y[i] * ((i % 2) ? -1.0 : 1.0);
    EXPECT_NEAR(nyq / n, -1.0, 0.05);
}

// Align Traces and Cross-Correlation's template match score the same
// placement the same.
TEST(Dsp, AlignmentAndTemplateMatchAgree) {
    const int32_t nt = 6, ns = 400;
    std::mt19937 rng(9);
    std::normal_distribution<float> g(0, 1);
    std::vector<float> pulse(40);
    for (auto& v : pulse) v = 5 * g(rng);
    std::vector<float> x(static_cast<size_t>(nt) * ns);
    const int lag[nt] = {0, 3, -4, 7, -2, 5};
    for (int t = 0; t < nt; t++)
        for (int s = 0; s < ns; s++) {
            float v = 1000.0f + g(rng);
            const int p = s - (150 + lag[t]);
            if (p >= 0 && p < 40) v += pulse[static_cast<size_t>(p)];
            x[static_cast<size_t>(t) * ns + s] = v;
        }
    TrsFile f;
    ASSERT_TRUE(f.openFromArray(x.data(), nt, ns, "dsp"));
    AlignResult ar;
    std::string err;
    ASSERT_TRUE(alignByXCorr(&f, {}, 0, nt, 0, 1, 150, 40, 10, -2.0f, ar, nullptr, err)) << err;
    XCorrResult tm;
    ASSERT_TRUE(computeTemplateMatch(&f, 0, 150, 40, 0, nt, 140, 60, 1, {}, {}, tm, nullptr, err)) << err;
    for (int t = 1; t < nt; t++) {
        EXPECT_EQ(ar.shifts[static_cast<size_t>(t)], lag[t]) << t;
        // template match: lag 0 starts at sample 140, so this trace's match is column 10 + lag
        const float r = tm.matrix[static_cast<size_t>(t) * tm.cols + 10 + lag[t]];
        EXPECT_FLOAT_EQ(ar.scores[static_cast<size_t>(t)], r) << t;
    }
}

// Each placement is scored from its own samples: a distant first sample of
// the input doesn't wipe out a match (review of PR #4).
TEST(NccTemplate, AFarAwayFirstSampleDoesntHideAMatch) {
    const float t[4] = {0, 1, 0, -1};
    NccTemplate tmpl(t, 4);
    const float x[5] = {std::ldexp(1.0f, 60), 0, 1, 0, -1};
    float out[2];
    tmpl.scan(x, 2, 1, out);
    EXPECT_NEAR(out[1], 1.0f, 1e-5f);
    EXPECT_NEAR(tmpl.at(x + 1), 1.0, 1e-9);
}

// Small values are not flat; a constant placement still scores 0.
TEST(NccTemplate, SmallAmplitudesMatchAndConstantPlacementsDont) {
    const float t[4] = {0, 1e-13f, 0, -1e-13f};
    NccTemplate tmpl(t, 4);
    EXPECT_FALSE(tmpl.flat());
    const float x[8] = {0, 2e-13f, 0, -2e-13f, 5, 5, 5, 5};
    float out[5];
    tmpl.scan(x, 5, 1, out);
    EXPECT_NEAR(out[0], 1.0f, 1e-5f);
    EXPECT_EQ(out[4], 0.0f);
    const float c[4] = {3, 3, 3, 3};
    EXPECT_TRUE(NccTemplate(c, 4).flat());
}

TEST(NccTemplate, ALongTemplateScoresTheSameByFft) {
    // A long template over many offsets takes the FFT path: every r must be
    // what the placement scores on its own, with a DC offset and a stride.
    std::mt19937 rng(11);
    std::normal_distribution<float> g;
    const int64_t m = 1200, n = 40000;
    std::vector<float> x(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; i++)
        x[static_cast<size_t>(i)] = 1000.0f + 5.0f * std::sin(0.01f * static_cast<float>(i)) + g(rng);
    const NccTemplate t(x.data() + 12345, m);
    for (int64_t stride : {1, 3}) {
        const int64_t offs = (n - m) / stride + 1;
        ASSERT_TRUE(NccTemplate::usesFft(m, offs, stride)) << stride;
        std::vector<float> r(static_cast<size_t>(offs));
        t.scan(x.data(), offs, stride, r.data());
        double worst = 0;
        for (int64_t o = 0; o < offs; o++)
            worst = std::max(worst, std::fabs(r[static_cast<size_t>(o)] - t.at(x.data() + o * stride)));
        EXPECT_LT(worst, 1e-5) << "stride " << stride;
        if (stride == 1) EXPECT_NEAR(r[12345], 1.0f, 1e-6);
    }
    EXPECT_FALSE(NccTemplate::usesFft(32, 100000, 1)) << "a short template stays direct";
}
