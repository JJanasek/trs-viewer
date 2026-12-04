#include <gtest/gtest.h>
#include "spectral_leakage.h"

// The run warns when the STFT window is under 4 σ of the residual shifts,
// and suggests 8 σ.
TEST(SpectralLeakageJitter, WarnsBelowFourSigma) {
    SpectralLeakageOut out;
    EXPECT_TRUE(jitterWarning(out, 16).isEmpty());   // no shifts applied

    out.shift_stddev = 10.0;
    out.shift_span   = 40;
    EXPECT_TRUE(jitterWarning(out, 40).isEmpty());   // exactly 4 σ
    const QString w = jitterWarning(out, 39);
    ASSERT_FALSE(w.isEmpty());
    EXPECT_TRUE(w.contains("σ = 10.0")) << w.toStdString();
    EXPECT_TRUE(w.contains("full span 40")) << w.toStdString();
    EXPECT_TRUE(w.contains("at least 80 samples")) << w.toStdString();
}

// A Count running past the end of the file reads the traces that are there.
TEST(SpectralLeakageRun, CountPastTheEndUsesTheTracesThatExist) {
    const int n = 6, ns = 64;
    std::vector<float> x(static_cast<size_t>(n) * ns);
    std::vector<uint8_t> data(static_cast<size_t>(n));
    for (int t = 0; t < n; t++) {
        data[static_cast<size_t>(t)] = static_cast<uint8_t>(t % 2);
        for (int s = 0; s < ns; s++) x[static_cast<size_t>(t) * ns + s] = static_cast<float>((t * 7 + s * 3) % 11);
    }
    TrsFile f;
    f.openFromArray(x.data(), n, ns, "synthetic", data.data(), 1);
    SpectralLeakageOut out;
    ASSERT_TRUE(computeSpectralLeakageCore(&f, {}, 2, 100, 0, ns, GroupBy(0), 16, 8, 1,
                                           {}, 0, 0, 0, {}, out)) << out.err.toStdString();
    EXPECT_EQ(out.n_group[0] + out.n_group[1], 4);
    EXPECT_EQ(out.n_bins, 9);
    EXPECT_EQ(out.n_windows, 7);

    SpectralLeakageOut none;
    EXPECT_FALSE(computeSpectralLeakageCore(&f, {}, 6, 10, 0, ns, GroupBy(0), 16, 8, 1,
                                            {}, 0, 0, 0, {}, none));
}
