#include <gtest/gtest.h>
#include "spectral_leakage.h"
#include "trs_test.h"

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
    trs_test::TraceSet s(6, 64, 1);   // 6 traces × 64 samples, the group in data byte 0
    for (int t = 0; t < s.n; t++) {
        s.data(t)[0] = static_cast<uint8_t>(t % 2);
        for (int i = 0; i < s.ns; i++) s.at(t, i) = static_cast<float>((t * 7 + i * 3) % 11);
    }
    TrsFile& f = s.open();
    SpectralLeakageOut out;
    ASSERT_TRUE(computeSpectralLeakageCore(&f, {}, 2, 100, 0, s.ns, GroupBy(0), 16, 8, 1,
                                           {}, 0, 0, 0, trs_test::noProgress, out)) << out.err.toStdString();
    EXPECT_EQ(out.n_group[0] + out.n_group[1], 4);
    EXPECT_EQ(out.n_bins, 9);
    EXPECT_EQ(out.n_windows, 7);

    SpectralLeakageOut none;
    EXPECT_FALSE(computeSpectralLeakageCore(&f, {}, 6, 10, 0, s.ns, GroupBy(0), 16, 8, 1,
                                            {}, 0, 0, 0, trs_test::noProgress, none));
}
