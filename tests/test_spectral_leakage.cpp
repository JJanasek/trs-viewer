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
