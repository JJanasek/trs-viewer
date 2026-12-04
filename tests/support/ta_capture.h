#pragma once
// A capture on disk as a scope script leaves it: traces.npy (int16, n × ns)
// and labels.npz, for the template-attack tests.

#include "npy.h"
#include "npz.h"

#include <QDir>
#include <QString>

#include <gtest/gtest.h>

#include <string>
#include <utility>
#include <vector>

namespace trs_test {

using NpzEntries = std::vector<std::pair<std::string, std::vector<uint8_t>>>;

inline void writeCaptureFiles(const QString& cap, int n, int ns, const std::vector<int16_t>& x,
                              const NpzEntries& labels) {
    QDir().mkpath(cap);
    QString err;
    EXPECT_TRUE(saveNpy(cap + "/traces.npy", "<i2", {n, ns}, x.data(), x.size() * 2, err)) << err.toStdString();
    EXPECT_TRUE(saveNpz(cap + "/labels.npz", labels, err)) << err.toStdString();
}

}  // namespace trs_test
