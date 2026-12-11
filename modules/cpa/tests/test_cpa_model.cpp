#include <gtest/gtest.h>
#include "cpa.h"
#include "cpa_model.h"
#include "leakage_model.h"

#include <QString>

#include <cmath>
#include <random>
#include <vector>

// The CPA dialog's built-in models (modules/cpa/cpa_model.h): the rows a
// spec gives, their names, the leakages, the Python the editor gets, and a
// key recovered through computeCpa().

using cpa::ModelSpec;

namespace {

int hw(unsigned v) { return __builtin_popcount(v & 0xFFu); }

std::vector<std::string> names(const ModelSpec& s, const std::vector<cpa::Row>& rows) {
    std::vector<std::string> out;
    for (const auto& r : rows) out.push_back(cpa::rowName(s, r));
    return out;
}

// n traces of data_len random data bytes.
std::vector<uint8_t> randomData(int n, int data_len, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> d(static_cast<size_t>(n) * static_cast<size_t>(data_len));
    for (auto& b : d) b = static_cast<uint8_t>(rng() & 0xFF);
    return d;
}

}  // namespace

TEST(CpaModel, ParsesTheBitsBox) {
    int lo = -1, hi = -1;
    std::string err;
    ASSERT_TRUE(cpa::parseBits("", lo, hi, err));
    EXPECT_EQ(lo, 0);
    EXPECT_EQ(hi, 8);
    ASSERT_TRUE(cpa::parseBits("all", lo, hi, err));
    EXPECT_EQ(hi, 8);
    ASSERT_TRUE(cpa::parseBits("5", lo, hi, err));
    EXPECT_EQ(lo, 5);
    EXPECT_EQ(hi, 6);
    ASSERT_TRUE(cpa::parseBits(" 0:4 ", lo, hi, err));
    EXPECT_EQ(lo, 0);
    EXPECT_EQ(hi, 4);
    for (const char* bad : {"8", "4:4", "5:3", "0:9", "x", "-1", "1:"})
        EXPECT_FALSE(cpa::parseBits(bad, lo, hi, err)) << bad;
}

TEST(CpaModel, RowsAndNamesOfALabel) {
    // A 32-byte label at data byte 8: its bits 2..3 of bytes 3..4.
    ModelSpec s;
    s.name = "lam";
    s.is_label = true;
    s.offset = 8;
    s.length = 32;
    s.byte_lo = 3;
    s.byte_hi = 5;
    s.unit = ModelSpec::Unit::Bits;
    s.bit_lo = 2;
    s.bit_hi = 4;
    std::vector<cpa::Row> rows;
    std::string err;
    ASSERT_TRUE(cpa::buildRows(s, 40, rows, err)) << err;
    // The label's own bit numbers, as POI and trs-cli name them (8 × byte + bit).
    EXPECT_EQ(names(s, rows), (std::vector<std::string>{"lam.b26", "lam.b27", "lam.b34", "lam.b35"}));
    EXPECT_EQ(rows[0].byte, 11);   // absolute data byte
    EXPECT_EQ(rows[0].bit, 2);

    s.unit = ModelSpec::Unit::Hw;
    ASSERT_TRUE(cpa::buildRows(s, 40, rows, err));
    EXPECT_EQ(names(s, rows), (std::vector<std::string>{"HW lam[3]", "HW lam[4]"}));

    s.unit = ModelSpec::Unit::HwAll;
    ASSERT_TRUE(cpa::buildRows(s, 40, rows, err));
    EXPECT_EQ(names(s, rows), (std::vector<std::string>{"HW lam[3:5] bits 2:4"}));
}

TEST(CpaModel, RowsOfRawDataAndKeyGuesses) {
    ModelSpec s;   // "data": byte numbers are the data's own
    s.offset = 16;
    s.length = 4;
    s.byte_lo = 1;
    s.byte_hi = 3;
    s.guess = ModelSpec::Guess::AesSbox;
    std::vector<cpa::Row> rows;
    std::string err;
    ASSERT_TRUE(cpa::buildRows(s, 20, rows, err)) << err;
    ASSERT_EQ(rows.size(), 512u);   // 2 bytes × 256 keys, a byte's keys together
    EXPECT_EQ(cpa::rowName(s, rows[0]), "S(data[17]⊕k) k=0x00");
    EXPECT_EQ(cpa::rowName(s, rows[256 + 0x2B]), "S(data[18]⊕k) k=0x2B");

    s.unit = ModelSpec::Unit::Bits;
    s.bit_lo = 7;
    s.bit_hi = 8;
    s.guess = ModelSpec::Guess::Xor;
    ASSERT_TRUE(cpa::buildRows(s, 20, rows, err));
    ASSERT_EQ(rows.size(), 512u);
    EXPECT_EQ(cpa::rowName(s, rows[1]), "data[17]⊕k.b7 k=0x01");
}

TEST(CpaModel, RefusesWhatDoesNotFit) {
    ModelSpec s;
    std::vector<cpa::Row> rows;
    std::string err;
    s.offset = 10;
    s.length = 8;
    EXPECT_FALSE(cpa::buildRows(s, 17, rows, err));   // past the data
    s.offset = 0;
    s.byte_lo = 0;
    s.byte_hi = 9;
    EXPECT_FALSE(cpa::buildRows(s, 17, rows, err));   // past the selection
    s.byte_hi = 2;
    s.unit = ModelSpec::Unit::HwAll;
    s.guess = ModelSpec::Guess::Xor;
    EXPECT_FALSE(cpa::buildRows(s, 17, rows, err));   // a key guess is per byte
    s.guess = ModelSpec::Guess::None;
    EXPECT_TRUE(cpa::buildRows(s, 17, rows, err));
}

TEST(CpaModel, LeakagesAreTheDataOrTheGuessedIntermediate) {
    const int n = 50, dl = 6;
    const auto data = randomData(n, dl, 1);
    std::vector<cpa::Row> rows;
    std::string err;
    std::vector<float> out(n);
    auto d = [&](int t, int b) { return static_cast<unsigned>(data[static_cast<size_t>(t * dl + b)]); };

    ModelSpec s;
    s.offset = 2;
    s.length = 4;
    s.byte_lo = 1;
    s.byte_hi = 2;            // data byte 3
    ASSERT_TRUE(cpa::buildRows(s, dl, rows, err));
    cpa::leakage(s, rows, 0, data.data(), dl, n, out.data());
    for (int t = 0; t < n; t++) EXPECT_EQ(out[t], static_cast<float>(d(t, 3)));

    s.unit = ModelSpec::Unit::Hw;
    s.guess = ModelSpec::Guess::AesSbox;
    ASSERT_TRUE(cpa::buildRows(s, dl, rows, err));
    cpa::leakage(s, rows, 0x3C, data.data(), dl, n, out.data());
    for (int t = 0; t < n; t++) EXPECT_EQ(out[t], static_cast<float>(hw(cpa::kAesSbox[d(t, 3) ^ 0x3C])));

    s.unit = ModelSpec::Unit::Bits;
    s.bit_lo = 4;
    s.bit_hi = 6;
    s.guess = ModelSpec::Guess::Xor;
    ASSERT_TRUE(cpa::buildRows(s, dl, rows, err));
    cpa::leakage(s, rows, 256 + 0x81, data.data(), dl, n, out.data());   // bit 5, k = 0x81
    for (int t = 0; t < n; t++) EXPECT_EQ(out[t], static_cast<float>(((d(t, 3) ^ 0x81) >> 5) & 1));

    s.unit = ModelSpec::Unit::HwAll;
    s.guess = ModelSpec::Guess::None;
    s.byte_lo = 0;
    s.byte_hi = 3;            // data bytes 2..4, bits 4..5
    ASSERT_TRUE(cpa::buildRows(s, dl, rows, err));
    cpa::leakage(s, rows, 0, data.data(), dl, n, out.data());
    for (int t = 0; t < n; t++)
        EXPECT_EQ(out[t], static_cast<float>(hw(d(t, 2) & 0x30) + hw(d(t, 3) & 0x30) + hw(d(t, 4) & 0x30)));
}

// The editor starts from the same model as Python: every row gives what the
// native model gives.
TEST(CpaModel, PythonGivesTheSameLeakages) {
    std::string err;
    if (!LeakageModel::isInitialized() && !LeakageModel::globalInit(err))
        GTEST_SKIP() << "no Python: " << err;
    const int n = 40, dl = 12;
    const auto data = randomData(n, dl, 2);
    struct Case { ModelSpec::Unit unit; ModelSpec::Guess guess; int b0, b1, bit0, bit1; };
    const Case cases[] = {
        {ModelSpec::Unit::Value, ModelSpec::Guess::None, 0, 3, 0, 8},
        {ModelSpec::Unit::Hw, ModelSpec::Guess::None, 1, 4, 0, 8},
        {ModelSpec::Unit::Bits, ModelSpec::Guess::None, 0, 2, 3, 6},
        {ModelSpec::Unit::HwAll, ModelSpec::Guess::None, 0, 4, 0, 4},
        {ModelSpec::Unit::Hw, ModelSpec::Guess::AesSbox, 2, 3, 0, 8},
        {ModelSpec::Unit::Bits, ModelSpec::Guess::Xor, 0, 1, 6, 8},
    };
    for (const Case& c : cases) {
        ModelSpec s;
        s.offset = 4;
        s.length = 6;
        s.unit = c.unit;
        s.guess = c.guess;
        s.byte_lo = c.b0;
        s.byte_hi = c.b1;
        s.bit_lo = c.bit0;
        s.bit_hi = c.bit1;
        std::vector<cpa::Row> rows;
        ASSERT_TRUE(cpa::buildRows(s, dl, rows, err)) << err;
        const std::string code = cpa::toPython(s, rows);
        LeakageModel py;
        ASSERT_TRUE(py.compile(QString::fromStdString(code), err)) << err << "\n" << code;
        std::vector<float> want(n), got;
        // Every row when few; else a spread of them, the last included.
        std::vector<int> hs;
        for (int h = 0; h < static_cast<int>(rows.size()); h += rows.size() > 64 ? 37 : 1) hs.push_back(h);
        hs.push_back(static_cast<int>(rows.size()) - 1);
        for (int h : hs) {
            cpa::leakage(s, rows, h, data.data(), dl, n, want.data());
            ASSERT_TRUE(py.evaluate(data, dl, n, h, got, err)) << err << "\n" << code;
            ASSERT_EQ(got.size(), want.size());
            for (int t = 0; t < n; t++)
                ASSERT_EQ(got[t], want[t]) << "row " << h << " (" << cpa::rowName(s, rows[h]) << "), trace " << t
                                           << "\n" << code;
        }
    }
}

// End to end: traces leaking HW(S-box(data[5] ⊕ key)) at one sample; the
// S-box key guess over that byte ranks the key first.
TEST(CpaModel, RecoversAnAesKeyByteThroughCpa) {
    const int n = 300, ns = 20, dl = 8, leak_at = 11;
    const uint8_t key = 0xA7;
    const auto data = randomData(n, dl, 3);
    std::mt19937 rng(4);
    std::normal_distribution<float> noise(0.0f, 0.5f);
    std::vector<float> samples(static_cast<size_t>(n) * ns);
    for (int t = 0; t < n; t++)
        for (int s = 0; s < ns; s++) {
            float v = noise(rng);
            if (s == leak_at) v += static_cast<float>(hw(cpa::kAesSbox[data[static_cast<size_t>(t * dl + 5)] ^ key]));
            samples[static_cast<size_t>(t) * ns + s] = v;
        }
    TrsFile f;
    ASSERT_TRUE(f.openFromArray(samples.data(), n, ns, "cpa", data.data(), dl));

    ModelSpec s;
    s.offset = 0;
    s.length = dl;
    s.byte_lo = 5;
    s.byte_hi = 6;
    s.unit = ModelSpec::Unit::Hw;
    s.guess = ModelSpec::Guess::AesSbox;
    std::vector<cpa::Row> rows;
    std::string err;
    ASSERT_TRUE(cpa::buildRows(s, dl, rows, err));
    LeakageFn fn = [&](const std::vector<uint8_t>& d, int data_len, int n_tr, int h, std::vector<float>& out,
                       std::string&) {
        out.resize(static_cast<size_t>(n_tr));
        cpa::leakage(s, rows, h, d.data(), data_len, n_tr, out.data());
        return true;
    };
    CpaResult r;
    ASSERT_TRUE(computeCpa(&f, 0, n, 0, 0, static_cast<int32_t>(rows.size()), {}, {}, fn, r, nullptr, err)) << err;
    int best = 0;
    for (int h = 1; h < r.n_hypotheses; h++)
        if (std::fabs(r.peak_r[static_cast<size_t>(h)]) > std::fabs(r.peak_r[static_cast<size_t>(best)])) best = h;
    EXPECT_EQ(best, key);
    EXPECT_EQ(r.peak_sample[static_cast<size_t>(best)], leak_at);
}
