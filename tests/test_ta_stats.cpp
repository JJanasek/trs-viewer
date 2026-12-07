#include <gtest/gtest.h>
#include "support/trs_test.h"
#include "snr.h"
#include "ta/class_stats.h"
#include "ta/config.h"
#include "ta/io.h"
#include "ta/poi.h"
#include "ta/target.h"
#include "ttest.h"
#include "npy.h"

#include <QTemporaryDir>

#include <algorithm>
#include <cmath>
#include <functional>
#include <cstring>
#include <numeric>
#include <random>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// n traces × ns samples; labels: lam (8 bytes) and w (int16 element).
// Bit 13 of lam leaks at sample 7, the HW of lam[2] at sample 11.
struct Synthetic : trs_test::TraceSet {
    static constexpr int kNs = 24, kDl = 10;
    explicit Synthetic(int n_traces, uint32_t seed = 1) : TraceSet(n_traces, kNs, kDl) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> noise(0.0f, 1.0f);
        for (int t = 0; t < n; t++) {
            uint8_t* d = data(t);
            for (int b = 0; b < kDl; b++) d[b] = static_cast<uint8_t>(rng());
            for (int s = 0; s < kNs; s++) at(t, s) = 1000.0f + noise(rng);
            at(t, 7) += 0.8f * ((d[1] >> 5) & 1);
            at(t, 11) += 0.5f * static_cast<float>(__builtin_popcount(d[2]));
        }
        open("synthetic");
        TrsTraceParam lam; lam.offset = 0; lam.length = 8; lam.count = 8; lam.type = TrsParamType::BYTE;
        TrsTraceParam w;   w.offset = 8;   w.length = 2; w.count = 1; w.type = TrsParamType::SHORT;
        file.setParamMap({{"lam", lam}, {"w", w}});
    }
    std::vector<int32_t> all() const {
        std::vector<int32_t> v(static_cast<size_t>(n));
        std::iota(v.begin(), v.end(), 0);
        return v;
    }
};

ta::ClassStats statsOf(const Synthetic& s, const ta::VariableSet& vs, int block) {
    ta::ClassStats st(vs.vars, Synthetic::kNs);
    const size_t V = vs.vars.size();
    for (int b0 = 0; b0 < s.n; b0 += block) {
        const int nb = std::min(block, s.n - b0);
        st.add(s.row(b0), nb, vs.classes.data() + static_cast<size_t>(b0) * V);
    }
    return st;
}

}  // namespace

TEST(TaTarget, SpecsParse) {
    ta::TargetSpec s;
    std::string err;
    ASSERT_TRUE(ta::parseTargetSpec("lam:bits", s, err)) << err;
    EXPECT_EQ(s.kind, ta::Kind::Bits);
    EXPECT_EQ(s.sel_hi, -1);
    ASSERT_TRUE(ta::parseTargetSpec("lam[0:4]:hw32", s, err)) << err;
    EXPECT_EQ(s.sel_lo, 0);
    EXPECT_EQ(s.sel_hi, 4);
    ASSERT_TRUE(ta::parseTargetSpec("lam[3]:low4", s, err)) << err;
    EXPECT_EQ(s.k, 4);
    EXPECT_EQ(s.sel_hi, 4);
    ASSERT_TRUE(ta::parseTargetSpec("inputs[0:256]:value[-3328..3328]", s, err)) << err;
    EXPECT_EQ(s.v_lo, -3328);
    EXPECT_EQ(s.v_hi, 3328);
    ASSERT_TRUE(ta::parseTargetSpec("w:value[-5..5]", s, err)) << err;
    EXPECT_EQ(s.source, "w");
    EXPECT_FALSE(ta::parseTargetSpec("w:value[-32768..32767]", s, err));   // 65536 values
    for (const char* bad : {"lam", "lam:nope", "lam[2:1]:byte", "lam:low9", ":byte", "lam:value[5..1]", "lam[0:4:byte"})
        EXPECT_FALSE(ta::parseTargetSpec(bad, s, err)) << bad;
}

// TARGET@+A:+B: the target's own window, relative to the --window start;
// @A:B from the trace start.
TEST(TaTarget, OwnWindowsParse) {
    ta::TargetSpec s;
    std::string err;
    ASSERT_TRUE(ta::parseTargetSpec("s_prep[16]:bits@+36000:+104000", s, err)) << err;
    EXPECT_EQ(s.source, "s_prep");
    EXPECT_EQ(s.kind, ta::Kind::Bits);
    EXPECT_TRUE(s.window.given);
    EXPECT_TRUE(s.window.relative);
    EXPECT_EQ(s.window.lo, 36000);
    EXPECT_EQ(s.window.hi, 104000);
    EXPECT_EQ(s.text, "s_prep[16]:bits@+36000:+104000");
    ASSERT_TRUE(ta::parseTargetSpec("lam[0:4]:hw32@100:250", s, err)) << err;
    EXPECT_FALSE(s.window.relative);
    EXPECT_EQ(s.sel_hi, 4);
    EXPECT_EQ(s.window.lo, 100);
    ASSERT_TRUE(ta::parseTargetSpec("python:my@dir/cls.py@+0:+10", s, err)) << err;
    EXPECT_EQ(s.script, "my@dir/cls.py");
    EXPECT_TRUE(s.window.given);
    ASSERT_TRUE(ta::parseTargetSpec("lam:bits", s, err)) << err;
    EXPECT_FALSE(s.window.given);
    for (const char* bad : {"lam:bits@", "lam:bits@+5", "lam:bits@+5:10", "lam:bits@10:5", "lam:bits@5:5",
                            "lam:bits@-5:10", "lam:bits@+a:+b"})
        EXPECT_FALSE(ta::parseTargetSpec(bad, s, err)) << bad;
}

TEST(TaTarget, BitNumberingMatchesLittleEndianWords) {
    Synthetic s(4);
    ta::VariableSet vs;
    std::string err;
    ASSERT_TRUE(ta::buildVariables({"lam:bits", "lam[2]:hw", "lam[0:4]:hw32", "lam[1]:low3", "w:value[-32767..32767]"},
                                   s.file, s.all(), vs, err)) << err;
    ASSERT_EQ(vs.vars.size(), 64u + 1 + 1 + 1 + 1);
    EXPECT_EQ(vs.vars[37].name, "lam.b37");
    const size_t V = vs.vars.size();
    for (int t = 0; t < s.n; t++) {
        const uint8_t* d = s.data(t);
        uint32_t w0;
        std::memcpy(&w0, d, 4);
        const uint16_t* c = vs.classes.data() + static_cast<size_t>(t) * V;
        for (int i = 0; i < 32; i++) EXPECT_EQ(c[i], (w0 >> i) & 1u) << "bit " << i;   // numpy lam.view('<u4')
        EXPECT_EQ(c[64], __builtin_popcount(d[2]));
        EXPECT_EQ(c[65], __builtin_popcount(w0));
        EXPECT_EQ(c[66], d[1] & 7);
        int16_t wv;
        std::memcpy(&wv, d + 8, 2);
        EXPECT_EQ(c[67], wv == -32768 ? ta::kUnknownClass : wv + 32767);
    }
    EXPECT_EQ(vs.vars[65].n_classes, 33);
    EXPECT_EQ(vs.vars[65].prior, ta::Prior::Binomial);
    ta::VariableSet bad;
    EXPECT_FALSE(ta::buildVariables({"nope:byte"}, s.file, s.all(), bad, err));
    EXPECT_NE(err.find("labels: lam w"), std::string::npos) << err;
    EXPECT_FALSE(ta::buildVariables({"lam[6:9]:byte"}, s.file, s.all(), bad, err));
    EXPECT_FALSE(ta::buildVariables({"lam[0:3]:hw32"}, s.file, s.all(), bad, err));
}

// bits[i] / bits[i:j]: only those bits of each selected byte, named by the
// label's global bit index.
TEST(TaTarget, SelectedBitsOfAByte) {
    Synthetic s(4);
    ta::VariableSet vs;
    std::string err;
    ASSERT_TRUE(ta::buildVariables({"lam[7]:bits[5]", "lam[1:3]:bits[0:2]"}, s.file, s.all(), vs, err)) << err;
    ASSERT_EQ(vs.vars.size(), 1u + 4u);
    EXPECT_EQ(vs.vars[0].name, "lam.b61");
    EXPECT_EQ(vs.vars[1].name, "lam.b8");
    EXPECT_EQ(vs.vars[2].name, "lam.b9");
    EXPECT_EQ(vs.vars[3].name, "lam.b16");
    EXPECT_EQ(vs.vars[4].name, "lam.b17");
    const size_t V = vs.vars.size();
    for (int t = 0; t < s.n; t++) {
        const uint8_t* d = s.data(t);
        const uint16_t* c = vs.classes.data() + static_cast<size_t>(t) * V;
        EXPECT_EQ(c[0], (d[7] >> 5) & 1);
        EXPECT_EQ(c[1], d[1] & 1);
        EXPECT_EQ(c[2], (d[1] >> 1) & 1);
        EXPECT_EQ(c[3], d[2] & 1);
        EXPECT_EQ(c[4], (d[2] >> 1) & 1);
    }
    ta::TargetSpec sp;
    for (const char* bad : {"lam[7]:bits[8]", "lam[7]:bits[3:3]", "lam[7]:bits[-1]", "lam[7]:bits[0:9]", "lam[7]:bits[a]"})
        EXPECT_FALSE(ta::parseTargetSpec(bad, sp, err)) << bad;
}

// Byte-wise targets read one byte: the last byte of a wider label (w, an
// int16 ending at the end of the data) is still there.
TEST(TaTarget, ByteTargetsOnTheLastByteOfAWideLabel) {
    Synthetic s(4);
    ta::VariableSet vs;
    std::string err;
    ASSERT_TRUE(ta::buildVariables({"w:byte", "w:hw"}, s.file, s.all(), vs, err)) << err;
    const size_t V = vs.vars.size();
    ASSERT_EQ(V, 4u);   // two bytes of w, each as byte and as HW
    for (int t = 0; t < s.n; t++) {
        const uint8_t* d = s.data(t);
        const uint16_t* c = vs.classes.data() + static_cast<size_t>(t) * V;
        EXPECT_EQ(c[0], d[8]);
        EXPECT_EQ(c[1], d[9]);
        EXPECT_EQ(c[2], __builtin_popcount(d[8]));
        EXPECT_EQ(c[3], __builtin_popcount(d[9]));
    }
}

TEST(TaStats, MatchesDirectComputationForAnyBlocksAndThreads) {
    Synthetic s(300);
    ta::VariableSet vs;
    std::string err;
    ASSERT_TRUE(ta::buildVariables({"lam[1]:bits", "lam[2]:hw"}, s.file, s.all(), vs, err)) << err;
    const ta::ClassStats one = statsOf(s, vs, 300);
#ifdef _OPENMP
    const int saved = omp_get_max_threads();
    omp_set_num_threads(1);
#endif
    const ta::ClassStats blocks = statsOf(s, vs, 37);
#ifdef _OPENMP
    omp_set_num_threads(saved);
#endif
    const size_t V = vs.vars.size();
    for (size_t v = 0; v < V; v++)
        for (int32_t c = 0; c < vs.vars[v].n_classes; c++) {
            // naive two-pass mean and variance
            double n = 0, sum = 0;
            for (int t = 0; t < s.n; t++) if (vs.classes[static_cast<size_t>(t) * V + v] == c) { n++; sum += s.at(t, 7); }
            EXPECT_EQ(one.count(v, c), static_cast<int64_t>(n));
            if (n < 2) continue;
            const double mean = sum / n;
            double ss = 0;
            for (int t = 0; t < s.n; t++) if (vs.classes[static_cast<size_t>(t) * V + v] == c) {
                const double d = s.at(t, 7) - mean;
                ss += d * d;
            }
            EXPECT_NEAR(one.mean(v, c, 7), mean, 1e-9);
            EXPECT_NEAR(one.var(v, c, 7), ss / (n - 1), 1e-9);
            for (int64_t smp = 0; smp < Synthetic::kNs; smp++) {
                EXPECT_NEAR(blocks.mean(v, c, smp), one.mean(v, c, smp), 1e-9);
                EXPECT_NEAR(blocks.var(v, c, smp), one.var(v, c, smp), 1e-9);
            }
        }
}

TEST(TaStats, MergingHalvesEqualsAll) {
    Synthetic s(200);
    ta::VariableSet vs;
    std::string err;
    ASSERT_TRUE(ta::buildVariables({"lam[1]:bits", "lam[2]:hw"}, s.file, s.all(), vs, err)) << err;
    const ta::ClassStats all = statsOf(s, vs, 200);
    const size_t V = vs.vars.size();
    ta::ClassStats a(vs.vars, Synthetic::kNs), b(vs.vars, Synthetic::kNs);
    a.add(s.row(0), 80, vs.classes.data());
    b.add(s.row(80), 120, vs.classes.data() + 80 * V);
    ASSERT_TRUE(a.merge(b, err)) << err;
    EXPECT_EQ(a.total(), 200);
    for (size_t v = 0; v < V; v++)
        for (int32_t c = 0; c < vs.vars[v].n_classes; c++)
            for (int64_t smp = 0; smp < Synthetic::kNs; smp++) {
                EXPECT_NEAR(a.mean(v, c, smp), all.mean(v, c, smp), 1e-9);
                EXPECT_NEAR(a.var(v, c, smp), all.var(v, c, smp), 1e-8);
            }
    ta::ClassStats other(std::vector<ta::Variable>(vs.vars.begin(), vs.vars.begin() + 1), Synthetic::kNs);
    EXPECT_FALSE(a.merge(other, err));
}

TEST(TaStats, SaveAndLoad) {
    Synthetic s(100);
    ta::VariableSet vs;
    std::string err;
    ASSERT_TRUE(ta::buildVariables({"lam[2]:hw"}, s.file, s.all(), vs, err)) << err;
    const ta::ClassStats st = statsOf(s, vs, 100);
    QTemporaryDir dir;
    const std::string path = dir.filePath("s.npz").toStdString();
    QJsonObject meta;
    meta["note"] = "x";
    ASSERT_TRUE(ta::saveStats(path, st, meta, err)) << err;
    ta::ClassStats back;
    QJsonObject m;
    ASSERT_TRUE(ta::loadStats(path, back, m, err)) << err;
    EXPECT_EQ(m.value("note").toString(), "x");
    EXPECT_EQ(back.total(), 100);
    for (int32_t c = 0; c < 9; c++) EXPECT_EQ(back.mean(0, c, 11), st.mean(0, c, 11));
}

namespace {
// Replaces one array of a saved .npz, as a truncated copy or another tool might.
void rewriteEntry(const std::string& path, const std::string& name, std::vector<uint8_t> bytes) {
    ta::NpzFile f;
    std::string err;
    ASSERT_TRUE(ta::readNpz(path, f, err)) << err;
    f.entries[name] = std::move(bytes);
    ta::NpzEntries e;
    for (auto& [n, b] : f.entries) e.push_back({n + ".npy", b});
    ASSERT_TRUE(ta::writeNpz(path, e, err)) << err;
}

template <class T>
std::vector<uint8_t> npyOf(const char* dtype, const std::vector<int64_t>& shape, const std::vector<T>& v) {
    return buildNpy(dtype, shape, v.data(), v.size() * sizeof(T));
}
}  // namespace

// Every array fromRaw trusts is checked: sums() indexes them unchecked.
TEST(TaStats, FromRawRefusesInconsistentArrays) {
    Synthetic s(100);
    ta::VariableSet vs;
    std::string err;
    // Bits first (one row each), then a 9-class variable, so row_of is not 0..V-1.
    ASSERT_TRUE(ta::buildVariables({"lam[1]:bits", "lam[2]:hw"}, s.file, s.all(), vs, err)) << err;
    const ta::ClassStats st = statsOf(s, vs, 100);
    ta::ClassStats out;
    ASSERT_TRUE(ta::ClassStats::fromRaw(st.raw(), out, err)) << err;

    auto refuses = [&](const char* what, const std::function<void(ta::ClassStats::Raw&)>& spoil) {
        ta::ClassStats::Raw r = st.raw();
        spoil(r);
        std::string e;
        EXPECT_FALSE(ta::ClassStats::fromRaw(std::move(r), out, e)) << what;
        EXPECT_NE(e.find(std::string("(") + what + ")"), std::string::npos) << e;
        EXPECT_NE(e.find("--stats-out"), std::string::npos) << e;
    };
    refuses("n", [](auto& r) { r.n = -1; });
    refuses("n_classes", [](auto& r) { r.n_classes[0] = 1; });
    refuses("n_classes", [](auto& r) { r.n_classes[0] = -3; });
    refuses("row_of", [](auto& r) { r.row_of.pop_back(); });
    refuses("row_of", [](auto& r) { std::swap(r.row_of[7], r.row_of[8]); });
    refuses("counts", [](auto& r) { r.counts.pop_back(); });
    refuses("counts", [](auto& r) { r.counts[3] = -1; });
    refuses("counts", [](auto& r) { r.counts[3] = r.n + 1; });
    refuses("shift", [](auto& r) { r.shift.pop_back(); });
    refuses("sum", [](auto& r) { r.sum.pop_back(); });
    refuses("sumsq", [](auto& r) { r.sumsq.pop_back(); });
    refuses("row_sum", [](auto& r) { r.row_sum.pop_back(); });
    refuses("row_sumsq", [](auto& r) { r.row_sumsq.resize(r.row_sumsq.size() / 2); });
}

TEST(TaStats, LoadRefusesShortOrReorderedArrays) {
    Synthetic s(100);
    ta::VariableSet vs;
    std::string err;
    ASSERT_TRUE(ta::buildVariables({"lam[1]:bits", "lam[2]:hw"}, s.file, s.all(), vs, err)) << err;
    const ta::ClassStats st = statsOf(s, vs, 100);
    const ta::ClassStats::Raw raw = st.raw();
    const int64_t rows = static_cast<int64_t>(raw.counts.size());
    QTemporaryDir dir;
    const std::string path = dir.filePath("s.npz").toStdString();
    ta::ClassStats back;
    QJsonObject m;

    // A truncated row_sumsq (an interrupted copy).
    ASSERT_TRUE(ta::saveStats(path, st, {}, err)) << err;
    std::vector<double> short_sq(raw.row_sumsq.begin(), raw.row_sumsq.end() - 5);
    rewriteEntry(path, "row_sumsq", npyOf("<f8", {static_cast<int64_t>(short_sq.size())}, short_sq));
    EXPECT_FALSE(ta::loadStats(path, back, m, err));
    EXPECT_NE(err.find("row_sumsq"), std::string::npos) << err;

    // The right number of values, laid out samples × rows.
    ASSERT_TRUE(ta::saveStats(path, st, {}, err)) << err;
    rewriteEntry(path, "row_sum", npyOf("<f8", {raw.ns, rows}, raw.row_sum));
    EXPECT_FALSE(ta::loadStats(path, back, m, err));
    EXPECT_NE(err.find("row_sum shape"), std::string::npos) << err;

    // row_of out of order: variables would read each other's rows.
    ASSERT_TRUE(ta::saveStats(path, st, {}, err)) << err;
    std::vector<int64_t> shuffled = raw.row_of;
    std::reverse(shuffled.begin(), shuffled.end());
    rewriteEntry(path, "row_of", npyOf("<i8", {static_cast<int64_t>(shuffled.size())}, shuffled));
    EXPECT_FALSE(ta::loadStats(path, back, m, err));
    EXPECT_NE(err.find("(row_of)"), std::string::npos) << err;

    // Untouched, it still loads.
    ASSERT_TRUE(ta::saveStats(path, st, {}, err)) << err;
    EXPECT_TRUE(ta::loadStats(path, back, m, err)) << err;
}

TEST(TaPoi, ScoresAgreeWithReferences) {
    Synthetic s(400);
    ta::VariableSet vs;
    std::string err;
    ASSERT_TRUE(ta::buildVariables({"lam[1]:bits", "lam[2]:hw"}, s.file, s.all(), vs, err)) << err;
    const ta::ClassStats st = statsOf(s, vs, 400);
    const size_t V = vs.vars.size();
    const size_t hw = 8;   // lam[2]:hw after the 8 bits
    // SNR against SNRAccumulator
    SNRAccumulator snr(Synthetic::kNs, 9);
    for (int t = 0; t < s.n; t++) snr.addTrace(vs.classes[static_cast<size_t>(t) * V + hw], s.row(t), Synthetic::kNs);
    std::vector<float> ref, got;
    ASSERT_TRUE(snr.compute(ref, err)) << err;
    ASSERT_TRUE(ta::scoreVariable(st, hw, ta::PoiMethod::SNR, 1, vs.vars[hw].class_value, got, err)) << err;
    for (int i = 0; i < Synthetic::kNs; i++) EXPECT_NEAR(got[static_cast<size_t>(i)], ref[static_cast<size_t>(i)], 1e-4 * (1 + ref[static_cast<size_t>(i)]));
    // Welch t of bit 5 (variable 5) against TTestAccumulator
    TTestAccumulator tt(Synthetic::kNs);
    for (int t = 0; t < s.n; t++) tt.addTrace(vs.classes[static_cast<size_t>(t) * V + 5], s.row(t), Synthetic::kNs);
    std::vector<float> tref;
    ASSERT_TRUE(tt.compute(tref, err)) << err;
    ASSERT_TRUE(ta::scoreVariable(st, 5, ta::PoiMethod::T, 1, vs.vars[5].class_value, got, err)) << err;
    for (int i = 0; i < Synthetic::kNs; i++) EXPECT_NEAR(got[static_cast<size_t>(i)], std::fabs(tref[static_cast<size_t>(i)]), 1e-3);
    EXPECT_EQ(std::max_element(got.begin(), got.end()) - got.begin(), 7);
    // SOSD closed form equals the pairwise sum; SOST of a binary variable is t²
    std::vector<float> sosd, sost;
    ASSERT_TRUE(ta::scoreVariable(st, hw, ta::PoiMethod::SOSD, 1, vs.vars[hw].class_value, sosd, err));
    double pair = 0;
    for (int i = 0; i < 9; i++) for (int j = i + 1; j < 9; j++) {
        const double d = st.mean(hw, i, 11) - st.mean(hw, j, 11);
        pair += d * d;
    }
    EXPECT_NEAR(sosd[11], pair, 1e-6 * pair);
    ASSERT_TRUE(ta::scoreVariable(st, 5, ta::PoiMethod::SOST, 1, vs.vars[5].class_value, sost, err));
    EXPECT_NEAR(sost[7], got[7] * got[7], 1e-3 * sost[7]);
    // corr: Pearson of the sample with HW, directly
    std::vector<float> corr;
    ASSERT_TRUE(ta::scoreVariable(st, hw, ta::PoiMethod::Corr, 1, vs.vars[hw].class_value, corr, err));
    double mx = 0, my = 0;
    for (int t = 0; t < s.n; t++) { mx += s.at(t, 11); my += vs.classes[static_cast<size_t>(t) * V + hw]; }
    mx /= s.n; my /= s.n;
    double sxy = 0, sxx = 0, syy = 0;
    for (int t = 0; t < s.n; t++) {
        const double dx = s.at(t, 11) - mx, dy = vs.classes[static_cast<size_t>(t) * V + hw] - my;
        sxy += dx * dy; sxx += dx * dx; syy += dy * dy;
    }
    EXPECT_NEAR(corr[11], std::fabs(sxy / std::sqrt(sxx * syy)), 1e-5);
    // F and the t score's refusal of non-binary variables
    std::vector<float> f;
    ASSERT_TRUE(ta::scoreVariable(st, hw, ta::PoiMethod::F, 1, vs.vars[hw].class_value, f, err));
    EXPECT_EQ(std::max_element(f.begin(), f.end()) - f.begin(), 11);
    EXPECT_FALSE(ta::scoreVariable(st, hw, ta::PoiMethod::T, 1, vs.vars[hw].class_value, got, err));
}

TEST(TaPoi, TopKKeepsItsDistance) {
    const std::vector<float> s{0, 5, 9, 8, 1, 7, 0, 6};
    EXPECT_EQ(ta::topK(s, 3, 1), (std::vector<int32_t>{2, 3, 5}));
    EXPECT_EQ(ta::topK(s, 3, 2), (std::vector<int32_t>{2, 5, 7}));
    EXPECT_EQ(ta::topK(s, 10, 3), (std::vector<int32_t>{2, 5}));
}

TEST(TaConfig, KeysAndSizes) {
    ta::PoiStep p;
    std::string err;
    EXPECT_EQ(ta::applyPoiKey(p, "min_dist", "5", err), ta::KeyResult::Used);
    EXPECT_EQ(p.min_dist, 5);
    EXPECT_EQ(ta::applyPoiKey(p, "method", "snr,sost", err), ta::KeyResult::Used);
    EXPECT_EQ(p.methods.size(), 2u);
    EXPECT_EQ(ta::applyPoiKey(p, "method", "snr,xx", err), ta::KeyResult::Error);
    EXPECT_EQ(ta::applyPoiKey(p, "k", "0", err), ta::KeyResult::Error);
    EXPECT_EQ(ta::applyPoiKey(p, "data", "a", err), ta::KeyResult::Used);
    EXPECT_EQ(ta::applyPoiKey(p, "data", "b", err), ta::KeyResult::Used);
    EXPECT_EQ(p.data.files.size(), 2u);
    EXPECT_EQ(ta::applyPoiKey(p, "nope", "1", err), ta::KeyResult::Unknown);
    int64_t b = 0;
    EXPECT_TRUE(ta::parseSize("2G", b)); EXPECT_EQ(b, int64_t(2) << 30);
    EXPECT_TRUE(ta::parseSize("512M", b)); EXPECT_EQ(b, int64_t(512) << 20);
    EXPECT_FALSE(ta::parseSize("2X", b));
}

TEST(TaDataset, RangesAndShuffle) {
    int64_t lo, hi;
    EXPECT_TRUE(ta::parseRange("", 10, lo, hi)); EXPECT_EQ(lo, 0); EXPECT_EQ(hi, 10);
    EXPECT_TRUE(ta::parseRange("2:", 10, lo, hi)); EXPECT_EQ(lo, 2); EXPECT_EQ(hi, 10);
    EXPECT_TRUE(ta::parseRange(":-3", 10, lo, hi)); EXPECT_EQ(hi, 7);
    EXPECT_TRUE(ta::parseRange("5:99", 10, lo, hi)); EXPECT_EQ(hi, 10);
    EXPECT_FALSE(ta::parseRange("5", 10, lo, hi));
    std::vector<int32_t> a(50), b;
    std::iota(a.begin(), a.end(), 0);
    b = a;
    ta::shuffleTraces(a, 7);
    ta::shuffleTraces(b, 7);
    EXPECT_EQ(a, b);
    std::vector<int32_t> sorted = a;
    std::sort(sorted.begin(), sorted.end());
    EXPECT_EQ(sorted[49], 49);
    EXPECT_NE(a[0] + a[1] * 50, 0 + 1 * 50);
}

// topK sorts only the best candidates: the same points as sorting them all
// (stable, highest first) and suppressing within min_dist.
TEST(TaPoi, TopKMatchesAFullSort) {
    std::mt19937 rng(3);
    for (int round = 0; round < 200; round++) {
        const int n = 1 + static_cast<int>(rng() % 3000);
        std::vector<float> s(static_cast<size_t>(n));
        for (auto& x : s) {
            const unsigned r = rng() % 20;
            x = r == 0 ? std::nanf("") : static_cast<float>(rng() % (round % 2 ? 5 : 1000));   // ties in odd rounds
        }
        const int k = 1 + static_cast<int>(rng() % 40), dist = 1 + static_cast<int>(rng() % 200);
        std::vector<int32_t> order;
        for (int i = 0; i < n; i++) if (std::isfinite(s[static_cast<size_t>(i)])) order.push_back(i);
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return s[static_cast<size_t>(a)] > s[static_cast<size_t>(b)]; });
        std::vector<int32_t> want;
        for (int32_t c : order) {
            if (static_cast<int>(want.size()) >= k) break;
            bool ok = true;
            for (int32_t p : want) if (std::abs(p - c) < dist) { ok = false; break; }
            if (ok) want.push_back(c);
        }
        EXPECT_EQ(ta::topK(s, k, dist), want) << "round " << round;
    }
}
