#include <gtest/gtest.h>
#include "npz.h"
#include "ta/io.h"
#include "ta/metrics.h"
#include "ta/model.h"
#include "ta/run.h"
#include "ta/scan.h"

#include <QDir>
#include <QFile>
#include <QTemporaryDir>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <set>

namespace {

ta::Variable hwVar() {
    ta::Variable v;
    v.name = "hw";
    v.n_classes = 9;
    v.prior = ta::Prior::Binomial;
    for (int c = 0; c < 9; c++) v.class_value.push_back(c);
    return v;
}

ta::Variable bitVar() {
    ta::Variable v;
    v.name = "bit";
    v.n_classes = 2;
    v.class_value = {0, 1};
    v.numeric = true;
    return v;
}

// n traces of L samples with correlated (AR(1)) noise around an offset; the
// HW class leaks at samples 20–21, the bit at sample 5.
struct Synthetic {
    int n, L;
    std::vector<float> x;
    std::vector<uint16_t> cls;    // n × 2: hw, bit
    Synthetic(int n_, int L_, uint32_t seed) : n(n_), L(L_) {
        std::mt19937 rng(seed);
        std::normal_distribution<double> g(0, 1);
        x.resize(static_cast<size_t>(n) * L);
        cls.resize(static_cast<size_t>(n) * 2);
        for (int t = 0; t < n; t++) {
            const int hw = __builtin_popcount(rng() & 0xFF), bit = static_cast<int>(rng() & 1);
            cls[static_cast<size_t>(t) * 2] = static_cast<uint16_t>(hw);
            cls[static_cast<size_t>(t) * 2 + 1] = static_cast<uint16_t>(bit);
            double e = 0;
            for (int s = 0; s < L; s++) {
                e = 0.7 * e + g(rng);
                double v = 500 + 3 * e;
                if (s == 20) v += 1.5 * hw;
                if (s == 21) v -= 1.0 * hw;
                if (s == 5) v += 4.0 * bit;
                x[static_cast<size_t>(t) * L + s] = static_cast<float>(v);
            }
        }
    }
};

std::vector<uint16_t> shuffledClasses(const std::vector<uint16_t>& cls, int n, uint32_t seed) {
    std::vector<int> perm(static_cast<size_t>(n));
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), std::mt19937(seed));
    std::vector<uint16_t> out(cls.size());
    for (int t = 0; t < n; t++)
        for (int v = 0; v < 2; v++) out[static_cast<size_t>(t) * 2 + v] = cls[static_cast<size_t>(perm[static_cast<size_t>(t)]) * 2 + v];
    return out;
}

}  // namespace

// Every tile's template and held-out metrics equal what profile + attack +
// evaluate give for a model on exactly that tile's samples.
TEST(TaScan, TilesMatchTemplatesFittedOnTheTile) {
    const int L = 40, W = 8, S = 3;
    const Synthetic fit(700, L, 1), test(250, L, 2);
    const std::vector<ta::Variable> vars{hwVar(), bitVar()};
    ta::FitConfig cfg;
    cfg.shrink = "oas";
    ta::TileScanner sc(vars, L, W, S, cfg, true);
    ASSERT_EQ(sc.tiles(), 11);   // starts 0, 3, …, 30; 33 + 8 > 40
    const auto nullc = shuffledClasses(fit.cls, fit.n, 5);
    // two blocks of different size, as the stream gives them
    sc.addFit(fit.x.data(), 300, fit.cls.data(), nullc.data());
    sc.addFit(fit.x.data() + 300 * L, 400, fit.cls.data() + 600, nullc.data() + 600);
    std::string err;
    ASSERT_TRUE(sc.fit(0, sc.tiles(), {}, err)) << err;
    sc.addTest(test.x.data(), 100, test.cls.data());
    sc.addTest(test.x.data() + 100 * L, 150, test.cls.data() + 200);

    for (int64_t t : {0, 5, 6, 10}) {
        const int s0 = static_cast<int>(sc.starts()[static_cast<size_t>(t)]);
        std::vector<int32_t> pois(W);
        std::iota(pois.begin(), pois.end(), s0);
        for (int kind = 0; kind < 2; kind++) {
            const auto& fc = kind ? nullc : fit.cls;
            ta::PoiGram gram(vars, {pois, pois});
            gram.add(fit.x.data(), fit.n, L, fc.data());
            for (size_t v = 0; v < 2; v++) {
                SCOPED_TRACE("tile " + std::to_string(t) + " kind " + std::to_string(kind) + " var " + std::to_string(v));
                ta::Template ref, got;
                ASSERT_TRUE(ta::fitTemplate(gram.var(v), pois, vars[v], cfg, ref, err)) << err;
                ASSERT_TRUE(sc.tileTemplate(kind, t, v, got, err)) << err;
                EXPECT_LT((ref.cov - got.cov).cwiseAbs().maxCoeff(), 1e-7 * ref.cov.cwiseAbs().maxCoeff());
                EXPECT_LT((ref.means - got.means).cwiseAbs().maxCoeff(), 1e-7);
                EXPECT_NEAR(ref.shrink_alpha, got.shrink_alpha, 1e-9);

                const int C = vars[v].n_classes;
                std::vector<float> logp(static_cast<size_t>(test.n) * C);
                std::vector<int32_t> truth(static_cast<size_t>(test.n));
                std::vector<double> row(static_cast<size_t>(C));
                for (int i = 0; i < test.n; i++) {
                    ref.score(test.x.data() + static_cast<size_t>(i) * L + s0, row.data());
                    for (int c = 0; c < C; c++) logp[static_cast<size_t>(i) * C + c] = static_cast<float>(row[static_cast<size_t>(c)]);
                    truth[static_cast<size_t>(i)] = test.cls[static_cast<size_t>(i) * 2 + v];
                }
                std::vector<double> lp(ref.log_prior.data(), ref.log_prior.data() + C);
                const ta::VarMetrics want = ta::evalVariable(logp.data(), test.n, C, C, truth.data(), 1, lp);
                const ta::VarMetrics have = sc.metrics(kind, t, v);
                EXPECT_EQ(have.n, test.n);
                EXPECT_NEAR(have.pi, want.pi, 1e-5);
                EXPECT_NEAR(have.accuracy, want.accuracy, 2.0 / test.n);   // a float tie may break the other way
                EXPECT_NEAR(have.mean_log2_rank, want.mean_log2_rank, 1e-2);
            }
        }
    }
}

// The best tile holds the leak; tiles away from it, and the control, carry
// no information.
TEST(TaScan, FindsTheLeakAndTheControlStaysAtChance) {
    const int L = 60, W = 6, S = 2;
    const Synthetic fit(1500, L, 3), test(800, L, 4);
    const std::vector<ta::Variable> vars{hwVar(), bitVar()};
    ta::FitConfig cfg;
    cfg.shrink = "oas";
    ta::TileScanner sc(vars, L, W, S, cfg, true);
    const auto nullc = shuffledClasses(fit.cls, fit.n, 7);
    sc.addFit(fit.x.data(), fit.n, fit.cls.data(), nullc.data());
    std::string err;
    ASSERT_TRUE(sc.fit(0, sc.tiles(), {}, err)) << err;
    sc.addTest(test.x.data(), test.n, test.cls.data());

    for (size_t v = 0; v < 2; v++) {
        const int leak = v == 0 ? 20 : 5;
        int64_t best = -1;
        double best_pi = -1e9, null_max = -1e9, far_max = -1e9;
        for (int64_t t = 0; t < sc.tiles(); t++) {
            const int64_t a = sc.starts()[static_cast<size_t>(t)];
            const double pi = sc.metrics(0, t, v).pi;
            if (pi > best_pi) { best_pi = pi; best = t; }
            null_max = std::max(null_max, sc.metrics(1, t, v).pi);
            if (a > leak + 3 || a + W <= leak - 3) far_max = std::max(far_max, pi);
        }
        const int64_t a = sc.starts()[static_cast<size_t>(best)];
        EXPECT_LE(a, leak);
        EXPECT_GT(a + W, leak);
        EXPECT_GT(best_pi, 0.15);
        EXPECT_LT(null_max, 0.03);
        EXPECT_LT(far_max, 0.03);
        EXPECT_GT(best_pi, null_max + 0.1);
    }
}

// trs-cli ta scan on a capture on disk.
TEST(TaScan, RunsOnACapture) {
    QTemporaryDir dir;
    const QString cap = dir.filePath("run");
    QDir().mkpath(cap);
    const int n = 1000, ns = 200;
    std::mt19937 rng(9);
    std::normal_distribution<float> noise(0, 1);
    std::vector<int16_t> x(static_cast<size_t>(n) * ns);
    std::vector<uint8_t> key(static_cast<size_t>(n) * 2);
    for (int t = 0; t < n; t++) {
        for (int b = 0; b < 2; b++) key[static_cast<size_t>(t) * 2 + b] = static_cast<uint8_t>(rng());
        for (int s = 0; s < ns; s++) {
            float v = 100 * noise(rng);
            if (s == 120) v += 150 * ((key[static_cast<size_t>(t) * 2 + 1] >> 2) & 1);
            x[static_cast<size_t>(t) * ns + s] = static_cast<int16_t>(v);
        }
    }
    {
        const auto bytes = buildNpyBytes("<i2", n, ns, x.data(), x.size() * 2);
        QFile f(cap + "/traces.npy");
        ASSERT_TRUE(f.open(QIODevice::WriteOnly));
        f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<qint64>(bytes.size()));
    }
    QString qerr;
    ASSERT_TRUE(saveNpz(cap + "/labels.npz", {{"key.npy", buildNpyBytes("|u1", n, 2, key.data(), key.size())}}, qerr));

    ta::RunSettings rs;
    rs.threads = 2;
    rs.mem = int64_t(256) << 20;
    std::string err;
    ta::ScanStep s;
    s.data.files = {cap.toStdString()};
    s.data.window = "40:";
    s.targets = {"key[1]:bits"};
    s.tile = 10;
    s.out = dir.filePath("scan.npz").toStdString();
    std::vector<std::string> lines;
    ASSERT_TRUE(ta::runScan(s, rs, {}, [&](const std::string& l) { lines.push_back(l); }, err)) << err;

    ta::NpzFile f;
    ASSERT_TRUE(ta::readNpz(s.out, f, err)) << err;
    EXPECT_EQ(f.meta.value("format").toString(), "trs-ta-scan");
    std::vector<int64_t> starts, fit_tr, test_tr, sh;
    std::vector<double> pi, null_pi;
    ASSERT_TRUE(ta::getArray(f, "starts", starts, sh, err)) << err;
    const int64_t T = static_cast<int64_t>(starts.size());
    EXPECT_EQ(T, 31);   // 160 samples, tiles of 10 every 5
    ASSERT_TRUE(ta::getArray(f, "pi", pi, sh, err)) << err;
    EXPECT_EQ(sh, (std::vector<int64_t>{8, T}));
    ASSERT_TRUE(ta::getArray(f, "null_pi", null_pi, sh, err)) << err;
    ASSERT_TRUE(ta::getArray(f, "fit_traces", fit_tr, sh, err)) << err;
    ASSERT_TRUE(ta::getArray(f, "test_traces", test_tr, sh, err)) << err;
    EXPECT_EQ(test_tr.size(), 250u);
    EXPECT_EQ(fit_tr.size(), 750u);
    std::set<int64_t> all(fit_tr.begin(), fit_tr.end());
    all.insert(test_tr.begin(), test_tr.end());
    EXPECT_EQ(all.size(), 1000u);   // disjoint, and every trace used

    // key.b10 (bit 2 of key[1]) leaks at sample 120 = window position 80:
    // tiles starting at 75 and 80 hold it.
    const int64_t v = 2;
    const auto row = pi.begin() + v * T;
    const int64_t best = std::max_element(row, row + T) - row;
    EXPECT_TRUE(starts[static_cast<size_t>(best)] == 75 || starts[static_cast<size_t>(best)] == 80);
    EXPECT_GT(*std::max_element(row, row + T), 0.2);
    EXPECT_LT(*std::max_element(null_pi.begin() + v * T, null_pi.begin() + (v + 1) * T), 0.05);
    bool reported = false;
    for (const std::string& l : lines) reported |= l.find("key.b10") != std::string::npos
                                              && (l.find("raw 115") != std::string::npos || l.find("raw 120") != std::string::npos);
    EXPECT_TRUE(reported);

    // With little memory the tiles are fitted and scored in batches: the same numbers.
    ta::RunSettings tight = rs;
    tight.mem = int64_t(150) << 10;
    const std::string full_out = s.out;
    s.out = dir.filePath("scan_batched.npz").toStdString();
    lines.clear();
    ASSERT_TRUE(ta::runScan(s, tight, {}, [&](const std::string& l) { lines.push_back(l); }, err)) << err;
    ASSERT_FALSE(lines.empty());
    EXPECT_NE(lines[0].find("batches of tiles"), std::string::npos) << lines[0];
    ta::NpzFile f2;
    ASSERT_TRUE(ta::readNpz(s.out, f2, err)) << err;
    std::vector<double> pi2, null2;
    ASSERT_TRUE(ta::getArray(f2, "pi", pi2, sh, err)) << err;
    ASSERT_TRUE(ta::getArray(f2, "null_pi", null2, sh, err)) << err;
    ASSERT_EQ(pi2.size(), pi.size());
    for (size_t i = 0; i < pi.size(); i++) {
        EXPECT_DOUBLE_EQ(pi2[i], pi[i]) << i;
        EXPECT_DOUBLE_EQ(null2[i], null_pi[i]) << i;
    }
    s.out = full_out;

    s.tile = 500;
    EXPECT_FALSE(ta::runScan(s, rs, {}, [](const std::string&) {}, err));
    EXPECT_NE(err.find("longer than the window"), std::string::npos);
}
