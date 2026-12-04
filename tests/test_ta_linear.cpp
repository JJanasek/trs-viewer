#include <gtest/gtest.h>
#include "npz.h"
#include "ta/io.h"
#include "ta/model.h"
#include "ta/run.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QTemporaryDir>

#include <cmath>
#include <numeric>
#include <random>

namespace {

ta::Variable valueVar(int64_t lo, int64_t hi) {
    ta::Variable v;
    v.name = "x";
    v.n_classes = static_cast<int32_t>(hi - lo + 1);
    v.value_offset = lo;
    v.numeric = true;
    v.class_value.resize(static_cast<size_t>(v.n_classes));
    for (int32_t c = 0; c < v.n_classes; c++) v.class_value[static_cast<size_t>(c)] = static_cast<double>(lo + c);
    return v;
}

}  // namespace

TEST(TaLinear, BasisWidthsAndMatrix) {
    EXPECT_EQ(ta::basisWidth(valueVar(0, 255)), 8);
    EXPECT_EQ(ta::basisWidth(valueVar(0, 1)), 1);
    EXPECT_EQ(ta::basisWidth(valueVar(0, 256)), 9);
    EXPECT_EQ(ta::basisWidth(valueVar(-128, 127)), 8);
    EXPECT_EQ(ta::basisWidth(valueVar(-3328, 3328)), 13);
    const ta::Variable v = valueVar(-2, 1);
    const Eigen::MatrixXd F = ta::basisMatrix(v, ta::Basis::Bits, 3);   // −2 = 110, −1 = 111, 0, 1 = 001
    ASSERT_EQ(F.rows(), 4);
    ASSERT_EQ(F.cols(), 4);
    EXPECT_EQ(F.row(0), (Eigen::RowVector4d(1, 0, 1, 1)));
    EXPECT_EQ(F.row(1), (Eigen::RowVector4d(1, 1, 1, 1)));
    EXPECT_EQ(F.row(3), (Eigen::RowVector4d(1, 1, 0, 0)));
    const Eigen::MatrixXd H = ta::basisMatrix(v, ta::Basis::Hw, 3);
    EXPECT_EQ(H(0, 1), 2);
    EXPECT_EQ(H(1, 1), 3);
}

// Values −50..50; each sample's mean is linear in the value's 7 bits. Classes
// near the ends are left out of profiling, yet their templates are right.
TEST(TaLinear, RecoversTheModelAndTemplatesUnseenClasses) {
    const ta::Variable var = valueVar(-50, 50);
    const int W = ta::basisWidth(var), P = 3, n = 4000;
    ASSERT_EQ(W, 7);
    std::mt19937 rng(4);
    std::normal_distribution<double> g(0, 1);
    Eigen::MatrixXd beta(1 + W, P);
    for (int r = 0; r <= W; r++) for (int p = 0; p < P; p++) beta(r, p) = r == 0 ? 100 : 2 * g(rng);
    const Eigen::MatrixXd F = ta::basisMatrix(var, ta::Basis::Bits, 0);
    std::vector<float> x(static_cast<size_t>(n) * P);
    std::vector<uint16_t> cls(static_cast<size_t>(n));
    for (int t = 0; t < n; t++) {
        const int c = 10 + static_cast<int>(rng() % 81);   // classes 10..90 only
        cls[static_cast<size_t>(t)] = static_cast<uint16_t>(c);
        const Eigen::RowVectorXd mu = F.row(c) * beta;
        for (int p = 0; p < P; p++) x[static_cast<size_t>(t) * P + p] = static_cast<float>(mu(p) + 0.5 * g(rng));
    }
    std::vector<int32_t> pois{0, 1, 2};
    ta::PoiGram gram({var}, {pois});
    gram.add(x.data(), n, P, cls.data());
    ta::Template t;
    std::string err;
    ASSERT_TRUE(ta::fitLinearTemplate(gram.var(0), pois, var, ta::Basis::Bits, 0, {}, t, err)) << err;
    // means of every class, also 0..9 and 91..100, close to the truth
    const Eigen::MatrixXd true_means = F * beta;
    EXPECT_LT(((t.means.rowwise() + t.center.transpose()) - true_means).cwiseAbs().maxCoeff(), 0.15);
    EXPECT_NEAR(t.cov(0, 0), 0.25, 0.03);
    EXPECT_TRUE(std::isfinite(t.log_prior(0)));      // unseen class 0 still has a template
    double lp[101];
    t.score(x.data(), lp);
    double s = 0;
    for (double v : lp) s += std::exp(v);
    EXPECT_NEAR(s, 1.0, 1e-9);
    // means from beta alone (as after loading) are the same
    ta::Template copy = t;
    copy.means.resize(0, 0);
    ASSERT_TRUE(ta::linearMeans(copy, var.n_classes, err)) << err;
    EXPECT_LT((copy.means - t.means).cwiseAbs().maxCoeff(), 1e-12);
}

TEST(TaLinear, R2MatchesADirectRegression) {
    const ta::Variable var = valueVar(0, 15);
    const int n = 500, ns = 5;
    std::mt19937 rng(5);
    std::normal_distribution<double> g(0, 1);
    std::vector<float> x(static_cast<size_t>(n) * ns);
    std::vector<uint16_t> cls(static_cast<size_t>(n));
    for (int t = 0; t < n; t++) {
        const int c = static_cast<int>(rng() % 16);
        cls[static_cast<size_t>(t)] = static_cast<uint16_t>(c);
        for (int s = 0; s < ns; s++)
            x[static_cast<size_t>(t) * ns + s] = static_cast<float>(10 + (s == 2 ? __builtin_popcount(c) : 0) + g(rng));
    }
    ta::LinearStats st({var}, ta::Basis::Bits, 0, ns);
    st.add(x.data(), 200, cls.data());
    st.add(x.data() + 200 * ns, 300, cls.data() + 200);
    const std::vector<float> r2 = st.r2(0);
    const Eigen::MatrixXd F = ta::basisMatrix(var, ta::Basis::Bits, 0);
    for (int s = 0; s < ns; s++) {
        Eigen::MatrixXd X(n, F.cols());
        Eigen::VectorXd y(n);
        for (int t = 0; t < n; t++) { X.row(t) = F.row(cls[static_cast<size_t>(t)]); y(t) = x[static_cast<size_t>(t) * ns + s]; }
        const Eigen::VectorXd b = X.colPivHouseholderQr().solve(y);
        const double sst = (y.array() - y.mean()).square().sum(), sse = (y - X * b).squaredNorm();
        EXPECT_NEAR(r2[static_cast<size_t>(s)], 1 - sse / sst, 1e-4) << s;
    }
    EXPECT_EQ(std::max_element(r2.begin(), r2.end()) - r2.begin(), 2);
}

namespace {

// A capture with a signed 16-bit label per trace ("v", values −3328..3328)
// whose HW leaks at sample 50, and a bit of "k" at sample 80.
QString writeCapture(const QTemporaryDir& dir, int n, uint32_t seed) {
    const QString cap = dir.filePath("cap");
    QDir().mkpath(cap);
    const int ns = 120;
    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0, 1);
    std::vector<int16_t> x(static_cast<size_t>(n) * ns), v(static_cast<size_t>(n));
    std::vector<uint8_t> k(static_cast<size_t>(n));
    for (int t = 0; t < n; t++) {
        v[static_cast<size_t>(t)] = static_cast<int16_t>(static_cast<int>(rng() % 6657) - 3328);
        k[static_cast<size_t>(t)] = static_cast<uint8_t>(rng());
        const int hw = __builtin_popcount(static_cast<uint16_t>(v[static_cast<size_t>(t)]));
        for (int s = 0; s < ns; s++) {
            float val = 40 * noise(rng);
            if (s == 50) val += 30 * hw;
            if (s == 80) val += 60 * (k[static_cast<size_t>(t)] & 1);
            x[static_cast<size_t>(t) * ns + s] = static_cast<int16_t>(val);
        }
    }
    QString err;
    EXPECT_TRUE(saveNpy(cap + "/traces.npy", "<i2", {n, ns}, x.data(), x.size() * 2, err)) << err.toStdString();
    saveNpz(cap + "/labels.npz", {{"v.npy", buildNpy("<i2", {n}, v.data(), v.size() * 2)},
                                  {"k.npy", buildNpy("|u1", {n}, k.data(), k.size())}}, err);
    return cap;
}

}  // namespace

TEST(TaLinear, ProfileAttackTopkCalibrateCrossfit) {
    QTemporaryDir dir;
    const QString cap = writeCapture(dir, 2000, 8);
    ta::RunSettings rs;
    rs.threads = 2;
    rs.mem = int64_t(512) << 20;
    std::string err;
    auto quiet = [](const std::string&) {};

    ta::ProfileStep p;
    p.data.files = {cap.toStdString()};
    p.data.traces = "0:1200";
    p.targets = {"v:value[-3328..3328]"};
    p.linear = true;
    p.basis = ta::Basis::Hw;
    p.basis_bits = 16;            // HW of the 16-bit two's complement, as the device computes it
    p.k = 2;
    p.min_dist = 5;
    p.model = dir.filePath("m.npz").toStdString();
    ASSERT_TRUE(ta::runProfile(p, rs, {}, quiet, err)) << err;
    ta::ModelFile m;
    ASSERT_TRUE(ta::loadModel(p.model, m, err)) << err;
    ASSERT_EQ(m.vars[0].n_classes, 6657);
    EXPECT_EQ(m.templates[0].pois[0], 50);
    EXPECT_EQ(m.meta.value("model_kind").toString(), "linear");
    // A small file: β, not 6657 class means.
    EXPECT_LT(QFileInfo(QString::fromStdString(p.model)).size(), 200000);

    // topk: the K most likely values, as float16 probabilities
    ta::AttackStep a;
    a.data.files = p.data.files;
    a.data.traces = "1200:1600";
    a.model = p.model;
    a.format = "topk";
    a.topk = 64;
    a.out = dir.filePath("top.npz").toStdString();
    ASSERT_TRUE(ta::runAttack(a, rs, {}, quiet, err)) << err;
    ta::NpzFile top;
    ASSERT_TRUE(ta::readNpz(a.out, top, err)) << err;
    std::vector<int64_t> idx, sh, truth, sh2;
    ASSERT_TRUE(ta::getArray(top, "idx", idx, sh, err)) << err;
    ASSERT_TRUE(ta::getArray(top, "truth", truth, sh2, err)) << err;
    ASSERT_EQ(sh, (std::vector<int64_t>{400, 1, 64}));
    // the HW is well determined, so the true value's HW class is among the most likely
    int same_hw = 0;
    for (int t = 0; t < 400; t++) {
        const int hw_true = __builtin_popcount(static_cast<uint16_t>(truth[static_cast<size_t>(t)] - 3328));
        const int hw_best = __builtin_popcount(static_cast<uint16_t>(idx[static_cast<size_t>(t) * 64] - 3328));
        same_hw += std::abs(hw_true - hw_best) <= 1;
    }
    EXPECT_GT(same_hw, 240);   // about 72 % expected at this noise; chance is about 40 %

    // A single trace is enough to attack (profiling needs two).
    a.data.traces = "1600:1601";
    a.out = dir.filePath("one.npz").toStdString();
    ASSERT_TRUE(ta::runAttack(a, rs, {}, quiet, err)) << err;

    // calibrate on 1600:2000, then the validation NLL doesn't get worse
    a.format = "logpmf";
    a.data.traces = "1600:";
    a.out = dir.filePath("val.npz").toStdString();
    ASSERT_TRUE(ta::runAttack(a, rs, {}, quiet, err)) << err;
    ta::CalibrateStep c;
    c.posteriors = a.out;
    c.model = p.model;
    c.out = dir.filePath("m_cal.npz").toStdString();
    std::vector<std::string> lines;
    ASSERT_TRUE(ta::runCalibrate(c, rs, {}, [&](const std::string& l) { lines.push_back(l); }, err)) << err;
    ta::ModelFile cal;
    ASSERT_TRUE(ta::loadModel(c.out, cal, err)) << err;
    EXPECT_GT(cal.templates[0].temperature, 0.05);
    EXPECT_NE(cal.templates[0].temperature, 1.0);

    // crossfit on a bit of k: every trace scored once, by a model without it
    ta::CrossfitStep cf;
    cf.profile.data.files = p.data.files;
    cf.profile.targets = {"k[0]:bits"};
    cf.profile.k = 2;
    cf.folds = 3;
    cf.out = dir.filePath("cf.npz").toStdString();
    ASSERT_TRUE(ta::runCrossfit(cf, rs, {}, quiet, err)) << err;
    ta::NpzFile post;
    ASSERT_TRUE(ta::readNpz(cf.out, post, err)) << err;
    std::vector<int64_t> traces, tsh;
    ASSERT_TRUE(ta::getArray(post, "traces", traces, tsh, err));
    ASSERT_EQ(traces.size(), 2000u);
    std::vector<int64_t> sorted = traces;
    std::sort(sorted.begin(), sorted.end());
    for (int i = 0; i < 2000; i++) ASSERT_EQ(sorted[static_cast<size_t>(i)], i);
    EXPECT_EQ(post.meta.value("crossfit_folds").toInt(), 3);

    // a linear model refuses class-based POI scores
    p.poi = ta::PoiMethod::SNR;
    p.poi_given = true;
    EXPECT_FALSE(ta::runProfile(p, rs, {}, quiet, err));
}
