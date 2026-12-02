#include <gtest/gtest.h>
#include "npz.h"
#include "ta/io.h"
#include "ta/model.h"
#include "ta/run.h"

#include <QDir>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QTemporaryDir>

#include <cmath>
#include <limits>
#include <numeric>
#include <random>

namespace {

// Rows of P values with C classes: class means mu (C×P), shared covariance via L (P×P).
struct Gaussian {
    int P, C;
    Eigen::MatrixXd mu, L;
    std::vector<float> x;
    std::vector<uint16_t> cls;
    Gaussian(int p, int c, int n, uint32_t seed) : P(p), C(c) {
        std::mt19937 rng(seed);
        std::normal_distribution<double> g(0, 1);
        mu = Eigen::MatrixXd::Zero(C, P);
        for (int k = 0; k < C; k++) for (int j = 0; j < P; j++) mu(k, j) = 100 + 2.0 * g(rng);
        L = Eigen::MatrixXd::Zero(P, P);
        for (int i = 0; i < P; i++) for (int j = 0; j <= i; j++) L(i, j) = (i == j ? 1.0 : 0.4 * g(rng));
        x.resize(static_cast<size_t>(n) * P);
        cls.resize(static_cast<size_t>(n));
        for (int t = 0; t < n; t++) {
            const int k = static_cast<int>(rng() % static_cast<unsigned>(C));
            cls[static_cast<size_t>(t)] = static_cast<uint16_t>(k);
            Eigen::VectorXd e(P);
            for (int j = 0; j < P; j++) e(j) = g(rng);
            const Eigen::VectorXd v = mu.row(k).transpose() + L * e;
            for (int j = 0; j < P; j++) x[static_cast<size_t>(t) * P + j] = static_cast<float>(v(j));
        }
    }
};

ta::Variable var(int C) {
    ta::Variable v;
    v.name = "v";
    v.n_classes = C;
    v.class_value.resize(static_cast<size_t>(C));
    std::iota(v.class_value.begin(), v.class_value.end(), 0.0);
    return v;
}

ta::PoiGram gramOf(const Gaussian& g, int n, int block) {
    std::vector<int32_t> pois(static_cast<size_t>(g.P));
    std::iota(pois.begin(), pois.end(), 0);
    ta::PoiGram gr({var(g.C)}, {pois});
    for (int b0 = 0; b0 < n; b0 += block) {
        const int nb = std::min(block, n - b0);
        gr.add(g.x.data() + static_cast<size_t>(b0) * g.P, nb, g.P, g.cls.data() + b0);
    }
    return gr;
}

}  // namespace

TEST(TaModel, TemplateIsTheNormalisedGaussianPosterior) {
    Gaussian g(3, 4, 3000, 1);
    ta::PoiGram gr = gramOf(g, 3000, 128);
    ta::Template t;
    std::string err;
    ta::FitConfig cfg;
    cfg.prior = "uniform";
    ASSERT_TRUE(ta::fitTemplate(gr.var(0), gr.pois(0), var(4), cfg, t, err)) << err;
    // Direct: class means and pooled covariance from the data.
    Eigen::MatrixXd mu = Eigen::MatrixXd::Zero(4, 3);
    Eigen::VectorXd n = Eigen::VectorXd::Zero(4);
    for (size_t i = 0; i < g.cls.size(); i++) {
        for (int j = 0; j < 3; j++) mu(g.cls[i], j) += g.x[i * 3 + j];
        n(g.cls[i]) += 1;
    }
    for (int k = 0; k < 4; k++) mu.row(k) /= n(k);
    Eigen::MatrixXd S = Eigen::MatrixXd::Zero(3, 3);
    for (size_t i = 0; i < g.cls.size(); i++) {
        Eigen::Vector3d d;
        for (int j = 0; j < 3; j++) d(j) = g.x[i * 3 + j] - mu(g.cls[i], j);
        S += d * d.transpose();
    }
    S /= static_cast<double>(g.cls.size() - 4);
    EXPECT_LT((t.cov - S).cwiseAbs().maxCoeff(), 1e-6);
    const Eigen::MatrixXd Si = S.inverse();
    for (int i = 0; i < 20; i++) {
        double lp[4], ref[4], m = -1e300;
        t.score(g.x.data() + i * 3, lp);
        for (int k = 0; k < 4; k++) {
            Eigen::Vector3d d;
            for (int j = 0; j < 3; j++) d(j) = g.x[static_cast<size_t>(i) * 3 + j] - mu(k, j);
            ref[k] = -0.5 * d.dot(Si * d);
            m = std::max(m, ref[k]);
        }
        double s = 0;
        for (double r : ref) s += std::exp(r - m);
        for (int k = 0; k < 4; k++) EXPECT_NEAR(lp[k], ref[k] - m - std::log(s), 1e-6);
    }
    // the classifier works: most traces get their own class
    int ok = 0;
    for (int i = 0; i < 3000; i++) {
        double lp[4];
        t.score(g.x.data() + i * 3, lp);
        ok += std::max_element(lp, lp + 4) - lp == g.cls[static_cast<size_t>(i)];
    }
    EXPECT_GT(ok, 1500);
}

TEST(TaModel, BlocksDontChangeTheTemplate) {
    Gaussian g(4, 3, 900, 2);
    ta::PoiGram a = gramOf(g, 900, 900), b = gramOf(g, 900, 31);
    ta::Template ta_, tb;
    std::string err;
    ASSERT_TRUE(ta::fitTemplate(a.var(0), a.pois(0), var(3), {}, ta_, err));
    ASSERT_TRUE(ta::fitTemplate(b.var(0), b.pois(0), var(3), {}, tb, err));
    EXPECT_LT((ta_.cov - tb.cov).cwiseAbs().maxCoeff(), 1e-8);
    EXPECT_LT((ta_.means - tb.means).cwiseAbs().maxCoeff(), 1e-8);
}

TEST(TaModel, LdaSolvesTheGeneralisedProblem) {
    Gaussian g(6, 5, 4000, 3);
    ta::PoiGram gr = gramOf(g, 4000, 500);
    ta::FitConfig cfg;
    cfg.reduce = ta::Reduce::LDA;
    ta::Template t;
    std::string err;
    ASSERT_TRUE(ta::fitTemplate(gr.var(0), gr.pois(0), var(5), cfg, t, err)) << err;
    EXPECT_EQ(t.dims(), 4);   // C − 1
    // projected covariance is Wᵀ Σ W of the full model
    ta::FitConfig full;
    ta::Template f;
    ASSERT_TRUE(ta::fitTemplate(gr.var(0), gr.pois(0), var(5), full, f, err));
    EXPECT_LT((t.cov - t.proj.transpose() * f.cov * t.proj).cwiseAbs().maxCoeff(), 1e-6);
    // binary LDA's direction is parallel to Σ⁻¹(μ1 − μ0)
    Gaussian g2(5, 2, 3000, 4);
    ta::PoiGram gr2 = gramOf(g2, 3000, 300);
    ta::Template t2, f2;
    ASSERT_TRUE(ta::fitTemplate(gr2.var(0), gr2.pois(0), var(2), cfg, t2, err)) << err;
    ASSERT_TRUE(ta::fitTemplate(gr2.var(0), gr2.pois(0), var(2), full, f2, err));
    const Eigen::VectorXd dir = f2.cov.inverse() * (f2.means.row(1) - f2.means.row(0)).transpose();
    const double cosang = std::fabs(dir.normalized().dot(t2.proj.col(0).normalized()));
    EXPECT_NEAR(cosang, 1.0, 1e-6);
    // PCA keeps the requested dimensions
    cfg.reduce = ta::Reduce::PCA;
    cfg.dims = 2;
    ASSERT_TRUE(ta::fitTemplate(gr.var(0), gr.pois(0), var(5), cfg, t, err));
    EXPECT_EQ(t.dims(), 2);
}

TEST(TaModel, ShrinkagePriorsAndMissingClasses) {
    Gaussian g(3, 9, 2000, 5);
    for (auto& c : g.cls) if (c == 8) c = 0;   // class 8 never seen
    ta::PoiGram gr = gramOf(g, 2000, 2000);
    ta::FitConfig cfg;
    cfg.shrink = "0.5";
    cfg.prior = "binomial";
    cfg.missing = "exclude";
    ta::Template t, plain;
    std::string err;
    ASSERT_TRUE(ta::fitTemplate(gr.var(0), gr.pois(0), var(9), cfg, t, err)) << err;
    EXPECT_DOUBLE_EQ(t.shrink_alpha, 0.5);
    ta::FitConfig none;
    ASSERT_TRUE(ta::fitTemplate(gr.var(0), gr.pois(0), var(9), none, plain, err));
    const double mu = plain.cov.trace() / 3;
    EXPECT_LT((t.cov - (0.5 * plain.cov + 0.5 * mu * Eigen::Matrix3d::Identity())).cwiseAbs().maxCoeff(), 1e-9);
    EXPECT_TRUE(std::isinf(t.log_prior(8)));
    double lp[9];
    t.score(g.x.data(), lp);
    EXPECT_TRUE(std::isinf(lp[8]) && lp[8] < 0);
    double s = 0;
    for (double v : lp) if (std::isfinite(v)) s += std::exp(v);
    EXPECT_NEAR(s, 1.0, 1e-9);
    // binomial prior over the 8 trained classes, renormalised
    EXPECT_GT(t.log_prior(4), t.log_prior(0));
    cfg.shrink = "oas";
    ASSERT_TRUE(ta::fitTemplate(gr.var(0), gr.pois(0), var(9), cfg, t, err));
    EXPECT_GT(t.shrink_alpha, 0.0);
    EXPECT_LE(t.shrink_alpha, 1.0);
    // a variable with one class can't be templated
    for (auto& c : g.cls) c = 0;
    ta::PoiGram one = gramOf(g, 2000, 2000);
    EXPECT_FALSE(ta::fitTemplate(one.var(0), one.pois(0), var(9), none, t, err));
}

TEST(TaModel, MissingClassesShrinkTowardTheGrandMean) {
    Gaussian g(3, 9, 2000, 5);
    for (auto& c : g.cls) if (c == 8) c = 0;   // class 8 never seen
    ta::PoiGram gr = gramOf(g, 2000, 2000);
    ta::FitConfig cfg;                          // missing = shrink (default)
    ta::Template t;
    std::string err;
    ASSERT_TRUE(ta::fitTemplate(gr.var(0), gr.pois(0), var(9), cfg, t, err)) << err;
    EXPECT_TRUE(std::isfinite(t.log_prior(8)));
    EXPECT_FALSE(t.note.empty());
    double lp[9];
    double worst = 0;
    for (int i = 0; i < 200; i++) {
        t.score(g.x.data() + static_cast<size_t>(i) * 3, lp);
        double s = 0;
        for (double v : lp) { ASSERT_TRUE(std::isfinite(v)); s += std::exp(v); }
        EXPECT_NEAR(s, 1.0, 1e-9);
        worst = std::min(worst, lp[g.cls[static_cast<size_t>(i)]]);
    }
    EXPECT_GT(worst, -50);   // the truth is never next to impossible
}

TEST(TaModel, TemperatureTempersOnlyTheLikelihood) {
    Gaussian g(3, 9, 2000, 7);
    ta::PoiGram gr = gramOf(g, 2000, 2000);
    ta::FitConfig cfg;
    cfg.prior = "binomial";
    ta::Template t;
    std::string err;
    ASSERT_TRUE(ta::fitTemplate(gr.var(0), gr.pois(0), var(9), cfg, t, err)) << err;
    t.temperature = 1e9;   // no evidence left: the posterior is the prior
    double lp[9];
    t.score(g.x.data(), lp);
    for (int c = 0; c < 9; c++) EXPECT_NEAR(lp[c], t.log_prior(c), 1e-6) << c;
}

TEST(TaIo, PosteriorsRoundTrip) {
    QTemporaryDir dir;
    ta::Posteriors P;
    P.n = 3; P.V = 2; P.C = 3;
    P.n_classes = {3, 2};
    const float ninf = -std::numeric_limits<float>::infinity();
    P.logp = {std::log(0.5f), std::log(0.3f), std::log(0.2f), std::log(0.9f), std::log(0.1f), ninf,
              std::log(0.1f), std::log(0.1f), std::log(0.8f), std::log(0.4f), std::log(0.6f), ninf,
              std::log(1 / 3.f), std::log(1 / 3.f), std::log(1 / 3.f), std::log(0.5f), std::log(0.5f), ninf};
    P.truth = {0, 1, 2, -1, 1, 0};
    P.truth_rank = {0, 1, 0, -1, 1, 0};
    P.truth_logp = {P.logp[0], P.logp[4], P.logp[8], 0, P.logp[13], P.logp[15]};
    P.valid = {1, 1, 0};
    P.traces = {5, 9, 11};
    P.fold = {0, 1, 1};
    P.log_prior = {std::log(1 / 3.), std::log(1 / 3.), std::log(1 / 3.), std::log(0.5), std::log(0.5), -INFINITY};
    P.fitted = {1, 0};
    std::string err;
    const std::string path = dir.filePath("p.npz").toStdString();
    ASSERT_TRUE(ta::writePosteriors(path, P, err)) << err;
    ta::Posteriors R;
    ASSERT_TRUE(ta::readPosteriors(path, R, err)) << err;
    EXPECT_EQ(R.n, 3);
    EXPECT_EQ(R.V, 2);
    EXPECT_EQ(R.C, 3);
    EXPECT_EQ(R.truth, P.truth);
    EXPECT_EQ(R.truth_rank, P.truth_rank);
    EXPECT_EQ(R.valid, P.valid);
    EXPECT_EQ(R.traces, P.traces);
    EXPECT_EQ(R.fold, P.fold);
    EXPECT_EQ(R.fitted, P.fitted);
    EXPECT_EQ(R.n_classes, P.n_classes);
    for (size_t i = 0; i < P.logp.size(); i++) EXPECT_FLOAT_EQ(R.logp[i], P.logp[i]) << i;
    // prob comes back as logs
    P.kind = "prob";
    ASSERT_TRUE(ta::writePosteriors(path, P, err)) << err;
    ASSERT_TRUE(ta::readPosteriors(path, R, err)) << err;
    EXPECT_EQ(R.kind, "logpmf");
    EXPECT_NEAR(R.logp[2], P.logp[2], 1e-6);
    // top-K
    P.kind = "topk";
    P.K = 1;
    P.idx = {0, 0, 2, 1, 0, 0};
    P.top_logp = {P.logp[0], P.logp[3], P.logp[8], P.logp[10], P.logp[12], P.logp[15]};
    P.log_rest = {std::log(0.5f), std::log(0.1f), std::log(0.2f), std::log(0.4f), std::log(2 / 3.f), std::log(0.5f)};
    ASSERT_TRUE(ta::writePosteriors(path, P, err)) << err;
    ASSERT_TRUE(ta::readPosteriors(path, R, err)) << err;
    EXPECT_EQ(R.kind, "topk");
    EXPECT_EQ(R.K, 1);
    EXPECT_EQ(R.idx, P.idx);
    EXPECT_EQ(R.truth_rank, P.truth_rank);
    EXPECT_EQ(R.n, 3);
}

TEST(TaModel, SavedModelScoresTheSame) {
    Gaussian g(4, 3, 1000, 6);
    ta::PoiGram gr = gramOf(g, 1000, 1000);
    ta::ModelFile m;
    m.vars = {var(3), var(2)};
    m.templates.resize(2);
    m.fitted = {1, 0};
    std::string err;
    ta::FitConfig cfg;
    cfg.reduce = ta::Reduce::LDA;
    ASSERT_TRUE(ta::fitTemplate(gr.var(0), gr.pois(0), var(3), cfg, m.templates[0], err)) << err;
    m.meta["note"] = "x";
    QTemporaryDir dir;
    const std::string path = dir.filePath("m.npz").toStdString();
    ASSERT_TRUE(ta::saveModel(path, m, err)) << err;
    ta::ModelFile back;
    ASSERT_TRUE(ta::loadModel(path, back, err)) << err;
    ASSERT_EQ(back.vars.size(), 2u);
    EXPECT_FALSE(back.fitted[1]);
    EXPECT_EQ(back.meta.value("note").toString(), "x");
    for (int i = 0; i < 10; i++) {
        double a[3], b[3];
        m.templates[0].score(g.x.data() + i * 4, a);
        back.templates[0].score(g.x.data() + i * 4, b);
        for (int k = 0; k < 3; k++) EXPECT_NEAR(a[k], b[k], 1e-12);
    }
}

// A capture on disk: traces.npy + labels.npz, as from a scope script.
TEST(TaRun, ProfileAndAttackACapture) {
    QTemporaryDir dir;
    const QString cap = dir.filePath("run");
    QDir().mkpath(cap);
    const int n = 1200, ns = 300;
    std::mt19937 rng(9);
    std::normal_distribution<float> noise(0, 1);
    std::vector<int16_t> x(static_cast<size_t>(n) * ns);
    std::vector<uint8_t> key(static_cast<size_t>(n) * 4);
    for (int t = 0; t < n; t++) {
        for (int b = 0; b < 4; b++) key[static_cast<size_t>(t) * 4 + b] = static_cast<uint8_t>(rng());
        for (int s = 0; s < ns; s++) {
            float v = 100 * noise(rng);
            if (s == 120) v += 150 * ((key[static_cast<size_t>(t) * 4 + 1] >> 2) & 1);
            if (s == 200) v += 60 * __builtin_popcount(key[static_cast<size_t>(t) * 4]);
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
    ASSERT_TRUE(saveNpz(cap + "/labels.npz", {{"key.npy", buildNpyBytes("|u1", n, 4, key.data(), key.size())}}, qerr));

    ta::RunSettings rs;
    rs.threads = 2;
    rs.mem = int64_t(256) << 20;
    std::string err;
    ta::ProfileStep p;
    p.data.files = {cap.toStdString()};
    p.data.traces = "0:900";
    p.targets = {"key[1]:bits", "key[0]:hw"};
    p.poi = ta::PoiMethod::SNR;
    p.k = 3;
    p.min_dist = 2;
    p.model = dir.filePath("m.npz").toStdString();
    ASSERT_TRUE(ta::runProfile(p, rs, {}, [](const std::string&) {}, err)) << err;
    ta::ModelFile m;
    ASSERT_TRUE(ta::loadModel(p.model, m, err)) << err;
    ASSERT_EQ(m.vars.size(), 9u);
    EXPECT_EQ(m.templates[2].pois[0], 120);    // key.b10 leaks at 120
    EXPECT_EQ(m.templates[8].pois[0], 200);    // HW of key[0] at 200

    ta::AttackStep a;
    a.data.files = p.data.files;
    a.data.traces = "900:";
    a.model = p.model;
    a.out = dir.filePath("post.npz").toStdString();
    ASSERT_TRUE(ta::runAttack(a, rs, {}, [](const std::string&) {}, err)) << err;
    ta::NpzFile post;
    ASSERT_TRUE(ta::readNpz(a.out, post, err)) << err;
    std::vector<double> logp;
    std::vector<int64_t> truth, sh, sh2;
    ASSERT_TRUE(ta::getArray(post, "logp", logp, sh, err)) << err;
    ASSERT_TRUE(ta::getArray(post, "truth", truth, sh2, err)) << err;
    ASSERT_EQ(sh, (std::vector<int64_t>{300, 9, 9}));
    int ok = 0;
    for (int t = 0; t < 300; t++) {
        const double* l = logp.data() + (static_cast<size_t>(t) * 9 + 2) * 9;
        ok += (l[1] > l[0]) == (truth[static_cast<size_t>(t) * 9 + 2] == 1);
    }
    EXPECT_GT(ok, 210);   // a 1.5σ bit: about 77 % expected
    EXPECT_EQ(post.meta.value("format").toString(), "trs-ta-posteriors");

    // evaluate: the leaking bit is found, the others are near chance
    ta::EvaluateStep ev;
    ev.posteriors = a.out;
    ev.report = dir.filePath("rep.json").toStdString();
    ev.groups = "bytes,all";
    std::vector<std::string> lines;
    ASSERT_TRUE(ta::runEvaluate(ev, rs, {}, [&](const std::string& l) { lines.push_back(l); }, err)) << err;
    QFile rep(QString::fromStdString(ev.report));
    ASSERT_TRUE(rep.open(QIODevice::ReadOnly));
    const QJsonObject r = QJsonDocument::fromJson(rep.readAll()).object();
    const QJsonArray vars = r.value("variables").toArray();
    ASSERT_EQ(vars.size(), 9);
    EXPECT_EQ(vars[2].toObject().value("name").toString(), "key.b10");
    EXPECT_GT(vars[2].toObject().value("accuracy").toDouble(), 0.7);
    EXPECT_GT(vars[2].toObject().value("pi").toDouble(), 0.1);
    EXPECT_LT(vars[0].toObject().value("accuracy").toDouble(), 0.62);
    const QJsonArray groups = r.value("groups").toArray();
    ASSERT_GE(groups.size(), 2);
    EXPECT_EQ(groups[0].toObject().value("name").toString(), "key.B1");
    EXPECT_EQ(groups[0].toObject().value("log2_rank").toArray().size(), 300);

    // llr format and a window that doesn't fit the model
    a.format = "llr";
    EXPECT_FALSE(ta::runAttack(a, rs, {}, [](const std::string&) {}, err));   // key[0]:hw isn't binary
    a.format = "logpmf";
    a.data.window = "0:100";
    EXPECT_FALSE(ta::runAttack(a, rs, {}, [](const std::string&) {}, err));
}

// Each target in its own window: two bytes leaking in different places
// (bits of key[0] at 100, of key[1] at 300) are both found, where one
// --window around either leak finds only that one.
TEST(TaRun, TargetsInTheirOwnWindows) {
    QTemporaryDir dir;
    const QString cap = dir.filePath("run");
    QDir().mkpath(cap);
    const int n = 1200, ns = 400;
    std::mt19937 rng(5);
    std::normal_distribution<float> noise(0, 1);
    std::vector<int16_t> x(static_cast<size_t>(n) * ns);
    std::vector<uint8_t> key(static_cast<size_t>(n) * 2);
    for (int t = 0; t < n; t++) {
        for (int b = 0; b < 2; b++) key[static_cast<size_t>(t) * 2 + b] = static_cast<uint8_t>(rng());
        for (int s = 0; s < ns; s++) {
            float v = 100 * noise(rng);
            if (s == 100) v += 150 * (key[static_cast<size_t>(t) * 2] & 1);
            if (s == 300) v += 150 * (key[static_cast<size_t>(t) * 2 + 1] & 1);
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
    const auto quiet = [](const std::string&) {};
    // Accuracy of bit 0 (variable 0) and bit 8 (variable 8) on traces 900:.
    auto accuracy = [&](const std::string& model, double& b0, double& b8) {
        ta::AttackStep a;
        a.data.files = {cap.toStdString()};
        a.data.traces = "900:";
        a.model = model;
        a.out = dir.filePath("post.npz").toStdString();
        ASSERT_TRUE(ta::runAttack(a, rs, {}, quiet, err)) << err;
        ta::NpzFile post;
        ASSERT_TRUE(ta::readNpz(a.out, post, err)) << err;
        std::vector<double> logp;
        std::vector<int64_t> truth, sh, sh2;
        ASSERT_TRUE(ta::getArray(post, "logp", logp, sh, err)) << err;
        ASSERT_TRUE(ta::getArray(post, "truth", truth, sh2, err)) << err;
        ASSERT_EQ(sh, (std::vector<int64_t>{300, 16, 2}));
        int ok0 = 0, ok8 = 0;
        for (int t = 0; t < 300; t++) {
            for (int v : {0, 8}) {
                const double* l = logp.data() + (static_cast<size_t>(t) * 16 + v) * 2;
                const bool ok = (l[1] > l[0]) == (truth[static_cast<size_t>(t) * 16 + v] == 1);
                (v ? ok8 : ok0) += ok;
            }
        }
        b0 = ok0 / 300.0;
        b8 = ok8 / 300.0;
    };

    ta::ProfileStep p;
    p.data.files = {cap.toStdString()};
    p.data.traces = "0:900";
    p.data.window = "40:";
    p.k = 3;
    p.min_dist = 2;
    p.model = dir.filePath("m.npz").toStdString();
    // key[0] relative to the --window start (40 + 10 = 50), key[1] from the trace start
    p.targets = {"key[0]:bits@+10:+110", "key[1]:bits@250:350"};
    ASSERT_TRUE(ta::runProfile(p, rs, {}, quiet, err)) << err;
    ta::ModelFile m;
    ASSERT_TRUE(ta::loadModel(p.model, m, err)) << err;
    ASSERT_EQ(m.vars.size(), 16u);
    // the model reads the hull 50:350; each variable's points lie in its own window
    EXPECT_EQ(m.meta.value("first_sample").toDouble(), 50);
    EXPECT_EQ(m.meta.value("raw_ns").toDouble(), 300);
    for (size_t v = 0; v < 16; v++)
        for (int32_t q : m.templates[v].pois) {
            if (v < 8) { EXPECT_GE(q, 0); EXPECT_LT(q, 100); }
            else { EXPECT_GE(q, 200); EXPECT_LT(q, 300); }
        }
    EXPECT_EQ(m.templates[0].pois[0], 50);    // raw 100
    EXPECT_EQ(m.templates[8].pois[0], 250);   // raw 300
    double b0 = 0, b8 = 0;
    accuracy(p.model, b0, b8);
    EXPECT_GT(b0, 0.7);
    EXPECT_GT(b8, 0.7);

    // One --window around key[0]'s leak: key[1] reads chance.
    p.targets = {"key[0]:bits", "key[1]:bits"};
    p.data.window = "50:150";
    ASSERT_TRUE(ta::runProfile(p, rs, {}, quiet, err)) << err;
    accuracy(p.model, b0, b8);
    EXPECT_GT(b0, 0.7);
    EXPECT_LT(b8, 0.62);

    // A target without a window keeps --window; the hull covers both.
    p.data.window = "50:150";
    p.targets = {"key[0]:bits", "key[1]:bits@+200:+300"};
    ASSERT_TRUE(ta::runProfile(p, rs, {}, quiet, err)) << err;
    accuracy(p.model, b0, b8);
    EXPECT_GT(b0, 0.7);
    EXPECT_GT(b8, 0.7);

    // ta poi restricts its points the same way.
    ta::PoiStep ps;
    ps.data = p.data;
    ps.targets = {"key[0]:bits@+150:+250", "key[1]:bits"};
    ps.k = 2;
    ps.out = dir.filePath("poi.npz").toStdString();
    ASSERT_TRUE(ta::runPoi(ps, rs, {}, quiet, err)) << err;
    ta::NpzFile pf;
    ASSERT_TRUE(ta::readNpz(ps.out, pf, err)) << err;
    std::vector<int64_t> top, sh;
    ASSERT_TRUE(ta::getArray(pf, "pois_snr", top, sh, err)) << err;
    ASSERT_EQ(sh[0], 16);
    for (int64_t v = 0; v < 8; v++)
        for (int64_t j = 0; j < sh[1]; j++) {
            const int64_t q = top[static_cast<size_t>(v * sh[1] + j)];
            if (q >= 0) { EXPECT_GE(q, 150); EXPECT_LT(q, 250); }
        }

    // Errors: a window past the traces' end.
    p.targets = {"key[0]:bits@+300:+400"};
    EXPECT_FALSE(ta::runProfile(p, rs, {}, quiet, err));
    EXPECT_NE(err.find("after the end of the traces"), std::string::npos) << err;
}

namespace {

// A masked-style leak: two samples a·m and (2b−1)·a·m + noise. The class
// means are equal; only the covariance of the two samples depends on b.
struct MaskedPairs {
    std::vector<float> x;      // n × 3 (the third sample is noise)
    std::vector<uint16_t> cls;
    MaskedPairs(int n, uint32_t seed) : x(static_cast<size_t>(n) * 3), cls(static_cast<size_t>(n)) {
        std::mt19937 rng(seed);
        std::normal_distribution<double> g(0, 1);
        for (int t = 0; t < n; t++) {
            const int b = static_cast<int>(rng() & 1);
            const double a = 2 * g(rng);
            cls[static_cast<size_t>(t)] = static_cast<uint16_t>(b);
            x[static_cast<size_t>(t) * 3] = static_cast<float>(10 + a + 0.5 * g(rng));
            x[static_cast<size_t>(t) * 3 + 1] = static_cast<float>(-4 + (2 * b - 1) * a + 0.5 * g(rng));
            x[static_cast<size_t>(t) * 3 + 2] = static_cast<float>(g(rng));
        }
    }
};

ta::Variable bitVariable() {
    ta::Variable v;
    v.name = "b";
    v.n_classes = 2;
    v.class_value = {0, 1};
    return v;
}

double accuracyOf(const ta::Template& t, const MaskedPairs& d, int n) {
    int ok = 0;
    double lp[2];
    for (int i = 0; i < n; i++) {
        t.score(d.x.data() + static_cast<size_t>(i) * 3, lp);
        ok += (lp[1] > lp[0]) == (d.cls[static_cast<size_t>(i)] == 1);
    }
    return static_cast<double>(ok) / n;
}

}  // namespace

TEST(TaModel, ParsesCov) {
    double c = -1;
    std::string err;
    EXPECT_TRUE(ta::parseCov("pooled", c, err)); EXPECT_EQ(c, 1);
    EXPECT_TRUE(ta::parseCov("per-class", c, err)); EXPECT_EQ(c, 0);
    EXPECT_TRUE(ta::parseCov("shrunk:0.3", c, err)); EXPECT_DOUBLE_EQ(c, 0.3);
    EXPECT_FALSE(ta::parseCov("shrunk:", c, err));
    EXPECT_FALSE(ta::parseCov("shrunk:1.5", c, err));
    EXPECT_FALSE(ta::parseCov("qda", c, err));
    EXPECT_EQ(ta::covName(0.3), "shrunk:0.3");
}

// Pooled templates see only the means: chance. Per-class covariances see
// the class-dependent covariance of the two samples.
TEST(TaModel, PerClassCovarianceSeesSecondOrderLeakage) {
    const MaskedPairs fit(3000, 1), test(2000, 2);
    const std::vector<ta::Variable> vars{bitVariable()};
    const std::vector<int32_t> pois{0, 1, 2};
    ta::PoiGram gram(vars, {pois}, true);
    gram.add(fit.x.data(), 3000, 3, fit.cls.data());
    std::string err;
    ta::FitConfig pooled;
    ta::Template tp, tq;
    ASSERT_TRUE(ta::fitTemplate(gram.var(0), pois, vars[0], pooled, tp, err)) << err;
    EXPECT_FALSE(tp.perClass());
    ta::FitConfig qda;
    qda.cov_pooled = 0;
    ASSERT_TRUE(ta::fitTemplate(gram.var(0), pois, vars[0], qda, tq, err)) << err;
    ASSERT_TRUE(tq.perClass());
    EXPECT_NEAR(accuracyOf(tp, test, 2000), 0.5, 0.04);
    EXPECT_GT(accuracyOf(tq, test, 2000), 0.85);
}

// Per class (no shrinkage): exactly each class's sample covariance, and the
// score is the Gaussian log-density with it. Blended: the stated mix.
TEST(TaModel, PerClassCovarianceIsTheClassSampleCovariance) {
    const MaskedPairs fit(500, 3);
    const std::vector<ta::Variable> vars{bitVariable()};
    const std::vector<int32_t> pois{0, 1, 2};
    ta::PoiGram gram(vars, {pois}, true);
    gram.add(fit.x.data(), 200, 3, fit.cls.data());   // two blocks
    gram.add(fit.x.data() + 600, 300, 3, fit.cls.data() + 200);
    std::string err;
    ta::FitConfig cfg;
    cfg.cov_pooled = 0;
    ta::Template t;
    ASSERT_TRUE(ta::fitTemplate(gram.var(0), pois, vars[0], cfg, t, err)) << err;
    Eigen::MatrixXd S[2];
    Eigen::RowVector3d mu[2];
    for (int c = 0; c < 2; c++) {
        std::vector<Eigen::RowVector3d> rows;
        for (int i = 0; i < 500; i++)
            if (fit.cls[static_cast<size_t>(i)] == c)
                rows.emplace_back(fit.x[static_cast<size_t>(i) * 3], fit.x[static_cast<size_t>(i) * 3 + 1], fit.x[static_cast<size_t>(i) * 3 + 2]);
        mu[c].setZero();
        for (const auto& r : rows) mu[c] += r;
        mu[c] /= static_cast<double>(rows.size());
        S[c] = Eigen::Matrix3d::Zero();
        for (const auto& r : rows) S[c] += (r - mu[c]).transpose() * (r - mu[c]);
        S[c] /= static_cast<double>(rows.size() - 1);
        EXPECT_LT((t.class_cov[static_cast<size_t>(c)] - S[c]).cwiseAbs().maxCoeff(), 1e-9 * S[c].cwiseAbs().maxCoeff());
    }
    // the score: log N(x; μ_c, S_c) + log prior, normalised
    for (int i = 0; i < 20; i++) {
        const float* xi = fit.x.data() + static_cast<size_t>(i) * 3;
        const Eigen::RowVector3d xv(xi[0], xi[1], xi[2]);
        double want[2];
        for (int c = 0; c < 2; c++) {
            const Eigen::RowVector3d d = xv - mu[c];
            want[c] = -0.5 * (d * S[c].inverse() * d.transpose())(0) - 0.5 * std::log(S[c].determinant()) + std::log(0.5);
        }
        const double lse = std::max(want[0], want[1]) + std::log(std::exp(want[0] - std::max(want[0], want[1])) + std::exp(want[1] - std::max(want[0], want[1])));
        double got[2];
        t.score(xi, got);
        EXPECT_NEAR(got[0], want[0] - lse, 1e-7);
        EXPECT_NEAR(got[1], want[1] - lse, 1e-7);
    }
    cfg.cov_pooled = 0.25;
    ta::Template tb;
    ASSERT_TRUE(ta::fitTemplate(gram.var(0), pois, vars[0], cfg, tb, err)) << err;
    for (int c = 0; c < 2; c++)
        EXPECT_LT((tb.class_cov[static_cast<size_t>(c)] - (0.75 * S[c] + 0.25 * tb.cov)).cwiseAbs().maxCoeff(), 1e-9 * S[c].cwiseAbs().maxCoeff());
}

TEST(TaIo, PerClassModelRoundTrip) {
    const MaskedPairs fit(800, 4);
    const std::vector<ta::Variable> vars{bitVariable(), bitVariable()};
    const std::vector<int32_t> pois{0, 1, 2};
    ta::PoiGram gram(vars, {pois, pois}, true);
    std::vector<uint16_t> cls2(1600);
    for (int i = 0; i < 800; i++) cls2[static_cast<size_t>(i) * 2] = cls2[static_cast<size_t>(i) * 2 + 1] = fit.cls[static_cast<size_t>(i)];
    gram.add(fit.x.data(), 800, 3, cls2.data());
    std::string err;
    ta::ModelFile m;
    m.vars = vars;
    m.vars[1].name = "c";
    m.templates.resize(2);
    m.fitted = {1, 1};
    ta::FitConfig q;
    q.cov_pooled = 0.5;
    ASSERT_TRUE(ta::fitTemplate(gram.var(0), pois, vars[0], q, m.templates[0], err)) << err;
    ASSERT_TRUE(ta::fitTemplate(gram.var(1), pois, vars[1], ta::FitConfig{}, m.templates[1], err)) << err;   // pooled
    QTemporaryDir dir;
    const std::string path = dir.filePath("m.npz").toStdString();
    ASSERT_TRUE(ta::saveModel(path, m, err)) << err;
    ta::ModelFile back;
    ASSERT_TRUE(ta::loadModel(path, back, err)) << err;
    EXPECT_EQ(back.meta.value("model_kind").toString(), "gaussian_class_cov");
    EXPECT_TRUE(back.templates[0].perClass());
    EXPECT_FALSE(back.templates[1].perClass());
    for (size_t v = 0; v < 2; v++)
        for (int i = 0; i < 30; i++) {
            double a[2], b[2];
            m.templates[v].score(fit.x.data() + static_cast<size_t>(i) * 3, a);
            back.templates[v].score(fit.x.data() + static_cast<size_t>(i) * 3, b);
            EXPECT_NEAR(a[0], b[0], 1e-12);
            EXPECT_NEAR(a[1], b[1], 1e-12);
        }
}
