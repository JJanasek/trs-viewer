// The Points of Interest module's core: the GUI's statistics must be the
// CLI's (`trs-cli ta poi`), and its files the CLI's files.

#include <gtest/gtest.h>
#include "poi_result.h"

#include "align.h"
#include "npy.h"
#include "npz.h"
#include "ta/config.h"
#include "ta/run.h"

#include <QDir>
#include <QFile>
#include <QTemporaryDir>

#include <cmath>
#include <random>

namespace {

constexpr int kN = 400, kNs = 300, kLeak = 120;

// traces.npy (int16) + labels.npz (key: n × 2 bytes, ok: n) with bit 2 of
// key[1] leaking at sample kLeak. Trace 0 is marked not ok.
QString writeCapture(const QTemporaryDir& tmp) {
    const QString cap = tmp.filePath("cap");
    QDir().mkpath(cap);
    std::mt19937 rng(7);
    std::normal_distribution<float> noise(0, 1);
    std::vector<int16_t> x(static_cast<size_t>(kN) * kNs);
    std::vector<uint8_t> key(static_cast<size_t>(kN) * 2), ok(kN, 1);
    ok[0] = 0;
    for (int t = 0; t < kN; t++) {
        key[t * 2] = static_cast<uint8_t>(rng());
        key[t * 2 + 1] = static_cast<uint8_t>(rng());
        for (int s = 0; s < kNs; s++) {
            float v = 100 * noise(rng);
            if (s == kLeak) v += 150 * ((key[t * 2 + 1] >> 2) & 1);
            x[static_cast<size_t>(t) * kNs + s] = static_cast<int16_t>(v);
        }
    }
    QString err;
    EXPECT_TRUE(saveNpy(cap + "/traces.npy", "<i2", {kN, kNs}, x.data(), x.size() * 2, err));
    EXPECT_TRUE(saveNpz(cap + "/labels.npz", {{"key.npy", buildNpy("|u1", {kN, 2}, key.data(), key.size())},
                                              {"ok.npy", buildNpy("|u1", {kN}, ok.data(), ok.size())}}, err));
    return cap;
}

PoiRun runOf(const QString& cap) {
    PoiRun r;
    r.paths = {cap.toStdString()};
    r.first = 0;
    r.count = kN;
    r.first_sample = 0;
    r.raw_ns = kNs;
    r.targets = {"key[1]:bits"};
    r.require = "ok";
    return r;
}

std::vector<float> scoreOf(const PoiResult& r, size_t v, ta::PoiMethod m) {
    std::vector<float> s;
    std::string err;
    EXPECT_TRUE(r.score(v, m, 2, s, err)) << err;
    return s;
}

}  // namespace

TEST(PoiResult, FindsTheLeakAndMatchesTheCli) {
    QTemporaryDir tmp;
    const QString cap = writeCapture(tmp);
    PoiResult gui;
    std::string err;
    ASSERT_TRUE(computePoi(runOf(cap), 2, 64 << 20, nullptr, gui, err)) << err;
    ASSERT_EQ(gui.vars.size(), 8u);
    EXPECT_EQ(gui.traces, kN - 1);   // trace 0 isn't ok

    // The strongest variable peaks at the leak.
    size_t best_v = 0;
    float best = -1;
    for (size_t v = 0; v < gui.vars.size(); v++) {
        const auto s = scoreOf(gui, v, ta::PoiMethod::SNR);
        const auto top = ta::topK(s, 1, 1);
        if (!top.empty() && s[static_cast<size_t>(top[0])] > best) { best = s[static_cast<size_t>(top[0])]; best_v = v; }
    }
    EXPECT_EQ(ta::topK(scoreOf(gui, best_v, ta::PoiMethod::SNR), 1, 1).front(), kLeak);
    EXPECT_EQ(ta::topK(scoreOf(gui, best_v, ta::PoiMethod::SOST), 1, 1).front(), kLeak);

    // trs-cli ta poi on the same data: the same scores.
    ta::PoiStep step;
    step.data.files = {cap.toStdString()};
    step.data.require = "ok";
    step.targets = {"key[1]:bits"};
    step.methods = {ta::PoiMethod::SNR, ta::PoiMethod::SOST};
    step.k = 3;
    step.out = tmp.filePath("cli_poi.npz").toStdString();
    step.stats_out = tmp.filePath("cli_stats.npz").toStdString();
    ta::RunSettings rs;
    rs.threads = 2;
    ASSERT_TRUE(ta::runPoi(step, rs, nullptr, [](const std::string&) {}, err)) << err;
    PoiResult cli;
    ASSERT_TRUE(loadPoiFile(step.out, nullptr, cli, err)) << err;
    EXPECT_FALSE(cli.have_stats);
    ASSERT_EQ(cli.vars.size(), gui.vars.size());
    for (size_t v = 0; v < gui.vars.size(); v++) {
        EXPECT_EQ(cli.vars[v].name, gui.vars[v].name);
        for (ta::PoiMethod m : {ta::PoiMethod::SNR, ta::PoiMethod::SOST}) {
            const auto a = scoreOf(gui, v, m), b = scoreOf(cli, v, m);
            ASSERT_EQ(a.size(), b.size());
            for (size_t i = 0; i < a.size(); i++) EXPECT_NEAR(a[i], b[i], 1e-4 * (1 + std::fabs(b[i])));
        }
    }
    // The CLI's statistics open here too, and score any method.
    PoiResult cli_stats;
    ASSERT_TRUE(loadPoiFile(step.stats_out, nullptr, cli_stats, err)) << err;
    EXPECT_TRUE(cli_stats.have_stats);
    EXPECT_EQ(cli_stats.methods().size(), 6u);
    EXPECT_EQ(ta::topK(scoreOf(cli_stats, best_v, ta::PoiMethod::F), 1, 1).front(), kLeak);
}

TEST(PoiResult, SavedFilesReadBack) {
    QTemporaryDir tmp;
    const QString cap = writeCapture(tmp);
    PoiResult r;
    std::string err;
    ASSERT_TRUE(computePoi(runOf(cap), 1, 64 << 20, nullptr, r, err)) << err;

    const std::string stats = tmp.filePath("s.npz").toStdString(), poi = tmp.filePath("p.npz").toStdString();
    ASSERT_TRUE(savePoiStats(stats, r, err)) << err;
    ASSERT_TRUE(savePoiFile(poi, r, {ta::PoiMethod::SNR, ta::PoiMethod::SOSD}, 4, 3, 2, err)) << err;
    PoiResult a, b;
    ASSERT_TRUE(loadPoiFile(stats, nullptr, a, err)) << err;
    ASSERT_TRUE(loadPoiFile(poi, nullptr, b, err)) << err;
    EXPECT_EQ(b.methods().size(), 2u);
    for (size_t v = 0; v < r.vars.size(); v++) {
        const auto x = scoreOf(r, v, ta::PoiMethod::SOSD), y = scoreOf(a, v, ta::PoiMethod::SOSD),
                   z = scoreOf(b, v, ta::PoiMethod::SOSD);
        for (size_t i = 0; i < x.size(); i++) {
            EXPECT_NEAR(x[i], y[i], 1e-6 * (1 + std::fabs(x[i])));
            EXPECT_NEAR(x[i], z[i], 1e-6 * (1 + std::fabs(x[i])));
        }
    }

    // The CLI merges these statistics into its own run (same variables and window).
    ta::PoiStep step;
    step.data.files = {cap.toStdString()};
    step.data.require = "ok";
    step.targets = {"key[1]:bits"};
    step.stats_in = stats;
    step.stats_out = tmp.filePath("merged.npz").toStdString();
    ta::RunSettings rs;
    rs.threads = 1;
    ASSERT_TRUE(ta::runPoi(step, rs, nullptr, [](const std::string&) {}, err)) << err;
    PoiResult merged;
    ASSERT_TRUE(loadPoiFile(step.stats_out, nullptr, merged, err)) << err;
    EXPECT_EQ(merged.traces, 2 * r.traces);
}

TEST(PoiResult, ShiftsLeaveOutDiscardedTraces) {
    QTemporaryDir tmp;
    const QString cap = writeCapture(tmp);
    PoiRun run = runOf(cap);
    run.require.clear();
    run.shifts.assign(kN, 0);
    for (int t = 0; t < 100; t++) run.shifts[static_cast<size_t>(t)] = kAlignDiscardShift;
    PoiResult r;
    std::string err;
    ASSERT_TRUE(computePoi(run, 1, 64 << 20, nullptr, r, err)) << err;
    EXPECT_EQ(r.traces, kN - 100);
}

TEST(PoiResult, RefusesBadInput) {
    QTemporaryDir tmp;
    const QString cap = writeCapture(tmp);
    PoiResult r;
    std::string err;
    PoiRun run = runOf(cap);
    run.targets = {"nope:bits"};
    EXPECT_FALSE(computePoi(run, 1, 64 << 20, nullptr, r, err));
    EXPECT_NE(err.find("nope"), std::string::npos);
    EXPECT_FALSE(loadPoiFile(tmp.filePath("missing.npz").toStdString(), nullptr, r, err));
}

// Aligned statistics: the GUI's per-trace shifts and the CLI's shifts file
// give the same scores, and the GUI's statistics merge into the CLI's run.
TEST(PoiResult, ShiftsMatchTheCliAndMerge) {
    QTemporaryDir tmp;
    const QString cap = writeCapture(tmp);
    PoiRun run = runOf(cap);
    run.first_sample = 10;
    run.raw_ns = kNs - 20;
    run.shifts.resize(kN);
    for (int t = 0; t < kN; t++) run.shifts[static_cast<size_t>(t)] = (t % 7) - 3;   // within the 10-sample margin
    PoiResult gui;
    std::string err;
    ASSERT_TRUE(computePoi(run, 1, 64 << 20, nullptr, gui, err)) << err;
    EXPECT_EQ(gui.traces, kN - 1);
    const std::string stats = tmp.filePath("gui_stats.npz").toStdString();
    ASSERT_TRUE(savePoiStats(stats, gui, err)) << err;

    // The same shifts, as the GUI's Export Shifts writes them (trace,shift).
    const QString csv = tmp.filePath("shifts.csv");
    {
        QFile f(csv);
        ASSERT_TRUE(f.open(QIODevice::WriteOnly | QIODevice::Text));
        f.write("# trs-viewer alignment shifts (trace,offset)\n");
        for (int t = 0; t < kN; t++) f.write(QByteArray::number(t) + "," + QByteArray::number(run.shifts[static_cast<size_t>(t)]) + "\n");
    }
    ta::PoiStep step;
    step.data.files = {cap.toStdString()};
    step.data.require = "ok";
    step.data.window = "10:" + std::to_string(kNs - 10);
    step.data.shifts = csv.toStdString();
    step.targets = {"key[1]:bits"};
    step.stats_in = stats;
    step.stats_out = tmp.filePath("merged.npz").toStdString();
    ta::RunSettings rs;
    rs.threads = 1;
    ASSERT_TRUE(ta::runPoi(step, rs, nullptr, [](const std::string&) {}, err)) << err;
    PoiResult merged;
    ASSERT_TRUE(loadPoiFile(step.stats_out, nullptr, merged, err)) << err;
    EXPECT_EQ(merged.traces, 2 * gui.traces);
    // Twice the same traces: the same scores.
    for (size_t v = 0; v < gui.vars.size(); v++) {
        const auto a = scoreOf(gui, v, ta::PoiMethod::SNR), b = scoreOf(merged, v, ta::PoiMethod::SNR);
        for (size_t i = 0; i < a.size(); i++) EXPECT_NEAR(a[i], b[i], 1e-3 * (1 + std::fabs(a[i])));
    }
}

TEST(PoiResult, AllTracesAtAnEdgeIsAnError) {
    QTemporaryDir tmp;
    const QString cap = writeCapture(tmp);
    PoiRun run = runOf(cap);   // the whole trace, so any non-zero shift runs past it
    run.shifts.assign(kN, 5);
    PoiResult r;
    std::string err;
    EXPECT_FALSE(computePoi(run, 1, 64 << 20, nullptr, r, err));
    EXPECT_NE(err.find("aligned range"), std::string::npos) << err;
}

TEST(PoiResult, WindowsSurviveSavingAndAConstantBitIsNotScored) {
    QTemporaryDir tmp;
    const QString cap = writeCapture(tmp);
    PoiRun run = runOf(cap);
    run.targets = {"key[1]:bits@+100:+150"};
    PoiResult r;
    std::string err;
    ASSERT_TRUE(computePoi(run, 1, 64 << 20, nullptr, r, err)) << err;
    const std::string stats = tmp.filePath("w.npz").toStdString();
    ASSERT_TRUE(savePoiStats(stats, r, err)) << err;
    PoiResult back;
    ASSERT_TRUE(loadPoiFile(stats, nullptr, back, err)) << err;
    ASSERT_EQ(back.range.size(), r.range.size());
    for (size_t v = 0; v < r.vars.size(); v++) {
        EXPECT_EQ(back.range[v], r.range[v]);
        for (int32_t p : ta::topK(scoreOf(back, v, ta::PoiMethod::SNR), 5, 1)) {
            EXPECT_GE(p, back.range[v].first);
            EXPECT_LT(p, back.range[v].second);
        }
    }

    // ok is constant over the traces "Only where: ok" keeps: nothing to score.
    run.targets = {"ok:bits"};
    ASSERT_TRUE(computePoi(run, 1, 64 << 20, nullptr, r, err)) << err;
    std::vector<float> s;
    EXPECT_FALSE(r.score(0, ta::PoiMethod::SNR, 2, s, err));
}

TEST(PoiGroups, ByInstruction) {
    // Spans [0,10) [10,20) [25,30); a point at 22 falls in the gap.
    const std::vector<std::pair<double, double>> spans{{0, 10}, {10, 20}, {25, 30}};
    const std::vector<PoiPoint> pts{{0, 12, 3.0f}, {1, 11, 7.0f}, {0, 19, 5.0f}, {2, 3, 4.0f}, {1, 22, 9.0f}, {1, 13, 1.0f}};
    const auto g = groupPointsBySpan(pts, spans);
    ASSERT_EQ(g.size(), 3u);
    EXPECT_EQ(g[0].span, -1);          // best score first: 9 at sample 22, in no span
    EXPECT_EQ(g[0].best, 4u);
    EXPECT_EQ(g[1].span, 1);           // four points in [10, 20), the best 7
    EXPECT_EQ(g[1].best, 1u);
    EXPECT_EQ(g[1].count, 4);
    EXPECT_EQ(g[1].vars, (std::vector<size_t>{1, 0}));
    EXPECT_EQ(g[2].span, 0);
    EXPECT_EQ(g[2].count, 1);
    EXPECT_TRUE(groupPointsBySpan({}, spans).empty());
    EXPECT_EQ(groupPointsBySpan(pts, {}).size(), 1u);   // no strip: one group of everything
}

