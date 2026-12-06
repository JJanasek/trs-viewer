// The Points of Interest module's core: the GUI's statistics must be the
// CLI's (`trs-cli ta poi`), and its files the CLI's files.

#include <gtest/gtest.h>
#include "poi_result.h"

#include "align.h"
#include "npy.h"
#include "npz.h"
#include "ta/config.h"
#include "ta/dataset.h"
#include "ta/io.h"
#include "ta/run.h"
#include "ta/target.h"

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

    // A statistics file with a truncated array says what is wrong with it,
    // instead of loading (and reading past the array when scored).
    PoiResult good;
    err.clear();
    ASSERT_TRUE(computePoi(runOf(cap), 1, 64 << 20, nullptr, good, err)) << err;
    const std::string stats = tmp.filePath("s.npz").toStdString();
    ASSERT_TRUE(savePoiStats(stats, good, err)) << err;
    ta::NpzFile f;
    ASSERT_TRUE(ta::readNpz(stats, f, err)) << err;
    const std::vector<double> sq{1.0, 2.0, 3.0};
    f.entries["row_sumsq"] = buildNpy("<f8", {3}, sq.data(), sq.size() * sizeof(double));
    ta::NpzEntries e;
    for (auto& [n, b] : f.entries) e.push_back({n + ".npy", b});
    ASSERT_TRUE(ta::writeNpz(stats, e, err)) << err;
    PoiResult bad;
    EXPECT_FALSE(loadPoiFile(stats, nullptr, bad, err));
    EXPECT_NE(err.find("inconsistent"), std::string::npos) << err;

    // One without 'n' (an older trs-cli's) names the missing entry and how
    // to get a good file, not "its variables don't match its statistics".
    ASSERT_TRUE(savePoiStats(stats, good, err)) << err;
    ASSERT_TRUE(ta::readNpz(stats, f, err)) << err;
    f.entries.erase("n");
    e.clear();
    for (auto& [n, b] : f.entries) e.push_back({n + ".npy", b});
    ASSERT_TRUE(ta::writeNpz(stats, e, err)) << err;
    err.clear();
    EXPECT_FALSE(loadPoiFile(stats, nullptr, bad, err));
    EXPECT_NE(err.find("missing entry 'n'"), std::string::npos) << err;
    EXPECT_NE(err.find("save it again"), std::string::npos) << err;
    EXPECT_EQ(err.find("don't match"), std::string::npos) << err;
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

// The memory estimate comes from the tab's header without reopening the
// file, and must be what computePoi then allocates.
TEST(PoiResult, StatsBytesFromTheHeaderMatchTheJob) {
    QTemporaryDir tmp;
    const QString cap = writeCapture(tmp);
    TrsFile f;
    std::string err;
    ASSERT_TRUE(ta::openTraces({cap.toStdString()}, f, err)) << err;
    const TrsHeader& h = f.header();

    auto check = [&](const PoiRun& run) {
        std::string e;
        const int64_t need = poiStatsBytes(run, h, e);
        ASSERT_GT(need, 0) << e;
        PoiResult r;
        ASSERT_TRUE(computePoi(run, 1, 64 << 20, nullptr, r, e)) << e;
        EXPECT_EQ(need, ta::ClassStats::bytes(r.vars, r.L));
    };
    PoiRun run = runOf(cap);
    check(run);
    run.first_sample = 20;
    run.raw_ns = 100;
    check(run);
    run.targets = {"key[1]:bits@+10:+60", "key[0]:byte@200:250"};   // the hull, 30:250
    check(run);
    run = runOf(cap);
    run.pipeline = {std::make_shared<StrideResampleTransform>(4)};
    check(run);

    // Refused as the job would refuse them, before anything is read.
    run = runOf(cap);
    run.targets = {"key[1]:bits@250:310"};
    EXPECT_LT(poiStatsBytes(run, h, err), 0);
    EXPECT_NE(err.find("after the end"), std::string::npos) << err;
    run.targets = {"key[1]:bits@+10:+60"};
    run.pipeline = {std::make_shared<StrideResampleTransform>(4)};
    EXPECT_LT(poiStatsBytes(run, h, err), 0);
    EXPECT_NE(err.find("raw samples"), std::string::npos) << err;
    run = runOf(cap);
    run.require = "nope";
    EXPECT_LT(poiStatsBytes(run, h, err), 0);
    EXPECT_NE(err.find("nope"), std::string::npos) << err;
    run = runOf(cap);
    run.targets = {"nope:bits"};
    EXPECT_LT(poiStatsBytes(run, h, err), 0);
    run.targets.clear();
    EXPECT_LT(poiStatsBytes(run, h, err), 0);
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


TEST(PoiGroups, ByCodeLocationAcrossIterations) {
    // Two code locations A and B run in each of 3 iterations working on bits
    // 5, 4 and 3: spans A B | A B | A B, 10 samples each.
    const std::vector<std::pair<double, double>> spans{{0, 10}, {10, 20}, {20, 30}, {30, 40}, {40, 50}, {50, 60}};
    const uint64_t A = 0x40000000'00000100ull, B = 0x40000000'00000104ull;
    const std::vector<uint64_t> site{A, B, A, B, A, B};
    const std::vector<int16_t> iteration{0, 0, 1, 1, 2, 2};
    const std::vector<int> iteration_bit{5, 4, 3};
    const std::vector<int> var_bit{5, 4};   // x.b5, x.b4
    const std::vector<PoiPoint> pts{
        {0, 2, 9.0f},    // x.b5 at A in iteration 0 (bit 5): its own
        {1, 5, 6.0f},    // x.b4 at A in iteration 0: another bit's
        {1, 33, 7.0f},   // x.b4 at B in iteration 1 (bit 4): its own
        {0, 70, 1.0f},   // in no span
    };
    const auto g = groupPointsBySite(pts, spans, site, iteration, 3, var_bit, iteration_bit);
    ASSERT_EQ(g.size(), 3u);
    EXPECT_EQ(g[0].site, A);           // best first: 9
    EXPECT_EQ(g[0].best, 0u);
    EXPECT_EQ(g[0].best_span, 0);
    EXPECT_EQ(g[0].count, 2);
    EXPECT_EQ(g[0].vars, (std::vector<size_t>{0, 1}));
    EXPECT_EQ(g[0].var_best, (std::vector<float>{9.0f, 6.0f}));
    ASSERT_EQ(g[0].per_iter.size(), 3u);
    EXPECT_FLOAT_EQ(g[0].per_iter[0], 9.0f);
    EXPECT_TRUE(std::isnan(g[0].per_iter[1]));
    EXPECT_TRUE(std::isnan(g[0].per_iter[2]));
    EXPECT_EQ(g[0].per_iter_best[0], 0u);
    EXPECT_EQ(g[0].per_iter_best[1], SiteGroup::kNone);
    EXPECT_EQ(g[0].own_hits, 1);
    EXPECT_EQ(g[0].other_hits, 1);
    EXPECT_FALSE(g[0].peaksElsewhere());   // iteration 0's best is x.b5, its own
    EXPECT_EQ(g[1].site, B);
    EXPECT_EQ(g[1].best_span, 3);
    EXPECT_FLOAT_EQ(g[1].per_iter[1], 7.0f);
    EXPECT_EQ(g[1].own_hits, 1);
    EXPECT_EQ(g[1].other_hits, 0);
    EXPECT_EQ(g[2].site, kNoSite);
    EXPECT_EQ(g[2].best_span, -1);
    EXPECT_EQ(g[2].count, 1);

    // x.b5 seen only in iteration 1 (bit 4): it leaks outside its own iteration.
    const auto late = groupPointsBySite({{0, 25, 4.0f}}, spans, site, iteration, 3, var_bit, iteration_bit);
    ASSERT_EQ(late.size(), 1u);
    EXPECT_EQ(late[0].other_hits, 1);
    EXPECT_TRUE(late[0].peaksElsewhere());
    // Bits unknown: neither own nor other.
    const auto unk = groupPointsBySite(pts, spans, site, iteration, 3, var_bit, {});
    EXPECT_EQ(unk[0].own_hits + unk[0].other_hits, 0);
    EXPECT_FALSE(unk[0].peaksElsewhere());

    // Site and iteration of another size than the spans: each span its own
    // location, no iterations; no crash.
    const auto bad = groupPointsBySite(pts, spans, {A}, {0, 1}, 3, var_bit, iteration_bit);
    ASSERT_EQ(bad.size(), 3u);   // spans 0 and 3, and no span
    EXPECT_EQ(bad[0].site, 0u);
    EXPECT_EQ(bad[1].site, 3u);
    for (const SiteGroup& s : bad) {
        EXPECT_EQ(s.own_hits + s.other_hits, 0);
        for (const size_t b : s.per_iter_best) EXPECT_EQ(b, SiteGroup::kNone);
    }
    EXPECT_TRUE(groupPointsBySite({}, spans, site, iteration, 3, var_bit, iteration_bit).empty());
    EXPECT_EQ(spanOf(spans, 9), 0);
    EXPECT_EQ(spanOf(spans, 60), -1);
}

TEST(PoiGroups, BitIndexOfName) {
    std::string src;
    EXPECT_EQ(ta::bitIndexOfName("r_prep.b61", &src), 61);
    EXPECT_EQ(src, "r_prep");
    EXPECT_EQ(ta::bitIndexOfName("r_prep.b"), -1);
    EXPECT_EQ(ta::bitIndexOfName("r_prep"), -1);
    EXPECT_EQ(ta::bitIndexOfName("x.b12y"), -1);
    EXPECT_EQ(ta::bitIndexOfName("x.b-3"), -1);
    EXPECT_EQ(ta::bitIndexOfName("a.b2.b7"), 7);

    PoiResult r;
    r.vars.resize(3);
    r.vars[0].name = "r_prep.b61";
    r.vars[1].name = "itoh64[0]";
    r.vars[2].name = "k.b0";
    EXPECT_EQ(variableBits(r), (std::vector<int>{61, -1, 0}));
}
