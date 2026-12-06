// The instruction timeline module's core: reading sca-sim-trace's CSV and
// mapping cycles to samples.

#include <gtest/gtest.h>
#include "instr_timeline.h"

#include "npz.h"

#include <QDir>
#include <QFile>
#include <QJsonArray>
#include <QTemporaryDir>

#include <cmath>
#include <cstdlib>
#include <map>
#include <random>
#include <set>

namespace {

QString writeFile(const QTemporaryDir& dir, const QByteArray& text) {
    const QString path = dir.filePath("t.timeline.csv");
    QFile f(path);
    EXPECT_TRUE(f.open(QIODevice::WriteOnly));
    f.write(text);
    return path;
}

const QByteArray kSample =
    "# scasim-timeline 1\n"
    "# {\"format\":\"scasim-timeline\",\"version\":1,\"entry\":\"f\",\"cycles\":9}\n"
    "index,cycle,cycles,pc,mnemonic,operands,function,call,file,line\n"
    "0,0,3,0x00400010,push.w,\"{r4, r5, lr}\",f,0,src/f.c,12\n"
    "1,3,1,0x00400014,umaal,\"r0, r1, r2, r3\",f,0,src/f.c,13\n"
    "2,4,2,0x00400018,bl,0x400100,f,0,src/f.c,13\n"
    "3,6,2,0x00400100,str.w,\"r0, [r1, #4]\",g,0,,\n"
    "4,8,1,0x0040001c,eor.w,\"r0, r0, r1\",f,0,src/f.c,14\n";

}  // namespace

TEST(InstrTimeline, ReadsRowsAndMeta) {
    QTemporaryDir dir;
    InstrTimeline t;
    QString err;
    ASSERT_TRUE(loadTimeline(writeFile(dir, kSample), t, err)) << err.toStdString();
    ASSERT_EQ(t.rows.size(), 5u);
    EXPECT_EQ(t.total_cycles, 9);
    EXPECT_EQ(t.meta.value("entry").toString(), "f");
    EXPECT_EQ(t.str(t.rows[0].operands), "{r4, r5, lr}");   // commas inside quotes
    EXPECT_EQ(t.rows[1].pc, 0x00400014u);
    EXPECT_EQ(t.str(t.rows[3].function), "g");
    EXPECT_EQ(t.rows[3].line, 0);
    EXPECT_EQ(t.str(t.rows[4].file), "src/f.c");
    EXPECT_EQ(t.rows[1].kind, InstrKind::Multiply);
    EXPECT_EQ(t.rows[0].kind, InstrKind::Store);
    EXPECT_EQ(t.rows[2].kind, InstrKind::Branch);
}

TEST(InstrTimeline, RowAtCycleAndFunctionRuns) {
    QTemporaryDir dir;
    InstrTimeline t;
    QString err;
    ASSERT_TRUE(loadTimeline(writeFile(dir, kSample), t, err));
    EXPECT_EQ(t.rowAtCycle(0), 0);
    EXPECT_EQ(t.rowAtCycle(2.9), 0);
    EXPECT_EQ(t.rowAtCycle(3), 1);
    EXPECT_EQ(t.rowAtCycle(8.5), 4);
    EXPECT_EQ(t.rowAtCycle(9), -1);
    EXPECT_EQ(t.rowAtCycle(-1), -1);
    const auto runs = t.functionRuns();   // f, g, then f again after the return
    ASSERT_EQ(runs.size(), 3u);
    EXPECT_EQ(runs[0], std::make_pair(0, 3));
    EXPECT_EQ(runs[1], std::make_pair(3, 4));
    EXPECT_EQ(runs[2], std::make_pair(4, 5));
}

TEST(InstrTimeline, RefusesOtherFiles) {
    QTemporaryDir dir;
    InstrTimeline t;
    QString err;
    EXPECT_FALSE(loadTimeline(writeFile(dir, "a,b,c\n1,2,3\n"), t, err));
    EXPECT_FALSE(err.isEmpty());
    EXPECT_FALSE(loadTimeline(writeFile(dir, "cycle,cycles,mnemonic\n5,1,nop\n2,1,nop\n"), t, err));
    EXPECT_FALSE(loadTimeline(dir.filePath("missing.csv"), t, err));
}

TEST(InstrTimeline, Classifies) {
    EXPECT_EQ(classifyMnemonic("ldr.w"), InstrKind::Load);
    EXPECT_EQ(classifyMnemonic("pop"), InstrKind::Load);
    EXPECT_EQ(classifyMnemonic("stm"), InstrKind::Store);
    EXPECT_EQ(classifyMnemonic("bne"), InstrKind::Branch);
    EXPECT_EQ(classifyMnemonic("bic"), InstrKind::Alu);
    EXPECT_EQ(classifyMnemonic("mla"), InstrKind::Multiply);
    EXPECT_EQ(classifyMnemonic("nop"), InstrKind::Other);
}

TEST(TimelineMap, LinearWithoutAnchors) {
    TimelineMap m;
    m.samples_per_cycle = 84.87;
    m.origin = 11270;
    EXPECT_DOUBLE_EQ(m.sampleOf(0), 11270);
    EXPECT_DOUBLE_EQ(m.sampleOf(10), 11270 + 848.7);
    EXPECT_NEAR(m.cycleOf(m.sampleOf(123.5)), 123.5, 1e-9);
}

TEST(TimelineMap, OneAnchorShifts) {
    TimelineMap m;
    m.samples_per_cycle = 10;
    m.origin = 0;
    ASSERT_TRUE(m.addAnchor(5, 100));
    EXPECT_DOUBLE_EQ(m.sampleOf(5), 100);
    EXPECT_DOUBLE_EQ(m.sampleOf(7), 120);
    EXPECT_DOUBLE_EQ(m.cycleOf(80), 3);
}

TEST(TimelineMap, AnchorsStretchBetweenAndKeepTheNearestSlopeOutside) {
    TimelineMap m;
    m.samples_per_cycle = 10;
    ASSERT_TRUE(m.addAnchor(0, 1000));
    ASSERT_TRUE(m.addAnchor(100, 2100));   // 11 samples a cycle here
    ASSERT_TRUE(m.addAnchor(200, 3100));   // 10 here
    EXPECT_DOUBLE_EQ(m.sampleOf(50), 1550);
    EXPECT_DOUBLE_EQ(m.sampleOf(150), 2600);
    EXPECT_DOUBLE_EQ(m.sampleOf(-10), 890);    // first segment's slope
    EXPECT_DOUBLE_EQ(m.sampleOf(210), 3200);   // last segment's slope
    for (double c : {-10.0, 0.0, 37.0, 100.0, 180.5, 250.0}) EXPECT_NEAR(m.cycleOf(m.sampleOf(c)), c, 1e-9);
}

TEST(TimelineMap, AnchorsMustKeepOrder) {
    TimelineMap m;
    ASSERT_TRUE(m.addAnchor(0, 1000));
    ASSERT_TRUE(m.addAnchor(100, 2000));
    EXPECT_FALSE(m.addAnchor(50, 2500));   // would run backwards
    EXPECT_EQ(m.anchors.size(), 2u);
    EXPECT_TRUE(m.addAnchor(100, 2200));   // moving one is fine
    EXPECT_EQ(m.anchors.size(), 2u);
    EXPECT_DOUBLE_EQ(m.sampleOf(100), 2200);
}

namespace {

void writeBytes(const QString& path, const QByteArray& b) {
    QFile f(path);
    ASSERT_TRUE(f.open(QIODevice::WriteOnly));
    f.write(b);
}

// A uint8 (n, 32) point.npy inside labels.npz.
void writeLabels(const QString& path, int n) {
    QByteArray hdr = "{'descr': '|u1', 'fortran_order': False, 'shape': (" + QByteArray::number(n) + ", 32), }";
    while ((10 + hdr.size() + 1) % 64) hdr += ' ';
    hdr += '\n';
    QByteArray npy("\x93NUMPY\x01\x00", 8);
    npy += char(hdr.size() & 0xff);
    npy += char(hdr.size() >> 8);
    npy += hdr;
    for (int i = 0; i < n * 32; i++) npy += char(i);
    QString err;
    ASSERT_TRUE(saveNpz(path, {{"point.npy", std::vector<uint8_t>(npy.begin(), npy.end())}}, err))
        << err.toStdString();
}

// A minimal ELF32 LE with one PT_LOAD segment of `data` loaded at `paddr`.
QByteArray tinyElf(const QByteArray& data, uint32_t paddr) {
    QByteArray e(52 + 32, '\0');
    auto put16 = [&e](int o, uint32_t v) { e[o] = char(v); e[o + 1] = char(v >> 8); };
    auto put32 = [&](int o, uint32_t v) { put16(o, v & 0xffff); put16(o + 2, v >> 16); };
    e[0] = 0x7f; e[1] = 'E'; e[2] = 'L'; e[3] = 'F'; e[4] = 1; e[5] = 1; e[6] = 1;
    put32(0x1c, 52);       // e_phoff
    put16(0x2a, 32);       // e_phentsize
    put16(0x2c, 1);        // e_phnum
    put32(52, 1);          // PT_LOAD
    put32(52 + 4, 84);     // p_offset
    put32(52 + 8, 0x20000000);   // p_vaddr (RAM; loaded from flash)
    put32(52 + 12, paddr);       // p_paddr
    put32(52 + 16, static_cast<uint32_t>(data.size()));
    return e + data;
}

QByteArray hexRecord(int type, uint16_t addr, const QByteArray& data) {
    QByteArray r;
    r += char(data.size()); r += char(addr >> 8); r += char(addr); r += char(type); r += data;
    uint8_t sum = 0;
    for (char c : r) sum += static_cast<uint8_t>(c);
    r += char(-sum);
    return ":" + r.toHex().toUpper() + "\n";
}

}  // namespace

TEST(CaptureSetup, ReadsAPicoCaptureFolder) {
    QTemporaryDir root;
    QDir(root.path()).mkpath("out/cap");
    const QString dir = root.filePath("out/cap");
    writeBytes(dir + "/meta.json", R"({"region":"ladder64","iter_first":62,"iter_last":60,)"
                                   R"("presamples":10000,"sample_rate":625e6,"platform":"CW308_SAM4S"})");
    writeLabels(dir + "/labels.npz", 3);
    writeBytes(root.filePath("other.hex"), ":00000001FF\n");
    writeBytes(root.filePath("fw-CW308_SAM4S.hex"), ":00000001FF\n");
    CaptureSetup c;
    QString err;
    ASSERT_TRUE(readCaptureSetup(dir + "/traces.npy", c, err)) << err.toStdString();
    EXPECT_EQ(c.function, "crypto_scalarmult_curve25519");
    EXPECT_EQ(c.window, "gate");
    EXPECT_EQ(c.args, "--buf 32 --buf 000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f "
                      "--set g_sca_trig_region=5:1 --set g_sca_trig_first=62:2 --set g_sca_trig_last=60:2");
    EXPECT_DOUBLE_EQ(c.origin, 10000);
    EXPECT_DOUBLE_EQ(c.rate_msps, 625);
    EXPECT_EQ(c.iter_first, 62);
    EXPECT_EQ(c.iter_last, 60);
    EXPECT_EQ(c.hex, QFileInfo(root.filePath("fw-CW308_SAM4S.hex")).absoluteFilePath());   // two up, named for the platform
}

TEST(CaptureSetup, WithoutIterationsOrLabels) {
    QTemporaryDir dir;
    writeBytes(dir.filePath("meta.json"), R"({"region":"full"})");
    CaptureSetup c;
    QString err;
    ASSERT_TRUE(readCaptureSetup(dir.path(), c, err));
    EXPECT_EQ(c.args, "--buf 32 --buf 32 --set g_sca_trig_region=1:1");
    EXPECT_TRUE(std::isnan(c.origin));
    EXPECT_EQ(c.iter_first, -1);
}

TEST(CaptureSetup, ReplaysATraceWhenTheEmulatorCan) {
    QTemporaryDir dir;
    writeBytes(dir.filePath("meta.json"), R"({"region":"ladder64","iter_first":62,"iter_last":60,"presamples":10000})");
    writeLabels(dir.filePath("labels.npz"), 3);
    CaptureSetup c;
    QString err;
    ASSERT_TRUE(readCaptureSetup(dir.path(), c, err, true)) << err.toStdString();
    EXPECT_EQ(c.args, "--capture " + QDir(dir.path()).absolutePath());   // no --buf/--set: it reads the folder itself
    EXPECT_EQ(c.function, "crypto_scalarmult_curve25519");
    EXPECT_EQ(c.window, "gate");
    EXPECT_EQ(c.iter_first, 62);
    EXPECT_TRUE(c.summary.contains("replaying")) << c.summary.toStdString();

    // A base-point capture runs the other entry; 'full' is the whole call (the firmware never raises it itself).
    writeBytes(dir.filePath("meta.json"), R"({"region":"full","point_mode":"base"})");
    ASSERT_TRUE(readCaptureSetup(dir.path(), c, err, true));
    EXPECT_EQ(c.function, "crypto_scalarmult_base_curve25519");
    EXPECT_EQ(c.window, "call");
}

TEST(CaptureSetup, TraceArgument) {
    EXPECT_EQ(traceArg("--capture /d"), -1);
    EXPECT_EQ(traceArg("--capture /d --trace 7"), 7);
    EXPECT_EQ(traceArg("--trace=3 --capture /d --trace 9"), 9);
    EXPECT_EQ(traceArg("--capture /d --trace x"), -1);
    EXPECT_EQ(traceArg("--capture /d --traces 4"), -1);
    EXPECT_EQ(withTraceArg("--capture \"/my d\"", 5), "--capture \"/my d\" --trace 5");
    EXPECT_EQ(withTraceArg("--capture /d --trace 5 --max-replay 9", 12), "--capture /d --max-replay 9 --trace 12");
    EXPECT_EQ(withTraceArg("--trace=5 --capture /d", -1), "--capture /d");
    EXPECT_EQ(withTraceArg("--buf 32 --set a=1:1", 4), "--buf 32 --set a=1:1");   // not a replay
}

TEST(CaptureSetup, RefusesOtherFolders) {
    QTemporaryDir dir;
    CaptureSetup c;
    QString err;
    EXPECT_FALSE(readCaptureSetup(dir.path(), c, err));
    writeBytes(dir.filePath("meta.json"), R"({"region":"nonsense"})");
    EXPECT_FALSE(readCaptureSetup(dir.path(), c, err));
    EXPECT_FALSE(err.isEmpty());
}

TEST(ElfMatchesHex, ComparesLoadedBytes) {
    QTemporaryDir dir;
    const QByteArray code = QByteArray::fromHex("f81500208540400081404000bc");
    writeBytes(dir.filePath("a.elf"), tinyElf(code, 0x00400000));
    writeBytes(dir.filePath("b.elf"), tinyElf(QByteArray::fromHex("f81500208540400081404000bd"), 0x00400000));
    writeBytes(dir.filePath("c.elf"), tinyElf(code, 0x00500000));
    writeBytes(dir.filePath("fw.hex"), hexRecord(4, 0, QByteArray::fromHex("0040")) + hexRecord(0, 0, code.left(8)) +
                                           hexRecord(0, 8, code.mid(8)) + hexRecord(1, 0, {}));
    EXPECT_TRUE(elfMatchesHex(dir.filePath("a.elf"), dir.filePath("fw.hex")));
    EXPECT_FALSE(elfMatchesHex(dir.filePath("b.elf"), dir.filePath("fw.hex")));   // one byte differs
    EXPECT_FALSE(elfMatchesHex(dir.filePath("c.elf"), dir.filePath("fw.hex")));   // elsewhere
    EXPECT_FALSE(elfMatchesHex(dir.filePath("fw.hex"), dir.filePath("fw.hex")));
    // On a real build, when given: TIMELINE_ELF / TIMELINE_HEX.
    if (const char* elf = std::getenv("TIMELINE_ELF"))
        EXPECT_TRUE(elfMatchesHex(elf, std::getenv("TIMELINE_HEX")));
}

TEST(CaptureSetup, DoesNotGuessBetweenFirmwareFiles) {
    QTemporaryDir root;
    writeBytes(root.filePath("meta.json"), R"({"region":"ladder","platform":"CW308_SAM4S"})");
    writeBytes(root.filePath("a-CW308_SAM4S.hex"), ":00000001FF\n");
    writeBytes(root.filePath("b-CW308_SAM4S.hex"), ":00000001FF\n");
    CaptureSetup c;
    QString err;
    ASSERT_TRUE(readCaptureSetup(root.path(), c, err));
    EXPECT_TRUE(c.hex.isEmpty());
    EXPECT_TRUE(c.hex_note.contains("Several")) << c.hex_note.toStdString();

    // A named file that is gone isn't replaced by whatever is there.
    writeBytes(root.filePath("meta.json"), R"({"region":"ladder","platform":"CW308_SAM4S","firmware_hex":"gone.hex"})");
    ASSERT_TRUE(readCaptureSetup(root.path(), c, err));
    EXPECT_TRUE(c.hex.isEmpty());
    EXPECT_TRUE(c.hex_note.contains("gone.hex"));
}

// --- Scoring and ranking ---

namespace {

// A timeline built in memory: rows (cycle, cycles, pc, function, call, line).
struct RowSpec { int64_t cycle; int32_t cycles; uint32_t pc; const char* fn; int32_t call; int32_t line; };
InstrTimeline makeTimeline(const std::vector<RowSpec>& rs) {
    InstrTimeline t;
    t.strings = {QString(), "nop", "f.c"};
    for (const auto& r : rs) {
        InstrTimeline::Row row;
        row.cycle = r.cycle;
        row.cycles = r.cycles;
        row.pc = r.pc;
        row.mnemonic = 1;
        row.call = r.call;
        row.line = r.line;
        row.file = r.line > 0 ? 2 : 0;
        const QString fn = QString::fromLatin1(r.fn);
        auto it = std::find(t.strings.begin(), t.strings.end(), fn);
        row.function = static_cast<uint32_t>(it - t.strings.begin());
        if (it == t.strings.end()) t.strings.push_back(fn);
        t.rows.push_back(row);
    }
    t.total_cycles = t.rows.back().cycle + t.rows.back().cycles;
    return t;
}

TimelineMap mapR(double r, double origin = 0) {
    TimelineMap m;
    m.samples_per_cycle = r;
    m.origin = origin;
    return m;
}

// Three iterations of 4 instructions at pcs A, B, C, D; "step" is called once per iteration.
InstrTimeline threeIterations() {
    std::vector<RowSpec> rs;
    for (int k = 0; k < 3; k++)
        for (int j = 0; j < 4; j++)
            rs.push_back({k * 4 + j, 1, 0x100u + 4u * static_cast<uint32_t>(j), "step", k, j == 3 ? 0 : 10 + j});
    return makeTimeline(rs);
}

}  // namespace

TEST(InstrTimeline, StepRow) {
    // Runs: f#0 rows 0-2, g#0 row 3, f#1 rows 4-6 (f called again: another run).
    const InstrTimeline t = makeTimeline({{0, 1, 0, "f", 0, 0}, {1, 1, 0, "f", 0, 0}, {2, 1, 0, "f", 0, 0},
                                          {3, 1, 0, "g", 0, 0},
                                          {4, 1, 0, "f", 1, 0}, {5, 1, 0, "f", 1, 0}, {6, 1, 0, "f", 1, 0}});
    EXPECT_EQ(t.stepRow(2, 1, false), 3);
    EXPECT_EQ(t.stepRow(0, -1, false), 0);    // clamped at both ends
    EXPECT_EQ(t.stepRow(6, 1, false), 6);
    EXPECT_EQ(t.stepRow(1, 1, true), 3);      // from mid-run to the next run's start
    EXPECT_EQ(t.stepRow(3, 1, true), 4);
    EXPECT_EQ(t.stepRow(5, -1, true), 3);     // back: the previous run, not this one's start
    EXPECT_EQ(t.stepRow(3, -1, true), 0);
    EXPECT_EQ(t.stepRow(1, -1, true), 0);     // no run before the first: stays at its start
    EXPECT_EQ(t.stepRow(5, 1, true), 4);      // none after the last: its start
    EXPECT_EQ(t.stepRow(-1, 1, false), 0);    // nothing selected yet
    EXPECT_EQ(t.stepRow(-1, -1, true), 6);
    EXPECT_EQ(InstrTimeline().stepRow(0, 1, false), -1);
}

TEST(ScoreRows, EachSampleGoesToOneInstruction) {
    const InstrTimeline t = makeTimeline({{0, 1, 0x10, "f", 0, 0}, {1, 1, 0x12, "f", 0, 0}});
    std::vector<float> curve(8, 0.f);
    curve[4] = 9.f;   // R = 4: the first sample of cycle 1
    RowScores s = scoreRows(t, mapR(4), curve.data(), 8, 0, 0);
    EXPECT_FLOAT_EQ(s.score[1], 9.f);
    EXPECT_FLOAT_EQ(s.score[0], 0.f);
    EXPECT_EQ(s.peak[1], 4);
    s = scoreRows(t, mapR(4), curve.data(), 8, 0, 1);   // a cycle's lag: it was the first instruction
    EXPECT_FLOAT_EQ(s.score[0], 9.f);
    EXPECT_EQ(s.peak[0], 4);
    EXPECT_TRUE(std::isnan(s.score[1]));   // its samples are past the curve now
}

TEST(ScoreRows, OnlyTheOverlapAndFiniteValues) {
    const InstrTimeline t = makeTimeline({{0, 2, 0x10, "f", 0, 0}, {2, 2, 0x12, "f", 0, 0}, {4, 2, 0x14, "f", 0, 0}});
    // R = 10, cycle 0 at raw sample 1000; the curve holds raw samples 1025..1044.
    std::vector<float> curve(20, 1.f);
    curve[2] = -7.f;                                       // raw 1027, row 1
    curve[3] = std::numeric_limits<float>::quiet_NaN();    // ignored
    const RowScores s = scoreRows(t, mapR(10, 1000), curve.data(), 20, 1025, 0);
    EXPECT_TRUE(std::isnan(s.score[0]));
    EXPECT_EQ(s.peak[0], -1);
    EXPECT_FLOAT_EQ(s.score[1], 7.f);
    EXPECT_EQ(s.peak[1], 1027);
    EXPECT_FLOAT_EQ(s.score[2], 1.f);
    std::vector<float> nan_only(20, std::numeric_limits<float>::quiet_NaN());
    const RowScores z = scoreRows(t, mapR(10, 1000), nan_only.data(), 20, 1025, 0);
    EXPECT_EQ(z.peak[1], -1);
}

TEST(RankGroups, ByAddressAcrossIterations) {
    const InstrTimeline t = threeIterations();
    std::vector<float> curve(12 * 2, 0.f);
    curve[(4 + 1) * 2] = 8.f;   // iteration 1, pc 0x104 (R = 2)
    const RowScores s = scoreRows(t, mapR(2), curve.data(), static_cast<int64_t>(curve.size()), 0, 0);
    const uint32_t step = guessPeriodFunction(t, 3);
    ASSERT_NE(step, 0u);
    const std::vector<int> iter = iterationOfRows(t, step, false);
    EXPECT_EQ(iter[0], 0);
    EXPECT_EQ(iter[5], 1);
    EXPECT_EQ(iter[11], 2);
    EXPECT_EQ(iterationHeads(iter), (std::vector<int>{0, 4, 8}));

    const auto g = rankGroups(t, s, RankBy::Pc, iter, 3, 4.5f);
    ASSERT_EQ(g.size(), 4u);
    EXPECT_FLOAT_EQ(g[0].best, 8.f);
    EXPECT_EQ(g[0].best_row, 5);
    EXPECT_EQ(g[0].peak, 10);
    EXPECT_EQ(g[0].runs, 3);
    EXPECT_EQ(g[0].above, 1);
    ASSERT_EQ(g[0].per_iter.size(), 3u);
    EXPECT_FLOAT_EQ(g[0].per_iter[0], 0.f);
    EXPECT_FLOAT_EQ(g[0].per_iter[1], 8.f);
    EXPECT_FLOAT_EQ(g[0].per_iter[2], 0.f);

    EXPECT_EQ(rankGroups(t, s, RankBy::Execution, iter, 3, 4.5f).size(), 12u);
    EXPECT_EQ(rankGroups(t, s, RankBy::Function, iter, 3, 4.5f).size(), 1u);
    // Lines 10, 11, 12, and pc 0x10c for the rows without one.
    EXPECT_EQ(rankGroups(t, s, RankBy::SourceLine, iter, 3, 4.5f).size(), 4u);
}

TEST(RankGroups, WithoutAddressesByAddressIsByRun) {
    InstrTimeline t = threeIterations();
    for (auto& r : t.rows) { r.pc = 0; r.line = 0; }
    std::vector<float> curve(24, 1.f);
    const RowScores s = scoreRows(t, mapR(2), curve.data(), 24, 0, 0);
    EXPECT_EQ(rankGroups(t, s, RankBy::Pc, {}, 0, 4.5f).size(), 12u);
    EXPECT_EQ(rankGroups(t, s, RankBy::SourceLine, {}, 0, 4.5f).size(), 12u);
}

TEST(Iterations, GuessAndPrologue) {
    // Three iterations: "mask" (a cswap), then "step" with "helper" called inside it.
    std::vector<RowSpec> rs;
    for (int k = 0; k < 3; k++) {
        rs.push_back({k * 15 + 0, 5, 0x10, "mask", k, 0});
        rs.push_back({k * 15 + 5, 2, 0x20, "step", k, 0});
        rs.push_back({k * 15 + 7, 3, 0x30, "helper", k, 0});
        rs.push_back({k * 15 + 10, 5, 0x24, "step", k, 0});
    }
    const InstrTimeline t = makeTimeline(rs);
    const uint32_t step = guessPeriodFunction(t, 3);   // all three have 3 calls; step's cover the most
    EXPECT_EQ(t.str(step), "step");
    EXPECT_EQ(guessPeriodFunction(t, 2), 0u);
    const std::vector<int> iter = iterationOfRows(t, step, false);
    EXPECT_EQ(iter[0], -1);   // before the first step: the prologue
    EXPECT_EQ(iter[1], 0);
    EXPECT_EQ(iter[3], 0);    // back in step after the helper: the same call
    EXPECT_EQ(iter[4], 0);    // iteration 1's mask, counted with iteration 0
    EXPECT_EQ(iter[5], 1);
    // A gated window opens where an iteration starts: each mask counts with its own step.
    const std::vector<int> gated = iterationOfRows(t, step, true);
    EXPECT_EQ(gated, (std::vector<int>{0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2}));
    EXPECT_EQ(iterationOfRows(t, 0, false), std::vector<int>(t.rows.size(), -1));

    // Two functions with 3 calls covering the same cycles: no guess.
    const InstrTimeline tie = makeTimeline({{0, 2, 0x10, "a", 0, 0}, {2, 2, 0x20, "b", 0, 0},
                                            {4, 2, 0x10, "a", 1, 0}, {6, 2, 0x20, "b", 1, 0},
                                            {8, 2, 0x10, "a", 2, 0}, {10, 2, 0x20, "b", 2, 0}});
    EXPECT_EQ(guessPeriodFunction(tie, 3), 0u);
}

TEST(Iterations, FromTheTimelineMeta) {
    InstrTimeline t = threeIterations();
    int first = -1, last = -1;
    EXPECT_FALSE(timelineIterations(t, first, last));
    t.meta["set"] = QJsonArray{"g_sca_trig_region=5:1", "g_sca_trig_first=62:2", "g_sca_trig_last=60:2"};
    ASSERT_TRUE(timelineIterations(t, first, last));
    EXPECT_EQ(first, 62);
    EXPECT_EQ(last, 60);
}

// --- Checks ---

TEST(CheckTimeline, Build) {
    QTemporaryDir dir;
    writeBytes(dir.filePath("fw.elf"), "firmware bytes");
    InstrTimeline t = threeIterations();
    t.meta["elf_sha256"] = fileSha256(dir.filePath("fw.elf"));
    EXPECT_EQ(t.meta["elf_sha256"].toString().size(), 64);
    EXPECT_TRUE(checkTimeline(t, fileSha256(dir.filePath("fw.elf")), {}, {}, {}, mapR(1), 0, 0).isEmpty());
    writeBytes(dir.filePath("fw.elf"), "firmware bytez");
    EXPECT_EQ(checkTimeline(t, fileSha256(dir.filePath("fw.elf")), {}, {}, {}, mapR(1), 0, 0).size(), 1);
    EXPECT_TRUE(fileSha256(dir.filePath("missing")).isEmpty());
}

TEST(CheckTimeline, SetsArgumentsAndWindow) {
    InstrTimeline t = threeIterations();
    t.meta["entry"] = "crypto_scalarmult_curve25519";
    t.meta["set"] = QJsonArray{"g_sca_trig_region=5:1", "g_sca_trig_first=61:2"};
    t.meta["args"] = QJsonArray{QString(64, '0'), "A302"};
    t.meta["gated"] = true;
    const QString ok = "--buf 32 --buf a302 --set g_sca_trig_first=61:2 --set g_sca_trig_region=0x5:1";
    EXPECT_TRUE(checkTimeline(t, {}, "crypto_scalarmult_curve25519", ok, "gate", mapR(1), 0, 0).isEmpty());

    QStringList w = checkTimeline(t, {}, "crypto_scalarmult_curve25519",
                                  "--buf 32 --buf a302 --set g_sca_trig_region=5:1 --set g_sca_trig_first=62:2",
                                  "gate", mapR(1), 0, 0);
    ASSERT_EQ(w.size(), 1);
    EXPECT_TRUE(w[0].contains("g_sca_trig_first: timeline 61, here 62")) << w[0].toStdString();

    w = checkTimeline(t, {}, "crypto_scalarmult_curve25519",
                      "--buf 32 --buf 32 --set g_sca_trig_region=5:1 --set g_sca_trig_first=61:2", "gate", mapR(1), 0, 0);
    ASSERT_EQ(w.size(), 1);
    EXPECT_TRUE(w[0].contains("Argument 2")) << w[0].toStdString();

    EXPECT_EQ(checkTimeline(t, {}, "fe25519_mul", ok, "trigger", mapR(1), 0, 0).size(), 2);   // entry, window

    InstrTimeline u = threeIterations();
    u.meta["args"] = QJsonArray{16, "00"};
    EXPECT_TRUE(checkTimeline(u, {}, {}, "--buf 1 --arg 0x10", {}, mapR(1), 0, 0).isEmpty());   // ints first
}

TEST(CheckTimeline, ReplayedTrace) {
    QTemporaryDir cap, other;
    InstrTimeline t = threeIterations();
    t.meta["replay"] = QJsonObject{{"capture", cap.path()}, {"trace", 2}, {"first", 62}, {"last", 60},
                                   {"runs", 3}, {"match", true},
                                   {"labels", QJsonObject{{"s_prep", true}, {"r_prep", true}}}};
    EXPECT_TRUE(checkTimeline(t, {}, {}, "--capture " + cap.path(), {}, mapR(1), 0, 0).isEmpty());
    EXPECT_TRUE(checkTimeline(t, {}, {}, "--capture " + cap.path() + "/ --trace 2", {}, mapR(1), 0, 0).isEmpty());

    QStringList w = checkTimeline(t, {}, {}, "--capture " + other.path(), {}, mapR(1), 0, 0);
    ASSERT_EQ(w.size(), 1);
    EXPECT_TRUE(w[0].contains(other.path())) << w[0].toStdString();
    w = checkTimeline(t, {}, {}, "--capture " + cap.path() + " --trace 0", {}, mapR(1), 0, 0);
    ASSERT_EQ(w.size(), 1);
    EXPECT_TRUE(w[0].contains("trace 2")) << w[0].toStdString();
    EXPECT_EQ(replaySummary(t), "Trace 2 replayed (3 runs): the firmware's labels match the capture's.");

    QJsonObject r = t.meta["replay"].toObject();
    r["match"] = false;
    r["labels"] = QJsonObject{{"s_prep", true}, {"r_prep", false}};
    t.meta["replay"] = r;
    w = checkTimeline(t, {}, {}, "--capture " + cap.path(), {}, mapR(1), 0, 0);
    ASSERT_EQ(w.size(), 1);
    EXPECT_TRUE(w[0].contains("r_prep") && !w[0].contains("s_prep")) << w[0].toStdString();
    EXPECT_TRUE(replaySummary(t).contains("don't match"));

    r["match"] = QJsonValue(QJsonValue::Null);   // an ELF without g_sca_labels: nothing to compare, nothing to warn about
    t.meta["replay"] = r;
    EXPECT_TRUE(checkTimeline(t, {}, {}, {}, {}, mapR(1), 0, 0).isEmpty());
    EXPECT_TRUE(replaySummary(t).contains("unchecked"));
    EXPECT_TRUE(replaySummary(threeIterations()).isEmpty());

    // The iterations come from the replay when there is no --set.
    int first = -1, last = -1;
    ASSERT_TRUE(timelineIterations(t, first, last));
    EXPECT_EQ(first, 62);
    EXPECT_EQ(last, 60);
}

TEST(CheckTimeline, OldFilesAndPlacement) {
    InstrTimeline t = threeIterations();
    EXPECT_TRUE(checkTimeline(t, "abcd", "other", "--buf 99", "gate", mapR(1), 0, 0).isEmpty());   // no meta: no checks

    t.total_cycles = 16000;
    EXPECT_TRUE(checkTimeline(t, {}, {}, {}, {}, mapR(85, 10000), 1400000, 0).isEmpty());
    EXPECT_EQ(checkTimeline(t, {}, {}, {}, {}, mapR(85, 10000), 1000000, 0).size(), 1);
    EXPECT_EQ(checkTimeline(t, {}, {}, {}, {}, mapR(85, -50), 1400000, 0).size(), 1);

    t.meta["instructions"] = 13;
    EXPECT_EQ(checkTimeline(t, {}, {}, {}, {}, mapR(1), 0, 0).size(), 1);
}

// --- Saved mappings ---

TEST(Mapping, RoundTrip) {
    TimelineMap m = mapR(625.0 / 7.37, 10000);
    ASSERT_TRUE(m.addAnchor(1323, 122300));
    ASSERT_TRUE(m.addAnchor(6327, 547100.5));
    ASSERT_TRUE(m.addAnchor(11331, 972000));
    const QJsonObject o = mappingToJson(m, 7.37, 625);
    TimelineMap back;
    double clock = 0, rate = 0;
    QString err;
    ASSERT_TRUE(mappingFromJson(o, back, clock, rate, err)) << err.toStdString();
    EXPECT_EQ(back.origin, m.origin);
    EXPECT_EQ(back.samples_per_cycle, m.samples_per_cycle);
    EXPECT_EQ(back.anchors, m.anchors);
    EXPECT_EQ(clock, 7.37);
    EXPECT_EQ(rate, 625);

    QJsonObject bad = o;
    bad["anchors"] = QJsonArray{QJsonArray{0, 2000}, QJsonArray{100, 1000}};
    TimelineMap keep = mapR(3, 7);
    EXPECT_FALSE(mappingFromJson(bad, keep, clock, rate, err));
    EXPECT_FALSE(err.isEmpty());
    EXPECT_EQ(keep.origin, 7);
    EXPECT_TRUE(keep.anchors.empty());
    EXPECT_FALSE(mappingFromJson(QJsonObject{}, keep, clock, rate, err));
}

TEST(Mapping, KeyFollowsCaptureAndEmulation) {
    QTemporaryDir dir;
    QDir(dir.path()).mkpath("a");
    QDir(dir.path()).mkpath("b");
    InstrTimeline t = threeIterations();
    t.meta["elf_sha256"] = "ab";
    t.meta["set"] = QJsonArray{"g_sca_trig_first=62:2"};
    const QString k = mappingKey(dir.filePath("a"), t, "x.csv");
    EXPECT_EQ(k, mappingKey(dir.filePath("a") + "/", t, "y.csv"));   // the CSV path only without a hash
    EXPECT_NE(k, mappingKey(dir.filePath("b"), t, "x.csv"));
    InstrTimeline t2 = t;
    t2.meta["set"] = QJsonArray{"g_sca_trig_first=61:2"};
    EXPECT_NE(k, mappingKey(dir.filePath("a"), t2, "x.csv"));
}

TEST(Mapping, FileStoreSurvivesGarbageAndPrunes) {
    QTemporaryDir dir;
    const QString f = dir.filePath("sub/mappings.json");
    EXPECT_TRUE(loadMapping(f, "k").isEmpty());
    QDir().mkpath(dir.filePath("sub"));
    writeBytes(f, "{not json");
    EXPECT_TRUE(loadMapping(f, "k").isEmpty());
    QJsonObject m = mappingToJson(mapR(2, 5), 1, 2);
    m["saved"] = "2026-12-09T00:00:00Z";
    ASSERT_TRUE(saveMapping(f, "k", m));
    EXPECT_EQ(loadMapping(f, "k").value("origin").toDouble(), 5);
    for (int i = 0; i < 4; i++) {
        QJsonObject o = m;
        o["saved"] = QString("2026-12-0%1T00:00:00Z").arg(i + 1);
        ASSERT_TRUE(saveMapping(f, QString("old%1").arg(i), o, 3));
    }
    // The 3 most recently saved stay.
    EXPECT_FALSE(loadMapping(f, "k").isEmpty());
    EXPECT_FALSE(loadMapping(f, "old3").isEmpty());
    EXPECT_FALSE(loadMapping(f, "old2").isEmpty());
    EXPECT_TRUE(loadMapping(f, "old1").isEmpty());
    EXPECT_TRUE(loadMapping(f, "old0").isEmpty());
}

// On a real ladder64 timeline, when given (TIMELINE_CSV, emulated for 3 iterations):
// the ladder step marks them, and each iteration holds its own two masking cswaps.
TEST(Iterations, RealLadderTimeline) {
    const char* path = std::getenv("TIMELINE_CSV");
    if (!path) GTEST_SKIP() << "set TIMELINE_CSV to a ladder64 timeline";
    InstrTimeline t;
    QString err;
    ASSERT_TRUE(loadTimeline(path, t, err)) << err.toStdString();
    int first = -1, last = -1;
    ASSERT_TRUE(timelineIterations(t, first, last));
    const uint32_t fn = guessPeriodFunction(t, std::abs(first - last) + 1);
    EXPECT_EQ(t.str(fn), "curve25519_ladderstep");
    const std::vector<int> iter = iterationOfRows(t, fn, t.meta.value("gated").toBool());
    const std::vector<int> heads = iterationHeads(iter);
    ASSERT_EQ(heads.size(), static_cast<size_t>(std::abs(first - last) + 1));
    std::map<int, std::set<int32_t>> masks;   // iteration -> mask calls
    for (size_t i = 0; i < t.rows.size(); i++)
        if (t.str(t.rows[i].function) == "maskScalarBitsWithRandomAndCswap") masks[iter[i]].insert(t.rows[i].call);
    for (int k = 0; k < static_cast<int>(heads.size()); k++) EXPECT_EQ(masks[k].size(), 2u) << "iteration " << k;
}

// --- Fitting the iterations ---

namespace {

// A curve of n samples holding one random pattern at each of `at`, with noise.
std::vector<float> repeatedPattern(int64_t n, const std::vector<int64_t>& at, int64_t len, double noise,
                                   unsigned seed = 1) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<float> pattern(static_cast<size_t>(len));
    for (float& v : pattern) v = g(rng);
    std::vector<float> ref(static_cast<size_t>(n));
    for (float& v : ref) v = static_cast<float>(noise) * g(rng);
    for (int64_t a : at)
        for (int64_t i = 0; i < len && a + i < n; i++) ref[static_cast<size_t>(a + i)] += pattern[static_cast<size_t>(i)];
    return ref;
}

}  // namespace

TEST(FitRepeats, FindsTheDriftedIterations) {
    // Heads at cycles 100, 1100, 2100; R = 4 puts them at 400, 4400, 8400, but
    // the device runs 3 % slower: 400, 4520, 8640.
    const std::vector<float> ref = repeatedPattern(12000, {400, 4520, 8640}, 3000, 0.3);
    const TimelineMap m = mapR(4);
    const auto fits = fitRepeats(ref.data(), 12000, 0, m, {100, 1100, 2100}, 500);
    ASSERT_EQ(fits.size(), 2u);
    EXPECT_NEAR(fits[0].sample, 4520, 1);
    EXPECT_NEAR(fits[1].sample, 8640, 1);
    EXPECT_DOUBLE_EQ(fits[0].predicted, 4400);
    for (const auto& f : fits) {
        EXPECT_GT(f.ncc, 0.8);
        EXPECT_TRUE(acceptFit(f));
    }
    // Pinned through addAnchor, they keep the map running forwards.
    TimelineMap pinned = m;
    ASSERT_TRUE(pinned.addAnchor(100, m.sampleOf(100)));
    for (const auto& f : fits) ASSERT_TRUE(pinned.addAnchor(f.cycle, f.sample));
    EXPECT_NEAR(pinned.sampleOf(1600), (4520 + 8640) / 2.0, 1);
}

TEST(FitRepeats, NoiseIsNotAMatch) {
    std::mt19937 rng(7);
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<float> ref(12000);
    for (float& v : ref) v = g(rng);
    const auto fits = fitRepeats(ref.data(), 12000, 0, mapR(4), {100, 1100, 2100}, 500);
    ASSERT_EQ(fits.size(), 2u);
    for (const auto& f : fits) {
        EXPECT_LT(f.ncc, 0.3);
        EXPECT_FALSE(acceptFit(f));
    }
}

TEST(FitRepeats, EdgesFlatTemplatesAndFineClocks) {
    const std::vector<float> ref = repeatedPattern(6000, {400, 4520}, 1500, 0.3);
    // The third head's window is past the end of the curve: skipped, nothing read out of it.
    const auto fits = fitRepeats(ref.data(), 6000, 0, mapR(4), {100, 1100, 2100}, 300);
    ASSERT_EQ(fits.size(), 2u);
    EXPECT_NEAR(fits[0].sample, 4520, 1);
    EXPECT_TRUE(std::isnan(fits[1].sample));
    EXPECT_FALSE(acceptFit(fits[1]));
    // A template off the curve: nothing found.
    EXPECT_TRUE(std::isnan(fitRepeats(ref.data(), 6000, 0, mapR(4, 6000), {100, 1100}, 300)[0].sample));

    const std::vector<float> flat(6000, 1.f);
    const auto f = fitRepeats(flat.data(), 6000, 0, mapR(4), {100, 1100}, 300);
    ASSERT_EQ(f.size(), 1u);
    EXPECT_EQ(f[0].ncc, 0);
    EXPECT_FALSE(acceptFit(f[0]));

    // Fewer than 4 samples a cycle: no block means (d = 1), still found. R = 2: 200, 2260.
    const std::vector<float> slow = repeatedPattern(6000, {200, 2260}, 1500, 0.3);
    const auto s = fitRepeats(slow.data(), 6000, 0, mapR(2), {100, 1100}, 300);
    ASSERT_EQ(s.size(), 1u);
    EXPECT_NEAR(s[0].sample, 2260, 1);

    // With a raw offset: the curve starts at raw sample 1000.
    const auto o = fitRepeats(ref.data(), 6000, 1000, mapR(4, 1000), {100, 1100}, 300);
    EXPECT_NEAR(o[0].sample, 5520, 1);
}

TEST(FitRepeats, CallStarts) {
    const InstrTimeline t = threeIterations();
    EXPECT_EQ(callStartCycles(t, guessPeriodFunction(t, 3)), (std::vector<int64_t>{0, 4, 8}));
    EXPECT_TRUE(callStartCycles(t, 0).empty());
}
