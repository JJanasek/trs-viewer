// The instruction timeline module's core: reading sca-sim-trace's CSV and
// mapping cycles to samples.

#include <gtest/gtest.h>
#include "instr_timeline.h"

#include "npz.h"

#include <QDir>
#include <QFile>
#include <QJsonArray>
#include <QTemporaryDir>

#include <chrono>
#include <cmath>
#include <cstdio>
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
    // ...whose entry comes after the trigger edge: the status says so, and who moves cycle 0.
    EXPECT_TRUE(c.summary.contains("cmd_go")) << c.summary.toStdString();
    EXPECT_TRUE(c.summary.contains("measures")) << c.summary.toStdString();
    ASSERT_TRUE(readCaptureSetup(dir.path(), c, err, false));
    EXPECT_TRUE(c.summary.contains("Trigger latency")) << c.summary.toStdString();
    // A gated region raises the trigger in the crypto code itself: no note.
    writeBytes(dir.filePath("meta.json"), R"({"region":"ladder64","iter_first":62,"iter_last":60})");
    ASSERT_TRUE(readCaptureSetup(dir.path(), c, err, true));
    EXPECT_FALSE(c.summary.contains("cmd_go")) << c.summary.toStdString();
}

TEST(InstrTimeline, LeadInOfAWholeCall) {
    InstrTimeline t;
    EXPECT_EQ(leadInCycles(t), 0);   // old files: none
    t.meta["window"] = "call";
    t.meta["lead_in"] = QJsonObject{{"cycles", 75}, {"caller", "cmd_go"}};
    EXPECT_EQ(leadInCycles(t), 75);
    t.meta["window"] = "trigger";    // cycle 0 already follows the trigger
    EXPECT_EQ(leadInCycles(t), 0);
    t.meta["window"] = "call";
    t.meta["lead_in"] = QJsonObject{{"cycles", -3}};
    EXPECT_EQ(leadInCycles(t), 0);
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

TEST(Emulator, FailureText) {
    // Killed (the OOM killer): said so, with what to make smaller, and no blank box.
    const QString killed = emulatorFailureText(true, 9, "");
    EXPECT_TRUE(killed.contains("killed (signal 9)"));
    EXPECT_TRUE(killed.contains("--max-rows"));
    EXPECT_FALSE(killed.contains("Last output"));
    EXPECT_TRUE(emulatorFailureText(true, 9, "replaying trace 3\n").contains("Last output:\nreplaying trace 3"));
    // An error exit: the end of its output, or a note when there is none.
    EXPECT_TRUE(emulatorFailureText(false, 2, "Traceback ...\nKeyError: 'x'").endsWith("KeyError: 'x'"));
    EXPECT_TRUE(emulatorFailureText(false, 2, "  \n").contains("(no error output; exit code 2)"));
    EXPECT_LE(emulatorFailureText(false, 1, QString(5000, 'e')).size(), 1600);
    EXPECT_FALSE(emulatorFailureText(true, 11, "").contains("memory"));   // a crash, not the OOM killer
    EXPECT_TRUE(emulatorFailureText(true, 11, "").contains("signal 11"));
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

    // Each run: one group per row, and no per-iteration array (a run is in one
    // iteration only; with a million rows that array took gigabytes).
    const auto runs = rankGroups(t, s, RankBy::Execution, iter, 3, 4.5f);
    EXPECT_EQ(runs.size(), 12u);
    for (const auto& r : runs) EXPECT_TRUE(r.per_iter.empty());
    // Nothing asked for (n_iter 0): no arrays when grouped either.
    for (const auto& r : rankGroups(t, s, RankBy::Pc, iter, 0, 4.5f)) EXPECT_TRUE(r.per_iter.empty());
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
    // One group per row: no per-iteration arrays even when asked for many
    // iterations (an old CSV of a million rows took gigabytes here).
    const std::vector<int> iter(t.rows.size(), 1);
    for (const RankBy by : {RankBy::Pc, RankBy::SourceLine, RankBy::Execution})
        for (const auto& g : rankGroups(t, s, by, iter, 255, 4.5f)) EXPECT_TRUE(g.per_iter.empty());
}

namespace {

// Three iterations of pcs A (0x200) and B (0x204), one row each, as rows
// A0 B0 A1 B1 A2 B2; scores given per row.
InstrTimeline twoPcs() {
    std::vector<RowSpec> rs;
    for (int k = 0; k < 3; k++)
        for (int j = 0; j < 2; j++)
            rs.push_back({k * 2 + j, 1, 0x200u + 4u * static_cast<uint32_t>(j), "step", k, 20 + j});
    return makeTimeline(rs);
}

RowScores scoresOf(const std::vector<float>& v) {
    RowScores s;
    s.score = v;
    s.peak.resize(v.size());
    for (size_t i = 0; i < v.size(); i++) s.peak[i] = static_cast<int64_t>(i);
    return s;
}

}  // namespace

TEST(RankGroups, ByMedianOrWorstIteration) {
    const InstrTimeline t = twoPcs();
    const std::vector<int> iter{0, 0, 1, 1, 2, 2};
    // A spikes in iteration 1 only (10, 50, 10); B is 30 in each.
    const RowScores s = scoresOf({10, 30, 50, 30, 10, 30});
    const auto best = rankGroups(t, s, RankBy::Pc, iter, 3, 20.f);
    ASSERT_EQ(best.size(), 2u);
    EXPECT_EQ(t.rows[static_cast<size_t>(best[0].best_row)].pc, 0x200u);
    EXPECT_FLOAT_EQ(best[0].agg, 50.f);
    const auto med = rankGroups(t, s, RankBy::Pc, iter, 3, 20.f, RankAgg::Median);
    EXPECT_EQ(t.rows[static_cast<size_t>(med[0].best_row)].pc, 0x204u);
    EXPECT_FLOAT_EQ(med[0].agg, 30.f);
    EXPECT_FLOAT_EQ(med[1].agg, 10.f);
    EXPECT_FLOAT_EQ(med[1].best, 50.f);   // best is still the largest
    const auto worst = rankGroups(t, s, RankBy::Pc, iter, 3, 20.f, RankAgg::Worst);
    EXPECT_EQ(t.rows[static_cast<size_t>(worst[0].best_row)].pc, 0x204u);
    EXPECT_FLOAT_EQ(worst[1].agg, 10.f);

    // The row of each iteration's value, and the iterations over the threshold.
    const RankGroup& a = med[1];
    EXPECT_EQ(a.per_iter_row, (std::vector<int>{0, 2, 4}));
    EXPECT_EQ(a.iters_run, 3);
    EXPECT_EQ(a.iters_above, 1);
    EXPECT_EQ(med[0].per_iter_row, (std::vector<int>{1, 3, 5}));
    EXPECT_EQ(med[0].iters_above, 3);

    // An iteration it didn't run in (no score) counts in neither.
    const RowScores gap = scoresOf({10, 30, 50, std::numeric_limits<float>::quiet_NaN(), 10, 30});
    const auto g = rankGroups(t, gap, RankBy::Pc, iter, 3, 20.f, RankAgg::Worst);
    const RankGroup& b = t.rows[static_cast<size_t>(g[0].best_row)].pc == 0x204u ? g[0] : g[1];
    EXPECT_EQ(b.per_iter_row, (std::vector<int>{1, -1, 5}));
    EXPECT_EQ(b.iters_run, 2);
    EXPECT_EQ(b.iters_above, 2);
}

TEST(RankGroups, OutsideTheIterationsKeepsItsBest) {
    const InstrTimeline t = twoPcs();
    // B's rows lie outside the iterations (before the first call, say).
    const std::vector<int> iter{0, -1, 1, -1, 2, -1};
    const RowScores s = scoresOf({1, 40, 2, 40, 3, 40});
    const auto g = rankGroups(t, s, RankBy::Pc, iter, 3, 20.f, RankAgg::Worst);
    ASSERT_EQ(g.size(), 2u);
    EXPECT_EQ(t.rows[static_cast<size_t>(g[0].best_row)].pc, 0x204u);
    EXPECT_FLOAT_EQ(g[0].agg, g[0].best);
    EXPECT_EQ(g[0].iters_run, 0);
    EXPECT_FLOAT_EQ(g[1].agg, 1.f);
    // With fewer than two iterations there is nothing to aggregate.
    for (const auto& r : rankGroups(t, s, RankBy::Pc, iter, 0, 20.f, RankAgg::Median)) {
        EXPECT_FLOAT_EQ(r.agg, r.best);
        EXPECT_EQ(r.iters_run, 0);
    }
}

TEST(SiblingRow, SameCodeInTheNextIteration) {
    const InstrTimeline t = twoPcs();
    const std::vector<int> iter{0, 0, 1, 1, 2, 2};
    EXPECT_EQ(siblingRow(t, iter, 1, 1, RankBy::Pc), 3);
    EXPECT_EQ(siblingRow(t, iter, 3, 1, RankBy::Pc), 5);
    EXPECT_EQ(siblingRow(t, iter, 3, -1, RankBy::Pc), 1);
    EXPECT_EQ(siblingRow(t, iter, 0, 2, RankBy::Pc), 4);
    EXPECT_EQ(siblingRow(t, iter, 5, 1, RankBy::Pc), -1);    // past the last
    EXPECT_EQ(siblingRow(t, iter, 0, -1, RankBy::Pc), -1);   // before the first
    EXPECT_EQ(siblingRow(t, iter, 2, 1, RankBy::Execution), 4);   // each run steps by its pc
    EXPECT_EQ(siblingRow(t, iter, 2, 1, RankBy::SourceLine), 4);
    EXPECT_EQ(siblingRow(t, {0, -1, 1, 1, 2, 2}, 1, 1, RankBy::Pc), -1);   // outside the iterations
    EXPECT_EQ(siblingRow(t, iter, 99, 1, RankBy::Pc), -1);
}

TEST(SiblingRow, KthRunMatchesTheKth) {
    // Per iteration: pc A, B, A (A runs twice), lines 30, 31, 32.
    std::vector<RowSpec> rs;
    for (int k = 0; k < 3; k++) {
        rs.push_back({k * 3, 1, 0x300, "step", k, 30});
        rs.push_back({k * 3 + 1, 1, 0x304, "step", k, 31});
        rs.push_back({k * 3 + 2, 1, 0x300, "step", k, 32});
    }
    const InstrTimeline t = makeTimeline(rs);
    const std::vector<int> iter{0, 0, 0, 1, 1, 1, 2, 2, 2};
    EXPECT_EQ(siblingRow(t, iter, 0, 1, RankBy::Pc), 3);
    EXPECT_EQ(siblingRow(t, iter, 2, 1, RankBy::Pc), 5);   // the second A to the second A
    EXPECT_EQ(siblingRow(t, iter, 8, -2, RankBy::Pc), 2);
    // By source line the second A is line 32, a key of its own.
    EXPECT_EQ(siblingRow(t, iter, 2, 1, RankBy::SourceLine), 5);
    // An iteration where A runs once only: no second A there.
    std::vector<RowSpec> short_rs(rs.begin(), rs.begin() + 3);
    short_rs.push_back({3, 1, 0x300, "step", 1, 30});
    const InstrTimeline t2 = makeTimeline(short_rs);
    EXPECT_EQ(siblingRow(t2, {0, 0, 0, 1}, 2, 1, RankBy::Pc), -1);
    EXPECT_EQ(siblingRow(t2, {0, 0, 0, 1}, 0, 1, RankBy::Pc), 3);
}

TEST(SiblingRow, FunctionAndLineStepToTheSamePc) {
    // A ladder whose control flow depends on the key: iteration 1 runs an
    // extra multiply (another pc, same function and line) before the load.
    // Stepping by function or line must still land on the load, not on the
    // row at the same position in the function.
    std::vector<RowSpec> rs;
    rs.push_back({0, 1, 0x400, "step", 0, 50});   // 0: entry
    rs.push_back({1, 1, 0x408, "step", 0, 52});   // 1: the load
    rs.push_back({2, 1, 0x400, "step", 1, 50});   // 2: entry
    rs.push_back({3, 1, 0x404, "step", 1, 52});   // 3: extra mul, same line as the load
    rs.push_back({4, 1, 0x408, "step", 1, 52});   // 4: the load
    const InstrTimeline t = makeTimeline(rs);
    const std::vector<int> iter{0, 0, 1, 1, 1};
    EXPECT_EQ(siblingRow(t, iter, 1, 1, RankBy::Function), 4);
    EXPECT_EQ(siblingRow(t, iter, 1, 1, RankBy::SourceLine), 4);
    EXPECT_EQ(siblingRow(t, iter, 4, -1, RankBy::Function), 1);
    EXPECT_EQ(siblingRow(t, iter, 3, -1, RankBy::Function), -1);   // the mul has no twin
    // Without addresses Function keeps stepping by position; Pc and
    // Execution have nothing to step by.
    std::vector<RowSpec> nopc = rs;
    for (auto& r : nopc) r.pc = 0;
    const InstrTimeline t0 = makeTimeline(nopc);
    EXPECT_EQ(siblingRow(t0, iter, 1, 1, RankBy::Function), 3);
    EXPECT_EQ(siblingRow(t0, iter, 1, 1, RankBy::Execution), -1);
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

// The emulator's exact heads (meta "iterations"): the loop instruction after
// the trigger check, before each iteration's cswap ("mask") and ladder step.
TEST(Iterations, ExactHeadsFromTheMeta) {
    std::vector<RowSpec> rs;
    int64_t c = 0;
    auto add = [&](int32_t len, uint32_t pc, const char* fn, int32_t call) {
        rs.push_back({c, len, pc, fn, call, 0});
        c += len;
    };
    add(4, 0x90, "trig", 0);                  // the rest of the trigger call
    std::vector<int64_t> head_cycles;
    for (int k = 0; k < 3; k++) {
        if (k) add(3, 0x08, "loop", 0);       // the trigger check: not in the first iteration
        head_cycles.push_back(c);
        add(1, 0x0a, "loop", 0);
        add(10, 0x10, "mask", k);
        add(2, 0x20, "step", k);
        add(2, 0x24, "step", k);
    }
    InstrTimeline t = makeTimeline(rs);
    const uint32_t step = static_cast<uint32_t>(std::find(t.strings.begin(), t.strings.end(), "step") - t.strings.begin());
    // Without the meta the guess takes mask: its calls cover the most.
    EXPECT_EQ(t.str(guessPeriodFunction(t, 3)), "mask");
    const std::vector<int> guessed = iterationOfRows(t, step, true);

    QJsonArray its;
    const int head_rows[3] = {1, 6, 11};
    for (int k = 0; k < 3; k++)
        its.append(QJsonObject{{"bit", 62 - k}, {"row", head_rows[k]}, {"cycle", static_cast<double>(head_cycles[k])}});
    t.meta["marks_for"] = QJsonArray{"step"};
    t.meta["iterations"] = its;
    EXPECT_EQ(guessPeriodFunction(t, 3), step);
    EXPECT_EQ(guessPeriodFunction(t, 2), 0u);   // not the count asked for: the usual guess
    const std::vector<int> gated = iterationOfRows(t, step, true);
    EXPECT_EQ(gated, (std::vector<int>{0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2}));
    EXPECT_EQ(iterationHeads(gated), (std::vector<int>{0, 6, 11}));
    EXPECT_NE(gated, guessed);   // the guess moves the boundary on to the next call (the mask)
    const std::vector<int> open = iterationOfRows(t, step, false);
    EXPECT_EQ(open[0], -1);   // before the first head
    EXPECT_EQ(iterationHeads(open), (std::vector<int>{1, 6, 11}));
    // Another function: the heads aren't its.
    const uint32_t mask = guessPeriodFunction(makeTimeline(rs), 3);
    EXPECT_EQ(iterationOfRows(t, mask, false)[1], -1);

    // Heads that don't fit the rows are left out.
    InstrTimeline bad = t;
    QJsonArray off = its;
    QJsonObject o = off[1].toObject();
    o["cycle"] = static_cast<double>(head_cycles[1] + 1);
    off[1] = o;
    bad.meta["iterations"] = off;
    EXPECT_EQ(bad.str(guessPeriodFunction(bad, 3)), "mask");
    EXPECT_EQ(iterationOfRows(bad, step, true), guessed);
    bad.meta["iterations"] = QJsonArray{its[0], its[2], its[1]};   // out of order
    EXPECT_EQ(iterationOfRows(bad, step, true), guessed);
    bad.meta["iterations"] = QJsonArray{its[0], its[1]};           // not one per call
    EXPECT_EQ(iterationOfRows(bad, step, true), guessed);
    QJsonArray late = its;   // a head after its own call
    o = late[2].toObject();
    o["row"] = 14;
    o["cycle"] = static_cast<double>(t.rows[14].cycle);
    late[2] = o;
    bad.meta["iterations"] = late;
    EXPECT_EQ(iterationOfRows(bad, step, true), guessed);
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

    // Which emulator wrote it: the native marker, an older native sha, Python's sha, nothing.
    EXPECT_EQ(timelineEmulator(QJsonObject{{"scasim", QJsonObject{{"timeline_sha", "native-1"}, {"emulator", "native"}}}}),
              "native");
    EXPECT_EQ(timelineEmulator(QJsonObject{{"scasim", QJsonObject{{"timeline_sha", "native-1"}}}}), "native");
    EXPECT_EQ(timelineEmulator(QJsonObject{{"scasim", QJsonObject{{"timeline_sha", "6c8435a43491"}}}}), "Python");
    EXPECT_EQ(timelineEmulator(QJsonObject{{"scasim", QJsonObject{}}}), "Python");
    EXPECT_EQ(timelineEmulator(QJsonObject{}), "");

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

// --- Key-bit dependency (the optional dep column) ---

TEST(KeyDep, ParsesCells) {
    EXPECT_EQ(keyDepOf(""), KeyDep::None);
    EXPECT_EQ(keyDepOf("v62"), KeyDep::Value);
    EXPECT_EQ(keyDepOf("v62 a61"), KeyDep::Address);
    EXPECT_EQ(keyDepOf("a62 c61 v60"), KeyDep::Control);
    EXPECT_EQ(depBits(""), QString());
    EXPECT_EQ(depBits("v61"), "depends on bit 61 (value)");
    EXPECT_EQ(depBits("v62 a61"), "depends on bit 62 (value), bit 61 (address)");
}

TEST(InstrTimeline, ReadsTheOptionalInlineColumn) {
    // sca-sim-trace --inline: an inline column after line (and before dep); files without it
    // read as before (kSample: every row's inlined is 0).
    const QByteArray with =
        "# scasim-timeline 1\n"
        "# {\"format\":\"scasim-timeline\",\"version\":1,\"entry\":\"f\",\"inline\":true}\n"
        "index,cycle,cycles,pc,mnemonic,operands,function,call,file,line,inline,dep\n"
        "0,0,3,0x00400010,push.w,\"{r4, r5, lr}\",f,0,src/f.c,12,,\n"
        "1,3,1,0x00400014,adds,\"r0, r1\",f,0,src/fe.h,40,fe25519_add,v62\n"
        "2,4,2,0x00400018,bl,0x400100,f,0,src/f.c,13,,\n";
    QTemporaryDir d1, d2;
    InstrTimeline a, b;
    QString err;
    ASSERT_TRUE(loadTimeline(writeFile(d1, kSample), a, err)) << err.toStdString();
    for (const auto& r : a.rows) EXPECT_EQ(r.inlined, 0u);
    ASSERT_TRUE(loadTimeline(writeFile(d2, with), b, err)) << err.toStdString();
    ASSERT_EQ(b.rows.size(), 3u);
    EXPECT_EQ(b.rows[0].inlined, 0u);
    EXPECT_EQ(b.str(b.rows[1].inlined), "fe25519_add");
    EXPECT_EQ(b.str(b.rows[1].function), "f");
    EXPECT_EQ(b.rows[1].line, 40);
    EXPECT_EQ(b.rows[1].dep_kind, KeyDep::Value);   // the columns after it still line up
    EXPECT_EQ(b.total_cycles, 6);
}

TEST(KeyDep, LoadsTheColumnAndLeavesTheRestAsWithout) {
    // kSample with a trailing dep column: the other fields read the same.
    QByteArray with =
        "# scasim-timeline 1\n"
        "# {\"format\":\"scasim-timeline\",\"version\":1,\"entry\":\"f\",\"cycles\":9,"
        "\"dep\":{\"bits\":[62],\"patched\":[2],\"rows\":{\"62\":[1,4]}}}\n"
        "index,cycle,cycles,pc,mnemonic,operands,function,call,file,line,dep\n"
        "0,0,3,0x00400010,push.w,\"{r4, r5, lr}\",f,0,src/f.c,12,\n"
        "1,3,1,0x00400014,umaal,\"r0, r1, r2, r3\",f,0,src/f.c,13,v62\n"
        "2,4,2,0x00400018,bl,0x400100,f,0,src/f.c,13,\n"
        "3,6,2,0x00400100,str.w,\"r0, [r1, #4]\",g,0,,,a62 v61\n"
        "4,8,1,0x0040001c,eor.w,\"r0, r0, r1\",f,0,src/f.c,14,\n";
    QTemporaryDir d1, d2;
    InstrTimeline a, b;
    QString err;
    ASSERT_TRUE(loadTimeline(writeFile(d1, kSample), a, err)) << err.toStdString();
    ASSERT_TRUE(loadTimeline(writeFile(d2, with), b, err)) << err.toStdString();
    EXPECT_FALSE(a.hasDep());
    EXPECT_TRUE(b.hasDep());
    ASSERT_EQ(a.rows.size(), b.rows.size());
    for (size_t i = 0; i < a.rows.size(); i++) {
        const auto &x = a.rows[i], &y = b.rows[i];
        EXPECT_EQ(x.cycle, y.cycle);
        EXPECT_EQ(x.cycles, y.cycles);
        EXPECT_EQ(x.pc, y.pc);
        EXPECT_EQ(a.str(x.mnemonic), b.str(y.mnemonic));
        EXPECT_EQ(a.str(x.operands), b.str(y.operands));
        EXPECT_EQ(a.str(x.function), b.str(y.function));
        EXPECT_EQ(a.str(x.file), b.str(y.file));
        EXPECT_EQ(x.line, y.line);
        EXPECT_EQ(x.kind, y.kind);
        EXPECT_EQ(x.dep, 0u);
        EXPECT_EQ(x.dep_kind, KeyDep::None);
    }
    EXPECT_EQ(a.total_cycles, b.total_cycles);
    EXPECT_EQ(b.rows[1].dep_kind, KeyDep::Value);
    EXPECT_EQ(b.rows[3].dep_kind, KeyDep::Address);
    EXPECT_EQ(b.rows[0].dep_kind, KeyDep::None);
    EXPECT_EQ(b.depBits(3), "depends on bit 62 (address), bit 61 (value)");
    EXPECT_EQ(b.depBits(0), QString());
    EXPECT_EQ(b.depBits(99), QString());
    // Only rows [1, 4) were compared: an empty cell elsewhere is "not looked at".
    EXPECT_FALSE(b.depTested(0));
    EXPECT_TRUE(b.depTested(2));
    EXPECT_FALSE(b.depTested(4));
    EXPECT_FALSE(a.depTested(2));
}

TEST(KeyDep, UncomparedBitsAndEmptyRowsAreNotNone) {
    auto load = [](const char* dep_meta) {
        const QByteArray csv = QByteArray(
            "# scasim-timeline 1\n"
            "# {\"format\":\"scasim-timeline\",\"version\":1,\"entry\":\"f\",\"cycles\":4,\"dep\":") + dep_meta + "}\n"
            "index,cycle,cycles,pc,mnemonic,operands,function,call,file,line,dep\n"
            "0,0,1,0x00400010,eor.w,\"r0, r0, r1\",f,0,,,\n"
            "1,1,1,0x00400014,eor.w,\"r0, r0, r1\",f,0,,,\n"
            "2,2,2,0x00400018,beq,0x400010,f,0,,,c61\n";
        QTemporaryDir d;
        InstrTimeline tl;
        QString err;
        EXPECT_TRUE(loadTimeline(writeFile(d, csv), tl, err)) << err.toStdString();
        return tl;
    };
    // Bit 61's flip patched nothing: its rows weren't compared; bit 62's were.
    const InstrTimeline a = load(R"({"bits":[62,61],"patched":[2,0],"rows":{"62":[0,1],"61":[1,2]}})");
    EXPECT_TRUE(a.depTested(0));
    EXPECT_FALSE(a.depTested(1));
    // No iterations numbered: rows {} means none compared, except the rows marked.
    const InstrTimeline b = load(R"({"bits":[61],"patched":[2],"rows":{}})");
    EXPECT_FALSE(b.depTested(0));
    EXPECT_TRUE(b.depTested(2));
    // An older file without dep.rows: all of them.
    const InstrTimeline c = load(R"({"bits":[61],"patched":[2]})");
    EXPECT_TRUE(c.depTested(1));
}

TEST(KeyDep, RangeEndsAtTheControlFlowSplit) {
    // A file written before the emulator cut ranges at the split: bit 5's
    // range is its whole iteration [2, 8), but its flip branched away at row 4
    // and nothing after that was compared.
    QByteArray csv =
        "# scasim-timeline 1\n"
        "# {\"format\":\"scasim-timeline\",\"version\":1,\"entry\":\"f\",\"cycles\":10,"
        "\"dep\":{\"bits\":[5,6],\"patched\":[2,2],\"rows\":{\"5\":[2,8],\"6\":[8,10]}}}\n"
        "index,cycle,cycles,pc,mnemonic,operands,function,call,file,line,dep\n";
    for (int i = 0; i < 10; i++)
        csv += QByteArray::number(i) + "," + QByteArray::number(i) + ",1,0x00400010,eor.w,\"r0, r0, r1\",f,0,,,"
             + (i == 4 ? "c5" : i == 9 ? "c6 v5" : "") + "\n";
    QTemporaryDir d;
    InstrTimeline tl;
    QString err;
    ASSERT_TRUE(loadTimeline(writeFile(d, csv), tl, err)) << err.toStdString();
    EXPECT_FALSE(tl.depTested(1));
    EXPECT_TRUE(tl.depTested(2));
    EXPECT_TRUE(tl.depTested(4));   // the split row itself was compared
    EXPECT_FALSE(tl.depTested(5));
    EXPECT_FALSE(tl.depTested(7));
    EXPECT_TRUE(tl.depTested(8));   // bit 6's range is untouched up to its own split
    EXPECT_TRUE(tl.depTested(9));
}

TEST(KeyDep, RankGroupsOrTheirRows) {
    InstrTimeline t = threeIterations();
    t.strings.push_back("v62");
    t.strings.push_back("a61");
    const auto v = static_cast<uint32_t>(t.strings.size() - 2), a = v + 1;
    t.dep_column = true;
    t.rows[1].dep = v;   // pc 0x104 in iteration 0: a value
    t.rows[1].dep_kind = KeyDep::Value;
    t.rows[9].dep = a;   // pc 0x104 in iteration 2: an address
    t.rows[9].dep_kind = KeyDep::Address;
    std::vector<float> curve(12, 1.f);
    const RowScores s = scoreRows(t, mapR(1), curve.data(), static_cast<int64_t>(curve.size()), 0, 0);
    const auto g = rankGroups(t, s, RankBy::Pc, {}, 0, 4.5f);
    ASSERT_EQ(g.size(), 4u);
    int with = 0;
    for (const auto& x : g) {
        EXPECT_TRUE(x.dep_tested);   // no ranges in the meta: all compared
        EXPECT_FALSE(x.dep_c);
        if (t.rows[static_cast<size_t>(x.best_row)].pc == 0x104u) {
            EXPECT_TRUE(x.dep_v);
            EXPECT_TRUE(x.dep_a);
            with++;
        } else {
            EXPECT_FALSE(x.dep_v || x.dep_a);
        }
    }
    EXPECT_EQ(with, 1);
    // Each run keeps its own.
    const auto runs = rankGroups(t, s, RankBy::Execution, {}, 0, 4.5f);
    for (const auto& x : runs) {
        EXPECT_EQ(x.dep_v, x.best_row == 1);
        EXPECT_EQ(x.dep_a, x.best_row == 9);
    }
    // Without a dep column nothing is tested.
    t.dep_column = false;
    for (const auto& x : rankGroups(t, s, RankBy::Pc, {}, 0, 4.5f)) EXPECT_FALSE(x.dep_tested);
}

TEST(KeyDep, CheckWarnsOnControlFlowAndEmptyFlips) {
    InstrTimeline t = threeIterations();
    t.dep_column = true;
    EXPECT_TRUE(checkTimeline(t, {}, {}, {}, {}, mapR(1), 0, 0).isEmpty());
    t.strings.push_back("v62 c61");
    t.rows[6].dep = static_cast<uint32_t>(t.strings.size() - 1);
    t.rows[6].dep_kind = KeyDep::Control;
    QStringList w = checkTimeline(t, {}, {}, {}, {}, mapR(1), 0, 0);
    ASSERT_EQ(w.size(), 1);
    EXPECT_TRUE(w[0].contains("key bit 61 from row 6")) << w[0].toStdString();
    EXPECT_TRUE(w[0].contains("not constant-time"));

    t.meta["dep"] = QJsonObject{{"bits", QJsonArray{62, 61}}, {"patched", QJsonArray{2, 0}}};
    w = checkTimeline(t, {}, {}, {}, {}, mapR(1), 0, 0);
    ASSERT_EQ(w.size(), 2);
    EXPECT_TRUE(w[1].contains("key bit 61 found nothing")) << w[1].toStdString();
    // A file without the column is not checked for either.
    t.dep_column = false;
    EXPECT_TRUE(checkTimeline(t, {}, {}, {}, {}, mapR(1), 0, 0).isEmpty());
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

TEST(Mapping, TriggerLatencyKept) {
    const TimelineMap m = mapR(625.0 / 7.37, 10000 + 15 * 625.0 / 7.37);
    double clock = 0, rate = 0, latency = -1;
    QString err;
    TimelineMap back;
    ASSERT_TRUE(mappingFromJson(mappingToJson(m, 7.37, 625, 15), back, clock, rate, err, &latency));
    EXPECT_EQ(latency, 15);
    EXPECT_EQ(back.origin, m.origin);
    // A mapping saved before the setting existed: no latency.
    QJsonObject old = mappingToJson(m, 7.37, 625);
    old.remove("latency_cycles");
    latency = -1;
    ASSERT_TRUE(mappingFromJson(old, back, clock, rate, err, &latency));
    EXPECT_EQ(latency, 0);
    EXPECT_TRUE(mappingFromJson(old, back, clock, rate, err));   // not asked for
}

// The key doesn't cover the lead-in, so the mapping says which one its origin includes.
TEST(Mapping, LeadInKept) {
    TimelineMap m = mapR(625.0 / 7.37, 10000);
    ASSERT_TRUE(m.addAnchor(100, 20000));
    double clock = 0, rate = 0, lead = -1;
    QString err;
    TimelineMap back;
    ASSERT_TRUE(mappingFromJson(mappingToJson(m, 7.37, 625, 15, 75), back, clock, rate, err, nullptr, &lead));
    EXPECT_EQ(lead, 75);
    // Saved before the lead-in was kept: none.
    QJsonObject old = mappingToJson(m, 7.37, 625, 15);
    old.remove("lead_cycles");
    lead = -1;
    ASSERT_TRUE(mappingFromJson(old, back, clock, rate, err, nullptr, &lead));
    EXPECT_EQ(lead, 0);
    old["lead_cycles"] = "x";
    ASSERT_TRUE(mappingFromJson(old, back, clock, rate, err, nullptr, &lead));
    EXPECT_EQ(lead, 0);
    // Restoring at another lead-in slides cycle 0 and the anchors together.
    back.shift(75 * rate / clock);
    EXPECT_DOUBLE_EQ(back.origin, 10000 + 75 * 625.0 / 7.37);
    ASSERT_EQ(back.anchors.size(), 1u);
    EXPECT_DOUBLE_EQ(back.anchors[0].second, 20000 + 75 * 625.0 / 7.37);
    EXPECT_DOUBLE_EQ(back.sampleOf(100), 20000 + 75 * 625.0 / 7.37);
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

// The dialog drops its anchors exactly when the capture's mapping key would change.
TEST(Mapping, SameCaptureDirMatchesTheKey) {
    QTemporaryDir dir;
    QDir(dir.path()).mkpath("a");
    QDir(dir.path()).mkpath("b");
    InstrTimeline t = threeIterations();
    t.meta["elf_sha256"] = "ab";
    const QString a = dir.filePath("a"), b = dir.filePath("b");
    const QString a2 = dir.filePath("b/../a/");
    const QString none = dir.filePath("missing");
    for (const auto& [x, y] : std::vector<std::pair<QString, QString>>{
             {a, a}, {a, a2}, {a, b}, {a, QString()}, {QString(), QString()}, {none, none + "/"}, {none, a}})
        EXPECT_EQ(sameCaptureDir(x, y), mappingKey(x, t, "x.csv") == mappingKey(y, t, "x.csv")) << x.toStdString() << " " << y.toStdString();
    EXPECT_TRUE(sameCaptureDir(a, a2));
    EXPECT_FALSE(sameCaptureDir(a, b));
    EXPECT_FALSE(sameCaptureDir(a, QString()));
    EXPECT_TRUE(sameCaptureDir(QString(), QString()));
}

TEST(Mapping, KeyFollowsOptInCycleModel) {
    QTemporaryDir dir;
    InstrTimeline t = threeIterations();
    t.meta["elf_sha256"] = "ab";
    const QString old = mappingKey(dir.path(), t, "x.csv");
    // The historical model's flags leave the key as it was without them.
    QJsonObject cf{{"refill_on_pc_write", false}, {"fetch_line_bytes", 16}, {"flash_contention", false},
                   {"branch_compare_penalty", false}, {"skipped_cost", 0}};
    t.meta["cycle_flags"] = cf;
    EXPECT_EQ(old, mappingKey(dir.path(), t, "x.csv"));
    cf["refill_on_pc_write"] = true;
    t.meta["cycle_flags"] = cf;
    EXPECT_NE(old, mappingKey(dir.path(), t, "x.csv"));
}

TEST(Check, RefillModelAgainstTarget) {
    InstrTimeline t = threeIterations();
    EXPECT_FALSE(refillModel(t));
    EXPECT_TRUE(checkTimeline(t, {}, {}, {}, {}, mapR(1), 0, 0, "sam4s-refill").isEmpty());   // no flags: not checked
    t.meta["cycle_flags"] = QJsonObject{{"refill_on_pc_write", false}};
    EXPECT_TRUE(checkTimeline(t, {}, {}, {}, {}, mapR(1), 0, 0, "sam4s").isEmpty());
    EXPECT_TRUE(checkTimeline(t, {}, {}, {}, {}, mapR(1), 0, 0).isEmpty());   // no target: not checked
    EXPECT_EQ(checkTimeline(t, {}, {}, {}, {}, mapR(1), 0, 0, "sam4s-refill").size(), 1);
    EXPECT_EQ(checkTimeline(t, {}, {}, "--refill", {}, mapR(1), 0, 0, "auto").size(), 1);
    t.meta["cycle_flags"] = QJsonObject{{"refill_on_pc_write", true}};
    EXPECT_TRUE(refillModel(t));
    EXPECT_TRUE(checkTimeline(t, {}, {}, {}, {}, mapR(1), 0, 0, "sam4s-refill").isEmpty());
    EXPECT_TRUE(checkTimeline(t, {}, {}, "--refill", {}, mapR(1), 0, 0, "sam4s").isEmpty());
    EXPECT_EQ(checkTimeline(t, {}, {}, {}, {}, mapR(1), 0, 0, "sam4s").size(), 1);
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
    // A newer file has the exact heads: the iterations start there, a whole period apart.
    const QJsonArray its = t.meta.value("iterations").toArray();
    if (its.size() == static_cast<qsizetype>(heads.size())) {
        for (qsizetype k = 1; k < its.size(); k++)
            EXPECT_EQ(heads[k], its[k].toObject().value("row").toInt()) << "iteration " << k;
    }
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

TEST(FitRepeats, ManyIterationsEachOnItsOwnHead) {
    // 40 heads 1000 cycles apart; R = 4 puts head k at 400 + 4000 k, but the
    // device runs 2 % slower: 400 + 4080 k. Searched within 5 % of the distance
    // from head 0, the window took in the neighbours from about head 20 on, and
    // those fits were refused as not unique.
    std::vector<int64_t> heads, at;
    for (int k = 0; k < 40; k++) {
        heads.push_back(100 + 1000 * k);
        at.push_back(400 + 4080 * k);
    }
    const int64_t n = at.back() + 6000;
    const std::vector<float> ref = repeatedPattern(n, at, 3000, 0.3);
    const auto fits = fitRepeats(ref.data(), n, 0, mapR(4), heads, 500);
    ASSERT_EQ(fits.size(), 39u);
    for (size_t k = 0; k < fits.size(); k++) {
        SCOPED_TRACE(k + 1);
        EXPECT_TRUE(acceptFit(fits[k]));
        EXPECT_NEAR(fits[k].sample, static_cast<double>(at[k + 1]), 1);
        // Still where the map given puts it, for the stretch in the status.
        EXPECT_DOUBLE_EQ(fits[k].predicted, 4000.0 * static_cast<double>(k + 1) + 400);
    }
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

TEST(FitRepeats, PlacesHead0FromTheFittedRate) {
    // Heads at cycles 500, 1500, 2500 and cycle 0 at sample 0; R = 4 puts them
    // at 2000, 6000, 10000, but the device runs 3 % slower from cycle 0 on:
    // 2060, 6180, 10300. Head 0 pinned where the map puts it left every fit
    // 60 samples early.
    const std::vector<int64_t> at{2060, 6180, 10300};
    const std::vector<float> ref = repeatedPattern(14000, at, 3000, 0.3);
    const TimelineMap m = mapR(4);
    RepeatFit z;
    const auto fits = fitRepeats(ref.data(), 14000, 0, m, {500, 1500, 2500}, 500, 0.05, &z);
    ASSERT_EQ(fits.size(), 2u);
    EXPECT_EQ(z.cycle, 500);
    EXPECT_DOUBLE_EQ(z.predicted, 2000);
    EXPECT_NEAR(z.sample, 2060, 1.5);
    EXPECT_NEAR(fits[0].sample, 6180, 1.5);
    EXPECT_NEAR(fits[1].sample, 10300, 1.5);
    for (const auto& f : fits) EXPECT_TRUE(acceptFit(f));
    EXPECT_DOUBLE_EQ(fits[0].predicted, 6000);   // still the map's

    // Without head0: the old behaviour, head 0 where the map has it.
    const auto pinned = fitRepeats(ref.data(), 14000, 0, m, {500, 1500, 2500}, 500);
    EXPECT_NEAR(pinned[0].sample, 6120, 1.5);

    // An anchor at head 0 keeps it there (a fit run again doesn't move it).
    TimelineMap a = m;
    ASSERT_TRUE(a.addAnchor(500, 2060));
    const auto again = fitRepeats(ref.data(), 14000, 0, a, {500, 1500, 2500}, 500, 0.05, &z);
    EXPECT_DOUBLE_EQ(z.sample, 2060);
    EXPECT_NEAR(again[0].sample, 6180, 1.5);

    // An anchor before head 0 is the start instead of cycle 0: cycle 100 at
    // sample 460 (the device 60 samples late there), then 3 % slower.
    TimelineMap b = mapR(4);
    ASSERT_TRUE(b.addAnchor(100, 460));
    const std::vector<int64_t> at_b{460 + 1648, 460 + 1648 + 4120};   // 400 and 1400 cycles on
    const std::vector<float> ref_b = repeatedPattern(14000, at_b, 3000, 0.3, 2);
    fitRepeats(ref_b.data(), 14000, 0, b, {500, 1500}, 500, 0.05, &z);
    EXPECT_NEAR(z.sample, at_b[0], 1.5);

    // Nothing found: head 0 stays where the map has it.
    std::mt19937 rng(7);
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<float> noise(14000);
    for (float& v : noise) v = g(rng);
    fitRepeats(noise.data(), 14000, 0, m, {500, 1500, 2500}, 500, 0.05, &z);
    EXPECT_DOUBLE_EQ(z.sample, 2000);
}

TEST(FitRepeats, PinInsideIteration0FixesHead0) {
    // Cycle 600 pinned at sample 2500, a pin a hundred cycles into iteration 0
    // (heads at 500, 1500, 2500): the map puts head 0 at 2100, where the device
    // ran it, then 3 % slower: 6220, 10340. Placed from cycle 0 at the origin
    // with the fitted rate, head 0 went to 2060 and every fit 40 samples early,
    // past the pin's own reading: a kink at cycle 600.
    const std::vector<int64_t> at{2100, 6220, 10340};
    const std::vector<float> ref = repeatedPattern(14000, at, 3000, 0.3);
    TimelineMap m = mapR(4);
    ASSERT_TRUE(m.addAnchor(600, 2500));
    RepeatFit z;
    const auto fits = fitRepeats(ref.data(), 14000, 0, m, {500, 1500, 2500}, 500, 0.05, &z);
    ASSERT_EQ(fits.size(), 2u);
    EXPECT_NEAR(z.sample, 2100, 1);
    EXPECT_NEAR(fits[0].sample, 6220, 1.5);
    EXPECT_NEAR(fits[1].sample, 10340, 1.5);
    // All of it pins: head 0 first (as applyFit does), then the fits.
    ASSERT_TRUE(m.addAnchor(500, z.sample));
    for (const auto& f : fits) EXPECT_TRUE(acceptFit(f) && m.addAnchor(f.cycle, f.sample));
}

TEST(FitRepeats, OnlyAnchorsAfterIteration0ReachHead0Backwards) {
    // A single pin past the fitted heads, cycle 3000 at sample 12400; the device
    // runs 2 % slower than R = 4: heads at 2200, 6280, 10360, the pin on the
    // same line. sampleOf doesn't use the origin once there are anchors, so
    // head 0 is reached back from the pin with the fitted rate, not forwards
    // from cycle 0 at the origin (which gave 2040).
    const std::vector<int64_t> at{2200, 6280, 10360};
    const std::vector<float> ref = repeatedPattern(14000, at, 3000, 0.3, 3);
    TimelineMap m = mapR(4);
    ASSERT_TRUE(m.addAnchor(3000, 12400));
    RepeatFit z;
    const auto fits = fitRepeats(ref.data(), 14000, 0, m, {500, 1500, 2500}, 500, 0.05, &z);
    ASSERT_EQ(fits.size(), 2u);
    for (const auto& f : fits) EXPECT_TRUE(acceptFit(f));
    EXPECT_NEAR(z.sample, 2200, 1.5);
    EXPECT_NEAR(fits[0].sample, 6280, 1.5);
    EXPECT_NEAR(fits[1].sample, 10360, 1.5);
}

TEST(FitRepeats, ConstantShiftOfHead0IsNotSeenByMatching) {
    // Every head 15 cycles (60 samples) later than the map has it, with the
    // nominal rate: the matching only sees the heads relative to each other,
    // so the fits keep head 0's error. The trigger latency is what fixes it.
    const std::vector<int64_t> at{2060, 6060, 10060};
    const std::vector<float> ref = repeatedPattern(14000, at, 3000, 0.3);
    RepeatFit z;
    auto fits = fitRepeats(ref.data(), 14000, 0, mapR(4), {500, 1500, 2500}, 500, 0.05, &z);
    EXPECT_NEAR(z.sample, 2000, 1.5);
    EXPECT_NEAR(fits[0].sample, 6000, 1.5);
    // With cycle 0 put 15 cycles later (origin = presamples + latency x R), all land.
    fits = fitRepeats(ref.data(), 14000, 0, mapR(4, 60), {500, 1500, 2500}, 500, 0.05, &z);
    EXPECT_NEAR(z.sample, 2060, 1.5);
    EXPECT_NEAR(fits[0].sample, 6060, 1.5);
    EXPECT_NEAR(fits[1].sample, 10060, 1.5);
}

TEST(FitRepeats, CallStarts) {
    const InstrTimeline t = threeIterations();
    EXPECT_EQ(callStartCycles(t, guessPeriodFunction(t, 3)), (std::vector<int64_t>{0, 4, 8}));
    EXPECT_TRUE(callStartCycles(t, 0).empty());
}

// rankKey is shared with the strip's per-instruction sites (the POI panel's
// code locations): the same code gets the same key in every iteration.
TEST(RankKey, SameCodeSameKeyAcrossIterations) {
    InstrTimeline t = threeIterations();
    ASSERT_TRUE(timelineHasPc(t));
    for (const RankBy by : {RankBy::Pc, RankBy::SourceLine, RankBy::Function}) {
        EXPECT_EQ(rankKey(t, 1, by, true), rankKey(t, 5, by, true));
        EXPECT_EQ(rankKey(t, 1, by, true), rankKey(t, 9, by, true));
    }
    EXPECT_NE(rankKey(t, 1, RankBy::Pc, true), rankKey(t, 2, RankBy::Pc, true));
    EXPECT_NE(rankKey(t, 1, RankBy::Execution, true), rankKey(t, 5, RankBy::Execution, true));
    // A row without a line falls back to its pc; neither meets a row index.
    EXPECT_EQ(rankKey(t, 3, RankBy::SourceLine, true), rankKey(t, 3, RankBy::Pc, true));
    EXPECT_NE(rankKey(t, 1, RankBy::SourceLine, true), rankKey(t, 1, RankBy::Pc, true));
    for (auto& r : t.rows) r.pc = 0;
    EXPECT_FALSE(timelineHasPc(t));
    EXPECT_EQ(rankKey(t, 5, RankBy::Pc, false), 5u);   // without addresses: each row its own
}

// The dialog's standing warning when a tab doesn't know its raw start.
TEST(InstrTimeline, AxisPositionWarning) {
    EXPECT_TRUE(axisPositionWarning(true).isEmpty());
    const QString w = axisPositionWarning(false);
    EXPECT_FALSE(w.isEmpty());
    EXPECT_TRUE(w.contains("shifted"));
}

// --- Statistically sound ranking ---

TEST(NullModel, CurveKindFromTheAxisLabel) {
    EXPECT_EQ(curveKindOf("t-value"), CurveKind::TTest);
    EXPECT_EQ(curveKindOf("|t|-value"), CurveKind::TTest);
    EXPECT_EQ(curveKindOf("T"), CurveKind::TTest);   // a POI tab's method
    EXPECT_EQ(curveKindOf(QString::fromUtf8("dcor z (≈ |t|)")), CurveKind::TTest);
    EXPECT_EQ(curveKindOf("SNR"), CurveKind::Snr);
    EXPECT_EQ(curveKindOf(QString::fromUtf8("|μ/σ|")), CurveKind::Snr);
    EXPECT_EQ(curveKindOf("SOSD"), CurveKind::Snr);
    EXPECT_EQ(curveKindOf("Correlation r"), CurveKind::Correlation);
    EXPECT_EQ(curveKindOf("CORR"), CurveKind::Correlation);
    EXPECT_EQ(curveKindOf("Value"), CurveKind::Other);
    EXPECT_EQ(curveKindOf(""), CurveKind::Other);
}

TEST(NullModel, ScaleFromTheCurve) {
    // A t-test is in units of its standard error: no estimate needed.
    const NullModel t = nullModelFor(CurveKind::TTest, nullptr, 0);
    ASSERT_TRUE(t.valid());
    EXPECT_DOUBLE_EQ(nullThreshold(t), 4.5);

    // A correlation of noise with sigma 0.01 (N = 10,000 traces) and a few
    // leaking samples: the robust estimate ignores them.
    std::mt19937 rng(7);
    std::normal_distribution<float> noise(0.f, 0.01f);
    std::vector<float> r(20000);
    for (float& x : r) x = noise(rng);
    for (int i = 0; i < 50; i++) r[static_cast<size_t>(i) * 400] = 0.3f;
    const NullModel c = nullModelFor(CurveKind::Correlation, r.data(), static_cast<int64_t>(r.size()));
    ASSERT_TRUE(c.valid());
    EXPECT_TRUE(c.two_sided);
    EXPECT_NEAR(c.sigma, 0.01, 0.0007);
    EXPECT_NEAR(nullThreshold(c), 0.045, 0.004);   // the t-test's 4.5 on the correlation's scale

    // An SNR is never negative: one-sided above its median.
    std::vector<float> snr(20000);
    for (float& x : snr) x = 0.02f + std::fabs(noise(rng));
    const NullModel s = nullModelFor(CurveKind::Snr, snr.data(), static_cast<int64_t>(snr.size()));
    ASSERT_TRUE(s.valid());
    EXPECT_FALSE(s.two_sided);
    EXPECT_GT(s.centre, 0.02);
    EXPECT_GT(nullThreshold(s), s.centre);

    // Nothing to estimate from: no model, so no threshold.
    const std::vector<float> flat(100, 0.f);
    EXPECT_FALSE(nullModelFor(CurveKind::Snr, flat.data(), 100).valid());
    EXPECT_FALSE(nullModelFor(CurveKind::Other, nullptr, 0).valid());
    EXPECT_TRUE(std::isnan(nullThreshold(NullModel{})));
}

TEST(NullModel, CorrectedForTheNumberOfLooks) {
    const NullModel t = nullModelFor(CurveKind::TTest, nullptr, 0);
    // One look at |t| = 4.5: p = 6.8e-6, -log10 = 5.17.
    EXPECT_NEAR(correctedLog10P(t, 4.5, 1), 5.17, 0.01);
    // A thousand looks make it a thousand times likelier (Sidak, small p).
    EXPECT_NEAR(correctedLog10P(t, 4.5, 1000), 5.17 - 3, 0.01);
    EXPECT_GT(correctedLog10P(t, 5, 1), correctedLog10P(t, 4.5, 1));
    // Far out it stays finite and keeps growing (past erfc's underflow).
    const double far = correctedLog10P(t, 60, 1);
    EXPECT_TRUE(std::isfinite(far));
    EXPECT_GT(far, 700);
    EXPECT_GT(correctedLog10P(t, 61, 1), far);
    EXPECT_DOUBLE_EQ(correctedLog10P(t, 0, 1), 0);
    EXPECT_DOUBLE_EQ(correctedLog10P(NullModel{}, 9, 1), 0);
    // What chance alone reaches: about 4.3 over 19,000 independent samples.
    const double m = nullMax(t, 19000);
    EXPECT_GT(m, 4.0);
    EXPECT_LT(m, 4.6);
    EXPECT_NEAR(correctedLog10P(t, m, 19000), std::log10(2.0), 1e-6);   // its median: p = 0.5
    EXPECT_LT(nullMax(t, 10), m);
    // Effective looks: a cycle's samples count once.
    EXPECT_DOUBLE_EQ(effectiveLooks(40, 4), 10);
    EXPECT_DOUBLE_EQ(effectiveLooks(3, 4), 1);
    EXPECT_DOUBLE_EQ(effectiveLooks(5, 0.5), 5);   // under one sample a cycle: each sample
}

TEST(RankGroups, SizeCorrectedPutsTheShortLeakFirst) {
    // A: a 1000-cycle stretch (a big function, say) with a chance 5.0; B: one
    // cycle at 4.8. By max |value| A wins; corrected for its 1000 looks, B.
    const InstrTimeline t = makeTimeline({{0, 1000, 0x100, "f", 0, 0}, {1000, 1, 0x200, "f", 0, 0}});
    std::vector<float> curve(1001, 0.f);
    curve[10] = 5.0f;
    curve[1000] = 4.8f;
    const RowScores s = scoreRows(t, mapR(1), curve.data(), 1001, 0, 0);
    EXPECT_EQ(s.samples[0], 1000u);
    EXPECT_EQ(s.samples[1], 1u);
    const auto plain = rankGroups(t, s, RankBy::Pc, {}, 0, 4.5f);
    ASSERT_EQ(plain.size(), 2u);
    EXPECT_EQ(plain[0].best_row, 0);
    EXPECT_TRUE(std::isnan(plain[0].sig));
    const NullModel null = nullModelFor(CurveKind::TTest, nullptr, 0);
    const auto corr = rankGroups(t, s, RankBy::Pc, {}, 0, 4.5f, RankAgg::Best, &null);
    ASSERT_EQ(corr.size(), 2u);
    EXPECT_EQ(corr[0].best_row, 1);
    EXPECT_DOUBLE_EQ(corr[0].looks, 1);
    EXPECT_DOUBLE_EQ(corr[1].looks, 1000);
    EXPECT_FLOAT_EQ(corr[0].agg, corr[0].sig);
    EXPECT_FLOAT_EQ(corr[1].best, 5.0f);   // the max is still there
    // Oversampled (R = 4): the same samples are a quarter of the looks.
    const RowScores s4 = scoreRows(t, mapR(4), std::vector<float>(4004, 0.f).data(), 4004, 0, 0);
    for (const auto& g : rankGroups(t, s4, RankBy::Pc, {}, 0, 4.5f, RankAgg::Best, &null))
        EXPECT_DOUBLE_EQ(g.looks, g.best_row == 0 ? 1000 : 1);
}

TEST(RankGroups, SizeCorrectedPerIteration) {
    const InstrTimeline t = twoPcs();
    const std::vector<int> iter{0, 0, 1, 1, 2, 2};
    const RowScores s = scoresOf({1, 6, 9, 6, 1, 6});   // A spikes once, B repeats
    const NullModel null = nullModelFor(CurveKind::TTest, nullptr, 0);
    const auto g = rankGroups(t, s, RankBy::Pc, iter, 3, 4.5f, RankAgg::Median, &null);
    ASSERT_EQ(g.size(), 2u);
    EXPECT_EQ(t.rows[static_cast<size_t>(g[0].best_row)].pc, 0x204u);
    EXPECT_NEAR(g[0].agg, correctedLog10P(null, 6, 1), 1e-3);   // one look per iteration (no counts)
    EXPECT_EQ(g[0].per_iter_looks, (std::vector<float>{1, 1, 1}));
    EXPECT_EQ(g[1].iters_above, 1);   // the threshold still counts raw values
    // An invalid model ranks as without one.
    const NullModel none;
    EXPECT_FLOAT_EQ(rankGroups(t, s, RankBy::Pc, iter, 3, 4.5f, RankAgg::Best, &none)[0].agg, 9.f);
}

namespace {

// Three iterations of A B C D (one cycle each, R = 1), A marked as depending
// on a key bit, and a leak two cycles after each A.
InstrTimeline lagTimeline(bool dep) {
    InstrTimeline t = threeIterations();
    if (dep) {
        t.dep_column = true;
        t.strings.push_back("v0");
        for (int k = 0; k < 3; k++) {
            t.rows[static_cast<size_t>(k) * 4].dep_kind = KeyDep::Value;
            t.rows[static_cast<size_t>(k) * 4].dep = static_cast<uint32_t>(t.strings.size() - 1);
        }
    }
    return t;
}

}  // namespace

TEST(ScanLag, TheKeyDependentLagWins) {
    std::vector<float> curve(16, 0.f);
    for (int k = 0; k < 3; k++) curve[static_cast<size_t>(k) * 4 + 2] = 10.f;
    for (const bool dep : {true, false}) {
        const InstrTimeline t = lagTimeline(dep);
        const std::vector<int> iter = iterationOfRows(t, guessPeriodFunction(t, 3), false);
        const LagScan scan = scanLag(t, mapR(1), curve.data(), 16, 0, iter, 3, RankBy::Execution, 4.5f, 0, 3, 1);
        ASSERT_EQ(scan.lags.size(), 4u);
        EXPECT_DOUBLE_EQ(scan.lags[2].lag, 2);
        // Lags 0, 1, 2 each put the peak on one pc in every iteration (C, B,
        // A); lag 3 on D of the iteration before, so not in iteration 0.
        for (int j = 0; j < 3; j++) EXPECT_EQ(scan.lags[static_cast<size_t>(j)].consistent, 1) << j;
        EXPECT_EQ(scan.lags[3].consistent, 0);
        EXPECT_EQ(scan.lags[2].hits, 3);
        if (dep) {
            EXPECT_EQ(scan.lags[2].dep_consistent, 1);
            EXPECT_EQ(scan.best, 2);   // the dep column tells them apart
        } else {
            EXPECT_EQ(scan.best, 0);   // a tie: the smallest lag
        }
        // Without iterations there is nothing to be consistent across.
        EXPECT_EQ(scanLag(t, mapR(1), curve.data(), 16, 0, iter, 0, RankBy::Pc, 4.5f, 0, 3, 1).best, -1);
    }
    // Nothing over the threshold: no pick.
    const InstrTimeline t = lagTimeline(true);
    const std::vector<int> iter = iterationOfRows(t, guessPeriodFunction(t, 3), false);
    EXPECT_EQ(scanLag(t, mapR(1), curve.data(), 16, 0, iter, 3, RankBy::Pc, 50.f, 0, 3, 1).best, -1);
}

TEST(ScanLag, AVariableLengthBreaksConsistency) {
    // X takes 1 or 3 cycles by iteration (a key-dependent branch, say), then
    // A, B; the leak is one cycle after A. Lags 0, 1, 2 put it on B, A, X in
    // every iteration; lag 3 reaches across X, into X itself where it is long
    // and into the previous iteration's B where it is short: not consistent.
    std::vector<RowSpec> rs;
    int64_t c = 0;
    std::vector<int64_t> a_at;
    for (int k = 0; k < 3; k++) {
        const int32_t xl = k == 1 ? 3 : 1;
        rs.push_back({c, xl, 0x100, "step", k, 0});
        c += xl;
        a_at.push_back(c);
        rs.push_back({c, 1, 0x104, "step", k, 0});
        rs.push_back({c + 1, 1, 0x108, "step", k, 0});
        c += 2;
    }
    const InstrTimeline t = makeTimeline(rs);
    std::vector<float> curve(static_cast<size_t>(c) + 4, 0.f);
    for (const int64_t a : a_at) curve[static_cast<size_t>(a) + 1] = 10.f;
    const std::vector<int> iter = iterationOfRows(t, guessPeriodFunction(t, 3), false);
    const LagScan scan = scanLag(t, mapR(1), curve.data(), static_cast<int64_t>(curve.size()), 0, iter, 3,
                                 RankBy::Pc, 4.5f, 0, 3, 1);
    ASSERT_EQ(scan.lags.size(), 4u);
    for (int j = 0; j < 3; j++) EXPECT_EQ(scan.lags[static_cast<size_t>(j)].consistent, 1) << j;
    EXPECT_EQ(scan.lags[3].consistent, 0);
    EXPECT_EQ(scan.best, 0);   // without a dep column, a tie goes to the smallest lag
}

namespace {

// The algorithm scoreRows replaced: a binary search (rowAtCycle) for each
// sample. Kept here as the reference the sweep must agree with exactly.
RowScores scoreRowsBySearch(const InstrTimeline& tl, const TimelineMap& map, const float* curve, int64_t n,
                            double raw_offset, double lag_cycles) {
    const size_t nr = tl.rows.size();
    RowScores out;
    out.score.assign(nr, std::numeric_limits<float>::quiet_NaN());
    out.peak.assign(nr, -1);
    out.samples.assign(nr, 0);
    out.samples_per_cycle = map.samples_per_cycle;
    for (int64_t s = 0; s < n; s++) {
        const int r = tl.rowAtCycle(map.cycleOf(static_cast<double>(s) + raw_offset) - lag_cycles);
        if (r < 0) continue;
        const float v = std::fabs(curve[s]);
        if (!std::isfinite(v)) continue;
        const auto i = static_cast<size_t>(r);
        out.samples[i]++;
        if (out.peak[i] < 0 || v > out.score[i]) {
            out.score[i] = v;
            out.peak[i] = s + static_cast<int64_t>(std::llround(raw_offset));
        }
    }
    return out;
}

void expectSameScores(const RowScores& a, const RowScores& b) {
    ASSERT_EQ(a.score.size(), b.score.size());
    size_t bad = 0;
    for (size_t i = 0; i < a.score.size() && bad < 5; i++) {
        const bool same = (std::isnan(a.score[i]) && std::isnan(b.score[i])) || a.score[i] == b.score[i];
        if (!same || a.peak[i] != b.peak[i] || a.samples[i] != b.samples[i]) {
            ADD_FAILURE() << "row " << i << ": " << a.score[i] << "@" << a.peak[i] << " x" << a.samples[i]
                          << " vs " << b.score[i] << "@" << b.peak[i] << " x" << b.samples[i];
            bad++;
        }
    }
}

}  // namespace

// A full 255-iteration timeline has millions of rows: the one-sweep scoring
// must give exactly what a search per sample gave, on a synthetic 1M-row
// timeline with gaps, zero-length rows, anchors, a lag and an offset curve.
TEST(ScoreRows, SweepMatchesSearchOnAMillionRows) {
    InstrTimeline t;
    t.strings = {QString(), "step", "ldr"};
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> len(0, 5), gap(0, 40);
    int64_t c = 3;   // the first row not at cycle 0
    for (int i = 0; i < 1000000; i++) {
        InstrTimeline::Row r;
        r.cycle = c;
        r.cycles = len(rng);              // 0: a row the next one shares its cycle with
        r.pc = 0x400000u + static_cast<uint32_t>(i % 4000) * 2;
        r.mnemonic = 2;
        r.function = 1;
        r.call = i / 4000;                // 250 calls of "step"
        t.rows.push_back(r);
        c += r.cycles + (gap(rng) == 0 ? 7 : 0);   // now and then cycles no row covers
    }
    t.total_cycles = t.rows.back().cycle + t.rows.back().cycles;

    TimelineMap map;
    map.samples_per_cycle = 1.37;
    map.origin = 250.25;
    // Anchors that stretch and squeeze the mapping a little, as a fit does.
    map.anchors = {{1000.0, 1620.0}, {1.0e6, 1.0e6 * 1.37 + 900.0}, {2.0e6, 2.0e6 * 1.33 + 3000.0}};
    const auto n = static_cast<int64_t>(map.sampleOf(static_cast<double>(t.total_cycles))) + 500;
    std::vector<float> curve(static_cast<size_t>(n));
    std::normal_distribution<float> noise(0.f, 1.f);
    for (auto& v : curve) v = noise(rng);
    for (size_t i = 0; i < curve.size(); i += 9973) curve[i] = std::numeric_limits<float>::quiet_NaN();

    for (const double raw_offset : {0.0, 700.5, -120.0})
        for (const double lag : {0.0, 1.5, 3.0}) {
            SCOPED_TRACE(testing::Message() << "raw_offset " << raw_offset << ", lag " << lag);
            const auto t0 = std::chrono::steady_clock::now();
            const RowScores sweep = scoreRows(t, map, curve.data(), n, raw_offset, lag);
            const auto t1 = std::chrono::steady_clock::now();
            const RowScores search = scoreRowsBySearch(t, map, curve.data(), n, raw_offset, lag);
            const auto t2 = std::chrono::steady_clock::now();
            expectSameScores(sweep, search);
            const auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
            std::printf("  %lld samples, 1M rows: sweep %.0f ms, search per sample %.0f ms\n",
                        static_cast<long long>(n), ms(t1 - t0), ms(t2 - t1));
            // Generous, so a loaded machine or a sanitizer build doesn't fail it;
            // a search per sample with a few hash lookups would not get near.
            EXPECT_LT(ms(t1 - t0), 5000.0);
        }

    // And the ranking over that many rows, with 250 iterations, stays fast enough
    // to run on every lag or threshold change (off the GUI thread).
    const RowScores s = scoreRows(t, map, curve.data(), n, 0, 0);
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<int> iter = iterationOfRows(t, 1, false);
    const std::vector<RankGroup> g = rankGroups(t, s, RankBy::Pc, iter, 250, 4.5f, RankAgg::Median);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  iterations + ranking of 1M rows: %.0f ms, %zu groups\n", ms, g.size());
    EXPECT_EQ(g.size(), 4000u);
    EXPECT_LT(ms, 10000.0);
}

// --- The values sidecar ---

namespace {

// An .npy of a 1-D array of T, `descr` its dtype ("<u4", "|u1", ...).
template <typename T>
std::vector<uint8_t> npy1(const char* descr, const std::vector<T>& v) {
    QByteArray hdr = QByteArray("{'descr': '") + descr + "', 'fortran_order': False, 'shape': (" +
                     QByteArray::number(static_cast<qlonglong>(v.size())) + ",), }";
    while ((10 + hdr.size() + 1) % 64) hdr += ' ';
    hdr += '\n';
    QByteArray b("\x93NUMPY\x01\x00", 8);
    b += char(hdr.size() & 0xff);
    b += char(hdr.size() >> 8);
    b += hdr;
    b += QByteArray(reinterpret_cast<const char*>(v.data()), static_cast<int>(v.size() * sizeof(T)));
    return std::vector<uint8_t>(b.begin(), b.end());
}

// kSample with meta "key" and "values" (the sidecar's name, and its sha256 when given).
QByteArray sampleWithValues(const QString& sha = {}, const char* key = "k1") {
    QByteArray meta = QByteArray("{\"format\":\"scasim-timeline\",\"version\":1,\"entry\":\"f\",\"cycles\":9,"
                                 "\"key\":\"") + key + "\",\"values\":{\"file\":\"t.timeline.values.npz\",\"rows\":5";
    if (!sha.isEmpty()) meta += ",\"sha256\":\"" + sha.toLatin1() + "\"";
    meta += "}}";
    QByteArray t = kSample;
    const int a = t.indexOf("# {"), e = t.indexOf('\n', a);
    t.replace(a + 2, e - a - 2, meta);
    return t;
}

// A sidecar for kSample's five rows: push {r4, r5, lr} (sp written, three
// stores), umaal r0, r1 (two registers), bl (lr), str.w r0 (a store of
// 0x7), eor r0 (0xff over 0x0f). `rows` and `key` go in its meta.
void writeValues(const QString& path, int rows = 5, const char* key = "k1", bool tables = true) {
    using P = std::pair<std::string, std::vector<uint8_t>>;
    std::vector<P> e;
    const QByteArray meta = QByteArray("{\"format\":\"scasim-timeline-values\",\"version\":1,\"rows\":") +
                            QByteArray::number(rows) + ",\"key\":\"" + key +
                            "\",\"reg_names\":[\"r0\",\"r1\",\"sp\",\"lr\"]}";
    e.push_back({"meta.npy", npy1<uint8_t>("|u1", std::vector<uint8_t>(meta.begin(), meta.end()))});
    const auto n = static_cast<size_t>(rows);
    auto fit = [n](auto v) { v.resize(n); return v; };
    e.push_back({"reg.npy", npy1<int16_t>("<i2", fit(std::vector<int16_t>{2, 0, 3, -1, 0}))});
    e.push_back({"val.npy", npy1<uint32_t>("<u4", fit(std::vector<uint32_t>{0x20000ff4, 0x11, 0x0040001d, 0, 0xff}))});
    e.push_back({"prev.npy", npy1<uint32_t>("<u4", fit(std::vector<uint32_t>{0x20001000, 0x1, 0, 0, 0x0f}))});
    e.push_back({"reg2.npy", npy1<int16_t>("<i2", fit(std::vector<int16_t>{-1, 1, -1, -1, -1}))});
    e.push_back({"val2.npy", npy1<uint32_t>("<u4", fit(std::vector<uint32_t>{0, 0x80000000, 0, 0, 0}))});
    e.push_back({"prev2.npy", npy1<uint32_t>("<u4", fit(std::vector<uint32_t>{0, 0, 0, 0, 0}))});
    e.push_back({"access.npy", npy1<uint8_t>("|u1", fit(std::vector<uint8_t>{2, 0, 0, 2, 0}))});
    e.push_back({"addr.npy", npy1<uint32_t>("<u4", fit(std::vector<uint32_t>{0x20000ffc, 0, 0, 0x20000010, 0}))});
    e.push_back({"data.npy", npy1<uint32_t>("<u4", fit(std::vector<uint32_t>{0x400033, 0, 0, 7, 0}))});
    e.push_back({"hw.npy", npy1<uint16_t>("<u2", fit(std::vector<uint16_t>{3, 3, 9, 3, 8}))});
    e.push_back({"hd.npy", npy1<uint16_t>("<u2", fit(std::vector<uint16_t>{12, 2, 9, 0xFFFF, 4}))});
    if (tables) {
        e.push_back({"beat_row.npy", npy1<int32_t>("<i4", {0, 0, 0, 3})});
        e.push_back({"beat_access.npy", npy1<uint8_t>("|u1", {2, 2, 2, 2})});
        e.push_back({"beat_addr.npy", npy1<uint32_t>("<u4", {0x20000ff4, 0x20000ff8, 0x20000ffc, 0x20000010})});
        e.push_back({"beat_data.npy", npy1<uint32_t>("<u4", {4, 5, 0x400033, 7})});
        e.push_back({"rw_row.npy", npy1<int32_t>("<i4", {0, 1, 1, 2, 4})});
        e.push_back({"rw_reg.npy", npy1<int16_t>("<i2", {2, 0, 1, 3, 0})});
        e.push_back({"rw_val.npy", npy1<uint32_t>("<u4", {0x20000ff4, 0x11, 0x80000000, 0x0040001d, 0xff})});
        e.push_back({"rw_prev.npy", npy1<uint32_t>("<u4", {0x20001000, 0x1, 0, 0, 0x0f})});
    }
    QString err;
    ASSERT_TRUE(saveNpz(path, e, err)) << err.toStdString();
}

}  // namespace

TEST(TimelineValues, AttachedAndDescribed) {
    QTemporaryDir dir;
    InstrTimeline t;
    QString err, note;
    const QString csv = writeFile(dir, sampleWithValues());
    ASSERT_TRUE(loadTimeline(csv, t, err)) << err.toStdString();
    EXPECT_EQ(timelineValuesPath(csv, t), dir.filePath("t.timeline.values.npz"));
    writeValues(dir.filePath("t.timeline.values.npz"));
    ASSERT_TRUE(attachTimelineValues(csv, t, note)) << note.toStdString();
    EXPECT_TRUE(note.isEmpty());
    ASSERT_TRUE(t.hasValues());

    // push: one register write, three stores, all listed
    QStringList l = rowValueLines(t, 0);
    ASSERT_EQ(l.size(), 3) << l.join(" | ").toStdString();
    EXPECT_EQ(l[0], "writes sp = 0x20000ff4 (was 0x20001000)");
    EXPECT_EQ(l[1], "stores [0x20000ff4] = 0x00000004, stores [0x20000ff8] = 0x00000005, "
                    "stores [0x20000ffc] = 0x00400033");
    EXPECT_EQ(l[2], "HW 3, HD 12");
    // capped
    l = rowValueLines(t, 0, 2);
    EXPECT_TRUE(l[1].endsWith(", … 1 more")) << l[1].toStdString();
    // umaal: both registers
    EXPECT_EQ(rowValueLines(t, 1)[0], "writes r0 = 0x00000011 (was 0x00000001), r1 = 0x80000000 (was 0x00000000)");
    // a store: its HW, no HD
    l = rowValueLines(t, 3);
    ASSERT_EQ(l.size(), 2);
    EXPECT_EQ(l[0], "stores [0x20000010] = 0x00000007");
    EXPECT_EQ(l[1], "HW 3");
    EXPECT_TRUE(rowValueLines(t, 99).isEmpty());
}

TEST(TimelineValues, WithoutTablesUsesTheFirstTwoDestinations) {
    QTemporaryDir dir;
    InstrTimeline t;
    QString err, note;
    const QString csv = writeFile(dir, sampleWithValues());
    ASSERT_TRUE(loadTimeline(csv, t, err));
    writeValues(dir.filePath("t.timeline.values.npz"), 5, "k1", false);
    ASSERT_TRUE(attachTimelineValues(csv, t, note)) << note.toStdString();
    EXPECT_EQ(rowValueLines(t, 1)[0], "writes r0 = 0x00000011 (was 0x00000001), r1 = 0x80000000 (was 0x00000000)");
    // only the last beat is known
    EXPECT_EQ(rowValueLines(t, 0)[1], "stores [0x20000ffc] = 0x00400033");
}

TEST(TimelineValues, OldTimelineIgnoresAStaleSidecar) {
    QTemporaryDir dir;
    InstrTimeline t;
    QString err, note = "x";
    const QString csv = writeFile(dir, kSample);   // no meta "values"
    writeValues(dir.filePath("t.timeline.values.npz"));
    ASSERT_TRUE(loadTimeline(csv, t, err));
    EXPECT_TRUE(timelineValuesPath(csv, t).isEmpty());
    EXPECT_FALSE(attachTimelineValues(csv, t, note));
    EXPECT_TRUE(note.isEmpty());
    EXPECT_FALSE(t.hasValues());
    EXPECT_TRUE(rowValueLines(t, 0).isEmpty());
    EXPECT_TRUE(predictedLeakage(t, TimelineMap{}, 10, 0, 0, false).empty());
}

TEST(TimelineValues, RefusesOneThatDoesNotBelong) {
    QString err, note;
    {   // missing
        QTemporaryDir dir;
        InstrTimeline t;
        const QString csv = writeFile(dir, sampleWithValues());
        ASSERT_TRUE(loadTimeline(csv, t, err));
        EXPECT_FALSE(attachTimelineValues(csv, t, note));
        EXPECT_TRUE(note.contains("missing")) << note.toStdString();
    }
    {   // another row count
        QTemporaryDir dir;
        InstrTimeline t;
        const QString csv = writeFile(dir, sampleWithValues());
        ASSERT_TRUE(loadTimeline(csv, t, err));
        writeValues(dir.filePath("t.timeline.values.npz"), 4);
        EXPECT_FALSE(attachTimelineValues(csv, t, note));
        EXPECT_TRUE(note.contains("4 rows")) << note.toStdString();
        EXPECT_FALSE(t.hasValues());
    }
    {   // another emulation
        QTemporaryDir dir;
        InstrTimeline t;
        const QString csv = writeFile(dir, sampleWithValues());
        ASSERT_TRUE(loadTimeline(csv, t, err));
        writeValues(dir.filePath("t.timeline.values.npz"), 5, "k2");
        EXPECT_FALSE(attachTimelineValues(csv, t, note));
        EXPECT_TRUE(note.contains("key")) << note.toStdString();
    }
    {   // the sha256 the timeline recorded: matching, then not
        QTemporaryDir dir;
        const QString npz = dir.filePath("t.timeline.values.npz");
        writeValues(npz);
        InstrTimeline t;
        QString csv = writeFile(dir, sampleWithValues(fileSha256(npz)));
        ASSERT_TRUE(loadTimeline(csv, t, err));
        EXPECT_TRUE(attachTimelineValues(csv, t, note)) << note.toStdString();
        csv = writeFile(dir, sampleWithValues(QString(64, '0')));
        ASSERT_TRUE(loadTimeline(csv, t, err));
        EXPECT_FALSE(attachTimelineValues(csv, t, note));
        EXPECT_TRUE(note.contains("changed")) << note.toStdString();
    }
    {   // not an npz
        QTemporaryDir dir;
        InstrTimeline t;
        const QString csv = writeFile(dir, sampleWithValues());
        ASSERT_TRUE(loadTimeline(csv, t, err));
        QFile f(dir.filePath("t.timeline.values.npz"));
        ASSERT_TRUE(f.open(QIODevice::WriteOnly));
        f.write("not a zip");
        f.close();
        EXPECT_FALSE(attachTimelineValues(csv, t, note));
        EXPECT_FALSE(note.isEmpty());
    }
}

TEST(TimelineValues, PredictedLeakageFollowsScoreRows) {
    QTemporaryDir dir;
    InstrTimeline t;
    QString err, note;
    const QString csv = writeFile(dir, sampleWithValues());
    ASSERT_TRUE(loadTimeline(csv, t, err));
    writeValues(dir.filePath("t.timeline.values.npz"));
    ASSERT_TRUE(attachTimelineValues(csv, t, note));
    TimelineMap map;
    map.samples_per_cycle = 2;
    // rows: cycles [0,3) hw 3, [3,4) 3, [4,6) 9, [6,8) 3 (store), [8,9) 8; plot index 0 = raw sample 2
    const std::vector<float> hw = predictedLeakage(t, map, 20, 2, 0, false);
    ASSERT_EQ(hw.size(), 20u);
    EXPECT_EQ(hw[0], 3);    // raw 2 = cycle 1
    EXPECT_EQ(hw[4], 3);    // raw 6 = cycle 3, umaal
    EXPECT_EQ(hw[6], 9);    // raw 8 = cycle 4, bl
    EXPECT_EQ(hw[14], 8);   // raw 16 = cycle 8, eor
    EXPECT_TRUE(std::isnan(hw[16]));   // raw 18 = cycle 9: past the end
    const std::vector<float> hd = predictedLeakage(t, map, 20, 2, 0, true);
    EXPECT_TRUE(std::isnan(hd[10]));   // raw 12 = cycle 6: the store has no HD
    EXPECT_EQ(hd[14], 4);
    // a lag of one cycle credits each sample to the row a cycle earlier
    const std::vector<float> lagged = predictedLeakage(t, map, 20, 2, 1, false);
    EXPECT_EQ(lagged[16], 8);   // cycle 9 - 1 = 8
    EXPECT_EQ(lagged[6], 3);    // cycle 4 - 1 = 3, umaal
    // the same rows as scoreRows takes the curve's samples to
    std::vector<float> curve(20);
    for (size_t i = 0; i < curve.size(); i++) curve[i] = static_cast<float>(i);
    const RowScores sc = scoreRows(t, map, curve.data(), 20, 2, 1);
    EXPECT_EQ(sc.peak[4], 19);   // eor's last raw sample (index 17)...
    EXPECT_EQ(lagged[17], 8);    // ...is eor's in the prediction too
    EXPECT_TRUE(std::isnan(lagged[18]));
}

TEST(TimelineValues, FitPredicted) {
    std::vector<float> pred{1, 2, std::nanf(""), 4, 5};
    std::vector<float> curve{5, 7, 100, 11, 13};   // 3 + 2 * pred where pred is known
    PredictedFit f = fitPredicted(pred, curve.data(), 5);
    EXPECT_EQ(f.samples, 4);
    EXPECT_NEAR(f.scale, 2, 1e-9);
    EXPECT_NEAR(f.offset, 3, 1e-9);
    EXPECT_NEAR(f.r, 1, 1e-9);
    // inverted, on a large offset (ADC counts)
    for (size_t i = 0; i < curve.size(); i++) curve[i] = 40000.f - 0.5f * (std::isnan(pred[i]) ? 0 : pred[i]);
    f = fitPredicted(pred, curve.data(), 5);
    EXPECT_NEAR(f.scale, -0.5, 1e-6);
    EXPECT_NEAR(f.r, -1, 1e-6);
    // constant prediction: no slope, no r, drawn at the curve's mean
    f = fitPredicted({2, 2, 2}, curve.data(), 3);
    EXPECT_EQ(f.scale, 0);
    EXPECT_TRUE(std::isnan(f.r));
    EXPECT_EQ(fitPredicted({1}, curve.data(), 1).samples, 1);
    EXPECT_TRUE(std::isnan(fitPredicted({1}, curve.data(), 1).r));
    EXPECT_EQ(fitPredicted(pred, nullptr, 5).samples, 0);
}

// A sidecar the emulator wrote (DEFLATE, numpy's own headers): set
// TIMELINE_VALUES_CSV to a timeline written with --values to check it reads.
TEST(TimelineValues, ReadsTheEmulatorsFile) {
    const QString csv = qEnvironmentVariable("TIMELINE_VALUES_CSV");
    if (csv.isEmpty()) GTEST_SKIP() << "TIMELINE_VALUES_CSV not set";
    InstrTimeline t;
    QString err, note;
    ASSERT_TRUE(loadTimeline(csv, t, err)) << err.toStdString();
    ASSERT_TRUE(attachTimelineValues(csv, t, note)) << note.toStdString();
    int described = 0;
    for (size_t i = 0; i < t.rows.size(); i++) described += rowValueLines(t, i).isEmpty() ? 0 : 1;
    EXPECT_GT(described, static_cast<int>(t.rows.size()) / 2);
    std::printf("%zu rows, %d with values; row 0: %s\n", t.rows.size(), described,
                rowValueLines(t, 0).join(" | ").toUtf8().constData());
}

// --- Comparing timelines ---

namespace {

// A row of a diff fixture: its address, cycles, function, mnemonic, line, call.
struct DRow { uint32_t pc; int32_t cycles; const char* fn; const char* mn; int32_t line = 0; int32_t call = 0; };

uint32_t internStr(InstrTimeline& t, const QString& s) {
    auto it = std::find(t.strings.begin(), t.strings.end(), s);
    if (it != t.strings.end()) return static_cast<uint32_t>(it - t.strings.begin());
    t.strings.push_back(s);
    return static_cast<uint32_t>(t.strings.size() - 1);
}

InstrTimeline diffTimeline(const std::vector<DRow>& rs, const QString& sha = {}) {
    InstrTimeline t;
    t.strings = {QString()};
    int64_t cycle = 0;
    for (const auto& r : rs) {
        InstrTimeline::Row row;
        row.cycle = cycle;
        row.cycles = r.cycles;
        row.pc = r.pc;
        row.function = internStr(t, QString::fromLatin1(r.fn));
        row.mnemonic = internStr(t, QString::fromLatin1(r.mn));
        row.line = r.line;
        row.call = r.call;
        cycle += r.cycles;
        t.rows.push_back(row);
    }
    t.total_cycles = cycle;
    if (!sha.isEmpty()) t.meta.insert("elf_sha256", sha);
    return t;
}

// `n` instructions of "body", one cycle each but every 5th a 2-cycle load,
// at pcs from 0x1000.
std::vector<DRow> bodyRows(int n, uint32_t base = 0x1000, int call = 0) {
    std::vector<DRow> rs;
    for (int i = 0; i < n; i++)
        rs.push_back({base + 4u * static_cast<uint32_t>(i), i % 5 == 0 ? 2 : 1, "body", i % 5 == 0 ? "ldr" : "add",
                      100 + i, call});
    return rs;
}

}  // namespace

TEST(TimelineDiff, IdenticalTimelines) {
    const InstrTimeline a = diffTimeline(bodyRows(50));
    const TimelineDiff d = diffTimelines(a, a);
    EXPECT_EQ(d.key, DiffKey::Pc);
    EXPECT_TRUE(d.identical());
    EXPECT_EQ(d.same, 50);
    EXPECT_TRUE(d.hunks.empty());
    EXPECT_EQ(d.pairs.size(), 50u);
    EXPECT_EQ(d.cycles_a, d.cycles_b);
    EXPECT_TRUE(diffSummary(d, "b.csv").startsWith("The same 50 instructions in the same cycles as b.csv"));
}

// The old CSV had one extra row at the start: by row index everything
// mismatches; aligned, it is one row only in the other.
TEST(TimelineDiff, LeadingRowShift) {
    std::vector<DRow> rb = bodyRows(40);
    std::vector<DRow> ra = rb;
    rb.insert(rb.begin(), DRow{0x0ffc, 3, "trigger", "str"});
    const InstrTimeline a = diffTimeline(ra), b = diffTimeline(rb);
    const TimelineDiff d = diffTimelines(a, b);
    EXPECT_EQ(d.only_b, 1);
    EXPECT_EQ(d.only_a, 0);
    EXPECT_EQ(d.timing, 0);
    EXPECT_EQ(d.same, 40);
    ASSERT_EQ(d.hunks.size(), 1u);
    EXPECT_EQ(d.hunks[0].a0, 0);
    EXPECT_EQ(d.hunks[0].a1, 0);
    EXPECT_EQ(d.hunks[0].b0, 0);
    EXPECT_EQ(d.hunks[0].b1, 1);
    EXPECT_EQ(d.hunks[0].cycles_b, 3);
    EXPECT_EQ(d.cycles_b - d.cycles_a, 3);
    // Row k of A is row k + 1 of B.
    DiffMarks m;
    m.resize(a.rows.size());
    markDiff(d, m);
    EXPECT_EQ(m.other[0], 1);
    EXPECT_EQ(m.other[39], 40);
    ASSERT_EQ(m.gaps.size(), 1u);
    EXPECT_EQ(m.gaps[0], std::make_pair(0, 1));
    EXPECT_TRUE(diffSummary(d, "old.csv").contains("1 instruction only in old.csv"));
    EXPECT_TRUE(diffSummary(d, "old.csv").contains("3 cycles shorter than old.csv"));
}

// An older emulator numbers calls differently: not a difference.
TEST(TimelineDiff, IgnoresCallNumbers) {
    std::vector<DRow> ra = bodyRows(20), rb = bodyRows(20);
    for (auto& r : rb) r.call = 7;
    EXPECT_TRUE(diffTimelines(diffTimeline(ra), diffTimeline(rb)).identical());
}

TEST(TimelineDiff, InsertedRemovedAndTiming) {
    std::vector<DRow> ra = bodyRows(30), rb = bodyRows(30);
    ra.insert(ra.begin() + 10, DRow{0x2000, 1, "body", "nop", 500});   // only in A
    rb.erase(rb.begin() + 20);                                         // A's row 21 only in A
    rb.insert(rb.begin() + 25, DRow{0x3000, 1, "body", "mul", 600});   // only in B
    ra[3].cycles = 4;                                                  // slower in A
    const InstrTimeline a = diffTimeline(ra), b = diffTimeline(rb);
    const TimelineDiff d = diffTimelines(a, b);
    EXPECT_EQ(d.only_a, 2);
    EXPECT_EQ(d.only_b, 1);
    EXPECT_EQ(d.timing, 1);
    ASSERT_EQ(d.hunks.size(), 4u);
    EXPECT_EQ(d.hunks[0].a0, 3);
    EXPECT_EQ(d.hunks[0].timing, 1);
    EXPECT_EQ(d.hunks[0].cycles_a - d.hunks[0].cycles_b, 3);
    EXPECT_TRUE(diffHunkText(d.hunks[0], "b.csv").contains("+3 cycles here"));
    EXPECT_EQ(d.hunks[1].a0, 10);
    EXPECT_EQ(d.hunks[1].only_a, 1);
    EXPECT_EQ(d.hunks[2].a0, 21);
    EXPECT_EQ(d.hunks[3].only_b, 1);
    EXPECT_EQ(d.hunks[3].a0, d.hunks[3].a1);   // a place in A, no rows
    // Every row of each side appears once, in order.
    int last_a = -1, last_b = -1, na = 0, nb = 0;
    for (const auto& p : d.pairs) {
        if (p.a >= 0) { EXPECT_EQ(p.a, last_a + 1); last_a = p.a; na++; }
        if (p.b >= 0) { EXPECT_EQ(p.b, last_b + 1); last_b = p.b; nb++; }
    }
    EXPECT_EQ(na, static_cast<int>(a.rows.size()));
    EXPECT_EQ(nb, static_cast<int>(b.rows.size()));
    DiffMarks m;
    m.resize(a.rows.size());
    markDiff(d, m);
    EXPECT_EQ(m.op[3], static_cast<uint8_t>(DiffOp::Timing));
    EXPECT_EQ(m.op[10], static_cast<uint8_t>(DiffOp::OnlyA));
    EXPECT_EQ(m.other[10], -1);
    EXPECT_EQ(m.op[11], static_cast<uint8_t>(DiffOp::Same));
    EXPECT_EQ(m.other[11], 10);
    ASSERT_EQ(m.gaps.size(), 1u);
    EXPECT_EQ(m.gaps[0].first, d.hunks[3].a0);
}

// Another build moves the code: matched by function, line and mnemonic.
TEST(TimelineDiff, AnotherBuildMatchesByCode) {
    std::vector<DRow> ra = bodyRows(20, 0x1000), rb = bodyRows(20, 0x1400);
    const InstrTimeline a = diffTimeline(ra, "aa"), b = diffTimeline(rb, "bb");
    EXPECT_EQ(diffKeyFor(a, b), DiffKey::Code);
    EXPECT_TRUE(diffTimelines(a, b).identical());
    // The same hash: by address (and then every row differs).
    const InstrTimeline b2 = diffTimeline(rb, "AA"), a2 = diffTimeline(ra, "aa");
    EXPECT_EQ(diffKeyFor(a2, b2), DiffKey::Pc);
    EXPECT_EQ(diffTimelines(a2, b2).same, 0);
    // No hashes: an address holding another instruction says another build.
    std::vector<DRow> rc = ra;
    rc[2].mn = "mul";
    EXPECT_EQ(diffKeyFor(diffTimeline(ra), diffTimeline(rc)), DiffKey::Code);
    EXPECT_EQ(diffKeyFor(diffTimeline(ra), diffTimeline(ra)), DiffKey::Pc);
    // No addresses at all (an old CSV): by code.
    std::vector<DRow> rn = ra;
    for (auto& r : rn) r.pc = 0;
    EXPECT_EQ(diffKeyFor(diffTimeline(rn), diffTimeline(ra)), DiffKey::Code);
}

// Many calls of one function, one of them with an extra instruction: the
// function runs keep the rest in step.
TEST(TimelineDiff, RunsKeepTheRestInStep) {
    std::vector<DRow> ra, rb;
    for (int k = 0; k < 50; k++) {
        for (const auto& r : bodyRows(12, 0x1000, k)) { ra.push_back(r); rb.push_back(r); }
        ra.push_back({0x5000, 1, "helper", "bx"});
        rb.push_back({0x5000, 1, "helper", "bx"});
        if (k == 30) rb.push_back({0x5004, 2, "helper", "pop"});
    }
    const TimelineDiff d = diffTimelines(diffTimeline(ra), diffTimeline(rb));
    EXPECT_EQ(d.only_b, 1);
    EXPECT_EQ(d.only_a, 0);
    ASSERT_EQ(d.hunks.size(), 1u);
    EXPECT_EQ(d.hunks[0].a0, 31 * 13);
    EXPECT_FALSE(d.approximate);
}

// Large and fast; a stretch with nothing in common doesn't hang.
TEST(TimelineDiff, LargeAndUnrelated) {
    std::vector<DRow> ra, rb;
    for (int k = 0; k < 2000; k++)
        for (const auto& r : bodyRows(100, 0x1000, k)) { ra.push_back(r); rb.push_back(r); }
    rb[123456].cycles = 9;
    rb.erase(rb.begin() + 50000);
    const auto t0 = std::chrono::steady_clock::now();
    TimelineDiff d = diffTimelines(diffTimeline(ra), diffTimeline(rb));
    EXPECT_EQ(d.only_a, 1);
    EXPECT_EQ(d.timing, 1);
    EXPECT_EQ(d.same, 200000 - 2);
    // Two unrelated streams (every address differs).
    std::vector<DRow> rc;
    for (int i = 0; i < 100000; i++) rc.push_back({0x8000u + 4u * static_cast<uint32_t>(i), 1, "other", "eor"});
    d = diffTimelines(diffTimeline(ra), diffTimeline(rc));
    EXPECT_EQ(d.same + d.timing, 0);
    EXPECT_EQ(d.only_a, 200000);
    EXPECT_EQ(d.only_b, 100000);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    EXPECT_LT(s, 20.0);
    std::printf("two diffs of 200k rows: %.2f s\n", s);
}

TEST(TimelineDiff, RowRangesOfOneTimeline) {
    std::vector<DRow> rs = bodyRows(10);
    for (const auto& r : bodyRows(10)) rs.push_back(r);
    rs[14].cycles = 5;
    const InstrTimeline t = diffTimeline(rs);
    const TimelineDiff d = diffTimelineRows(t, 10, 20, t, 0, 10, DiffKey::Pc);
    EXPECT_EQ(d.timing, 1);
    ASSERT_EQ(d.hunks.size(), 1u);
    EXPECT_EQ(d.hunks[0].a0, 14);
    EXPECT_EQ(d.hunks[0].b0, 4);
    // Out-of-range bounds are clamped.
    const TimelineDiff all = diffTimelineRows(t, -5, 99, t, 0, 20, DiffKey::Pc);
    EXPECT_EQ(all.pairs.size(), 20u);
    EXPECT_TRUE(all.identical());
}

namespace {
// Iterations of "step" (8 rows each), with the exact heads in the meta so
// iterationOfRows doesn't depend on call numbering.
std::vector<DRow> stepRows(int k) {
    std::vector<DRow> rs;
    rs.push_back({0x100, 1, "step", "push", 10, k});
    for (int j = 0; j < 6; j++) rs.push_back({0x104u + 4u * static_cast<uint32_t>(j), 1, "step", "add", 11 + j, k});
    rs.push_back({0x11c, 2, "step", "pop", 17, k});
    return rs;
}
std::vector<int> iterOf(const InstrTimeline& t) {
    return iterationOfRows(t, internStr(const_cast<InstrTimeline&>(t), "step"), false);
}
}  // namespace

TEST(IterationDiff, ConstantTime) {
    std::vector<DRow> rs;
    for (int k = 0; k < 6; k++) for (const auto& r : stepRows(k)) rs.push_back(r);
    const InstrTimeline t = diffTimeline(rs);
    const IterationDiff d = diffIterations(t, iterOf(t));
    EXPECT_EQ(d.n_iter, 6);
    EXPECT_TRUE(d.constantTime());
    EXPECT_TRUE(d.differing.empty());
    EXPECT_EQ(iterationDiffSummary(d), "All 6 iterations run the same instructions in the same cycles.");
    // Fewer than two: nothing to say.
    EXPECT_TRUE(iterationDiffSummary(diffIterations(t, std::vector<int>(t.rows.size(), 0))).isEmpty());
    EXPECT_EQ(diffIterations(t, {}).n_iter, 0);   // not the timeline's rows
}

TEST(IterationDiff, FlagsTimingAndControlFlow) {
    std::vector<DRow> rs;
    for (int k = 0; k < 6; k++) {
        std::vector<DRow> it = stepRows(k);
        if (k == 2) it[3].cycles = 3;                                       // a data-dependent stall
        if (k == 4) it.insert(it.begin() + 5, DRow{0x200, 1, "step", "b", 40, k});   // a branch taken
        for (const auto& r : it) rs.push_back(r);
    }
    const InstrTimeline t = diffTimeline(rs);
    const IterationDiff d = diffIterations(t, iterOf(t));
    EXPECT_EQ(d.ref, 1);   // the first of the most common shape that isn't an edge
    EXPECT_FALSE(d.constantTime());
    EXPECT_EQ(d.timing, 1);
    EXPECT_EQ(d.control, 1);
    ASSERT_EQ(d.differing.size(), 2u);
    EXPECT_EQ(d.differing[0].iter, 2);
    EXPECT_EQ(d.differing[0].diff.hunks[0].a0, 2 * 8 + 3);
    EXPECT_EQ(d.differing[0].diff.hunks[0].b0, 8 + 3);
    EXPECT_EQ(d.differing[1].iter, 4);
    EXPECT_EQ(d.differing[1].diff.only_a, 1);
    const QString s = iterationDiffSummary(d);
    EXPECT_TRUE(s.startsWith("Not constant time: compared with iteration 1")) << s.toStdString();
    EXPECT_TRUE(s.contains("iteration 4 runs other instructions")) << s.toStdString();
    EXPECT_TRUE(s.contains("iteration 2 takes a different number of cycles")) << s.toStdString();
    // The marks of every differing iteration share one DiffMarks.
    DiffMarks m;
    m.resize(t.rows.size());
    for (const auto& it : d.differing) markDiff(it.diff, m);
    EXPECT_EQ(m.op[2 * 8 + 3], static_cast<uint8_t>(DiffOp::Timing));
    EXPECT_EQ(m.other[2 * 8 + 3], 8 + 3);
    EXPECT_EQ(m.op[4 * 8 + 5], static_cast<uint8_t>(DiffOp::OnlyA));
    EXPECT_EQ(m.op[0], 0);
}

// The window's last iteration runs on into what follows the loop, the first
// starts with the trigger code: edges, not a constant-time problem.
TEST(IterationDiff, EdgesAreNotCounted) {
    std::vector<DRow> rs;
    for (int k = 0; k < 4; k++) {
        std::vector<DRow> it = stepRows(k);
        if (k == 0) it.erase(it.begin(), it.begin() + 2);   // the window opens mid-iteration
        for (const auto& r : it) rs.push_back(r);
    }
    rs.pop_back();                                    // the window closes before the last pop
    rs.push_back({0x400, 1, "step", "ret", 90, 3});   // after the loop, still counted with the last
    const InstrTimeline t = diffTimeline(rs);
    // Iteration 0 starts at row 0 (window_starts_iteration), the rest at each push.
    std::vector<int> iter(t.rows.size());
    for (size_t i = 0; i < iter.size(); i++) iter[i] = i < 6 ? 0 : std::min(3, static_cast<int>((i - 6) / 8) + 1);
    const IterationDiff d = diffIterations(t, iter);
    EXPECT_TRUE(d.constantTime()) << iterationDiffSummary(d).toStdString();
    ASSERT_EQ(d.differing.size(), 2u);
    EXPECT_TRUE(d.differing[0].edge);
    EXPECT_TRUE(d.differing[1].edge);
    EXPECT_TRUE(iterationDiffSummary(d).contains("apart from the window's start and end"));
    // A difference in the middle of the last iteration is not an edge.
    std::vector<DRow> rm = rs;
    rm[6 + 2 * 8 + 3].cycles = 4;
    const InstrTimeline tm = diffTimeline(rm);
    EXPECT_EQ(diffIterations(tm, iter).timing + diffIterations(tm, iter).control, 1);
}

// A real timeline: set TIMELINE_DIFF_CSV to one with at least two ladder
// iterations. Its iterations are compared, and it against itself with the
// first row cut off (the leading-row shift of an older emulator).
TEST(TimelineDiff, RealFile) {
    const QString csv = qEnvironmentVariable("TIMELINE_DIFF_CSV");
    if (csv.isEmpty()) GTEST_SKIP() << "TIMELINE_DIFF_CSV not set";
    InstrTimeline t;
    QString err;
    ASSERT_TRUE(loadTimeline(csv, t, err)) << err.toStdString();
    int first = -1, last = -1;
    const int n = timelineIterations(t, first, last) ? std::abs(first - last) + 1 : 0;
    const uint32_t fn = guessPeriodFunction(t, n);
    const IterationDiff id = diffIterations(t, iterationOfRows(t, fn, t.meta.value("gated").toBool()));
    std::printf("%s\n", iterationDiffSummary(id).toUtf8().constData());
    for (const auto& it : id.differing)
        for (const auto& h : it.diff.hunks)
            std::printf("  iteration %d%s: rows %d-%d: %s\n", it.iter, it.edge ? " (edge)" : "", h.a0, h.a1,
                        diffHunkText(h, QString("iteration %1").arg(id.ref)).toUtf8().constData());
    InstrTimeline cut = t;
    cut.rows.erase(cut.rows.begin());
    const TimelineDiff d = diffTimelines(cut, t);
    std::printf("%s\n", diffSummary(d, "the original").toUtf8().constData());
    EXPECT_EQ(d.only_b, 1);
    EXPECT_EQ(d.same, static_cast<int>(cut.rows.size()));
}

// --- Measuring the clock, and how straight the anchors lie ---

namespace {

// A mean trace as the device makes it: a spike at every clock edge, decaying
// within the cycle, its height varying with what the cycle ran, plus noise.
std::vector<float> clockedTrace(double clock_mhz, double rate_msps, int64_t n, double noise, unsigned seed = 1) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> amp(0.5f, 1.5f);
    std::normal_distribution<float> nz(0.f, static_cast<float>(noise));
    const auto cycles = static_cast<size_t>(static_cast<double>(n) * clock_mhz / rate_msps) + 2;
    std::vector<float> a(cycles);
    for (float& v : a) v = amp(rng);
    std::vector<float> x(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; i++) {
        const double t = static_cast<double>(i) * clock_mhz / rate_msps;
        const double frac = t - std::floor(t);
        x[static_cast<size_t>(i)] = 0.3f + a[static_cast<size_t>(t)] * static_cast<float>(std::exp(-8 * frac)) + nz(rng);
    }
    return x;
}

}  // namespace

// The clock line is found between the FFT's bins: a 0.09 % error in the Clock
// box (7.37 against the device's 7.3635 MHz) is what this has to tell.
TEST(MeasureClock, FindsTheLineBetweenBins) {
    const double clock = 7.3635, rate = 625;
    const std::vector<float> x = clockedTrace(clock, rate, 300000, 0.5);
    const ClockMeasure m = measureClock(x.data(), static_cast<int64_t>(x.size()), rate, 7.37);
    ASSERT_FALSE(std::isnan(m.mhz)) << m.why.toStdString();
    EXPECT_NEAR(m.mhz, clock, 1e-4);              // ~14 ppm, a sixth of a bin
    EXPECT_LT(m.resolution_mhz, 1e-3);
    EXPECT_GT(m.prominence_db, 20);
    // From a guess 2.5 % off, too.
    const ClockMeasure far = measureClock(x.data(), static_cast<int64_t>(x.size()), rate, clock * 1.025);
    EXPECT_NEAR(far.mhz, clock, 1e-4);
}

// Another sample rate in the box scales the answer, but R = rate / clock (all
// the mapping uses) comes out the same.
TEST(MeasureClock, RIsRightWhateverTheRateBox) {
    const std::vector<float> x = clockedTrace(7.3635, 625, 200000, 0.3, 2);
    const ClockMeasure a = measureClock(x.data(), static_cast<int64_t>(x.size()), 625, 7.37);
    const ClockMeasure b = measureClock(x.data(), static_cast<int64_t>(x.size()), 500, 7.37 * 500 / 625);
    ASSERT_FALSE(std::isnan(a.mhz));
    ASSERT_FALSE(std::isnan(b.mhz));
    EXPECT_NEAR(625 / a.mhz, 500 / b.mhz, 1e-3);
    EXPECT_NEAR(625 / a.mhz, 625 / 7.3635, 2e-3);
}

// Only the first max_samples are used; the line is still found.
TEST(MeasureClock, CapsTheLength) {
    const std::vector<float> x = clockedTrace(12.0, 500, 100000, 0.2, 3);
    const ClockMeasure m = measureClock(x.data(), static_cast<int64_t>(x.size()), 500, 12.1, 0.03, 20000);
    ASSERT_FALSE(std::isnan(m.mhz)) << m.why.toStdString();
    EXPECT_NEAR(m.mhz, 12.0, 2e-3);
    EXPECT_NEAR(m.resolution_mhz, 500.0 / 65536, 1e-9);   // 20000 → 32768, doubled
}

TEST(MeasureClock, NoLineNoAnswer) {
    // Noise only: whatever wins the band stands barely above the rest.
    std::mt19937 rng(4);
    std::normal_distribution<float> nz(0.f, 1.f);
    std::vector<float> noise(100000);
    for (float& v : noise) v = nz(rng);
    const ClockMeasure m = measureClock(noise.data(), 100000, 625, 7.37);
    EXPECT_TRUE(std::isnan(m.mhz) || m.prominence_db < 15) << m.prominence_db;

    // The guess far from the clock: the band holds no line, or only noise.
    const std::vector<float> x = clockedTrace(7.3635, 625, 100000, 0.3, 5);
    const ClockMeasure off = measureClock(x.data(), 100000, 625, 9.0);
    EXPECT_TRUE(std::isnan(off.mhz) || off.prominence_db < 15) << off.mhz;

    // The band runs into a line just outside it: on its edge, refused.
    const ClockMeasure edge = measureClock(x.data(), 100000, 625, 7.3635 * 1.035);
    EXPECT_TRUE(std::isnan(edge.mhz));
    EXPECT_TRUE(edge.why.contains("edge")) << edge.why.toStdString();

    std::vector<float> flat(1000, 2.f);
    EXPECT_TRUE(std::isnan(measureClock(flat.data(), 1000, 625, 7.37).mhz));
    EXPECT_TRUE(std::isnan(measureClock(x.data(), 100000, 10, 7.37).mhz));   // above Nyquist
    EXPECT_TRUE(std::isnan(measureClock(x.data(), 10, 625, 7.37).mhz));      // too short
    EXPECT_TRUE(std::isnan(measureClock(x.data(), 100000, 0, 7.37).mhz));
}

TEST(AnchorLine, SlopeAndResiduals) {
    EXPECT_TRUE(std::isnan(anchorLine({}).slope));
    EXPECT_TRUE(std::isnan(anchorLine({{5, 100}}).slope));
    EXPECT_TRUE(std::isnan(anchorLine({{5, 100}, {5, 200}}).slope));   // one cycle: no line
    const AnchorLine two = anchorLine({{0, 1000}, {5000, 1000 + 5000 * 84.88}});
    EXPECT_NEAR(two.slope, 84.88, 1e-9);
    EXPECT_NEAR(two.intercept, 1000, 1e-6);
    EXPECT_NEAR(two.rms, 0, 1e-6);
    // Heads 5004 cycles apart on R = 84.88, one 30 samples late, at cycles
    // in the millions (the sums are centred, so no precision is lost).
    std::vector<std::pair<double, double>> a;
    for (int k = 0; k < 5; k++) {
        const double c = 2e6 + 5004.0 * k;
        a.emplace_back(c, 7e6 + 84.88 * c + (k == 2 ? 30 : 0));
    }
    const AnchorLine l = anchorLine(a);
    ASSERT_EQ(l.residual.size(), 5u);
    EXPECT_NEAR(l.slope, 84.88, 1e-6);   // the late one is in the middle: no tilt
    EXPECT_NEAR(l.residual[2], 24, 1e-6);   // 30 less its share (30/5) of the shifted line
    EXPECT_NEAR(l.residual[0], -6, 1e-6);
    EXPECT_NEAR(l.rms, std::sqrt((24.0 * 24 + 4 * 36) / 5), 1e-6);
}

// --- Warnings by severity ---

TEST(CheckTimeline, KindsSortMostSevereFirst) {
    QTemporaryDir cap;
    InstrTimeline t = threeIterations();
    t.dep_column = true;
    t.strings.push_back("c61");
    t.rows[6].dep = static_cast<uint32_t>(t.strings.size() - 1);
    t.rows[6].dep_kind = KeyDep::Control;
    t.meta["entry"] = "f";
    t.meta["instructions"] = 13;
    t.meta["replay"] = QJsonObject{{"capture", cap.path()}, {"trace", 2}, {"match", false},
                                   {"labels", QJsonObject{{"key", false}}}};
    t.total_cycles = 16000;
    // Found in this order: function (provenance), replay, control flow
    // (finding), cut short, past the end of the plot (mapping).
    const auto w = checkTimelineKinds(t, {}, "g", {}, {}, mapR(85, 10000), 1000000, 0);
    ASSERT_EQ(w.size(), 5u);
    EXPECT_EQ(w[0].kind, WarningKind::Replay);
    EXPECT_EQ(w[1].kind, WarningKind::CutShort);
    EXPECT_EQ(w[2].kind, WarningKind::Provenance);
    EXPECT_TRUE(w[2].text.contains("not g")) << w[2].text.toStdString();
    EXPECT_EQ(w[3].kind, WarningKind::Mapping);
    EXPECT_EQ(w[4].kind, WarningKind::Finding);
    // Emulating again helps only where the file and the setup disagree.
    EXPECT_FALSE(w[0].emulateFixes());
    EXPECT_TRUE(w[1].emulateFixes());
    EXPECT_TRUE(w[2].emulateFixes());
    EXPECT_FALSE(w[3].emulateFixes());
    EXPECT_FALSE(w[4].emulateFixes());
    // checkTimeline is the same texts in the same order.
    const QStringList texts = checkTimeline(t, {}, "g", {}, {}, mapR(85, 10000), 1000000, 0);
    ASSERT_EQ(texts.size(), 5);
    for (int i = 0; i < 5; i++) EXPECT_EQ(texts[i], w[static_cast<size_t>(i)].text);
}

// --- Finding an instruction ---

TEST(FindRow, ByTextAddressAndLine) {
    QTemporaryDir dir;
    InstrTimeline t;
    QString err;
    ASSERT_TRUE(loadTimeline(writeFile(dir, kSample), t, err)) << err.toStdString();
    // Text: a part of the mnemonic or the function, any case; wraps around.
    EXPECT_EQ(findRow(t, "UMAAL", -1), 1);
    EXPECT_EQ(findRow(t, "eor", 1), 4);
    EXPECT_EQ(findRow(t, "eor", 4), 4);            // the only one: itself, after wrapping
    EXPECT_EQ(findRow(t, "g", -1), 3);             // the function g (no mnemonic has a g)
    EXPECT_EQ(findRow(t, "str.w r0", -1), 3);      // mnemonic and operands
    EXPECT_EQ(findRow(t, "xyz", -1), -1);
    EXPECT_EQ(findRow(t, "  ", -1), -1);
    // Backwards, and wrapping from the first.
    EXPECT_EQ(findRow(t, "f", 4, -1), 2);   // rows 0-2 and 4 are in f (row 3 in g)
    EXPECT_EQ(findRow(t, "push", 0, -1), 0);
    EXPECT_EQ(findRow(t, "eor", -1, -1), 4);
    // An address, with 0x or a trailing h.
    EXPECT_EQ(findRow(t, "0x400100", -1), 3);
    EXPECT_EQ(findRow(t, "0040001Ch", -1), 4);
    EXPECT_EQ(findRow(t, "0x999", -1), -1);
    // A source line, the file by the end of its name, or any file.
    EXPECT_EQ(findRow(t, "f.c:13", -1), 1);
    EXPECT_EQ(findRow(t, "f.c:13", 1), 2);
    EXPECT_EQ(findRow(t, ":14", -1), 4);
    EXPECT_EQ(findRow(t, "g.c:13", -1), -1);
}
