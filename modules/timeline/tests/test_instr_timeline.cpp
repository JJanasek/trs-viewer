// The instruction timeline module's core: reading sca-sim-trace's CSV and
// mapping cycles to samples.

#include <gtest/gtest.h>
#include "instr_timeline.h"

#include "npz.h"

#include <QDir>
#include <QFile>
#include <QTemporaryDir>

#include <cmath>
#include <cstdlib>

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
