// Step 5 of the native emulator: what the timeline dialog runs
// (modules/timeline/timeline_native_gui.cpp) — its argument list and cache
// names, the native/Python choice, a run with cancel, and runs of the ref1
// and ref6 commands as the dialog builds them, read back with the viewer's
// own loader.
//  * TRS_EMU_REF_DIR: a folder with sca-sim-trace's ref1_aes_simm3 and
//    ref6_ladder64_gate_it62 timelines (the step's parity references);
//    without it those two tests skip. The ELF-based tests skip when the ELFs
//    are not on this machine.
#include "instr_timeline.h"
#include "timeline_cli.h"
#include "timeline_native_gui.h"

#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QFileInfo>

#include <gtest/gtest.h>

#include <atomic>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace {

QString home() { return QString::fromLocal8Bit(qgetenv("HOME")); }
QString aesElf() { return home() + "/sca/sca-sim-trace/firmware/aes128/aes128.elf"; }
QString profFullElf() { return home() + "/sca25519/cw/sca25519_cw_st/sca25519_prof_full-CW308_SAM4S.elf"; }

std::string readFile(const QString& p) {
    std::ifstream f(p.toStdString(), std::ios::binary);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}
// the file from line 3 on (the CSV header and rows)
std::string body(const std::string& file) {
    size_t k = file.find('\n');
    k = k == std::string::npos ? k : file.find('\n', k + 1);
    return k == std::string::npos ? std::string() : file.substr(k + 1);
}
QString tempDir() {
    char t[] = "/tmp/trs-emu-gui-XXXXXX";
    const char* d = ::mkdtemp(t);
    return QString::fromLocal8Bit(d ? d : "/tmp");
}

} // namespace

TEST(TimelineNative, ArgsAndCacheNames) {
    const QStringList a = timelineRunArgs("/f/x.elf", "fn", "/c/o.csv", "gate", "auto",
                                          "--buf 32 --set \"a=1:1\"", true);
    EXPECT_EQ(a, (QStringList{"/f/x.elf", "fn", "--out", "/c/o.csv", "--window", "gate", "--buf", "32", "--set",
                              "a=1:1", "--values"}));
    const QStringList b = timelineRunArgs("/f/x.elf", "fn", "/c/o.csv", "call", "sam4s", "", false);
    EXPECT_EQ(b, (QStringList{"/f/x.elf", "fn", "--out", "/c/o.csv", "--window", "call", "--target", "sam4s"}));

    // The Python name is the one the dialog always used; the native one differs.
    const QString py = timelineCacheFile("/c", "/f/x.elf", "fn", " --buf  32 ", "gate", "auto", false);
    const QByteArray what = QByteArray("--buf 32|gate|auto");
    EXPECT_EQ(py, "/c/x_fn_" + QString::fromLatin1(QCryptographicHash::hash(what, QCryptographicHash::Sha1)
                                                       .toHex().left(8)) + ".timeline.csv");
    const QString nat = timelineCacheFile("/c", "/f/x.elf", "fn", " --buf  32 ", "gate", "auto", true);
    EXPECT_NE(nat, py);
    EXPECT_EQ(nat, "/c/x_fn_" + QString::fromLatin1(QCryptographicHash::hash(what + "|native",
                                                                             QCryptographicHash::Sha1)
                                                         .toHex().left(8)) + ".timeline.csv");
}

// The dialog loads the file it named (--out <cache>): Arguments that write
// elsewhere, another kind of file or none are refused before the run.
TEST(TimelineNative, UserArgsProblem) {
    for (const char* ok : {"", "--buf 32 --set \"a=1:1\"", "--capture /d --trace 2", "--values --inline",
                           "--c /d",            // --capture to Python, ambiguous natively: a usage error
                           "--h x", "--l",      // ambiguous (--host-dir, --legacy-window)
                           "--arg -1", "--set x -- --out"})
        EXPECT_TRUE(timelineUserArgsProblem(ok).isEmpty()) << ok;
    for (const char* bad : {"--out x.csv", "--out=x.csv", "-o x.csv", "-ox.csv", "--o x", "--ou=x",
                            "--cycles-only", "--cy", "--list-functions", "--li", "--features", "--f",
                            "-h", "--help", "--he", "--buf 32 --out \"a b.csv\""})
        EXPECT_FALSE(timelineUserArgsProblem(bad).isEmpty()) << bad;
    // what the native parser takes for --out is refused (it would have won over the cache's)
    emu::TimelineRequest req;
    std::string err;
    ASSERT_EQ(emu::parseTimelineArgs({"e.elf", "f", "--out", "c.csv", "--o", "u.csv"}, req, err), 0) << err;
    EXPECT_EQ(req.out.value_or(""), "u.csv");
}

// Fill in from a capture: --capture whenever the emulator that will run it replays.
TEST(TimelineNative, CaptureReplayWanted) {
    // Auto: native runs what it accepts, Python only what native refuses
    EXPECT_TRUE(captureReplayWanted("Auto", false, true));    // no sca-sim-trace (or no replay.py)
    EXPECT_TRUE(captureReplayWanted("Auto", true, false));
    EXPECT_FALSE(captureReplayWanted("Auto", false, false));  // native refuses, Python can't replay
    EXPECT_TRUE(captureReplayWanted("Native", false, false));
    EXPECT_FALSE(captureReplayWanted("Python", false, true));
    EXPECT_TRUE(captureReplayWanted("Python", true, false));
    EXPECT_FALSE(captureReplayWanted("", false, true));       // no native emulator built in
}

TEST(TimelineNative, PickAndStatusNote) {
    using P = TimelineEmulatorPick;
    // Auto: native whenever it takes the run, else Python; Native: never Python
    EXPECT_EQ(pickTimelineEmulator("Auto", true), P::Native);
    EXPECT_EQ(pickTimelineEmulator("Auto", false), P::Python);
    EXPECT_EQ(pickTimelineEmulator("Native", true), P::Native);
    EXPECT_EQ(pickTimelineEmulator("Native", false), P::Refuse);
    EXPECT_EQ(pickTimelineEmulator("Python", true), P::Python);
    EXPECT_EQ(pickTimelineEmulator("", true), P::Python);   // no native emulator built in

    EXPECT_EQ(timelineEmulatorNote("native", ""), ", by the native emulator");
    EXPECT_EQ(timelineEmulatorNote("native", "ignored"), ", by the native emulator");
    EXPECT_EQ(timelineEmulatorNote("Python", ""), ", by the Python emulator");
    EXPECT_EQ(timelineEmulatorNote("Python", "capture replay (--capture): x"),
              ", by the Python emulator (the built-in one can't do this run: capture replay (--capture): x)");
    EXPECT_EQ(timelineEmulatorNote("", "x"), "");
}

// The native file says which emulator wrote it, and the viewer reads that.
TEST(TimelineNative, MetaNamesTheEmulator) {
    if (!QFileInfo::exists(aesElf())) GTEST_SKIP() << "sca-sim-trace's AES ELF not on this machine";
    const QString dir = tempDir(), out = dir + "/m.timeline.csv";
    QString why;
    const QStringList args = timelineRunArgs(aesElf(), "aes128_encrypt_with_key", out, "auto", "sim-m3",
                                             "--buf 16 --buf 16 --buf 176", false);
    const NativeTimelineResult r = runNativeTimeline(args, nullptr, {}, {});
    ASSERT_EQ(r.code, 0) << r.errors.toStdString();
    InstrTimeline tl;
    QString err;
    ASSERT_TRUE(loadTimeline(out, tl, err)) << err.toStdString();
    EXPECT_EQ(tl.meta.value("scasim").toObject().value("emulator").toString(), "native");
    EXPECT_EQ(timelineEmulator(tl.meta), "native");
    QFile::remove(out);
    EXPECT_TRUE(QDir().rmdir(dir));
}

// What Fill in asks in Auto on a real capture: its --capture arguments run natively.
TEST(TimelineNative, AutoFillInReplaysARealCapture) {
    const QString cap = home() + "/sca/pico_capture/out/stock_ladder64_15k";
    if (!QFileInfo::exists(cap + "/meta.json") || !QFileInfo::exists(profFullElf()))
        GTEST_SKIP() << "capture or ELF not on this machine";
    CaptureSetup c;
    QString err, why;
    ASSERT_TRUE(readCaptureSetup(cap, c, err, true)) << err.toStdString();
    ASSERT_TRUE(c.args.startsWith("--capture ")) << c.args.toStdString();
    EXPECT_TRUE(nativeTimelineSupports(timelineRunArgs(profFullElf(), c.function, "-", c.window, "auto", c.args,
                                                       false),
                                       why))
        << why.toStdString();
    EXPECT_TRUE(captureReplayWanted("Auto", false, true));
}

TEST(TimelineNative, Supports) {
    QString why;
    ASSERT_TRUE(nativeTimelineAvailable(&why)) << why.toStdString();
    EXPECT_TRUE(nativeTimelineSupports(timelineRunArgs("x.elf", "f", "o.csv", "auto", "auto",
                                                       "--buf 32 --inline --mark f", true), why));
    // capture replay is native (the sca25519 target); a folder that isn't a
    // capture runs natively too and fails with Python's own message
    EXPECT_TRUE(nativeTimelineSupports(timelineRunArgs("x.elf", "f", "o.csv", "gate", "auto",
                                                       "--capture /some/dir --trace 2", true), why))
        << why.toStdString();
    // a usage error is reported, not run
    EXPECT_FALSE(nativeTimelineSupports(timelineRunArgs("x.elf", "f", "o.csv", "auto", "auto",
                                                        "--bogus", false), why));
    EXPECT_TRUE(why.startsWith("error: unrecognized arguments")) << why.toStdString();
}

TEST(TimelineNative, ListFunctions) {
    if (!QFileInfo::exists(profFullElf())) GTEST_SKIP() << "prof_full ELF not on this machine";
    QStringList names;
    QString err;
    ASSERT_TRUE(nativeListFunctions(profFullElf(), names, err)) << err.toStdString();
    EXPECT_TRUE(names.contains("crypto_scalarmult_curve25519"));
    EXPECT_TRUE(names.contains("fe25519_mul_asm"));
    EXPECT_FALSE(nativeListFunctions("/nonexistent.elf", names, err));
    EXPECT_FALSE(err.isEmpty());
}

// Stop in the middle of a long recorded call: the run says cancelled and
// leaves nothing behind (no CSV, no sidecar, no temporary file).
TEST(TimelineNative, CancelMidRunLeavesNoFile) {
    if (!QFileInfo::exists(profFullElf())) GTEST_SKIP() << "prof_full ELF not on this machine";
    const QString dir = tempDir();
    const QString out = dir + "/x.timeline.csv";
    std::atomic<bool> cancel{false};
    int64_t seen = 0;
    QStringList lines;
    const QStringList args = timelineRunArgs(profFullElf(), "crypto_scalarmult_base_curve25519", out, "call",
                                             "auto", "--buf 32 --max-rows 0", true);
    const NativeTimelineResult r = runNativeTimeline(
        args, &cancel, [&](const QString& s) { lines << s; },
        [&](int64_t done, int64_t) {
            seen = done;
            cancel = true;   // the first progress report: well inside the call
        });
    EXPECT_GT(seen, 0);
    EXPECT_TRUE(r.cancelled);
    EXPECT_EQ(r.code, 1);
    EXPECT_TRUE(r.errors.endsWith("cancelled")) << r.errors.toStdString();
    EXPECT_FALSE(QFileInfo::exists(out));
    EXPECT_TRUE(QDir(dir).entryList(QDir::AllEntries | QDir::NoDotAndDotDot | QDir::Hidden).isEmpty());
    EXPECT_TRUE(QDir().rmdir(dir));

    // cancelled before it starts: the same
    const QString dir2 = tempDir();
    std::atomic<bool> pre{true};
    const NativeTimelineResult r2 = runNativeTimeline(
        timelineRunArgs(profFullElf(), "fe25519_mul_asm", dir2 + "/y.timeline.csv", "call", "auto",
                        "--buf 32 --buf 32 --buf 32", true),
        &pre, nullptr, nullptr);
    EXPECT_TRUE(r2.cancelled);
    EXPECT_TRUE(QDir(dir2).entryList(QDir::AllEntries | QDir::NoDotAndDotDot | QDir::Hidden).isEmpty());
    EXPECT_TRUE(QDir().rmdir(dir2));
}

TEST(TimelineNative, ErrorTextAsPython) {
    if (!QFileInfo::exists(aesElf())) GTEST_SKIP() << "aes128 ELF not on this machine";
    const QString dir = tempDir();
    // E2: two buffers only -> an unmapped write
    const NativeTimelineResult r = runNativeTimeline(
        timelineRunArgs(aesElf(), "aes128_encrypt_with_key", dir + "/e.timeline.csv", "auto", "sim-m3",
                        "--buf 00112233445566778899aabbccddeeff --buf 000102030405060708090a0b0c0d0e0f", false),
        nullptr, nullptr, nullptr);
    EXPECT_EQ(r.code, 1);
    EXPECT_FALSE(r.cancelled);
    EXPECT_EQ(r.errors.section('\n', -1).toStdString(),
              "RuntimeError: emulation fault at pc=0x08000048: Invalid memory write (UC_ERR_WRITE_UNMAPPED)");
    EXPECT_FALSE(QFileInfo::exists(dir + "/e.timeline.csv"));
    EXPECT_TRUE(QDir().rmdir(dir));
}

namespace {

// One reference command as the dialog builds it: run natively into a temp
// folder, the rows compared with Python's, the file read back with the
// viewer's loader (and its sidecar attached).
void runAsDialog(const QString& ref, const QString& elf, const QString& fn, const QString& window,
                 const QString& target, const QString& userArgs) {
    const QString refDir = QString::fromLocal8Bit(qgetenv("TRS_EMU_REF_DIR"));
    if (refDir.isEmpty() || !QFileInfo::exists(refDir + "/" + ref))
        GTEST_SKIP() << "TRS_EMU_REF_DIR has no " << ref.toStdString();
    if (!QFileInfo::exists(elf)) GTEST_SKIP() << elf.toStdString() << " not on this machine";
    const QString dir = tempDir();
    const QString out = timelineCacheFile(dir, elf, fn, userArgs, window, target, true);
    const QStringList args = timelineRunArgs(elf, fn, out, window, target, userArgs, true);
    QString why;
    ASSERT_TRUE(nativeTimelineSupports(args, why)) << why.toStdString();
    const NativeTimelineResult r = runNativeTimeline(args, nullptr, nullptr, nullptr);
    ASSERT_EQ(r.code, 0) << r.errors.toStdString();
    EXPECT_FALSE(r.summary.isEmpty());
    const std::string mine = readFile(out), theirs = readFile(refDir + "/" + ref);
    EXPECT_EQ(mine.rfind("# scasim-timeline 1\n# {", 0), 0u);
    EXPECT_TRUE(body(mine) == body(theirs)) << "rows differ from " << ref.toStdString();

    InstrTimeline tl;
    QString err, note;
    ASSERT_TRUE(loadTimeline(out, tl, err)) << err.toStdString();
    EXPECT_TRUE(attachTimelineValues(out, tl, note)) << note.toStdString();
    EXPECT_TRUE(tl.hasValues()) << note.toStdString();
    QFile::remove(out);
    QFile::remove(QString(out).replace(".csv", ".values.npz"));
    EXPECT_TRUE(QDir().rmdir(dir));
}

} // namespace

TEST(TimelineNative, Ref1AsTheDialogRunsIt) {
    runAsDialog("ref1_aes_simm3.timeline.csv", aesElf(), "aes128_encrypt_with_key", "auto", "sim-m3",
                "--buf 00112233445566778899aabbccddeeff --buf 000102030405060708090a0b0c0d0e0f --buf 176");
}

TEST(TimelineNative, Ref6AsTheDialogRunsIt) {
    runAsDialog("ref6_ladder64_gate_it62.timeline.csv", profFullElf(), "crypto_scalarmult_curve25519", "gate",
                "auto",
                "--buf 32 --buf a302110b99c97b8af025239f50f8489b8ec55f6140e42321ea5034f29d63f323 "
                "--set g_sca_trig_region=5:1 --set g_sca_trig_first=62:2 --set g_sca_trig_last=62:2 "
                "--mark curve25519_ladderstep");
}
