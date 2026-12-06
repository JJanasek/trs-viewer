// Step 4 of the native emulator: the timeline front door (argparse rules),
// the line table, the writer (CSV, meta, run_key, iteration heads) and the
// values sidecar, against sca-sim-trace.
//  * ref10_timeline.csv: `python -m scasim.timeline cyclebench.elf
//    bench_core --arg 106 --values` (timeline_sha 6c8435a43491); the native
//    run must give the same rows byte for byte and the same meta text (but
//    created_utc, elf, argv and the sidecar's sha256), and with
//    TRS_EMU_TIMELINE_SHA pinned the same key.
//  * ref10_values_digest.json: dtype, length and sha256 of each array of
//    that run's sidecar.
//  * prof_full.functions.json: --list-functions of the sca25519 prof_full
//    ELF.
// The ELF-based tests skip when the ELFs are not on this machine.
#include "elf_image.h"
#include "inline_table.h"
#include "json_py.h"
#include "line_table.h"
#include "npz.h"
#include "py_compat.h"
#include "timeline_cli.h"
#include "timeline_writer.h"

#include <QCryptographicHash>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

#include <gtest/gtest.h>

#include <atomic>
#include <cstdlib>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace emu;

namespace {

std::string home()
{
    const char* h = std::getenv("HOME");
    return h ? h : "";
}
std::string cyclebenchElf() { return home() + "/sca/sca-sim-trace/firmware/cyclebench/cyclebench-CW308_SAM4S.elf"; }
std::string aesElf() { return home() + "/sca/sca-sim-trace/firmware/aes128/aes128.elf"; }
std::string profFullElf() { return home() + "/sca25519/cw/sca25519_cw_st/sca25519_prof_full-CW308_SAM4S.elf"; }

std::string readFile(const std::string& p)
{
    std::ifstream f(p, std::ios::binary);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}
bool exists(const std::string& p)
{
    struct stat sb;
    return ::stat(p.c_str(), &sb) == 0;
}
std::string tempDir()
{
    char t[] = "/tmp/trs-emu-timeline-XXXXXX";
    const char* d = ::mkdtemp(t);
    return d ? d : "/tmp";
}

// the meta line without what legitimately differs between producers/runs
std::string normalizedMeta(const std::string& file)
{
    const size_t a = file.find('\n');
    const size_t b = file.find('\n', a + 1);
    std::string m = file.substr(a + 1, b - a - 1);
    m = std::regex_replace(m, std::regex("\"created_utc\":\"[^\"]*\""), "\"created_utc\":X");
    m = std::regex_replace(m, std::regex("\"elf\":\"[^\"]*\""), "\"elf\":X");
    m = std::regex_replace(m, std::regex("\"argv\":\\[[^\\]]*\\]"), "\"argv\":X");
    m = std::regex_replace(m, std::regex("\"sha256\":\"[0-9a-f]{64}\",\"rows\""), "\"sha256\":X,\"rows\"");
    return m;
}
std::string body(const std::string& file)
{
    const size_t a = file.find('\n');
    return file.substr(file.find('\n', a + 1) + 1);
}

int run(const std::vector<std::string>& argv, Status& st, const std::atomic<bool>* cancel = nullptr)
{
    TimelineRequest req;
    std::string err;
    if (parseTimelineArgs(argv, req, err) != 0) {
        st = Status::error(err, "usage");
        return 2;
    }
    RunContext ctx;
    ctx.cancel = cancel;
    std::string summary;
    return runTimeline(req, ctx, summary, st);
}

} // namespace

TEST(EmuJson, PythonDumps)
{
    json::Value o = json::Value::object();
    o.set("b", 1);
    o.set("a", json::Value::strings({"x", "caf\xc3\xa9", "\xf0\x9f\x98\x80", "q\"\\\n\x7f/"}));
    o.set("n", nullptr);
    o.set("t", true);
    o.set("big", static_cast<__int128>(1) << 100);
    o.set("b", 2);    // keeps its position
    EXPECT_EQ(json::dumps(o, json::Style::Compact),
              "{\"b\":2,\"a\":[\"x\",\"caf\\u00e9\",\"\\ud83d\\ude00\",\"q\\\"\\\\\\n\\u007f/\"],\"n\":null,\"t\":true,"
              "\"big\":1267650600228229401496703205376}");
    EXPECT_EQ(json::dumps(o, json::Style::Default, true).substr(0, 30), "{\"a\": [\"x\", \"caf\\u00e9\", \"\\ud8");
    json::Value e = json::Value::object();
    e.setdefault("notes", json::Value::array()).push("one");
    e.setdefault("notes", json::Value::array()).push("two");
    EXPECT_EQ(json::dumps(e, json::Style::Default), "{\"notes\": [\"one\", \"two\"]}");
}

TEST(EmuPyCompat, Paths)
{
    EXPECT_EQ(py::pathJoin("hal/", "sam4s/pio.c"), "hal/sam4s/pio.c");
    EXPECT_EQ(py::pathJoin("/a/hal/", "/x.c"), "/x.c");
    EXPECT_EQ(py::pathJoin("", "aes.c"), "aes.c");
    EXPECT_EQ(py::pathJoin("/a", "b"), "/a/b");
    EXPECT_EQ(py::pathlibNormalize("/a//b/./c/"), "/a/b/c");
    EXPECT_EQ(py::pathlibNormalize("a/../b"), "a/../b");
    EXPECT_EQ(py::pathlibNormalize("//a"), "//a");
    EXPECT_EQ(py::pathlibNormalize("///a"), "/a");
    EXPECT_EQ(py::pathlibNormalize(""), ".");
    EXPECT_EQ(py::utf8Replace("ok\xc3\xa9"), "ok\xc3\xa9");
    EXPECT_EQ(py::utf8Replace("a\xff" "b"), "a\xef\xbf\xbd" "b");
    EXPECT_EQ(py::utf8Replace("a\xe2\x82"), "a\xef\xbf\xbd");
    EXPECT_EQ(valuesPath("/x/y.timeline.CSV"), "/x/y.timeline.values.npz");
    EXPECT_EQ(valuesPath("y.out"), "y.out.values.npz");
}

TEST(EmuTimelineCli, Argparse)
{
    TimelineRequest r;
    std::string err;
    ASSERT_EQ(parseTimelineArgs({"fw.elf", "--buf", "32", "main", "-oout.csv", "--val", "--max-ro=5", "--arg", "-5"},
                                r, err), 0) << err;
    EXPECT_EQ(*r.elf, "fw.elf");
    EXPECT_EQ(*r.entry, "main");
    EXPECT_EQ(*r.out, "out.csv");
    EXPECT_TRUE(r.values);
    EXPECT_EQ(r.maxRows, 5);
    EXPECT_EQ(r.arg, std::vector<std::string>{"-5"});
    EXPECT_EQ(parseTimelineArgs({"x", "--ma", "3"}, r, err), 2);
    EXPECT_EQ(err, "ambiguous option: --ma could match --max-rows, --mark, --max-replay");
    EXPECT_EQ(parseTimelineArgs({"x", "--values=1"}, r, err), 2);
    EXPECT_EQ(err, "argument --values: ignored explicit argument '1'");
    EXPECT_EQ(parseTimelineArgs({"x", "--window", "foo"}, r, err), 2);
    EXPECT_EQ(err, "argument --window: invalid choice: 'foo' (choose from 'auto', 'trigger', 'call', 'gate')");
    EXPECT_EQ(parseTimelineArgs({"x", "--out"}, r, err), 2);
    EXPECT_EQ(err, "argument --out/-o: expected one argument");
    EXPECT_EQ(parseTimelineArgs({"x", "--buf", "--refill"}, r, err), 2);
    EXPECT_EQ(err, "argument --buf: expected one argument");
    EXPECT_EQ(parseTimelineArgs({"x", "--max-rows", "1e3"}, r, err), 2);
    EXPECT_EQ(err, "argument --max-rows: invalid int value: '1e3'");
    EXPECT_EQ(parseTimelineArgs({"a", "b", "c", "--bogus"}, r, err), 2);
    EXPECT_EQ(err, "unrecognized arguments: --bogus c");
    // --capture is native (targets/sca25519); a folder that isn't a capture
    // runs natively and fails with Python's message
    ASSERT_EQ(parseTimelineArgs({"x", "--capture", "d", "--inline"}, r, err), 0);
    EXPECT_TRUE(supportsNatively(r, err)) << err;

    Status st;
    EXPECT_EQ(run({"fw.elf"}, st), 2);
    EXPECT_EQ(st.message, "an entry function is needed (or --capture, --list-functions)");
    EXPECT_EQ(run({"fw.elf", "f", "--trace", "1"}, st), 2);
    EXPECT_EQ(st.message, "--trace, --host-dir, --no-key and --dep-bits go with --capture");
    EXPECT_EQ(run({"fw.elf", "f", "--arg", "062"}, st), 1);
    EXPECT_EQ(st.message, "invalid literal for int() with base 0: '062'");
}

TEST(EmuTimelineWriter, RunKeyAndHeads)
{
    // ref10's key fields
    json::Value m = json::Value::object();
    m.set("elf_sha256", "d77447935550509f3284d3b67d508e10f517c223f2e9e76658c76e3589f1a743");
    m.set("entry", "bench_core");
    m.set("target", "CW308-ATSAM4S");
    json::Value flags = json::Value::object();
    flags.set("refill_on_pc_write", false);
    flags.set("skipped_cost", 0);
    m.set("cycle_flags", flags);
    m.set("window", "trigger");
    m.set("strict_window", true);
    json::Value scasim = json::Value::object();
    scasim.set("timeline_sha", "6c8435a43491");
    m.set("scasim", scasim);
    json::Value args = json::Value::array();
    args.push(106);
    m.set("args", args);
    m.set("set", json::Value::array());
    m.set("gated", false);
    EXPECT_EQ(runKey(m), "0a4e1badf03b82be29b3f83ace79a3659318de433c8052f4a49d8cbc802175d3");

    // one head per iteration, before each entry; the loop function is the
    // caller of the first entry
    const std::vector<uint32_t> pcs = {10, 20, 30, 40, 20, 30, 40};
    const std::vector<int64_t> starts = {0, 1, 2, 3, 4, 5, 6};
    const std::vector<std::string> fns = {"t", "loop", "loop", "step"};
    json::Value h = iterationHeads(pcs, starts, fns, {3, 6}, 62, 61);
    EXPECT_EQ(json::dumps(h, json::Style::Compact),
              "[{\"bit\":62,\"row\":1,\"cycle\":1},{\"bit\":61,\"row\":4,\"cycle\":4}]");
    EXPECT_TRUE(iterationHeads(pcs, starts, fns, {3}, 62, 61).items().empty());
}

TEST(EmuLineTable, DwarfAndStabs)
{
    ElfImage aes;
    std::string err;
    if (ElfImage::load(aesElf(), aes, err)) {
        const LineTable t = lineTable(aes, aesElf());
        const auto* l = t.at(0x080000d6);
        ASSERT_TRUE(l);
        EXPECT_EQ(l->first, "aes.c");     // v3 line program, directory index 0
        EXPECT_EQ(l->second, 95);
    }
    ElfImage sam;
    if (!ElfImage::load(profFullElf(), sam, err))
        GTEST_SKIP() << "prof_full ELF not on this machine";
    const LineTable t = lineTable(sam, profFullElf());
    const auto* l = t.at(0x00404342);
    ASSERT_TRUE(l);
    EXPECT_EQ(l->first, "/home/janek/chipwhisperer/firmware/mcu/hal//sam4s/pio.c");   // os.path.join, not normalised
    EXPECT_EQ(l->second, 717);
    l = t.at(0x00404a4c);               // hand-written assembly: from .stab
    ASSERT_TRUE(l);
    EXPECT_EQ(l->first, "/home/janek/sca25519/cw/sca25519_cw_st/crypto/asm/cortex_m4_mpy_fe25519.S");
    EXPECT_EQ(l->second, 33);
    EXPECT_TRUE(dwarfLines(sam).at(0x00404a4c)->first.empty());
}

TEST(EmuTimelineWriter, ListFunctions)
{
    ElfImage sam;
    std::string err;
    if (!ElfImage::load(profFullElf(), sam, err))
        GTEST_SKIP() << "prof_full ELF not on this machine";
    EXPECT_EQ(listFunctionsJson(sam) + "\n", readFile(TRS_EMU_TEST_DATA "/prof_full.functions.json"));
}

TEST(EmuTimelineWriter, MatchesPythonRef10)
{
    if (!exists(cyclebenchElf()))
        GTEST_SKIP() << "cyclebench ELF not on this machine";
    const std::string dir = tempDir();
    const std::string out = dir + "/ref10_cyclebench_itskip_auto.timeline.csv";
    ::setenv("TRS_EMU_TIMELINE_SHA", "6c8435a43491", 1);
    Status st;
    const int rc = run({cyclebenchElf(), "bench_core", "--arg", "106", "--values", "--out", out}, st);
    ::unsetenv("TRS_EMU_TIMELINE_SHA");
    ASSERT_EQ(rc, 0) << st.message;
    const std::string ref = readFile(TRS_EMU_TEST_DATA "/ref10_timeline.csv");
    const std::string got = readFile(out);
    EXPECT_EQ(body(got), body(ref));
    EXPECT_EQ(normalizedMeta(got), normalizedMeta(ref));

    // the sidecar: what the viewer checks, and every array as Python's
    const QJsonObject meta = QJsonDocument::fromJson(QByteArray::fromStdString(
        got.substr(got.find('\n') + 3, got.find('\n', got.find('\n') + 1) - got.find('\n') - 3))).object();
    const std::string npz = dir + "/" + meta["values"].toObject()["file"].toString().toStdString();
    const QByteArray bytes = QByteArray::fromStdString(readFile(npz));
    EXPECT_EQ(QCryptographicHash::hash(bytes, QCryptographicHash::Sha256).toHex().toStdString(),
              meta["values"].toObject()["sha256"].toString().toStdString());
    std::map<std::string, std::vector<uint8_t>> entries;
    QString qerr;
    ASSERT_TRUE(loadNpz(QString::fromStdString(npz), entries, qerr)) << qerr.toStdString();
    QFile df(TRS_EMU_TEST_DATA "/ref10_values_digest.json");
    ASSERT_TRUE(df.open(QIODevice::ReadOnly));
    const QJsonObject digest = QJsonDocument::fromJson(df.readAll()).object();
    EXPECT_EQ(entries.size(), static_cast<size_t>(digest.size()));
    for (auto it = digest.begin(); it != digest.end(); ++it) {
        const auto e = entries.find(it.key().toStdString() + ".npy");
        ASSERT_NE(e, entries.end()) << it.key().toStdString();
        NpyArray a;
        ASSERT_TRUE(parseNpyArray(e->second, a, qerr)) << it.key().toStdString();
        const QJsonArray want = it.value().toArray();
        std::string descr = a.descr;
        if (it.key() == "meta") {
            // the key differs only when the sha is not pinned; here it is
            const std::string text(a.payload.begin(), a.payload.end());
            EXPECT_NE(text.find("\"key\": \"" + meta["key"].toString().toStdString() + "\""), std::string::npos);
        }
        EXPECT_EQ(descr == "|u1" ? "|u1" : descr, want[0].toString().toStdString()) << it.key().toStdString();
        EXPECT_EQ(a.shape.at(0), want[1].toInt()) << it.key().toStdString();
        const QByteArray payload(reinterpret_cast<const char*>(a.payload.data()), static_cast<int>(a.payload.size()));
        EXPECT_EQ(QCryptographicHash::hash(payload, QCryptographicHash::Sha256).toHex().toStdString(),
                  want[2].toString().toStdString()) << it.key().toStdString();
    }
    ::unlink(npz.c_str());
    ::unlink(out.c_str());
    ::rmdir(dir.c_str());
}

TEST(EmuTimelineWriter, CancelledWritesNothing)
{
    if (!exists(cyclebenchElf()))
        GTEST_SKIP() << "cyclebench ELF not on this machine";
    const std::string dir = tempDir();
    const std::string out = dir + "/x.timeline.csv";
    std::atomic<bool> cancel{true};
    Status st;
    EXPECT_EQ(run({cyclebenchElf(), "bench_core", "--arg", "106", "--values", "--out", out}, st, &cancel), 1);
    EXPECT_EQ(st.code, Status::Cancelled);
    EXPECT_FALSE(exists(out));
    EXPECT_FALSE(exists(dir + "/x.timeline.values.npz"));
    EXPECT_EQ(::rmdir(dir.c_str()), 0);      // and no temporary file is left
}

// inline_table's resolution: the deepest span, then the shortest; a tie
// keeps the first in (lo, hi, depth, name) order; equal neighbours merge.
TEST(EmuInlineTable, Resolve)
{
    EXPECT_TRUE(resolveInline({}).empty());
    std::vector<InlineSpan> spans = {
        {0x100, 0x200, 1, "outer"},
        {0x140, 0x180, 2, "inner"},
        {0x150, 0x160, 1, "short"},      // shallower than inner: inner wins
        {0x300, 0x340, 1, "b"},
        {0x300, 0x340, 1, "a"},          // a tie: "a" sorts first
        {0x340, 0x380, 1, "a"},          // the same name on: no new cut
    };
    const InlineTable t = resolveInline(spans);
    const std::vector<uint64_t> addrs = {0x100, 0x140, 0x180, 0x200, 0x300, 0x380};
    const std::vector<std::string> names = {"outer", "inner", "outer", "", "a", ""};
    EXPECT_EQ(t.addrs, addrs);
    EXPECT_EQ(t.names, names);
    EXPECT_EQ(t.at(0xff), "");
    EXPECT_EQ(t.at(0x100), "outer");
    EXPECT_EQ(t.at(0x150), "inner");
    EXPECT_EQ(t.at(0x1ff), "outer");
    EXPECT_EQ(t.at(0x250), "");
    EXPECT_EQ(t.at(0x37e), "a");
    // of equal depth, the shorter
    const InlineTable u = resolveInline({{0x10, 0x40, 1, "long"}, {0x20, 0x30, 1, "short"}});
    EXPECT_EQ(u.at(0x24), "short");
    EXPECT_EQ(u.at(0x30), "long");
}

// prof_full.inline.json: sca-sim-trace's inline_table() of the prof_full
// ELF (DWARF 2 and 5 units, low/high pc with both high_pc forms, ranges in
// .debug_ranges and .debug_rnglists, abstract_origin names).
TEST(EmuInlineTable, MatchesPythonProfFull)
{
    if (!exists(profFullElf()))
        GTEST_SKIP() << "prof_full ELF not on this machine";
    ElfImage img;
    std::string err;
    ASSERT_TRUE(ElfImage::load(profFullElf(), img, err)) << err;
    const QJsonObject ref = QJsonDocument::fromJson(QByteArray::fromStdString(
        readFile(std::string(TRS_EMU_TEST_DATA) + "/prof_full.inline.json"))).object();
    if (ref.value("elf_sha256").toString().toStdString() != img.sha256())
        GTEST_SKIP() << "another prof_full ELF than the reference's";
    const InlineTable t = inlineTable(img);
    const QJsonArray ra = ref.value("addrs").toArray(), rn = ref.value("names").toArray();
    ASSERT_EQ(t.addrs.size(), static_cast<size_t>(ra.size()));
    for (size_t k = 0; k < t.addrs.size(); ++k) {
        EXPECT_EQ(t.addrs[k], static_cast<uint64_t>(ra[static_cast<int>(k)].toDouble())) << k;
        EXPECT_EQ(t.names[k], rn[static_cast<int>(k)].toString().toStdString()) << k;
    }
}
