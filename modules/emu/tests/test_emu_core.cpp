// Step 2 of the native emulator: ELF image, boards, the emulator core and
// the table cycle models, against sca-sim-trace.
//  * core_ref.json: tools/core_ref.py ran tests/data/core.S through scasim's
//    CortexMEmulator under nine board/recording cases; every row column,
//    bus beat and register write must be equal here.
//  * cyclebench_ref9_summary.json: per-variant totals and sha256 of the
//    gen_cyclebench_ref.py output ("ref9"); run when the cyclebench ELF is
//    on this machine, else skipped.
#include "boards.h"
#include "cycle_model.h"
#include "cyclebench.h"
#include "elf_image.h"
#include "emulate.h"
#include "emulator.h"
#include "py_compat.h"

#include <QCryptographicHash>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

using namespace emu;

namespace {

QJsonObject loadJson(const char* name)
{
    QFile f(QString(TRS_EMU_TEST_DATA "/") + name);
    if (!f.open(QIODevice::ReadOnly))
        return {};
    return QJsonDocument::fromJson(f.readAll()).object();
}

std::vector<uint8_t> fromHex(const QString& h)
{
    const QByteArray b = QByteArray::fromHex(h.toLatin1());
    return std::vector<uint8_t>(b.begin(), b.end());
}

std::string cyclebenchElf()
{
    const char* home = std::getenv("HOME");
    return std::string(home ? home : "") + "/sca/sca-sim-trace/firmware/cyclebench/cyclebench-CW308_SAM4S.elf";
}

// A tiny image at the SAM4S flash base from raw Thumb bytes.
ElfImage codeImage(std::vector<uint8_t> code, std::vector<std::pair<std::string, uint32_t>> syms = {})
{
    if (syms.empty())
        syms = {{"f", 0x00400001}};
    return ElfImage::fromSegments({{0x00400000, std::move(code)}}, syms);
}

} // namespace

// --- py_compat -------------------------------------------------------------

TEST(EmuPyCompat, IntBase0)
{
    EXPECT_EQ(py::intBase0("0x1f").value(), 31);
    EXPECT_EQ(py::intBase0("0X1F").value(), 31);
    EXPECT_EQ(py::intBase0("0b101").value(), 5);
    EXPECT_EQ(py::intBase0("0o17").value(), 15);
    EXPECT_EQ(py::intBase0(" 42 ").value(), 42);
    EXPECT_EQ(py::intBase0("-0x10").value(), -16);
    EXPECT_EQ(py::intBase0("+7").value(), 7);
    EXPECT_EQ(py::intBase0("1_000").value(), 1000);
    EXPECT_EQ(py::intBase0("0x_ff").value(), 255);
    EXPECT_EQ(py::intBase0("0").value(), 0);
    EXPECT_EQ(py::intBase0("00").value(), 0);
    EXPECT_EQ(py::intBase0("0_0").value(), 0);
    EXPECT_FALSE(py::intBase0("062"));          // Python: invalid literal
    EXPECT_FALSE(py::intBase0("0x"));
    EXPECT_FALSE(py::intBase0("_1"));
    EXPECT_FALSE(py::intBase0("1_"));
    EXPECT_FALSE(py::intBase0("1__0"));
    EXPECT_FALSE(py::intBase0(""));
    EXPECT_FALSE(py::intBase0("0x1g"));
    EXPECT_FALSE(py::intBase0("1.5"));
    EXPECT_EQ(py::intBase0Error("062"), "invalid literal for int() with base 0: '062'");
    EXPECT_EQ(py::toString(*py::intBase0("0xffffffffffffffffff")), "4722366482869645213695");

    // int(s, 0) is arbitrary precision; the port's BigInt keeps every bit
    EXPECT_FALSE(py::intBase0("0x80000000000000000000000000000000"));   // past __int128
    auto big = py::intBase0Big("0x80000000000000000000000000000000");
    ASSERT_TRUE(big);
    EXPECT_FALSE(big->neg);
    ASSERT_EQ(big->mag.size(), 16u);
    EXPECT_EQ(big->mag[15], 0x80);
    EXPECT_EQ(big->toBytes(2), (std::vector<uint8_t>{0, 0}));
    EXPECT_EQ(py::intBase0Big("-1")->toBytes(3), (std::vector<uint8_t>{0xFF, 0xFF, 0xFF}));
    EXPECT_EQ(py::intBase0Big("-256")->toBytes(2), (std::vector<uint8_t>{0x00, 0xFF}));
    EXPECT_EQ(py::intBase0Big("-0")->toBytes(2), (std::vector<uint8_t>{0, 0}));
    EXPECT_EQ(py::intBase0Big("1_000")->toBytes(2), (std::vector<uint8_t>{0xE8, 0x03}));
    EXPECT_EQ(py::intBase0Big("0o777")->toBytes(2), (std::vector<uint8_t>{0xFF, 0x01}));
    EXPECT_EQ(py::intBase0Big("0b1_0000_0000")->toBytes(2), (std::vector<uint8_t>{0x00, 0x01}));
    // 2^200 + 5 in decimal
    EXPECT_EQ(py::intBase0Big("1606938044258990275541962092341162602522202993782792835301381")
                  ->toBytes(26).back(), 0x01);
    EXPECT_FALSE(py::intBase0Big("062"));
    EXPECT_FALSE(py::intBase0Big("0x"));
    EXPECT_FALSE(py::intBase0Big("1__0"));
    EXPECT_TRUE(py::intBase0Big("00"));
}

TEST(EmuPyCompat, BytesAndDigits)
{
    EXPECT_EQ(py::bytesFromHex("0a0B ff").value(), (std::vector<uint8_t>{0x0a, 0x0b, 0xff}));
    EXPECT_EQ(py::bytesFromHex("").value(), std::vector<uint8_t>{});
    EXPECT_FALSE(py::bytesFromHex("0 a"));
    EXPECT_FALSE(py::bytesFromHex("abc"));
    EXPECT_FALSE(py::bytesFromHex("zz"));
    EXPECT_TRUE(py::isDigit("32"));
    EXPECT_FALSE(py::isDigit(""));
    EXPECT_FALSE(py::isDigit("3a"));
    EXPECT_EQ(py::bitLength(0), 0);
    EXPECT_EQ(py::bitLength(1), 1);
    EXPECT_EQ(py::bitLength(0x80000000u), 32);
    const std::vector<int> a = {1, 2, 2, 3};
    EXPECT_EQ(py::bisectRight(a, 2), 3u);
    EXPECT_EQ(py::bisectRight(a, 0), 0u);
    EXPECT_EQ(py::repr("it's"), "\"it's\"");
}

// --- cycle model helpers ---------------------------------------------------

TEST(EmuCycleModel, BranchRegex)
{
    auto br = [](const char* s) { return cycles::matchBranch(s); };
    EXPECT_TRUE(br("b").match);
    EXPECT_TRUE(br("bl").match);
    EXPECT_EQ(br("bl").kind, "bl");
    EXPECT_FALSE(br("bl").cond);
    EXPECT_EQ(br("bls").kind, "b");       // b + ls, as re.match finds it
    EXPECT_TRUE(br("bls").cond);
    EXPECT_EQ(br("ble").kind, "b");
    EXPECT_EQ(br("bleq").kind, "bl");
    EXPECT_TRUE(br("bxeq").cond);
    EXPECT_TRUE(br("cbnz").match);
    EXPECT_TRUE(br("tbh").match);
    EXPECT_FALSE(br("bic").match);
    EXPECT_FALSE(br("bfi").match);
    EXPECT_FALSE(br("bkpt").match);
    EXPECT_FALSE(br("blxx").match);
    EXPECT_EQ(cycles::baseOf("pop.w"), "pop");
    int n = 0;
    const char* te = "te";
    std::string s;
    for (int len = 0; len <= 4; ++len)
        for (int m = 0; m < (1 << len); ++m) {
            s = "it";
            for (int k = 0; k < len; ++k)
                s += te[(m >> k) & 1];
            n += cycles::isIt(s);
        }
    EXPECT_EQ(n, 15);                     // "it" + 0..3 of t/e
    EXPECT_FALSE(cycles::isIt("i"));
    EXPECT_FALSE(cycles::isIt("itx"));
}

TEST(EmuCycleModel, Tables)
{
    const std::optional<std::string> none, ldr = std::string("ldr.w");
    EXPECT_EQ(cycles::tableCycles("push.w", 13, "cortex-m4", none), 14);
    EXPECT_EQ(cycles::tableCycles("pop", 0, "cortex-m4", none), 2);
    EXPECT_EQ(cycles::tableCycles("ldm", 3, "cortex-m4", none), 4);
    EXPECT_EQ(cycles::tableCycles("ldr", 2, "cortex-m4", none), 2);
    EXPECT_EQ(cycles::tableCycles("ldr", 2, "cortex-m4", ldr), 1);
    EXPECT_EQ(cycles::tableCycles("ldrd", 3, "cortex-m4", ldr), 2);
    EXPECT_EQ(cycles::tableCycles("ldr", 2, "cortex-m3", ldr), 2);   // m3: no pipelining rule
    EXPECT_EQ(cycles::tableCycles("str", 2, "cortex-m3", none), 2);
    EXPECT_EQ(cycles::tableCycles("str", 2, "cortex-m4", none), 1);
    EXPECT_EQ(cycles::tableCycles("umull", 4, "cortex-m3", none), 5);
    EXPECT_EQ(cycles::tableCycles("umlal", 4, "cortex-m3", none), 1);
    EXPECT_EQ(cycles::tableCycles("udiv", 3, "cortex-m4", none), 7);
    EXPECT_EQ(cycles::tableCycles("udiv", 3, "some-model", none), 6);   // m3 table
    EXPECT_EQ(cycles::tableCycles("add.w", 3, "cortex-m4", none), 1);
    EXPECT_EQ(cycles::divCycles(0, 5, false), 2);
    EXPECT_EQ(cycles::divCycles(3, 7, false), 3);
    EXPECT_EQ(cycles::divCycles(7, 3, false), 5);
    EXPECT_EQ(cycles::divCycles(0xFFFFFFFF, 1, false), 12);
    EXPECT_EQ(cycles::divCycles(-8, 2, true), 5);

    Board b = *boardByCliName("sam4s");
    std::optional<int64_t> line;
    EXPECT_EQ(cycles::fetchLineCycles(b, 0x0040000e, 4, line), 2);   // crosses a 16-byte line
    EXPECT_EQ(cycles::fetchLineCycles(b, 0x00400012, 2, line), 0);
    EXPECT_EQ(cycles::fetchLineCycles(b, 0x20000000, 2, line), 0);   // SRAM: no charge, state kept
    EXPECT_EQ(*line, 0x00400010 / 16);
}

// --- ELF image and boards ----------------------------------------------------

TEST(EmuElf, SymbolsAndSymbolAt)
{
    ElfImage img = ElfImage::fromSegments(
        {{0x00400000, std::vector<uint8_t>(0x100, 0)}, {0x20000000, std::vector<uint8_t>(16, 0)}},
        {{"b", 0x00400011}, {"a", 0x00400010}, {"$t", 0x00400020}, {"b", 0x00400041},
         {"zero", 0}, {"data", 0x20000004}});
    ASSERT_EQ(img.symbols().size(), 4u);
    EXPECT_EQ(img.symbols()[0].first, "b");          // first position, last value
    EXPECT_EQ(img.symbols()[0].second, 0x00400041u);
    EXPECT_EQ(img.resolve("a").value(), 0x00400010u);
    EXPECT_FALSE(img.resolve("zero"));
    EXPECT_FALSE(img.symbolAt(0x0040000e));          // nothing at or below in the segment
    EXPECT_EQ(img.symbolAt(0x00400010).value(), "a");
    EXPECT_EQ(img.symbolAt(0x00400030).value(), "a"); // $t ignored
    EXPECT_EQ(img.symbolAt(0x00400041).value(), "b"); // Thumb bit masked
    EXPECT_FALSE(img.symbolAt(0x00400100));          // outside every segment
    EXPECT_EQ(img.symbolAt(0x2000000c).value(), "data");
    EXPECT_FALSE(img.symbolAt(0x20000002));          // below the first symbol of its segment
    // ties: the code-point-greatest name
    ElfImage tie = ElfImage::fromSegments({{0x1000, std::vector<uint8_t>(8, 0)}},
                                          {{"beta", 0x1000}, {"alpha", 0x1000}});
    EXPECT_EQ(tie.symbolAt(0x1004).value(), "beta");
    EXPECT_EQ(tie.base(), 0x1000u);
}

TEST(EmuElf, CyclebenchImage)
{
    ElfImage img;
    std::string err;
    if (!ElfImage::load(cyclebenchElf(), img, err))
        GTEST_SKIP() << "cyclebench ELF not on this machine: " << err;
    EXPECT_EQ(img.sha256(), loadJson("cyclebench_ref9_summary.json")["elf_sha256"].toString().toStdString());
    EXPECT_EQ(img.base(), 0x00400000u);
    EXPECT_TRUE(img.resolve("bench_core"));
    EXPECT_FALSE(img.sizedFunctions().empty());
    for (size_t i = 1; i < img.sizedFunctions().size(); ++i)
        EXPECT_LT(img.sizedFunctions()[i - 1].start, img.sizedFunctions()[i].start);
    Board tc;
    ASSERT_TRUE(targetFor(img, tc, err)) << err;
    EXPECT_EQ(tc.name, "CW308-ATSAM4S");
    Board out;
    ASSERT_TRUE(resolveBoard(img, nullptr, true, std::nullopt, out, err)) << err;
    // the 89 KB image covers 0x0040FFF0: the sentinel moves to the top of flash
    EXPECT_EQ(out.return_magic, 0x004FFFF0u);
    EXPECT_TRUE(out.strict_window);
}

TEST(EmuBoards, Table)
{
    EXPECT_EQ(boardCliNames(), (std::vector<std::string>{"stm32f3", "stm32f3-table", "sam4s", "sam4s-refill", "sim-m3"}));
    EXPECT_EQ(boardByCliName("stm32f3")->cycle_model, "cortex-m4-measured");
    EXPECT_FALSE(boardByCliName("stm32f3")->flash_contention);
    EXPECT_TRUE(boardByCliName("stm32f3-table")->branch_compare_penalty);
    EXPECT_EQ(boardByCliName("sam4s-refill")->name, "CW308-ATSAM4S-refill");
    EXPECT_FALSE(boardByCliName("sim-m3")->mclass());
    EXPECT_EQ(boardByCliName("nope"), nullptr);

    std::string err;
    Board out;
    ElfImage odd = ElfImage::fromSegments({{0x10000000, {0, 0}}}, {});
    EXPECT_FALSE(targetFor(odd, out, err));
    EXPECT_NE(err.find("0x10000000"), std::string::npos);

    // _stack_from_elf: an _estack above the board's argument area (E1)
    ElfImage cwlite = ElfImage::fromSegments({{0x08000000, {0, 0}}}, {{"_estack", 0x2000A000}});
    EXPECT_FALSE(resolveBoard(cwlite, boardByCliName("stm32f3-table"), true, std::nullopt, out, err));
    EXPECT_EQ(err, "the image's stack/.bss end at 0x2000a000, above the board's argument area (up to 0x20009000)");
    // a lower _estack moves the stack and, with .bss above heap_base, the heap
    ElfImage low = ElfImage::fromSegments({{0x00400000, {0, 0}}},
                                          {{"_estack", 0x20001600}, {"_ebss", 0x20002345}});
    ASSERT_TRUE(resolveBoard(low, nullptr, false, true, out, err)) << err;
    EXPECT_EQ(out.stack_top, 0x20001600u);
    EXPECT_EQ(out.heap_base, 0x20002350u);
    EXPECT_TRUE(out.refill_on_pc_write);
    EXPECT_EQ(out.name, "CW308-ATSAM4S");               // --refill keeps the name
    // _estack outside every region: unchanged
    ElfImage far = ElfImage::fromSegments({{0x00400000, {0, 0}}}, {{"_estack", 0x30000000}});
    ASSERT_TRUE(resolveBoard(far, nullptr, true, std::nullopt, out, err));
    EXPECT_EQ(out.stack_top, 0x20001608u);
    // E3: --refill on the measured model
    ElfImage st = ElfImage::fromSegments({{0x08000000, {0, 0}}}, {});
    EXPECT_FALSE(resolveBoard(st, nullptr, true, true, out, err));
    EXPECT_EQ(err, "--refill applies to the modelled cycle targets, not CW308-STM32F303-measured (measured costs)");
}

// --- emulator: rows equal scasim's ---------------------------------------------

TEST(EmuCore, RowsEqualPython)
{
    const QJsonObject ref = loadJson("core_ref.json");
    ASSERT_FALSE(ref.isEmpty()) << "core_ref.json missing";
    std::vector<std::pair<std::string, uint32_t>> syms;
    const QJsonObject js = ref["symbols"].toObject();
    for (auto it = js.begin(); it != js.end(); ++it)
        syms.emplace_back(it.key().toStdString(), static_cast<uint32_t>(it.value().toInteger()));
    const ElfImage img = ElfImage::fromSegments(
        {{static_cast<uint32_t>(ref["code_base"].toInteger()), fromHex(ref["code_hex"].toString())}}, syms);
    const QJsonArray cols = ref["columns"].toArray();
    ASSERT_EQ(cols.size(), 22);

    const QJsonObject cases = ref["cases"].toObject();
    ASSERT_EQ(cases.size(), 12);
    for (auto it = cases.begin(); it != cases.end(); ++it) {
        SCOPED_TRACE(it.key().toStdString());
        const QJsonObject c = it.value().toObject();
        Board tc = *boardByCliName("sam4s");
        const QJsonObject ov = c["overrides"].toObject();
        if (ov.contains("strict_window")) tc.strict_window = ov["strict_window"].toBool();
        if (ov.contains("refill_on_pc_write")) tc.refill_on_pc_write = ov["refill_on_pc_write"].toBool();
        if (ov.contains("cycle_model")) tc.cycle_model = ov["cycle_model"].toString().toStdString();
        if (ov.contains("flash_contention")) tc.flash_contention = ov["flash_contention"].toBool();
        if (ov.contains("branch_compare_penalty")) tc.branch_compare_penalty = ov["branch_compare_penalty"].toBool();
        if (ov.contains("fetch_line_bytes")) tc.fetch_line_bytes = ov["fetch_line_bytes"].toInt();
        if (ov.contains("skipped_cost")) tc.skipped_cost = ov["skipped_cost"].toInt();
        if (ov.contains("flash_range")) {
            const QJsonArray fr = ov["flash_range"].toArray();
            tc.flash_range = {static_cast<uint32_t>(fr[0].toInteger()), static_cast<uint32_t>(fr[1].toInteger())};
        }
        std::string err;
        auto emu = Emulator::create(img, tc, err);
        ASSERT_TRUE(emu) << err;
        const QJsonArray calls = c["calls"].toArray();
        const QJsonArray runs = c["runs"].toArray();
        ASSERT_EQ(calls.size(), runs.size());
        for (int k = 0; k < calls.size(); ++k) {
            SCOPED_TRACE("call " + std::to_string(k));
            const QJsonArray call = calls[k].toArray();
            Trace tr;
            Status st = emu->call("core", {0x11 * (k + 1), 0, 0, 0x44}, call[0].toBool(), call[1].toBool(),
                                  kMaxInstructions, 0, &tr, RunContext{});
            ASSERT_TRUE(st) << st.message;
            if (call[2].toBool())
                tr.window();
            const QJsonObject run = runs[k].toObject();
            const QJsonArray rows = run["rows"].toArray();
            ASSERT_EQ(tr.size(), static_cast<size_t>(rows.size()));
            for (size_t i = 0; i < tr.size(); ++i) {
                const TraceRow& r = tr.rows[i];
                const QJsonArray w = rows[static_cast<int>(i)].toArray();
                const int64_t got[21] = {r.pc, r.cycles, r.skipped, r.op1, r.op2, r.op3, r.res, r.res2,
                                         r.wb_reg, r.wb_reg2, r.wb_prev, r.wb_prev2, r.addr, r.data,
                                         r.access, r.flags, r.trigger, static_cast<int64_t>(r.opcode),
                                         r.mul_a, r.mul_b, r.mul_res};
                for (int col = 0; col < 21; ++col)
                    EXPECT_EQ(got[col], w[col].toInteger())
                        << "row " << i << " column " << cols[col].toString().toStdString();
                EXPECT_EQ(tr.mnemonic(i), w[21].toString().toStdString()) << "row " << i;
            }
            const QJsonArray beats = run["beats"].toArray();
            ASSERT_EQ(tr.beats.size(), static_cast<size_t>(beats.size()));
            for (size_t i = 0; i < tr.beats.size(); ++i) {
                const QJsonArray w = beats[static_cast<int>(i)].toArray();
                EXPECT_EQ(tr.beats[i].row, w[0].toInteger());
                EXPECT_EQ(tr.beats[i].access, w[1].toInteger());
                EXPECT_EQ(tr.beats[i].addr, w[2].toInteger());
                EXPECT_EQ(tr.beats[i].data, w[3].toInteger());
            }
            const QJsonArray rw = run["rw"].toArray();
            ASSERT_EQ(tr.rw.size(), static_cast<size_t>(rw.size()));
            for (size_t i = 0; i < tr.rw.size(); ++i) {
                const QJsonArray w = rw[static_cast<int>(i)].toArray();
                EXPECT_EQ(tr.rw[i].row, w[0].toInteger());
                EXPECT_EQ(tr.rw[i].reg, w[1].toInteger());
                EXPECT_EQ(tr.rw[i].prev, w[2].toInteger());
                EXPECT_EQ(tr.rw[i].val, w[3].toInteger());
            }
        }
    }
}

// --- emulator: limits, errors, cancellation ---------------------------------------

TEST(EmuCore, AllocAndErrors)
{
    std::string err;
    const ElfImage img = codeImage({0x70, 0x47});      // bx lr
    Board tc = *boardByCliName("sam4s");
    auto emu = Emulator::create(img, tc, err);
    ASSERT_TRUE(emu) << err;
    uint32_t p = 0;
    const uint8_t data[3] = {1, 2, 3};
    ASSERT_TRUE(emu->alloc(3, data, p, err));
    EXPECT_EQ(p, 0x20002000u);
    ASSERT_TRUE(emu->alloc(4, nullptr, p, err));
    EXPECT_EQ(p, 0x20002004u);                         // aligned to 4
    uint8_t back[3] = {};
    ASSERT_TRUE(emu->read(0x20002000, back, 3));
    EXPECT_EQ(back[2], 3);
    EXPECT_FALSE(emu->alloc(0x10000, nullptr, p, err));
    EXPECT_EQ(err, "SRAM scratch exhausted");

    Trace tr;
    EXPECT_EQ(emu->call("nope", {}, true, false, kMaxInstructions, 0, &tr, {}).message.rfind("\"symbol 'nope' not in firmware (have: f)\"", 0), 0u);
    EXPECT_EQ(emu->call(0x00400000, {1, 2, 3, 4, 5}, true, false, kMaxInstructions, 0, &tr, {}).message,
              "only register-passed args (<=4) supported");
    // a final bx lr is not "taken": table cost 1 plus the first fetch line
    Status st = emu->call(0x00400000, {}, true, false, kMaxInstructions, 0, &tr, {});
    ASSERT_TRUE(st) << st.message;
    ASSERT_EQ(tr.size(), 1u);
    EXPECT_EQ(tr.rows[0].cycles, 2);

    // a return magic inside the image is refused
    tc.return_magic = 0x00400000;
    EXPECT_FALSE(Emulator::create(img, tc, err));
    EXPECT_EQ(err, "return_magic 0x00400000 lies inside the firmware segment at 0x00400000 (+2 bytes); "
                   "pick an address the image does not occupy");
}

TEST(EmuCore, UnmappedIsAnError)
{
    // movs r1, #1 ; lsls r1, r1, #28 (0x10000000, unmapped) ; str r0, [r1] ; bx lr
    const ElfImage img = codeImage({0x01, 0x21, 0x09, 0x07, 0x08, 0x60, 0x70, 0x47});
    std::string err;
    auto emu = Emulator::create(img, *boardByCliName("sam4s"), err);
    ASSERT_TRUE(emu) << err;
    Trace tr;
    Status st = emu->call(0x00400000, {}, true, false, kMaxInstructions, 0, &tr, {});
    EXPECT_FALSE(st);
    EXPECT_EQ(st.message.rfind("emulation fault at pc=0x0040000", 0), 0u) << st.message;
    EXPECT_NE(st.message.find("UC_ERR_WRITE_UNMAPPED"), std::string::npos) << st.message;
}

TEST(EmuCore, LimitsAndCancel)
{
    const ElfImage img = codeImage({0xfe, 0xe7});      // b .
    std::string err;
    auto emu = Emulator::create(img, *boardByCliName("sam4s"), err);
    ASSERT_TRUE(emu) << err;
    Trace tr;
    // instruction limit: Python's "stopped before returning" text
    Status st = emu->call(0x00400000, {}, false, false, 1000, 0, &tr, {});
    EXPECT_EQ(st.message, "emulation stopped at pc=0x00400000 before returning (instruction limit 1000 "
                          "reached?); the trace would be silently truncated");
    // max_record: overflow at exactly N rows
    st = emu->call(0x00400000, {}, true, false, kMaxInstructions, 100, &tr, {});
    EXPECT_EQ(st.message, "the recorded window passed 100 instructions; narrow the window (fewer "
                          "iterations, a gate) or raise the limit (--max-rows, 0 = none)");
    // memory cap
    RunContext small;
    small.memory_budget = Trace::kBytesPerRow * 50;
    st = emu->call(0x00400000, {}, true, false, kMaxInstructions, 0, &tr, small);
    EXPECT_EQ(st.message, "not enough memory for more than 50 recorded instructions; narrow the window or "
                          "lower --max-rows");

    // cancel: the watchdog stops a fast run, the hook poll a recorded one
    std::atomic<bool> cancel{false};
    RunContext ctx;
    ctx.cancel = &cancel;
    for (bool record : {false, true}) {
        cancel = false;
        std::thread t([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            cancel = true;
        });
        const auto t0 = std::chrono::steady_clock::now();
        st = emu->call(0x00400000, {}, record, false, 0 /* no instruction limit */, 0, &tr, ctx);
        t.join();
        EXPECT_EQ(st.code, Status::Cancelled) << st.message;
        EXPECT_LT(std::chrono::steady_clock::now() - t0, std::chrono::seconds(5));
    }
}

// --- the cycle-model conformance bench (ref9) -----------------------------------

TEST(EmuCyclebench, MatchesRef9)
{
    ElfImage img;
    std::string err;
    if (!ElfImage::load(cyclebenchElf(), img, err))
        GTEST_SKIP() << "cyclebench ELF not on this machine: " << err;
    const QJsonObject ref = loadJson("cyclebench_ref9_summary.json");
    ASSERT_EQ(img.sha256(), ref["elf_sha256"].toString().toStdString());
    const QJsonObject variants = ref["variants"].toObject();
    for (const std::string& v : cyclebenchVariants()) {
        SCOPED_TRACE(v);
        const QJsonObject want = variants[QString::fromStdString(v)].toObject();
        std::vector<BenchSnippet> snips;
        ASSERT_TRUE(runCyclebench(img, v, snips, err)) << err;
        int64_t total = 0, rows = 0;
        for (const auto& s : snips) {
            rows += static_cast<int64_t>(s.rows.size());
            for (const auto& r : s.rows)
                total += r.cycles;
        }
        EXPECT_EQ(static_cast<int64_t>(snips.size()), want["snippets"].toInteger());
        EXPECT_EQ(rows, want["rows"].toInteger());
        EXPECT_EQ(total, want["total"].toInteger());
        const std::string json = cyclebenchJson(snips);
        EXPECT_EQ(QCryptographicHash::hash(QByteArray::fromStdString(json), QCryptographicHash::Sha256)
                      .toHex().toStdString(),
                  want["sha256"].toString().toStdString());
    }
}

// --- api.emulate (step 3) --------------------------------------------------------

namespace {

ElfImage coreImage()
{
    const QJsonObject ref = loadJson("core_ref.json");
    std::vector<std::pair<std::string, uint32_t>> syms;
    const QJsonObject js = ref["symbols"].toObject();
    for (auto it = js.begin(); it != js.end(); ++it)
        syms.emplace_back(it.key().toStdString(), static_cast<uint32_t>(it.value().toInteger()));
    return ElfImage::fromSegments(
        {{static_cast<uint32_t>(ref["code_base"].toInteger()), fromHex(ref["code_hex"].toString())}}, syms);
}

std::vector<int64_t> refCycles(const char* name, int run = 0)
{
    const QJsonObject c = loadJson("core_ref.json")["cases"].toObject()[name].toObject();
    std::vector<int64_t> v;
    for (const auto& r : c["runs"].toArray()[run].toObject()["rows"].toArray())
        v.push_back(r.toArray()[1].toInteger());
    return v;
}

std::vector<int64_t> cyclesOf(const Trace& t)
{
    std::vector<int64_t> v;
    for (const auto& r : t.rows)
        v.push_back(r.cycles);
    return v;
}

} // namespace

TEST(EmuEmulate, WindowsAndArgs)
{
    const ElfImage img = coreImage();
    Board tc = *boardByCliName("sam4s");
    tc.strict_window = true;
    EmuEntry entry{"core", std::nullopt};

    // the four ints of core_ref's runs; gated == whole call cut by window()
    EmulateOptions o;
    for (int64_t v : {0x11, 0, 0, 0x44})
        o.args.push_back(EmuArg::integer(v));
    EmulateResult g, w, c;
    o.gate = true;
    o.window = "trigger";
    ASSERT_TRUE(emulate(img, tc, entry, o, RunContext{}, g));
    EXPECT_TRUE(g.triggered);
    EXPECT_EQ(cyclesOf(g.trace), refCycles("sam4s-gate"));
    o.gate = false;
    o.window = "auto";
    ASSERT_TRUE(emulate(img, tc, entry, o, RunContext{}, w));
    EXPECT_TRUE(w.triggered);
    EXPECT_EQ(cyclesOf(w.trace), refCycles("sam4s-record-window"));
    o.window = "call";
    ASSERT_TRUE(emulate(img, tc, entry, o, RunContext{}, c));
    EXPECT_FALSE(c.triggered);
    EXPECT_EQ(cyclesOf(c.trace), refCycles("sam4s-record"));
    EXPECT_EQ(c.summary(), std::to_string(c.trace.size()) + " instructions, "
                               + std::to_string(c.trace.totalCycles())
                               + " cycles (whole call, CW308-ATSAM4S, cycle model cortex-m4)");

    // measured model through emulate
    Board m = tc;
    m.cycle_model = "cortex-m4-measured";
    EmulateResult mr;
    ASSERT_TRUE(emulate(img, m, entry, o, RunContext{}, mr));
    EXPECT_EQ(cyclesOf(mr.trace), refCycles("measured-record"));

    // buffers are alloc'd in argument order from heap_base, 4-aligned; the
    // setup hook runs after them
    EmulateOptions b;
    b.window = "call";
    b.args = {EmuArg::buffer({1, 2, 3}), EmuArg::integer(7), EmuArg::buffer({9})};
    uint32_t setupPtr = 0;
    b.setup = [&](Emulator& e) {
        std::string err;
        e.alloc(4, nullptr, setupPtr, err);
        return Status::ok();
    };
    EmulateResult br;
    ASSERT_TRUE(emulate(img, tc, entry, b, RunContext{}, br));
    EXPECT_EQ(br.argPointers, (std::vector<uint32_t>{tc.heap_base, 0, tc.heap_base + 4}));
    EXPECT_EQ(setupPtr, tc.heap_base + 8);
}

TEST(EmuEmulate, NeverRaised)
{
    const ElfImage img = coreImage();
    Board tc = *boardByCliName("sam4s");
    tc.strict_window = true;
    EmulateOptions o;
    o.args = {EmuArg::integer(7), EmuArg::integer(3)};
    EmulateResult r;
    const std::string want = "'sub' never raised the trigger (CW308-ATSAM4S: writes to ['0x400e0e30'])";
    o.window = "trigger";
    Status st = emulate(img, tc, EmuEntry{"sub", std::nullopt}, o, RunContext{}, r);
    EXPECT_EQ(st.message, want);
    EXPECT_EQ(st.pyType, "RuntimeError");
    o.gate = true;
    st = emulate(img, tc, EmuEntry{"sub", std::nullopt}, o, RunContext{}, r);
    EXPECT_EQ(st.message, want);
    // an address entry is repr'd as an int
    o.gate = false;
    const uint32_t sub = *img.resolve("sub");
    st = emulate(img, tc, EmuEntry{"", sub}, o, RunContext{}, r);
    EXPECT_EQ(st.message, std::to_string(sub) + " never raised the trigger (CW308-ATSAM4S: writes to ['0x400e0e30'])");
    // auto falls back to the whole call
    o.window = "auto";
    ASSERT_TRUE(emulate(img, tc, EmuEntry{"sub", std::nullopt}, o, RunContext{}, r));
    EXPECT_FALSE(r.triggered);
    EXPECT_EQ(r.trace.size(), 7u);
}

TEST(EmuEmulate, Sets)
{
    std::vector<SetWrite> w;
    ASSERT_TRUE(parseSets({"g_x=5:1", "0x20000010=-1:2", " y =0x1_00"}, w));
    ASSERT_EQ(w.size(), 3u);
    EXPECT_EQ(w[0].name, "g_x");
    EXPECT_EQ(w[0].data, (std::vector<uint8_t>{5}));
    EXPECT_EQ(w[1].data, (std::vector<uint8_t>{0xFF, 0xFF}));
    EXPECT_EQ(w[2].name, "y");
    EXPECT_EQ(w[2].data, (std::vector<uint8_t>{0, 1, 0, 0}));
    Status st = parseSets({"novalue="}, w);
    EXPECT_EQ(st.pyType, "SystemExit");
    EXPECT_EQ(st.message, "--set 'novalue=': expected SYMBOL=VALUE[:SIZE]");
    st = parseSets({"a=062"}, w);
    EXPECT_EQ(st.message, "invalid literal for int() with base 0: '062'");
    // values past 2^127: a 16-byte key with the top bit set, a 32-byte scalar
    ASSERT_TRUE(parseSets({"k=0x80000000000000000000000000000001:16",
                           "s=0x" + std::string(64, 'f') + ":32",
                           "t=-0x" + std::string(40, 'f') + ":24"}, w));
    ASSERT_EQ(w.size(), 3u);
    EXPECT_EQ(w[0].data.size(), 16u);
    EXPECT_EQ(w[0].data[0], 0x01);
    EXPECT_EQ(w[0].data[15], 0x80);
    EXPECT_EQ(w[1].data, std::vector<uint8_t>(32, 0xFF));
    // -(2^160 - 1) mod 2^192: 01 00 .. 00 (20 bytes) then FF x4
    std::vector<uint8_t> t(24, 0);
    t[0] = 1;
    for (size_t i = 20; i < 24; ++i)
        t[i] = 0xFF;
    EXPECT_EQ(w[2].data, t);

    const ElfImage img = coreImage();
    std::string err;
    auto e = Emulator::create(img, *boardByCliName("sam4s"), err);
    ASSERT_TRUE(e) << err;
    ASSERT_TRUE(parseSets({"0x20000010=0x01020304"}, w));
    ASSERT_TRUE(applySets(*e, w));
    uint8_t got[4] = {};
    e->read(0x20000010, got, 4);
    EXPECT_EQ(got[0], 4);
    EXPECT_EQ(got[3], 1);
    // addresses past 4 GiB fail as unicorn does, not wrap into SRAM;
    // ctypes keeps the low 64 bits, so 2^64 + addr does wrap in Python
    ASSERT_TRUE(parseSets({"0x120000010=7:1"}, w));
    st = applySets(*e, w);
    EXPECT_EQ(st.pyType, "unicorn.unicorn_py3.unicorn.UcError");
    EXPECT_EQ(st.message, "Invalid memory write (UC_ERR_WRITE_UNMAPPED)");
    e->read(0x20000010, got, 4);
    EXPECT_EQ(got[0], 4);
    ASSERT_TRUE(parseSets({"0x120000010=7:0"}, w));      // size 0: no write, no error
    ASSERT_TRUE(applySets(*e, w));
    ASSERT_TRUE(parseSets({"0x10000000020000010=9:1"}, w));
    ASSERT_TRUE(applySets(*e, w));
    e->read(0x20000010, got, 4);
    EXPECT_EQ(got[0], 9);
    ASSERT_TRUE(parseSets({"nosuch=1"}, w));
    st = applySets(*e, w);
    EXPECT_EQ(st.pyType, "KeyError");
    EXPECT_EQ(st.message.rfind("\"symbol 'nosuch' not in firmware (have: ", 0), 0u) << st.message;
}

// cortex-m4-measured rules in isolation
TEST(EmuCycleModel, Measured)
{
    Board tc = *boardByCliName("sam4s");
    tc.cycle_model = "cortex-m4-measured";
    const std::vector<int> none, r0{66}, r1{67}, lr{10};
    const std::vector<int64_t> vals0;
    auto size2 = [](uint32_t) -> uint32_t { return 2; };
    auto size4 = [](uint32_t) -> uint32_t { return 4; };
    cycles::M4State st;
    auto insn = [&](std::string_view mn, const std::vector<int>& src, const std::vector<int>& dst,
                    const std::vector<int>& ar, std::optional<uint32_t> beat) {
        cycles::M4Insn in;
        in.mnemonic = mn;
        in.src = &src;
        in.dst = &dst;
        in.addrRegs = &ar;
        in.vals = &vals0;
        in.address = 0x400100;
        in.size = 2;
        in.nextPc = 0x400102;
        in.firstBeatAddr = beat;
        return in;
    };
    // ldr; ldr (no dep, same bus): the first one loses a cycle
    int32_t prev = cycles::measuredCycles(tc, insn("ldr", r1, r0, r1, 0x20000000), st, nullptr, size2);
    EXPECT_EQ(prev, 2);
    EXPECT_EQ(cycles::measuredCycles(tc, insn("ldr", r1, r1, r1, 0x20000004), st, &prev, size2), 2);
    EXPECT_EQ(prev, 1);
    // nop after a load is free; then a dep stall: str via r0 written by a non-memory insn
    EXPECT_EQ(cycles::measuredCycles(tc, insn("nop", none, none, none, std::nullopt), st, &prev, size2), 0);
    EXPECT_EQ(cycles::measuredCycles(tc, insn("movs", none, r0, none, std::nullopt), st, &prev, size2), 1);
    EXPECT_EQ(cycles::measuredCycles(tc, insn("str", r0, none, r0, 0x20000002), st, &prev, size2), 1 + 1 + 3);
    // bx lr: 2, +1 for a 32-bit target at 2 mod 4 unless behind a multi-cycle insn
    cycles::M4State s2;
    cycles::M4Insn bx = insn("bx", lr, none, none, std::nullopt);
    bx.nextPc = 0x400202;
    EXPECT_EQ(cycles::measuredCycles(tc, bx, s2, nullptr, size4), 3);
    s2.multi = true;
    EXPECT_EQ(cycles::measuredCycles(tc, bx, s2, nullptr, size4), 2);
    EXPECT_TRUE(s2.dst.empty());
    EXPECT_EQ(s2.run, -1);
    // udiv from the operand values
    const std::vector<int64_t> dv{3, 7};
    cycles::M4Insn ud = insn("udiv", r0, r0, none, std::nullopt);
    ud.vals = &dv;
    EXPECT_EQ(cycles::measuredCycles(tc, ud, s2, nullptr, size2), 3);
    // it folded unless the instruction before was conditional
    cycles::M4State s3;
    EXPECT_EQ(cycles::measuredCycles(tc, insn("ite", none, none, none, std::nullopt), s3, nullptr, size2), 0);
    s3.in_it = true;
    EXPECT_EQ(cycles::measuredCycles(tc, insn("ite", none, none, none, std::nullopt), s3, nullptr, size2), 1);
}
