// Step 1 of the native emulator: unicorn (static, localised) and capstone
// (the venv's file, dlopen'ed by sha256) behave exactly as they do under
// sca-sim-trace's Python bindings. tools/smoke_ref.py ran smoke.S there and
// logged every hook call (pc, size, registers, bus beats) and capstone's
// decoding of every executed instruction (mnemonic, op_str, operand types,
// regs_access names and their Unicorn ids) into smoke_ref.json; this test
// produces the same log natively and compares it line by line.
#include "capstone_rt.h"
#include "reg_names.h"

#include <unicorn/unicorn.h>

#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

#include <gtest/gtest.h>

#include <algorithm>
#include <cinttypes>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

using namespace emu;

namespace {

constexpr uint32_t kCodeBase = 0x00400000;
constexpr uint32_t kStackTop = 0x20001608;
constexpr uint32_t kReturnMagic = 0x0040FFF0;
constexpr size_t kCount = 1000;
const struct { uint64_t base, size; } kRegions[] = {
    {0x00400000, 0x100000}, {0x20000000, 0x20000},
    {0x40000000, 0x10000000}, {0xE000E000, 0x1000}};
const struct { const char* name; int id; } kLogRegs[] = {
    {"r0", UC_ARM_REG_R0}, {"r1", UC_ARM_REG_R1}, {"r2", UC_ARM_REG_R2},
    {"r3", UC_ARM_REG_R3}, {"r4", UC_ARM_REG_R4}, {"r12", UC_ARM_REG_R12},
    {"sp", UC_ARM_REG_SP}, {"lr", UC_ARM_REG_LR}, {"apsr", UC_ARM_REG_APSR}};

std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char* f, ...)
{
    char buf[512];
    va_list ap;
    va_start(ap, f);
    vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

std::string hex(const uint8_t* p, size_t n)
{
    std::string s;
    for (size_t i = 0; i < n; ++i)
        s += fmt("%02x", p[i]);
    return s;
}

struct Smoke {
    uc_engine* uc = nullptr;
    CsHandle cs;
    std::vector<std::string> log;
    std::set<uint64_t> decoded;

    std::string regsLine()
    {
        int ids[9];
        uint64_t vals[9] = {};
        void* ptrs[9];
        for (int i = 0; i < 9; ++i) {
            ids[i] = kLogRegs[i].id;
            ptrs[i] = &vals[i];
        }
        EXPECT_EQ(uc_reg_read_batch(uc, ids, ptrs, 9), UC_ERR_OK);
        std::string s;
        for (int i = 0; i < 9; ++i)
            s += fmt("%s%s=%08" PRIx64, i ? " " : "", kLogRegs[i].name, vals[i] & 0xFFFFFFFFu);
        return s;
    }

    void decode(uint64_t pc, uint32_t size)
    {
        std::vector<uint8_t> raw(std::max<uint32_t>(size, 4));
        ASSERT_EQ(uc_mem_read(uc, pc, raw.data(), raw.size()), UC_ERR_OK);
        const CapstoneApi* a = cs.api();
        cs_insn* insn = nullptr;
        size_t n = a->disasm(cs.handle(), raw.data(), raw.size(), pc, 1, &insn);
        if (n == 0) {
            log.push_back(fmt("D pc=%08" PRIx64 " undef", pc));
            return;
        }
        cs_regs rr, rw;
        uint8_t nr = 0, nw = 0;
        ASSERT_EQ(a->regs_access(cs.handle(), insn, rr, &nr, rw, &nw), CS_ERR_OK);
        auto names = [&](const uint16_t* regs, uint8_t cnt, std::string& nm, std::string& ids) {
            for (uint8_t i = 0; i < cnt; ++i) {
                const char* s = a->reg_name(cs.handle(), regs[i]);
                std::string name = s ? s : "";
                nm += (i ? "," : "") + name;
                ids += (i ? "," : "") + std::to_string(ucRegFromName(name));
            }
        };
        std::string rn, wn, ur, uw;
        names(rr, nr, rn, ur);
        names(rw, nw, wn, uw);
        std::string optypes;
        const cs_arm& arm = insn->detail->arm;
        for (uint8_t i = 0; i < arm.op_count; ++i)
            optypes += (i ? ";" : "") + std::to_string(static_cast<int>(arm.operands[i].type));
        log.push_back(fmt("D pc=%08" PRIx64 " size=%u bytes=%s mnem=%s ops=[%s] optypes=[%s] ",
                          pc, insn->size, hex(raw.data(), insn->size).c_str(),
                          insn->mnemonic, insn->op_str, optypes.c_str())
                      + "read=[" + rn + "] write=[" + wn + "] uc_read=[" + ur
                      + "] uc_write=[" + uw + "]");
        a->free(insn, n);
    }

    static void hookCode(uc_engine*, uint64_t address, uint32_t size, void* user)
    {
        auto* s = static_cast<Smoke*>(user);
        s->log.push_back(fmt("C pc=%08" PRIx64 " size=%u ", address, size) + s->regsLine());
        if (s->decoded.insert(address).second)
            s->decode(address, size);
    }

    static void hookMem(uc_engine* uc, uc_mem_type type, uint64_t address, int size,
                        int64_t value, void* user)
    {
        auto* s = static_cast<Smoke*>(user);
        if (type == UC_MEM_WRITE) {
            s->log.push_back(fmt("W addr=%08" PRIx64 " size=%d value=%08" PRIx64, address, size,
                                 static_cast<uint64_t>(value) & 0xFFFFFFFFu));
        } else {
            uint8_t raw[8] = {};
            uc_mem_read(uc, address, raw, static_cast<size_t>(size));
            uint64_t v = 0;
            for (int i = size - 1; i >= 0; --i)
                v = (v << 8) | raw[i];
            s->log.push_back(fmt("R addr=%08" PRIx64 " size=%d reported=%" PRId64 " value=%08" PRIx64,
                                 address, size, value, v));
        }
    }

    static bool hookUnmapped(uc_engine*, uc_mem_type, uint64_t address, int, int64_t, void* user)
    {
        static_cast<Smoke*>(user)->log.push_back(fmt("U addr=%08" PRIx64, address));
        return false;
    }
};

QJsonObject loadRef()
{
    QFile f(TRS_EMU_TEST_DATA "/smoke_ref.json");
    if (!f.open(QIODevice::ReadOnly))
        return {};
    return QJsonDocument::fromJson(f.readAll()).object();
}

} // namespace

TEST(EmuSmoke, CapstoneIsTheVenvLibrary)
{
    std::string why;
    const CapstoneApi* a = capstone(&why);
    ASSERT_NE(a, nullptr) << why;
    EXPECT_EQ(a->sha256, expectedCapstoneSha256());
    EXPECT_EQ(a->major, 5);
    EXPECT_EQ(a->minor, 0);
    const QJsonObject ref = loadRef();
    ASSERT_FALSE(ref.isEmpty());
    // the library Python's capstone binding (5.0.7) loads, by content
    EXPECT_EQ(a->sha256, ref["capstone_sha256"].toString().toStdString()) << a->path;
    EXPECT_EQ(ref["capstone"].toString().toStdString(), "5.0.7");
    EXPECT_TRUE(nativeEmuAvailable());
}

TEST(EmuSmoke, UnicornVersion)
{
    unsigned int major = 0, minor = 0;
    unsigned int v = uc_version(&major, &minor);
    EXPECT_EQ(major, 2u);
    EXPECT_EQ(minor, 1u);
    EXPECT_EQ(v >> 8, 0x020104u);
}

TEST(EmuSmoke, HookLogEqualsPython)
{
    const QJsonObject ref = loadRef();
    ASSERT_FALSE(ref.isEmpty()) << "smoke_ref.json missing";
    const QByteArray code = QByteArray::fromHex(ref["code_hex"].toString().toLatin1());
    ASSERT_EQ(static_cast<uint32_t>(ref["code_base"].toInteger()), kCodeBase);
    ASSERT_GT(code.size(), 0);

    setenv("UC_IGNORE_REG_BREAK", "1", 1);
    Smoke s;
    std::string err;
    ASSERT_TRUE(s.cs.open(static_cast<cs_mode>(CS_MODE_THUMB | CS_MODE_MCLASS), true, &err)) << err;
    ASSERT_EQ(uc_open(UC_ARCH_ARM, static_cast<uc_mode>(UC_MODE_THUMB | UC_MODE_MCLASS), &s.uc), UC_ERR_OK);
    ASSERT_EQ(uc_ctl_set_cpu_model(s.uc, UC_CPU_ARM_CORTEX_M4), UC_ERR_OK);
    for (const auto& r : kRegions)
        ASSERT_EQ(uc_mem_map(s.uc, r.base, r.size, UC_PROT_ALL), UC_ERR_OK);
    ASSERT_EQ(uc_mem_write(s.uc, kCodeBase, code.constData(), static_cast<size_t>(code.size())), UC_ERR_OK);

    uc_hook hu;
    ASSERT_EQ(uc_hook_add(s.uc, &hu, UC_HOOK_MEM_UNMAPPED, reinterpret_cast<void*>(&Smoke::hookUnmapped),
                          &s, 1, 0), UC_ERR_OK);
    uc_hook hooks[3];
    auto hooksOn = [&] {
        ASSERT_EQ(uc_hook_add(s.uc, &hooks[0], UC_HOOK_CODE, reinterpret_cast<void*>(&Smoke::hookCode), &s, 1, 0), UC_ERR_OK);
        ASSERT_EQ(uc_hook_add(s.uc, &hooks[1], UC_HOOK_MEM_WRITE, reinterpret_cast<void*>(&Smoke::hookMem), &s, 1, 0), UC_ERR_OK);
        ASSERT_EQ(uc_hook_add(s.uc, &hooks[2], UC_HOOK_MEM_READ, reinterpret_cast<void*>(&Smoke::hookMem), &s, 1, 0), UC_ERR_OK);
        ASSERT_EQ(uc_ctl_flush_tb(s.uc), UC_ERR_OK);
    };
    auto hooksOff = [&] {
        for (uc_hook h : hooks)
            ASSERT_EQ(uc_hook_del(s.uc, h), UC_ERR_OK);
        ASSERT_EQ(uc_ctl_flush_tb(s.uc), UC_ERR_OK);
    };

    hooksOn();
    for (int run = 1; run <= 3; ++run) {
        const bool fast = run == 2;
        for (int i = 0; i < 4; ++i) {
            uint32_t v = static_cast<uint32_t>(0x11111111ull * (i + 1) * run);
            ASSERT_EQ(uc_reg_write(s.uc, UC_ARM_REG_R0 + i, &v), UC_ERR_OK);
        }
        uint32_t zero = 0, sp = kStackTop, lr = kReturnMagic | 1;
        uc_reg_write(s.uc, UC_ARM_REG_R12, &zero);
        uc_reg_write(s.uc, UC_ARM_REG_APSR, &zero);
        uc_reg_write(s.uc, UC_ARM_REG_SP, &sp);
        uc_reg_write(s.uc, UC_ARM_REG_LR, &lr);
        s.log.push_back(fmt("RUN %d %s", run, fast ? "fast" : "recorded"));
        if (fast)
            hooksOff();
        ASSERT_EQ(uc_emu_start(s.uc, kCodeBase | 1, kReturnMagic, 0, kCount), UC_ERR_OK);
        if (fast)
            hooksOn();
        uint64_t pc = 0;
        uc_reg_read(s.uc, UC_ARM_REG_PC, &pc);
        uint8_t mem[16];
        uc_mem_read(s.uc, 0x20000100, mem, sizeof(mem));
        s.log.push_back(fmt("END pc=%08" PRIx64 " ", pc & 0xFFFFFFFFu) + s.regsLine()
                        + " mem=" + hex(mem, sizeof(mem)));
    }
    uc_close(s.uc);

    const QJsonArray want = ref["log"].toArray();
    ASSERT_EQ(s.log.size(), static_cast<size_t>(want.size()));
    for (size_t i = 0; i < s.log.size(); ++i)
        EXPECT_EQ(s.log[i], want[static_cast<int>(i)].toString().toStdString()) << "log line " << i;

    // IT-skipped instructions fire no code hook, in either log
    std::set<uint64_t> skipped;
    for (const QJsonValue& v : ref["it_skipped"].toArray())
        skipped.insert(static_cast<uint64_t>(v.toInteger()));
    ASSERT_EQ(skipped.size(), 2u);
    int codeHooks = 0;
    for (const std::string& line : s.log) {
        if (line.rfind("C pc=", 0) != 0)
            continue;
        ++codeHooks;
        EXPECT_EQ(skipped.count(std::stoull(line.substr(5, 8), nullptr, 16)), 0u) << line;
    }
    EXPECT_EQ(codeHooks, 2 * 18);   // 18 executed instructions per recorded run
}
