#include "emulator.h"

#include "cycle_model.h"
#include "memory_info.h"
#include "py_compat.h"
#include "reg_names.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

namespace emu {
namespace {

std::string hex8(uint64_t v)
{
    char b[24];
    std::snprintf(b, sizeof(b), "0x%08llx", static_cast<unsigned long long>(v));
    return b;
}

bool startsWith(std::string_view s, std::string_view p)
{
    return s.substr(0, p.size()) == p;
}

bool startsWithAny(std::string_view s, std::initializer_list<std::string_view> ps)
{
    for (std::string_view p : ps)
        if (startsWith(s, p))
            return true;
    return false;
}

std::string lower(std::string_view s)
{
    std::string r(s);
    for (char& c : r)
        if (c >= 'A' && c <= 'Z')
            c = static_cast<char>(c - 'A' + 'a');
    return r;
}

// emulator._MUL_LONG / is_wide_mul / is_mul
bool isWideMul(std::string_view base)
{
    return startsWithAny(lower(base), {"umull", "smull", "umlal", "smlal", "umaal", "smlsld"});
}

bool isMul(std::string_view base)
{
    return startsWithAny(lower(base), {"umull", "smull", "umlal", "smlal", "umaal", "smlsld",
                                       "mul", "mla", "mls", "smmul", "smmla", "smmls", "smul",
                                       "smla", "smls", "smuad", "smusd"});
}

constexpr uint64_t kPollEvery = 4096;   // code-hook calls between cancel checks

} // namespace

Emulator::Emulator(const ElfImage& img, const Board& board) : img_(img), tc_(board) {}

Emulator::~Emulator()
{
    if (uc_)
        uc_close(uc_);
}

std::unique_ptr<Emulator> Emulator::create(const ElfImage& img, const Board& board, std::string& err)
{
    std::unique_ptr<Emulator> e(new Emulator(img, board));
    if (!e->init(err))
        return nullptr;
    return e;
}

bool Emulator::init(std::string& err)
{
    // os.environ.setdefault("UC_IGNORE_REG_BREAK", "1")
    setenv("UC_IGNORE_REG_BREAK", "1", 0);
    int model = -1;
    if (tc_.cpu == "cortex-m3")
        model = UC_CPU_ARM_CORTEX_M3;
    else if (tc_.cpu == "cortex-m4")
        model = UC_CPU_ARM_CORTEX_M4;
    else if (tc_.cpu != "legacy-a15") {
        err = "unknown cpu " + py::repr(tc_.cpu) + "; have ['cortex-m3', 'cortex-m4', 'legacy-a15']";
        return false;
    }
    const bool mclass = model >= 0;
    const int mode = UC_MODE_THUMB | (mclass ? int(UC_MODE_MCLASS) : 0);
    uc_err ue = uc_open(UC_ARCH_ARM, static_cast<uc_mode>(mode), &uc_);
    if (ue != UC_ERR_OK) {
        uc_ = nullptr;
        err = uc_strerror(ue);
        return false;
    }
    if (mclass && (ue = uc_ctl_set_cpu_model(uc_, model)) != UC_ERR_OK) {
        err = uc_strerror(ue);
        return false;
    }
    if (!cs_.open(static_cast<cs_mode>(CS_MODE_THUMB | (mclass ? int(CS_MODE_MCLASS) : 0)), true, &err))
        return false;
    allocPtr_ = tc_.heap_base;

    const uint32_t magic = tc_.return_magic & ~1u;
    for (const Segment& s : img_.segments())
        if (s.contains(magic)) {
            err = "return_magic " + hex8(magic) + " lies inside the firmware segment at "
                + hex8(s.addr) + " (+" + std::to_string(s.data.size())
                + " bytes); pick an address the image does not occupy";
            return false;
        }
    for (const auto& [base, size] : tc_.regions)
        if ((ue = uc_mem_map(uc_, base, size, UC_PROT_ALL)) != UC_ERR_OK) {
            err = uc_strerror(ue);
            return false;
        }
    for (const Segment& s : img_.segments())
        if ((ue = uc_mem_write(uc_, s.addr, s.data.data(), s.data.size())) != UC_ERR_OK) {
            err = uc_strerror(ue);
            return false;
        }
    if ((ue = uc_hook_add(uc_, &unmappedHook_, UC_HOOK_MEM_UNMAPPED,
                          reinterpret_cast<void*>(&Emulator::hookUnmapped), this, 1, 0)) != UC_ERR_OK) {
        err = uc_strerror(ue);
        return false;
    }
    hooksOn();
    resetLog();
    return true;
}

void Emulator::hooksOn()
{
    if (hooksInstalled_)
        return;
    uc_hook_add(uc_, &hooks_[0], UC_HOOK_CODE, reinterpret_cast<void*>(&Emulator::hookCode), this, 1, 0);
    uc_hook_add(uc_, &hooks_[1], UC_HOOK_MEM_WRITE, reinterpret_cast<void*>(&Emulator::hookMem), this, 1, 0);
    uc_hook_add(uc_, &hooks_[2], UC_HOOK_MEM_READ, reinterpret_cast<void*>(&Emulator::hookMem), this, 1, 0);
    hooksInstalled_ = true;
    // a TB is instrumented for the hooks present when it is translated
    uc_ctl_flush_tb(uc_);
}

void Emulator::hooksOff()
{
    if (!hooksInstalled_)
        return;
    for (uc_hook h : hooks_)
        uc_hook_del(uc_, h);
    hooksInstalled_ = false;
    uc_ctl_flush_tb(uc_);
}

void Emulator::resetLog()
{
    cur_ = Trace();
    ++traceGen_;
    hasPending_ = false;
    pendMem_.clear();
    lastUnrecorded_.reset();
    overflow_ = false;
    memOverflow_ = false;
    itEnd_.reset();
    prevMnemonic_.reset();
    fetchLine_.reset();
    triggerHigh_ = 0;
    m4_ = cycles::M4State();
}

bool Emulator::alloc(uint32_t size, const uint8_t* data, uint32_t& ptr, std::string& err)
{
    const uint64_t p = (uint64_t(allocPtr_) + 3) & ~uint64_t(3);
    const uint64_t next = p + size;
    allocPtr_ = static_cast<uint32_t>(next);
    if (next >= tc_.heap_limit) {
        err = "SRAM scratch exhausted";
        return false;
    }
    ptr = static_cast<uint32_t>(p);
    if (data && size && uc_mem_write(uc_, p, data, size) != UC_ERR_OK) {
        err = "Invalid memory write (UC_ERR_WRITE_UNMAPPED)";
        return false;
    }
    return true;
}

bool Emulator::write(uint32_t addr, const void* data, size_t n)
{
    return uc_mem_write(uc_, addr, data, n) == UC_ERR_OK;
}

bool Emulator::read(uint32_t addr, void* data, size_t n)
{
    return uc_mem_read(uc_, addr, data, n) == UC_ERR_OK;
}

void Emulator::readRegs(const std::vector<int>& regs, std::vector<int64_t>& out)
{
    out.resize(regs.size());
    if (regs.empty())
        return;
    // 16 bytes per value: Q registers are 128-bit (UcReg128 in Python)
    std::vector<uint64_t>& buf = regBuf_;
    std::vector<void*>& ptrs = regPtrs_;
    buf.assign(regs.size() * 2, 0);
    ptrs.resize(regs.size());
    for (size_t i = 0; i < regs.size(); ++i)
        ptrs[i] = &buf[2 * i];
    if (uc_reg_read_batch(uc_, regs.data(), ptrs.data(), static_cast<int>(regs.size())) != UC_ERR_OK) {
        for (size_t i = 0; i < regs.size(); ++i)
            uc_reg_read(uc_, regs[i], ptrs[i]);
    }
    for (size_t i = 0; i < regs.size(); ++i) {
        // values >= 2^63 fold to negative: the int64 bit pattern. A Q value
        // keeps its low 64 bits (Python overflows its int64 column there).
        out[i] = static_cast<int64_t>(buf[2 * i]);
    }
}

uint32_t Emulator::insnSize(uint32_t pc)
{
    uint8_t b[2] = {0, 0};
    uc_mem_read(uc_, pc, b, 2);
    const uint32_t hw = uint32_t(b[0]) | uint32_t(b[1]) << 8;
    const uint32_t top = hw >> 11;
    return (top == 0b11101 || top == 0b11110 || top == 0b11111) ? 4 : 2;
}

uint32_t Emulator::spanEnd(uint32_t pc, int n)
{
    for (int i = 0; i < n; ++i)
        pc += insnSize(pc);
    return pc;
}

int Emulator::countInsns(uint32_t lo, uint32_t hi)
{
    int n = 0;
    for (uint32_t pc = lo; pc < hi; pc += insnSize(pc))
        ++n;
    return n;
}

const Decoded& Emulator::decode(uint32_t pc, uint32_t sizeHint)
{
    auto it = decodeCache_.find(pc);
    if (it != decodeCache_.end())
        return it->second;
    Decoded d;
    std::vector<uint8_t> code(std::max<uint32_t>(sizeHint, 4), 0);
    if (uc_mem_read(uc_, pc, code.data(), code.size()) != UC_ERR_OK && hookStatus_)
        fail(Status::error("emulation fault at " + std::string("pc=") + hex8(pc)
                           + ": Invalid memory read (UC_ERR_READ_UNMAPPED)"));
    const CapstoneApi* a = cs_.api();
    cs_insn* insn = nullptr;
    const size_t n = a->disasm(cs_.handle(), code.data(), code.size(), pc, 1, &insn);
    if (n == 0) {
        d.mnemonic = "undef";
        const size_t k = std::min<size_t>(sizeHint ? sizeHint : 2, code.size());
        for (size_t i = k; i-- > 0;)
            d.opcode = (d.opcode << 8) | code[i];
    } else {
        const csh h = cs_.handle();
        cs_regs rr, rw;
        uint8_t nr = 0, nw = 0;
        if (a->regs_access(h, insn, rr, &nr, rw, &nw) != CS_ERR_OK)
            nr = nw = 0;
        auto ucOf = [&](unsigned reg) -> int {
            const char* s = a->reg_name(h, reg);
            return ucRegFromName(s ? s : "");
        };
        auto keep = [](int r) {
            return r > 0 && r != UC_ARM_REG_PC && r != UC_ARM_REG_CPSR && r != UC_ARM_REG_APSR
                && r != UC_ARM_REG_ITSTATE;
        };
        for (uint8_t i = 0; i < nr; ++i) {
            const int r = ucOf(rr[i]);
            if (keep(r))
                d.src.push_back(r);
        }
        for (uint8_t i = 0; i < nw; ++i) {
            const int r = ucOf(rw[i]);
            if (keep(r))
                d.dst.push_back(r);
            const char* s = a->reg_name(h, rw[i]);
            if (s && std::strcmp(s, "pc") == 0)
                d.writes_pc = true;
        }
        d.n_op = static_cast<int>(std::min<size_t>(d.src.size(), 3));
        d.mnemonic = insn->mnemonic;
        const std::string_view base = cycles::baseOf(d.mnemonic);
        const cs_arm& arm = insn->detail->arm;
        std::vector<int> opRegs;      // -1: not a register operand / no Unicorn id
        for (uint8_t i = 0; i < arm.op_count; ++i)
            opRegs.push_back(arm.operands[i].type == ARM_OP_REG ? ucOf(arm.operands[i].reg) : -1);
        auto truthy = [](int r) { return r > 0; };
        if (isMul(base)) {
            std::vector<int> pair;
            auto slice = [&](size_t lo, size_t hi) {
                std::vector<int> v;
                for (size_t i = lo; i < hi && i < opRegs.size(); ++i)
                    v.push_back(opRegs[i]);
                return v;
            };
            if (isWideMul(base))
                pair = slice(2, 4);
            else if (opRegs.size() >= 3)
                pair = slice(1, 3);
            else
                pair = slice(0, 2);
            if (pair.size() == 2 && truthy(pair[0]) && truthy(pair[1]))
                d.muls = pair;
            if (startsWithAny(base, {"umlal", "smlal", "umaal", "smlsld"})) {
                const std::vector<int> before = d.src;
                for (int r : slice(0, 2))
                    if (truthy(r) && std::find(before.begin(), before.end(), r) == before.end())
                        d.src.push_back(r);
            }
        }
        const int nOps = arm.op_count;
        d.n_list = startsWithAny(base, {"ldm", "stm"}) ? std::max(nOps - 1, 1) : nOps;
        std::vector<int> ar;
        for (uint8_t i = 0; i < arm.op_count; ++i)
            if (arm.operands[i].type == ARM_OP_MEM)
                for (unsigned r : {unsigned(arm.operands[i].mem.base), unsigned(arm.operands[i].mem.index)})
                    if (r)
                        ar.push_back(ucOf(r));
        if (startsWithAny(base, {"push", "pop"}))
            ar.push_back(UC_ARM_REG_SP);
        else if (startsWithAny(base, {"ldm", "stm"}) && !opRegs.empty() && truthy(opRegs[0]))
            ar.push_back(opRegs[0]);
        for (int r : ar)
            if (r >= 0 && r != UC_ARM_REG_PC)
                d.addr_regs.push_back(r);
        std::sort(d.addr_regs.begin(), d.addr_regs.end());
        d.addr_regs.erase(std::unique(d.addr_regs.begin(), d.addr_regs.end()), d.addr_regs.end());
        for (size_t i = insn->size; i-- > 0;)
            d.opcode = (d.opcode << 8) | code[i];
        a->free(insn, n);
    }
    d.dst_apsr = d.dst;
    d.dst_apsr.push_back(UC_ARM_REG_APSR);
    return decodeCache_.emplace(pc, std::move(d)).first->second;
}

void Emulator::fail(Status s)
{
    if (hookStatus_)
        hookStatus_ = std::move(s);
    uc_emu_stop(uc_);
}

void Emulator::hookCode(uc_engine* uc, uint64_t address, uint32_t size, void* user)
{
    auto* e = static_cast<Emulator*>(user);
    if (e->ctx_ && (++e->hookCalls_ % kPollEvery) == 0 && e->ctx_->cancelled()) {
        e->cancelled_ = true;
        uc_emu_stop(uc);
        return;
    }
    if (!e->hookStatus_)
        return;
    const uint32_t pc = static_cast<uint32_t>(address);
    if (!e->record_) {
        e->lastUnrecorded_ = std::make_pair(pc, size);
        return;
    }
    const uint64_t n = e->cur_.rows.size();
    if (e->maxRecord_ && n >= e->maxRecord_) {
        e->overflow_ = true;
        uc_emu_stop(uc);
        return;
    }
    if (e->rowCap_ && n >= e->rowCap_) {
        e->memOverflow_ = true;
        uc_emu_stop(uc);
        return;
    }
    e->finalizePending(pc);
    const Decoded& d = e->decode(pc, size);
    Pending& p = e->pending_;
    p.address = pc;
    p.size = size;
    p.entry = &d;
    e->readRegs(d.src, p.vals);
    e->readRegs(d.muls, p.mvals);
    e->readRegs(d.dst, p.pre);
    p.trigIssue = e->triggerHigh_;
    e->hasPending_ = true;
}

void Emulator::hookMem(uc_engine* uc, uc_mem_type type, uint64_t address, int size, int64_t value,
                       void* user)
{
    auto* e = static_cast<Emulator*>(user);
    if (!e->hookStatus_)
        return;
    const Board& tc = e->tc_;
    const bool isWrite = type == UC_MEM_WRITE;
    const bool inSet = std::find(tc.trigger_set.begin(), tc.trigger_set.end(), address) != tc.trigger_set.end();
    const bool inClear = std::find(tc.trigger_clear.begin(), tc.trigger_clear.end(), address) != tc.trigger_clear.end();
    if (isWrite && (inSet || inClear)) {
        const bool hit = (static_cast<uint64_t>(value) & tc.trigger_mask) != 0;
        int nw;
        if (inSet)
            nw = tc.trigger_level ? int(hit) : ((hit || !tc.trigger_mask) ? 1 : e->triggerHigh_);
        else
            nw = hit ? 0 : e->triggerHigh_;
        if (nw != e->triggerHigh_) {
            e->triggerHigh_ = nw;
            if (e->recordOnTrigger_) {
                if (!nw) {
                    if (tc.strict_window) {
                        e->hasPending_ = false;    // the lowering store is outside the window
                        e->pendMem_.clear();
                    } else {
                        e->finalizePending(std::nullopt);
                    }
                } else if (tc.strict_window && e->lastUnrecorded_) {
                    const auto [a, sz] = *e->lastUnrecorded_;
                    e->prevMnemonic_ = e->decode(a, sz).mnemonic;
                    if (tc.fetch_line_bytes)
                        e->fetchLine_ = (int64_t(a) + sz - 1) / tc.fetch_line_bytes;
                }
                e->record_ = nw != 0;
            }
        }
        if (!tc.strict_window || e->recordOnTrigger_)
            return;
    }
    if (!e->record_)
        return;
    if (isWrite) {
        e->pendMem_.push_back({2, static_cast<uint32_t>(address),
                               static_cast<int64_t>(static_cast<uint64_t>(value) & 0xFFFFFFFFu)});
    } else {
        uint8_t raw[16] = {};
        const size_t n = std::min<size_t>(static_cast<size_t>(std::max(size, 0)), sizeof(raw));
        uc_mem_read(uc, address, raw, n);
        uint64_t v = 0;
        for (size_t i = std::min<size_t>(n, 8); i-- > 0;)
            v = (v << 8) | raw[i];
        e->pendMem_.push_back({1, static_cast<uint32_t>(address), static_cast<int64_t>(v)});
    }
}

bool Emulator::addWriteHook(uint32_t lo, uint32_t hi, WriteHook fn)
{
    auto box = std::make_unique<ExtraHook>();
    box->emu = this;
    box->fn = std::move(fn);
    if (uc_hook_add(uc_, &box->h, UC_HOOK_MEM_WRITE, reinterpret_cast<void*>(&Emulator::hookExtraWrite),
                    box.get(), lo, hi) != UC_ERR_OK)
        return false;
    extraHooks_.push_back(std::move(box));
    return true;
}

void Emulator::hookExtraWrite(uc_engine*, uc_mem_type, uint64_t address, int size, int64_t value, void* user)
{
    auto* box = static_cast<ExtraHook*>(user);
    box->fn(*box->emu, static_cast<uint32_t>(address), size, value);
}

bool Emulator::hookUnmapped(uc_engine*, uc_mem_type, uint64_t, int, int64_t, void*)
{
    // Python raises in this hook; its binding then returns false, Unicorn
    // stops with UC_ERR_*_UNMAPPED and emu_start raises UcError, which call()
    // reports as "emulation fault at pc=...: <uc_strerror>".
    return false;
}

void Emulator::finalizePending(std::optional<uint32_t> nextPc, bool returned)
{
    if (!hasPending_)
        return;
    hasPending_ = false;
    const Pending& p = pending_;      // stays intact until the next code hook refills it
    const Decoded& d = *p.entry;
    const uint32_t address = p.address, size = p.size;

    std::vector<int64_t>& res = res_;
    readRegs(d.dst_apsr, res);
    const int flags = static_cast<int>((static_cast<uint64_t>(res.back()) >> 28) & 0xF);
    res.pop_back();
    const std::string_view base = cycles::baseOf(d.mnemonic);
    const bool taken = nextPc && *nextPc != uint64_t(address) + size;
    const bool measured = tc_.measured();

    int cyc;
    if (measured) {
        cycles::M4Insn in;
        in.mnemonic = d.mnemonic;
        in.src = &d.src;
        in.dst = &d.dst;
        in.addrRegs = &d.addr_regs;
        in.nList = d.n_list;
        in.writesPc = d.writes_pc;
        in.address = address;
        in.size = size;
        in.nextPc = nextPc;
        in.returned = returned;
        in.vals = &p.vals;
        in.inIt = itEnd_ && address < *itEnd_ && !cycles::isIt(base);
        if (!pendMem_.empty())
            in.firstBeatAddr = pendMem_.front().addr;
        cyc = cycles::measuredCycles(tc_, in, m4_, cur_.rows.empty() ? nullptr : &cur_.rows.back().cycles,
                                     [this](uint32_t pc) { return insnSize(pc); });
    } else {
        cyc = cycles::tableRowCycles(tc_, d.mnemonic, d.n_list, prevMnemonic_, taken, returned, d.writes_pc);
    }
    prevMnemonic_ = d.mnemonic;

    const uint32_t row = static_cast<uint32_t>(cur_.rows.size());
    TraceRow r;
    if (!pendMem_.empty()) {
        for (const Beat& b : pendMem_)
            cur_.beats.push_back({row, b.access, b.addr, b.data});
        r.access = pendMem_.back().access;
        r.addr = pendMem_.back().addr;
        r.data = pendMem_.back().data;
        pendMem_.clear();
    }
    for (size_t i = 0; i < d.dst.size() && i < p.pre.size() && i < res.size(); ++i)
        cur_.rw.push_back({row, static_cast<int16_t>(d.dst[i]), p.pre[i], res[i]});

    // IT skips: control fell past instructions the code hook never saw
    if (cycles::isIt(base))
        itEnd_ = spanEnd(address + size, static_cast<int>(base.size()) - 1);
    int nSkipped = 0;
    if (nextPc && itEnd_ && address < *itEnd_ && uint64_t(address) + size < *nextPc && *nextPc <= *itEnd_)
        nSkipped = countInsns(address + size, *nextPc);
    if (itEnd_ && (!nextPc || !(address <= *nextPc && *nextPc < *itEnd_)))
        itEnd_.reset();

    if (!measured)
        cyc += cycles::contentionAndPenalty(tc_, base, r.access, r.addr);
    cyc += cycles::fetchLineCycles(tc_, address, size, fetchLine_);
    // a skipped instruction still passes through the pipeline
    cyc += nSkipped * (measured ? 1 : tc_.skipped_cost);
    if (measured && nSkipped) {
        m4_.dst.clear();
        m4_.exposed = false;
        m4_.run = -1;
    }

    r.skipped = static_cast<uint8_t>(nSkipped);
    r.pc = address;
    r.cycles = cyc;
    r.op1 = d.n_op > 0 ? p.vals[0] : 0;
    r.op2 = d.n_op > 1 ? p.vals[1] : 0;
    r.op3 = d.n_op > 2 ? p.vals[2] : 0;
    r.res = res.empty() ? 0 : res[0];
    r.wb_reg = static_cast<int16_t>(d.dst.empty() ? -1 : d.dst[0]);
    r.wb_prev = p.pre.empty() ? 0 : p.pre[0];
    r.mul_a = p.mvals.size() > 0 ? p.mvals[0] : 0;
    r.mul_b = p.mvals.size() > 1 ? p.mvals[1] : 0;
    if (!p.mvals.empty() && res.size() > 1)
        r.mul_res = static_cast<int64_t>((static_cast<uint64_t>(res[1]) & 0xFFFFFFFFu) << 32
                                         | (static_cast<uint64_t>(res[0]) & 0xFFFFFFFFu));
    else if (!p.mvals.empty())
        r.mul_res = res.empty() ? 0 : res[0];
    r.wb_reg2 = static_cast<int16_t>(d.dst.size() > 1 ? d.dst[1] : -1);
    r.res2 = res.size() > 1 ? res[1] : 0;
    r.wb_prev2 = p.pre.size() > 1 ? p.pre[1] : 0;
    r.trigger = static_cast<uint8_t>(tc_.strict_window ? (triggerHigh_ && p.trigIssue) : triggerHigh_ != 0);
    r.flags = static_cast<uint8_t>(flags);
    r.opcode = d.opcode;
    if (d.mnem_gen != traceGen_) {
        d.mnem_id = cur_.intern(d.mnemonic);
        d.mnem_gen = traceGen_;
    }
    r.mnem = d.mnem_id;
    if (cur_.rows.size() == cur_.rows.capacity())
        cur_.rows.reserve(cur_.rows.size() + std::max<size_t>(4096, cur_.rows.size() / 4));
    cur_.rows.push_back(r);
    if (ctx_ && ctx_->progress && (cur_.rows.size() & 0xFFFF) == 0)
        ctx_->progress(static_cast<int64_t>(cur_.rows.size()), 0);
}

Status Emulator::call(const std::string& entry, const std::vector<int64_t>& args,
                      std::optional<bool> record, std::optional<bool> recordOnTrigger,
                      uint64_t maxInstructions, uint64_t maxRecord, Trace* out, const RunContext& ctx)
{
    const auto a = img_.resolve(entry);
    if (!a) {
        std::vector<std::string> names;
        for (const auto& s : img_.symbols())
            names.push_back(s.first);
        std::sort(names.begin(), names.end());
        std::string have;
        for (size_t i = 0; i < names.size(); ++i)
            have += (i ? ", " : "") + names[i];
        // str(KeyError(msg)) is repr(msg)
        return Status::error(py::repr("symbol " + py::repr(entry) + " not in firmware (have: " + have + ")"), "KeyError");
    }
    return call(*a, args, record, recordOnTrigger, maxInstructions, maxRecord, out, ctx);
}

Status Emulator::call(uint32_t entry, const std::vector<int64_t>& args, std::optional<bool> record,
                      std::optional<bool> recordOnTrigger, uint64_t maxInstructions, uint64_t maxRecord,
                      Trace* out, const RunContext& ctx)
{
    if (args.size() > 4)
        return Status::error("only register-passed args (<=4) supported", "NotImplementedError");
    if (recordOnTrigger)
        recordOnTrigger_ = *recordOnTrigger;
    record_ = recordOnTrigger_ ? false : (record ? *record : record_);

    for (int i = 0; i < 4; ++i) {
        const uint64_t v = (i < static_cast<int>(args.size()) ? static_cast<uint64_t>(args[i]) : 0) & 0xFFFFFFFFu;
        uc_reg_write(uc_, UC_ARM_REG_R0 + i, &v);
    }
    const uint64_t zero = 0, sp = tc_.stack_top, lr = tc_.return_magic | 1u;
    uc_reg_write(uc_, UC_ARM_REG_R12, &zero);
    uc_reg_write(uc_, UC_ARM_REG_APSR, &zero);
    uc_reg_write(uc_, UC_ARM_REG_SP, &sp);
    uc_reg_write(uc_, UC_ARM_REG_LR, &lr);
    resetLog();
    maxRecord_ = maxRecord;
    hookStatus_ = Status::ok();
    cancelled_ = false;
    hookCalls_ = 0;
    ctx_ = &ctx;

    const bool fast = !record_ && !recordOnTrigger_;
    rowCap_ = 0;
    if (!fast) {
        size_t budget = ctx.memory_budget;
        if (!budget) {
            const int64_t avail = memoryAvailableBytes();
            budget = avail > 0 ? static_cast<size_t>(avail / 10 * 4) : 0;
        }
        rowCap_ = budget ? std::max<uint64_t>(budget / Trace::kBytesPerRow, 1) : 0;
        // With a row limit, one reservation up front replaces the regrowth
        // (no old + new buffer at once). Untouched pages cost no memory.
        // The return closes one more row after the limit check: +1.
        // Only with a memory cap known: a bare --max-rows (2e9, say) on a
        // system without one must not ask for it all at once. Capped at
        // 1<<24 rows too; past that the buffer grows as before.
        if (maxRecord_ && rowCap_) {
            const uint64_t cap = std::min<uint64_t>(std::min(maxRecord_, rowCap_) + 1, uint64_t(1) << 24);
            try {
                cur_.rows.reserve(static_cast<size_t>(cap));
            } catch (const std::exception&) {
                // grows on demand instead; running out then is reported as usual
            }
        }
    }

    // Fast pre-runs have no hook of ours to poll the cancel flag: a
    // watchdog thread stops the engine instead.
    std::mutex m;
    std::condition_variable cv;
    bool running = true;
    std::thread watchdog;
    if (fast) {
        hooksOff();
        if (ctx.cancel)
            watchdog = std::thread([&] {
                std::unique_lock<std::mutex> lk(m);
                while (running) {
                    if (ctx.cancelled()) {
                        cancelled_ = true;
                        uc_emu_stop(uc_);
                        return;
                    }
                    cv.wait_for(lk, std::chrono::milliseconds(20));
                }
            });
    } else if (ctx.cancelled()) {
        ctx_ = nullptr;
        return Status::cancelled();
    }
    const uc_err ue = uc_emu_start(uc_, entry | 1u, tc_.return_magic, 0, maxInstructions);
    if (watchdog.joinable()) {
        {
            std::lock_guard<std::mutex> lk(m);
            running = false;
        }
        cv.notify_all();
        watchdog.join();
    }
    if (fast)
        hooksOn();
    ctx_ = nullptr;

    if (cancelled_) {
        resetLog();   // nothing of a failed run is kept (nor its row reservation)
        return Status::cancelled();
    }
    if (ue != UC_ERR_OK) {
        uint64_t pc = 0;
        uc_reg_read(uc_, UC_ARM_REG_PC, &pc);
        resetLog();
        return Status::error("emulation fault at pc=" + hex8(pc & 0xFFFFFFFFu) + ": " + uc_strerror(ue));
    }
    if (!hookStatus_) {
        resetLog();
        return hookStatus_;
    }
    if (overflow_) {
        resetLog();
        return Status::error("the recorded window passed " + std::to_string(maxRecord)
                             + " instructions; narrow the window (fewer iterations, a gate) or raise "
                               "the limit (--max-rows, 0 = none)");
    }
    if (memOverflow_) {
        const uint64_t cap = rowCap_;
        resetLog();
        return Status::error("not enough memory for more than " + std::to_string(cap)
                             + " recorded instructions; narrow the window or lower --max-rows");
    }
    uint64_t pc = 0;
    uc_reg_read(uc_, UC_ARM_REG_PC, &pc);
    pc &= ~uint64_t(1);
    if (pc != (tc_.return_magic & ~1u))
        return Status::error("emulation stopped at pc=" + hex8(pc) + " before returning (instruction limit "
                             + std::to_string(maxInstructions)
                             + " reached?); the trace would be silently truncated");
    finalizePending(std::nullopt, true);
    if (out)
        *out = std::move(cur_);
    cur_ = Trace();
    ++traceGen_;
    return Status::ok();
}

} // namespace emu
