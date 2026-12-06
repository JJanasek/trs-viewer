#include "cycle_model.h"

#include <unicorn/unicorn.h>

#include "py_compat.h"

#include <algorithm>
#include <unordered_map>

namespace emu::cycles {
namespace {

const std::unordered_map<std::string_view, int>& m3Table()
{
    static const std::unordered_map<std::string_view, int> t = {
        {"ldr", 2}, {"ldrb", 2}, {"ldrh", 2}, {"ldrsb", 2}, {"ldrsh", 2}, {"ldrd", 3},
        {"str", 2}, {"strb", 2}, {"strh", 2}, {"strd", 3},
        {"mul", 1}, {"mla", 2}, {"mls", 2}, {"umull", 5}, {"smull", 5},
        {"udiv", 6}, {"sdiv", 6},
        {"nop", 1}, {"dsb", 2}, {"isb", 2}, {"dmb", 2}};
    return t;
}

const std::unordered_map<std::string_view, int>& m4Table()
{
    static const std::unordered_map<std::string_view, int> t = {
        {"ldr", 2}, {"ldrb", 2}, {"ldrh", 2}, {"ldrsb", 2}, {"ldrsh", 2}, {"ldrd", 3},
        {"str", 1}, {"strb", 1}, {"strh", 1}, {"strd", 2},
        {"mul", 1}, {"mla", 1}, {"mls", 1}, {"umull", 1}, {"smull", 1},
        {"umlal", 1}, {"smlal", 1}, {"umaal", 1},
        {"udiv", 7}, {"sdiv", 7},
        {"nop", 1}, {"dsb", 2}, {"isb", 2}, {"dmb", 2}};
    return t;
}

bool startsWith(std::string_view s, std::string_view p)
{
    return s.substr(0, p.size()) == p;
}

bool isCond(std::string_view c)
{
    static const char* const kConds[] = {"eq", "ne", "cs", "hs", "cc", "lo", "mi", "pl", "vs",
                                         "vc", "hi", "ls", "ge", "lt", "gt", "le", "al"};
    for (const char* k : kConds)
        if (c == k)
            return true;
    return false;
}

} // namespace

std::string_view baseOf(std::string_view mnemonic)
{
    const size_t dot = mnemonic.find('.');
    return dot == std::string_view::npos ? mnemonic : mnemonic.substr(0, dot);
}

Branch matchBranch(std::string_view s)
{
    // the regex's alternatives in order, each with an optional condition
    // and an optional .w/.n: the first full match wins, as re.match does
    static const char* const kKinds[] = {"b", "bl", "bx", "blx", "cbz", "cbnz", "tbb", "tbh"};
    for (const char* k : kKinds) {
        const std::string_view kind(k);
        if (!startsWith(s, kind))
            continue;
        std::string_view rest = s.substr(kind.size());
        auto tail = [](std::string_view t) { return t.empty() || t == ".w" || t == ".n"; };
        // with a condition first (greedy optional group), then without
        if (rest.size() >= 2 && isCond(rest.substr(0, 2)) && tail(rest.substr(2)))
            return {true, kind, true};
        if (tail(rest))
            return {true, kind, false};
    }
    return {};
}

bool isIt(std::string_view b)
{
    if (b.size() < 2 || b.size() > 5 || b[0] != 'i' || b[1] != 't')
        return false;
    for (size_t i = 2; i < b.size(); ++i)
        if (b[i] != 't' && b[i] != 'e')
            return false;
    return true;
}

int tableCycles(std::string_view mnemonic, int nList, const std::string& model,
                const std::optional<std::string>& prev)
{
    const std::string_view base = baseOf(mnemonic);
    if (startsWith(base, "ldm") || startsWith(base, "pop") || startsWith(base, "stm")
        || startsWith(base, "push"))
        return 1 + std::max(nList, 1);
    if (model == "cortex-m4" && startsWith(base, "ldr") && prev
        && startsWith(baseOf(*prev), "ldr"))
        return startsWith(base, "ldrd") ? 2 : 1;
    const auto& table = model == "cortex-m4" ? m4Table() : m3Table();
    auto it = table.find(base);
    return it == table.end() ? 1 : it->second;
}

int tableRowCycles(const Board& tc, std::string_view mnemonic, int nList,
                   const std::optional<std::string>& prev, bool taken, bool returned, bool writesPc)
{
    int cyc = tableCycles(mnemonic, nList, tc.cycle_model, prev);
    const Branch br = matchBranch(baseOf(mnemonic));
    if (taken && br.match)
        cyc = 3;
    if (tc.refill_on_pc_write) {
        if (br.match) {
            if (br.kind == "tbb" || br.kind == "tbh")
                cyc = 2 + kRefill;
            else if (((br.kind == "b" || br.kind == "bl" || br.kind == "bx" || br.kind == "blx")
                      && !br.cond)
                     || returned)
                cyc = 1 + kRefill;
        } else if (writesPc && (taken || returned)) {
            cyc += kRefill;
        }
    }
    return cyc;
}

int contentionAndPenalty(const Board& tc, std::string_view base, int lastAccess, uint32_t lastAddr)
{
    int add = 0;
    if (tc.flash_contention && lastAccess == 1 && tc.flash_range.first <= lastAddr
        && lastAddr < tc.flash_range.second)
        add += 1;
    if (tc.branch_compare_penalty && (base == "cbz" || base == "cbnz"))
        add += 1;
    return add;
}

int fetchLineCycles(const Board& tc, uint32_t address, uint32_t size, std::optional<int64_t>& fetchLine)
{
    if (!tc.fetch_line_bytes || !(tc.flash_range.first <= address && address < tc.flash_range.second))
        return 0;
    const int64_t nb = tc.fetch_line_bytes;
    const int64_t a = address;
    int add = 0;
    for (int64_t line = a / nb; line <= (a + std::max<int64_t>(size, 1) - 1) / nb; ++line)
        if (!fetchLine || *fetchLine != line) {
            ++add;
            fetchLine = line;
        }
    return add;
}

int divCycles(int64_t a64, int64_t b64, bool isSigned)
{
    uint64_t a = static_cast<uint64_t>(a64) & 0xFFFFFFFFu;
    uint64_t b = static_cast<uint64_t>(b64) & 0xFFFFFFFFu;
    if (isSigned) {
        a = (a >> 31) ? (uint64_t(1) << 32) - a : a;
        b = (b >> 31) ? (uint64_t(1) << 32) - b : b;
    }
    if (a == 0 || b == 0)
        return 2;
    const int d = py::bitLength(a) - py::bitLength(b);
    // Python's d // 4 floors; d >= 0 here
    return d < 0 ? 3 : std::min(5 + d / 4, 12);
}

int measuredCycles(const Board& tc, const M4Insn& in, M4State& st, int32_t* prevRowCycles,
                   const std::function<uint32_t(uint32_t)>& insnSize)
{
    const std::string_view base = baseOf(in.mnemonic);
    const bool taken = in.nextPc && *in.nextPc != uint64_t(in.address) + in.size;
    bool dep = false;
    for (int r : *in.addrRegs)
        if (std::find(st.dst.begin(), st.dst.end(), r) != st.dst.end()) {
            dep = true;
            break;
        }
    int cyc = 1;
    bool mem = false, exposed = false, flash = false;
    bool redirect = false;          // did control leave the line?
    bool early = false;             // ... to a target fetched early?

    const bool load = base == "ldr" || base == "ldrb" || base == "ldrh" || base == "ldrsb" || base == "ldrsh";
    const bool store = base == "str" || base == "strb" || base == "strh";
    if (load || store) {
        mem = true;
        const uint32_t a = in.firstBeatAddr.value_or(0);
        flash = tc.flash_range.first <= a && a < tc.flash_range.second;
        cyc = load ? 2 : 1;
        if (st.exposed && st.flash == flash && !dep && prevRowCycles)
            *prevRowCycles -= 1;            // pipelined with the load before
        if (dep && !st.mem)
            cyc += 1;
        if ((base == "ldr" || base == "str") && (a & 3))
            cyc += load ? 2 : 3;            // split into several transfers
        else if ((base == "ldrh" || base == "ldrsh" || base == "strh") && (a & 1))
            cyc += 1;
        exposed = load;
        if (in.writesPc) {                  // ldr pc, [...]
            cyc += 3;
            redirect = true;
        }
    } else if (startsWith(base, "ldrd") || startsWith(base, "strd")) {
        mem = true;
        cyc = 3 + ((dep && !st.mem) ? 1 : 0);
    } else if (startsWith(base, "ldm") || startsWith(base, "stm") || startsWith(base, "push")
               || startsWith(base, "pop")) {
        mem = true;
        cyc = 1 + std::max(in.nList, 1) + ((dep && !st.mem) ? 1 : 0);
        if (in.writesPc && (taken || in.returned)) {
            cyc += 3;
            redirect = true;
        }
    } else if (isIt(base)) {
        cyc = st.in_it ? 1 : 0;
    } else if (base == "nop") {
        cyc = st.exposed ? 0 : 1;
    } else if (base == "udiv" || base == "sdiv") {
        const std::vector<int64_t>& v = *in.vals;
        const int64_t a = v.empty() ? 0 : v[0];
        const int64_t b = v.size() > 1 ? v[1] : a;
        cyc = divCycles(a, b, base == "sdiv");
    } else {
        const Branch br = matchBranch(base);
        if (br.match) {
            if (br.kind == "cbz" || br.kind == "cbnz") {
                cyc = taken ? 3 : 1;
                redirect = taken;
            } else if (br.kind == "tbb" || br.kind == "tbh") {
                cyc = 6;
                redirect = true;
            } else if (br.kind == "bx" || br.kind == "blx") {
                const std::vector<int>& s = *in.src;
                if (s.size() == 1 && s[0] == UC_ARM_REG_LR && br.kind == "bx") {
                    cyc = 2;
                    early = st.multi;
                } else {
                    cyc = 3;
                }
                redirect = true;
            } else if (taken || in.returned || !br.cond) {
                cyc = 2;                    // b, b<cc> taken, bl
                redirect = true;
            }
        } else if (in.writesPc && (taken || in.returned)) {
            cyc = 3;                        // mov pc / add pc
            redirect = true;
        }
    }

    // fetch stall: the third consecutive unaligned 32-bit instruction after
    // a data access waits a cycle
    int run = st.run;
    if (run >= 0) {
        if (in.size == 4 && (in.address & 2)) {
            run += 1;
            if (run == 3) {
                cyc += 1;
                run = st.exposed ? 1 : -1;
            }
        } else {
            run = -1;
        }
    }
    if (mem && run < 0)
        run = 0;
    if (redirect)
        run = -1;

    if (redirect && !early && in.nextPc && (*in.nextPc & 2) && insnSize(*in.nextPc) == 4)
        cyc += 1;                           // 32-bit target across two words

    M4State ns;
    if (!redirect)
        ns.dst = *in.dst;
    ns.mem = mem;
    ns.exposed = exposed;
    ns.flash = flash;
    ns.multi = cyc >= 2 && !redirect;
    ns.in_it = in.inIt;
    ns.run = run;
    st = std::move(ns);
    return cyc;
}

} // namespace emu::cycles
