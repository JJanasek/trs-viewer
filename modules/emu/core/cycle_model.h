// Cycle models of sca-sim-trace's CortexMEmulator (emulator.py 279-361,
// 1002-1146): the cortex-m3 / cortex-m4 mnemonic tables with the
// ldr-after-ldr rule, taken branches, the pipeline refill, flash contention,
// the cbz/cbnz penalty, the flash fetch line, and IT-skip accounting.
// cortex-m4-measured has its own rule set (_m4_measured_cycles, 1148-1289).
#pragma once

#include "boards.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace emu::cycles {

constexpr int kRefill = 2;      // emulator._REFILL

// mnemonic.split(".")[0]
std::string_view baseOf(std::string_view mnemonic);

// _BRANCH_RE on the base mnemonic:
// ^(b|bl|bx|blx|cbz|cbnz|tbb|tbh)(<cond>)?(\.w|\.n)?$
struct Branch {
    bool match = false;
    std::string_view kind;      // b bl bx blx cbz cbnz tbb tbh
    bool cond = false;          // a condition suffix was present
};
Branch matchBranch(std::string_view base);

// "it" plus up to three t/e: one of the 40 names of _IT_MNEMONICS
bool isIt(std::string_view base);

// _cycles(): ldm/pop/stm/push 1+max(n,1); cortex-m4 ldr after ldr 1 (ldrd
// 2); else the model's table (unknown models use the m3 table), default 1.
int tableCycles(std::string_view mnemonic, int nList, const std::string& model,
                const std::optional<std::string>& prevMnemonic);

// The non-measured model's per-row cost before contention/penalty/fetch/skip:
// tableCycles, 3 for a taken branch, then refill_on_pc_write.
int tableRowCycles(const Board& tc, std::string_view mnemonic, int nList,
                   const std::optional<std::string>& prevMnemonic, bool taken, bool returned,
                   bool writesPc);

// flash_contention (+1 for a load whose last beat reads flash) and
// branch_compare_penalty (+1 for cbz/cbnz, taken or not)
int contentionAndPenalty(const Board& tc, std::string_view base, int lastAccess, uint32_t lastAddr);

// Fetch line: +1 per line of [address, address+max(size,1)) that differs
// from the line before, for code inside flash_range. fetchLine is the
// emulator's _fetch_line (nullopt = unknown).
int fetchLineCycles(const Board& tc, uint32_t address, uint32_t size, std::optional<int64_t>& fetchLine);

// div_cycles (cortex-m4-measured udiv/sdiv)
int divCycles(int64_t a, int64_t b, bool isSigned);

// What the measured model carries from one recorded row to the next
// (CortexMEmulator._m4): registers it wrote, whether it was a memory access,
// a load whose data phase is still exposed, on which bus, whether it took
// >= 2 cycles, whether it was inside an IT block, the fetch-stall count.
struct M4State {
    std::vector<int> dst;           // a set: order does not matter
    bool mem = false, exposed = false, flash = false, multi = false, in_it = false;
    int run = -1;
};

// One instruction's inputs to the measured model.
struct M4Insn {
    std::string_view mnemonic;
    const std::vector<int>* src = nullptr;
    const std::vector<int>* dst = nullptr;
    const std::vector<int>* addrRegs = nullptr;
    int nList = 0;
    bool writesPc = false;
    uint32_t address = 0, size = 0;
    std::optional<uint32_t> nextPc;
    bool returned = false;
    const std::vector<int64_t>* vals = nullptr;
    bool inIt = false;
    std::optional<uint32_t> firstBeatAddr;   // the row's first bus beat
};

// _m4_measured_cycles, literally. prevRowCycles is the previous recorded row's
// cycles of this call (nullptr when there is none): a single load/store that
// pipelines with the load before it takes the saved cycle off that row.
// insnSize(pc) reads the instruction width from memory. Updates st.
int measuredCycles(const Board& tc, const M4Insn& in, M4State& st, int32_t* prevRowCycles,
                   const std::function<uint32_t(uint32_t)>& insnSize);

} // namespace emu::cycles
