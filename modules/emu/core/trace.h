// Compact in-memory row store of one recorded call (sca-sim-trace's
// ExecTrace). About 150 bytes per row with its side tables; the register
// read table is not kept (nothing downstream reads it).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace emu {

struct TraceRow {
    uint32_t pc = 0;
    int32_t cycles = 0;
    uint32_t addr = 0;             // last bus beat (0 if none)
    uint16_t mnem = 0;             // index into Trace::mnemonics
    int16_t wb_reg = -1, wb_reg2 = -1;
    uint8_t access = 0;            // 0 none, 1 read, 2 write (last beat)
    uint8_t flags = 0;             // NZCV after the instruction
    uint8_t skipped = 0;           // instructions an IT block skipped after it
    uint8_t trigger = 0;
    uint64_t opcode = 0;
    int64_t op1 = 0, op2 = 0, op3 = 0, res = 0, res2 = 0, wb_prev = 0, wb_prev2 = 0;
    int64_t mul_a = 0, mul_b = 0, mul_res = 0;
    int64_t data = 0;              // last bus beat's data
};

struct TraceBeat {
    uint32_t row = 0;
    uint8_t access = 0;            // 1 read, 2 write
    uint32_t addr = 0;
    int64_t data = 0;
};

struct TraceRegWrite {
    uint32_t row = 0;
    int16_t reg = 0;               // Unicorn id
    int64_t prev = 0, val = 0;
};

class Trace {
public:
    std::vector<TraceRow> rows;
    std::vector<TraceBeat> beats;      // every bus beat, in core order
    std::vector<TraceRegWrite> rw;     // every register write, capstone order
    std::vector<std::string> mnemonics;

    size_t size() const { return rows.size(); }
    bool empty() const { return rows.empty(); }
    const std::string& mnemonic(size_t i) const { return mnemonics[rows[i].mnem]; }
    int64_t totalCycles() const
    {
        int64_t s = 0;
        for (const TraceRow& r : rows)
            s += r.cycles;
        return s;
    }
    uint16_t intern(const std::string& m)
    {
        auto it = index_.find(m);
        if (it != index_.end())
            return it->second;
        const auto id = static_cast<uint16_t>(mnemonics.size());
        mnemonics.push_back(m);
        index_.emplace(m, id);
        return id;
    }
    void clear()
    {
        rows.clear();
        beats.clear();
        rw.clear();
        mnemonics.clear();
        index_.clear();
    }
    bool anyTrigger() const
    {
        for (const TraceRow& r : rows)
            if (r.trigger)
                return true;
        return false;
    }
    // ExecTrace.window(): rows [first trigger row, last trigger row], the
    // tables cut to them and renumbered. Unchanged if no row is flagged.
    void window();

    // Budget per row: the row itself, with headroom for the regrowth of
    // rows (old + new buffer at once, the grow step is 1/4; only without a
    // row limit: with one, Emulator::call reserves rows once), plus typical
    // beats/rw side-table entries (24 B each).
    static constexpr size_t kBytesPerRow = sizeof(TraceRow) * 9 / 4 + 3 * 24;

private:
    std::unordered_map<std::string, uint16_t> index_;
};

} // namespace emu
