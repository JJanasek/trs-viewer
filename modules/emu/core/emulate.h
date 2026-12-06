// sca-sim-trace's api.emulate (api.py 137-257) for the timeline: a fresh
// emulator on the resolved board, the arguments allocated in order, the
// setup hook, then the recorded call (gated, or whole and cut to the trigger
// window), with Python's error texts.
#pragma once

#include "boards.h"
#include "elf_image.h"
#include "emulator.h"
#include "run_context.h"
#include "trace.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace emu {

// One call argument: an int (passed masked to 32 bits; the meta keeps the
// value as given) or a buffer (alloc'd, its pointer passed).
struct EmuArg {
    bool isBytes = false;
    __int128 value = 0;
    std::vector<uint8_t> bytes;

    static EmuArg integer(__int128 v) { return {false, v, {}}; }
    static EmuArg buffer(std::vector<uint8_t> b) { return {true, 0, std::move(b)}; }
};

// The entry: a symbol name, or an address ("0x..." on the command line).
struct EmuEntry {
    std::string name;
    std::optional<uint32_t> address;

    // repr(entry) as Python writes it in "... never raised the trigger"
    std::string repr() const;
};

struct EmulateOptions {
    std::string window = "auto";         // auto | trigger | call
    bool gate = false;                   // record only while the trigger is high
    uint64_t maxRecord = 1'000'000;      // 0 = no limit
    uint64_t maxInstructions = kMaxInstructionsRecorded;
    std::vector<EmuArg> args;
    // setup(emu, fw) after the arguments are allocated, before the call
    std::function<Status(Emulator&)> setup;
};

struct EmulateResult {
    std::unique_ptr<Emulator> emu;       // warm state, for reads after the call
    Board target;                        // the adjusted board (meta "target")
    Trace trace;                         // the recorded (windowed) rows
    bool triggered = false;              // was the record cut to the trigger?
    std::vector<uint32_t> argPointers;   // alloc'd address per argument (0 for ints)

    // Emulation.summary()
    std::string summary() const;
};

// api.emulate with a board already resolved (resolveBoard).
Status emulate(const ElfImage& img, const Board& board, const EmuEntry& entry,
               const EmulateOptions& opt, const RunContext& ctx, EmulateResult& out);

// parse_sets: the --set specs as writes. SystemExit text for a malformed spec
// (pyType "SystemExit"), int()'s ValueError for a bad number.
struct SetWrite {
    std::string name;                    // stripped; "0x..." is an address
    std::vector<uint8_t> data;
};
Status parseSets(const std::vector<std::string>& specs, std::vector<SetWrite>& out);
// the setup half of parse_sets: resolve and write each
Status applySets(Emulator& emu, const std::vector<SetWrite>& writes);

// KeyError text of Firmware.resolve for a missing symbol (already repr'd,
// as str(KeyError) shows it)
std::string missingSymbolText(const ElfImage& img, const std::string& name);

} // namespace emu
