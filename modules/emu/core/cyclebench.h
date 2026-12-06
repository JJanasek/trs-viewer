// The cycle-model conformance bench (scratchpad native/gen_cyclebench_ref.py,
// "ref9"): every bench_core(idx) snippet of the cyclebench SAM4S image, run
// in table order on one warm emulator per variant, recorded as the strict
// gated window [pc, cycles, skipped, mnemonic]. Used by tools/emu_bench.cpp
// and the tests.
#pragma once

#include "boards.h"
#include "elf_image.h"
#include "run_context.h"

#include <cstdint>
#include <string>
#include <vector>

namespace emu {

struct BenchRow {
    uint32_t pc;
    int64_t cycles;
    int skipped;
    std::string mnemonic;
};

struct BenchSnippet {
    std::string name;               // "%03d_<symbol>" or "%03d_0x<addr>"
    std::vector<BenchRow> rows;
};

// The variant names of gen_cyclebench_ref.py, in its order.
const std::vector<std::string>& cyclebenchVariants();

// CW308_SAM4S with the variant's overrides, then _stack_from_elf and
// _free_return_magic for the image.
bool cyclebenchBoard(const ElfImage& img, const std::string& variant, Board& out, std::string& err);

// Run every snippet of one variant. false with err on a failed run.
bool runCyclebench(const ElfImage& img, const std::string& variant, std::vector<BenchSnippet>& out,
                   std::string& err, const RunContext& ctx = {});

// json.dumps({name: [[pc, cycles, skipped, mnemonic], ...], ...}, separators=(",", ":"))
std::string cyclebenchJson(const std::vector<BenchSnippet>& snippets);

// JSON string literal as Python's json.dumps writes it (ensure_ascii).
std::string jsonString(const std::string& s);

} // namespace emu
