// timeline.inline_table: pc -> the function gcc inlined the instruction
// from, out of the DWARF DW_TAG_inlined_subroutine entries (pyelftools'
// reading: names through DW_AT_abstract_origin / DW_AT_specification, low/high
// pc or DW_AT_ranges taken as an offset into .debug_ranges / .debug_rnglists),
// resolved to the innermost span: the deepest nesting, then the shortest.
#pragma once

#include "elf_image.h"

#include <cstdint>
#include <string>
#include <vector>

namespace emu {

struct InlineSpan {
    uint64_t lo = 0, hi = 0;     // Thumb bit cleared
    int depth = 0;
    std::string name;
};

struct InlineTable {
    std::vector<uint64_t> addrs;     // sorted cuts
    std::vector<std::string> names;  // "" where no inlined function runs

    bool empty() const { return addrs.empty(); }
    // _at(): the name at the last cut <= pc, "" before the first
    const std::string& at(uint64_t pc) const;
};

// The raw spans, in DIE order (for tests).
std::vector<InlineSpan> inlineSpans(const ElfImage& img);
// inline_table(): the cuts of the spans and the name in force from each.
InlineTable resolveInline(std::vector<InlineSpan> spans);
InlineTable inlineTable(const ElfImage& img);

} // namespace emu
