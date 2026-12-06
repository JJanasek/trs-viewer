// timeline.line_table: pc -> (file, line) from the ELF's DWARF line
// programs (pyelftools' reading, v2-5), else from its .stab section
// (hand-written assembly built with -g), merged "DWARF, else stabs".
#pragma once

#include "elf_image.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace emu {

struct LineTable {
    std::vector<uint64_t> addrs;                         // sorted
    std::vector<std::pair<std::string, int64_t>> lines;  // ("", 0) where none

    bool empty() const { return addrs.empty(); }
    // _at(): the entry of the last address <= pc, or nullptr
    const std::pair<std::string, int64_t>* at(uint64_t pc) const;
};

// _dwarf_lines: every row of every CU's line program (an end_sequence as
// (addr, "", 0)), stably sorted by (address, end-before-start).
LineTable dwarfLines(const ElfImage& img);
// _stab_lines: elfPath locates relative file names (against its resolved
// folder, kept only when the file exists there).
LineTable stabLines(const ElfImage& img, const std::string& elfPath);
// line_table(elf_path, stabs=True)
LineTable lineTable(const ElfImage& img, const std::string& elfPath, bool stabs = true);

} // namespace emu
