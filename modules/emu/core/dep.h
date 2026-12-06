// The generic half of --dep-bits (timeline.py): parse_dep_bits,
// dep_split, dep_rows, merge_dep and iteration_rows.
#pragma once

#include "elf_image.h"
#include "run_context.h"
#include "trace.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace emu {

// parse_dep_bits; false with ValueError's text
bool parseDepBits(const std::string& spec, int64_t first, int64_t last, std::vector<int64_t>& bits,
                  std::string& err);

// dep_split: the first row whose pc differs, the shorter length if one run
// is a prefix of the other, else nullopt
std::optional<size_t> depSplit(const Trace& base, const Trace& flip);

// dep_rows: per base row "", "a", "v" or "c"
std::vector<std::string> depRows(const Trace& base, const Trace& flip, int64_t lo, int64_t hi);

// merge_dep
void mergeDep(std::vector<std::string>& acc, const std::vector<std::string>& tags, int64_t bit);

// iteration_rows: {bit: (lo, hi)}, in iteration order (empty when the
// entries of `function` don't number the iterations). A KeyError Status
// when the ELF lacks the function. notes gets the approximation note.
Status iterationRows(const Trace& tr, const ElfImage& img, const std::string& function, int64_t first,
                     int64_t last, std::vector<std::pair<int64_t, std::pair<int64_t, int64_t>>>& out,
                     std::vector<std::string>& notes);

} // namespace emu
