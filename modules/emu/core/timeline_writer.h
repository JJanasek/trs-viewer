// The timeline file sca-sim-trace's write_timeline writes, byte for byte:
// "# scasim-timeline 1", "# <meta JSON>", then the CSV rows (index, cycle,
// cycles, pc, mnemonic, operands, function, call, file, line [, inline]
// [, dep]); plus the values sidecar (write_values) and --list-functions.
#pragma once

#include "elf_image.h"
#include "emulate.h"
#include "json_py.h"
#include "run_context.h"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace emu {

// meta.scasim.timeline_sha of native timelines: "native-<N>", or
// $TRS_EMU_TIMELINE_SHA when set (tests pin Python's to compare keys).
// Native metas also carry scasim.emulator = "native" (Python's have none).
std::string nativeTimelineSha();

// list_functions as json.dump writes it (", "/": "), without the newline
std::string listFunctionsJson(const ElfImage& img);

// values_path: x.timeline.csv -> x.timeline.values.npz beside it
std::string valuesPath(const std::string& csvPath);

// run_key(meta)
std::string runKey(const json::Value& meta);

// iteration_heads: [{bit,row,cycle}] or empty
json::Value iterationHeads(const std::vector<uint32_t>& pcs, const std::vector<int64_t>& starts,
                           const std::vector<std::string>& functions, const std::vector<int64_t>& entries,
                           int64_t first, int64_t last);

struct WriteRequest {
    std::string out;                 // CSV path; empty = stdout
    std::string elfPath;             // as given (resolved for the meta)
    std::string entry;               // the meta's entry text
    json::Value extra = json::Value::object();   // merged after the fixed keys
    std::vector<std::string> marks;
    const std::vector<std::string>* dep = nullptr;  // the dep column, one per row
    // the inline column (--inline): pc -> name; null = no column
    std::function<std::string(uint32_t)> inlineOf;
    bool values = false;             // write the sidecar beside out
    FILE* stdoutFile = nullptr;      // where the CSV goes without out (null: stdout)
};

// write_timeline. The sidecar (if asked) goes first, then the CSV, each
// through a temporary file renamed into place. metaOut gets the meta.
Status writeTimeline(const EmulateResult& run, const ElfImage& img, const WriteRequest& req,
                     const RunContext& ctx, json::Value* metaOut = nullptr);

} // namespace emu
