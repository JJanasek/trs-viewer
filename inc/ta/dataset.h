#pragma once
// Template attacks (trs-cli ta …): the traces to profile or attack, read the
// way the GUI reads them — the same files and labels, a pipeline from a Chain
// file and alignment shifts from a GUI "Export Shifts" CSV.

#include "processing.h"
#include "trs_file.h"

struct ChainStep;

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ta {

struct DataSpec {
    std::vector<std::string> files;   // trace files, capture folders, .trslist
    std::string chain;                // Chain file: its Add Transform / Clear Pipeline steps
    std::string shifts;               // the GUI's Export Shifts CSV, or a pattern-shift file as FILE#pattern
    std::string require;              // a label: traces where it is 0 are left out (e.g. "ok")
    std::string traces;               // "A:B", "A:", ":B" of the trace numbers (after --shuffle); empty = all
    int64_t     shuffle_seed = -1;    // -1: file order
    std::string split_file;           // .npy of trace numbers to use instead of traces/shuffle
    std::string window;               // raw samples "A:B"; empty = whole trace
    std::vector<int32_t> explicit_traces;   // set by crossfit: exactly these, after the filters
    int32_t     min_traces = 2;       // fewer left after the filters is an error (statistics need 2; an attack 1)
};

// Rows left out while streaming, and why.
struct DropCounts {
    int64_t discarded = 0;   // no usable shift
    int64_t read_failed = 0;
    int64_t edge = 0;        // the shifted window runs past the trace
    int64_t nonfinite = 0;   // NaN or infinity after the pipeline
    int64_t total() const { return discarded + read_failed + edge + nonfinite; }
    std::string describe() const;
};

struct Dataset {
    std::unique_ptr<TrsFile> file;
    std::vector<std::shared_ptr<ITransform>> pipeline;
    std::vector<int32_t> shifts;      // per trace of the file; empty = no shifts
    std::vector<int32_t> traces;      // the trace numbers used, in order
    int64_t first_sample = 0, raw_ns = 0;   // the raw window
    int64_t L = 0;                    // its length after the pipeline
    int32_t dropped_require = 0, dropped_shift = 0;
    std::string shift_source;         // the file (and pattern) the shifts came from
};

// "A:B" with either side optional, against a length: [lo, hi). False if malformed.
bool parseRange(const std::string& s, int64_t n, int64_t& lo, int64_t& hi);

// Files, folders and lists as the GUI opens them (one file, or one combined set).
bool openTraces(const std::vector<std::string>& inputs, TrsFile& f, std::string& err);

// A pipeline from Chain steps: Add Transform and Clear Pipeline only, anything
// else is an error (never run without the whole pipeline). `where` prefixes errors.
bool pipelineFromSteps(const std::vector<ChainStep>& steps, const std::string& where,
                       std::vector<std::shared_ptr<ITransform>>& out, std::string& err);

// The same from a Chain file.
bool pipelineFromChain(const std::string& path, std::vector<std::shared_ptr<ITransform>>& out,
                       std::string& err);

bool openDataset(const DataSpec& spec, Dataset& ds, std::string& err);

// The dataset for these targets: when some have their own window
// ("lam:bits@+A:+B"), it covers all those windows (and the --window, for
// targets without one), and range[i] is target i's part of it, in the
// dataset's samples. Without target windows, every range is the whole window.
bool openDatasetFor(const DataSpec& spec, const std::vector<std::string>& targets, Dataset& ds,
                    std::vector<std::pair<int64_t, int64_t>>& range, std::string& err);

// A fingerprint of per-trace shifts (FNV-1a over the values; "" for none),
// so statistics made with the same alignment can be told apart from others
// whatever file the shifts came from.
std::string shiftsHash(const std::vector<int32_t>& shifts);

// A deterministic shuffle, the same on every platform (splitmix64 + Fisher-Yates).
void shuffleTraces(std::vector<int32_t>& v, uint64_t seed);

// Streams ds.traces[pos[i]] over the window in blocks that fit mem_budget.
// Rows that aren't real data (see RowStatus) or hold non-finite values are
// left out and counted; fn gets each block's rows (ds.L floats each) and the
// positions (into pos) of the rows it got. fn → false or progress → false cancels.
bool streamRows(const Dataset& ds, const std::vector<int64_t>& pos, int64_t mem_budget,
                const std::function<bool(int64_t, int64_t)>& progress,
                const std::function<bool(const float* x, int64_t nb, const int64_t* at)>& fn,
                DropCounts& drops, std::string& err);

}  // namespace ta
