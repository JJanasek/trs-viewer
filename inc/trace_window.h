#pragma once
// Reading one trace's window the way every analysis, export and preview does:
// moved by the trace's alignment shift, zero where the shifted window runs
// past the samples it may use, then put through the pipeline in place.
//
//   shiftOf            the shift of a trace, or none when the alignment
//                      discards it or doesn't cover it;
//   keptTraces         the traces of a range the alignment keeps;
//   readShiftedWindow  raw samples of a window, zero-padded;
//   applyPipeline      a pipeline over a buffer, in place;
//   loadProcessedTrace all of it for one trace.
//
// Alignment convention: shifts[i] belongs to file trace shifts_first_trace + i.
// Empty shifts means no alignment: every trace is kept with shift 0. A trace
// outside [shifts_first_trace, shifts_first_trace + shifts.size()) or whose
// shift is kAlignDiscardShift is left out everywhere.

#include "processing.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

class TrsFile;

using Pipeline = std::vector<std::shared_ptr<ITransform>>;

// An alignment as the reads take it: shifts[i] for file trace
// shifts_first_trace + i (empty: none), and the samples a shifted read may
// use, [read_lo, read_hi) (read_hi <= read_lo: the whole trace; one tile's own
// window when the alignment is tiled, so a shift can't pull in the next tile).
struct ShiftedReads {
    std::vector<int32_t> shifts;
    int32_t shifts_first_trace = 0;
    int64_t read_lo = 0, read_hi = 0;
};

// The shift of file trace `trace`; nullopt when it is not used.
std::optional<int32_t> shiftOf(const std::vector<int32_t>& shifts, int32_t shifts_first_trace,
                               int32_t trace);

// The shifts of file traces [first, first + count), one each, from an
// alignment of traces from shifts_first_trace on; a trace it doesn't cover
// gets kAlignDiscardShift (counted in *outside). Empty shifts stay empty.
std::vector<int32_t> shiftsForRange(const std::vector<int32_t>& shifts, int32_t shifts_first_trace,
                                    int32_t first, int32_t count, int32_t* outside = nullptr);

// The file traces of [first_trace, first_trace + count) that shiftOf() keeps.
std::vector<int32_t> keptTraces(const std::vector<int32_t>& shifts, int32_t shifts_first_trace,
                                int32_t first_trace, int32_t count);

// Raw samples [start, start + len) of `trace` into out[0, len), zero outside
// [read_lo, read_hi) and outside the trace itself (mean_pad: the mean of the
// samples read instead, for a preview without steps at its edges).
// read_hi <= read_lo means the whole trace. start may be negative. False when
// the read fails.
bool readShiftedWindow(TrsFile* file, int32_t trace, int64_t start, int64_t len,
                       int64_t read_lo, int64_t read_hi, float* out, bool mean_pad = false);

// Resets every stage and runs them over buf[0, n) in place: the output
// length. buf must hold peakCountForRaw(pipeline, n) floats.
int64_t applyPipeline(const Pipeline& pipeline, float* buf, int64_t n);

// Raw samples [first_sample, first_sample + raw_ns) of trace src_idx, moved
// by its shift, zero outside [read_lo, read_hi), through `pipeline` in buf
// (grown to the pipeline's peak if needed). n_out: the processed length.
// `pipeline` must belong to the calling thread (transforms keep state).
enum class TraceLoad { Ok, Skipped /* read failed */, Discarded /* not kept by the alignment */ };
TraceLoad loadProcessedTrace(TrsFile* file, const Pipeline& pipeline,
                             int32_t src_idx, int64_t first_sample, int64_t raw_ns,
                             const std::vector<int32_t>& shifts, int32_t shifts_first_trace,
                             int64_t read_lo, int64_t read_hi,
                             std::vector<float>& buf, int64_t& n_out);
// The same into buf, which holds peakCountForRaw(pipeline, raw_ns) floats.
TraceLoad loadProcessedTrace(TrsFile* file, const Pipeline& pipeline,
                             int32_t src_idx, int64_t first_sample, int64_t raw_ns,
                             const std::vector<int32_t>& shifts, int32_t shifts_first_trace,
                             int64_t read_lo, int64_t read_hi, float* buf, int64_t& n_out);

// ---------------------------------------------------------------------------
// Reading many traces: in parallel, used in order.
//
// The traces 0..n-1 are read in batches: load(thread, k, row) fills row
// (row_len floats) for trace k on one of `threads` workers and returns a
// status of the caller's choosing; then use(k, status, row) gets them on the
// calling thread, in order k = 0, 1, ... So an accumulation in use() needs
// no locking and gives the same result as a loop on one thread. progress
// (done, n) is asked before each batch; false (from it or from use) stops,
// and the function returns false. threads <= 1 reads on the calling thread.
//
// A load that runs a pipeline needs a copy per thread: pipelinePerThread().
// ---------------------------------------------------------------------------
bool readInParallel(int32_t n, int64_t row_len, int threads,
                    const std::function<int64_t(int thread, int32_t k, float* row)>& load,
                    const std::function<bool(int32_t k, int64_t status, const float* row)>& use,
                    const std::function<bool(int32_t done, int32_t total)>& progress = {});

// `threads` copies of `pipeline`, one for each worker of readInParallel().
std::vector<Pipeline> pipelinePerThread(const Pipeline& pipeline, int threads);

// ---------------------------------------------------------------------------
// Sample blocks: a window too long for every trace's samples to fit in memory
// at once is processed a block of samples at a time (CPA, bit scan, dCor).
//
// A window of raw_len raw samples gives L processed ones (processedCountForRaw).
// Its block of processed samples [p0, p0 + len) is read from the raw part
// blockSpan() gives: from `margin` processed samples early, so a filter has
// settled by the block's first sample (none without a pipeline).
// ---------------------------------------------------------------------------
struct BlockSpan {
    int64_t raw_start = 0;   // raw samples from the window's start
    int64_t raw_len = 0;
    int64_t margin = 0;      // processed samples before the block's first
};
BlockSpan blockSpan(const Pipeline& pipeline, int64_t raw_len, int64_t L, int64_t p0, int64_t len);

// The number of blocks of `block` processed samples over L; false (err set)
// when it takes more than one but a stage needs whole traces.
bool planSampleBlocks(const Pipeline& pipeline, int64_t n_traces, int64_t L, int64_t block,
                      int64_t& n_blocks, std::string& err);

// The block's rows, len floats each, into out: row k from file trace
// traces[k], its raw window starting at first_sample moved by its shift (as
// loadProcessedTrace takes them), zeros where the trace doesn't load or runs
// short. loads (optional) gets each row's TraceLoad, and short_rows (optional)
// whether a loaded row ran out before the block's end. Read in parallel
// batches; progress(k rows done) after each, false from it cancels.
bool loadBlockRows(TrsFile* file, const Pipeline& pipeline, const std::vector<int32_t>& traces,
                   int64_t first_sample, const BlockSpan& span, int64_t len,
                   const ShiftedReads& reads, float* out,
                   const std::function<bool(int64_t)>& progress,
                   std::vector<TraceLoad>* loads = nullptr, std::vector<uint8_t>* short_rows = nullptr);
