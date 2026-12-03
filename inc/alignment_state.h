#pragma once

// A tab's stored trace alignment, and reading one tile's shifts out of it.
// Shared by the main window (the Dataset) and by analyses (workspace.h).

#include "align.h"
#include "processing.h"
#include "trace_window.h"
#include "trs_file.h"
#include <cstdint>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Tile-aware alignment resolution — see Dataset::align_tile_size above.
// ---------------------------------------------------------------------------

// Result of slicing one tile's plain per-trace shifts + sample window out of
// a (possibly tile-flattened) shifts array — see sliceAlignmentTile()/
// TraceAlignment::tile().
struct ResolvedAlignment {
    std::vector<int32_t> shifts;      // plain shifts[local_trace], untiled shape
    int64_t first_sample = 0;         // this tile's (or the whole array's) own window start
    int64_t n_samples    = 0;         // ...and length
};

// Extracts tile_idx's plain per-trace shifts + sample window out of `shifts`.
// Untiled (tile_size <= 0): `shifts` is returned unchanged, with
// first_sample/n_samples taken from fallback_first_sample/fallback_n_samples
// (a dataset's own align_first_sample/align_n_samples, typically). Tiled:
// `shifts` is the flattened shifts[local_trace*n_tiles+tile_idx] array (size
// == num_traces*n_tiles, n_tiles == n_samples_total/tile_size); returns
// tile_idx's own per-trace slice, with first_sample/n_samples set to that
// tile's own [tile_idx*tile_size, +tile_size) window. Malformed/stale tiled
// data (n_tiles<=0, or shifts.size() not divisible by n_tiles) degrades to
// an empty shifts vector — the same "no alignment" fallback every consumer
// already handles — rather than misindexing.
ResolvedAlignment sliceAlignmentTile(const std::vector<int32_t>& shifts,
                                      int32_t tile_size, int64_t n_samples_total,
                                      int32_t tile_idx,
                                      int64_t fallback_first_sample,
                                      int64_t fallback_n_samples);

// The alignment stored on a trace tab (Process › Align Traces, drag-align or
// loaded shifts): per-trace shifts for traces from first_trace on, and the
// sample window they were found on.
struct TraceAlignment {
    std::vector<int32_t> shifts;       // empty: none
    int32_t first_trace  = 0;          // shifts[i] is for trace first_trace + i
    int64_t first_sample = 0;
    int64_t n_samples    = 0;          // 0: no alignment
    // 0: one shift per trace. >0: each trace is split into tiles of this many
    // samples, aligned on their own; shifts is [trace * n_tiles + tile].
    int32_t tile_size    = 0;
    int32_t baked_tile   = 0;          // the tile the tab's view shows

    bool present() const { return n_samples > 0; }
    bool tiled() const { return present() && tile_size > 0; }

    // One tile's per-trace shifts and its sample window; tile_idx is ignored
    // when the alignment is not tiled. num_samples: the file's samples per trace.
    ResolvedAlignment tile(int32_t tile_idx, int64_t num_samples) const {
        return sliceAlignmentTile(shifts, tile_size, num_samples, tile_idx, first_sample, n_samples);
    }

    // What an analysis reads with this alignment applied (use) or not: one
    // tile's shifts, and when tiled, reads kept inside that tile.
    ShiftedReads reads(bool use, int32_t tile_idx, int64_t num_samples) const {
        ShiftedReads r;
        if (!use || !present()) return r;
        const ResolvedAlignment res = tile(tile_idx, num_samples);
        r.shifts = res.shifts;
        r.shifts_first_trace = first_trace;
        if (tiled()) { r.read_lo = res.first_sample; r.read_hi = res.first_sample + res.n_samples; }
        return r;
    }
};

// Loops tile_idx over [0, n_samples_total/tile_size), calling alignByPeak/
// alignByXCorr once per tile — unmodified, serially (alignByXCorr already
// parallelises internally via OpenMP; nesting a parallel loop around this
// would oversubscribe) — with ref_first_sample offset by tile_idx*tile_size,
// assembling the per-tile results into one flattened
// out.shifts[local_trace*n_tiles+tile_idx] array (out.scores likewise, for
// XCorr). Requires file->header().num_samples % tile_size == 0 (clear error
// otherwise). progress is called with combined
// (tile_idx*num_traces+done, n_tiles*num_traces) so it spans the whole run;
// returns false (with error set) and leaves `out` untouched — not partially
// filled — on cancellation or a per-tile failure.
bool runTiledAlignment(
    TrsFile* file, const std::vector<std::shared_ptr<ITransform>>& pipeline,
    int32_t first_trace, int32_t num_traces, int32_t ref_trace_offset,
    int32_t ref_trace_count,
    int64_t ref_first_sample, int64_t ref_num_samples, int32_t search_half,
    int32_t tile_size, bool is_peak, bool peak_use_abs, float min_correlation,
    AlignResult& out, AlignProgress progress, std::string& error);

// The output window [out_start, out_start + out_len) that every trace of
// [first_trace, first_trace + count) the alignment keeps fills with real
// samples when read at its shift: an aligned export or preview without
// zero-padded edges. False with err when no trace is kept or no common
// window remains.
bool cropRangeForShifts(const std::vector<int32_t>& shifts, int32_t shifts_first_trace,
                        int32_t first_trace, int32_t count, int64_t num_samples,
                        int64_t& out_start, int64_t& out_len, std::string& err);

// Runs an Align step (the Align Traces dialog's settings, or a Chain step):
// its reference window converted from processed to raw samples for
// `pipeline`, then by peak or cross-correlation, tiled when the step says so.
// False with err set on failure ("Cancelled." when cancelled).
struct ChainStep;
bool runAlignStep(TrsFile* file, const Pipeline& pipeline, const ChainStep& step,
                  AlignResult& out, AlignProgress progress, std::string& err);
