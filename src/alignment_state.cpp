// The alignment a trace tab stores, as data: reading one tile out of it, the
// window every kept trace fills, and running an Align step (alignment_state.h).

#include "alignment_state.h"

#include "chain.h"
#include "trace_window.h"

#include <algorithm>

ResolvedAlignment sliceAlignmentTile(const std::vector<int32_t>& shifts,
                                      int32_t tile_size, int64_t n_samples_total,
                                      int32_t tile_idx,
                                      int64_t fallback_first_sample,
                                      int64_t fallback_n_samples)
{
    ResolvedAlignment out;
    if (tile_size <= 0 || n_samples_total <= 0) {
        // Untiled: shifts is already the plain per-trace array — pass it
        // through unchanged, window comes from the caller's own fallback
        // (a dataset's align_first_sample/align_n_samples, typically).
        out.shifts       = shifts;
        out.first_sample = fallback_first_sample;
        out.n_samples    = fallback_n_samples;
        return out;
    }

    int32_t n_tiles = static_cast<int32_t>(n_samples_total / tile_size);
    if (n_tiles <= 0 || shifts.empty() || shifts.size() % static_cast<size_t>(n_tiles) != 0) {
        // Malformed/stale tiled data — degrade to "no shifts" rather than
        // misindex; every consumer already treats an empty shifts vector as
        // "no alignment", the same safe fallback used everywhere else.
        out.first_sample = fallback_first_sample;
        out.n_samples    = fallback_n_samples;
        return out;
    }

    tile_idx = std::clamp(tile_idx, 0, n_tiles - 1);
    int32_t num_traces = static_cast<int32_t>(shifts.size() / static_cast<size_t>(n_tiles));
    out.shifts.resize(static_cast<size_t>(num_traces));
    for (int32_t lt = 0; lt < num_traces; lt++)
        out.shifts[static_cast<size_t>(lt)] =
            shifts[static_cast<size_t>(lt) * static_cast<size_t>(n_tiles) + static_cast<size_t>(tile_idx)];
    out.first_sample = static_cast<int64_t>(tile_idx) * tile_size;
    out.n_samples    = tile_size;
    return out;
}

bool cropRangeForShifts(const std::vector<int32_t>& shifts, int32_t shifts_first_trace,
                        int32_t first_trace, int32_t count, int64_t num_samples,
                        int64_t& out_start, int64_t& out_len, std::string& err)
{
    int64_t crop_start = 0, crop_end = num_samples, kept = 0;
    for (int32_t t = first_trace; t < first_trace + count; t++) {
        const auto sh = shiftOf(shifts, shifts_first_trace, t);
        if (!sh || shifts.empty()) continue;
        crop_start = std::max<int64_t>(crop_start, -*sh);
        crop_end   = std::min<int64_t>(crop_end, num_samples - *sh);
        kept++;
    }
    if (kept == 0) { err = "No aligned traces in the selected range."; return false; }
    if (crop_end <= crop_start) {
        err = "No common valid range to crop to — the shifts span more than the trace length.";
        return false;
    }
    out_start = crop_start;
    out_len   = crop_end - crop_start;
    return true;
}

// One untiled alignment, by peak or by cross-correlation.
static bool alignOnce(TrsFile* file, const Pipeline& pipeline, int32_t first_trace, int32_t num_traces,
                      int32_t ref_offset, int32_t ref_count, int64_t ref_first, int64_t ref_len,
                      int32_t search_half, bool peak, bool peak_use_abs, float min_corr,
                      AlignResult& out, AlignProgress progress, std::string& err)
{
    if (peak)
        return alignByPeak(file, pipeline, first_trace, num_traces, ref_offset, ref_count, ref_first,
                           ref_len, search_half, peak_use_abs, out, progress, err);
    return alignByXCorr(file, pipeline, first_trace, num_traces, ref_offset, ref_count, ref_first,
                        ref_len, search_half, min_corr, out, progress, err);
}

bool runTiledAlignment(
    TrsFile* file, const std::vector<std::shared_ptr<ITransform>>& pipeline,
    int32_t first_trace, int32_t num_traces, int32_t ref_trace_offset,
    int32_t ref_trace_count,
    int64_t ref_first_sample, int64_t ref_num_samples, int32_t search_half,
    int32_t tile_size, bool is_peak, bool peak_use_abs, float min_correlation,
    AlignResult& out, AlignProgress progress, std::string& error)
{
    const TrsHeader& h = file->header();
    if (tile_size <= 0 || h.num_samples % tile_size != 0) {
        error = "Tile size must evenly divide the trace's raw sample count ("
              + std::to_string(h.num_samples) + " samples).";
        return false;
    }
    const int32_t n_tiles = static_cast<int32_t>(h.num_samples / tile_size);

    // Assembled into a local first, only moved into `out` on full success —
    // so a cancelled/failed run leaves the caller's `out` untouched rather
    // than partially filled.
    AlignResult assembled;
    assembled.shifts.assign(
        static_cast<size_t>(num_traces) * static_cast<size_t>(n_tiles), kAlignDiscardShift);
    assembled.scores.assign(
        static_cast<size_t>(num_traces) * static_cast<size_t>(n_tiles), 0.0f);

    for (int32_t tile_idx = 0; tile_idx < n_tiles; tile_idx++) {
        AlignResult tile_result;
        int64_t tile_ref_first = static_cast<int64_t>(tile_idx) * tile_size + ref_first_sample;

        // Combined tiles*traces progress spanning the whole run.
        auto tile_progress = [&](int done, int total) -> bool {
            (void)total;
            return progress ? progress(tile_idx * num_traces + done, n_tiles * num_traces) : true;
        };

        if (!alignOnce(file, pipeline, first_trace, num_traces, ref_trace_offset, ref_trace_count,
                       tile_ref_first, ref_num_samples, search_half, is_peak, peak_use_abs,
                       min_correlation, tile_result, tile_progress, error))
            return false;   // error/"Cancelled." already set by alignByPeak/alignByXCorr

        for (int32_t lt = 0; lt < num_traces; lt++) {
            assembled.shifts[static_cast<size_t>(lt) * static_cast<size_t>(n_tiles)
                              + static_cast<size_t>(tile_idx)] =
                tile_result.shifts[static_cast<size_t>(lt)];
            if (!tile_result.scores.empty())
                assembled.scores[static_cast<size_t>(lt) * static_cast<size_t>(n_tiles)
                                  + static_cast<size_t>(tile_idx)] =
                    tile_result.scores[static_cast<size_t>(lt)];
        }
    }

    out = std::move(assembled);
    return true;
}

bool runAlignStep(TrsFile* file, const Pipeline& pipeline, const ChainStep& s,
                  AlignResult& out, AlignProgress progress, std::string& err)
{
    const TrsHeader& h = file->header();
    const int32_t num_tr = std::min(s.trace_count, h.num_traces - s.first_trace);
    if (s.first_trace < 0 || num_tr <= 0) { err = "No traces in the step's trace range."; return false; }
    if (s.ref_offset < 0 || s.ref_offset >= num_tr) {
        err = "Reference trace is outside the step's trace range [" + std::to_string(s.first_trace) + ", "
            + std::to_string(s.first_trace + num_tr) + ").";
        return false;
    }
    // The step keeps its window in processed samples: raw ones for the current pipeline.
    const int64_t ref_first = rawStartForProcessedIndex(pipeline, s.ref_first, h.num_samples);
    const int64_t ref_end = rawCountForProcessedCount(pipeline, s.ref_first + s.ref_len, h.num_samples);
    const int64_t ref_len = std::max<int64_t>(1, ref_end - ref_first);
    const int32_t shalf = static_cast<int32_t>(std::max<int64_t>(1,
        rawStartForProcessedIndex(pipeline, s.search_half, h.num_samples)));
    const bool peak = s.align_method == 0;
    const float min_corr = s.discard_enabled ? static_cast<float>(s.min_corr) : -2.0f;
    bool ok;
    if (s.align_tile_size > 0)
        ok = runTiledAlignment(file, pipeline, s.first_trace, num_tr, s.ref_offset, s.ref_count, ref_first,
                               ref_len, shalf, s.align_tile_size, peak, s.peak_use_abs, min_corr, out,
                               progress, err);
    else
        ok = alignOnce(file, pipeline, s.first_trace, num_tr, s.ref_offset, s.ref_count, ref_first, ref_len,
                       shalf, peak, s.peak_use_abs, min_corr, out, progress, err);
    if (!ok && err.empty()) err = "Cancelled.";
    return ok;
}
