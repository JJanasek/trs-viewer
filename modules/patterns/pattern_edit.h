#pragma once
// The Pattern editor's rules, without its table: positions shown in raw or
// pipeline samples, what an edited cell does to a pattern, new and repeated
// patterns, and how good an alignment result looks.

#include "pattern_align.h"
#include "processing.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// Raw <-> displayed positions. In pipeline units (`pipe`), a position is the
// index of the resampled signal the patterns are aligned on; `step` is raw
// samples per pipeline sample. Patterns are always stored in raw samples.
struct PatternUnits {
    bool pipe = false;
    std::vector<std::shared_ptr<ITransform>> pipeline;
    int64_t step = 1;
    int64_t num_samples = 0;   // raw samples per trace

    // Pipeline units only when asked for and the pipeline decimates.
    static PatternUnits make(std::vector<std::shared_ptr<ITransform>> pipeline, int64_t num_samples,
                             bool want_pipeline_units);

    int64_t toDisplay(int64_t raw) const;
    int64_t rawStart(int64_t shown) const;   // a shown start position, in raw samples
    int64_t rawEnd(int64_t shown) const;     // a shown end position, in raw samples
    int64_t searchShown(int32_t raw_search) const;
};

// What an edited cell is.
enum class PatternField { Start, End, Length, Search };

// `def` with `field` set to `value` (in u's units): clamped to the trace,
// start and end in order, a length under 4 raw samples refused. False when
// nothing changed.
bool applyPatternEdit(PatternDef& def, PatternField field, int64_t value, const PatternUnits& u);

// A new pattern over [a, b) (either order): named "P<index>", searching ±¼ of
// its length (at least 8 samples, at most half the trace), keeping traces
// that match with r ≥ 0.7. False for a region under 4 samples.
bool newPattern(int64_t a, int64_t b, size_t index, int64_t num_samples, PatternDef& out);

// `copies` copies of `base`, each `period` raw samples after the last, named
// "<base> #2", "#3", …; stops at the end of the trace.
std::vector<PatternDef> repeatPattern(const PatternDef& base, int copies, int64_t period, int64_t num_samples);

// How an aligned pattern did, for its row in the editor.
struct PatternVerdict {
    enum Level { Ok, Warn, Bad } level = Ok;
    std::string text;   // "kept 90 / 100 (90%) · median r 0.84"; "not aligned"
};
PatternVerdict judgePattern(const PatternResult& r);

// The search window measured in samples of the signal alignment runs on
// (pipeline): too few of them can't catch real misalignment.
double searchInAlignedSamples(const PatternDef& def, const std::vector<std::shared_ptr<ITransform>>& pipeline,
                              double* step_out = nullptr);
