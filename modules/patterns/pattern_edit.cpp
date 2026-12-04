#include "pattern_edit.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

PatternUnits PatternUnits::make(std::vector<std::shared_ptr<ITransform>> pipeline, int64_t num_samples,
                                bool want_pipeline_units) {
    PatternUnits u;
    u.pipeline    = std::move(pipeline);
    u.num_samples = num_samples;
    u.step = std::max<int64_t>(1, rawStartForProcessedIndex(u.pipeline, 1, num_samples));
    u.pipe = want_pipeline_units && u.step > 1;
    return u;
}

int64_t PatternUnits::toDisplay(int64_t raw) const {
    return pipe ? processedCountForRaw(pipeline, raw) : raw;
}
int64_t PatternUnits::rawStart(int64_t v) const {
    return pipe ? rawStartForProcessedIndex(pipeline, v, num_samples) : v;
}
int64_t PatternUnits::rawEnd(int64_t v) const {
    return pipe ? rawCountForProcessedCount(pipeline, v, num_samples) : v;
}
int64_t PatternUnits::searchShown(int32_t raw_search) const {
    return pipe ? static_cast<int64_t>(std::llround(static_cast<double>(raw_search) / static_cast<double>(step)))
                : raw_search;
}

bool applyPatternEdit(PatternDef& d, PatternField field, int64_t v, const PatternUnits& u) {
    const PatternDef before = d;
    const int64_t ns = u.num_samples;
    switch (field) {
    case PatternField::Start:
        d.raw_start = std::clamp<int64_t>(u.rawStart(v), 0, ns);
        break;
    case PatternField::End:
        d.raw_end = std::clamp<int64_t>(u.rawEnd(v), 0, ns);
        break;
    case PatternField::Length: {
        if (v < 1) return false;
        const int64_t end = u.pipe ? u.rawEnd(u.toDisplay(d.raw_start) + v) : d.raw_start + v;
        if (end - d.raw_start < 4) return false;
        d.raw_end = std::clamp<int64_t>(end, 0, ns);
        break;
    }
    case PatternField::Search:
        d.search_half = static_cast<int32_t>(std::clamp<int64_t>(u.pipe ? v * u.step : v, 1, std::max<int64_t>(1, ns)));
        break;
    }
    if (d.raw_end < d.raw_start) std::swap(d.raw_start, d.raw_end);
    return d.raw_start != before.raw_start || d.raw_end != before.raw_end || d.search_half != before.search_half;
}

bool newPattern(int64_t a, int64_t b, size_t index, int64_t num_samples, PatternDef& out) {
    if (std::abs(b - a) < 4) return false;
    out = PatternDef{};
    out.name      = "P" + std::to_string(index);
    out.raw_start = std::min(a, b);
    out.raw_end   = std::max(a, b);
    // ±¼ of the pattern: wide enough for the jitter a resampled view shows
    // (no fixed cap — at a 2000× resample even 100k raw samples are only 50
    // steps of the signal being aligned).
    out.search_half = static_cast<int32_t>(std::clamp<int64_t>((out.raw_end - out.raw_start) / 4,
                                                               8, std::max<int64_t>(8, num_samples / 2)));
    out.min_corr = 0.7f;   // keep only traces that clearly match the template
    return true;
}

std::vector<PatternDef> repeatPattern(const PatternDef& base, int copies, int64_t period, int64_t num_samples) {
    std::vector<PatternDef> out;
    for (int k = 1; k <= copies; k++) {
        PatternDef d = base;
        d.raw_start = base.raw_start + static_cast<int64_t>(k) * period;
        d.raw_end   = base.raw_end   + static_cast<int64_t>(k) * period;
        if (d.raw_end > num_samples) break;
        d.name = base.name + " #" + std::to_string(k + 1);
        out.push_back(std::move(d));
    }
    return out;
}

PatternVerdict judgePattern(const PatternResult& r) {
    PatternVerdict v;
    if (!r.aligned) { v.text = "not aligned"; return v; }
    const int64_t total = static_cast<int64_t>(r.shifts.size());
    const int64_t kept  = total - r.discarded;
    const int pct = total > 0 ? static_cast<int>(std::lround(100.0 * static_cast<double>(kept) / static_cast<double>(total))) : 0;
    v.text = "kept " + std::to_string(kept) + " / " + std::to_string(total) + " (" + std::to_string(pct) + "%)";
    if (!std::isnan(r.median_score)) {
        char buf[32];
        std::snprintf(buf, sizeof buf, " · median r %.2f", static_cast<double>(r.median_score));
        v.text += buf;
    }
    if (r.at_limit > 0) v.text += " · " + std::to_string(r.at_limit) + " at search limit";
    // Few traces kept usually means the region or template is off: redraw it
    // and align it again.
    if (pct < 25)                                   v.level = PatternVerdict::Bad;
    else if (pct < 50 || r.at_limit > total / 10)   v.level = PatternVerdict::Warn;
    return v;
}

double searchInAlignedSamples(const PatternDef& def, const std::vector<std::shared_ptr<ITransform>>& pipeline,
                              double* step_out) {
    const int64_t L = std::max<int64_t>(1, def.raw_end - def.raw_start);
    const int64_t pl_len = processedCountForRaw(pipeline, L);
    const double step = pl_len > 0 ? static_cast<double>(L) / static_cast<double>(pl_len) : 1.0;
    if (step_out) *step_out = step;
    return def.search_half / step;
}
