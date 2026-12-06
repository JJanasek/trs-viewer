#pragma once
// Points of interest for the GUI: per-variable class statistics (the same
// ta::ClassStats as `trs-cli ta poi`), from the active tab's traces or a CLI
// stats.npz, scored with any method without another pass over the traces; or
// the fixed score curves of a CLI poi.npz. See modules/poi/poi_gui.cpp.

#include "processing.h"
#include "ta/class_stats.h"
#include "ta/poi.h"

#include <QJsonObject>
#include <QString>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

struct PoiResult {
    std::vector<ta::Variable> vars;              // name, classes, class values
    std::vector<std::pair<int64_t, int64_t>> range;   // per variable: where points may be, in samples
    ta::ClassStats stats;
    bool have_stats = false;
    std::map<std::string, std::vector<float>> fixed;   // poi.npz: method → V × L scores
    int64_t L = 0;                               // samples of the curves
    int64_t first_sample = 0, raw_ns = 0;        // the raw window they come from
    bool keeps_positions = true;                 // sample i is raw sample first_sample + i
    int64_t traces = 0;
    int64_t dropped_require = 0, dropped_shift = 0;   // left out before reading (label 0, outside the alignment)
    ta::DropCounts drops;                        // left out while reading (edges, unreadable, NaN)
    QJsonObject meta;                            // what it was made from (the CLI's keys)

    // The methods it can score: all (binary-only T included) with statistics,
    // the file's own without.
    std::vector<ta::PoiMethod> methods() const;
    // Variable v's score curve, NaN outside its range. False when it can't be
    // scored (T of a non-binary variable, fewer than 2 classes with enough traces).
    bool score(size_t v, ta::PoiMethod m, int min_count, std::vector<float>& out, std::string& err) const;
};

// What to read from a trace file: the tab's file, its pipeline (clones), and
// the per-trace shifts of its alignment (empty: none; kAlignDiscardShift
// leaves the trace out).
struct PoiRun {
    std::vector<std::string> paths;              // the file as the tab opened it (a combined set: its parts)
    int64_t expect_traces = 0;                   // the tab's trace count, checked after reopening (0: don't)
    std::vector<std::shared_ptr<ITransform>> pipeline;
    std::vector<int32_t> shifts;                 // per trace of the file
    int32_t first = 0, count = 0;                // traces
    int64_t first_sample = 0, raw_ns = 0;        // raw window
    std::vector<std::string> targets;            // "r_prep[7]:bits", ...
    std::string require;                         // a label: traces where it is 0 are left out
};

// Bytes the statistics of `run` will need (variables × the samples read,
// target windows included), or -1 with err when the targets don't parse or
// can't be used (a target window with a pipeline, past the traces' end, an
// unknown label). Worked out from the tab's header `h` alone: reopening the
// file here would read an in-memory format (.npz, .csv) whole a second time
// on the GUI thread just to size the statistics. The require filter and the
// shifts, which need the traces' data, are left to computePoi.
int64_t poiStatsBytes(const PoiRun& run, const TrsHeader& h, std::string& err);

// One pass over the traces into out.stats. threads: OpenMP threads. Fails
// when fewer than 2 traces were left to read (all at an edge, say).
bool computePoi(const PoiRun& run, int threads, int64_t mem_budget,
                const std::function<bool(int64_t, int64_t)>& progress, PoiResult& out, std::string& err);

// A CLI file: stats.npz (`ta poi --stats-out`, or saved here) or poi.npz
// (`ta poi --out`). For stats, `h` (when given) supplies the variables' class
// values from the targets in its meta; otherwise class indices stand in.
bool loadPoiFile(const std::string& path, const TrsHeader* h, PoiResult& out, std::string& err);

// Statistics as `ta poi --stats-in` reads them.
bool savePoiStats(const std::string& path, const PoiResult& r, std::string& err);

// Scores and points as `ta poi --out` writes them (score_<m>, pois_<m>, meta).
bool savePoiFile(const std::string& path, const PoiResult& r, const std::vector<ta::PoiMethod>& methods, int k,
                 int min_dist, int min_count, std::string& err);

// --- Points by the instruction they fall in ---

// One chosen point: a variable's score at curve sample `at`.
struct PoiPoint { size_t var = 0; int32_t at = 0; float score = 0; };

// Points that fall in one span: `span` its index (-1: points in no span),
// `best` the index into the points of the highest score, `count` how many,
// `vars` the variables among them, best first, each once.
struct PointGroup {
    int span = -1;
    size_t best = 0;
    int count = 0;
    std::vector<size_t> vars;
};
// The point at sample `at` covers [at, at + 1): it is in the span holding
// at + 0.5. `spans` are [start, end) in the same units, sorted and not
// overlapping (the instruction strip's). Groups come by best score, highest
// first; the points need not be sorted.
std::vector<PointGroup> groupPointsBySpan(const std::vector<PoiPoint>& points,
                                          const std::vector<std::pair<double, double>>& spans);

// The span holding curve point `at` (the span holding at + 0.5), -1 if none.
// `spans` as for groupPointsBySpan.
int spanOf(const std::vector<std::pair<double, double>>& spans, int32_t at);

// --- Points by code location, across the iterations of a ladder ---

// The points of one code location (the same pc or file:line in every
// iteration): best/best_span its best point and the span holding it, count
// how many, vars the variables among them (best first, each once).
// per_iter[k] = the best score in iteration k (NaN if none), per_iter_best[k]
// that point's index (kNone if none). own_hits / other_hits: points of a bit
// variable in an iteration working on that bit / on another bit (points of
// other variables, or where a bit is unknown, are neither). best_own /
// best_other: the same for the per_iter_best points only.
struct SiteGroup {
    static constexpr size_t kNone = static_cast<size_t>(-1);
    uint64_t site = 0;
    int best_span = -1;
    size_t best = 0;
    int count = 0;
    std::vector<size_t> vars;
    std::vector<float> var_best;          // parallel to vars: each one's best score here
    std::vector<float> per_iter;
    std::vector<size_t> per_iter_best;
    int own_hits = 0, other_hits = 0;
    int best_own = 0, best_other = 0;
    // The location's best points all lean on a bit other than their
    // iteration's: the leak is state carried over from an earlier iteration,
    // or the timeline is misaligned.
    bool peaksElsewhere() const { return best_other > 0 && best_own == 0; }
};
// Points folded by the site of the span they fall in (spanOf). `site` and
// `iteration` run parallel to spans; a site of another size keys each span
// by its index, an iteration of another size puts every span in none (-1).
// Points in no span go to one group with site kNoSite and best_span -1.
// n_iter: the iterations with a per_iter entry; var_bit: the bit of each
// variable (-1: not a bit variable, see variableBits); iteration_bit[k]: the
// bit iteration k works on (-1 or missing: unknown). Groups come by best
// score, highest first.
constexpr uint64_t kNoSite = static_cast<uint64_t>(-1);
std::vector<SiteGroup> groupPointsBySite(const std::vector<PoiPoint>& points,
                                         const std::vector<std::pair<double, double>>& spans,
                                         const std::vector<uint64_t>& site, const std::vector<int16_t>& iteration,
                                         int n_iter, const std::vector<int>& var_bit,
                                         const std::vector<int>& iteration_bit);

// Each variable's bit index (ta::bitIndexOfName: "r_prep.b61" -> 61), -1 for
// variables that aren't one bit of a label.
std::vector<int> variableBits(const PoiResult& r);
