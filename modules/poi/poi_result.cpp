#include "poi_result.h"

#include "align.h"
#include "npy.h"
#include "ta/dataset.h"
#include "ta/io.h"
#include "ta/target.h"

#include <QJsonArray>

#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <unordered_map>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

const ta::PoiMethod kStatsMethods[] = {ta::PoiMethod::SNR, ta::PoiMethod::SOST, ta::PoiMethod::SOSD,
                                       ta::PoiMethod::T, ta::PoiMethod::Corr, ta::PoiMethod::F};

std::string rangeText(int64_t lo, int64_t n) { return std::to_string(lo) + ":" + std::to_string(lo + n); }

bool anyTargetWindow(const std::vector<std::string>& targets, std::string& err) {
    for (const std::string& t : targets) {
        std::string spec;
        ta::TargetWindow w;
        if (!ta::splitTargetWindow(t, spec, w, err)) return false;
        if (w.given) return true;
    }
    return false;
}

QJsonArray strings(const std::vector<std::string>& v) {
    QJsonArray a;
    for (const auto& s : v) a.append(QString::fromStdString(s));
    return a;
}

}  // namespace

std::vector<ta::PoiMethod> PoiResult::methods() const {
    if (have_stats) return {std::begin(kStatsMethods), std::end(kStatsMethods)};
    std::vector<ta::PoiMethod> out;
    for (ta::PoiMethod m : kStatsMethods)
        if (fixed.count(ta::poiMethodName(m))) out.push_back(m);
    return out;
}

bool PoiResult::score(size_t v, ta::PoiMethod m, int min_count, std::vector<float>& out, std::string& err) const {
    if (v >= vars.size()) { err = "no such variable"; return false; }
    if (have_stats) {
        if (!ta::scoreVariable(stats, v, m, min_count, vars[v].class_value, out, err)) return false;
        // scoreVariable gives zeros for fewer than 2 usable classes: no points to find there.
        if (std::all_of(out.begin(), out.end(), [](float x) { return x == 0.0f || !std::isfinite(x); })) {
            err = "fewer than 2 classes with at least " + std::to_string(min_count) + " traces";
            return false;
        }
    } else {
        const auto it = fixed.find(ta::poiMethodName(m));
        if (it == fixed.end()) { err = std::string("the file has no ") + ta::poiMethodName(m) + " scores"; return false; }
        const auto b = it->second.begin() + static_cast<int64_t>(v) * L;
        out.assign(b, b + L);
    }
    if (v < range.size()) ta::keepRange(out, range[v].first, range[v].second);
    return true;
}

namespace {

const char* const kWindowNeedsRaw =
    "A target with its own window (@A:B) needs raw samples: clear the tab's pipeline, or drop the window.";

// The dataset of `run` (files, traces, window, require), with the tab's
// pipeline and shifts in place of the CLI's Chain and shifts file.
bool openRun(const PoiRun& run, ta::Dataset& ds, std::vector<std::pair<int64_t, int64_t>>& range, std::string& err) {
    if (run.targets.empty()) { err = "Give at least one target."; return false; }
    const bool windows = anyTargetWindow(run.targets, err);
    if (!err.empty()) return false;
    if (windows && !run.pipeline.empty()) {
        err = kWindowNeedsRaw;
        return false;
    }
    ta::DataSpec spec;
    spec.files = run.paths;
    spec.require = run.require;
    spec.traces = rangeText(run.first, run.count);
    spec.window = rangeText(run.first_sample, run.raw_ns);
    if (!ta::openDatasetFor(spec, run.targets, ds, range, err)) return false;
    if (run.expect_traces > 0 && ds.file->header().num_traces != run.expect_traces) {
        err = "Reopened, the file has " + std::to_string(ds.file->header().num_traces) + " traces, not the tab's "
            + std::to_string(run.expect_traces) + ".";
        return false;
    }
    if (!run.pipeline.empty()) {
        ds.pipeline = run.pipeline;
        ds.L = processedCountForRaw(ds.pipeline, ds.raw_ns);
        if (ds.L <= 0) { err = "No samples after the pipeline."; return false; }
        for (auto& r : range) r = {0, ds.L};
    }
    if (!run.shifts.empty()) {
        if (static_cast<int64_t>(run.shifts.size()) != ds.file->header().num_traces) {
            err = "The alignment's shifts don't cover the file.";
            return false;
        }
        ds.shifts = run.shifts;
        ds.shift_source = "the tab's alignment";
        std::vector<int32_t> kept;
        for (int32_t t : ds.traces)
            if (ds.shifts[static_cast<size_t>(t)] != kAlignDiscardShift) kept.push_back(t);
        ds.dropped_shift = static_cast<int32_t>(ds.traces.size() - kept.size());
        ds.traces.swap(kept);
        if (ds.traces.size() < 2) { err = "Fewer than 2 of the traces are in the alignment."; return false; }
    }
    return true;
}

}  // namespace

int64_t poiStatsBytes(const PoiRun& run, const TrsHeader& h, std::string& err) {
    err.clear();
    if (run.targets.empty()) { err = "Give at least one target."; return -1; }
    const bool windows = anyTargetWindow(run.targets, err);
    if (!err.empty()) return -1;
    if (windows && !run.pipeline.empty()) {
        err = kWindowNeedsRaw;
        return -1;
    }
    if (!run.require.empty() && !h.param_map.count(run.require)) {
        err = "--require: no label named '" + run.require + "'";
        return -1;
    }
    int64_t raw_ns = run.raw_ns;
    if (windows) {
        // The hull of the targets' windows, as ta::openDatasetFor reads it.
        int64_t lo = INT64_MAX, hi = 0;
        for (const std::string& t : run.targets) {
            std::string spec;
            ta::TargetWindow w;
            if (!ta::splitTargetWindow(t, spec, w, err)) return -1;
            const int64_t a = !w.given ? run.first_sample : w.relative ? run.first_sample + w.lo : w.lo;
            const int64_t b = !w.given ? run.first_sample + run.raw_ns : w.relative ? run.first_sample + w.hi : w.hi;
            if (a < 0 || b <= a) {   // openDataset refuses these later; say so before the estimate
                err = "target '" + t + "': its window [" + std::to_string(a) + ", " + std::to_string(b)
                    + ") is empty or starts before sample 0";
                return -1;
            }
            if (b > h.num_samples) {
                err = "target '" + t + "': its window ends at sample " + std::to_string(b)
                    + ", after the end of the traces (" + std::to_string(h.num_samples) + " samples)";
                return -1;
            }
            lo = std::min(lo, a);
            hi = std::max(hi, b);
        }
        raw_ns = hi - lo;
    }
    const int64_t L = run.pipeline.empty() ? raw_ns : processedCountForRaw(run.pipeline, raw_ns);
    if (L <= 0) { err = "No samples after the pipeline."; return -1; }
    ta::VariableSet vs;
    if (!ta::describeVariables(run.targets, h, vs, err)) return -1;
    return ta::ClassStats::bytes(vs.vars, L);
}

bool computePoi(const PoiRun& run, int threads, int64_t mem_budget,
                const std::function<bool(int64_t, int64_t)>& progress, PoiResult& out, std::string& err) {
#ifdef _OPENMP
    omp_set_num_threads(std::max(1, threads));
#else
    (void)threads;
#endif
    ta::Dataset ds;
    std::vector<std::pair<int64_t, int64_t>> range;
    if (!openRun(run, ds, range, err)) return false;
    ta::VariableSet vs;
    if (!ta::buildVariables(run.targets, *ds.file, ds.traces, vs, err)) return false;
    const int64_t need = ta::ClassStats::bytes(vs.vars, ds.L);
    ta::ClassStats st(vs.vars, ds.L);
    ta::DropCounts drops;
    if (!ta::accumulate(ds, vs, st, std::max<int64_t>(mem_budget - need, 64 << 20), progress, drops, err))
        return false;
    if (st.total() < 2) {
        err = "Only " + std::to_string(st.total()) + " trace(s) could be read";
        if (drops.total()) err += " (left out: " + drops.describe() + ")";
        if (drops.edge) err += ". The shifted window runs past the traces: narrow the samples to the aligned "
                               "range (ticking the alignment fills it in)";
        err += ".";
        return false;
    }

    out = PoiResult{};
    out.vars = vs.vars;
    for (const ta::Variable& v : vs.vars) out.range.push_back(range[static_cast<size_t>(v.spec)]);
    out.stats = std::move(st);
    out.have_stats = true;
    out.L = ds.L;
    out.first_sample = ds.first_sample;
    out.raw_ns = ds.raw_ns;
    out.keeps_positions = keepsSamplePositions(ds.pipeline);
    out.traces = out.stats.total();
    out.dropped_require = ds.dropped_require;
    out.dropped_shift = ds.dropped_shift;
    out.drops = drops;
    // The keys `ta poi` compares before merging statistics, and what it adds.
    QJsonObject& m = out.meta;
    m["targets"] = strings(run.targets);
    QJsonArray names, ranges;
    for (size_t v = 0; v < vs.vars.size(); v++) {
        names.append(QString::fromStdString(vs.vars[v].name));
        ranges.append(QJsonArray{static_cast<double>(out.range[v].first), static_cast<double>(out.range[v].second)});
    }
    m["variables"] = names;
    m["var_ranges"] = ranges;
    m["keeps_positions"] = out.keeps_positions;
    m["first_sample"] = static_cast<double>(ds.first_sample);
    m["raw_ns"] = static_cast<double>(ds.raw_ns);
    m["samples"] = static_cast<double>(ds.L);
    // A Chain's steps for `ta poi`; the tab's stages by name here, so a file
    // made with a pipeline doesn't merge with the CLI's (it can't be checked).
    QJsonArray pipe;
    for (const auto& t : ds.pipeline) pipe.append(QString::fromStdString(t->name()));
    m["pipeline"] = pipe;
    m["shifts"] = !ds.shifts.empty();
    m["shift_source"] = QString::fromStdString(ds.shift_source);
    m["shifts_hash"] = QString::fromStdString(ta::shiftsHash(ds.shifts));
    m["made_by"] = "trs-viewer";
    return true;
}

bool loadPoiFile(const std::string& path, const TrsHeader* h, PoiResult& out, std::string& err) {
    // One read of the archive (statistics are the big files), then the meta
    // says what it is. A statistics file whose arrays don't load reports why
    // (a missing entry, inconsistent sizes) rather than falling through to an
    // empty ClassStats and a misleading "variables don't match".
    PoiResult r;
    ta::NpzFile f;
    if (!ta::readNpz(path, f, err)) return false;
    const QString format = f.meta.value("format").toString();
    if (format == "trs-ta-stats") {
        if (!ta::loadStats(f, path, r.stats, err)) return false;
        r.have_stats = true;
        // The decoded statistics hold their own copies; drop the raw bytes.
        f.entries.clear();
    }
    r.meta = f.meta;
    r.first_sample = static_cast<int64_t>(f.meta.value("first_sample").toDouble());
    r.raw_ns = static_cast<int64_t>(f.meta.value("raw_ns").toDouble());
    r.L = static_cast<int64_t>(f.meta.value("samples").toDouble());
    r.traces = static_cast<int64_t>(f.meta.value("traces").toDouble());
    r.keeps_positions = f.meta.contains("keeps_positions") ? f.meta.value("keeps_positions").toBool()
                                                           : f.meta.value("pipeline").toArray().isEmpty();
    const QJsonArray names = f.meta.value("variables").toArray();

    std::vector<std::string> targets;
    for (const auto& t : f.meta.value("targets").toArray()) targets.push_back(t.toString().toStdString());
    ta::VariableSet described;
    std::string ignore;
    const bool have_vars = h && ta::describeVariables(targets, *h, described, ignore) &&
                           described.vars.size() == static_cast<size_t>(names.size());

    if (format == "trs-ta-stats") {
        r.L = r.stats.samples();
        r.traces = r.stats.total();
        if (static_cast<size_t>(names.size()) != r.stats.variables()) {
            err = path + ": its variables don't match its statistics";
            return false;
        }
        for (size_t v = 0; v < r.stats.variables(); v++) {
            ta::Variable var;
            if (have_vars) {
                // The class values index the statistics' rows, so the targets
                // must give each variable the class count it was stored with.
                if (described.vars[v].n_classes != r.stats.classes(v)) {
                    err = path + ": its variables don't match its statistics";
                    return false;
                }
                var = described.vars[v];
            } else {
                var.n_classes = r.stats.classes(v);
                for (int c = 0; c < var.n_classes; c++) var.class_value.push_back(c);
            }
            var.name = names[static_cast<int>(v)].toString().toStdString();
            r.vars.push_back(std::move(var));
        }
    } else if (format == "trs-ta-poi") {
        const QJsonArray classes = f.meta.value("n_classes").toArray();
        for (int v = 0; v < names.size(); v++) {
            ta::Variable var;
            var.name = names[v].toString().toStdString();
            var.n_classes = classes.at(v).toInt();
            r.vars.push_back(std::move(var));
        }
        for (const auto& mv : f.meta.value("methods").toArray()) {
            const std::string m = mv.toString().toStdString();
            std::vector<double> d;
            std::vector<int64_t> shape;
            if (!ta::getArray(f, "score_" + m, d, shape, err)) return false;
            if (shape.size() != 2 || shape[0] != names.size() || shape[1] != r.L) {
                err = path + ": score_" + m + " has an unexpected shape";
                return false;
            }
            r.fixed[m] = std::vector<float>(d.begin(), d.end());
        }
        if (r.fixed.empty()) { err = path + ": no scores in it"; return false; }
    } else {
        err = path + ": not a trs-cli poi or statistics file";
        return false;
    }
    if (r.L <= 0 || r.vars.empty()) { err = path + ": empty"; return false; }
    r.range.assign(r.vars.size(), {0, r.L});
    const QJsonArray ranges = f.meta.value("var_ranges").toArray();
    if (static_cast<size_t>(ranges.size()) == r.vars.size())
        for (size_t v = 0; v < r.vars.size(); v++) {
            const QJsonArray a = ranges[static_cast<int>(v)].toArray();
            const auto lo = static_cast<int64_t>(a.at(0).toDouble()), hi = static_cast<int64_t>(a.at(1).toDouble());
            if (a.size() == 2 && 0 <= lo && lo < hi && hi <= r.L) r.range[v] = {lo, hi};
        }
    out = std::move(r);
    return true;
}

bool savePoiStats(const std::string& path, const PoiResult& r, std::string& err) {
    if (!r.have_stats) { err = "Only scores here, no statistics to save."; return false; }
    QJsonObject m = r.meta;
    m["traces"] = static_cast<double>(r.stats.total());
    return ta::saveStats(path, r.stats, m, err);
}

bool savePoiFile(const std::string& path, const PoiResult& r, const std::vector<ta::PoiMethod>& methods, int k,
                 int min_dist, int min_count, std::string& err) {
    const size_t V = r.vars.size();
    ta::NpzEntries out;
    QJsonObject meta = r.meta;
    meta["format"] = "trs-ta-poi";
    meta["version"] = 1;
    meta["traces"] = static_cast<double>(r.traces);
    meta["k"] = k;
    meta["min_dist"] = min_dist;
    meta["min_class_count"] = min_count;
    QJsonArray names, classes, ms;
    for (const ta::Variable& v : r.vars) {
        names.append(QString::fromStdString(v.name));
        classes.append(v.n_classes);
    }
    meta["variables"] = names;
    meta["n_classes"] = classes;
    for (ta::PoiMethod m : methods) {
        std::vector<float> scores(V * static_cast<size_t>(r.L));
        std::vector<int32_t> pois(V * static_cast<size_t>(k), -1);
        for (size_t v = 0; v < V; v++) {
            std::vector<float> s;
            std::string e;
            if (!r.score(v, m, min_count, s, e)) {
                s.assign(static_cast<size_t>(r.L), std::nanf(""));
            }
            const auto top = ta::topK(s, k, min_dist);
            std::copy(top.begin(), top.end(), pois.begin() + static_cast<int64_t>(v) * k);
            std::copy(s.begin(), s.end(), scores.begin() + static_cast<int64_t>(v) * r.L);
        }
        const std::string mn = ta::poiMethodName(m);
        ms.append(QString::fromStdString(mn));
        out.push_back({"score_" + mn + ".npy", buildNpy("<f4", {static_cast<int64_t>(V), r.L}, scores.data(), scores.size() * 4)});
        out.push_back({"pois_" + mn + ".npy", buildNpy("<i4", {static_cast<int64_t>(V), k}, pois.data(), pois.size() * 4)});
    }
    meta["methods"] = ms;
    ta::addMeta(out, meta);
    return ta::writeNpz(path, out, err);
}

int spanOf(const std::vector<std::pair<double, double>>& spans, int32_t at) {
    const double x = at + 0.5;
    const auto it = std::partition_point(spans.begin(), spans.end(), [x](const auto& s) { return s.first <= x; });
    if (it != spans.begin() && x < (it - 1)->second) return static_cast<int>(it - 1 - spans.begin());
    return -1;
}

std::vector<PointGroup> groupPointsBySpan(const std::vector<PoiPoint>& points,
                                          const std::vector<std::pair<double, double>>& spans) {
    // Best first, so each group's first point is its best and its variables come in order.
    std::vector<size_t> order(points.size());
    for (size_t i = 0; i < order.size(); i++) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return points[a].score > points[b].score; });
    std::vector<PointGroup> out;
    std::map<int, size_t> by_span;   // span -> its group in out
    for (const size_t i : order) {
        const int span = spanOf(spans, points[i].at);
        auto [g, fresh] = by_span.emplace(span, out.size());
        if (fresh) {
            PointGroup pg;
            pg.span = span;
            pg.best = i;
            out.push_back(pg);
        }
        PointGroup& pg = out[g->second];
        pg.count++;
        if (std::find(pg.vars.begin(), pg.vars.end(), points[i].var) == pg.vars.end()) pg.vars.push_back(points[i].var);
    }
    return out;
}

std::vector<SiteGroup> groupPointsBySite(const std::vector<PoiPoint>& points,
                                         const std::vector<std::pair<double, double>>& spans,
                                         const std::vector<uint64_t>& site, const std::vector<int16_t>& iteration,
                                         int n_iter, const std::vector<int>& var_bit,
                                         const std::vector<int>& iteration_bit) {
    const bool have_site = site.size() == spans.size();
    const bool have_iter = iteration.size() == spans.size();
    n_iter = std::max(n_iter, 0);
    std::vector<size_t> order(points.size());
    for (size_t i = 0; i < order.size(); i++) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return points[a].score > points[b].score; });
    // Whether point i's variable is the bit its iteration works on: 1 own,
    // -1 another bit, 0 can't say (not a bit variable, iteration or bit unknown).
    auto own = [&](size_t i, int k) {
        const size_t v = points[i].var;
        const int vb = v < var_bit.size() ? var_bit[v] : -1;
        const int ib = k >= 0 && static_cast<size_t>(k) < iteration_bit.size() ? iteration_bit[static_cast<size_t>(k)] : -1;
        if (vb < 0 || ib < 0) return 0;
        return vb == ib ? 1 : -1;
    };
    std::vector<SiteGroup> out;
    std::unordered_map<uint64_t, size_t> by_site;   // site -> its group in out
    for (const size_t i : order) {
        const int span = spanOf(spans, points[i].at);
        const uint64_t key = span < 0 ? kNoSite : have_site ? site[static_cast<size_t>(span)] : static_cast<uint64_t>(span);
        const int k = span >= 0 && have_iter ? iteration[static_cast<size_t>(span)] : -1;
        auto [g, fresh] = by_site.emplace(key, out.size());
        if (fresh) {
            SiteGroup sg;
            sg.site = key;
            sg.best_span = span;
            sg.best = i;
            sg.per_iter.assign(static_cast<size_t>(n_iter), std::numeric_limits<float>::quiet_NaN());
            sg.per_iter_best.assign(static_cast<size_t>(n_iter), SiteGroup::kNone);
            out.push_back(std::move(sg));
        }
        SiteGroup& sg = out[g->second];
        sg.count++;
        if (std::find(sg.vars.begin(), sg.vars.end(), points[i].var) == sg.vars.end()) {
            sg.vars.push_back(points[i].var);
            sg.var_best.push_back(points[i].score);
        }
        const int o = own(i, k);
        sg.own_hits += o > 0;
        sg.other_hits += o < 0;
        // Best first: the first point seen in an iteration is its best.
        if (k >= 0 && k < n_iter && sg.per_iter_best[static_cast<size_t>(k)] == SiteGroup::kNone) {
            sg.per_iter[static_cast<size_t>(k)] = points[i].score;
            sg.per_iter_best[static_cast<size_t>(k)] = i;
            sg.best_own += o > 0;
            sg.best_other += o < 0;
        }
    }
    return out;   // in order of their first (best) point: by best score
}

std::vector<int> variableBits(const PoiResult& r) {
    std::vector<int> out;
    out.reserve(r.vars.size());
    for (const ta::Variable& v : r.vars) {
        const int64_t b = ta::bitIndexOfName(v.name);
        out.push_back(b >= 0 && b <= INT_MAX ? static_cast<int>(b) : -1);
    }
    return out;
}
