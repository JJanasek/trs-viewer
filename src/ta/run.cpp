#include "ta/run.h"

#include "ta/class_stats.h"
#include "ta/io.h"
#include "ta/poi.h"
#include "ta/target.h"

#include "npz.h"

#include <QJsonArray>

#include <algorithm>
#include <cstdio>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace ta {

namespace {

QJsonArray strings(const std::vector<std::string>& v) {
    QJsonArray a;
    for (const auto& s : v) a.append(QString::fromStdString(s));
    return a;
}

// What statistics depend on: two files can be merged only if these agree.
QJsonObject statsIdentity(const PoiStep& step, const Dataset& ds, const VariableSet& vs) {
    QJsonObject m;
    m["targets"] = strings(step.targets);
    QJsonArray names;
    for (const Variable& v : vs.vars) names.append(QString::fromStdString(v.name));
    m["variables"] = names;
    m["first_sample"] = static_cast<double>(ds.first_sample);
    m["raw_ns"] = static_cast<double>(ds.raw_ns);
    m["samples"] = static_cast<double>(ds.L);
    m["pipeline"] = pipelineJson(step.data.chain);
    m["shifts"] = !step.data.shifts.empty();
    return m;
}

std::string fmt(const char* f, double a, double b = 0, double c = 0) {
    char buf[160];
    std::snprintf(buf, sizeof buf, f, a, b, c);
    return buf;
}

}  // namespace

bool runPoi(const PoiStep& step, const RunSettings& rs, const Progress& progress, const Log& log,
            std::string& err) {
#ifdef _OPENMP
    omp_set_num_threads(rs.threads);
#endif
    if (step.targets.empty()) { err = "Give at least one --target."; return false; }
    Dataset ds;
    if (!openDataset(step.data, ds, err)) return false;
    VariableSet vs;
    if (!buildVariables(step.targets, *ds.file, ds.traces, vs, err)) return false;

    const int64_t budget = memBudget(rs);
    const int64_t need = ClassStats::bytes(vs.vars, ds.L);
    log("traces " + std::to_string(ds.traces.size()) + ", samples " + std::to_string(ds.L)
        + ", variables " + std::to_string(vs.vars.size()) + ", statistics " + formatBytes(need)
        + (ds.dropped_require || ds.dropped_shift
               ? " (left out: " + std::to_string(ds.dropped_require) + " by --require, "
                     + std::to_string(ds.dropped_shift) + " without a shift)"
               : ""));
    if (need > budget) {
        err = "The statistics need " + formatBytes(need) + ", more than the memory budget of " + formatBytes(budget)
            + ". Narrow --window, use fewer targets, or raise --mem.";
        return false;
    }

    const QJsonObject ident = statsIdentity(step, ds, vs);
    ClassStats st(vs.vars, ds.L);
    if (!accumulate(ds, vs, st, budget - need,
                    [&](int64_t d, int64_t t) { return !progress || progress("reading traces", d, t); }, err))
        return false;
    if (!step.stats_in.empty()) {
        ClassStats old;
        QJsonObject old_meta;
        if (!loadStats(step.stats_in, old, old_meta, err)) return false;
        for (const char* key : {"variables", "first_sample", "raw_ns", "samples", "pipeline", "shifts"})
            if (old_meta.value(key) != ident.value(key)) {
                err = step.stats_in + ": made with a different " + key + " than this run.";
                return false;
            }
        if (!st.merge(old, err)) return false;
        log("merged " + std::to_string(old.total()) + " traces from " + step.stats_in);
    }
    if (!step.stats_out.empty()) {
        QJsonObject m = ident;
        m["traces"] = static_cast<double>(st.total());
        if (!saveStats(step.stats_out, st, m, err)) return false;
    }

    const size_t V = vs.vars.size();
    NpzEntries out;
    QJsonObject meta = ident;
    meta["format"] = "trs-ta-poi";
    meta["version"] = 1;
    meta["traces"] = static_cast<double>(st.total());
    meta["k"] = step.k;
    meta["min_dist"] = step.min_dist;
    meta["min_class_count"] = step.min_class_count;
    QJsonArray methods;
    for (PoiMethod m : step.methods) methods.append(poiMethodName(m));
    meta["methods"] = methods;
    for (PoiMethod m : step.methods) {
        std::vector<float> scores(V * static_cast<size_t>(ds.L));
        std::vector<int32_t> pois(V * static_cast<size_t>(step.k), -1);
        std::vector<float> best(V);
        for (size_t v = 0; v < V; v++) {
            std::vector<float> s;
            if (!scoreVariable(st, v, m, step.min_class_count, vs.vars[v].class_value, s, err)) {
                err = vs.vars[v].name + ": " + err;
                return false;
            }
            const auto top = topK(s, step.k, step.min_dist);
            std::copy(top.begin(), top.end(), pois.begin() + static_cast<int64_t>(v) * step.k);
            best[v] = top.empty() ? 0.0f : s[static_cast<size_t>(top[0])];
            std::copy(s.begin(), s.end(), scores.begin() + static_cast<int64_t>(v) * ds.L);
            if (progress && !progress(poiMethodName(m), static_cast<int64_t>(v + 1), static_cast<int64_t>(V))) {
                err = "Cancelled.";
                return false;
            }
        }
        const std::string mn = poiMethodName(m);
        out.push_back({"score_" + mn + ".npy", buildNpyBytesND("<f4", {static_cast<int64_t>(V), ds.L}, scores.data(), scores.size() * 4)});
        out.push_back({"pois_" + mn + ".npy", buildNpyBytesND("<i4", {static_cast<int64_t>(V), step.k}, pois.data(), pois.size() * 4)});
        // A short summary: the strongest variables.
        std::vector<size_t> order(V);
        for (size_t v = 0; v < V; v++) order[v] = v;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return best[a] > best[b]; });
        log(mn + ": strongest variables (score at its best sample):");
        for (size_t i = 0; i < std::min<size_t>(V, 8); i++) {
            const size_t v = order[i];
            const int32_t p = pois[v * static_cast<size_t>(step.k)];
            log("  " + vs.vars[v].name + fmt("  %.4g at %.0f", best[v], p) +
                (p >= 0 && ds.pipeline.empty() ? fmt(" (raw sample %.0f)", static_cast<double>(ds.first_sample + p)) : ""));
        }
    }
    QJsonArray classes;
    for (const Variable& v : vs.vars) classes.append(v.n_classes);
    meta["n_classes"] = classes;
    addMeta(out, meta);
    if (!step.out.empty() && !writeNpz(step.out, out, err)) return false;
    return true;
}

}  // namespace ta
