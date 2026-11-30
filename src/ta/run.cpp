#include "ta/run.h"

#include "ta/class_stats.h"
#include "ta/io.h"
#include "ta/poi.h"
#include "ta/target.h"
#include "ta/model.h"

#include "chain.h"
#include "cpa.h"
#include "ttest_bivariate.h"

#include "npz.h"

#include <QJsonArray>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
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

namespace ta {

namespace {

// The rows of a block, gathered at the given window indices.
void gather(const float* row, const std::vector<int32_t>& idx, std::vector<float>& out) {
    out.resize(idx.size());
    for (size_t i = 0; i < idx.size(); i++) out[i] = row[idx[i]];
}

}  // namespace

bool runProfile(const ProfileStep& step, const RunSettings& rs, const Progress& progress, const Log& log,
                std::string& err) {
#ifdef _OPENMP
    omp_set_num_threads(rs.threads);
#endif
    if (step.targets.empty()) { err = "Give at least one --target."; return false; }
    if (step.model.empty()) { err = "Give --model, the file to write."; return false; }
    Dataset ds;
    if (!openDataset(step.data, ds, err)) return false;
    VariableSet vs;
    if (!buildVariables(step.targets, *ds.file, ds.traces, vs, err)) return false;
    const size_t V = vs.vars.size();
    const int64_t budget = memBudget(rs);
    const int64_t n = static_cast<int64_t>(ds.traces.size());

    // Pass 1: statistics → each variable's points.
    std::vector<std::vector<int32_t>> pois(V);
    {
        const int64_t need = ClassStats::bytes(vs.vars, ds.L);
        log("profiling on " + std::to_string(n) + " traces, " + std::to_string(ds.L) + " samples, "
            + std::to_string(V) + " variables");
        if (need > budget) {
            err = "The statistics need " + formatBytes(need) + ", more than the memory budget of " + formatBytes(budget)
                + ". Narrow --window, use fewer targets, or raise --mem.";
            return false;
        }
        ClassStats st(vs.vars, ds.L);
        if (!accumulate(ds, vs, st, budget - need,
                        [&](int64_t d, int64_t t) { return !progress || progress("pass 1 (statistics)", d, t); }, err))
            return false;
        for (size_t v = 0; v < V; v++) {
            int P = step.k;
            if (step.fit.reduce != Reduce::Samples) {
                P = step.pre_k > 0 ? step.pre_k
                                   : std::max(step.k, static_cast<int>(std::min<int64_t>(100, n / (4 * vs.vars[v].n_classes))));
            }
            std::vector<float> s;
            if (!scoreVariable(st, v, step.poi, step.fit.min_class_count, vs.vars[v].class_value, s, err)) {
                err = vs.vars[v].name + ": " + err;
                return false;
            }
            pois[v] = topK(s, P, step.min_dist);
        }
    }

    // Pass 2: class sums and scatter at the points → templates.
    const int64_t need2 = PoiGram::bytes(vs.vars, pois);
    if (need2 > budget) {
        err = "The templates' statistics need " + formatBytes(need2) + "; lower --pre-k or --k, or raise --mem.";
        return false;
    }
    PoiGram gram(vs.vars, pois);
    if (!accumulatePois(ds, vs, gram, budget - need2,
                        [&](int64_t d, int64_t t) { return !progress || progress("pass 2 (templates)", d, t); }, err))
        return false;
    ModelFile mf;
    mf.vars = vs.vars;
    mf.templates.resize(V);
    mf.fitted.assign(V, 0);
    std::vector<std::string> why(V);
    #pragma omp parallel for schedule(dynamic)
    for (int64_t v = 0; v < static_cast<int64_t>(V); v++) {
        const size_t vi = static_cast<size_t>(v);
        std::string e;
        if (fitTemplate(gram.var(vi), pois[vi], vs.vars[vi], step.fit, mf.templates[vi], e)) mf.fitted[vi] = 1;
        else why[vi] = e;
    }
    int fitted = 0, jitter = 0;
    for (size_t v = 0; v < V; v++) {
        if (mf.fitted[v]) { fitted++; if (mf.templates[v].jitter_steps) jitter++; }
        else log("  not templated: " + vs.vars[v].name + " (" + why[v] + ")");
    }
    log("templates: " + std::to_string(fitted) + " of " + std::to_string(V) + " variables"
        + (jitter ? ", " + std::to_string(jitter) + " needed a nudge to the covariance" : ""));
    if (fitted == 0) { err = "No variable could be templated."; return false; }

    QJsonObject meta;
    meta["targets"] = strings(step.targets);
    meta["first_sample"] = static_cast<double>(ds.first_sample);
    meta["raw_ns"] = static_cast<double>(ds.raw_ns);
    meta["samples"] = static_cast<double>(ds.L);
    meta["pipeline"] = pipelineJson(step.data.chain);
    meta["shifts"] = !step.data.shifts.empty();
    QJsonObject poi;
    poi["method"] = poiMethodName(step.poi);
    poi["k"] = step.k;
    poi["min_dist"] = step.min_dist;
    poi["pre_k"] = step.pre_k;
    meta["poi"] = poi;
    QJsonObject fit;
    fit["reduce"] = reduceName(step.fit.reduce);
    fit["dims"] = step.fit.dims;
    fit["shrink"] = QString::fromStdString(step.fit.shrink);
    fit["ridge"] = step.fit.ridge;
    fit["prior"] = QString::fromStdString(step.fit.prior);
    fit["min_class_count"] = step.fit.min_class_count;
    meta["fit"] = fit;
    QJsonObject prof;
    prof["files"] = strings(step.data.files);
    prof["traces"] = QString::fromStdString(step.data.traces);
    prof["shuffle"] = static_cast<double>(step.data.shuffle_seed);
    prof["split_file"] = QString::fromStdString(step.data.split_file);
    prof["require"] = QString::fromStdString(step.data.require);
    prof["n"] = static_cast<double>(n);
    meta["profile"] = prof;
    mf.meta = meta;
    return saveModel(step.model, mf, err);
}

bool runAttack(const AttackStep& step, const RunSettings& rs, const Progress& progress, const Log& log,
               std::string& err) {
#ifdef _OPENMP
    omp_set_num_threads(rs.threads);
#endif
    if (step.model.empty()) { err = "Give --model."; return false; }
    if (step.out.empty()) { err = "Give --out, the posteriors file to write."; return false; }
    ModelFile mf;
    if (!loadModel(step.model, mf, err)) return false;
    const QJsonObject& mm = mf.meta;
    const int64_t m_first = static_cast<int64_t>(mm.value("first_sample").toDouble());
    const int64_t m_raw = static_cast<int64_t>(mm.value("raw_ns").toDouble());
    const int64_t m_L = static_cast<int64_t>(mm.value("samples").toDouble());

    DataSpec spec = step.data;
    if (!spec.chain.empty()) log("note: the pipeline comes from the model; --chain is ignored");
    spec.chain.clear();
    if (spec.window.empty()) spec.window = std::to_string(m_first) + ":" + std::to_string(m_first + m_raw);
    Dataset ds;
    if (!openDataset(spec, ds, err)) return false;
    // The model's pipeline, rebuilt from its Chain steps.
    ds.pipeline.clear();
    for (const QJsonValue& j : mm.value("pipeline").toArray()) {
        ChainStep s;
        QString qerr;
        if (!chainStepFromJson(j.toObject(), s, qerr)) { err = "model pipeline: " + qerr.toStdString(); return false; }
        if (s.kind == ChainStep::Kind::ClearPipeline) { ds.pipeline.clear(); continue; }
        if (s.kind != ChainStep::Kind::AddTransform) continue;
        auto t = buildTransformFromStep(s);
        if (!t) { err = "model pipeline: a transform this build doesn't know"; return false; }
        ds.pipeline.push_back(std::move(t));
    }
    ds.L = processedLength(ds.pipeline, ds.raw_ns);
    if (ds.raw_ns != m_raw || ds.L != m_L) {
        err = "The window has " + std::to_string(ds.L) + " samples after the pipeline; the model was made on "
            + std::to_string(m_L) + ". Use the model's window (leave --window out).";
        return false;
    }
    if (mm.value("shifts").toBool() && spec.shifts.empty())
        log("warning: the model was profiled on aligned traces, but no --shifts were given for these");

    const size_t V = mf.vars.size();
    int32_t Cmax = 1;
    bool binary = true;
    for (const Variable& v : mf.vars) { Cmax = std::max(Cmax, v.n_classes); binary = binary && v.n_classes == 2; }
    if (step.format == "llr" && !binary) { err = "--format llr needs two-class variables only"; return false; }
    const int64_t n = static_cast<int64_t>(ds.traces.size());
    const int64_t out_bytes = n * static_cast<int64_t>(V) * Cmax * (step.format == "prob" ? 8 : 4);
    const int64_t budget = memBudget(rs);
    if (out_bytes > budget) {
        err = "The posteriors need " + formatBytes(out_bytes) + ", more than the memory budget of " + formatBytes(budget) + ".";
        return false;
    }

    // The true classes, if these traces carry the labels.
    std::vector<std::string> targets;
    for (const QJsonValue& t : mm.value("targets").toArray()) targets.push_back(t.toString().toStdString());
    VariableSet truth;
    std::string terr;
    const bool have_truth = buildVariables(targets, *ds.file, ds.traces, truth, terr) && truth.vars.size() == V;

    std::vector<float> logp(static_cast<size_t>(n) * V * static_cast<size_t>(Cmax),
                            -std::numeric_limits<float>::infinity());
    std::vector<int32_t> truth_out(static_cast<size_t>(n) * V, -1);
    const int64_t L = ds.L;
    const int64_t block = std::clamp<int64_t>((budget - out_bytes) / std::max<int64_t>(1, L * 4 * 2), 16, 4096);
    std::vector<float> buf;
    for (int64_t b0 = 0; b0 < n; b0 += block) {
        const int64_t nb = std::min(block, n - b0);
        buf.assign(static_cast<size_t>(nb * L), 0.0f);
        const std::vector<int32_t> slice(ds.traces.begin() + b0, ds.traces.begin() + b0 + nb);
        if (!loadSampleBlock(ds.file.get(), ds.pipeline, 0, slice, ds.shifts, ds.first_sample, ds.raw_ns, L, 0, L,
                             buf.data(), [&](int64_t d) { return !progress || progress("scoring", b0 + d, n); })) {
            err = "Cancelled.";
            return false;
        }
        #pragma omp parallel for schedule(dynamic)
        for (int64_t i = 0; i < nb; i++) {
            std::vector<float> x;
            std::vector<double> lp(static_cast<size_t>(Cmax));
            for (size_t v = 0; v < V; v++) {
                float* dst = logp.data() + (static_cast<size_t>(b0 + i) * V + v) * static_cast<size_t>(Cmax);
                const int32_t C = mf.vars[v].n_classes;
                if (!mf.fitted[v]) {   // no template: the prior's ignorance
                    for (int32_t c = 0; c < C; c++) dst[c] = static_cast<float>(-std::log(static_cast<double>(C)));
                    continue;
                }
                gather(buf.data() + i * L, mf.templates[v].pois, x);
                mf.templates[v].score(x.data(), lp.data());
                for (int32_t c = 0; c < C; c++) dst[c] = static_cast<float>(lp[static_cast<size_t>(c)]);
            }
        }
    }
    if (have_truth)
        for (size_t i = 0; i < truth.classes.size(); i++)
            truth_out[i] = truth.classes[i] == kUnknownClass ? -1 : truth.classes[i];

    NpzEntries e;
    const int64_t Vi = static_cast<int64_t>(V);
    if (step.format == "logpmf") {
        e.push_back({"logp.npy", buildNpyBytesND("<f4", {n, Vi, Cmax}, logp.data(), logp.size() * 4)});
    } else if (step.format == "prob") {
        std::vector<double> p(logp.size());
        for (size_t i = 0; i < p.size(); i++) p[i] = std::exp(static_cast<double>(logp[i]));
        e.push_back({"prob.npy", buildNpyBytesND("<f8", {n, Vi, Cmax}, p.data(), p.size() * 8)});
    } else {
        std::vector<float> llr(static_cast<size_t>(n) * V);
        for (size_t i = 0; i < llr.size(); i++) llr[i] = logp[i * 2 + 1] - logp[i * 2];
        e.push_back({"llr.npy", buildNpyBytesND("<f4", {n, Vi}, llr.data(), llr.size() * 4)});
    }
    e.push_back({"truth.npy", buildNpyBytesND("<i4", {n, Vi}, truth_out.data(), truth_out.size() * 4)});
    e.push_back({"traces.npy", buildNpyBytesND("<i4", {n}, ds.traces.data(), ds.traces.size() * 4)});
    QJsonObject meta;
    meta["format"] = "trs-ta-posteriors";
    meta["version"] = 1;
    meta["kind"] = QString::fromStdString(step.format);
    meta["model"] = QString::fromStdString(step.model);
    meta["variables"] = mm.value("variables");
    meta["targets"] = mm.value("targets");
    QJsonObject att;
    att["files"] = strings(spec.files);
    att["traces"] = QString::fromStdString(spec.traces);
    att["shuffle"] = static_cast<double>(spec.shuffle_seed);
    att["shifts"] = QString::fromStdString(spec.shifts);
    att["n"] = static_cast<double>(n);
    meta["attack"] = att;
    addMeta(e, meta);
    if (!writeNpz(step.out, e, err)) return false;

    if (!have_truth) {
        log("scored " + std::to_string(n) + " traces (no labels to check against)");
        return true;
    }
    // A first look; ta evaluate gives the full report.
    double acc_sum = 0, lp_sum = 0;
    int counted = 0;
    std::vector<std::pair<double, size_t>> per_var;
    for (size_t v = 0; v < V; v++) {
        if (!mf.fitted[v]) continue;
        int64_t ok = 0, k = 0;
        double lps = 0;
        for (int64_t t = 0; t < n; t++) {
            const int32_t tr = truth_out[static_cast<size_t>(t) * V + v];
            if (tr < 0) continue;
            const float* p = logp.data() + (static_cast<size_t>(t) * V + v) * static_cast<size_t>(Cmax);
            const int32_t best = static_cast<int32_t>(std::max_element(p, p + mf.vars[v].n_classes) - p);
            ok += best == tr;
            lps += std::max(-30.0, static_cast<double>(p[tr])) / std::log(2.0);
            k++;
        }
        if (!k) continue;
        acc_sum += static_cast<double>(ok) / k;
        lp_sum += lps / k;
        counted++;
        per_var.push_back({static_cast<double>(ok) / k, v});
    }
    std::sort(per_var.rbegin(), per_var.rend());
    log("scored " + std::to_string(n) + " traces: mean accuracy " + fmt("%.4f", counted ? acc_sum / counted : 0)
        + ", mean log2 p(true) " + fmt("%.3f", counted ? lp_sum / counted : 0) + " over " + std::to_string(counted)
        + " variables");
    for (size_t i = 0; i < std::min<size_t>(per_var.size(), 8); i++)
        log("  " + mf.vars[per_var[i].second].name + fmt("  accuracy %.4f", per_var[i].first));
    return true;
}

}  // namespace ta
