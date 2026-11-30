#include "ta/run.h"

#include "ta/class_stats.h"
#include "ta/io.h"
#include "ta/poi.h"
#include "ta/target.h"
#include "ta/model.h"
#include "ta/metrics.h"

#include "chain.h"
#include "cpa.h"
#include "ttest_bivariate.h"

#include "npz.h"

#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <sstream>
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
    if (step.null_seed >= 0) {
        // Labels of other traces: whatever the model then "learns" is chance.
        std::vector<int32_t> perm(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; i++) perm[static_cast<size_t>(i)] = static_cast<int32_t>(i);
        shuffleTraces(perm, static_cast<uint64_t>(step.null_seed));
        std::vector<uint16_t> shuffled(vs.classes.size());
        for (int64_t i = 0; i < n; i++)
            std::copy_n(vs.classes.begin() + static_cast<int64_t>(perm[static_cast<size_t>(i)]) * static_cast<int64_t>(V), V,
                        shuffled.begin() + i * static_cast<int64_t>(V));
        vs.classes.swap(shuffled);
        log("null control: labels shuffled (seed " + std::to_string(step.null_seed) + ")");
    }

    // Pass 1: statistics → each variable's points.
    std::vector<std::vector<int32_t>> pois(V);
    if (step.linear) {
        if (step.fit.reduce != Reduce::Samples) { err = "a linear model works on the points themselves (--reduce samples)"; return false; }
        if (step.poi_given && step.poi != PoiMethod::R2) { err = "a linear model picks its points by R² (--poi r2)"; return false; }
        const int64_t need = LinearStats::bytes(vs.vars, step.basis, step.basis_bits, ds.L);
        log("profiling a linear model (" + std::string(basisName(step.basis)) + " basis) on " + std::to_string(n)
            + " traces, " + std::to_string(ds.L) + " samples, " + std::to_string(V) + " variables");
        if (need > budget) {
            err = "The regression statistics need " + formatBytes(need) + ", more than the memory budget of "
                + formatBytes(budget) + ". Narrow --window, use fewer targets, or raise --mem.";
            return false;
        }
        LinearStats st(vs.vars, step.basis, step.basis_bits, ds.L);
        if (!accumulateLinear(ds, vs, st, budget - need,
                              [&](int64_t d, int64_t t) { return !progress || progress("pass 1 (regression)", d, t); }, err))
            return false;
        for (size_t v = 0; v < V; v++) pois[v] = topK(st.r2(v), step.k, step.min_dist);
    } else {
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
        const bool ok = step.linear
            ? fitLinearTemplate(gram.var(vi), pois[vi], vs.vars[vi], step.basis, step.basis_bits, step.fit, mf.templates[vi], e)
            : fitTemplate(gram.var(vi), pois[vi], vs.vars[vi], step.fit, mf.templates[vi], e);
        if (ok) mf.fitted[vi] = 1;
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
    meta["model_kind"] = step.linear ? "linear" : "gaussian_pooled";
    if (step.linear) {
        meta["basis"] = basisName(step.basis);
        meta["basis_bits"] = step.basis_bits;
    }
    QJsonObject poi;
    poi["method"] = step.linear ? "r2" : poiMethodName(step.poi);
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
    prof["null_labels"] = static_cast<double>(step.null_seed);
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
    // Dense formats keep every class; topk only the K best per variable.
    const bool topk = step.format == "topk";
    const int K = topk ? std::min(step.topk, Cmax) : 0;
    const int64_t per = topk ? int64_t(K) * 6 : int64_t(Cmax) * (step.format == "prob" ? 8 : 4);
    const int64_t out_bytes = n * static_cast<int64_t>(V) * (per + 8);
    const int64_t budget = memBudget(rs);
    if (out_bytes > budget) {
        err = "The posteriors need " + formatBytes(out_bytes) + ", more than the memory budget of " + formatBytes(budget)
            + (topk ? "." : ". --format topk:K keeps only the K most likely classes.");
        return false;
    }

    // The true classes, if these traces carry the labels.
    std::vector<std::string> targets;
    for (const QJsonValue& t : mm.value("targets").toArray()) targets.push_back(t.toString().toStdString());
    VariableSet truth;
    std::string terr;
    const bool have_truth = buildVariables(targets, *ds.file, ds.traces, truth, terr) && truth.vars.size() == V;
    std::vector<int32_t> truth_out(static_cast<size_t>(n) * V, -1);
    if (have_truth)
        for (size_t i = 0; i < truth.classes.size(); i++)
            truth_out[i] = truth.classes[i] == kUnknownClass ? -1 : truth.classes[i];

    std::vector<float> logp;                // dense: n × V × Cmax
    std::vector<int32_t> top_idx;           // topk: n × V × K
    std::vector<uint16_t> top_val;          // topk: probabilities as float16
    if (topk) { top_idx.assign(static_cast<size_t>(n) * V * K, -1); top_val.assign(top_idx.size(), 0); }
    else logp.assign(static_cast<size_t>(n) * V * static_cast<size_t>(Cmax), -std::numeric_limits<float>::infinity());
    // For the summary: per trace and variable, whether the best class is the
    // truth and log p(truth).
    std::vector<uint8_t> hit(static_cast<size_t>(n) * V, 0);
    std::vector<float> lp_true(static_cast<size_t>(n) * V, 0.0f);
    auto toHalf = [](float f) -> uint16_t {
        uint32_t x;
        std::memcpy(&x, &f, 4);
        const uint32_t sign = (x >> 16) & 0x8000;
        const int32_t e = static_cast<int32_t>((x >> 23) & 0xFF) - 127 + 15;
        if (e <= 0) return static_cast<uint16_t>(sign);   // tiny: 0
        if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00);
        return static_cast<uint16_t>(sign | (e << 10) | ((x >> 13) & 0x3FF));
    };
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
            std::vector<int32_t> order;
            const size_t t = static_cast<size_t>(b0 + i);
            for (size_t v = 0; v < V; v++) {
                const int32_t C = mf.vars[v].n_classes;
                if (mf.fitted[v]) {
                    gather(buf.data() + i * L, mf.templates[v].pois, x);
                    mf.templates[v].score(x.data(), lp.data());
                } else {   // no template: the prior's ignorance
                    for (int32_t c = 0; c < C; c++) lp[static_cast<size_t>(c)] = -std::log(static_cast<double>(C));
                }
                const size_t at = t * V + v;
                const int32_t y = truth_out[at];
                if (y >= 0) {
                    lp_true[at] = static_cast<float>(lp[static_cast<size_t>(y)]);
                    hit[at] = std::max_element(lp.begin(), lp.begin() + C) - lp.begin() == y;
                }
                if (topk) {
                    order.resize(static_cast<size_t>(C));
                    for (int32_t c = 0; c < C; c++) order[static_cast<size_t>(c)] = c;
                    const int k = std::min(K, C);
                    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                                      [&](int32_t a, int32_t b) { return lp[static_cast<size_t>(a)] > lp[static_cast<size_t>(b)]; });
                    for (int j = 0; j < k; j++) {
                        top_idx[at * static_cast<size_t>(K) + static_cast<size_t>(j)] = order[static_cast<size_t>(j)];
                        top_val[at * static_cast<size_t>(K) + static_cast<size_t>(j)] =
                            toHalf(static_cast<float>(std::exp(lp[static_cast<size_t>(order[static_cast<size_t>(j)])])));
                    }
                } else {
                    float* dst = logp.data() + at * static_cast<size_t>(Cmax);
                    for (int32_t c = 0; c < C; c++) dst[c] = static_cast<float>(lp[static_cast<size_t>(c)]);
                }
            }
        }
    }

    NpzEntries e;
    const int64_t Vi = static_cast<int64_t>(V);
    if (step.format == "logpmf") {
        e.push_back({"logp.npy", buildNpyBytesND("<f4", {n, Vi, Cmax}, logp.data(), logp.size() * 4)});
    } else if (topk) {
        if (Cmax <= 32767) {
            std::vector<int16_t> idx16(top_idx.begin(), top_idx.end());
            e.push_back({"idx.npy", buildNpyBytesND("<i2", {n, Vi, K}, idx16.data(), idx16.size() * 2)});
        } else {
            e.push_back({"idx.npy", buildNpyBytesND("<i4", {n, Vi, K}, top_idx.data(), top_idx.size() * 4)});
        }
        e.push_back({"val.npy", buildNpyBytesND("<f2", {n, Vi, K}, top_val.data(), top_val.size() * 2)});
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
    {
        std::vector<double> lp(V * static_cast<size_t>(Cmax), -std::numeric_limits<double>::infinity());
        for (size_t v = 0; v < V; v++) {
            const int32_t C = mf.vars[v].n_classes;
            for (int32_t c = 0; c < C; c++)
                lp[v * static_cast<size_t>(Cmax) + static_cast<size_t>(c)] =
                    mf.fitted[v] ? mf.templates[v].log_prior(c) : -std::log(static_cast<double>(C));
        }
        e.push_back({"log_prior.npy", buildNpyBytesND("<f8", {Vi, Cmax}, lp.data(), lp.size() * 8)});
        std::vector<int32_t> fitted(mf.fitted.begin(), mf.fitted.end());
        e.push_back({"fitted.npy", buildNpyBytesND("<i4", {Vi}, fitted.data(), fitted.size() * 4)});
    }
    e.push_back({"traces.npy", buildNpyBytesND("<i4", {n}, ds.traces.data(), ds.traces.size() * 4)});
    QJsonObject meta;
    meta["format"] = "trs-ta-posteriors";
    meta["version"] = 1;
    meta["kind"] = QString::fromStdString(step.format);
    if (topk) meta["topk"] = K;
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
            const size_t at = static_cast<size_t>(t) * V + v;
            if (truth_out[at] < 0) continue;
            ok += hit[at];
            lps += std::max(-30.0, static_cast<double>(lp_true[at])) / std::log(2.0);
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

namespace ta {

bool runEvaluate(const EvaluateStep& step, const RunSettings& rs, const Progress& progress, const Log& log,
                 std::string& err) {
    if (step.posteriors.empty()) { err = "Give --posteriors (from ta attack)."; return false; }
    NpzFile f;
    if (!readNpz(step.posteriors, f, err)) return false;
    if (f.meta.value("format").toString() != "trs-ta-posteriors") { err = step.posteriors + ": not a trs-cli posteriors file"; return false; }
    std::vector<double> d;
    std::vector<int64_t> shape, truth64, tshape, fit64, fshape;
    std::vector<float> logp;
    int64_t n = 0, V = 0, Cmax = 0;
    const QString kind = f.meta.value("kind").toString();
    if (kind == "topk") { err = "evaluate needs dense posteriors (attack with --format logpmf)"; return false; }
    if (kind == "llr") {
        if (!getArray(f, "llr", d, shape, err)) return false;
        n = shape[0]; V = shape[1]; Cmax = 2;
        logp.resize(static_cast<size_t>(n * V * 2));
        for (size_t i = 0; i < d.size(); i++) {   // log p1 − log p0 → normalised pair
            const double l = d[i];
            logp[i * 2 + 1] = static_cast<float>(-std::log1p(std::exp(-l)));
            logp[i * 2] = static_cast<float>(-std::log1p(std::exp(l)));
        }
    } else {
        if (!getArray(f, kind == "prob" ? "prob" : "logp", d, shape, err)) return false;
        if (shape.size() != 3) { err = "posteriors: expected (traces, variables, classes)"; return false; }
        n = shape[0]; V = shape[1]; Cmax = shape[2];
        logp.resize(d.size());
        for (size_t i = 0; i < d.size(); i++) logp[i] = static_cast<float>(kind == "prob" ? std::log(d[i]) : d[i]);
    }
    if (!getArray(f, "truth", truth64, tshape, err)) return false;
    std::vector<int32_t> truth(truth64.begin(), truth64.end());
    std::vector<double> lprior;
    std::vector<int64_t> pshape;
    getArray(f, "log_prior", lprior, pshape, err);
    getArray(f, "fitted", fit64, fshape, err);
    const QJsonArray vars = f.meta.value("variables").toArray();
    if (vars.size() != V) { err = "posteriors: variables don't match"; return false; }
    std::vector<std::string> names(static_cast<size_t>(V));
    std::vector<int32_t> C(static_cast<size_t>(V));
    for (int64_t v = 0; v < V; v++) {
        names[static_cast<size_t>(v)] = vars[static_cast<int>(v)].toObject().value("name").toString().toStdString();
        C[static_cast<size_t>(v)] = vars[static_cast<int>(v)].toObject().value("n_classes").toInt();
    }
    bool any_truth = false;
    for (int32_t y : truth) any_truth = any_truth || y >= 0;
    if (!any_truth) { err = "The posteriors have no true classes (the attack traces had no labels)."; return false; }

    // Per variable
    std::vector<VarMetrics> vm(static_cast<size_t>(V));
    std::vector<uint8_t> constant(static_cast<size_t>(V), 0);
    for (int64_t v = 0; v < V; v++) {
        std::vector<double> pr;
        if (!lprior.empty()) pr.assign(lprior.begin() + v * Cmax, lprior.begin() + v * Cmax + C[static_cast<size_t>(v)]);
        else pr.assign(static_cast<size_t>(C[static_cast<size_t>(v)]), -std::log(static_cast<double>(C[static_cast<size_t>(v)])));
        vm[static_cast<size_t>(v)] = evalVariable(logp.data() + v * Cmax, n, V * Cmax, C[static_cast<size_t>(v)],
                                                 truth.data() + v, V, pr);
        int32_t first = -1;
        bool same = true;
        int64_t k = 0;
        for (int64_t t = 0; t < n; t++) {
            const int32_t y = truth[static_cast<size_t>(t * V + v)];
            if (y < 0) continue;
            if (first < 0) first = y;
            same = same && y == first;
            k++;
        }
        constant[static_cast<size_t>(v)] = k >= 2 && same;
    }

    // Groups of variables
    struct Group { std::string name; std::vector<int64_t> vars; };
    std::vector<Group> groups;
    auto bitIndex = [](const std::string& name, std::string& src) -> int64_t {
        const auto dot = name.rfind(".b");
        if (dot == std::string::npos) return -1;
        char* end = nullptr;
        const long long i = std::strtoll(name.c_str() + dot + 2, &end, 10);
        if (!end || *end) return -1;
        src = name.substr(0, dot);
        return i;
    };
    bool have_bits = false;
    for (const std::string& nm : names) { std::string src; have_bits = have_bits || bitIndex(nm, src) >= 0; }
    std::vector<std::string> kinds;
    {
        std::string g = step.groups, item;
        std::stringstream ss(g);
        while (std::getline(ss, item, ',')) {
            if (item == "auto") {
                if (have_bits) kinds.push_back("words");
                kinds.push_back("all");
            } else kinds.push_back(item);
        }
    }
    for (const std::string& kname : kinds) {
        if (kname == "all") {
            Group g{"all", {}};
            for (int64_t v = 0; v < V; v++) if (!constant[static_cast<size_t>(v)]) g.vars.push_back(v);
            groups.push_back(g);
            continue;
        }
        const int64_t width = kname == "words" ? 32 : 8;
        std::map<std::pair<std::string, int64_t>, Group> by;
        for (int64_t v = 0; v < V; v++) {
            std::string src;
            const int64_t b = bitIndex(names[static_cast<size_t>(v)], src);
            if (b < 0 || constant[static_cast<size_t>(v)]) continue;
            auto& g = by[{src, b / width}];
            g.name = src + (width == 32 ? ".w" : ".B") + std::to_string(b / width);
            g.vars.push_back(v);
        }
        for (auto& kv : by) groups.push_back(kv.second);
    }

    struct GroupResult { std::string name; size_t nvars; double bits; std::vector<RankBounds> ranks; };
    std::vector<GroupResult> gres;
    int64_t done = 0, total = static_cast<int64_t>(groups.size()) * n;
    for (const Group& g : groups) {
        if (g.vars.empty()) continue;
        double bits = 0;
        for (int64_t v : g.vars) bits += std::log2(static_cast<double>(C[static_cast<size_t>(v)]));
        GroupResult r{g.name, g.vars.size(), bits, {}};
        for (int64_t t = 0; t < n; t++, done++) {
            std::vector<const float*> lp;
            std::vector<int32_t> cs, tr;
            bool known = true;
            for (int64_t v : g.vars) {
                const int32_t y = truth[static_cast<size_t>(t * V + v)];
                if (y < 0) { known = false; break; }
                lp.push_back(logp.data() + (t * V + v) * Cmax);
                cs.push_back(C[static_cast<size_t>(v)]);
                tr.push_back(y);
            }
            if (known) r.ranks.push_back(groupRank(lp, cs, tr, step.bins));
            if (progress && done % 64 == 0 && !progress("group ranks", done, total)) { err = "Cancelled."; return false; }
        }
        gres.push_back(std::move(r));
    }
    if (progress) progress("group ranks", total, total);

    // Report
    double acc = 0, ge = 0, pi = 0;
    int counted = 0;
    std::vector<int64_t> order;
    for (int64_t v = 0; v < V; v++) {
        if (constant[static_cast<size_t>(v)] || vm[static_cast<size_t>(v)].n == 0) continue;
        acc += vm[static_cast<size_t>(v)].accuracy;
        ge += vm[static_cast<size_t>(v)].ge;
        pi += vm[static_cast<size_t>(v)].pi;
        counted++;
        order.push_back(v);
    }
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        return vm[static_cast<size_t>(a)].pi > vm[static_cast<size_t>(b)].pi;
    });
    log("traces " + std::to_string(n) + ", variables " + std::to_string(counted)
        + (counted < V ? " (" + std::to_string(V - counted) + " constant, left out)" : ""));
    log("mean accuracy " + fmt("%.4f", counted ? acc / counted : 0) + ", mean GE " + fmt("%.3f", counted ? ge / counted : 0)
        + " bits, perceived information " + fmt("%.3f", pi) + " bits per trace in total");
    log("strongest variables (accuracy [95 % interval], GE, PI):");
    for (size_t i = 0; i < std::min<size_t>(order.size(), 10); i++) {
        const VarMetrics& m = vm[static_cast<size_t>(order[i])];
        log("  " + names[static_cast<size_t>(order[i])] + fmt("  %.4f [%.4f, ", m.accuracy, m.wilson_lo)
            + fmt("%.4f]  GE %.3f", m.wilson_hi, m.ge) + fmt("  PI %.4f", m.pi));
    }
    auto median = [](std::vector<double> v) {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    for (const GroupResult& g : gres) {
        std::vector<double> est;
        for (const RankBounds& r : g.ranks) est.push_back(r.est);
        if (est.empty()) continue;
        const auto [mn, mx] = std::minmax_element(est.begin(), est.end());
        log("rank " + g.name + " (" + std::to_string(g.nvars) + " variables, log2 rank of the truth): median "
            + fmt("%.1f", median(est)) + fmt(", best %.1f, worst %.1f", *mn, *mx) + fmt(" (of %.0f bits)", g.bits));
    }

    if (!step.report.empty()) {
        QJsonObject rep;
        rep["posteriors"] = QString::fromStdString(step.posteriors);
        rep["traces"] = static_cast<double>(n);
        QJsonArray jv;
        for (int64_t v = 0; v < V; v++) {
            const VarMetrics& m = vm[static_cast<size_t>(v)];
            QJsonObject o;
            o["name"] = QString::fromStdString(names[static_cast<size_t>(v)]);
            o["n"] = static_cast<double>(m.n);
            o["constant"] = constant[static_cast<size_t>(v)] != 0;
            o["fitted"] = fit64.empty() ? true : fit64[static_cast<size_t>(v)] != 0;
            o["accuracy"] = m.accuracy;
            o["accuracy_lo"] = m.wilson_lo;
            o["accuracy_hi"] = m.wilson_hi;
            o["top5"] = m.top5;
            o["mean_rank"] = m.mean_rank;
            o["ge"] = m.ge;
            o["mean_log2p"] = m.mean_log2p;
            o["pi"] = m.pi;
            o["clamped"] = static_cast<double>(m.clamped);
            jv.append(o);
        }
        rep["variables"] = jv;
        QJsonArray jg;
        for (const GroupResult& g : gres) {
            QJsonObject o;
            o["name"] = QString::fromStdString(g.name);
            o["n_variables"] = static_cast<double>(g.nvars);
            QJsonArray lo, est, hi;
            for (const RankBounds& r : g.ranks) { lo.append(r.lo); est.append(r.est); hi.append(r.hi); }
            o["log2_rank_lo"] = lo;
            o["log2_rank"] = est;
            o["log2_rank_hi"] = hi;
            jg.append(o);
        }
        rep["groups"] = jg;
        QFile out(QString::fromStdString(step.report));
        if (!out.open(QIODevice::WriteOnly | QIODevice::Text)) { err = "Cannot write " + step.report; return false; }
        out.write(QJsonDocument(rep).toJson(QJsonDocument::Indented));
    }
    (void)rs;
    return true;
}

}  // namespace ta

namespace ta {

namespace {

// Dense posteriors as natural logs: (n, V, Cmax), with the class counts.
bool readDense(const std::string& path, std::vector<float>& logp, int64_t& n, int64_t& V, int64_t& Cmax,
               std::vector<int32_t>& truth, std::vector<int32_t>& C, NpzFile& f, std::string& err) {
    if (!readNpz(path, f, err)) return false;
    if (f.meta.value("format").toString() != "trs-ta-posteriors") { err = path + ": not a trs-cli posteriors file"; return false; }
    const QString kind = f.meta.value("kind").toString();
    std::vector<double> d;
    std::vector<int64_t> shape, t64, tsh;
    if (kind == "llr") {
        if (!getArray(f, "llr", d, shape, err)) return false;
        n = shape[0]; V = shape[1]; Cmax = 2;
        logp.resize(static_cast<size_t>(n * V * 2));
        for (size_t i = 0; i < d.size(); i++) {
            logp[i * 2 + 1] = static_cast<float>(-std::log1p(std::exp(-d[i])));
            logp[i * 2] = static_cast<float>(-std::log1p(std::exp(d[i])));
        }
    } else if (kind == "logpmf" || kind == "prob") {
        if (!getArray(f, kind == "prob" ? "prob" : "logp", d, shape, err) || shape.size() != 3) return false;
        n = shape[0]; V = shape[1]; Cmax = shape[2];
        logp.resize(d.size());
        for (size_t i = 0; i < d.size(); i++) logp[i] = static_cast<float>(kind == "prob" ? std::log(d[i]) : d[i]);
    } else {
        err = path + ": needs dense posteriors (logpmf, prob or llr)";
        return false;
    }
    if (!getArray(f, "truth", t64, tsh, err)) return false;
    truth.assign(t64.begin(), t64.end());
    const QJsonArray vars = f.meta.value("variables").toArray();
    C.resize(static_cast<size_t>(V));
    for (int64_t v = 0; v < V; v++) C[static_cast<size_t>(v)] = vars[static_cast<int>(v)].toObject().value("n_classes").toInt();
    return true;
}

// Mean negative log2-likelihood of the truth with logp scaled by 1/T.
double nllAt(const std::vector<float>& logp, int64_t n, int64_t V, int64_t Cmax, const std::vector<int32_t>& truth,
             const std::vector<int32_t>& C, const std::vector<int64_t>& vars, double T) {
    double sum = 0;
    int64_t k = 0;
    for (int64_t v : vars)
        for (int64_t t = 0; t < n; t++) {
            const int32_t y = truth[static_cast<size_t>(t * V + v)];
            if (y < 0) continue;
            const float* p = logp.data() + (t * V + v) * Cmax;
            double m = -1e300;
            for (int32_t c = 0; c < C[static_cast<size_t>(v)]; c++) if (std::isfinite(p[c])) m = std::max(m, p[c] / T);
            double s = 0;
            for (int32_t c = 0; c < C[static_cast<size_t>(v)]; c++) if (std::isfinite(p[c])) s += std::exp(p[c] / T - m);
            const double ly = std::isfinite(p[y]) ? p[y] / T - m - std::log(s) : -27.6;
            sum -= std::max(-27.6, ly);
            k++;
        }
    return k ? sum / static_cast<double>(k) / std::log(2.0) : 0;
}

double bestTemperature(const std::function<double(double)>& nll) {
    double a = std::log(0.05), b = std::log(20.0);
    const double g = (std::sqrt(5.0) - 1) / 2;
    double c = b - g * (b - a), d = a + g * (b - a);
    double fc = nll(std::exp(c)), fd = nll(std::exp(d));
    for (int i = 0; i < 60; i++) {
        if (fc < fd) { b = d; d = c; fd = fc; c = b - g * (b - a); fc = nll(std::exp(c)); }
        else { a = c; c = d; fc = fd; d = a + g * (b - a); fd = nll(std::exp(d)); }
    }
    return std::exp((a + b) / 2);
}

}  // namespace

bool runCalibrate(const CalibrateStep& step, const RunSettings& rs, const Progress& progress, const Log& log,
                  std::string& err) {
#ifdef _OPENMP
    omp_set_num_threads(rs.threads);
#endif
    if (step.posteriors.empty() || step.model.empty() || step.out.empty()) {
        err = "Give --posteriors (validation traces), --model and --out.";
        return false;
    }
    std::vector<float> logp;
    int64_t n = 0, V = 0, Cmax = 0;
    std::vector<int32_t> truth, C;
    NpzFile f;
    if (!readDense(step.posteriors, logp, n, V, Cmax, truth, C, f, err)) return false;
    ModelFile mf;
    if (!loadModel(step.model, mf, err)) return false;
    if (static_cast<int64_t>(mf.vars.size()) != V) { err = "the posteriors aren't from this model"; return false; }
    std::vector<double> T(static_cast<size_t>(V), 1.0);
    double before = 0, after = 0;
    int counted = 0;
    if (step.global) {
        std::vector<int64_t> all;
        for (int64_t v = 0; v < V; v++) if (mf.fitted[static_cast<size_t>(v)]) all.push_back(v);
        const double t = bestTemperature([&](double x) { return nllAt(logp, n, V, Cmax, truth, C, all, x); });
        std::fill(T.begin(), T.end(), t);
        before = nllAt(logp, n, V, Cmax, truth, C, all, 1.0);
        after = nllAt(logp, n, V, Cmax, truth, C, all, t);
        counted = 1;
        log("one temperature for all variables: " + fmt("%.3f", t));
    } else {
        #pragma omp parallel for schedule(dynamic) reduction(+ : before, after, counted)
        for (int64_t v = 0; v < V; v++) {
            if (!mf.fitted[static_cast<size_t>(v)]) continue;
            const std::vector<int64_t> one{v};
            T[static_cast<size_t>(v)] = bestTemperature([&](double x) { return nllAt(logp, n, V, Cmax, truth, C, one, x); });
            before += nllAt(logp, n, V, Cmax, truth, C, one, 1.0);
            after += nllAt(logp, n, V, Cmax, truth, C, one, T[static_cast<size_t>(v)]);
            counted++;
        }
        if (progress) progress("calibrating", V, V);
    }
    for (int64_t v = 0; v < V; v++)
        if (mf.fitted[static_cast<size_t>(v)]) mf.templates[static_cast<size_t>(v)].temperature *= T[static_cast<size_t>(v)];
    log("mean −log2 p(true) on the validation traces: " + fmt("%.4f", counted ? before / counted : 0) + " → "
        + fmt("%.4f", counted ? after / counted : 0) + " bits");
    mf.meta["calibrated_on"] = QString::fromStdString(step.posteriors);
    return saveModel(step.out, mf, err);
}

bool runCrossfit(const CrossfitStep& step, const RunSettings& rs, const Progress& progress, const Log& log,
                 std::string& err) {
    if (step.out.empty()) { err = "Give --out, the posteriors file to write."; return false; }
    // The traces the folds share out: the profile's data after its filters.
    Dataset ds;
    if (!openDataset(step.profile.data, ds, err)) return false;
    const std::vector<int32_t> all = ds.traces;
    ds = Dataset{};
    const int64_t n = static_cast<int64_t>(all.size());
    if (n < 2 * step.folds) { err = "Too few traces for " + std::to_string(step.folds) + " folds."; return false; }
    std::string stem = step.out;
    if (stem.size() > 4 && stem.compare(stem.size() - 4, 4, ".npz") == 0) stem.resize(stem.size() - 4);
    struct Part { std::vector<float> logp; std::vector<int64_t> truth; std::vector<int32_t> traces; int64_t C = 0, V = 0; };
    std::vector<Part> parts;
    QJsonObject first_meta;
    for (int k = 0; k < step.folds; k++) {
        const int64_t lo = n * k / step.folds, hi = n * (k + 1) / step.folds;
        ProfileStep p = step.profile;
        p.data.explicit_traces.clear();
        for (int64_t i = 0; i < n; i++) if (i < lo || i >= hi) p.data.explicit_traces.push_back(all[static_cast<size_t>(i)]);
        p.data.traces.clear();
        p.data.shuffle_seed = -1;
        p.model = stem + ".fold" + std::to_string(k) + ".model.npz";
        log("== fold " + std::to_string(k + 1) + " of " + std::to_string(step.folds) + ": profile on "
            + std::to_string(p.data.explicit_traces.size()) + ", attack " + std::to_string(hi - lo));
        if (!runProfile(p, rs, progress, log, err)) return false;
        AttackStep a;
        a.data = step.profile.data;
        a.data.chain.clear();
        a.data.window.clear();
        a.data.traces.clear();
        a.data.shuffle_seed = -1;
        a.data.explicit_traces.assign(all.begin() + lo, all.begin() + hi);
        a.model = p.model;
        a.format = "logpmf";
        a.out = stem + ".fold" + std::to_string(k) + ".post.npz";
        if (!runAttack(a, rs, progress, log, err)) return false;
        NpzFile f;
        if (!readNpz(a.out, f, err)) return false;
        Part part;
        std::vector<double> d;
        std::vector<int64_t> sh, sh2, tr;
        if (!getArray(f, "logp", d, sh, err) || !getArray(f, "truth", part.truth, sh2, err) || !getArray(f, "traces", tr, sh2, err))
            return false;
        part.logp.assign(d.begin(), d.end());
        part.traces.assign(tr.begin(), tr.end());
        part.V = sh[1];
        part.C = sh[2];
        if (k == 0) first_meta = f.meta;
        parts.push_back(std::move(part));
        QFile::remove(QString::fromStdString(a.out));
    }
    // One file, the traces in the order they were given.
    const int64_t V = parts[0].V;
    int64_t C = 0;
    for (const Part& p : parts) {
        if (p.V != V) { err = "the folds' models have different variables"; return false; }
        C = std::max(C, p.C);
    }
    std::vector<float> logp;
    std::vector<int32_t> truth, traces;
    for (const Part& p : parts) {
        const int64_t m = static_cast<int64_t>(p.traces.size());
        for (int64_t t = 0; t < m; t++)
            for (int64_t v = 0; v < V; v++)
                for (int64_t c = 0; c < C; c++)
                    logp.push_back(c < p.C ? p.logp[static_cast<size_t>((t * V + v) * p.C + c)] : -std::numeric_limits<float>::infinity());
        truth.insert(truth.end(), p.truth.begin(), p.truth.end());
        traces.insert(traces.end(), p.traces.begin(), p.traces.end());
    }
    const int64_t N = static_cast<int64_t>(traces.size());
    NpzEntries e;
    if (step.format == "logpmf") {
        e.push_back({"logp.npy", buildNpyBytesND("<f4", {N, V, C}, logp.data(), logp.size() * 4)});
    } else if (step.format == "prob") {
        std::vector<double> pr(logp.size());
        for (size_t i = 0; i < pr.size(); i++) pr[i] = std::exp(static_cast<double>(logp[i]));
        e.push_back({"prob.npy", buildNpyBytesND("<f8", {N, V, C}, pr.data(), pr.size() * 8)});
    } else {
        if (C != 2) { err = "--format llr needs two-class variables only"; return false; }
        std::vector<float> llr(static_cast<size_t>(N * V));
        for (size_t i = 0; i < llr.size(); i++) llr[i] = logp[i * 2 + 1] - logp[i * 2];
        e.push_back({"llr.npy", buildNpyBytesND("<f4", {N, V}, llr.data(), llr.size() * 4)});
    }
    e.push_back({"truth.npy", buildNpyBytesND("<i4", {N, V}, truth.data(), truth.size() * 4)});
    e.push_back({"traces.npy", buildNpyBytesND("<i4", {N}, traces.data(), traces.size() * 4)});
    QJsonObject meta = first_meta;
    meta["kind"] = QString::fromStdString(step.format);
    meta["crossfit_folds"] = step.folds;
    meta.remove("model");
    addMeta(e, meta);
    if (!writeNpz(step.out, e, err)) return false;
    log("wrote " + step.out + ": " + std::to_string(N) + " traces, each scored by the model of the folds without it");
    return true;
}

}  // namespace ta
