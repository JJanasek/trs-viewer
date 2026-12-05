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
    m["shift_source"] = QString::fromStdString(ds.shift_source);
    m["shifts_hash"] = QString::fromStdString(shiftsHash(ds.shifts));
    return m;
}

// The labels' memory (classes and a copy while packing), before building them.
bool labelsFit(const std::vector<std::string>& targets, const Dataset& ds, int64_t budget, std::string& err) {
    VariableSet probe;
    std::string e;
    if (!describeVariables(targets, ds.file->header(), probe, e)) return true;   // python: known only once built
    const int64_t need = static_cast<int64_t>(ds.traces.size()) * static_cast<int64_t>(probe.vars.size()) * 2 * 2;
    if (need > budget) {
        err = "The labels of " + std::to_string(ds.traces.size()) + " traces × " + std::to_string(probe.vars.size())
            + " variables need " + formatBytes(need) + ", more than the memory budget of " + formatBytes(budget) + ".";
        return false;
    }
    return true;
}

const char* const kNarrowAdvice = ". Narrow --window, use fewer targets, or raise --mem.";

void setThreads(int n) {
#ifdef _OPENMP
    omp_set_num_threads(n);
#else
    (void)n;
#endif
}

// False, with the message, when `need` bytes for `what` exceed the budget.
bool fitsBudget(int64_t need, int64_t budget, const std::string& what, const std::string& advice,
                std::string& err) {
    if (need <= budget) return true;
    err = "The " + what + " need " + formatBytes(need) + ", more than the memory budget of "
        + formatBytes(budget) + advice;
    return false;
}

// The progress callback of one stage, reported under `name`.
std::function<bool(int64_t, int64_t)> stage(const Progress& progress, const char* name) {
    return [&progress, name](int64_t d, int64_t t) { return !progress || progress(name, d, t); };
}

// The data opened (with each target's window in it, `range`) and the targets'
// labels built, within the run's budget.
bool openLabelled(const DataSpec& spec, const std::vector<std::string>& targets, int64_t budget,
                  Dataset& ds, std::vector<std::pair<int64_t, int64_t>>& range, VariableSet& vs, std::string& err) {
    return openDatasetFor(spec, targets, ds, range, err) && labelsFit(targets, ds, budget, err)
        && buildVariables(targets, *ds.file, ds.traces, vs, err);
}

int64_t jsonInt(const QJsonObject& o, const char* key) {
    return static_cast<int64_t>(o.value(key).toDouble());
}

void logDrops(const Log& log, const DropCounts& d) {
    if (d.total()) log("left out while reading: " + d.describe());
}

std::string fmt(const char* f, double a, double b = 0, double c = 0) {
    char buf[160];
    std::snprintf(buf, sizeof buf, f, a, b, c);
    return buf;
}

}  // namespace

bool runPoi(const PoiStep& step, const RunSettings& rs, const Progress& progress, const Log& log,
            std::string& err) {
    setThreads(rs.threads);
    if (step.targets.empty()) { err = "Give at least one --target."; return false; }
    const int64_t budget = memBudget(rs);
    Dataset ds;
    std::vector<std::pair<int64_t, int64_t>> range;   // per target: its window in the dataset
    VariableSet vs;
    if (!openLabelled(step.data, step.targets, budget, ds, range, vs, err)) return false;

    const int64_t need = ClassStats::bytes(vs.vars, ds.L);
    log("traces " + std::to_string(ds.traces.size()) + ", samples " + std::to_string(ds.L)
        + ", variables " + std::to_string(vs.vars.size()) + ", statistics " + formatBytes(need)
        + (ds.dropped_require || ds.dropped_shift
               ? " (left out: " + std::to_string(ds.dropped_require) + " by --require, "
                     + std::to_string(ds.dropped_shift) + " without a shift)"
               : ""));
    if (!fitsBudget(need, budget, "statistics", kNarrowAdvice, err)) return false;

    const QJsonObject ident = statsIdentity(step, ds, vs);
    // Not compared when merging: each variable's window, and whether sample i is raw sample first_sample + i.
    QJsonObject extra;
    {
        QJsonArray ranges;
        for (const Variable& v : vs.vars) {
            const auto& r = range[static_cast<size_t>(v.spec)];
            ranges.append(QJsonArray{static_cast<double>(r.first), static_cast<double>(r.second)});
        }
        extra["var_ranges"] = ranges;
        extra["keeps_positions"] = keepsSamplePositions(ds.pipeline);
    }
    ClassStats st(vs.vars, ds.L);
    DropCounts drops;
    if (!accumulate(ds, vs, st, budget - need,
                    stage(progress, "reading traces"), drops, err))
        return false;
    logDrops(log, drops);
    if (!step.stats_in.empty()) {
        ClassStats old;
        QJsonObject old_meta;
        if (!loadStats(step.stats_in, old, old_meta, err)) return false;
        // The shifts by their values when both files say them (the GUI's come from no file),
        // else by the file they came from.
        const bool by_hash = old_meta.contains("shifts_hash");
        for (const char* key : {"variables", "first_sample", "raw_ns", "samples", "pipeline", "shifts",
                                by_hash ? "shifts_hash" : "shift_source"})
            if (old_meta.value(key) != ident.value(key)) {
                err = step.stats_in + ": made with a different " + key + " than this run.";
                return false;
            }
        if (!st.merge(old, err)) return false;
        log("merged " + std::to_string(old.total()) + " traces from " + step.stats_in);
    }
    if (!step.stats_out.empty()) {
        QJsonObject m = ident;
        for (auto it = extra.begin(); it != extra.end(); ++it) m[it.key()] = it.value();
        m["traces"] = static_cast<double>(st.total());
        if (!saveStats(step.stats_out, st, m, err)) return false;
    }

    const size_t V = vs.vars.size();
    NpzEntries out;
    QJsonObject meta = ident;
    for (auto it = extra.begin(); it != extra.end(); ++it) meta[it.key()] = it.value();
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
            const auto& r = range[static_cast<size_t>(vs.vars[v].spec)];
            keepRange(s, r.first, r.second);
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
        out.push_back({"score_" + mn + ".npy", buildNpy("<f4", {static_cast<int64_t>(V), ds.L}, scores.data(), scores.size() * 4)});
        out.push_back({"pois_" + mn + ".npy", buildNpy("<i4", {static_cast<int64_t>(V), step.k}, pois.data(), pois.size() * 4)});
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

void gather(const float* row, const std::vector<int32_t>& idx, std::vector<float>& out) {
    out.resize(idx.size());
    for (size_t i = 0; i < idx.size(); i++) out[i] = row[idx[i]];
}

// The model's pipeline, from its Chain steps.
bool modelPipeline(const QJsonObject& mm, std::vector<std::shared_ptr<ITransform>>& out, std::string& err) {
    std::vector<ChainStep> steps;
    for (const QJsonValue& j : mm.value("pipeline").toArray()) {
        ChainStep s;
        QString qerr;
        if (!chainStepFromJson(j.toObject(), s, qerr)) { err = "model pipeline: " + qerr.toStdString(); return false; }
        steps.push_back(std::move(s));
    }
    return pipelineFromSteps(steps, "model pipeline", out, err);
}

}  // namespace

bool runProfile(const ProfileStep& step, const RunSettings& rs, const Progress& progress, const Log& log,
                std::string& err) {
    setThreads(rs.threads);
    if (step.targets.empty()) { err = "Give at least one --target."; return false; }
    if (step.model.empty()) { err = "Give --model, the file to write."; return false; }
    const int64_t budget = memBudget(rs);
    Dataset ds;
    std::vector<std::pair<int64_t, int64_t>> range;   // per target: its window in the dataset
    VariableSet vs;
    if (!openLabelled(step.data, step.targets, budget, ds, range, vs, err)) return false;
    const size_t V = vs.vars.size();
    const int64_t n = static_cast<int64_t>(ds.traces.size());
    if (step.linear && step.fit.perClass()) { err = "a linear model has one noise covariance; leave --cov pooled"; return false; }
    if (step.linear)
        for (const Variable& v : vs.vars)
            if (!v.numeric) {
                err = v.name + ": a linear model needs values (bits, byte, lowK, value targets); HW and Python classes have none";
                return false;
            }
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
    DropCounts drops;

    // Pass 1: statistics → each variable's points.
    std::vector<std::vector<int32_t>> pois(V);
    int auto_pre_k = 0;
    if (step.linear) {
        if (step.fit.reduce != Reduce::Samples) { err = "a linear model works on the points themselves (--reduce samples)"; return false; }
        if (step.poi_given && step.poi != PoiMethod::R2) { err = "a linear model picks its points by R² (--poi r2)"; return false; }
        const int64_t need = LinearStats::bytes(vs.vars, step.basis, step.basis_bits, ds.L);
        log("profiling a linear model (" + std::string(basisName(step.basis)) + " basis) on " + std::to_string(n)
            + " traces, " + std::to_string(ds.L) + " samples, " + std::to_string(V) + " variables");
        if (!fitsBudget(need, budget, "regression statistics", kNarrowAdvice, err)) return false;
        LinearStats st(vs.vars, step.basis, step.basis_bits, ds.L);
        if (!accumulateLinear(ds, vs, st, budget - need,
                              stage(progress, "pass 1 (regression)"), drops, err))
            return false;
        for (size_t v = 0; v < V; v++) {
            std::vector<float> r2 = st.r2(v);
            const auto& r = range[static_cast<size_t>(vs.vars[v].spec)];
            keepRange(r2, r.first, r.second);
            pois[v] = topK(r2, step.k, step.min_dist);
        }
    } else {
        const int64_t need = ClassStats::bytes(vs.vars, ds.L);
        log("profiling on " + std::to_string(n) + " traces, " + std::to_string(ds.L) + " samples, "
            + std::to_string(V) + " variables");
        if (!fitsBudget(need, budget, "statistics", kNarrowAdvice, err)) return false;
        ClassStats st(vs.vars, ds.L);
        if (!accumulate(ds, vs, st, budget - need,
                        stage(progress, "pass 1 (statistics)"), drops, err))
            return false;
        for (size_t v = 0; v < V; v++) {
            int P = step.k;
            if (step.fit.reduce != Reduce::Samples) {
                // Enough degrees of freedom for a P×P scatter: about 10 traces per point.
                const int64_t dof = st.total() - vs.vars[v].n_classes;
                P = step.pre_k > 0 ? step.pre_k : static_cast<int>(std::max<int64_t>(step.k, std::min<int64_t>(dof / 10, 200)));
                auto_pre_k = std::max(auto_pre_k, step.pre_k > 0 ? 0 : P);
            }
            std::vector<float> s;
            if (!scoreVariable(st, v, step.poi, step.fit.min_class_count, vs.vars[v].class_value, s, err)) {
                err = vs.vars[v].name + ": " + err;
                return false;
            }
            const auto& r = range[static_cast<size_t>(vs.vars[v].spec)];
            keepRange(s, r.first, r.second);
            pois[v] = topK(s, P, step.min_dist);
        }
        if (auto_pre_k) log("pre-k (points before " + std::string(reduceName(step.fit.reduce)) + "): " + std::to_string(auto_pre_k));
    }

    // Pass 2: class sums and scatter at the points → templates.
    const int64_t need2 = PoiGram::bytes(vs.vars, pois, step.fit.perClass());
    if (need2 > budget) {
        err = "The templates' statistics need " + formatBytes(need2) + "; lower --pre-k or --k, or raise --mem.";
        return false;
    }
    PoiGram gram(vs.vars, pois, step.fit.perClass());
    DropCounts drops2;
    if (!accumulatePois(ds, vs, gram, budget - need2,
                        stage(progress, "pass 2 (templates)"), drops2, err))
        return false;
    logDrops(log, drops);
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
    std::map<std::string, int> notes;
    for (size_t v = 0; v < V; v++) {
        if (mf.fitted[v]) {
            fitted++;
            if (mf.templates[v].jitter_steps) jitter++;
            if (!mf.templates[v].note.empty()) notes[mf.templates[v].note]++;
        } else {
            log("  not templated: " + vs.vars[v].name + " (" + why[v] + ")");
        }
    }
    for (const auto& [note, count] : notes) log("  " + std::to_string(count) + " variables: " + note);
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
    meta["shift_source"] = QString::fromStdString(ds.shift_source);
    meta["model_kind"] = step.linear ? "linear" : "gaussian_pooled";
    if (step.linear) {
        meta["basis"] = basisName(step.basis);
        meta["basis_bits"] = step.basis_bits;
    }
    QJsonObject poi;
    poi["method"] = step.linear ? "r2" : poiMethodName(step.poi);
    poi["k"] = step.k;
    poi["min_dist"] = step.min_dist;
    poi["pre_k"] = step.pre_k > 0 ? step.pre_k : auto_pre_k;
    meta["poi"] = poi;
    QJsonObject fit;
    fit["reduce"] = reduceName(step.fit.reduce);
    fit["dims"] = step.fit.dims;
    fit["shrink"] = QString::fromStdString(step.fit.shrink);
    fit["ridge"] = step.fit.ridge;
    fit["beta_ridge"] = step.fit.beta_ridge;
    fit["prior"] = QString::fromStdString(step.fit.prior);
    fit["min_class_count"] = step.fit.min_class_count;
    fit["missing"] = QString::fromStdString(step.fit.missing);
    fit["cov"] = QString::fromStdString(covName(step.fit.cov_pooled));
    meta["fit"] = fit;
    QJsonObject prof;
    prof["files"] = strings(step.data.files);
    prof["traces"] = QString::fromStdString(step.data.traces);
    prof["shuffle"] = static_cast<double>(step.data.shuffle_seed);
    prof["split_file"] = QString::fromStdString(step.data.split_file);
    prof["require"] = QString::fromStdString(step.data.require);
    prof["n"] = static_cast<double>(n);
    prof["dropped"] = QString::fromStdString(drops.describe());
    prof["null_labels"] = static_cast<double>(step.null_seed);
    meta["profile"] = prof;
    mf.meta = meta;
    mf.profile_traces = ds.traces;
    return saveModel(step.model, mf, err);
}

bool runAttack(const AttackStep& step, const RunSettings& rs, const Progress& progress, const Log& log,
               std::string& err) {
    setThreads(rs.threads);
    if (step.model.empty()) { err = "Give --model."; return false; }
    if (step.out.empty()) { err = "Give --out, the posteriors file to write."; return false; }
    ModelFile mf;
    if (!loadModel(step.model, mf, err)) return false;
    const QJsonObject& mm = mf.meta;
    const int64_t m_first = jsonInt(mm, "first_sample");
    const int64_t m_raw = jsonInt(mm, "raw_ns");
    const int64_t m_L = jsonInt(mm, "samples");

    DataSpec spec = step.data;
    spec.min_traces = 1;   // a model scores even a single trace
    if (!spec.chain.empty()) { err = "the pipeline comes from the model; leave --chain out"; return false; }
    if (spec.window.empty()) spec.window = std::to_string(m_first) + ":" + std::to_string(m_first + m_raw);
    if (mm.value("shifts").toBool() && spec.shifts.empty() && !step.allow_unaligned) {
        err = "the model was profiled on aligned traces (" + mm.value("shift_source").toString().toStdString()
            + "); give these traces' --shifts (or --allow-unaligned)";
        return false;
    }
    Dataset ds;
    if (!openDataset(spec, ds, err)) return false;
    if (!modelPipeline(mm, ds.pipeline, err)) return false;
    ds.L = processedCountForRaw(ds.pipeline, ds.raw_ns);
    if (ds.first_sample != m_first || ds.raw_ns != m_raw || ds.L != m_L) {
        err = "the window " + std::to_string(ds.first_sample) + ":" + std::to_string(ds.first_sample + ds.raw_ns)
            + " isn't the model's " + std::to_string(m_first) + ":" + std::to_string(m_first + m_raw)
            + "; leave --window out";
        return false;
    }
    // The model's own traces would score far too well.
    if (!mf.profile_traces.empty() && !step.allow_overlap) {
        QStringList pf, af;
        for (const QJsonValue& v : mm.value("profile").toObject().value("files").toArray()) pf << v.toString();
        for (const std::string& f : spec.files) af << QString::fromStdString(f);
        if (pf == af) {
            std::vector<uint8_t> used(static_cast<size_t>(ds.file->header().num_traces), 0);
            for (int32_t t : mf.profile_traces) if (t >= 0 && t < ds.file->header().num_traces) used[static_cast<size_t>(t)] = 1;
            int64_t overlap = 0;
            for (int32_t t : ds.traces) overlap += used[static_cast<size_t>(t)];
            if (overlap) {
                err = std::to_string(overlap) + " of these traces were used to fit the model; pick others (or --allow-overlap)";
                return false;
            }
        }
    }

    const size_t V = mf.vars.size();
    int32_t Cmax = 1;
    bool binary = true;
    for (const Variable& v : mf.vars) { Cmax = std::max(Cmax, v.n_classes); binary = binary && v.n_classes == 2; }
    if (step.format == "llr" && !binary) { err = "--format llr needs two-class variables only"; return false; }
    const int64_t n = static_cast<int64_t>(ds.traces.size());
    const bool topk = step.format == "topk";
    const int K = topk ? std::min(step.topk, Cmax) : 0;
    const int64_t per = topk ? int64_t(K) * 8 + 4 : int64_t(Cmax) * (step.format == "prob" ? 12 : 4);
    const int64_t out_bytes = n * static_cast<int64_t>(V) * (per + 12);
    const int64_t budget = memBudget(rs);
    if (!fitsBudget(out_bytes, budget, "posteriors",
                    topk ? "." : ". --format topk:K keeps only the K most likely classes.", err))
        return false;

    Posteriors P;
    P.kind = topk ? "topk" : step.format;
    P.n = n;
    P.V = static_cast<int64_t>(V);
    P.C = Cmax;
    P.K = K;
    for (const Variable& v : mf.vars) P.n_classes.push_back(v.n_classes);
    P.truth.assign(static_cast<size_t>(n) * V, -1);
    P.truth_rank.assign(P.truth.size(), -1);
    P.truth_logp.assign(P.truth.size(), 0.0f);
    P.valid.assign(static_cast<size_t>(n), 0);
    P.traces = ds.traces;
    P.log_prior.assign(V * static_cast<size_t>(Cmax), -std::numeric_limits<double>::infinity());
    for (size_t v = 0; v < V; v++) {
        P.fitted.push_back(mf.fitted[v]);
        for (int32_t c = 0; c < mf.vars[v].n_classes; c++)
            P.log_prior[v * static_cast<size_t>(Cmax) + static_cast<size_t>(c)] =
                mf.fitted[v] ? mf.templates[v].log_prior(c) : -std::log(static_cast<double>(mf.vars[v].n_classes));
    }

    // The true classes, if these traces carry the labels; matched by name and size.
    std::vector<std::string> targets;
    for (const QJsonValue& t : mm.value("targets").toArray()) targets.push_back(t.toString().toStdString());
    VariableSet truth;
    std::string terr;
    bool have_truth = buildVariables(targets, *ds.file, ds.traces, truth, terr) && truth.vars.size() == V;
    if (!have_truth && !terr.empty()) log("no true classes: " + terr);
    int64_t out_of_range = 0;
    if (have_truth) {
        for (size_t v = 0; v < V; v++)
            if (truth.vars[v].name != mf.vars[v].name) { have_truth = false; log("no true classes: the variables differ from the model's"); break; }
        if (have_truth)
            for (size_t i = 0; i < truth.classes.size(); i++) {
                const uint16_t c = truth.classes[i];
                if (c == kUnknownClass) continue;
                if (c >= mf.vars[i % V].n_classes) { out_of_range++; continue; }
                P.truth[i] = c;
            }
        if (out_of_range) log("warning: " + std::to_string(out_of_range) + " true classes are outside the model's classes (left unknown)");
    }
    if (topk) {
        P.idx.assign(static_cast<size_t>(n) * V * static_cast<size_t>(K), -1);
        P.top_logp.assign(P.idx.size(), -std::numeric_limits<float>::infinity());
        P.log_rest.assign(static_cast<size_t>(n) * V, -std::numeric_limits<float>::infinity());
    } else {
        P.logp.assign(static_cast<size_t>(n) * V * static_cast<size_t>(Cmax), -std::numeric_limits<float>::infinity());
    }
    // Rows of traces that can't be read stay the prior (and invalid).
    auto writeRow = [&](size_t t, size_t v, const double* lp) {
        const int32_t C = mf.vars[v].n_classes;
        const size_t at = t * V + v;
        const int32_t y = P.truth[at];
        if (y >= 0) {
            const double py = lp[y];
            double above = 0, ties = 0;
            for (int32_t c = 0; c < C; c++) {
                if (c == y) continue;
                if (lp[c] > py) above++;
                else if (lp[c] == py) ties++;
            }
            P.truth_rank[at] = static_cast<int32_t>(above + std::floor(ties / 2));
            P.truth_logp[at] = static_cast<float>(py);
        }
        if (!topk) {
            float* dst = P.logp.data() + at * static_cast<size_t>(Cmax);
            for (int32_t c = 0; c < C; c++) dst[c] = static_cast<float>(lp[c]);
            return;
        }
        std::vector<int32_t> order(static_cast<size_t>(C));
        for (int32_t c = 0; c < C; c++) order[static_cast<size_t>(c)] = c;
        const int k = std::min(K, C);
        std::partial_sort(order.begin(), order.begin() + k, order.end(),
                          [&](int32_t a, int32_t b) { return lp[a] > lp[b]; });
        double kept = 0;
        for (int j = 0; j < k; j++) {
            const int32_t c = order[static_cast<size_t>(j)];
            P.idx[at * static_cast<size_t>(K) + static_cast<size_t>(j)] = c;
            P.top_logp[at * static_cast<size_t>(K) + static_cast<size_t>(j)] = static_cast<float>(lp[c]);
            if (std::isfinite(lp[c])) kept += std::exp(lp[c]);
        }
        P.log_rest[at] = static_cast<float>(kept < 1 ? std::log1p(-std::min(kept, 1.0)) : -std::numeric_limits<double>::infinity());
    };
    {
        std::vector<double> lp(static_cast<size_t>(Cmax));
        for (int64_t t = 0; t < n; t++)
            for (size_t v = 0; v < V; v++) {
                for (int32_t c = 0; c < mf.vars[v].n_classes; c++) lp[static_cast<size_t>(c)] = P.log_prior[v * static_cast<size_t>(Cmax) + static_cast<size_t>(c)];
                writeRow(static_cast<size_t>(t), v, lp.data());
            }
    }
    std::vector<int64_t> pos(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; i++) pos[static_cast<size_t>(i)] = i;
    DropCounts drops;
    if (!streamRows(ds, pos, budget - out_bytes,
                    stage(progress, "scoring"),
                    [&](const float* x, int64_t nb, const int64_t* at) {
                        #pragma omp parallel for schedule(dynamic)
                        for (int64_t i = 0; i < nb; i++) {
                            std::vector<float> g;
                            std::vector<double> lp(static_cast<size_t>(Cmax));
                            const size_t t = static_cast<size_t>(at[i]);
                            for (size_t v = 0; v < V; v++) {
                                if (!mf.fitted[v]) continue;   // keeps the prior's row
                                gather(x + i * ds.L, mf.templates[v].pois, g);
                                mf.templates[v].score(g.data(), lp.data());
                                writeRow(t, v, lp.data());
                            }
                            P.valid[t] = 1;
                        }
                        return true;
                    },
                    drops, err))
        return false;
    logDrops(log, drops);

    QJsonObject meta;
    meta["model"] = QString::fromStdString(step.model);
    meta["model_kind"] = mm.value("model_kind");
    meta["variables"] = mm.value("variables");
    meta["targets"] = mm.value("targets");
    meta["evidence"] = "posterior";   // logp includes the model's log_prior
    QJsonObject att;
    att["files"] = strings(spec.files);
    att["traces"] = QString::fromStdString(spec.traces);
    att["shuffle"] = static_cast<double>(spec.shuffle_seed);
    att["shifts"] = QString::fromStdString(ds.shift_source);
    att["n"] = static_cast<double>(n);
    att["dropped"] = QString::fromStdString(drops.describe());
    meta["attack"] = att;
    P.meta = meta;
    if (!writePosteriors(step.out, P, err)) return false;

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
            if (P.truth[at] < 0 || !P.valid[static_cast<size_t>(t)]) continue;
            ok += P.truth_rank[at] == 0;
            lps += std::max(-30.0, static_cast<double>(P.truth_logp[at])) / std::log(2.0);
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

namespace {

std::vector<std::string> variableNames(const Posteriors& P) {
    std::vector<std::string> names;
    const QJsonArray vars = P.meta.value("variables").toArray();
    for (int64_t v = 0; v < P.V; v++)
        names.push_back(v < vars.size() ? vars[static_cast<int>(v)].toObject().value("name").toString().toStdString()
                                        : "v" + std::to_string(v));
    return names;
}

std::vector<double> priorOf(const Posteriors& P, int64_t v) {
    const int32_t C = P.n_classes[static_cast<size_t>(v)];
    if (static_cast<int64_t>(P.log_prior.size()) >= (v + 1) * P.C)
        return std::vector<double>(P.log_prior.begin() + v * P.C, P.log_prior.begin() + v * P.C + C);
    return std::vector<double>(static_cast<size_t>(C), -std::log(static_cast<double>(C)));
}

}  // namespace

bool runEvaluate(const EvaluateStep& step, const RunSettings& rs, const Progress& progress, const Log& log,
                 std::string& err) {
    (void)rs;
    if (step.posteriors.empty()) { err = "Give --posteriors (from ta attack)."; return false; }
    Posteriors P;
    if (!readPosteriors(step.posteriors, P, err)) return false;
    const int64_t n = P.n, V = P.V;
    const bool topk = P.kind == "topk";
    if (topk && P.truth_rank.empty()) { err = "these top-K posteriors carry no ranks of the truth; attack again"; return false; }
    const std::vector<std::string> names = variableNames(P);
    const auto& C = P.n_classes;
    bool any_truth = false;
    for (int32_t y : P.truth) any_truth = any_truth || y >= 0;
    if (!any_truth) { err = "The posteriors have no true classes (the attack traces had no labels)."; return false; }
    int64_t invalid = 0;
    for (uint8_t ok : P.valid) invalid += !ok;
    if (invalid) log(std::to_string(invalid) + " traces couldn't be read in the attack; left out");

    // Per variable; variables without a template are the prior and left out.
    std::vector<VarMetrics> vm(static_cast<size_t>(V));
    std::vector<uint8_t> constant(static_cast<size_t>(V), 0);
    for (int64_t v = 0; v < V; v++) {
        const size_t vi = static_cast<size_t>(v);
        const std::vector<double> pr = priorOf(P, v);
        vm[vi] = topk ? evalRanks(P.truth_rank.data() + v, P.truth_logp.data() + v, n, V, C[vi], P.truth.data() + v, pr, P.valid.data())
                      : evalVariable(P.logp.data() + v * P.C, n, V * P.C, C[vi], P.truth.data() + v, V, pr, P.valid.data());
        int32_t first = -1;
        bool same = true;
        int64_t k = 0;
        for (int64_t t = 0; t < n; t++) {
            const int32_t y = P.truth[static_cast<size_t>(t * V + v)];
            if (y < 0) continue;
            if (first < 0) first = y;
            same = same && y == first;
            k++;
        }
        constant[vi] = k >= 2 && same;
    }

    // Groups of variables (need every class's probability: dense posteriors).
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
        std::stringstream ss(step.groups);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (item == "auto") {
                if (have_bits) kinds.push_back("words");
                kinds.push_back("all");
            } else if (item == "none") {
            } else if (item == "all" || item == "words" || item == "bytes") {
                kinds.push_back(item);
            } else {
                err = "--groups: auto, words, bytes, all or none";
                return false;
            }
        }
    }
    if (topk && !kinds.empty()) {
        log("group ranks need every class's probability; these posteriors keep the top " + std::to_string(P.K) + " (skipped)");
        kinds.clear();
    }
    for (const std::string& kname : kinds) {
        if (kname == "all") {
            Group g{"all", {}};
            for (int64_t v = 0; v < V; v++) if (P.fitted[static_cast<size_t>(v)]) g.vars.push_back(v);
            groups.push_back(g);
            continue;
        }
        const int64_t width = kname == "words" ? 32 : 8;
        std::map<std::pair<std::string, int64_t>, Group> by;
        for (int64_t v = 0; v < V; v++) {
            std::string src;
            const int64_t b = bitIndex(names[static_cast<size_t>(v)], src);
            if (b < 0 || !P.fitted[static_cast<size_t>(v)]) continue;
            auto& g = by[{src, b / width}];
            g.name = src + (width == 32 ? ".w" : ".B") + std::to_string(b / width);
            g.vars.push_back(v);
        }
        for (auto& kv : by) groups.push_back(kv.second);
    }

    struct GroupResult { std::string name; size_t nvars; double bits; std::vector<RankBounds> ranks; };
    std::vector<GroupResult> gres;
    int64_t done = 0;
    const int64_t total = static_cast<int64_t>(groups.size()) * n;
    for (const Group& g : groups) {
        if (g.vars.empty()) continue;
        double bits = 0;
        for (int64_t v : g.vars) bits += std::log2(static_cast<double>(C[static_cast<size_t>(v)]));
        GroupResult r{g.name, g.vars.size(), bits, {}};
        for (int64_t t = 0; t < n; t++, done++) {
            if (progress && done % 64 == 0 && !progress("group ranks", done, total)) { err = "Cancelled."; return false; }
            if (!P.valid[static_cast<size_t>(t)]) continue;
            std::vector<const float*> lp;
            std::vector<int32_t> cs, tr;
            bool known = true;
            for (int64_t v : g.vars) {
                const int32_t y = P.truth[static_cast<size_t>(t * V + v)];
                if (y < 0) { known = false; break; }
                lp.push_back(P.logp.data() + (t * V + v) * P.C);
                cs.push_back(C[static_cast<size_t>(v)]);
                tr.push_back(y);
            }
            if (known) r.ranks.push_back(groupRank(lp, cs, tr, step.bins));
        }
        gres.push_back(std::move(r));
    }
    if (progress && total) progress("group ranks", total, total);

    // Report
    double acc = 0, l2r = 0, pi = 0, chance_acc = 0, chance_l2r = 0;
    int counted = 0, unfitted = 0;
    std::vector<int64_t> order;
    for (int64_t v = 0; v < V; v++) {
        const size_t vi = static_cast<size_t>(v);
        if (!P.fitted[vi]) { unfitted++; continue; }
        if (vm[vi].n == 0) continue;
        acc += vm[vi].accuracy;
        l2r += vm[vi].mean_log2_rank;
        pi += vm[vi].pi;
        chance_acc += 1.0 / C[vi];
        chance_l2r += chanceLog2Rank(C[vi]);
        counted++;
        order.push_back(v);
    }
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        return vm[static_cast<size_t>(a)].pi > vm[static_cast<size_t>(b)].pi;
    });
    log("traces " + std::to_string(n - invalid) + ", variables " + std::to_string(counted)
        + (unfitted ? " (" + std::to_string(unfitted) + " without a template, left out)" : ""));
    const double cn = counted ? counted : 1;
    log("mean accuracy " + fmt("%.4f (chance %.4f)", acc / cn, chance_acc / cn) + ", mean log2(rank+1) "
        + fmt("%.3f (chance %.3f)", l2r / cn, chance_l2r / cn) + ", perceived information " + fmt("%.3f", pi)
        + " bits per trace in total");
    log("strongest variables (accuracy [95 % interval], mean log2(rank+1), PI):");
    for (size_t i = 0; i < std::min<size_t>(order.size(), 10); i++) {
        const VarMetrics& m = vm[static_cast<size_t>(order[i])];
        log("  " + names[static_cast<size_t>(order[i])] + fmt("  %.4f [%.4f, ", m.accuracy, m.wilson_lo)
            + fmt("%.4f]  %.3f", m.wilson_hi, m.mean_log2_rank) + fmt("  PI %.4f", m.pi));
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
        rep["traces"] = static_cast<double>(n - invalid);
        rep["invalid_traces"] = static_cast<double>(invalid);
        rep["kind"] = QString::fromStdString(P.kind);
        QJsonArray jv;
        for (int64_t v = 0; v < V; v++) {
            const size_t vi = static_cast<size_t>(v);
            const VarMetrics& m = vm[vi];
            QJsonObject o;
            o["name"] = QString::fromStdString(names[vi]);
            o["n_classes"] = C[vi];
            o["n"] = static_cast<double>(m.n);
            o["constant"] = constant[vi] != 0;
            o["fitted"] = P.fitted[vi] != 0;
            o["accuracy"] = m.accuracy;
            o["accuracy_lo"] = m.wilson_lo;
            o["accuracy_hi"] = m.wilson_hi;
            o["chance_accuracy"] = 1.0 / C[vi];
            o["top5"] = m.top5;
            o["mean_rank"] = m.mean_rank;
            o["mean_log2_rank"] = m.mean_log2_rank;
            o["chance_log2_rank"] = chanceLog2Rank(C[vi]);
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
            o["bits"] = g.bits;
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
    return true;
}

namespace {

// Mean negative log2-likelihood of the truth when the likelihood part of logp
// (logp − log prior) is scaled by 1/T and the prior added back.
double nllAt(const Posteriors& P, const std::vector<int64_t>& vars, double T) {
    double sum = 0;
    int64_t k = 0;
    const int64_t n = P.n, V = P.V, Cm = P.C;
    std::vector<double> z(static_cast<size_t>(Cm));
    for (int64_t v : vars) {
        const int32_t C = P.n_classes[static_cast<size_t>(v)];
        const double* pr = P.log_prior.data() + v * Cm;
        for (int64_t t = 0; t < n; t++) {
            const int32_t y = P.truth[static_cast<size_t>(t * V + v)];
            if (y < 0 || !P.valid[static_cast<size_t>(t)]) continue;
            const float* p = P.logp.data() + (t * V + v) * Cm;
            double m = -std::numeric_limits<double>::infinity();
            for (int32_t c = 0; c < C; c++) {
                const bool ok = std::isfinite(p[c]) && std::isfinite(pr[c]);
                z[static_cast<size_t>(c)] = ok ? (p[c] - pr[c]) / T + pr[c] : -std::numeric_limits<double>::infinity();
                if (ok) m = std::max(m, z[static_cast<size_t>(c)]);
            }
            double s = 0;
            for (int32_t c = 0; c < C; c++) if (std::isfinite(z[static_cast<size_t>(c)])) s += std::exp(z[static_cast<size_t>(c)] - m);
            const double ly = std::isfinite(z[static_cast<size_t>(y)]) ? z[static_cast<size_t>(y)] - m - std::log(s) : -27.6;
            sum -= std::max(-27.6, ly);
            k++;
        }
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
    setThreads(rs.threads);
    if (step.posteriors.empty() || step.model.empty() || step.out.empty()) {
        err = "Give --posteriors (validation traces), --model and --out.";
        return false;
    }
    Posteriors P;
    if (!readPosteriors(step.posteriors, P, err)) return false;
    if (P.kind == "topk") { err = "calibrate needs dense posteriors (attack with --format logpmf)"; return false; }
    ModelFile mf;
    if (!loadModel(step.model, mf, err)) return false;
    const int64_t V = P.V;
    if (static_cast<int64_t>(mf.vars.size()) != V) { err = "the posteriors aren't from this model"; return false; }
    for (int64_t v = 0; v < V; v++)
        if (mf.vars[static_cast<size_t>(v)].n_classes != P.n_classes[static_cast<size_t>(v)]) {
            err = "the posteriors aren't from this model";
            return false;
        }
    if (static_cast<int64_t>(P.log_prior.size()) != V * P.C) {
        // Version 1 files: the model's prior.
        P.log_prior.assign(static_cast<size_t>(V * P.C), -std::numeric_limits<double>::infinity());
        for (int64_t v = 0; v < V; v++)
            for (int32_t c = 0; c < P.n_classes[static_cast<size_t>(v)]; c++)
                P.log_prior[static_cast<size_t>(v * P.C + c)] = mf.fitted[static_cast<size_t>(v)]
                    ? mf.templates[static_cast<size_t>(v)].log_prior(c) : -std::log(double(P.n_classes[static_cast<size_t>(v)]));
    }
    std::vector<double> T(static_cast<size_t>(V), 1.0);
    double before = 0, after = 0;
    int counted = 0;
    if (step.global) {
        std::vector<int64_t> all;
        for (int64_t v = 0; v < V; v++) if (mf.fitted[static_cast<size_t>(v)]) all.push_back(v);
        const double t = bestTemperature([&](double x) { return nllAt(P, all, x); });
        std::fill(T.begin(), T.end(), t);
        before = nllAt(P, all, 1.0);
        after = nllAt(P, all, t);
        counted = 1;
        log("one temperature for all variables: " + fmt("%.3f", t));
    } else {
        #pragma omp parallel for schedule(dynamic) reduction(+ : before, after, counted)
        for (int64_t v = 0; v < V; v++) {
            if (!mf.fitted[static_cast<size_t>(v)]) continue;
            const std::vector<int64_t> one{v};
            T[static_cast<size_t>(v)] = bestTemperature([&](double x) { return nllAt(P, one, x); });
            before += nllAt(P, one, 1.0);
            after += nllAt(P, one, T[static_cast<size_t>(v)]);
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
    if (step.folds < 2) { err = "--folds: at least 2"; return false; }
    // The traces the folds share out: the profile's data after its filters.
    std::vector<int32_t> all;
    {
        Dataset ds;
        std::vector<std::pair<int64_t, int64_t>> range;
        if (!openDatasetFor(step.profile.data, step.profile.targets, ds, range, err)) return false;
        all = ds.traces;
    }
    const int64_t n = static_cast<int64_t>(all.size());
    if (n < 2 * step.folds) { err = "Too few traces for " + std::to_string(step.folds) + " folds."; return false; }
    std::string stem = step.out;
    if (stem.size() > 4 && stem.compare(stem.size() - 4, 4, ".npz") == 0) stem.resize(stem.size() - 4);
    Posteriors M;
    for (int k = 0; k < step.folds; k++) {
        const int64_t lo = n * k / step.folds, hi = n * (k + 1) / step.folds;
        ProfileStep p = step.profile;
        p.data.explicit_traces.clear();
        for (int64_t i = 0; i < n; i++) if (i < lo || i >= hi) p.data.explicit_traces.push_back(all[static_cast<size_t>(i)]);
        p.data.traces.clear();
        p.data.shuffle_seed = -1;
        p.data.split_file.clear();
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
        a.data.split_file.clear();
        a.data.explicit_traces.assign(all.begin() + lo, all.begin() + hi);
        a.model = p.model;
        a.format = "logpmf";
        a.out = stem + ".fold" + std::to_string(k) + ".post.npz";
        if (!runAttack(a, rs, progress, log, err)) return false;
        Posteriors F;
        if (!readPosteriors(a.out, F, err)) return false;
        QFile::remove(QString::fromStdString(a.out));
        if (k == 0) {
            M = F;
            M.logp.clear(); M.truth.clear(); M.truth_rank.clear(); M.truth_logp.clear();
            M.valid.clear(); M.traces.clear(); M.fold.clear(); M.n = 0;
            M.meta.remove("model");
            M.meta.remove("attack");
            M.fitted.assign(static_cast<size_t>(F.V), 1);
        } else if (F.V != M.V || F.C != M.C || F.n_classes != M.n_classes) {
            err = "the folds' models have different variables";
            return false;
        }
        // A variable counts as templated only if every fold's model templated it;
        // the prior is the folds' own (kept from the first, they differ little).
        for (size_t v = 0; v < M.fitted.size(); v++) M.fitted[v] = M.fitted[v] && F.fitted[v];
        M.logp.insert(M.logp.end(), F.logp.begin(), F.logp.end());
        M.truth.insert(M.truth.end(), F.truth.begin(), F.truth.end());
        M.truth_rank.insert(M.truth_rank.end(), F.truth_rank.begin(), F.truth_rank.end());
        M.truth_logp.insert(M.truth_logp.end(), F.truth_logp.begin(), F.truth_logp.end());
        M.valid.insert(M.valid.end(), F.valid.begin(), F.valid.end());
        M.traces.insert(M.traces.end(), F.traces.begin(), F.traces.end());
        M.fold.insert(M.fold.end(), static_cast<size_t>(F.n), k);
        M.n += F.n;
    }
    M.kind = step.format;
    if (M.kind == "llr" && M.C != 2) { err = "--format llr needs two-class variables only"; return false; }
    M.meta["crossfit_folds"] = step.folds;
    QJsonObject cf;
    cf["files"] = strings(step.profile.data.files);
    cf["n"] = static_cast<double>(M.n);
    M.meta["crossfit"] = cf;
    if (!writePosteriors(step.out, M, err)) return false;
    log("wrote " + step.out + ": " + std::to_string(M.n) + " traces, each scored by the model of the folds without it");
    return true;
}

}  // namespace ta
