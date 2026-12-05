#include "ta/dataset.h"
#include "ta/target.h"

#include "align.h"            // kAlignDiscardShift
#include "chain.h"
#include "cpa.h"             // loadSampleBlock
#include "pattern_align.h"   // loadPatternShifts
#include "npz.h"
#include "ttest_bivariate.h"  // processedLength

#include <QFile>
#include <QFileInfo>
#include <QString>

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <cstring>

namespace ta {

bool parseRange(const std::string& s, int64_t n, int64_t& lo, int64_t& hi) {
    lo = 0;
    hi = n;
    if (s.empty()) return true;
    const auto colon = s.find(':');
    auto num = [](const std::string& t, int64_t& out) {
        if (t.empty()) return true;
        char* end = nullptr;
        out = std::strtoll(t.c_str(), &end, 10);
        return end && *end == '\0';
    };
    if (colon == std::string::npos) return false;
    if (!num(s.substr(0, colon), lo) || !num(s.substr(colon + 1), hi)) return false;
    if (lo < 0) lo += n;
    if (hi < 0) hi += n;
    lo = std::max<int64_t>(0, std::min(lo, n));
    hi = std::max<int64_t>(lo, std::min(hi, n));
    return true;
}

bool openTraces(const std::vector<std::string>& inputs, TrsFile& f, std::string& err) {
    std::vector<std::string> paths;
    std::string list;
    for (const std::string& in : inputs) {
        const QString q = QString::fromStdString(in);
        if (QFileInfo(q).isDir()) {
            const QStringList found = traceFilesInFolder(q);
            if (found.isEmpty()) { err = "No trace files in " + in; return false; }
            for (const QString& p : found) paths.push_back(p.toStdString());
        } else if (q.endsWith(".trslist", Qt::CaseInsensitive)) {
            std::vector<std::string> listed;
            if (!readTraceList(in, listed, err)) return false;
            paths.insert(paths.end(), listed.begin(), listed.end());
            list = in;
        } else {
            paths.push_back(in);
        }
    }
    if (paths.empty()) { err = "No trace files given (--data)."; return false; }
    if (paths.size() == 1) return openTraceFile(f, paths.front(), err);
    return f.openCombined(paths, err, list, &openTraceFile);
}

bool pipelineFromSteps(const std::vector<ChainStep>& steps, const std::string& where,
                       std::vector<std::shared_ptr<ITransform>>& out, std::string& err) {
    out.clear();
    for (const ChainStep& s : steps) {
        if (s.kind == ChainStep::Kind::ClearPipeline) { out.clear(); continue; }
        if (s.kind != ChainStep::Kind::AddTransform) {
            err = where + ": only Add Transform and Clear Pipeline steps can be used as a pipeline ("
                + s.summary().toStdString() + ")";
            return false;
        }
        auto t = buildTransformFromStep(s);
        if (!t) { err = where + ": a transform this build doesn't know"; return false; }
        out.push_back(std::move(t));
    }
    return true;
}

bool pipelineFromChain(const std::string& path, std::vector<std::shared_ptr<ITransform>>& out,
                       std::string& err) {
    std::vector<ChainStep> steps;
    QString qerr;
    if (!loadChain(QString::fromStdString(path), steps, qerr)) { err = qerr.toStdString(); return false; }
    return pipelineFromSteps(steps, path, out, err);
}

std::string shiftsHash(const std::vector<int32_t>& shifts) {
    if (shifts.empty()) return {};
    uint64_t h = 1469598103934665603ULL;
    for (int32_t s : shifts)
        for (int b = 0; b < 4; b++) {
            h ^= (static_cast<uint32_t>(s) >> (8 * b)) & 0xffu;
            h *= 1099511628211ULL;
        }
    char buf[17];
    std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(h));
    return buf;
}

void shuffleTraces(std::vector<int32_t>& v, uint64_t seed) {
    uint64_t x = seed;
    auto next = [&x]() {
        uint64_t z = (x += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    };
    for (size_t i = v.size(); i > 1; i--) std::swap(v[i - 1], v[next() % i]);
}

namespace {

// The label's first byte as "not zero", for --require.
bool requireLabel(const TrsFile& f, const std::string& name, std::vector<int32_t>& traces,
                  int32_t& dropped, std::string& err) {
    const auto& pm = f.header().param_map;
    const auto it = pm.find(name);
    if (it == pm.end()) { err = "--require: no label named '" + name + "'"; return false; }
    std::vector<int32_t> kept;
    kept.reserve(traces.size());
    for (int32_t t : traces) {
        const auto d = f.readData(t);
        bool nonzero = false;
        for (uint16_t b = 0; b < it->second.length && it->second.offset + b < d.size(); b++)
            nonzero = nonzero || d[it->second.offset + b] != 0;
        if (nonzero) kept.push_back(t);
        else dropped++;
    }
    traces.swap(kept);
    return true;
}

bool readSplitFile(const std::string& path, int32_t n_traces, std::vector<int32_t>& out, std::string& err) {
    QFile f(QString::fromStdString(path));
    if (!f.open(QIODevice::ReadOnly)) { err = "Cannot read " + path; return false; }
    const QByteArray b = f.readAll();
    NpyArray a;
    QString qerr;
    if (!parseNpyArray(std::vector<uint8_t>(b.begin(), b.end()), a, qerr)) { err = path + ": " + qerr.toStdString(); return false; }
    if (a.shape.size() != 1 || a.param_type == TrsParamType::FLOAT || a.param_type == TrsParamType::DOUBLE) {
        err = path + ": expected a 1-D array of integer trace numbers";
        return false;
    }
    out.clear();
    for (int64_t i = 0; i < a.shape[0]; i++) {
        const int64_t v = npyElementAsInt64(a, i);
        if (v < 0 || v >= n_traces) { err = path + ": trace number " + std::to_string(v) + " out of range"; return false; }
        out.push_back(static_cast<int32_t>(v));
    }
    return true;
}

}  // namespace

std::string DropCounts::describe() const {
    std::string s;
    auto add = [&s](int64_t n, const char* what) {
        if (!n) return;
        s += (s.empty() ? "" : ", ") + std::to_string(n) + " " + what;
    };
    add(discarded, "without a usable shift");
    add(edge, "with the shifted window past the trace's end");
    add(read_failed, "that could not be read");
    add(nonfinite, "with NaN or infinite values");
    return s;
}

namespace {

// --shifts FILE or FILE#pattern (name or number): per trace of the file.
bool loadShifts(const std::string& spec, const TrsHeader& h, std::vector<int32_t>& out, std::string& source,
                std::string& err) {
    std::string path = spec, which;
    if (const auto hash = spec.rfind('#'); hash != std::string::npos && hash > 0) {
        path = spec.substr(0, hash);
        which = spec.substr(hash + 1);
    }
    std::vector<Pattern> pats;
    if (!loadPatternShifts(path, h.num_samples, pats, err)) return false;
    const Pattern* p = nullptr;
    if (which.empty()) {
        if (pats.size() > 1) {
            err = path + " holds " + std::to_string(pats.size()) + " patterns; pick one as " + path + "#NAME:";
            for (size_t i = 0; i < pats.size(); i++) err += " " + std::to_string(i) + "=" + pats[i].def.name;
            return false;
        }
        p = &pats[0];
    } else {
        for (size_t i = 0; i < pats.size(); i++)
            if (pats[i].def.name == which || std::to_string(i) == which) p = &pats[i];
        if (!p) { err = path + ": no pattern '" + which + "'"; return false; }
    }
    out.assign(static_cast<size_t>(h.num_traces), kAlignDiscardShift);
    for (size_t i = 0; i < p->res.shifts.size(); i++) {
        const int64_t t = int64_t(p->res.first_trace) + static_cast<int64_t>(i);
        if (t >= 0 && t < h.num_traces) out[static_cast<size_t>(t)] = p->res.shifts[i];
    }
    source = path + (which.empty() ? "" : "#" + which);
    return true;
}

}  // namespace

bool openDataset(const DataSpec& spec, Dataset& ds, std::string& err) {
    ds = Dataset{};
    ds.file = std::make_unique<TrsFile>();
    if (!openTraces(spec.files, *ds.file, err)) return false;
    const TrsHeader& h = ds.file->header();
    if (!spec.chain.empty() && !pipelineFromChain(spec.chain, ds.pipeline, err)) return false;

    int64_t w_lo, w_hi;
    if (!parseRange(spec.window, h.num_samples, w_lo, w_hi) || w_hi <= w_lo) {
        err = "--window: expected A:B within 0:" + std::to_string(h.num_samples);
        return false;
    }
    ds.first_sample = w_lo;
    ds.raw_ns = w_hi - w_lo;
    ds.L = processedCountForRaw(ds.pipeline, ds.raw_ns);
    if (ds.L <= 0) { err = "No samples after the pipeline."; return false; }

    // Which traces: chosen on the trace numbers themselves, before any filter,
    // so the same --traces/--shuffle/--split-file picks the same traces
    // whatever the labels or shifts say (profile and attack can't overlap).
    std::vector<int32_t> traces;
    if (!spec.explicit_traces.empty()) {
        traces = spec.explicit_traces;
    } else if (!spec.split_file.empty()) {
        if (!readSplitFile(spec.split_file, h.num_traces, traces, err)) return false;
    } else {
        traces.resize(static_cast<size_t>(h.num_traces));
        for (int32_t i = 0; i < h.num_traces; i++) traces[static_cast<size_t>(i)] = i;
        if (spec.shuffle_seed >= 0) shuffleTraces(traces, static_cast<uint64_t>(spec.shuffle_seed));
        int64_t lo, hi;
        if (!parseRange(spec.traces, static_cast<int64_t>(traces.size()), lo, hi)) {
            err = "--traces: expected A:B";
            return false;
        }
        traces = std::vector<int32_t>(traces.begin() + lo, traces.begin() + hi);
    }
    if (!spec.require.empty() && !requireLabel(*ds.file, spec.require, traces, ds.dropped_require, err))
        return false;
    if (!spec.shifts.empty()) {
        if (!loadShifts(spec.shifts, h, ds.shifts, ds.shift_source, err)) return false;
        std::vector<int32_t> kept;
        for (int32_t t : traces) {
            if (ds.shifts[static_cast<size_t>(t)] == kAlignDiscardShift) ds.dropped_shift++;
            else kept.push_back(t);
        }
        traces.swap(kept);
    }
    if (traces.size() < static_cast<size_t>(std::max(1, spec.min_traces))) {
        err = spec.min_traces <= 1 ? "No trace to use."
                                   : "Fewer than " + std::to_string(spec.min_traces) + " traces to use.";
        return false;
    }
    ds.traces = std::move(traces);
    return true;
}

bool streamRows(const Dataset& ds, const std::vector<int64_t>& pos, int64_t mem_budget,
                const std::function<bool(int64_t, int64_t)>& progress,
                const std::function<bool(const float* x, int64_t nb, const int64_t* at)>& fn,
                DropCounts& drops, std::string& err) {
    const int64_t L = ds.L, n = static_cast<int64_t>(pos.size());
    const int64_t block = std::clamp<int64_t>(mem_budget / std::max<int64_t>(1, L * 4 * 2), 16, 4096);
    std::vector<float> buf;
    std::vector<RowStatus> st;
    std::vector<int32_t> slice;
    std::vector<int64_t> at;
    for (int64_t b0 = 0; b0 < n; b0 += block) {
        const int64_t nb = std::min(block, n - b0);
        buf.assign(static_cast<size_t>(nb * L), 0.0f);
        slice.resize(static_cast<size_t>(nb));
        for (int64_t i = 0; i < nb; i++) slice[static_cast<size_t>(i)] = ds.traces[static_cast<size_t>(pos[static_cast<size_t>(b0 + i)])];
        if (!loadSampleBlock(ds.file.get(), ds.pipeline, 0, slice, ds.shifts, ds.first_sample, ds.raw_ns, L, 0, L,
                             buf.data(), [&](int64_t done) { return !progress || progress(b0 + done, n); }, &st)) {
            err = "Cancelled.";
            return false;
        }
        // Keep the good rows, packed to the front of the block.
        at.clear();
        int64_t kept = 0;
        for (int64_t i = 0; i < nb; i++) {
            const float* r = buf.data() + i * L;
            RowStatus s = st[static_cast<size_t>(i)];
            if (s == RowStatus::Ok) {
                for (int64_t k = 0; k < L; k++)
                    if (!std::isfinite(r[k])) { drops.nonfinite++; s = RowStatus::Discarded; break; }
            } else if (s == RowStatus::Discarded) {
                drops.discarded++;
            } else if (s == RowStatus::ReadFailed) {
                drops.read_failed++;
            } else {
                drops.edge++;
            }
            if (s != RowStatus::Ok) continue;
            if (kept != i) std::copy(r, r + L, buf.data() + kept * L);
            at.push_back(b0 + i);
            kept++;
        }
        if (kept && !fn(buf.data(), kept, at.data())) { err = "Cancelled."; return false; }
        if (progress && !progress(b0 + nb, n)) { err = "Cancelled."; return false; }
    }
    return true;
}

bool openDatasetFor(const DataSpec& spec, const std::vector<std::string>& targets, Dataset& ds,
                    std::vector<std::pair<int64_t, int64_t>>& range, std::string& err) {
    if (!openDataset(spec, ds, err)) return false;
    std::vector<TargetWindow> wins(targets.size());
    bool any = false;
    for (size_t i = 0; i < targets.size(); i++) {
        std::string bare;
        if (!splitTargetWindow(targets[i], bare, wins[i], err)) return false;
        any |= wins[i].given;
    }
    range.assign(targets.size(), {0, ds.L});
    if (!any) return true;

    // Each target's window in raw samples of the trace; the dataset reads their hull.
    const int64_t base = ds.first_sample, total = ds.file->header().num_samples;
    std::vector<std::pair<int64_t, int64_t>> raw(targets.size());
    int64_t lo = INT64_MAX, hi = 0;
    for (size_t i = 0; i < targets.size(); i++) {
        const TargetWindow& w = wins[i];
        raw[i] = !w.given ? std::make_pair(ds.first_sample, ds.first_sample + ds.raw_ns)
               : w.relative ? std::make_pair(base + w.lo, base + w.hi) : std::make_pair(w.lo, w.hi);
        if (raw[i].second > total) {
            err = "target '" + targets[i] + "': its window ends at sample " + std::to_string(raw[i].second)
                + ", after the end of the traces (" + std::to_string(total) + " samples)";
            return false;
        }
        lo = std::min(lo, raw[i].first);
        hi = std::max(hi, raw[i].second);
    }
    DataSpec hull = spec;
    hull.window = std::to_string(lo) + ":" + std::to_string(hi);
    if (!openDataset(hull, ds, err)) return false;
    // Ranges are in the pipeline's output samples: only a pipeline that keeps
    // the sample positions maps them one to one.
    if (ds.L != ds.raw_ns) {
        err = "per-target windows need a pipeline that keeps the number of samples (this one turns "
            + std::to_string(ds.raw_ns) + " into " + std::to_string(ds.L) + ")";
        return false;
    }
    for (size_t i = 0; i < targets.size(); i++) range[i] = {raw[i].first - lo, raw[i].second - lo};
    return true;
}

}  // namespace ta
