#include "ta/dataset.h"

#include "align.h"            // kAlignDiscardShift
#include "chain.h"
#include "npz.h"
#include "shifts_io.h"
#include "ttest_bivariate.h"  // processedLength

#include <QFile>
#include <QFileInfo>
#include <QString>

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

bool pipelineFromChain(const std::string& path, std::vector<std::shared_ptr<ITransform>>& out,
                       std::string& err) {
    std::vector<ChainStep> steps;
    QString qerr;
    if (!loadChain(QString::fromStdString(path), steps, qerr)) { err = qerr.toStdString(); return false; }
    out.clear();
    for (const ChainStep& s : steps) {
        if (s.kind == ChainStep::Kind::ClearPipeline) { out.clear(); continue; }
        if (s.kind != ChainStep::Kind::AddTransform) {
            err = path + ": only Add Transform and Clear Pipeline steps can be used as a pipeline ("
                + s.summary().toStdString() + ")";
            return false;
        }
        auto t = buildTransformFromStep(s);
        if (!t) { err = path + ": a transform this build doesn't know"; return false; }
        out.push_back(std::move(t));
    }
    return true;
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
        int64_t v = 0;
        const uint8_t* p = a.payload.data() + i * a.elem_size;
        switch (a.elem_size) {
        case 1: v = static_cast<int8_t>(p[0]); break;
        case 2: { int16_t x; std::memcpy(&x, p, 2); v = x; break; }
        case 4: { int32_t x; std::memcpy(&x, p, 4); v = x; break; }
        default: { int64_t x; std::memcpy(&x, p, 8); v = x; break; }
        }
        if (v < 0 || v >= n_traces) { err = path + ": trace number " + std::to_string(v) + " out of range"; return false; }
        out.push_back(static_cast<int32_t>(v));
    }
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
    ds.L = processedLength(ds.pipeline, ds.raw_ns);
    if (ds.L <= 0) { err = "No samples after the pipeline."; return false; }

    std::vector<int32_t> traces;
    if (!spec.split_file.empty()) {
        if (!readSplitFile(spec.split_file, h.num_traces, traces, err)) return false;
    } else {
        traces.resize(static_cast<size_t>(h.num_traces));
        for (int32_t i = 0; i < h.num_traces; i++) traces[static_cast<size_t>(i)] = i;
    }
    if (!spec.require.empty() && !requireLabel(*ds.file, spec.require, traces, ds.dropped_require, err))
        return false;

    if (!spec.shifts.empty()) {
        int32_t first = 0;
        std::vector<int32_t> sh;
        QString qerr;
        if (!loadShiftsCsv(QString::fromStdString(spec.shifts), first, sh, qerr)) { err = qerr.toStdString(); return false; }
        // Per trace of the file; traces the table doesn't cover are left out, as in the GUI.
        ds.shifts.assign(static_cast<size_t>(h.num_traces), kAlignDiscardShift);
        for (size_t i = 0; i < sh.size(); i++) {
            const int64_t t = int64_t(first) + static_cast<int64_t>(i);
            if (t >= 0 && t < h.num_traces) ds.shifts[static_cast<size_t>(t)] = sh[i];
        }
        std::vector<int32_t> kept;
        for (int32_t t : traces) {
            if (ds.shifts[static_cast<size_t>(t)] == kAlignDiscardShift) ds.dropped_shift++;
            else kept.push_back(t);
        }
        traces.swap(kept);
    }

    if (!spec.explicit_traces.empty()) {
        std::vector<int32_t> keep;
        std::vector<uint8_t> ok(static_cast<size_t>(h.num_traces), 0);
        for (int32_t t : traces) ok[static_cast<size_t>(t)] = 1;
        for (int32_t t : spec.explicit_traces)
            if (t >= 0 && t < h.num_traces && ok[static_cast<size_t>(t)]) keep.push_back(t);
        traces.swap(keep);
    } else if (spec.split_file.empty()) {
        if (spec.shuffle_seed >= 0) shuffleTraces(traces, static_cast<uint64_t>(spec.shuffle_seed));
        int64_t lo, hi;
        if (!parseRange(spec.traces, static_cast<int64_t>(traces.size()), lo, hi)) {
            err = "--traces: expected A:B";
            return false;
        }
        traces = std::vector<int32_t>(traces.begin() + lo, traces.begin() + hi);
    }
    if (traces.size() < 2) { err = "Fewer than 2 traces to use."; return false; }
    ds.traces = std::move(traces);
    return true;
}

}  // namespace ta
