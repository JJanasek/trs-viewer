#include "ta/io.h"

#include "chain.h"
#include "npz.h"

#include <QJsonArray>
#include <QJsonDocument>
#include <QString>

#include <cstring>

namespace ta {

namespace {
template <class T>
std::vector<uint8_t> npy(const std::string& dtype, const std::vector<int64_t>& shape, const std::vector<T>& v) {
    return buildNpyBytesND(dtype, shape, v.data(), v.size() * sizeof(T));
}
}  // namespace

void addMeta(NpzEntries& e, const QJsonObject& meta) {
    const QByteArray j = QJsonDocument(meta).toJson(QJsonDocument::Compact);
    e.push_back({"meta.npy", buildNpyBytesND("|u1", {j.size()}, j.constData(), static_cast<size_t>(j.size()))});
}

bool writeNpz(const std::string& path, const NpzEntries& e, std::string& err) {
    QString qerr;
    if (!saveNpz(QString::fromStdString(path), e, qerr)) { err = qerr.toStdString(); return false; }
    return true;
}

bool readNpz(const std::string& path, NpzFile& out, std::string& err) {
    out = NpzFile{};
    std::map<std::string, std::vector<uint8_t>> raw;
    QString qerr;
    if (!loadNpz(QString::fromStdString(path), raw, qerr)) { err = qerr.toStdString(); return false; }
    for (auto& [name, bytes] : raw) {
        std::string n = name;
        if (n.size() > 4 && n.compare(n.size() - 4, 4, ".npy") == 0) n.resize(n.size() - 4);
        out.entries[n] = std::move(bytes);
    }
    const auto it = out.entries.find("meta");
    if (it != out.entries.end()) {
        NpyArray a;
        if (parseNpyArray(it->second, a, qerr))
            out.meta = QJsonDocument::fromJson(QByteArray(reinterpret_cast<const char*>(a.payload.data()),
                                                          static_cast<int>(a.payload.size()))).object();
    }
    return true;
}

namespace {
template <class T>
bool getAny(const NpzFile& f, const std::string& name, std::vector<T>& out, std::vector<int64_t>& shape,
            std::string& err) {
    const auto it = f.entries.find(name);
    if (it == f.entries.end()) { err = "missing entry '" + name + "'"; return false; }
    NpyArray a;
    QString qerr;
    if (!parseNpyArray(it->second, a, qerr)) { err = name + ": " + qerr.toStdString(); return false; }
    int64_t n = 1;
    for (int64_t d : a.shape) n *= d;
    if (static_cast<int64_t>(a.payload.size()) < n * a.elem_size) { err = name + ": truncated"; return false; }
    shape = a.shape;
    out.resize(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; i++) {
        const uint8_t* p = a.payload.data() + i * a.elem_size;
        double v = 0;
        if (a.param_type == TrsParamType::FLOAT) { float x; std::memcpy(&x, p, 4); v = x; }
        else if (a.param_type == TrsParamType::DOUBLE) { std::memcpy(&v, p, 8); }
        else switch (a.elem_size) {
            case 1: v = a.param_type == TrsParamType::BOOL ? p[0] : static_cast<int8_t>(p[0]); break;
            case 2: { int16_t x; std::memcpy(&x, p, 2); v = x; break; }
            case 4: { int32_t x; std::memcpy(&x, p, 4); v = x; break; }
            default: { int64_t x; std::memcpy(&x, p, 8); out[static_cast<size_t>(i)] = static_cast<T>(x); continue; }
        }
        out[static_cast<size_t>(i)] = static_cast<T>(v);
    }
    return true;
}
}  // namespace

bool getArray(const NpzFile& f, const std::string& name, std::vector<double>& out, std::vector<int64_t>& shape,
              std::string& err) { return getAny(f, name, out, shape, err); }
bool getArray(const NpzFile& f, const std::string& name, std::vector<int64_t>& out, std::vector<int64_t>& shape,
              std::string& err) { return getAny(f, name, out, shape, err); }

bool saveStats(const std::string& path, const ClassStats& st, const QJsonObject& meta, std::string& err) {
    const ClassStats::Raw r = st.raw();
    const int64_t rows = static_cast<int64_t>(r.counts.size());
    NpzEntries e;
    e.push_back({"n_classes.npy", npy("<i4", {static_cast<int64_t>(r.n_classes.size())}, r.n_classes)});
    e.push_back({"row_of.npy", npy("<i8", {static_cast<int64_t>(r.row_of.size())}, r.row_of)});
    e.push_back({"counts.npy", npy("<i8", {rows}, r.counts)});
    e.push_back({"shift.npy", npy("<f8", {r.ns}, r.shift)});
    e.push_back({"sum.npy", npy("<f8", {r.ns}, r.sum)});
    e.push_back({"sumsq.npy", npy("<f8", {r.ns}, r.sumsq)});
    e.push_back({"row_sum.npy", npy("<f8", {rows, r.ns}, r.row_sum)});
    e.push_back({"row_sumsq.npy", npy("<f8", {rows, r.ns}, r.row_sumsq)});
    const std::vector<int64_t> n{r.n};
    e.push_back({"n.npy", npy("<i8", {1}, n)});
    QJsonObject m = meta;
    m["format"] = "trs-ta-stats";
    m["version"] = 1;
    addMeta(e, m);
    return writeNpz(path, e, err);
}

bool loadStats(const std::string& path, ClassStats& st, QJsonObject& meta, std::string& err) {
    NpzFile f;
    if (!readNpz(path, f, err)) return false;
    if (f.meta.value("format").toString() != "trs-ta-stats") { err = path + ": not a trs-cli statistics file"; return false; }
    ClassStats::Raw r;
    std::vector<int64_t> sh, i64;
    std::vector<double> d;
    auto ints = [&](const char* name, auto& out) {
        if (!getArray(f, name, i64, sh, err)) return false;
        out.assign(i64.begin(), i64.end());
        return true;
    };
    auto dbl = [&](const char* name, std::vector<double>& out) { return getArray(f, name, out, sh, err); };
    std::vector<int64_t> n;
    if (!ints("n_classes", r.n_classes) || !ints("row_of", r.row_of) || !ints("counts", r.counts) || !ints("n", n)
        || !dbl("shift", r.shift) || !dbl("sum", r.sum) || !dbl("sumsq", r.sumsq) || !dbl("row_sum", r.row_sum)
        || !dbl("row_sumsq", r.row_sumsq)) {
        err = path + ": " + err;
        return false;
    }
    r.n = n.empty() ? 0 : n[0];
    r.ns = static_cast<int64_t>(r.shift.size());
    meta = f.meta;
    if (!ClassStats::fromRaw(std::move(r), st, err)) { err = path + ": " + err; return false; }
    return true;
}

QJsonArray pipelineJson(const std::string& chain_path) {
    QJsonArray out;
    if (chain_path.empty()) return out;
    std::vector<ChainStep> steps;
    QString err;
    if (!loadChain(QString::fromStdString(chain_path), steps, err)) return out;
    for (const ChainStep& s : steps) out.append(chainStepToJson(s));
    return out;
}

}  // namespace ta
