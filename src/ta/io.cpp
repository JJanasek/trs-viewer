#include "ta/io.h"

#include "chain.h"
#include "npz.h"

#include <QJsonArray>
#include <QJsonDocument>
#include <QString>

#include <algorithm>
#include <cstring>
#include <limits>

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

bool saveModel(const std::string& path, const ModelFile& m, std::string& err) {
    const int64_t V = static_cast<int64_t>(m.vars.size());
    // Class templates keep their means (C × d); linear ones their β, from
    // which the means of all their classes follow.
    int64_t P = 1, C = 1, D = 1, K = 1;
    for (int64_t v = 0; v < V; v++) {
        if (!m.fitted[static_cast<size_t>(v)]) continue;
        const Template& t = m.templates[static_cast<size_t>(v)];
        if (t.basis < 0) C = std::max<int64_t>(C, m.vars[static_cast<size_t>(v)].n_classes);
        else K = std::max<int64_t>(K, t.beta.rows());
        P = std::max<int64_t>(P, static_cast<int64_t>(t.pois.size()));
        D = std::max<int64_t>(D, t.dims());
    }
    const double ninf = -std::numeric_limits<double>::infinity();
    int64_t Cl = 1;   // classes of every variable, for priors and counts
    for (const Variable& var : m.vars) Cl = std::max<int64_t>(Cl, var.n_classes);
    std::vector<int32_t> n_pois(V, 0), dims(V, 0), n_classes(V), pois(V * P, -1), fitted(V), basis(V, -1), bbits(V, 0),
        krows(V, 0);
    std::vector<double> center(V * P, 0.0), proj(V * P * D, 0.0), means(V * C * D, 0.0), cov(V * D * D, 0.0),
        log_prior(V * Cl, ninf), alpha(V, 0.0), temp(V, 1.0), beta(V * K * D, 0.0);
    std::vector<int64_t> count(V * Cl, 0), voff(V, 0);
    for (int64_t v = 0; v < V; v++) {
        const size_t vi = static_cast<size_t>(v);
        n_classes[vi] = m.vars[vi].n_classes;
        fitted[vi] = m.fitted[vi];
        if (!m.fitted[vi]) continue;
        const Template& t = m.templates[vi];
        const int64_t p = static_cast<int64_t>(t.pois.size()), d = t.dims(), c = t.classes();
        n_pois[vi] = static_cast<int32_t>(p);
        dims[vi] = static_cast<int32_t>(d);
        alpha[vi] = t.shrink_alpha;
        temp[vi] = t.temperature;
        basis[vi] = t.basis;
        bbits[vi] = t.basis_bits;
        voff[vi] = t.value_offset;
        if (t.basis >= 0) {
            krows[vi] = static_cast<int32_t>(t.beta.rows());
            for (int64_t r = 0; r < t.beta.rows(); r++)
                for (int64_t j = 0; j < d; j++) beta[static_cast<size_t>((v * K + r) * D + j)] = t.beta(r, j);
        }
        for (int64_t i = 0; i < p; i++) {
            pois[static_cast<size_t>(v * P + i)] = t.pois[static_cast<size_t>(i)];
            center[static_cast<size_t>(v * P + i)] = t.center(i);
            for (int64_t j = 0; j < d; j++) proj[static_cast<size_t>((v * P + i) * D + j)] = t.proj(i, j);
        }
        for (int64_t k = 0; k < c; k++) {
            log_prior[static_cast<size_t>(v * Cl + k)] = t.log_prior(k);
            count[static_cast<size_t>(v * Cl + k)] = t.count[static_cast<size_t>(k)];
            if (t.basis < 0)
                for (int64_t j = 0; j < d; j++) means[static_cast<size_t>((v * C + k) * D + j)] = t.means(k, j);
        }
        for (int64_t i = 0; i < d; i++)
            for (int64_t j = 0; j < d; j++) cov[static_cast<size_t>((v * D + i) * D + j)] = t.cov(i, j);
    }
    NpzEntries e;
    e.push_back({"n_classes.npy", npy("<i4", {V}, n_classes)});
    e.push_back({"fitted.npy", npy("<i4", {V}, fitted)});
    e.push_back({"n_pois.npy", npy("<i4", {V}, n_pois)});
    e.push_back({"dims.npy", npy("<i4", {V}, dims)});
    e.push_back({"pois.npy", npy("<i4", {V, P}, pois)});
    e.push_back({"center.npy", npy("<f8", {V, P}, center)});
    e.push_back({"proj.npy", npy("<f8", {V, P, D}, proj)});
    e.push_back({"means.npy", npy("<f8", {V, C, D}, means)});
    e.push_back({"cov.npy", npy("<f8", {V, D, D}, cov)});
    e.push_back({"log_prior.npy", npy("<f8", {V, Cl}, log_prior)});
    e.push_back({"count.npy", npy("<i8", {V, Cl}, count)});
    e.push_back({"shrink_alpha.npy", npy("<f8", {V}, alpha)});
    e.push_back({"temperature.npy", npy("<f8", {V}, temp)});
    e.push_back({"basis.npy", npy("<i4", {V}, basis)});
    e.push_back({"basis_bits.npy", npy("<i4", {V}, bbits)});
    e.push_back({"value_offset.npy", npy("<i8", {V}, voff)});
    e.push_back({"beta_rows.npy", npy("<i4", {V}, krows)});
    e.push_back({"beta.npy", npy("<f8", {V, K, D}, beta)});
    QJsonObject meta = m.meta;
    meta["format"] = "trs-ta-model";
    meta["version"] = 1;
    if (!meta.contains("model_kind")) meta["model_kind"] = "gaussian_pooled";
    QJsonArray vars;
    for (const Variable& v : m.vars) {
        QJsonObject o;
        o["name"] = QString::fromStdString(v.name);
        o["n_classes"] = v.n_classes;
        o["value_offset"] = static_cast<double>(v.value_offset);
        o["prior"] = priorName(v.prior);
        o["spec"] = v.spec;
        vars.append(o);
    }
    meta["variables"] = vars;
    addMeta(e, meta);
    return writeNpz(path, e, err);
}

bool loadModel(const std::string& path, ModelFile& m, std::string& err) {
    m = ModelFile{};
    NpzFile f;
    if (!readNpz(path, f, err)) return false;
    if (f.meta.value("format").toString() != "trs-ta-model") { err = path + ": not a trs-cli model"; return false; }
    if (f.meta.value("version").toInt() > 1) { err = path + ": made by a newer trs-cli"; return false; }
    std::vector<int64_t> sh, nc, fitted, npois, dims, pois, count;
    std::vector<double> center, proj, means, cov, lp, alpha;
    auto I = [&](const char* n, std::vector<int64_t>& o) { return getArray(f, n, o, sh, err); };
    auto D = [&](const char* n, std::vector<double>& o) { return getArray(f, n, o, sh, err); };
    std::vector<int64_t> s_pois, s_proj, s_means;
    if (!I("n_classes", nc) || !I("fitted", fitted) || !I("n_pois", npois) || !I("dims", dims) || !I("count", count)
        || !D("center", center) || !D("cov", cov) || !D("log_prior", lp) || !D("shrink_alpha", alpha)) { err = path + ": " + err; return false; }
    if (!getArray(f, "pois", pois, s_pois, err) || !getArray(f, "proj", proj, s_proj, err)
        || !getArray(f, "means", means, s_means, err) || s_pois.size() != 2 || s_proj.size() != 3 || s_means.size() != 3) {
        err = path + ": " + err;
        return false;
    }
    const int64_t V = static_cast<int64_t>(nc.size()), P = s_pois[1], Dm = s_proj[2], C = s_means[1];
    std::vector<int64_t> s_lp;
    std::vector<double> lp_tmp;
    getArray(f, "log_prior", lp_tmp, s_lp, err);
    const int64_t Cl = s_lp.size() == 2 ? s_lp[1] : C;
    // Optional entries (older files have none): linear models, temperatures.
    std::vector<int64_t> basis, bbits, voff, krows, s_beta;
    std::vector<double> beta, temp;
    const bool have_linear = getArray(f, "basis", basis, sh, err) && getArray(f, "basis_bits", bbits, sh, err)
        && getArray(f, "value_offset", voff, sh, err) && getArray(f, "beta_rows", krows, sh, err)
        && getArray(f, "beta", beta, s_beta, err) && s_beta.size() == 3;
    const bool have_temp = getArray(f, "temperature", temp, sh, err);
    err.clear();
    const QJsonArray vars = f.meta.value("variables").toArray();
    if (vars.size() != V) { err = path + ": variables don't match"; return false; }
    m.meta = f.meta;
    m.vars.resize(static_cast<size_t>(V));
    m.templates.resize(static_cast<size_t>(V));
    m.fitted.resize(static_cast<size_t>(V));
    for (int64_t v = 0; v < V; v++) {
        const size_t vi = static_cast<size_t>(v);
        const QJsonObject o = vars[static_cast<int>(v)].toObject();
        Variable& var = m.vars[vi];
        var.name = o.value("name").toString().toStdString();
        var.n_classes = static_cast<int32_t>(nc[vi]);
        var.value_offset = static_cast<int64_t>(o.value("value_offset").toDouble());
        const QString pr = o.value("prior").toString();
        var.prior = pr == "binomial" ? Prior::Binomial : pr == "empirical" ? Prior::Empirical : Prior::Uniform;
        var.spec = o.value("spec").toInt();
        m.fitted[vi] = fitted[vi] != 0;
        if (!m.fitted[vi]) continue;
        Template& t = m.templates[vi];
        const int64_t p = npois[vi], d = dims[vi], c = nc[vi];
        t.pois.resize(static_cast<size_t>(p));
        t.center.resize(p);
        t.proj.resize(p, d);
        for (int64_t i = 0; i < p; i++) {
            t.pois[static_cast<size_t>(i)] = static_cast<int32_t>(pois[static_cast<size_t>(v * P + i)]);
            t.center(i) = center[static_cast<size_t>(v * P + i)];
            for (int64_t j = 0; j < d; j++) t.proj(i, j) = proj[static_cast<size_t>((v * P + i) * Dm + j)];
        }
        t.log_prior.resize(c);
        t.count.resize(static_cast<size_t>(c));
        for (int64_t k = 0; k < c; k++) {
            t.log_prior(k) = lp[static_cast<size_t>(v * Cl + k)];
            t.count[static_cast<size_t>(k)] = count[static_cast<size_t>(v * Cl + k)];
        }
        if (have_temp) t.temperature = temp[vi];
        if (have_linear && basis[vi] >= 0) {
            const int64_t K = s_beta[1], Db = s_beta[2];
            t.basis = static_cast<int>(basis[vi]);
            t.basis_bits = static_cast<int>(bbits[vi]);
            t.value_offset = voff[vi];
            t.beta.resize(krows[vi], d);
            for (int64_t r = 0; r < krows[vi]; r++)
                for (int64_t j = 0; j < d; j++) t.beta(r, j) = beta[static_cast<size_t>((v * K + r) * Db + j)];
            linearMeans(t, static_cast<int32_t>(c));
        } else {
            t.means.resize(c, d);
            for (int64_t k = 0; k < c; k++)
                for (int64_t j = 0; j < d; j++) t.means(k, j) = means[static_cast<size_t>((v * C + k) * Dm + j)];
        }
        t.cov.resize(d, d);
        for (int64_t i = 0; i < d; i++)
            for (int64_t j = 0; j < d; j++) t.cov(i, j) = cov[static_cast<size_t>((v * Dm + i) * Dm + j)];
        t.shrink_alpha = alpha[vi];
        if (!t.finish(err)) { err = path + ": " + var.name + ": " + err; return false; }
    }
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
