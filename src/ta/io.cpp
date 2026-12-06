#include "ta/io.h"

#include "chain.h"
#include "npz.h"

#include <QJsonArray>
#include <QJsonDocument>
#include <QString>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>
#include <limits>

namespace ta {

namespace {
template <class T>
std::vector<uint8_t> npy(const std::string& dtype, const std::vector<int64_t>& shape, const std::vector<T>& v) {
    return buildNpy(dtype, shape, v.data(), v.size() * sizeof(T));
}
}  // namespace

void addMeta(NpzEntries& e, const QJsonObject& meta) {
    const QByteArray j = QJsonDocument(meta).toJson(QJsonDocument::Compact);
    e.push_back({"meta.npy", buildNpy("|u1", {j.size()}, j.constData(), static_cast<size_t>(j.size()))});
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
    if (a.fortran_order && a.shape.size() > 1) { err = name + ": Fortran-ordered arrays are not supported"; return false; }
    const int64_t n = npyElementCount(a);
    shape = a.shape;
    out.resize(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; i++) {
        if constexpr (std::is_integral_v<T>) out[static_cast<size_t>(i)] = static_cast<T>(npyElementAsInt64(a, i));
        else                                 out[static_cast<size_t>(i)] = static_cast<T>(npyElementAsDouble(a, i));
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
    if (!loadStats(f, path, st, err)) return false;
    meta = f.meta;
    return true;
}

bool loadStats(const NpzFile& f, const std::string& path, ClassStats& st, std::string& err) {
    if (f.meta.value("format").toString() != "trs-ta-stats") { err = path + ": not a trs-cli statistics file"; return false; }
    ClassStats::Raw r;
    std::vector<int64_t> sh, i64;
    std::vector<double> d;
    auto ints = [&](const char* name, auto& out) {
        if (!getArray(f, name, i64, sh, err)) return false;
        out.assign(i64.begin(), i64.end());
        return true;
    };
    auto dbl = [&](const char* name, std::vector<double>& out, std::vector<int64_t>* shape = nullptr) {
        return getArray(f, name, out, shape ? *shape : sh, err);
    };
    std::vector<int64_t> n, sh_sum, sh_sumsq;
    if (!ints("n_classes", r.n_classes) || !ints("row_of", r.row_of) || !ints("counts", r.counts) || !ints("n", n)
        || !dbl("shift", r.shift) || !dbl("sum", r.sum) || !dbl("sumsq", r.sumsq)
        || !dbl("row_sum", r.row_sum, &sh_sum) || !dbl("row_sumsq", r.row_sumsq, &sh_sumsq)) {
        // Usually a file from an older trs-cli (before 'n' was saved) or a
        // damaged one; either way a fresh save is the way out.
        err = path + ": " + err + "; save it again with trs-cli ta poi --stats-out or trs-viewer's Save statistics.";
        return false;
    }
    r.n = n.empty() ? 0 : n[0];
    r.ns = static_cast<int64_t>(r.shift.size());
    // The flat sizes are checked in fromRaw; the 2-D arrays must also be laid
    // out rows × samples, or a transposed array of the right size would load.
    const int64_t rows = static_cast<int64_t>(r.counts.size());
    for (const auto& [name, shape] : {std::pair<const char*, const std::vector<int64_t>&>{"row_sum", sh_sum},
                                      {"row_sumsq", sh_sumsq}}) {
        if (shape != std::vector<int64_t>{rows, r.ns}) {
            err = path + ": The statistics file is inconsistent (" + name
                + " shape); save it again with trs-cli ta poi --stats-out.";
            return false;
        }
    }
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
    // Per-class covariances, only if some template has them.
    bool any_class_cov = false;
    for (int64_t v = 0; v < V; v++)
        any_class_cov |= m.fitted[static_cast<size_t>(v)] && m.templates[static_cast<size_t>(v)].perClass();
    std::vector<int32_t> per_class(V, 0);
    std::vector<double> class_cov(any_class_cov ? V * Cl * D * D : 0, 0.0);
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
        if (t.perClass()) {
            per_class[vi] = 1;
            for (int64_t k = 0; k < c; k++)
                for (int64_t i = 0; i < d; i++)
                    for (int64_t j = 0; j < d; j++)
                        class_cov[static_cast<size_t>(((v * Cl + k) * D + i) * D + j)] = t.class_cov[static_cast<size_t>(k)](i, j);
        }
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
    if (any_class_cov) {
        e.push_back({"per_class.npy", npy("<i4", {V}, per_class)});
        e.push_back({"class_cov.npy", npy("<f8", {V, Cl, D, D}, class_cov)});
    }
    if (!m.profile_traces.empty())
        e.push_back({"profile_traces.npy", npy("<i4", {static_cast<int64_t>(m.profile_traces.size())}, m.profile_traces)});
    QJsonObject meta = m.meta;
    meta["format"] = "trs-ta-model";
    meta["version"] = 1;
    if (!meta.contains("model_kind")) meta["model_kind"] = "gaussian_pooled";
    // Its own kind, so a trs-cli that can't read per-class covariances
    // refuses the file instead of scoring it with the pooled one.
    if (any_class_cov) meta["model_kind"] = "gaussian_class_cov";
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
    const QString kind = f.meta.value("model_kind").toString("gaussian_pooled");
    if (kind != "gaussian_pooled" && kind != "gaussian_class_cov" && kind != "linear") {
        err = path + ": unknown model kind '" + kind.toStdString() + "'";
        return false;
    }
    // Every per-variable array must have the variables' length.
    if (s_pois[0] != V || s_proj[0] != V || s_means[0] != V || static_cast<int64_t>(fitted.size()) != V
        || static_cast<int64_t>(npois.size()) != V || static_cast<int64_t>(dims.size()) != V
        || static_cast<int64_t>(alpha.size()) != V || static_cast<int64_t>(center.size()) != V * P
        || static_cast<int64_t>(cov.size()) != V * Dm * Dm) {
        err = path + ": the arrays don't fit together (a damaged or foreign file)";
        return false;
    }
    for (int64_t v = 0; v < V; v++)
        if (npois[static_cast<size_t>(v)] > P || dims[static_cast<size_t>(v)] > Dm || nc[static_cast<size_t>(v)] < 1) {
            err = path + ": variable " + std::to_string(v) + " doesn't fit the arrays";
            return false;
        }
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
    std::vector<int64_t> per_class, s_cc;
    std::vector<double> class_cov;
    if (kind == "gaussian_class_cov") {
        if (!getArray(f, "per_class", per_class, sh, err) || !getArray(f, "class_cov", class_cov, s_cc, err)) {
            err = path + ": " + err;
            return false;
        }
        if (static_cast<int64_t>(per_class.size()) != V || s_cc.size() != 4 || s_cc[0] != V || s_cc[1] < C
            || s_cc[2] != Dm || s_cc[3] != Dm) {
            err = path + ": the per-class covariances don't fit the model";
            return false;
        }
    }
    std::vector<int64_t> pt;
    if (getArray(f, "profile_traces", pt, sh, err)) m.profile_traces.assign(pt.begin(), pt.end());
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
        if (have_linear && basis[vi] >= 0 && krows[vi] > 0) {
            const int64_t K = s_beta[1], Db = s_beta[2];
            t.basis = static_cast<int>(basis[vi]);
            t.basis_bits = static_cast<int>(bbits[vi]);
            t.value_offset = voff[vi];
            t.beta.resize(krows[vi], d);
            for (int64_t r = 0; r < krows[vi]; r++)
                for (int64_t j = 0; j < d; j++) t.beta(r, j) = beta[static_cast<size_t>((v * K + r) * Db + j)];
            if (!linearMeans(t, static_cast<int32_t>(c), err)) { err = path + ": " + var.name + ": " + err; return false; }
        } else {
            if (c > C) { err = path + ": " + var.name + " has more classes than its means"; return false; }
            t.means.resize(c, d);
            for (int64_t k = 0; k < c; k++)
                for (int64_t j = 0; j < d; j++) t.means(k, j) = means[static_cast<size_t>((v * C + k) * Dm + j)];
        }
        t.cov.resize(d, d);
        for (int64_t i = 0; i < d; i++)
            for (int64_t j = 0; j < d; j++) t.cov(i, j) = cov[static_cast<size_t>((v * Dm + i) * Dm + j)];
        if (!per_class.empty() && per_class[vi]) {
            const int64_t Cc = s_cc[1];
            t.class_cov.assign(static_cast<size_t>(c), Eigen::MatrixXd(d, d));
            for (int64_t k = 0; k < c; k++)
                for (int64_t i = 0; i < d; i++)
                    for (int64_t j = 0; j < d; j++)
                        t.class_cov[static_cast<size_t>(k)](i, j) = class_cov[static_cast<size_t>(((v * Cc + k) * Dm + i) * Dm + j)];
        }
        t.shrink_alpha = alpha[vi];
        if (!t.finish(err)) { err = path + ": " + var.name + ": " + err; return false; }
    }
    return true;
}

bool writePosteriors(const std::string& path, const Posteriors& p, std::string& err) {
    NpzEntries e;
    const int64_t n = p.n, V = p.V, C = p.C;
    if (p.kind == "logpmf") {
        e.push_back({"logp.npy", npy("<f4", {n, V, C}, p.logp)});
    } else if (p.kind == "prob") {
        std::vector<double> pr(p.logp.size());
        for (size_t i = 0; i < pr.size(); i++) pr[i] = std::exp(static_cast<double>(p.logp[i]));
        e.push_back({"prob.npy", npy("<f8", {n, V, C}, pr)});
    } else if (p.kind == "llr") {
        std::vector<float> llr(static_cast<size_t>(n * V));
        for (size_t i = 0; i < llr.size(); i++) llr[i] = p.logp[i * static_cast<size_t>(C) + 1] - p.logp[i * static_cast<size_t>(C)];
        e.push_back({"llr.npy", npy("<f4", {n, V}, llr)});
    } else {
        e.push_back({"idx.npy", npy("<i4", {n, V, static_cast<int64_t>(p.K)}, p.idx)});
        e.push_back({"logp.npy", npy("<f4", {n, V, static_cast<int64_t>(p.K)}, p.top_logp)});
        e.push_back({"log_rest.npy", npy("<f4", {n, V}, p.log_rest)});
    }
    e.push_back({"truth.npy", npy("<i4", {n, V}, p.truth)});
    if (!p.truth_rank.empty()) e.push_back({"truth_rank.npy", npy("<i4", {n, V}, p.truth_rank)});
    if (!p.truth_logp.empty()) e.push_back({"truth_logp.npy", npy("<f4", {n, V}, p.truth_logp)});
    e.push_back({"valid.npy", npy("|u1", {n}, p.valid)});
    e.push_back({"traces.npy", npy("<i4", {n}, p.traces)});
    if (!p.fold.empty()) e.push_back({"fold.npy", npy("<i4", {n}, p.fold)});
    e.push_back({"n_classes.npy", npy("<i4", {V}, p.n_classes)});
    e.push_back({"log_prior.npy", npy("<f8", {V, C}, p.log_prior)});
    e.push_back({"fitted.npy", npy("<i4", {V}, p.fitted)});
    QJsonObject meta = p.meta;
    meta["format"] = "trs-ta-posteriors";
    meta["version"] = 2;
    meta["kind"] = QString::fromStdString(p.kind);
    if (p.kind == "topk") meta["topk"] = p.K;
    addMeta(e, meta);
    return writeNpz(path, e, err);
}

bool readPosteriors(const std::string& path, Posteriors& p, std::string& err) {
    p = Posteriors{};
    NpzFile f;
    if (!readNpz(path, f, err)) return false;
    if (f.meta.value("format").toString() != "trs-ta-posteriors") { err = path + ": not a trs-cli posteriors file"; return false; }
    if (f.meta.value("version").toInt(1) > 2) { err = path + ": made by a newer trs-cli"; return false; }
    p.meta = f.meta;
    p.kind = f.meta.value("kind").toString("logpmf").toStdString();
    std::vector<double> d;
    std::vector<int64_t> sh, i64;
    auto ints = [&](const char* name, std::vector<int32_t>& out, bool required) {
        if (!getArray(f, name, i64, sh, err)) { if (!required) { err.clear(); return true; } err = path + ": " + err; return false; }
        out.assign(i64.begin(), i64.end());
        return true;
    };
    auto floats = [&](const char* name, std::vector<float>& out, bool required) {
        if (!getArray(f, name, d, sh, err)) { if (!required) { err.clear(); return true; } err = path + ": " + err; return false; }
        out.assign(d.begin(), d.end());
        return true;
    };
    if (p.kind == "llr") {
        if (!getArray(f, "llr", d, sh, err) || sh.size() != 2) { err = path + ": " + err; return false; }
        p.n = sh[0]; p.V = sh[1]; p.C = 2;
        p.logp.resize(static_cast<size_t>(p.n * p.V * 2));
        for (size_t i = 0; i < d.size(); i++) {
            p.logp[i * 2 + 1] = static_cast<float>(-std::log1p(std::exp(-d[i])));
            p.logp[i * 2] = static_cast<float>(-std::log1p(std::exp(d[i])));
        }
    } else if (p.kind == "topk") {
        if (!ints("idx", p.idx, true)) return false;
        if (sh.size() != 3) { err = path + ": malformed topk"; return false; }
        p.n = sh[0]; p.V = sh[1]; p.K = static_cast<int>(sh[2]);
        if (!floats("logp", p.top_logp, true) || !floats("log_rest", p.log_rest, true)) return false;
        if (p.top_logp.size() != p.idx.size() || static_cast<int64_t>(p.log_rest.size()) != p.n * p.V) {
            err = path + ": malformed topk";
            return false;
        }
    } else {
        if (!getArray(f, p.kind == "prob" ? "prob" : "logp", d, sh, err) || sh.size() != 3) { err = path + ": " + err; return false; }
        p.n = sh[0]; p.V = sh[1]; p.C = sh[2];
        p.logp.resize(d.size());
        for (size_t i = 0; i < d.size(); i++) p.logp[i] = static_cast<float>(p.kind == "prob" ? std::log(d[i]) : d[i]);
        p.kind = "logpmf";
    }
    if (!ints("truth", p.truth, true) || !ints("truth_rank", p.truth_rank, false) || !floats("truth_logp", p.truth_logp, false)
        || !ints("traces", p.traces, true) || !ints("fold", p.fold, false) || !ints("fitted", p.fitted, false)
        || !ints("n_classes", p.n_classes, false))
        return false;
    std::vector<int64_t> v8;
    if (getArray(f, "valid", v8, sh, err)) p.valid.assign(v8.begin(), v8.end());
    else p.valid.assign(static_cast<size_t>(p.n), 1);
    err.clear();
    if (getArray(f, "log_prior", p.log_prior, sh, err) && sh.size() == 2) p.C = std::max(p.C, sh[1]);
    err.clear();
    if (p.n_classes.empty()) {   // version 1: from the meta
        for (const QJsonValue& v : f.meta.value("variables").toArray()) p.n_classes.push_back(v.toObject().value("n_classes").toInt());
    }
    if (static_cast<int64_t>(p.n_classes.size()) != p.V || static_cast<int64_t>(p.truth.size()) != p.n * p.V) {
        err = path + ": the arrays don't fit together";
        return false;
    }
    if (p.fitted.empty()) p.fitted.assign(static_cast<size_t>(p.V), 1);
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
