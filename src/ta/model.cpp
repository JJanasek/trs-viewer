#include "ta/model.h"

#include "cpa.h"   // loadSampleBlock

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace ta {

namespace {
constexpr double kNegInf = -std::numeric_limits<double>::infinity();
}

bool parseReduce(const std::string& s, Reduce& r, std::string& err) {
    if (s == "samples" || s == "none") r = Reduce::Samples;
    else if (s == "pca") r = Reduce::PCA;
    else if (s == "lda") r = Reduce::LDA;
    else { err = "unknown reduction '" + s + "' (samples, pca, lda)"; return false; }
    return true;
}

const char* reduceName(Reduce r) {
    switch (r) {
    case Reduce::Samples: return "samples";
    case Reduce::PCA:     return "pca";
    case Reduce::LDA:     return "lda";
    }
    return "?";
}

PoiGram::PoiGram(const std::vector<Variable>& vars, std::vector<std::vector<int32_t>> pois)
    : pois_(std::move(pois)), vars_(vars.size()) {
    for (size_t v = 0; v < vars.size(); v++) {
        const int64_t P = static_cast<int64_t>(pois_[v].size()), C = vars[v].n_classes;
        vars_[v].shift = Eigen::VectorXd::Zero(P);
        vars_[v].class_sum = Eigen::MatrixXd::Zero(C, P);
        vars_[v].class_n = Eigen::VectorXd::Zero(C);
        vars_[v].gram = Eigen::MatrixXd::Zero(P, P);
    }
}

int64_t PoiGram::bytes(const std::vector<Variable>& vars, const std::vector<std::vector<int32_t>>& pois) {
    int64_t b = 0;
    for (size_t v = 0; v < vars.size(); v++) {
        const int64_t P = static_cast<int64_t>(pois[v].size());
        b += 8 * (P * P + vars[v].n_classes * (P + 1) + P);
    }
    return b;
}

void PoiGram::add(const float* x, int64_t nb, int64_t ns, const uint16_t* classes) {
    const int64_t V = static_cast<int64_t>(vars_.size());
    if (!have_shift_) {
        for (int64_t v = 0; v < V; v++)
            for (size_t p = 0; p < pois_[static_cast<size_t>(v)].size(); p++) {
                double m = 0;
                for (int64_t i = 0; i < nb; i++) m += x[i * ns + pois_[static_cast<size_t>(v)][p]];
                vars_[static_cast<size_t>(v)].shift(static_cast<Eigen::Index>(p)) = m / static_cast<double>(nb);
            }
        have_shift_ = true;
    }
    #pragma omp parallel for schedule(dynamic)
    for (int64_t v = 0; v < V; v++) {
        Var& g = vars_[static_cast<size_t>(v)];
        const auto& pv = pois_[static_cast<size_t>(v)];
        const Eigen::Index P = static_cast<Eigen::Index>(pv.size());
        Eigen::MatrixXd X(nb, P);
        for (int64_t i = 0; i < nb; i++)
            for (Eigen::Index p = 0; p < P; p++) X(i, p) = x[i * ns + pv[static_cast<size_t>(p)]] - g.shift(p);
        g.gram.selfadjointView<Eigen::Lower>().rankUpdate(X.transpose());
        for (int64_t i = 0; i < nb; i++) {
            const uint16_t c = classes[i * V + v];
            g.class_sum.row(c) += X.row(i);
            g.class_n(c) += 1;
        }
        g.n += nb;
    }
}

namespace {

double logBinomialProb(int n, int k) {
    return std::lgamma(n + 1.0) - std::lgamma(k + 1.0) - std::lgamma(n - k + 1.0) - n * std::log(2.0);
}

// Ledoit-Wolf-type shrinkage towards (tr/d)·I with the oracle approximating
// coefficient (Chen et al. 2010), as scikit-learn computes it.
double oasAlpha(const Eigen::MatrixXd& S, double n) {
    const double p = static_cast<double>(S.rows());
    const double mu = S.trace() / p;
    const double alpha = S.array().square().mean();
    const double num = alpha + mu * mu;
    const double den = (n + 1.0) * (alpha - mu * mu / p);
    return den <= 0 ? 1.0 : std::min(1.0, num / den);
}

void shrinkTowardsIdentity(Eigen::MatrixXd& S, double a) {
    if (a <= 0) return;
    const double mu = S.trace() / static_cast<double>(S.rows());
    S *= (1.0 - a);
    S.diagonal().array() += a * mu;
}

// Largest component positive, so the same data always gives the same file.
void fixSigns(Eigen::MatrixXd& W) {
    for (Eigen::Index j = 0; j < W.cols(); j++) {
        Eigen::Index i;
        W.col(j).cwiseAbs().maxCoeff(&i);
        if (W(i, j) < 0) W.col(j) *= -1;
    }
}

}  // namespace

bool Template::finish(std::string& err) {
    const Eigen::Index d = cov.rows();
    Eigen::MatrixXd c = cov;
    Eigen::LLT<Eigen::MatrixXd> llt(c);
    const double scale = std::max(1e-300, c.trace() / std::max<Eigen::Index>(1, d));
    jitter_steps = 0;
    for (double j = 1e-10; llt.info() != Eigen::Success && jitter_steps < 8; j *= 10, jitter_steps++) {
        c = cov;
        c.diagonal().array() += j * scale;
        llt.compute(c);
    }
    if (llt.info() != Eigen::Success) { err = "the covariance is not positive definite"; return false; }
    cov = c;
    A = llt.solve(means.transpose());   // d × C
    b.resize(means.rows());
    for (Eigen::Index k = 0; k < means.rows(); k++)
        b(k) = std::isfinite(log_prior(k)) ? -0.5 * means.row(k).dot(A.col(k)) + log_prior(k) : kNegInf;
    return true;
}

void Template::score(const float* x, double* out) const {
    const Eigen::Index P = center.size(), C = means.rows();
    Eigen::VectorXd xc(P);
    for (Eigen::Index p = 0; p < P; p++) xc(p) = x[p] - center(p);
    const Eigen::VectorXd z = proj.transpose() * xc;
    Eigen::VectorXd l = A.transpose() * z + b;
    if (temperature != 1) l /= temperature;
    double m = kNegInf;
    for (Eigen::Index c = 0; c < C; c++) m = std::max(m, l(c));
    double s = 0;
    for (Eigen::Index c = 0; c < C; c++) if (std::isfinite(l(c))) s += std::exp(l(c) - m);
    const double lse = m + std::log(s);
    for (Eigen::Index c = 0; c < C; c++) out[c] = std::isfinite(l(c)) ? l(c) - lse : kNegInf;
}

bool fitTemplate(const PoiGram::Var& g, const std::vector<int32_t>& pois, const Variable& var,
                 const FitConfig& cfg, Template& t, std::string& err) {
    const Eigen::Index P = static_cast<Eigen::Index>(pois.size()), C = var.n_classes;
    if (P == 0) { err = "no points of interest"; return false; }
    const double n = static_cast<double>(g.n);
    Eigen::MatrixXd mu = Eigen::MatrixXd::Zero(C, P);
    int present = 0, trained = 0;
    for (Eigen::Index c = 0; c < C; c++) {
        if (g.class_n(c) > 0) { mu.row(c) = g.class_sum.row(c) / g.class_n(c); present++; }
        if (g.class_n(c) >= cfg.min_class_count) trained++;
    }
    if (trained < 2) { err = "fewer than 2 classes with at least " + std::to_string(cfg.min_class_count) + " traces"; return false; }
    if (n - present < 1) { err = "too few traces for the classes"; return false; }
    const Eigen::VectorXd mbar = g.class_sum.colwise().sum().transpose() / n;
    // Within-class scatter, pooled over every class with traces; between-class scatter.
    Eigen::MatrixXd Sw = g.gram.selfadjointView<Eigen::Lower>();
    Eigen::MatrixXd Sb = Eigen::MatrixXd::Zero(P, P);
    for (Eigen::Index c = 0; c < C; c++) {
        if (g.class_n(c) <= 0) continue;
        Sw.noalias() -= g.class_n(c) * mu.row(c).transpose() * mu.row(c);
        const Eigen::VectorXd d = mu.row(c).transpose() - mbar;
        Sb.noalias() += (g.class_n(c) / n) * d * d.transpose();
    }
    Eigen::MatrixXd Sigma = Sw / (n - present);
    Sigma = 0.5 * (Sigma + Sigma.transpose());

    double alpha = 0;
    if (cfg.shrink != "none") {
        if (cfg.shrink == "oas") alpha = -1;   // decided per matrix below
        else alpha = std::clamp(std::strtod(cfg.shrink.c_str(), nullptr), 0.0, 1.0);
    }
    const Eigen::Index max_d = std::min<Eigen::Index>(C - 1, P);
    Eigen::MatrixXd W;
    if (cfg.reduce == Reduce::Samples) {
        W = Eigen::MatrixXd::Identity(P, P);
    } else {
        const Eigen::Index d = cfg.dims > 0 ? std::min<Eigen::Index>(cfg.dims, cfg.reduce == Reduce::LDA ? max_d : P)
                                            : std::max<Eigen::Index>(1, std::min<Eigen::Index>(max_d, 10));
        if (cfg.reduce == Reduce::PCA) {
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Sb);
            W = es.eigenvectors().rightCols(d).rowwise().reverse();
        } else {
            Eigen::MatrixXd B = Sigma;
            shrinkTowardsIdentity(B, alpha < 0 ? oasAlpha(B, n - present) : alpha);
            B.diagonal().array() += 1e-9 * std::max(1e-300, B.trace() / static_cast<double>(P));
            Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> es(Sb, B);
            if (es.info() != Eigen::Success) { err = "the LDA eigenproblem failed"; return false; }
            W = es.eigenvectors().rightCols(d).rowwise().reverse();
        }
        fixSigns(W);
    }
    Eigen::MatrixXd cov = W.transpose() * Sigma * W;
    cov = 0.5 * (cov + cov.transpose());
    const double a = alpha < 0 ? oasAlpha(cov, n - present) : alpha;
    shrinkTowardsIdentity(cov, a);
    if (cfg.ridge > 0) cov.diagonal().array() += cfg.ridge * cov.trace() / static_cast<double>(cov.rows());

    t = Template{};
    t.pois = pois;
    t.center = g.shift + mbar;
    t.proj = W;
    t.means = (mu.rowwise() - mbar.transpose()) * W;
    t.cov = cov;
    t.shrink_alpha = a;
    t.count.resize(static_cast<size_t>(C));
    t.log_prior = Eigen::VectorXd::Constant(C, kNegInf);
    std::string prior = cfg.prior;
    if (prior == "auto") prior = priorName(var.prior);
    double total = 0;
    for (Eigen::Index c = 0; c < C; c++) {
        t.count[static_cast<size_t>(c)] = static_cast<int64_t>(g.class_n(c));
        if (g.class_n(c) < cfg.min_class_count) continue;
        if (prior == "uniform") t.log_prior(c) = 0;
        else if (prior == "binomial") t.log_prior(c) = logBinomialProb(static_cast<int>(C - 1), static_cast<int>(c));
        else if (prior == "empirical") t.log_prior(c) = std::log(g.class_n(c));
        else { err = "unknown prior '" + cfg.prior + "' (auto, uniform, binomial, empirical)"; return false; }
        total += std::exp(t.log_prior(c));
    }
    for (Eigen::Index c = 0; c < C; c++) if (std::isfinite(t.log_prior(c))) t.log_prior(c) -= std::log(total);
    return t.finish(err);
}

bool accumulatePois(const Dataset& ds, const VariableSet& vs, PoiGram& gram, int64_t mem_budget,
                    const std::function<bool(int64_t, int64_t)>& progress, std::string& err) {
    const size_t V = vs.vars.size();
    std::vector<int32_t> traces;
    std::vector<uint16_t> classes;
    for (size_t t = 0; t < ds.traces.size(); t++) {
        const uint16_t* c = vs.classes.data() + t * V;
        if (std::find(c, c + V, kUnknownClass) != c + V) continue;
        traces.push_back(ds.traces[t]);
        classes.insert(classes.end(), c, c + V);
    }
    const int64_t L = ds.L, nk = static_cast<int64_t>(traces.size());
    const int64_t block = std::clamp<int64_t>(mem_budget / std::max<int64_t>(1, L * 4 * 2), 16, 4096);
    std::vector<float> buf;
    for (int64_t b0 = 0; b0 < nk; b0 += block) {
        const int64_t nb = std::min(block, nk - b0);
        buf.assign(static_cast<size_t>(nb * L), 0.0f);
        const std::vector<int32_t> slice(traces.begin() + b0, traces.begin() + b0 + nb);
        if (!loadSampleBlock(ds.file.get(), ds.pipeline, 0, slice, ds.shifts, ds.first_sample, ds.raw_ns, L, 0, L,
                             buf.data(), [&](int64_t done) { return !progress || progress(b0 + done, nk); })) {
            err = "Cancelled.";
            return false;
        }
        gram.add(buf.data(), nb, L, classes.data() + b0 * static_cast<int64_t>(V));
        if (progress && !progress(b0 + nb, nk)) { err = "Cancelled."; return false; }
    }
    return true;
}


// ---- linear model ----

bool parseBasis(const std::string& s, Basis& b, std::string& err) {
    if (s == "bits") b = Basis::Bits;
    else if (s == "hw") b = Basis::Hw;
    else { err = "unknown basis '" + s + "' (bits, hw)"; return false; }
    return true;
}

const char* basisName(Basis b) { return b == Basis::Bits ? "bits" : "hw"; }

int basisWidth(const Variable& v) {
    const int64_t lo = v.value_offset, hi = v.value_offset + v.n_classes - 1;
    int w = 1;
    if (lo < 0) {
        while (-(int64_t(1) << (w - 1)) > lo || (int64_t(1) << (w - 1)) <= hi) w++;
    } else {
        while ((int64_t(1) << w) <= hi) w++;
    }
    return std::min(w, 62);
}

Eigen::MatrixXd basisMatrix(const Variable& v, Basis b, int bits) {
    const int W = bits > 0 ? bits : basisWidth(v);
    const Eigen::Index C = v.n_classes, K = b == Basis::Bits ? 1 + W : 2;
    Eigen::MatrixXd F = Eigen::MatrixXd::Zero(C, K);
    const uint64_t mask = W >= 64 ? ~uint64_t(0) : (uint64_t(1) << W) - 1;
    for (Eigen::Index c = 0; c < C; c++) {
        const uint64_t u = static_cast<uint64_t>(v.value_offset + c) & mask;
        F(c, 0) = 1;
        if (b == Basis::Bits) for (int j = 0; j < W; j++) F(c, 1 + j) = static_cast<double>((u >> j) & 1);
        else F(c, 1) = static_cast<double>(__builtin_popcountll(u));
    }
    return F;
}

LinearStats::LinearStats(const std::vector<Variable>& vars, Basis b, int bits_override, int64_t ns) : ns_(ns) {
    for (const Variable& v : vars) {
        F_.push_back(basisMatrix(v, b, bits_override));
        FtF_.push_back(Eigen::MatrixXd::Zero(F_.back().cols(), F_.back().cols()));
        FtY_.emplace_back(static_cast<size_t>(F_.back().cols() * ns), 0.0);
    }
    shift_.assign(static_cast<size_t>(ns), 0.0);
    sum_.assign(static_cast<size_t>(ns), 0.0);
    sumsq_.assign(static_cast<size_t>(ns), 0.0);
}

int64_t LinearStats::bytes(const std::vector<Variable>& vars, Basis b, int bits_override, int64_t ns) {
    int64_t k = 0;
    for (const Variable& v : vars) k += b == Basis::Bits ? 1 + (bits_override > 0 ? bits_override : basisWidth(v)) : 2;
    return (k + 3) * ns * 8;
}

void LinearStats::add(const float* x, int64_t nb, const uint16_t* classes) {
    if (nb <= 0) return;
    const size_t V = F_.size();
    if (!have_shift_) {
        for (int64_t s = 0; s < ns_; s++) {
            double m = 0;
            for (int64_t i = 0; i < nb; i++) m += x[i * ns_ + s];
            shift_[static_cast<size_t>(s)] = m / static_cast<double>(nb);
        }
        have_shift_ = true;
    }
    for (int64_t i = 0; i < nb; i++)
        for (size_t v = 0; v < V; v++) {
            const Eigen::RowVectorXd f = F_[v].row(classes[i * static_cast<int64_t>(V) + static_cast<int64_t>(v)]);
            FtF_[v].noalias() += f.transpose() * f;
        }
    n_ += nb;
    #pragma omp parallel
    {
#ifdef _OPENMP
        const int64_t nt = omp_get_num_threads(), tid = omp_get_thread_num();
#else
        const int64_t nt = 1, tid = 0;
#endif
        const int64_t chunk = (ns_ + nt - 1) / nt;
        const int64_t s0 = std::min(ns_, tid * chunk), s1 = std::min(ns_, s0 + chunk);
        std::vector<double> y(static_cast<size_t>(std::max<int64_t>(0, s1 - s0)));
        for (int64_t i = 0; i < nb && s0 < s1; i++) {
            for (int64_t s = s0; s < s1; s++) {
                const double d = x[i * ns_ + s] - shift_[static_cast<size_t>(s)];
                y[static_cast<size_t>(s - s0)] = d;
                sum_[static_cast<size_t>(s)] += d;
                sumsq_[static_cast<size_t>(s)] += d * d;
            }
            for (size_t v = 0; v < V; v++) {
                const auto f = F_[v].row(classes[i * static_cast<int64_t>(V) + static_cast<int64_t>(v)]);
                double* acc = FtY_[v].data();
                for (Eigen::Index k = 0; k < f.size(); k++) {
                    const double w = f(k);
                    if (w == 0) continue;
                    double* row = acc + k * ns_;
                    for (int64_t s = s0; s < s1; s++) row[s] += w * y[static_cast<size_t>(s - s0)];
                }
            }
        }
    }
}

std::vector<float> LinearStats::r2(size_t v) const {
    std::vector<float> out(static_cast<size_t>(ns_), 0.0f);
    if (n_ < 3) return out;
    const Eigen::Index K = FtF_[v].rows();
    // A pseudo-inverse: basis bits that never vary make FᵀF singular.
    const Eigen::CompleteOrthogonalDecomposition<Eigen::MatrixXd> cod(FtF_[v]);
    const Eigen::MatrixXd P = cod.pseudoInverse();
    const double n = static_cast<double>(n_);
    Eigen::VectorXd fy(K);
    for (int64_t s = 0; s < ns_; s++) {
        for (Eigen::Index k = 0; k < K; k++) fy(k) = FtY_[v][static_cast<size_t>(k * ns_ + s)];
        const double sy = sum_[static_cast<size_t>(s)];
        const double sst = sumsq_[static_cast<size_t>(s)] - sy * sy / n;
        const double ssr = fy.dot(P * fy) - sy * sy / n;
        out[static_cast<size_t>(s)] = sst > 0 ? static_cast<float>(std::clamp(ssr / sst, 0.0, 1.0)) : 0.0f;
    }
    return out;
}

bool accumulateLinear(const Dataset& ds, const VariableSet& vs, LinearStats& st, int64_t mem_budget,
                      const std::function<bool(int64_t, int64_t)>& progress, std::string& err) {
    const size_t V = vs.vars.size();
    std::vector<int32_t> traces;
    std::vector<uint16_t> classes;
    for (size_t t = 0; t < ds.traces.size(); t++) {
        const uint16_t* c = vs.classes.data() + t * V;
        if (std::find(c, c + V, kUnknownClass) != c + V) continue;
        traces.push_back(ds.traces[t]);
        classes.insert(classes.end(), c, c + V);
    }
    if (traces.size() < 3) { err = "Fewer than 3 traces with every label known."; return false; }
    const int64_t L = ds.L, nk = static_cast<int64_t>(traces.size());
    const int64_t block = std::clamp<int64_t>(mem_budget / std::max<int64_t>(1, L * 4 * 2), 16, 4096);
    std::vector<float> buf;
    for (int64_t b0 = 0; b0 < nk; b0 += block) {
        const int64_t nb = std::min(block, nk - b0);
        buf.assign(static_cast<size_t>(nb * L), 0.0f);
        const std::vector<int32_t> slice(traces.begin() + b0, traces.begin() + b0 + nb);
        if (!loadSampleBlock(ds.file.get(), ds.pipeline, 0, slice, ds.shifts, ds.first_sample, ds.raw_ns, L, 0, L,
                             buf.data(), [&](int64_t done) { return !progress || progress(b0 + done, nk); })) {
            err = "Cancelled.";
            return false;
        }
        st.add(buf.data(), nb, classes.data() + b0 * static_cast<int64_t>(V));
        if (progress && !progress(b0 + nb, nk)) { err = "Cancelled."; return false; }
    }
    return true;
}

void linearMeans(Template& t, int32_t n_classes) {
    Variable v;
    v.n_classes = n_classes;
    v.value_offset = t.value_offset;
    const Eigen::MatrixXd F = basisMatrix(v, t.basis == 1 ? Basis::Hw : Basis::Bits, t.basis_bits);
    t.means = F * t.beta;
}

bool fitLinearTemplate(const PoiGram::Var& g, const std::vector<int32_t>& pois, const Variable& var,
                       Basis b, int bits_override, const FitConfig& cfg, Template& t, std::string& err) {
    const Eigen::Index P = static_cast<Eigen::Index>(pois.size()), C = var.n_classes;
    if (P == 0) { err = "no points of interest"; return false; }
    const int W = bits_override > 0 ? bits_override : basisWidth(var);
    const Eigen::MatrixXd F = basisMatrix(var, b, W);   // C × K
    const Eigen::Index K = F.cols();
    const double n = static_cast<double>(g.n);
    if (n <= K + 1) { err = "too few traces for the basis"; return false; }
    // FᵀF and FᵀY from the class counts and sums (Y = x − shift).
    Eigen::MatrixXd FtF = Eigen::MatrixXd::Zero(K, K);
    for (Eigen::Index c = 0; c < C; c++) if (g.class_n(c) > 0) FtF.noalias() += g.class_n(c) * F.row(c).transpose() * F.row(c);
    const Eigen::MatrixXd FtY = F.transpose() * g.class_sum;   // K × P
    if (cfg.ridge > 0) FtF.diagonal().array() += cfg.ridge * FtF.trace() / static_cast<double>(K);
    const Eigen::CompleteOrthogonalDecomposition<Eigen::MatrixXd> cod(FtF);
    const Eigen::MatrixXd beta = cod.solve(FtY);               // K × P
    // Residual scatter: YᵀY − YᵀFβ − βᵀFᵀY + βᵀFᵀFβ
    const Eigen::MatrixXd G = g.gram.selfadjointView<Eigen::Lower>();
    Eigen::MatrixXd R = G - FtY.transpose() * beta - beta.transpose() * FtY + beta.transpose() * FtF * beta;
    R = 0.5 * (R + R.transpose());
    Eigen::MatrixXd cov = R / (n - static_cast<double>(cod.rank()));
    double alpha = 0;
    if (cfg.shrink == "oas") alpha = oasAlpha(cov, n - static_cast<double>(cod.rank()));
    else if (cfg.shrink != "none") alpha = std::clamp(std::strtod(cfg.shrink.c_str(), nullptr), 0.0, 1.0);
    shrinkTowardsIdentity(cov, alpha);

    t = Template{};
    t.pois = pois;
    t.center = g.shift;
    t.proj = Eigen::MatrixXd::Identity(P, P);
    t.beta = beta;
    t.basis = b == Basis::Hw ? 1 : 0;
    t.basis_bits = W;
    t.value_offset = var.value_offset;
    t.means = F * beta;
    t.cov = cov;
    t.shrink_alpha = alpha;
    t.count.resize(static_cast<size_t>(C));
    for (Eigen::Index c = 0; c < C; c++) t.count[static_cast<size_t>(c)] = static_cast<int64_t>(g.class_n(c));
    // Every class has a template here; the prior is over all of them.
    std::string prior = cfg.prior == "auto" ? priorName(var.prior) : cfg.prior;
    t.log_prior.resize(C);
    double total = 0;
    for (Eigen::Index c = 0; c < C; c++) {
        if (prior == "uniform") t.log_prior(c) = 0;
        else if (prior == "binomial") t.log_prior(c) = logBinomialProb(static_cast<int>(C - 1), static_cast<int>(c));
        else if (prior == "empirical") t.log_prior(c) = std::log(std::max(0.5, g.class_n(c)));
        else { err = "unknown prior '" + cfg.prior + "'"; return false; }
        total += std::exp(t.log_prior(c));
    }
    t.log_prior.array() -= std::log(total);
    return t.finish(err);
}

}  // namespace ta
