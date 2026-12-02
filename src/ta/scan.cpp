#include "ta/scan.h"

#include "ta/io.h"
#include "ta/run.h"

#include "npz.h"

#include <QJsonArray>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace ta {

namespace {
constexpr double kNegInf = -std::numeric_limits<double>::infinity();
}

std::vector<int64_t> TileScanner::tileStarts(int64_t L, int64_t tile, int64_t stride) {
    std::vector<int64_t> s;
    if (tile <= 0 || stride <= 0) return s;
    for (int64_t a = 0; a + tile <= L; a += stride) s.push_back(a);
    return s;
}

namespace {
int64_t pointsOf(const TileConfig& tc) { return tc.k > 0 ? std::min<int64_t>(tc.k, tc.tile) : tc.tile; }
}

int64_t TileScanner::points() const { return pointsOf(tc_); }

namespace {
int64_t classCount(const std::vector<Variable>& vars) {
    int64_t n = 0;
    for (const Variable& v : vars) n += v.n_classes;
    return n;
}
}

int64_t TileScanner::statsBytes(const std::vector<Variable>& vars, int64_t L, const TileConfig& tc, bool with_null,
                                bool per_class) {
    const int64_t kinds = with_null ? 2 : 1;
    const int64_t T = static_cast<int64_t>(tileStarts(L, tc.tile, tc.stride).size());
    const int64_t V = static_cast<int64_t>(vars.size());
    int64_t b = kinds * ClassStats::bytes(vars, L) + L * 8
              + kinds * T * V * static_cast<int64_t>(sizeof(MetricsAcc) + 1);
    if (tc.k > 0) b += kinds * T * V * (pointsOf(tc) * 4 + 24) + L * 4;   // the points; one score curve
    else b += L * tc.tile * 8 * (1 + (per_class ? kinds * classCount(vars) : 0));   // the band(s)
    return b;
}

int64_t TileScanner::tileBytes(const std::vector<Variable>& vars, const TileConfig& tc, bool with_null, bool per_class) {
    const int64_t kinds = with_null ? 2 : 1, P = pointsOf(tc);
    int64_t b = 0;
    for (const Variable& v : vars) {
        const int64_t C = v.n_classes;
        b += (P * C + C + 2 * P) * 8 + P * 4 + 128;                 // the fitted template
        if (per_class) b += (2 * C * P * P + 3 * P * P + 2 * C * P) * 8;   // its covariances, factors, projection
        if (tc.k > 0) b += (P * P * (per_class ? C + 1 : 1) + C * P + C + P) * 8 + P * 4;   // its points' statistics
    }
    return kinds * b;
}

TileScanner::TileScanner(const std::vector<Variable>& vars, int64_t L, const TileConfig& tc, const FitConfig& fit,
                         bool with_null)
    : vars_(vars), L_(L), tc_(tc), starts_(tileStarts(L, tc.tile, tc.stride)), cfg_(fit), with_null_(with_null),
      real_(vars, L), shift_(static_cast<size_t>(L), 0.0) {
    if (with_null_) null_ = ClassStats(vars, L);
    if (tc_.k == 0) band_.assign(static_cast<size_t>(L * tc_.tile), 0.0);
    if (tc_.k == 0 && cfg_.perClass()) {
        const int kinds = with_null_ ? 2 : 1;
        int64_t off = 0;
        for (int k = 0; k < kinds; k++)
            for (const Variable& v : vars_) {
                class_band_of_.push_back(off);
                off += static_cast<int64_t>(v.n_classes) * L * tc_.tile;
            }
        class_band_.assign(static_cast<size_t>(off), 0.0);
    }
    const int kinds = with_null_ ? 2 : 1;
    const size_t n_slots = static_cast<size_t>(kinds) * starts_.size() * vars_.size();
    fitted_.assign(n_slots, 0);
    failure_.assign(static_cast<size_t>(kinds) * vars_.size(), std::string());
    acc_.assign(n_slots, MetricsAcc());
    log_prior_.assign(static_cast<size_t>(kinds) * vars_.size(), std::vector<double>());
}

size_t TileScanner::slot(int kind, int64_t t, size_t v) const {
    return (static_cast<size_t>(kind) * starts_.size() + static_cast<size_t>(t)) * vars_.size() + v;
}

void TileScanner::setRanges(const std::vector<std::pair<int64_t, int64_t>>& per_variable) {
    ranges_ = per_variable;
    const int kinds = with_null_ ? 2 : 1;
    for (size_t v = 0; v < vars_.size() && v < ranges_.size(); v++) {
        bool any = false;
        for (int64_t t = 0; t < tiles() && !any; t++) any = inRange(t, v);
        if (!any)
            for (int k = 0; k < kinds; k++)
                failure_[static_cast<size_t>(k) * vars_.size() + v] = "no tile fits inside its window";
    }
}

bool TileScanner::inRange(int64_t t, size_t v) const {
    if (v >= ranges_.size()) return true;
    const int64_t s0 = starts_[static_cast<size_t>(t)];
    return s0 >= ranges_[v].first && s0 + tc_.tile <= ranges_[v].second;
}

bool TileScanner::fitted(int kind, int64_t t, size_t v) const { return fitted_[slot(kind, t, v)] != 0; }

const std::string& TileScanner::failure(int kind, size_t v) const { return failure_[static_cast<size_t>(kind) * vars_.size() + v]; }

VarMetrics TileScanner::metrics(int kind, int64_t t, size_t v) const {
    if (!fitted(kind, t, v)) return VarMetrics{};
    return acc_[slot(kind, t, v)].finish(vars_[v].n_classes, log_prior_[static_cast<size_t>(kind) * vars_.size() + v]);
}

std::vector<int32_t> TileScanner::tilePoints(int kind, int64_t t, size_t v) const {
    if (tc_.k > 0) return pois_[slot(kind, t, v)];
    std::vector<int32_t> p(static_cast<size_t>(tc_.tile));
    std::iota(p.begin(), p.end(), static_cast<int32_t>(starts_[static_cast<size_t>(t)]));
    return p;
}

void TileScanner::addFit(const float* x, int64_t nb, const uint16_t* classes, const uint16_t* null_classes) {
    if (nb <= 0) return;
    if (!have_shift_) {
        for (int64_t s = 0; s < L_; s++) {
            double m = 0;
            for (int64_t i = 0; i < nb; i++) m += x[i * L_ + s];
            shift_[static_cast<size_t>(s)] = m / static_cast<double>(nb);
        }
        have_shift_ = true;
    }
    real_.add(x, nb, classes);
    if (with_null_) null_.add(x, nb, null_classes);
    if (tc_.k > 0) return;

    // The band: products of samples less than a tile apart, a chunk of
    // samples at a time (chunk × (chunk + W − 1) products, of which the band
    // needs chunk × W).
    const int64_t W = tc_.tile, B = std::max<int64_t>(W, 64);
    const int64_t chunks = (L_ + B - 1) / B;
    #pragma omp parallel for schedule(dynamic)
    for (int64_t k = 0; k < chunks; k++) {
        const int64_t a = k * B, rows = std::min(B, L_ - a), cols = std::min(B + W - 1, L_ - a);
        Eigen::MatrixXd X(nb, cols);
        for (int64_t i = 0; i < nb; i++)
            for (int64_t j = 0; j < cols; j++) X(i, j) = x[i * L_ + a + j] - shift_[static_cast<size_t>(a + j)];
        const Eigen::MatrixXd M = X.leftCols(rows).transpose() * X;
        for (int64_t i = 0; i < rows; i++)
            for (int64_t d = 0; d < W && i + d < cols; d++)
                band_[static_cast<size_t>((a + i) * W + d)] += M(i, i + d);
        if (class_band_.empty()) continue;
        // The same per class: each class's rows of the block together.
        const int kinds = with_null_ ? 2 : 1;
        const size_t V = vars_.size();
        for (int kind = 0; kind < kinds; kind++)
            for (size_t v = 0; v < V; v++) {
                const uint16_t* cl = kind ? null_classes : classes;
                std::vector<std::vector<int64_t>> by(static_cast<size_t>(vars_[v].n_classes));
                for (int64_t i = 0; i < nb; i++) {
                    const uint16_t c = cl[i * static_cast<int64_t>(V) + static_cast<int64_t>(v)];
                    if (c < by.size()) by[c].push_back(i);
                }
                for (size_t c = 0; c < by.size(); c++) {
                    if (by[c].empty()) continue;
                    Eigen::MatrixXd Xc(static_cast<Eigen::Index>(by[c].size()), cols);
                    for (size_t r = 0; r < by[c].size(); r++) Xc.row(static_cast<Eigen::Index>(r)) = X.row(by[c][r]);
                    const Eigen::MatrixXd Mc = Xc.leftCols(rows).transpose() * Xc;
                    double* cb = classBand(kind, v, static_cast<int32_t>(c));
                    for (int64_t i = 0; i < rows; i++)
                        for (int64_t d = 0; d < W && i + d < cols; d++)
                            cb[(a + i) * W + d] += Mc(i, i + d);
                }
            }
    }
}

double* TileScanner::classBand(int kind, size_t v, int32_t c) {
    return class_band_.data() + class_band_of_[static_cast<size_t>(kind) * vars_.size() + v]
         + static_cast<int64_t>(c) * L_ * tc_.tile;
}

const double* TileScanner::classBand(int kind, size_t v, int32_t c) const {
    return const_cast<TileScanner*>(this)->classBand(kind, v, c);
}

bool TileScanner::choosePoints(std::string& err) {
    if (tc_.k == 0) return true;
    const int kinds = with_null_ ? 2 : 1;
    const size_t V = vars_.size();
    pois_.assign(fitted_.size(), std::vector<int32_t>());
    std::vector<float> score;
    for (int kind = 0; kind < kinds; kind++)
        for (size_t v = 0; v < V; v++) {
            if (!scoreVariable(stats(kind), v, tc_.poi, cfg_.min_class_count, vars_[v].class_value, score, err)) {
                err = vars_[v].name + ": " + err;
                return false;
            }
            #pragma omp parallel for schedule(static)
            for (int64_t t = 0; t < tiles(); t++) {
                if (!inRange(t, v)) continue;
                const int64_t s0 = starts_[static_cast<size_t>(t)];
                const std::vector<float> part(score.begin() + s0, score.begin() + s0 + tc_.tile);
                std::vector<int32_t> p = topK(part, tc_.k, tc_.min_dist);
                for (int32_t& i : p) i += static_cast<int32_t>(s0);
                std::sort(p.begin(), p.end());
                pois_[slot(kind, t, v)] = std::move(p);
            }
        }
    return true;
}

void TileScanner::beginBatch(int64_t t0, int64_t t1) {
    const int kinds = with_null_ ? 2 : 1;
    t0_ = std::clamp<int64_t>(t0, 0, tiles());
    t1_ = std::clamp<int64_t>(t1, t0_, tiles());
    const size_t nb = static_cast<size_t>(t1_ - t0_);
    fits_.clear();
    fits_.resize(nb * static_cast<size_t>(kinds) * vars_.size());
    grams_.clear();
    if (tc_.k == 0) return;
    grams_.resize(nb * static_cast<size_t>(kinds));
    for (int64_t t = t0_; t < t1_; t++)
        for (int kind = 0; kind < kinds; kind++) {
            std::vector<std::vector<int32_t>> p(vars_.size());
            for (size_t v = 0; v < vars_.size(); v++) p[v] = pois_[slot(kind, t, v)];
            // a variable with no usable point gets one, so the gram is valid; its fit fails below
            for (auto& q : p) if (q.empty()) q.push_back(static_cast<int32_t>(starts_[static_cast<size_t>(t)]));
            grams_[static_cast<size_t>(t - t0_) * kinds + kind] = std::make_unique<PoiGram>(vars_, std::move(p), cfg_.perClass());
        }
}

void TileScanner::addPointFit(const float* x, int64_t nb, const uint16_t* classes, const uint16_t* null_classes) {
    if (nb <= 0 || grams_.empty()) return;
    const int kinds = with_null_ ? 2 : 1;
    #pragma omp parallel for schedule(dynamic)
    for (int64_t i = 0; i < static_cast<int64_t>(grams_.size()); i++)
        grams_[static_cast<size_t>(i)]->add(x, nb, L_, (i % kinds) ? null_classes : classes);
}

PoiGram::Var TileScanner::bandGram(int kind, int64_t t, size_t v) const {
    const ClassStats& st = stats(kind);
    const int64_t s0 = starts_[static_cast<size_t>(t)], W = tc_.tile;
    const int32_t C = vars_[v].n_classes;
    PoiGram::Var g;
    g.shift = Eigen::Map<const Eigen::VectorXd>(shift_.data() + s0, W);
    g.class_sum = Eigen::MatrixXd::Zero(C, W);
    g.class_n = Eigen::VectorXd::Zero(C);
    for (int32_t c = 0; c < C; c++) {
        const int64_t n = st.count(v, c);
        g.class_n(c) = static_cast<double>(n);
        if (n > 0)
            for (int64_t j = 0; j < W; j++)
                g.class_sum(c, j) = static_cast<double>(n) * (st.mean(v, c, s0 + j) - shift_[static_cast<size_t>(s0 + j)]);
    }
    g.gram.resize(W, W);
    for (int64_t i = 0; i < W; i++)
        for (int64_t j = 0; j <= i; j++)
            g.gram(i, j) = g.gram(j, i) = band_[static_cast<size_t>((s0 + j) * W + (i - j))];
    if (!class_band_.empty()) {
        g.class_gram.assign(static_cast<size_t>(C), Eigen::MatrixXd(W, W));
        for (int32_t c = 0; c < C; c++) {
            const double* cb = classBand(kind, v, c);
            Eigen::MatrixXd& G = g.class_gram[static_cast<size_t>(c)];
            for (int64_t i = 0; i < W; i++)
                for (int64_t j = 0; j <= i; j++) G(i, j) = G(j, i) = cb[(s0 + j) * W + (i - j)];
        }
    }
    g.n = st.total();
    return g;
}

bool TileScanner::tileGram(int kind, int64_t t, size_t v, PoiGram::Var& g, std::vector<int32_t>& pois) const {
    pois = tilePoints(kind, t, v);
    if (tc_.k == 0) {
        g = bandGram(kind, t, v);
        return true;
    }
    if (t < t0_ || t >= t1_ || grams_.empty() || pois.empty()) return false;
    const int kinds = with_null_ ? 2 : 1;
    g = grams_[static_cast<size_t>(t - t0_) * kinds + kind]->var(v);
    return true;
}

bool TileScanner::tileTemplate(int kind, int64_t t, size_t v, Template& out, std::string& err) const {
    PoiGram::Var g;
    std::vector<int32_t> pois;
    if (!tileGram(kind, t, v, g, pois)) { err = "the tile has no points, or isn't in the current batch"; return false; }
    return fitTemplate(g, pois, vars_[v], cfg_, out, err);
}

bool TileScanner::fit(const std::function<bool(int64_t, int64_t)>& progress, std::string& err) {
    if (real_.total() < 3) { err = "Fewer than 3 traces to fit on."; return false; }
    const int kinds = with_null_ ? 2 : 1;
    const size_t V = vars_.size();
    // A few tiles per thread between progress calls (and the chance to cancel).
    const int64_t step = 16;
    for (int64_t a = t0_; a < t1_; a += step) {
        const int64_t b = std::min(t1_, a + step);
        #pragma omp parallel for schedule(dynamic)
        for (int64_t t = a; t < b; t++)
            for (int k = 0; k < kinds; k++)
                for (size_t v = 0; v < V; v++) {
                    if (!inRange(t, v)) continue;
                    PoiGram::Var g;
                    std::vector<int32_t> pois;
                    Template tm;
                    std::string e = "no point of the tile has a usable score";
                    if (!tileGram(k, t, v, g, pois) || !fitTemplate(g, pois, vars_[v], cfg_, tm, e)) {
                        #pragma omp critical(scan_failure)
                        {
                            std::string& f = failure_[static_cast<size_t>(k) * V + v];
                            if (f.empty()) f = e;
                        }
                        continue;
                    }
                    // logits = (x − center)·weights + offset, the same as
                    // Template::score; center is the points' mean over all
                    // fit traces (tm.center may differ from it by rounding).
                    Fitted& f = fits_[(static_cast<size_t>(t - t0_) * kinds + k) * V + v];
                    f.center.resize(static_cast<Eigen::Index>(pois.size()));
                    for (size_t j = 0; j < pois.size(); j++) f.center(static_cast<Eigen::Index>(j)) = real_.totalMean(pois[j]);
                    f.weights = tm.proj * tm.A;
                    const Eigen::RowVectorXd dc = tm.center.transpose() - f.center;
                    f.offset.resize(f.weights.cols());
                    for (Eigen::Index c = 0; c < f.weights.cols(); c++)
                        f.offset(c) = tm.b(c) + tm.log_prior(c) - dc.dot(f.weights.col(c));
                    f.pois = std::move(pois);
                    fitted_[slot(k, t, v)] = 1;
                    #pragma omp critical(scan_prior)
                    {
                        auto& lp = log_prior_[static_cast<size_t>(k) * V + v];
                        if (lp.empty()) lp.assign(tm.log_prior.data(), tm.log_prior.data() + tm.log_prior.size());
                    }
                    if (tm.perClass()) f.quad = std::make_shared<const Template>(std::move(tm));
                }
        if (progress && !progress(b - t0_, t1_ - t0_)) { err = "Cancelled."; return false; }
    }
    grams_.clear();   // the templates are all the score pass needs
    return true;
}

void TileScanner::addTest(const float* x, int64_t nb, const uint16_t* classes) {
    if (nb <= 0 || t1_ <= t0_) return;
    const int kinds = with_null_ ? 2 : 1;
    const size_t V = vars_.size();
    #pragma omp parallel for schedule(dynamic)
    for (int64_t t = t0_; t < t1_; t++) {
        Eigen::MatrixXd X, lg;
        const std::vector<int32_t>* gathered = nullptr;   // the points X holds (k = 0: shared by all)
        std::vector<float> row;
        for (int k = 0; k < kinds; k++)
            for (size_t v = 0; v < V; v++) {
                if (!fitted_[slot(k, t, v)]) continue;
                const Fitted& f = fits_[(static_cast<size_t>(t - t0_) * kinds + k) * V + v];
                const Eigen::Index P = static_cast<Eigen::Index>(f.pois.size());
                if (f.quad) {   // per-class covariances: the template scores each trace
                    const int32_t C = vars_[v].n_classes;
                    std::vector<float> xp(static_cast<size_t>(P));
                    std::vector<double> lp(static_cast<size_t>(C));
                    row.resize(static_cast<size_t>(C));
                    MetricsAcc& acc = acc_[slot(k, t, v)];
                    for (int64_t i = 0; i < nb; i++) {
                        const uint16_t y = classes[i * static_cast<int64_t>(V) + static_cast<int64_t>(v)];
                        if (y == kUnknownClass || y >= C) continue;
                        for (Eigen::Index j = 0; j < P; j++) xp[static_cast<size_t>(j)] = x[i * L_ + f.pois[static_cast<size_t>(j)]];
                        f.quad->score(xp.data(), lp.data());
                        for (int32_t c = 0; c < C; c++) row[static_cast<size_t>(c)] = static_cast<float>(lp[static_cast<size_t>(c)]);
                        acc.addRow(row.data(), C, y);
                    }
                    continue;
                }
                if (!gathered || *gathered != f.pois) {
                    X.resize(nb, P);
                    for (int64_t i = 0; i < nb; i++)
                        for (Eigen::Index j = 0; j < P; j++) X(i, j) = x[i * L_ + f.pois[static_cast<size_t>(j)]] - f.center(j);
                    gathered = &f.pois;
                }
                lg.noalias() = X * f.weights;
                lg.rowwise() += f.offset;
                const int32_t C = vars_[v].n_classes;
                row.resize(static_cast<size_t>(C));
                MetricsAcc& acc = acc_[slot(k, t, v)];
                for (int64_t i = 0; i < nb; i++) {
                    const uint16_t y = classes[i * static_cast<int64_t>(V) + static_cast<int64_t>(v)];
                    if (y == kUnknownClass || y >= C) continue;
                    double m = kNegInf;
                    for (int32_t c = 0; c < C; c++) m = std::max(m, lg(i, c));
                    double s = 0;
                    for (int32_t c = 0; c < C; c++) if (std::isfinite(lg(i, c))) s += std::exp(lg(i, c) - m);
                    const double lse = m + std::log(s);
                    for (int32_t c = 0; c < C; c++) {
                        const double l = lg(i, c);
                        row[static_cast<size_t>(c)] = static_cast<float>(std::isfinite(l) ? l - lse : kNegInf);
                    }
                    acc.addRow(row.data(), C, y);
                }
            }
    }
}

// ---- trs-cli ta scan ----

namespace {

std::string fmt(const char* f, double a, double b = 0, double c = 0, double d = 0) {
    char buf[256];
    std::snprintf(buf, sizeof buf, f, a, b, c, d);
    return buf;
}

QJsonArray strings(const std::vector<std::string>& v) {
    QJsonArray a;
    for (const std::string& s : v) a.append(QString::fromStdString(s));
    return a;
}

}  // namespace

bool runScan(const ScanStep& step, const RunSettings& rs, const Progress& progress, const Log& log,
             std::string& err) {
#ifdef _OPENMP
    omp_set_num_threads(rs.threads);
#endif
    if (step.targets.empty()) { err = "Give at least one --target."; return false; }
    if (step.tiles.empty()) { err = "Give --tile, the width of the scanned windows in samples (a list compares sizes)."; return false; }
    Dataset ds;
    std::vector<std::pair<int64_t, int64_t>> range;   // per target: its window in the dataset
    if (!openDatasetFor(step.data, step.targets, ds, range, err)) return false;
    const int64_t budget = memBudget(rs);
    VariableSet vs;
    if (!buildVariables(step.targets, *ds.file, ds.traces, vs, err)) return false;
    const size_t V = vs.vars.size();
    std::vector<std::pair<int64_t, int64_t>> var_range(V);
    for (size_t v = 0; v < V; v++) var_range[v] = range[static_cast<size_t>(vs.vars[v].spec)];
    for (int64_t W : step.tiles)
        if (W > ds.L) {
            err = "--tile " + std::to_string(W) + " is longer than the window (" + std::to_string(ds.L) + " samples).";
            return false;
        }

    // The split, the same for every tile size: a seeded shuffle of the
    // traces with every label known.
    const std::vector<int64_t> known = knownRows(vs, ds.traces.size());
    const int64_t N = static_cast<int64_t>(known.size());
    std::vector<int32_t> order(static_cast<size_t>(N));
    std::iota(order.begin(), order.end(), 0);
    shuffleTraces(order, static_cast<uint64_t>(step.split_seed));
    const int64_t n_test = std::llround(step.holdout * static_cast<double>(N));
    std::vector<int64_t> test_pos, fit_pos;
    for (int64_t i = 0; i < N; i++)
        (i < n_test ? test_pos : fit_pos).push_back(known[static_cast<size_t>(order[static_cast<size_t>(i)])]);
    std::sort(test_pos.begin(), test_pos.end());
    std::sort(fit_pos.begin(), fit_pos.end());
    const bool with_null = step.null_seed >= 0;
    // The control: each fit trace gets the labels of another fit trace.
    std::vector<int32_t> perm(fit_pos.size());
    std::iota(perm.begin(), perm.end(), 0);
    if (with_null) shuffleTraces(perm, static_cast<uint64_t>(step.null_seed));

    std::vector<uint16_t> cls, ncls;
    auto fitClasses = [&](int64_t nb, const int64_t* at) {
        cls.resize(static_cast<size_t>(nb) * V);
        ncls.resize(static_cast<size_t>(nb) * V);
        for (int64_t i = 0; i < nb; i++) {
            const size_t j = static_cast<size_t>(at[i]);
            std::copy_n(vs.classes.begin() + fit_pos[j] * static_cast<int64_t>(V), V, cls.begin() + i * static_cast<int64_t>(V));
            std::copy_n(vs.classes.begin() + fit_pos[static_cast<size_t>(perm[j])] * static_cast<int64_t>(V), V,
                        ncls.begin() + i * static_cast<int64_t>(V));
        }
    };
    auto prog = [&](const std::string& what) {
        return [&progress, what](int64_t d, int64_t t) { return !progress || progress(what.c_str(), d, t); };
    };
    auto where = [&](int64_t a, int64_t W) {
        std::string s = fmt("[%.0f, %.0f)", static_cast<double>(a), static_cast<double>(a + W));
        if (ds.pipeline.empty()) s += fmt(" (raw %.0f)", static_cast<double>(ds.first_sample + a));
        return s;
    };

    NpzEntries out;
    QJsonArray sizes;
    DropCounts drops;
    // Per variable, its best tile over every size.
    struct Best { double pi = -INFINITY, null_max = -INFINITY; int64_t start = -1, W = 0; };
    std::vector<Best> overall(V);
    const double nan = std::numeric_limits<double>::quiet_NaN();

    for (size_t si = 0; si < step.tiles.size(); si++) {
        TileConfig tc;
        tc.tile = step.tiles[si];
        tc.stride = step.stride > 0 ? step.stride : std::max<int64_t>(1, tc.tile / 2);
        tc.k = step.k;
        tc.min_dist = step.min_dist;
        tc.poi = step.poi;
        const int64_t W = tc.tile, S = tc.stride, P = tc.k > 0 ? std::min<int64_t>(tc.k, W) : W;
        if (n_test < 2 || static_cast<int64_t>(fit_pos.size()) <= P) {
            err = "Too few traces: " + std::to_string(fit_pos.size()) + " to fit and " + std::to_string(n_test)
                + " to score; fitting needs more traces than a template has points (" + std::to_string(P)
                + "; use --k for wide tiles), and scoring at least 2.";
            return false;
        }
        const int64_t T = static_cast<int64_t>(TileScanner::tileStarts(ds.L, W, S).size());
        // What stays for the scan; the rest of the budget goes to reading
        // blocks of traces (a quarter, at most 256 MB) and to batches of tiles.
        const int64_t fixed = TileScanner::statsBytes(vs.vars, ds.L, tc, with_null, step.fit.perClass());
        const int64_t per_tile = TileScanner::tileBytes(vs.vars, tc, with_null, step.fit.perClass());
        const int64_t io = std::min<int64_t>(budget / 4, int64_t(256) << 20);
        const int64_t room = budget - fixed - io;
        if (room < per_tile) {
            err = "The scan's statistics for --tile " + std::to_string(W) + " need " + formatBytes(fixed)
                + " of the memory budget of " + formatBytes(budget) + ". "
                + (tc.k == 0 && W > 200 ? "Use --k for wide tiles, or a" : "Use a")
                + " narrower --window, fewer targets, --null-seed off, or raise --mem.";
            return false;
        }
        const int64_t batch = std::min<int64_t>(T, room / per_tile);
        const int64_t passes = (T + batch - 1) / batch;
        log("tile " + std::to_string(W) + ": " + std::to_string(T) + " tiles every " + std::to_string(S) + " over "
            + std::to_string(ds.L) + " samples, templates on "
            + (tc.k > 0 ? "the " + std::to_string(P) + " best points (" + poiMethodName(tc.poi) + ")" : "every sample")
            + ", covariance " + covName(step.fit.cov_pooled)
            + "; " + std::to_string(V) + " variables; fit on " + std::to_string(fit_pos.size()) + " traces, scored on "
            + std::to_string(n_test) + (with_null ? "; control: shuffled labels" : "") + "; memory "
            + formatBytes(fixed + batch * per_tile)
            + (passes > 1 ? "; " + std::to_string(passes) + " batches of tiles" : ""));

        TileScanner sc(vs.vars, ds.L, tc, step.fit, with_null);
        sc.setRanges(var_range);
        const std::string tag = step.tiles.size() > 1 ? " (tile " + std::to_string(W) + ")" : "";
        DropCounts d1;
        if (!streamRows(ds, fit_pos, budget - fixed, prog("scan: fit pass" + tag),
                        [&](const float* x, int64_t nb, const int64_t* at) {
                            fitClasses(nb, at);
                            sc.addFit(x, nb, cls.data(), ncls.data());
                            return true;
                        }, d1, err))
            return false;
        if (!sc.choosePoints(err)) return false;
        const int64_t stream_budget = budget - fixed - batch * per_tile;
        DropCounts d2;
        for (int64_t t0 = 0; t0 < T; t0 += batch) {
            const int64_t t1 = std::min(T, t0 + batch);
            const std::string btag = tag + (passes > 1 ? " batch " + std::to_string(t0 / batch + 1) + "/" + std::to_string(passes) : "");
            sc.beginBatch(t0, t1);
            DropCounts dp;
            if (sc.needsPointPass()
                && !streamRows(ds, fit_pos, stream_budget, prog("scan: points" + btag),
                               [&](const float* x, int64_t nb, const int64_t* at) {
                                   fitClasses(nb, at);
                                   sc.addPointFit(x, nb, cls.data(), ncls.data());
                                   return true;
                               }, dp, err))
                return false;
            if (!sc.fit(prog("scan: templates" + btag), err)) return false;
            DropCounts dt;
            if (!streamRows(ds, test_pos, stream_budget, prog("scan: score pass" + btag),
                            [&](const float* x, int64_t nb, const int64_t* at) {
                                cls.resize(static_cast<size_t>(nb) * V);
                                for (int64_t i = 0; i < nb; i++)
                                    std::copy_n(vs.classes.begin() + test_pos[static_cast<size_t>(at[i])] * static_cast<int64_t>(V), V,
                                                cls.begin() + i * static_cast<int64_t>(V));
                                sc.addTest(x, nb, cls.data());
                                return true;
                            }, dt, err))
                return false;
            if (t0 == 0) d2 = dt;   // every pass drops the same traces
        }
        if (si == 0) {
            drops = d1;
            drops.discarded += d2.discarded;
            drops.read_failed += d2.read_failed;
            drops.edge += d2.edge;
            drops.nonfinite += d2.nonfinite;
            if (drops.total()) log("left out: " + drops.describe());
        }

        // Results: variables × tiles.
        const size_t VT = V * static_cast<size_t>(T);
        std::vector<double> pi(VT, nan), acc(VT, nan), l2r(VT, nan), null_pi(with_null ? VT : 0, nan);
        for (size_t v = 0; v < V; v++)
            for (int64_t t = 0; t < T; t++) {
                const size_t i = v * static_cast<size_t>(T) + static_cast<size_t>(t);
                if (sc.fitted(0, t, v)) {
                    const VarMetrics m = sc.metrics(0, t, v);
                    pi[i] = m.pi;
                    acc[i] = m.accuracy;
                    l2r[i] = m.mean_log2_rank;
                }
                if (with_null && sc.fitted(1, t, v)) null_pi[i] = sc.metrics(1, t, v).pi;
            }
        struct VBest { double pi = -INFINITY, null_max = -INFINITY; int64_t t = -1, above = 0; };
        std::vector<VBest> best(V);
        for (size_t v = 0; v < V; v++) {
            VBest& b = best[v];
            for (int64_t t = 0; t < T; t++) {
                const size_t i = v * static_cast<size_t>(T) + static_cast<size_t>(t);
                if (std::isfinite(pi[i]) && pi[i] > b.pi) { b.pi = pi[i]; b.t = t; }
                if (with_null && std::isfinite(null_pi[i])) b.null_max = std::max(b.null_max, null_pi[i]);
            }
            if (with_null)
                for (int64_t t = 0; t < T; t++) {
                    const size_t i = v * static_cast<size_t>(T) + static_cast<size_t>(t);
                    b.above += std::isfinite(pi[i]) && pi[i] > std::max(0.0, b.null_max);   // and better than the prior
                }
            if (b.t >= 0 && b.pi > overall[v].pi)
                overall[v] = {b.pi, b.null_max, sc.starts()[static_cast<size_t>(b.t)], W};
        }
        std::vector<size_t> byv(V);
        std::iota(byv.begin(), byv.end(), 0);
        std::stable_sort(byv.begin(), byv.end(), [&](size_t a, size_t b) { return best[a].pi > best[b].pi; });
        log("strongest variables (held-out perceived information of their best tile, bits per trace):");
        for (size_t k = 0; k < std::min<size_t>(V, 8); k++) {
            const size_t v = byv[k];
            const VBest& b = best[v];
            if (b.t < 0) { log("  " + vs.vars[v].name + ": no tile could be fitted (" + sc.failure(0, v) + ")"); continue; }
            std::string line = "  " + vs.vars[v].name
                + fmt("  PI %.3f, accuracy %.3f at ", b.pi, acc[v * static_cast<size_t>(T) + static_cast<size_t>(b.t)])
                + where(sc.starts()[static_cast<size_t>(b.t)], W);
            if (with_null)
                line += fmt("; control's best %.3f, ", b.null_max) + std::to_string(b.above)
                      + (b.above == 1 ? " tile above it and 0" : " tiles above it and 0");
            log(line);
        }
        if (V > 8) log("  (" + std::to_string(V - 8) + " more variables in the output file)");
        if (V > 1) {
            std::vector<double> sum(static_cast<size_t>(T), 0.0);
            for (size_t v = 0; v < V; v++)
                for (int64_t t = 0; t < T; t++) {
                    const double p = pi[v * static_cast<size_t>(T) + static_cast<size_t>(t)];
                    if (std::isfinite(p)) sum[static_cast<size_t>(t)] += std::max(0.0, p);
                }
            std::vector<int64_t> byt(static_cast<size_t>(T));
            std::iota(byt.begin(), byt.end(), 0);
            std::stable_sort(byt.begin(), byt.end(), [&](int64_t a, int64_t b) { return sum[static_cast<size_t>(a)] > sum[static_cast<size_t>(b)]; });
            log("tiles with the most information over all variables (sum of positive PI):");
            for (size_t k = 0; k < std::min<size_t>(static_cast<size_t>(T), 5); k++)
                log("  " + where(sc.starts()[static_cast<size_t>(byt[k])], W) + fmt("  %.3f bits", sum[static_cast<size_t>(byt[k])]));
        }

        const std::string suf = "_" + std::to_string(W);
        const std::vector<int64_t> shape{static_cast<int64_t>(V), T};
        const auto& st = sc.starts();
        out.push_back({"starts" + suf + ".npy", buildNpyBytesND("<i8", {T}, st.data(), st.size() * 8)});
        out.push_back({"pi" + suf + ".npy", buildNpyBytesND("<f8", shape, pi.data(), pi.size() * 8)});
        out.push_back({"accuracy" + suf + ".npy", buildNpyBytesND("<f8", shape, acc.data(), acc.size() * 8)});
        out.push_back({"mean_log2_rank" + suf + ".npy", buildNpyBytesND("<f8", shape, l2r.data(), l2r.size() * 8)});
        if (with_null) out.push_back({"null_pi" + suf + ".npy", buildNpyBytesND("<f8", shape, null_pi.data(), null_pi.size() * 8)});
        if (tc.k > 0) {   // each tile's points per variable (window indices, −1 = none)
            std::vector<int32_t> pts(VT * static_cast<size_t>(P), -1);
            for (size_t v = 0; v < V; v++)
                for (int64_t t = 0; t < T; t++) {
                    const std::vector<int32_t> p = sc.tilePoints(0, t, v);
                    std::copy(p.begin(), p.end(), pts.begin() + static_cast<int64_t>((v * static_cast<size_t>(T) + static_cast<size_t>(t)) * static_cast<size_t>(P)));
                }
            out.push_back({"points" + suf + ".npy", buildNpyBytesND("<i4", {static_cast<int64_t>(V), T, P}, pts.data(), pts.size() * 4)});
        }
        QJsonObject sz;
        sz["tile"] = static_cast<double>(W);
        sz["stride"] = static_cast<double>(S);
        sz["tiles"] = static_cast<double>(T);
        sizes.append(sz);
    }

    if (step.tiles.size() > 1) {
        std::vector<size_t> byv(V);
        std::iota(byv.begin(), byv.end(), 0);
        std::stable_sort(byv.begin(), byv.end(), [&](size_t a, size_t b) { return overall[a].pi > overall[b].pi; });
        log("best tile over all sizes (held-out PI is comparable across sizes):");
        for (size_t k = 0; k < std::min<size_t>(V, 8); k++) {
            const size_t v = byv[k];
            const Best& b = overall[v];
            if (b.start < 0) continue;
            log("  " + vs.vars[v].name + fmt("  PI %.3f with tile %.0f at ", b.pi, static_cast<double>(b.W)) + where(b.start, b.W)
                + (with_null ? fmt("; that size's control best %.3f", b.null_max) : ""));
        }
    }
    if (with_null)
        log("a tile beats chance only if its PI clearly exceeds the control's best: what the same number of "
            "tiles reaches on shuffled labels. Confirm a find with profile + attack on traces the scan didn't use.");

    if (step.out.empty()) return true;
    std::vector<int32_t> fit_tr, test_tr;
    for (int64_t p : fit_pos) fit_tr.push_back(ds.traces[static_cast<size_t>(p)]);
    for (int64_t p : test_pos) test_tr.push_back(ds.traces[static_cast<size_t>(p)]);
    out.push_back({"fit_traces.npy", buildNpyBytesND("<i4", {static_cast<int64_t>(fit_tr.size())}, fit_tr.data(), fit_tr.size() * 4)});
    out.push_back({"test_traces.npy", buildNpyBytesND("<i4", {static_cast<int64_t>(test_tr.size())}, test_tr.data(), test_tr.size() * 4)});

    QJsonObject meta;
    meta["format"] = "trs-ta-scan";
    meta["version"] = 1;
    QJsonArray names, classes;
    for (const Variable& v : vs.vars) {
        names.append(QString::fromStdString(v.name));
        classes.append(v.n_classes);
    }
    meta["variables"] = names;
    meta["n_classes"] = classes;
    meta["targets"] = strings(step.targets);
    meta["sizes"] = sizes;
    meta["k"] = step.k;
    meta["min_dist"] = step.min_dist;
    meta["poi"] = poiMethodName(step.poi);
    meta["first_sample"] = static_cast<double>(ds.first_sample);
    meta["raw_ns"] = static_cast<double>(ds.raw_ns);
    meta["samples"] = static_cast<double>(ds.L);
    meta["pipeline"] = pipelineJson(step.data.chain);
    meta["shifts"] = !step.data.shifts.empty();
    meta["shift_source"] = QString::fromStdString(ds.shift_source);
    meta["files"] = strings(step.data.files);
    meta["traces"] = QString::fromStdString(step.data.traces);
    meta["shuffle"] = static_cast<double>(step.data.shuffle_seed);
    meta["split_file"] = QString::fromStdString(step.data.split_file);
    meta["require"] = QString::fromStdString(step.data.require);
    meta["holdout"] = step.holdout;
    meta["split_seed"] = static_cast<double>(step.split_seed);
    meta["null_seed"] = static_cast<double>(step.null_seed);
    meta["n_fit"] = static_cast<double>(fit_pos.size());
    meta["n_test"] = static_cast<double>(n_test);
    meta["dropped"] = QString::fromStdString(drops.describe());
    QJsonObject fit;
    fit["shrink"] = QString::fromStdString(step.fit.shrink);
    fit["ridge"] = step.fit.ridge;
    fit["prior"] = QString::fromStdString(step.fit.prior);
    fit["min_class_count"] = step.fit.min_class_count;
    fit["missing"] = QString::fromStdString(step.fit.missing);
    fit["cov"] = QString::fromStdString(covName(step.fit.cov_pooled));
    meta["fit"] = fit;
    addMeta(out, meta);
    return writeNpz(step.out, out, err);
}

}  // namespace ta
