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

int64_t TileScanner::statsBytes(const std::vector<Variable>& vars, int64_t L, int64_t tile, int64_t stride,
                                bool with_null) {
    const int64_t kinds = with_null ? 2 : 1;
    const int64_t T = static_cast<int64_t>(tileStarts(L, tile, stride).size());
    return kinds * ClassStats::bytes(vars, L)
         + (L * tile + L) * 8
         + kinds * T * static_cast<int64_t>(vars.size()) * static_cast<int64_t>(sizeof(MetricsAcc) + 1);
}

int64_t TileScanner::tileBytes(const std::vector<Variable>& vars, int64_t tile, bool with_null) {
    int64_t cols = 0;
    for (const Variable& v : vars) cols += v.n_classes;
    cols *= with_null ? 2 : 1;
    return (tile * cols + cols + tile) * 8;
}

TileScanner::TileScanner(const std::vector<Variable>& vars, int64_t L, int64_t tile, int64_t stride,
                         const FitConfig& fit, bool with_null)
    : vars_(vars), L_(L), W_(tile), starts_(tileStarts(L, tile, stride)), cfg_(fit), with_null_(with_null),
      real_(vars, L), shift_(static_cast<size_t>(L), 0.0), band_(static_cast<size_t>(L * tile), 0.0) {
    if (with_null_) null_ = ClassStats(vars, L);
    const int kinds = with_null_ ? 2 : 1;
    for (int k = 0; k < kinds; k++)
        for (const Variable& v : vars_) {
            col_of_.push_back(cols_);
            cols_ += v.n_classes;
        }
    const size_t n_slots = static_cast<size_t>(kinds) * starts_.size() * vars_.size();
    fitted_.assign(n_slots, 0);
    failure_.assign(static_cast<size_t>(kinds) * vars_.size(), std::string());
    acc_.assign(n_slots, MetricsAcc());
    log_prior_.assign(static_cast<size_t>(kinds) * vars_.size(), std::vector<double>());
}

size_t TileScanner::slot(int kind, int64_t t, size_t v) const {
    return (static_cast<size_t>(kind) * starts_.size() + static_cast<size_t>(t)) * vars_.size() + v;
}

bool TileScanner::fitted(int kind, int64_t t, size_t v) const { return fitted_[slot(kind, t, v)] != 0; }

const std::string& TileScanner::failure(int kind, size_t v) const { return failure_[static_cast<size_t>(kind) * vars_.size() + v]; }

VarMetrics TileScanner::metrics(int kind, int64_t t, size_t v) const {
    if (!fitted(kind, t, v)) return VarMetrics{};
    return acc_[slot(kind, t, v)].finish(vars_[v].n_classes, log_prior_[static_cast<size_t>(kind) * vars_.size() + v]);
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

    // The band: products of samples less than a tile apart, a chunk of
    // samples at a time (chunk × (chunk + W − 1) products, of which the band
    // needs chunk × W).
    const int64_t B = std::max<int64_t>(W_, 64);
    const int64_t chunks = (L_ + B - 1) / B;
    #pragma omp parallel for schedule(dynamic)
    for (int64_t k = 0; k < chunks; k++) {
        const int64_t a = k * B, rows = std::min(B, L_ - a), cols = std::min(B + W_ - 1, L_ - a);
        Eigen::MatrixXd X(nb, cols);
        for (int64_t i = 0; i < nb; i++)
            for (int64_t j = 0; j < cols; j++) X(i, j) = x[i * L_ + a + j] - shift_[static_cast<size_t>(a + j)];
        const Eigen::MatrixXd M = X.leftCols(rows).transpose() * X;
        for (int64_t i = 0; i < rows; i++)
            for (int64_t d = 0; d < W_ && i + d < cols; d++)
                band_[static_cast<size_t>((a + i) * W_ + d)] += M(i, i + d);
    }
}

PoiGram::Var TileScanner::tileGram(const ClassStats& st, int64_t t, size_t v) const {
    const int64_t s0 = starts_[static_cast<size_t>(t)];
    const int32_t C = vars_[v].n_classes;
    PoiGram::Var g;
    g.shift = Eigen::Map<const Eigen::VectorXd>(shift_.data() + s0, W_);
    g.class_sum = Eigen::MatrixXd::Zero(C, W_);
    g.class_n = Eigen::VectorXd::Zero(C);
    for (int32_t c = 0; c < C; c++) {
        const int64_t n = st.count(v, c);
        g.class_n(c) = static_cast<double>(n);
        if (n > 0)
            for (int64_t j = 0; j < W_; j++)
                g.class_sum(c, j) = static_cast<double>(n) * (st.mean(v, c, s0 + j) - shift_[static_cast<size_t>(s0 + j)]);
    }
    g.gram.resize(W_, W_);
    for (int64_t i = 0; i < W_; i++)
        for (int64_t j = 0; j <= i; j++)
            g.gram(i, j) = g.gram(j, i) = band_[static_cast<size_t>((s0 + j) * W_ + (i - j))];
    g.n = st.total();
    return g;
}

bool TileScanner::tileTemplate(int kind, int64_t t, size_t v, Template& out, std::string& err) const {
    std::vector<int32_t> pois(static_cast<size_t>(W_));
    std::iota(pois.begin(), pois.end(), 0);
    return fitTemplate(tileGram(kind ? null_ : real_, t, v), pois, vars_[v], cfg_, out, err);
}

bool TileScanner::fit(int64_t t0, int64_t t1, const std::function<bool(int64_t, int64_t)>& progress,
                      std::string& err) {
    if (real_.total() < 3) { err = "Fewer than 3 traces to fit on."; return false; }
    const int kinds = with_null_ ? 2 : 1;
    const size_t V = vars_.size();
    t0_ = std::clamp<int64_t>(t0, 0, tiles());
    t1_ = std::clamp<int64_t>(t1, t0_, tiles());
    const size_t nb = static_cast<size_t>(t1_ - t0_);
    weights_.assign(nb, Eigen::MatrixXd());
    offset_.assign(nb, Eigen::RowVectorXd());
    center_.assign(nb, Eigen::RowVectorXd());
    std::vector<int32_t> pois(static_cast<size_t>(W_));
    std::iota(pois.begin(), pois.end(), 0);

    // A few tiles per thread between progress calls (and the chance to cancel).
    const int64_t step = 16;
    for (int64_t a = t0_; a < t1_; a += step) {
        const int64_t b = std::min(t1_, a + step);
        #pragma omp parallel for schedule(dynamic)
        for (int64_t t = a; t < b; t++) {
            const size_t bi = static_cast<size_t>(t - t0_);
            const int64_t s0 = starts_[static_cast<size_t>(t)];
            Eigen::RowVectorXd center(W_);
            for (int64_t j = 0; j < W_; j++) center(j) = real_.totalMean(s0 + j);
            Eigen::MatrixXd W = Eigen::MatrixXd::Zero(W_, cols_);
            Eigen::RowVectorXd off = Eigen::RowVectorXd::Constant(cols_, kNegInf);
            for (int k = 0; k < kinds; k++)
                for (size_t v = 0; v < V; v++) {
                    Template tm;
                    std::string e;
                    if (!fitTemplate(tileGram(k ? null_ : real_, t, v), pois, vars_[v], cfg_, tm, e)) {
                        #pragma omp critical(scan_failure)
                        {
                            std::string& f = failure_[static_cast<size_t>(k) * V + v];
                            if (f.empty()) f = e;
                        }
                        continue;
                    }
                    // logits = (x − center)·Weff + off, the same as Template::score
                    // (whose center may differ from ours by rounding).
                    const Eigen::MatrixXd Weff = tm.proj * tm.A;                 // W × C
                    const Eigen::RowVectorXd dc = tm.center.transpose() - center;
                    const int64_t c0 = col_of_[static_cast<size_t>(k) * V + v];
                    W.middleCols(c0, Weff.cols()) = Weff;
                    for (Eigen::Index c = 0; c < Weff.cols(); c++)
                        off(c0 + c) = tm.b(c) + tm.log_prior(c) - dc.dot(Weff.col(c));
                    fitted_[slot(k, t, v)] = 1;
                    #pragma omp critical(scan_prior)
                    {
                        auto& lp = log_prior_[static_cast<size_t>(k) * V + v];
                        if (lp.empty()) lp.assign(tm.log_prior.data(), tm.log_prior.data() + tm.log_prior.size());
                    }
                }
            weights_[bi] = std::move(W);
            offset_[bi] = std::move(off);
            center_[bi] = std::move(center);
        }
        if (progress && !progress(b - t0_, t1_ - t0_)) { err = "Cancelled."; return false; }
    }
    return true;
}

void TileScanner::addTest(const float* x, int64_t nb, const uint16_t* classes) {
    if (nb <= 0 || t1_ <= t0_) return;
    const int kinds = with_null_ ? 2 : 1;
    const size_t V = vars_.size();
    #pragma omp parallel for schedule(dynamic)
    for (int64_t t = t0_; t < t1_; t++) {
        const size_t bi = static_cast<size_t>(t - t0_);
        const int64_t s0 = starts_[static_cast<size_t>(t)];
        Eigen::MatrixXd X(nb, W_);
        for (int64_t i = 0; i < nb; i++)
            for (int64_t j = 0; j < W_; j++) X(i, j) = x[i * L_ + s0 + j] - center_[bi](j);
        Eigen::MatrixXd lg = X * weights_[bi];
        lg.rowwise() += offset_[bi];
        std::vector<float> row;
        for (int k = 0; k < kinds; k++)
            for (size_t v = 0; v < V; v++) {
                if (!fitted_[slot(k, t, v)]) continue;
                const int32_t C = vars_[v].n_classes;
                const int64_t c0 = col_of_[static_cast<size_t>(k) * V + v];
                row.resize(static_cast<size_t>(C));
                MetricsAcc& acc = acc_[slot(k, t, v)];
                for (int64_t i = 0; i < nb; i++) {
                    const uint16_t y = classes[i * static_cast<int64_t>(V) + static_cast<int64_t>(v)];
                    if (y == kUnknownClass || y >= C) continue;
                    double m = kNegInf;
                    for (int32_t c = 0; c < C; c++) m = std::max(m, lg(i, c0 + c));
                    double s = 0;
                    for (int32_t c = 0; c < C; c++) if (std::isfinite(lg(i, c0 + c))) s += std::exp(lg(i, c0 + c) - m);
                    const double lse = m + std::log(s);
                    for (int32_t c = 0; c < C; c++) {
                        const double l = lg(i, c0 + c);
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
    if (step.tile <= 0) { err = "Give --tile, the width of the scanned windows in samples."; return false; }
    Dataset ds;
    if (!openDataset(step.data, ds, err)) return false;
    const int64_t budget = memBudget(rs);
    VariableSet vs;
    if (!buildVariables(step.targets, *ds.file, ds.traces, vs, err)) return false;
    const size_t V = vs.vars.size();
    const int64_t W = step.tile, S = step.stride > 0 ? step.stride : std::max<int64_t>(1, W / 2);
    if (W > ds.L) {
        err = "--tile " + std::to_string(W) + " is longer than the window (" + std::to_string(ds.L) + " samples).";
        return false;
    }

    // The split: a seeded shuffle of the traces with every label known.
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
    if (n_test < 2 || static_cast<int64_t>(fit_pos.size()) <= W) {
        err = "Too few traces: " + std::to_string(fit_pos.size()) + " to fit and " + std::to_string(n_test)
            + " to score; fitting needs more traces than --tile samples, and scoring at least 2.";
        return false;
    }

    const bool with_null = step.null_seed >= 0;
    const int64_t T = static_cast<int64_t>(TileScanner::tileStarts(ds.L, W, S).size());
    // The fit pass's statistics stay; the rest of the budget goes to reading
    // blocks of traces (a quarter, at most 256 MB) and to fitted tiles.
    const int64_t fixed = TileScanner::statsBytes(vs.vars, ds.L, W, S, with_null);
    const int64_t per_tile = TileScanner::tileBytes(vs.vars, W, with_null);
    const int64_t io = std::min<int64_t>(budget / 4, int64_t(256) << 20);
    const int64_t room = budget - fixed - io;
    if (room < per_tile) {
        err = "The scan's statistics need " + formatBytes(fixed) + " of the memory budget of " + formatBytes(budget)
            + ". Use a narrower --window, fewer targets, --null-seed off, or raise --mem.";
        return false;
    }
    const int64_t batch = std::min<int64_t>(T, room / per_tile);
    const int64_t passes = (T + batch - 1) / batch;
    log("scan: " + std::to_string(T) + " tiles of " + std::to_string(W) + " samples every " + std::to_string(S)
        + " over " + std::to_string(ds.L) + " samples; " + std::to_string(V) + " variables; fit on "
        + std::to_string(fit_pos.size()) + " traces, scored on " + std::to_string(n_test)
        + (with_null ? "; control: shuffled labels" : "") + "; memory " + formatBytes(fixed + batch * per_tile)
        + (passes > 1 ? "; " + std::to_string(passes) + " batches of tiles, one pass over the held-out traces each" : ""));

    TileScanner sc(vs.vars, ds.L, W, S, step.fit, with_null);
    // The control: each fit trace gets the labels of another fit trace.
    std::vector<int32_t> perm(fit_pos.size());
    std::iota(perm.begin(), perm.end(), 0);
    if (with_null) shuffleTraces(perm, static_cast<uint64_t>(step.null_seed));
    std::vector<uint16_t> cls, ncls;
    DropCounts drops;
    if (!streamRows(ds, fit_pos, budget - fixed,
                    [&](int64_t d, int64_t t) { return !progress || progress("scan: fit pass", d, t); },
                    [&](const float* x, int64_t nb, const int64_t* at) {
                        cls.resize(static_cast<size_t>(nb) * V);
                        ncls.resize(static_cast<size_t>(nb) * V);
                        for (int64_t i = 0; i < nb; i++) {
                            const size_t j = static_cast<size_t>(at[i]);
                            std::copy_n(vs.classes.begin() + fit_pos[j] * static_cast<int64_t>(V), V,
                                        cls.begin() + i * static_cast<int64_t>(V));
                            std::copy_n(vs.classes.begin() + fit_pos[static_cast<size_t>(perm[j])] * static_cast<int64_t>(V), V,
                                        ncls.begin() + i * static_cast<int64_t>(V));
                        }
                        sc.addFit(x, nb, cls.data(), ncls.data());
                        return true;
                    }, drops, err))
        return false;
    const int64_t stream_budget = budget - fixed - batch * per_tile;
    for (int64_t t0 = 0; t0 < T; t0 += batch) {
        const int64_t t1 = std::min(T, t0 + batch);
        const std::string tag = passes > 1 ? " (batch " + std::to_string(t0 / batch + 1) + "/" + std::to_string(passes) + ")" : "";
        if (!sc.fit(t0, t1, [&](int64_t d, int64_t t) { return !progress || progress(("scan: templates" + tag).c_str(), d, t); }, err))
            return false;
        DropCounts test_drops;
        if (!streamRows(ds, test_pos, stream_budget,
                        [&](int64_t d, int64_t t) { return !progress || progress(("scan: score pass" + tag).c_str(), d, t); },
                        [&](const float* x, int64_t nb, const int64_t* at) {
                            cls.resize(static_cast<size_t>(nb) * V);
                            for (int64_t i = 0; i < nb; i++)
                                std::copy_n(vs.classes.begin() + test_pos[static_cast<size_t>(at[i])] * static_cast<int64_t>(V), V,
                                            cls.begin() + i * static_cast<int64_t>(V));
                            sc.addTest(x, nb, cls.data());
                            return true;
                        }, test_drops, err))
            return false;
        if (t0 == 0) {   // every pass drops the same traces
            drops.discarded += test_drops.discarded;
            drops.read_failed += test_drops.read_failed;
            drops.edge += test_drops.edge;
            drops.nonfinite += test_drops.nonfinite;
        }
    }
    if (drops.total()) log("left out: " + drops.describe());

    // Results: variables × tiles.
    const double nan = std::numeric_limits<double>::quiet_NaN();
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

    auto where = [&](int64_t t) {
        const int64_t a = sc.starts()[static_cast<size_t>(t)];
        std::string s = fmt("[%.0f, %.0f)", static_cast<double>(a), static_cast<double>(a + W));
        if (ds.pipeline.empty())
            s += fmt(" (raw %.0f)", static_cast<double>(ds.first_sample + a));
        return s;
    };
    struct Best { double pi = -INFINITY, null_max = -INFINITY; int64_t t = -1, above = 0; };
    std::vector<Best> best(V);
    for (size_t v = 0; v < V; v++) {
        Best& b = best[v];
        for (int64_t t = 0; t < T; t++) {
            const size_t i = v * static_cast<size_t>(T) + static_cast<size_t>(t);
            if (std::isfinite(pi[i]) && pi[i] > b.pi) { b.pi = pi[i]; b.t = t; }
            if (with_null && std::isfinite(null_pi[i])) b.null_max = std::max(b.null_max, null_pi[i]);
        }
        if (with_null)
            for (int64_t t = 0; t < T; t++) {
                const size_t i = v * static_cast<size_t>(T) + static_cast<size_t>(t);
                b.above += std::isfinite(pi[i]) && pi[i] > b.null_max;
            }
    }
    std::vector<size_t> byv(V);
    std::iota(byv.begin(), byv.end(), 0);
    std::stable_sort(byv.begin(), byv.end(), [&](size_t a, size_t b) { return best[a].pi > best[b].pi; });
    log("strongest variables (held-out perceived information of their best tile, bits per trace):");
    for (size_t k = 0; k < std::min<size_t>(V, 8); k++) {
        const size_t v = byv[k];
        const Best& b = best[v];
        if (b.t < 0) { log("  " + vs.vars[v].name + ": no tile could be fitted (" + sc.failure(0, v) + ")"); continue; }
        std::string line = "  " + vs.vars[v].name + fmt("  PI %.3f, accuracy %.3f at ", b.pi,
                                                         acc[v * static_cast<size_t>(T) + static_cast<size_t>(b.t)])
                         + where(b.t);
        if (with_null)
            line += fmt("; control's best %.3f, ", b.null_max) + std::to_string(b.above)
                  + (b.above == 1 ? " tile above it" : " tiles above it");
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
            log("  " + where(byt[k]) + fmt("  %.3f bits", sum[static_cast<size_t>(byt[k])]));
    }
    if (with_null)
        log("a tile beats chance only if its PI clearly exceeds the control's best: that is what "
            + std::to_string(T) + " tiles reach on shuffled labels.");

    if (step.out.empty()) return true;
    NpzEntries out;
    const std::vector<int64_t> shape{static_cast<int64_t>(V), T};
    const auto& st = sc.starts();
    out.push_back({"starts.npy", buildNpyBytesND("<i8", {T}, st.data(), st.size() * 8)});
    out.push_back({"pi.npy", buildNpyBytesND("<f8", shape, pi.data(), pi.size() * 8)});
    out.push_back({"accuracy.npy", buildNpyBytesND("<f8", shape, acc.data(), acc.size() * 8)});
    out.push_back({"mean_log2_rank.npy", buildNpyBytesND("<f8", shape, l2r.data(), l2r.size() * 8)});
    if (with_null) out.push_back({"null_pi.npy", buildNpyBytesND("<f8", shape, null_pi.data(), null_pi.size() * 8)});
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
    meta["tile"] = static_cast<double>(W);
    meta["stride"] = static_cast<double>(S);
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
    meta["n_fit"] = static_cast<double>(sc.fitTraces());
    meta["n_test"] = static_cast<double>(n_test);
    meta["dropped"] = QString::fromStdString(drops.describe());
    QJsonObject fit;
    fit["shrink"] = QString::fromStdString(step.fit.shrink);
    fit["ridge"] = step.fit.ridge;
    fit["prior"] = QString::fromStdString(step.fit.prior);
    fit["min_class_count"] = step.fit.min_class_count;
    fit["missing"] = QString::fromStdString(step.fit.missing);
    meta["fit"] = fit;
    addMeta(out, meta);
    return writeNpz(step.out, out, err);
}

}  // namespace ta
