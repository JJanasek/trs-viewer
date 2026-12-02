#pragma once
// ta scan: a template on every window ("tile") of the trace, fitted on part
// of the traces and scored on the rest, so where the leakage is comes out of
// held-out perceived information instead of a guessed --window.
//
// Whatever the number of tiles:
//   fit pass    class means (ClassStats) and the covariance of every pair of
//               samples less than a tile apart (a band of the full covariance,
//               L × W): every tile's covariance is a block of it;
//   score pass  each held-out trace scored by every tile's template. Fitted
//               tiles take memory, so they are fitted and scored in batches
//               that fit the budget, one pass over the held-out traces each.
// The control fits the same templates on shuffled labels: its best tile is
// what chance alone reaches over this many tiles.

#include "ta/class_stats.h"
#include "ta/metrics.h"
#include "ta/model.h"
#include "ta/target.h"

#include <Eigen/Dense>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ta {

class TileScanner {
public:
    // Tiles of `tile` samples every `stride` samples of an L-sample window;
    // with_null adds the shuffled-label control.
    TileScanner(const std::vector<Variable>& vars, int64_t L, int64_t tile, int64_t stride,
                const FitConfig& fit, bool with_null);

    // Memory: what the fit pass holds, and each fitted tile in a batch.
    static int64_t statsBytes(const std::vector<Variable>& vars, int64_t L, int64_t tile, int64_t stride, bool with_null);
    static int64_t tileBytes(const std::vector<Variable>& vars, int64_t tile, bool with_null);
    static std::vector<int64_t> tileStarts(int64_t L, int64_t tile, int64_t stride);

    // Fit traces: nb rows of L samples, their classes (nb × vars) and, with
    // the control, the shuffled classes.
    void addFit(const float* x, int64_t nb, const uint16_t* classes, const uint16_t* null_classes);
    // Templates for tiles [t0, t1), replacing the previous batch;
    // progress(done, total) → false cancels.
    bool fit(int64_t t0, int64_t t1, const std::function<bool(int64_t, int64_t)>& progress, std::string& err);
    // Held-out traces, scored by the tiles of the current batch.
    void addTest(const float* x, int64_t nb, const uint16_t* classes);

    const std::vector<int64_t>& starts() const { return starts_; }
    int64_t tiles() const { return static_cast<int64_t>(starts_.size()); }
    int64_t fitTraces() const { return real_.total(); }
    bool hasNull() const { return with_null_; }
    // kind 0: the real labels, 1: the control.
    bool fitted(int kind, int64_t t, size_t v) const;
    VarMetrics metrics(int kind, int64_t t, size_t v) const;
    // Why a template of the variable failed, on the first tile it did ("" if none).
    const std::string& failure(int kind, size_t v) const;
    // The tile's template exactly as fitTemplate makes it (for tests).
    bool tileTemplate(int kind, int64_t t, size_t v, Template& out, std::string& err) const;

private:
    size_t slot(int kind, int64_t t, size_t v) const;
    PoiGram::Var tileGram(const ClassStats& st, int64_t t, size_t v) const;

    std::vector<Variable> vars_;
    int64_t L_, W_;
    std::vector<int64_t> starts_;
    FitConfig cfg_;
    bool with_null_;
    ClassStats real_, null_;
    // (x − shift) products: band_[s * W + d] = Σ x̃_s x̃_{s+d}.
    std::vector<double> shift_, band_;
    bool have_shift_ = false;
    // Per tile of the batch: the classes' columns of all variables (and the
    // control's), logits = (x − center) · weights + offset.
    std::vector<int64_t> col_of_;            // per kind × variable: first column
    int64_t cols_ = 0;
    int64_t t0_ = 0, t1_ = 0;                // the batch
    std::vector<Eigen::MatrixXd> weights_;   // W × cols
    std::vector<Eigen::RowVectorXd> offset_; // cols
    std::vector<Eigen::RowVectorXd> center_; // W
    std::vector<uint8_t> fitted_;            // per kind × tile × variable
    std::vector<std::string> failure_;       // per kind × variable
    std::vector<std::vector<double>> log_prior_;   // per kind × variable
    std::vector<MetricsAcc> acc_;            // per kind × tile × variable
};

}  // namespace ta
