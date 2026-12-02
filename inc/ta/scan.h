#pragma once
// ta scan: a template on every window ("tile") of the trace, fitted on part
// of the traces and scored on the rest, so where the leakage is comes out of
// held-out perceived information instead of a guessed --window. Held-out
// scores are comparable across tile sizes: a bigger tile only wins if its
// template generalises.
//
// The template of a tile uses either all its samples (k = 0) or its k best
// points by a POI score of the fit traces (k > 0, for wide tiles).
//
//   pass 1       class means per sample (ClassStats) and, for k = 0, the
//                covariance of every pair of samples less than a tile apart
//                (a band of the full covariance, L × W, and with per-class
//                covariances one per class): every tile's covariance is a
//                block of it;
//   per batch    tiles are fitted and scored in batches that fit the memory
//                budget: for k > 0 one pass over the fit traces for the
//                points' covariances, then one pass over the held-out traces.
// The control fits the same templates on shuffled labels (and, for k > 0,
// picks its points from them): its best tile is what chance alone reaches
// over this many tiles.

#include "ta/class_stats.h"
#include "ta/metrics.h"
#include "ta/model.h"
#include "ta/poi.h"
#include "ta/target.h"

#include <Eigen/Dense>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ta {

struct TileConfig {
    int64_t tile = 0, stride = 0;
    int k = 0;                       // points per tile; 0 = every sample of the tile
    int min_dist = 1;
    PoiMethod poi = PoiMethod::SNR;
};

class TileScanner {
public:
    // with_null adds the shuffled-label control.
    TileScanner(const std::vector<Variable>& vars, int64_t L, const TileConfig& tc, const FitConfig& fit,
                bool with_null);

    // Memory: what stays for the whole scan, and each tile of a batch.
    static int64_t statsBytes(const std::vector<Variable>& vars, int64_t L, const TileConfig& tc, bool with_null,
                              bool per_class = false);
    static int64_t tileBytes(const std::vector<Variable>& vars, const TileConfig& tc, bool with_null,
                             bool per_class = false);
    static std::vector<int64_t> tileStarts(int64_t L, int64_t tile, int64_t stride);
    // Template inputs per tile: the tile's width, or k.
    int64_t points() const;

    // Each variable's own part of the window [lo, hi) (a target's window):
    // only tiles inside it are fitted. Default: the whole window.
    void setRanges(const std::vector<std::pair<int64_t, int64_t>>& per_variable);

    // Pass 1, fit traces: nb rows of L samples, their classes (nb × vars)
    // and, with the control, the shuffled classes.
    void addFit(const float* x, int64_t nb, const uint16_t* classes, const uint16_t* null_classes);
    // After pass 1, for k > 0: each tile's points (from the fit traces only).
    bool choosePoints(std::string& err);
    bool needsPointPass() const { return tc_.k > 0; }

    // A batch of tiles [t0, t1). For k > 0 the fit traces then go through
    // addPointFit before fit().
    void beginBatch(int64_t t0, int64_t t1);
    void addPointFit(const float* x, int64_t nb, const uint16_t* classes, const uint16_t* null_classes);
    // Templates of the batch; progress(done, total) → false cancels.
    bool fit(const std::function<bool(int64_t, int64_t)>& progress, std::string& err);
    // Held-out traces, scored by the batch's tiles.
    void addTest(const float* x, int64_t nb, const uint16_t* classes);

    const std::vector<int64_t>& starts() const { return starts_; }
    int64_t tiles() const { return static_cast<int64_t>(starts_.size()); }
    int64_t fitTraces() const { return real_.total(); }
    // kind 0: the real labels, 1: the control.
    bool fitted(int kind, int64_t t, size_t v) const;
    VarMetrics metrics(int kind, int64_t t, size_t v) const;
    // Why a template of the variable failed, on the first tile it did ("" if none).
    const std::string& failure(int kind, size_t v) const;
    // The points (window indices) of a tile's template.
    std::vector<int32_t> tilePoints(int kind, int64_t t, size_t v) const;
    // The tile's template exactly as fitTemplate makes it (for tests; for
    // k > 0 only tiles of the current batch, after addPointFit).
    bool tileTemplate(int kind, int64_t t, size_t v, Template& out, std::string& err) const;

private:
    size_t slot(int kind, int64_t t, size_t v) const;
    bool inRange(int64_t t, size_t v) const;
    const ClassStats& stats(int kind) const { return kind ? null_ : real_; }
    PoiGram::Var bandGram(int kind, int64_t t, size_t v) const;
    double* classBand(int kind, size_t v, int32_t c);
    const double* classBand(int kind, size_t v, int32_t c) const;
    bool tileGram(int kind, int64_t t, size_t v, PoiGram::Var& g, std::vector<int32_t>& pois) const;

    // A fitted template of one variable on one tile. Pooled: logits =
    // (x[pois] − center)·weights + offset. Per-class covariances: the
    // template itself scores.
    struct Fitted {
        std::vector<int32_t> pois;
        Eigen::RowVectorXd center;
        Eigen::MatrixXd weights;   // P × C
        Eigen::RowVectorXd offset; // C
        std::shared_ptr<const Template> quad;
    };

    std::vector<Variable> vars_;
    int64_t L_;
    TileConfig tc_;
    std::vector<int64_t> starts_;
    FitConfig cfg_;
    bool with_null_;
    ClassStats real_, null_;
    // k = 0: (x − shift) products, band_[s * W + d] = Σ x̃_s x̃_{s+d}.
    std::vector<double> shift_, band_;
    // k = 0 with per-class covariances: the same band per kind × variable × class.
    std::vector<double> class_band_;
    std::vector<int64_t> class_band_of_;               // per kind × variable: its class 0
    bool have_shift_ = false;
    // k > 0: points per kind × tile × variable (window indices).
    std::vector<std::vector<int32_t>> pois_;
    std::vector<std::pair<int64_t, int64_t>> ranges_;   // per variable; empty = the whole window
    int64_t t0_ = 0, t1_ = 0;                          // the batch
    std::vector<std::unique_ptr<PoiGram>> grams_;      // k > 0: per batch tile × kind
    std::vector<Fitted> fits_;                         // per batch tile × kind × variable
    std::vector<uint8_t> fitted_;                      // per kind × tile × variable
    std::vector<std::string> failure_;                 // per kind × variable
    std::vector<std::vector<double>> log_prior_;       // per kind × variable
    std::vector<MetricsAcc> acc_;                      // per kind × tile × variable
};

}  // namespace ta
