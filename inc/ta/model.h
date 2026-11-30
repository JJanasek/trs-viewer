#pragma once
// Pass 2 and the templates: per variable, the class means and scatter of its
// points of interest, an optional PCA or LDA projection, and a Gaussian
// template with one covariance shared by the classes ("pooled", Choudary &
// Kuhn 2013). Pooled covariance makes scoring linear: logp = z·A + b.

#include "ta/class_stats.h"
#include "ta/dataset.h"
#include "ta/target.h"

#include <Eigen/Dense>

#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace ta {

enum class Reduce { Samples, PCA, LDA };

struct FitConfig {
    Reduce reduce = Reduce::Samples;
    int dims = 0;               // PCA/LDA output size; 0 = automatic
    std::string shrink = "none";// none, oas, or a number α in [0, 1]
    double ridge = 0;           // added to the covariance's diagonal, × tr/d
    std::string prior = "auto"; // auto, uniform, binomial, empirical
    int min_class_count = 2;    // classes with fewer traces aren't templated as such
    // Those classes: "shrink" their means towards the grand mean (a class
    // with no trace gets the grand mean), or "exclude" them (probability 0).
    std::string missing = "shrink";
    double beta_ridge = 0;      // linear models: ridge on the regression (× tr/K), not the intercept
};

// Per variable: its points (indices into the window), class sums and scatter.
class PoiGram {
public:
    PoiGram(const std::vector<Variable>& vars, std::vector<std::vector<int32_t>> pois);
    // nb rows of the whole window (ns samples each) and their classes (nb × vars).
    void add(const float* x, int64_t nb, int64_t ns, const uint16_t* classes);

    const std::vector<int32_t>& pois(size_t v) const { return pois_[v]; }
    // Centred on the first block's values: what fit() needs.
    struct Var {
        Eigen::VectorXd shift;               // P
        Eigen::MatrixXd class_sum;           // C × P (of x − shift)
        Eigen::VectorXd class_n;             // C
        Eigen::MatrixXd gram;                // P × P: Σ (x − shift)(x − shift)ᵀ
        int64_t n = 0;
    };
    const Var& var(size_t v) const { return vars_[v]; }
    static int64_t bytes(const std::vector<Variable>& vars, const std::vector<std::vector<int32_t>>& pois);

private:
    std::vector<std::vector<int32_t>> pois_;
    std::vector<Var> vars_;
    bool have_shift_ = false;
};

struct Template {
    std::vector<int32_t> pois;      // window indices
    Eigen::VectorXd center;         // P: subtracted before projecting
    Eigen::MatrixXd proj;           // P × d
    Eigen::MatrixXd means;          // C × d
    Eigen::MatrixXd cov;            // d × d (after shrinkage)
    Eigen::VectorXd log_prior;      // C; −inf for classes without a template
    std::vector<int64_t> count;     // C
    double shrink_alpha = 0;
    int jitter_steps = 0;
    double temperature = 1;         // the likelihood's logits / T (ta calibrate); the prior is not tempered
    // Linear (stochastic) model: means = basis × beta, kept instead of means in files.
    Eigen::MatrixXd beta;           // (1 + basis size) × d; empty for class templates
    int basis = -1;                 // -1 none, 0 bits, 1 hw
    int basis_bits = 0;
    int64_t value_offset = 0;
    std::string note;               // what fitting adjusted (dims clamped, classes shrunk)
    int32_t trained_classes = 0;    // with at least min_class_count traces
    // logp(c | x) ∝ (z·A.col(c) + b(c)) / T + log_prior(c), z = projᵀ (x − center)
    Eigen::MatrixXd A;              // d × C
    Eigen::VectorXd b;              // C: the likelihood's constant, no prior
    int32_t classes() const { return static_cast<int32_t>(means.rows()); }
    int32_t dims() const { return static_cast<int32_t>(proj.cols()); }
    // Recomputes A and b from means, cov and log_prior.
    bool finish(std::string& err);
    // Normalised log-probabilities of one trace's POI values (P) into out (C).
    void score(const float* x, double* out) const;
};

bool fitTemplate(const PoiGram::Var& g, const std::vector<int32_t>& pois, const Variable& var,
                 const FitConfig& cfg, Template& t, std::string& err);

// ---- Linear (stochastic) model (Schindler, Lemke & Paar 2005) ----
// E[x | value v] = f(v)·β with f(v) = [1, bits of v] (or [1, HW(v)]), v in
// basis_bits-bit two's complement; one noise covariance for all values. Every
// class gets a template, also those not seen in profiling, and the fit needs
// far fewer traces than a template per class.
enum class Basis { Bits, Hw };
bool parseBasis(const std::string& s, Basis& b, std::string& err);
const char* basisName(Basis b);
// Bits wide enough for the variable's values (signed if any is negative).
int basisWidth(const Variable& v);
// f(class) for every class: C × (1 + size).
Eigen::MatrixXd basisMatrix(const Variable& v, Basis b, int bits);

// Pass 1 for linear models: per variable Fᵀ(x − shift) over the window, and
// the totals. POIs are scored by R² of the regression.
class LinearStats {
public:
    LinearStats(const std::vector<Variable>& vars, Basis b, int bits_override, int64_t ns);
    void add(const float* x, int64_t nb, const uint16_t* classes);
    // R² of each sample for variable v.
    std::vector<float> r2(size_t v) const;
    int64_t total() const { return n_; }
    static int64_t bytes(const std::vector<Variable>& vars, Basis b, int bits_override, int64_t ns);
private:
    int64_t ns_ = 0, n_ = 0;
    std::vector<Eigen::MatrixXd> F_;      // per variable: basis matrix C × K
    std::vector<Eigen::MatrixXd> FtF_;    // K × K
    std::vector<std::vector<double>> FtY_;// K × ns per variable (row-major)
    std::vector<double> shift_, sum_, sumsq_;
    bool have_shift_ = false;
};

bool accumulateLinear(const Dataset& ds, const VariableSet& vs, LinearStats& st, int64_t mem_budget,
                      const std::function<bool(int64_t, int64_t)>& progress, DropCounts& drops, std::string& err);

// The linear template from pass 2's class sums and scatter at the points.
bool fitLinearTemplate(const PoiGram::Var& g, const std::vector<int32_t>& pois, const Variable& var,
                       Basis b, int bits_override, const FitConfig& cfg, Template& t, std::string& err);
// Means from beta (for a template loaded from a file).
bool linearMeans(Template& t, int32_t n_classes, std::string& err);

// Pass 2 over the dataset.
bool accumulatePois(const Dataset& ds, const VariableSet& vs, PoiGram& gram, int64_t mem_budget,
                    const std::function<bool(int64_t, int64_t)>& progress, DropCounts& drops, std::string& err);

bool parseReduce(const std::string& s, Reduce& r, std::string& err);
const char* reduceName(Reduce r);

}  // namespace ta
