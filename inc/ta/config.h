#pragma once
// Settings of trs-cli ta commands. Command-line flags and recipe files go
// through the same applyKey functions ("--min-dist 5" is key min_dist), so
// the two can't drift apart.

#include "ta/dataset.h"
#include "ta/model.h"
#include "ta/poi.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ta {

// Settings every command shares.
struct RunSettings {
    int threads = 4;
    int64_t mem = 0;        // bytes; 0 = min(4 GiB, half of the free memory)
    bool quiet = false;
};

struct PoiStep {
    DataSpec data;
    std::vector<std::string> targets;
    std::vector<PoiMethod> methods{PoiMethod::SNR};
    int k = 20;
    int min_dist = 1;
    int min_class_count = 2;
    std::string out;          // POI .npz
    std::string stats_in;     // merge these statistics (of other traces) first
    std::string stats_out;    // save the statistics
};

struct ProfileStep {
    DataSpec data;
    std::vector<std::string> targets;
    PoiMethod poi = PoiMethod::SNR;
    int k = 20;               // POIs per variable (samples), or the template's input (pca/lda: pre_k)
    int min_dist = 1;
    int pre_k = 0;            // pca/lda: points before projecting; 0 = automatic
    FitConfig fit;
    bool linear = false;      // --model-kind linear: a stochastic model, POIs by R²
    Basis basis = Basis::Bits;
    int basis_bits = 0;       // 0: as many as the values need
    bool poi_given = false;
    std::string model;        // model .npz
    int64_t null_seed = -1;   // ≥ 0: shuffle the labels first (a control: nothing should be learnt)
};

struct AttackStep {
    DataSpec data;
    std::string model;
    std::string out;          // posteriors .npz
    std::string format = "logpmf";   // logpmf, prob, llr, topk:K
    int topk = 0;
    bool allow_overlap = false;      // score traces the model was fitted on (only for checks)
    bool allow_unaligned = false;    // an aligned model on traces without --shifts
};

// Per-variable temperatures from validation posteriors, written into a copy of the model.
struct CalibrateStep {
    std::string posteriors, model, out;
    bool global = false;      // one temperature for all variables
};

// Profile on all folds but one, attack that one, for every fold: posteriors
// for every trace from a model that never saw it (training data for GNNs).
struct CrossfitStep {
    ProfileStep profile;      // its data, targets and settings
    int folds = 2;
    std::string out;          // posteriors .npz
    std::string format = "logpmf";
};

// A template on every window of the trace, fitted on part of the traces and
// scored on the rest: where the leakage is, without guessing --window.
struct ScanStep {
    DataSpec data;
    std::vector<std::string> targets;
    std::vector<int64_t> tiles;   // samples per window, one or more sizes (required)
    int64_t stride = 0;       // 0: each size's tile / 2
    int k = 0;                // template points per tile; 0: every sample of the tile
    int min_dist = 1;         // between those points
    PoiMethod poi = PoiMethod::SNR;   // picks them
    double holdout = 0.25;    // fraction of the traces scored, not fitted
    int64_t split_seed = 1;
    int64_t null_seed = 1;    // the shuffled-label control's seed; −1: no control
    FitConfig fit{Reduce::Samples, 0, "oas"};
    std::string out;          // scan .npz (optional)
};

struct EvaluateStep {
    std::string posteriors;           // from ta attack
    std::string report;               // .json report (optional)
    std::string groups = "auto";      // auto, words, bytes, all — comma-separated
    int bins = 4000;                  // histogram resolution of the group rank
};

enum class KeyResult { Used, Unknown, Error };

KeyResult applyDataKey(DataSpec& d, const std::string& key, const std::string& value, std::string& err);
KeyResult applySettingsKey(RunSettings& s, const std::string& key, const std::string& value, std::string& err);
KeyResult applyPoiKey(PoiStep& p, const std::string& key, const std::string& value, std::string& err);

KeyResult applyProfileKey(ProfileStep& p, const std::string& key, const std::string& value, std::string& err);
KeyResult applyAttackKey(AttackStep& a, const std::string& key, const std::string& value, std::string& err);
KeyResult applyEvaluateKey(EvaluateStep& e, const std::string& key, const std::string& value, std::string& err);
KeyResult applyCalibrateKey(CalibrateStep& c, const std::string& key, const std::string& value, std::string& err);
KeyResult applyScanKey(ScanStep& s, const std::string& key, const std::string& value, std::string& err);
KeyResult applyCrossfitKey(CrossfitStep& c, const std::string& key, const std::string& value, std::string& err);

// "4G", "512M", "1000000" → bytes; false if malformed.
bool parseSize(const std::string& s, int64_t& bytes);

// MemAvailable from /proc/meminfo, 0 if unknown.
int64_t memAvailable();
// The memory budget: the setting, or min(4 GiB, half of what is free).
int64_t memBudget(const RunSettings& s);
std::string formatBytes(int64_t b);

}  // namespace ta
