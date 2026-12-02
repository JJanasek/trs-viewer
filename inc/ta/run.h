#pragma once
// The trs-cli ta commands as library calls (no command-line or GUI code).

#include "ta/config.h"

#include <functional>
#include <string>

namespace ta {

using Progress = std::function<bool(const char* what, int64_t done, int64_t total)>;
using Log = std::function<void(const std::string&)>;

// Statistics of the traces (merged with stats_in), POI scores and the top k
// per variable and method. Writes out / stats_out if given.
bool runPoi(const PoiStep& step, const RunSettings& rs, const Progress& progress, const Log& log,
            std::string& err);

// Pass 1 (POIs) and pass 2 (templates) over the profiling traces; writes the model.
bool runProfile(const ProfileStep& step, const RunSettings& rs, const Progress& progress, const Log& log,
                std::string& err);

// Scores the traces with a model; writes the posteriors (and logs accuracy if
// the traces carry the labels).
bool runAttack(const AttackStep& step, const RunSettings& rs, const Progress& progress, const Log& log,
               std::string& err);

// Metrics of a posteriors file: per variable and per group of variables.
bool runEvaluate(const EvaluateStep& step, const RunSettings& rs, const Progress& progress, const Log& log,
                 std::string& err);

// Temperatures fitted on validation posteriors (with their true classes),
// written into a copy of the model: posteriors that say 90 % are then right
// about 90 % of the time.
bool runCalibrate(const CalibrateStep& step, const RunSettings& rs, const Progress& progress, const Log& log,
                  std::string& err);

// Templates on every tile of the window, fitted on part of the traces and
// scored on the rest (with a shuffled-label control); writes the scores per
// variable and tile.
bool runScan(const ScanStep& step, const RunSettings& rs, const Progress& progress, const Log& log,
             std::string& err);

// k-fold profile + attack: posteriors for every trace from models that never saw it.
bool runCrossfit(const CrossfitStep& step, const RunSettings& rs, const Progress& progress, const Log& log,
                 std::string& err);

}  // namespace ta
