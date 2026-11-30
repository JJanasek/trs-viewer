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
    std::string model;        // model .npz
};

struct AttackStep {
    DataSpec data;
    std::string model;
    std::string out;          // posteriors .npz
    std::string format = "logpmf";   // logpmf, prob, llr
};

enum class KeyResult { Used, Unknown, Error };

KeyResult applyDataKey(DataSpec& d, const std::string& key, const std::string& value, std::string& err);
KeyResult applySettingsKey(RunSettings& s, const std::string& key, const std::string& value, std::string& err);
KeyResult applyPoiKey(PoiStep& p, const std::string& key, const std::string& value, std::string& err);

KeyResult applyProfileKey(ProfileStep& p, const std::string& key, const std::string& value, std::string& err);
KeyResult applyAttackKey(AttackStep& a, const std::string& key, const std::string& value, std::string& err);

// "4G", "512M", "1000000" → bytes; false if malformed.
bool parseSize(const std::string& s, int64_t& bytes);

// MemAvailable from /proc/meminfo, 0 if unknown.
int64_t memAvailable();
// The memory budget: the setting, or min(4 GiB, half of what is free).
int64_t memBudget(const RunSettings& s);
std::string formatBytes(int64_t b);

}  // namespace ta
