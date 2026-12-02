#include "ta/config.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace ta {

namespace {

bool toInt(const std::string& s, int64_t& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    out = std::strtoll(s.c_str(), &end, 10);
    return end && *end == '\0';
}

KeyResult intKey(const std::string& key, const std::string& value, int64_t lo, int64_t hi, int64_t& out,
                 std::string& err) {
    int64_t v = 0;
    if (!toInt(value, v) || v < lo || v > hi) {
        err = key + ": expected a whole number from " + std::to_string(lo) + " to " + std::to_string(hi);
        return KeyResult::Error;
    }
    out = v;
    return KeyResult::Used;
}

std::vector<std::string> splitList(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) if (!item.empty()) out.push_back(item);
    return out;
}

}  // namespace

KeyResult applyDataKey(DataSpec& d, const std::string& key, const std::string& value, std::string& err) {
    if (key == "data")   { d.files.push_back(value); return KeyResult::Used; }
    if (key == "chain")  { d.chain = value; return KeyResult::Used; }
    if (key == "shifts") { d.shifts = value; return KeyResult::Used; }
    if (key == "require"){ d.require = value; return KeyResult::Used; }
    if (key == "traces") { d.traces = value; return KeyResult::Used; }
    if (key == "window") { d.window = value; return KeyResult::Used; }
    if (key == "split_file") { d.split_file = value; return KeyResult::Used; }
    if (key == "shuffle") return intKey(key, value, 0, INT64_MAX, d.shuffle_seed, err);
    return KeyResult::Unknown;
}

KeyResult applySettingsKey(RunSettings& s, const std::string& key, const std::string& value, std::string& err) {
    if (key == "threads") {
        int64_t t = 0;
        const KeyResult r = intKey(key, value, 1, 256, t, err);
        s.threads = static_cast<int>(t);
        return r;
    }
    if (key == "mem") {
        if (!parseSize(value, s.mem) || s.mem <= 0) { err = "mem: expected a size such as 2G or 512M"; return KeyResult::Error; }
        return KeyResult::Used;
    }
    if (key == "quiet") { s.quiet = value.empty() || value == "1" || value == "true"; return KeyResult::Used; }
    return KeyResult::Unknown;
}

KeyResult applyPoiKey(PoiStep& p, const std::string& key, const std::string& value, std::string& err) {
    if (const KeyResult r = applyDataKey(p.data, key, value, err); r != KeyResult::Unknown) return r;
    int64_t v = 0;
    if (key == "target") { p.targets.push_back(value); return KeyResult::Used; }
    if (key == "method") {
        p.methods.clear();
        for (const std::string& m : splitList(value)) {
            PoiMethod pm;
            if (!parsePoiMethod(m, pm, err)) return KeyResult::Error;
            p.methods.push_back(pm);
        }
        if (p.methods.empty()) { err = "method: give at least one"; return KeyResult::Error; }
        return KeyResult::Used;
    }
    if (key == "k")        { const KeyResult r = intKey(key, value, 1, 100000, v, err); p.k = static_cast<int>(v); return r; }
    if (key == "min_dist") { const KeyResult r = intKey(key, value, 1, 1000000, v, err); p.min_dist = static_cast<int>(v); return r; }
    if (key == "min_class_count") { const KeyResult r = intKey(key, value, 1, 1000000, v, err); p.min_class_count = static_cast<int>(v); return r; }
    if (key == "out")       { p.out = value; return KeyResult::Used; }
    if (key == "stats_in")  { p.stats_in = value; return KeyResult::Used; }
    if (key == "stats_out") { p.stats_out = value; return KeyResult::Used; }
    return KeyResult::Unknown;
}

KeyResult applyProfileKey(ProfileStep& p, const std::string& key, const std::string& value, std::string& err) {
    if (const KeyResult r = applyDataKey(p.data, key, value, err); r != KeyResult::Unknown) return r;
    int64_t v = 0;
    if (key == "target") { p.targets.push_back(value); return KeyResult::Used; }
    if (key == "poi") {
        p.poi_given = true;
        return parsePoiMethod(value, p.poi, err) ? KeyResult::Used : KeyResult::Error;
    }
    if (key == "model_kind") {
        if (value != "gaussian" && value != "linear") { err = "model_kind: gaussian or linear"; return KeyResult::Error; }
        p.linear = value == "linear";
        return KeyResult::Used;
    }
    if (key == "basis") return parseBasis(value, p.basis, err) ? KeyResult::Used : KeyResult::Error;
    if (key == "basis_bits") { const KeyResult r = intKey(key, value, 1, 62, v, err); p.basis_bits = static_cast<int>(v); return r; }
    if (key == "k")        { const KeyResult r = intKey(key, value, 1, 100000, v, err); p.k = static_cast<int>(v); return r; }
    if (key == "min_dist") { const KeyResult r = intKey(key, value, 1, 1000000, v, err); p.min_dist = static_cast<int>(v); return r; }
    if (key == "pre_k")    { const KeyResult r = intKey(key, value, 0, 100000, v, err); p.pre_k = static_cast<int>(v); return r; }
    if (key == "dims")     { const KeyResult r = intKey(key, value, 0, 100000, v, err); p.fit.dims = static_cast<int>(v); return r; }
    if (key == "min_class_count") { const KeyResult r = intKey(key, value, 1, 1000000, v, err); p.fit.min_class_count = static_cast<int>(v); return r; }
    if (key == "reduce") return parseReduce(value, p.fit.reduce, err) ? KeyResult::Used : KeyResult::Error;
    if (key == "shrink") {
        char* end = nullptr;
        const double a = std::strtod(value.c_str(), &end);
        if (value != "none" && value != "oas" && !(end && *end == '\0' && a >= 0 && a <= 1)) {
            err = "shrink: none, oas, or a number from 0 to 1";
            return KeyResult::Error;
        }
        p.fit.shrink = value;
        return KeyResult::Used;
    }
    if (key == "ridge") {
        char* end = nullptr;
        p.fit.ridge = std::strtod(value.c_str(), &end);
        if (!(end && *end == '\0') || p.fit.ridge < 0) { err = "ridge: a number ≥ 0"; return KeyResult::Error; }
        return KeyResult::Used;
    }
    if (key == "prior") {
        if (value != "auto" && value != "uniform" && value != "binomial" && value != "empirical") {
            err = "prior: auto, uniform, binomial or empirical";
            return KeyResult::Error;
        }
        p.fit.prior = value;
        return KeyResult::Used;
    }
    if (key == "beta_ridge") {
        char* end = nullptr;
        p.fit.beta_ridge = std::strtod(value.c_str(), &end);
        if (!(end && *end == '\0') || p.fit.beta_ridge < 0) { err = "beta_ridge: a number ≥ 0"; return KeyResult::Error; }
        return KeyResult::Used;
    }
    if (key == "missing") {
        if (value != "shrink" && value != "exclude") { err = "missing: shrink or exclude"; return KeyResult::Error; }
        p.fit.missing = value;
        return KeyResult::Used;
    }
    if (key == "cov") return parseCov(value, p.fit.cov_pooled, err) ? KeyResult::Used : KeyResult::Error;
    if (key == "model") { p.model = value; return KeyResult::Used; }
    if (key == "null_labels") return intKey(key, value, 0, INT64_MAX, p.null_seed, err);
    return KeyResult::Unknown;
}

KeyResult applyAttackKey(AttackStep& a, const std::string& key, const std::string& value, std::string& err) {
    if (const KeyResult r = applyDataKey(a.data, key, value, err); r != KeyResult::Unknown) return r;
    if (key == "model") { a.model = value; return KeyResult::Used; }
    if (key == "out")   { a.out = value; return KeyResult::Used; }
    if (key == "allow_overlap")   { a.allow_overlap = value.empty() || value == "1" || value == "true"; return KeyResult::Used; }
    if (key == "allow_unaligned") { a.allow_unaligned = value.empty() || value == "1" || value == "true"; return KeyResult::Used; }
    if (key == "format") {
        if (value.rfind("topk:", 0) == 0) {
            int64_t k = 0;
            if (intKey(key, value.substr(5), 1, 65535, k, err) != KeyResult::Used) return KeyResult::Error;
            a.format = "topk";
            a.topk = static_cast<int>(k);
            return KeyResult::Used;
        }
        if (value != "logpmf" && value != "prob" && value != "llr") { err = "format: logpmf, prob, llr or topk:K"; return KeyResult::Error; }
        a.format = value;
        return KeyResult::Used;
    }
    return KeyResult::Unknown;
}

KeyResult applyEvaluateKey(EvaluateStep& e, const std::string& key, const std::string& value, std::string& err) {
    int64_t v = 0;
    if (key == "posteriors") { e.posteriors = value; return KeyResult::Used; }
    if (key == "report")     { e.report = value; return KeyResult::Used; }
    if (key == "groups") {
        for (const std::string& g : splitList(value))
            if (g != "auto" && g != "words" && g != "bytes" && g != "all" && g != "none") {
                err = "groups: auto, words, bytes, all, none (comma-separated)";
                return KeyResult::Error;
            }
        e.groups = value;
        return KeyResult::Used;
    }
    if (key == "bins") { const KeyResult r = intKey(key, value, 100, 1000000, v, err); e.bins = static_cast<int>(v); return r; }
    return KeyResult::Unknown;
}

KeyResult applyCalibrateKey(CalibrateStep& c, const std::string& key, const std::string& value, std::string& err) {
    if (key == "posteriors") { c.posteriors = value; return KeyResult::Used; }
    if (key == "model") { c.model = value; return KeyResult::Used; }
    if (key == "out") { c.out = value; return KeyResult::Used; }
    if (key == "global") { c.global = value.empty() || value == "1" || value == "true"; return KeyResult::Used; }
    (void)err;
    return KeyResult::Unknown;
}

KeyResult applyScanKey(ScanStep& s, const std::string& key, const std::string& value, std::string& err) {
    if (const KeyResult r = applyDataKey(s.data, key, value, err); r != KeyResult::Unknown) return r;
    if (key == "target") { s.targets.push_back(value); return KeyResult::Used; }
    if (key == "tile") {   // one size, or several: "200,1000,5000"
        std::stringstream ss(value);
        std::string part;
        while (std::getline(ss, part, ',')) {
            int64_t w = 0;
            if (intKey(key, part, 2, 100000000, w, err) == KeyResult::Error) return KeyResult::Error;
            if (std::find(s.tiles.begin(), s.tiles.end(), w) == s.tiles.end()) s.tiles.push_back(w);
        }
        return KeyResult::Used;
    }
    if (key == "stride") return intKey(key, value, 1, 100000000, s.stride, err);
    int64_t v = 0;
    if (key == "k")        { const KeyResult r = intKey(key, value, 0, 100000, v, err); s.k = static_cast<int>(v); return r; }
    if (key == "min_dist") { const KeyResult r = intKey(key, value, 1, 1000000, v, err); s.min_dist = static_cast<int>(v); return r; }
    if (key == "poi") return parsePoiMethod(value, s.poi, err) ? KeyResult::Used : KeyResult::Error;
    if (key == "split_seed") return intKey(key, value, 0, INT64_MAX, s.split_seed, err);
    if (key == "null_seed") {
        if (value == "off") { s.null_seed = -1; return KeyResult::Used; }
        return intKey(key, value, 0, INT64_MAX, s.null_seed, err);
    }
    if (key == "holdout") {
        char* end = nullptr;
        s.holdout = std::strtod(value.c_str(), &end);
        if (!(end && *end == '\0') || !(s.holdout > 0 && s.holdout < 1)) {
            err = "holdout: a fraction between 0 and 1";
            return KeyResult::Error;
        }
        return KeyResult::Used;
    }
    if (key == "out") { s.out = value; return KeyResult::Used; }
    // The template's own settings, parsed as profile parses them.
    if (key == "shrink" || key == "ridge" || key == "prior" || key == "min_class_count" || key == "missing" || key == "cov") {
        ProfileStep p;
        p.fit = s.fit;
        const KeyResult r = applyProfileKey(p, key, value, err);
        s.fit = p.fit;
        return r;
    }
    return KeyResult::Unknown;
}

KeyResult applyCrossfitKey(CrossfitStep& c, const std::string& key, const std::string& value, std::string& err) {
    int64_t v = 0;
    if (key == "folds") { const KeyResult r = intKey(key, value, 2, 100, v, err); c.folds = static_cast<int>(v); return r; }
    if (key == "out") { c.out = value; return KeyResult::Used; }
    if (key == "format") {
        if (value != "logpmf" && value != "prob" && value != "llr") { err = "format: logpmf, prob or llr"; return KeyResult::Error; }
        c.format = value;
        return KeyResult::Used;
    }
    if (key == "model") { err = "crossfit writes one model per fold next to --out"; return KeyResult::Error; }
    return applyProfileKey(c.profile, key, value, err);
}

bool parseSize(const std::string& s, int64_t& bytes) {
    if (s.empty()) return false;
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (!end || v <= 0) return false;
    const std::string unit(end);
    double mul = 1;
    if (unit.empty() || unit == "B") mul = 1;
    else if (unit == "K" || unit == "k") mul = 1024.0;
    else if (unit == "M" || unit == "m") mul = 1024.0 * 1024;
    else if (unit == "G" || unit == "g") mul = 1024.0 * 1024 * 1024;
    else return false;
    bytes = static_cast<int64_t>(v * mul);
    return true;
}

int64_t memAvailable() {
    std::ifstream f("/proc/meminfo");
    std::string key;
    int64_t kb = 0;
    std::string unit;
    while (f >> key >> kb >> unit)
        if (key == "MemAvailable:") return kb * 1024;
    return 0;
}

int64_t memBudget(const RunSettings& s) {
    if (s.mem > 0) return s.mem;
    const int64_t avail = memAvailable();
    const int64_t four = int64_t(4) << 30;
    return avail > 0 ? std::min(four, avail / 2) : int64_t(1) << 30;
}

std::string formatBytes(int64_t b) {
    char buf[32];
    if (b >= (int64_t(1) << 30)) std::snprintf(buf, sizeof buf, "%.1f GB", static_cast<double>(b) / (1 << 30));
    else std::snprintf(buf, sizeof buf, "%.0f MB", static_cast<double>(b) / (1 << 20));
    return buf;
}

}  // namespace ta
