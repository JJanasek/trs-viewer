// The contract every registered module entry keeps, checked for all of them:
// a new module is covered the moment it registers, without a line here.
//
//  - a transform returns exactly transformedCount() samples, a clone and a
//    reset() repeat its output, and fed in pieces (unless it needs whole
//    traces) it gives what it gives in one call;
//  - a file format can open or write, by extensions nobody else claims;
//  - no registry refused an entry at startup (a duplicate id, a missing
//    function), which otherwise only shows on stderr.

#include <gtest/gtest.h>

#include "file_format.h"
#include "processing.h"
#include "transform_registry.h"

#include <QSet>

#include <cmath>
#include <random>
#include <string>
#include <vector>

namespace {

std::vector<float> signal(int64_t n, uint32_t seed = 7) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0.0f, 1.0f);
    std::vector<float> v(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; i++)
        v[static_cast<size_t>(i)] = std::sin(0.05f * static_cast<float>(i)) + 0.2f * noise(rng);
    return v;
}

// Runs t over `in` in one call (after reset()); the output, sized to it.
std::vector<float> runWhole(ITransform& t, const std::vector<float>& in) {
    t.reset();
    const int64_t n = static_cast<int64_t>(in.size());
    std::vector<float> buf(static_cast<size_t>(std::max<int64_t>(n, t.transformedCount(n)) + 1));
    std::copy(in.begin(), in.end(), buf.begin());
    const int64_t out = t.apply(buf.data(), n, 0);
    buf.resize(static_cast<size_t>(std::max<int64_t>(out, 0)));
    return buf;
}

// The same in pieces of `piece` samples, carrying the stage's state across.
std::vector<float> runPieces(ITransform& t, const std::vector<float>& in, int64_t piece) {
    t.reset();
    std::vector<float> out;
    for (int64_t at = 0; at < static_cast<int64_t>(in.size()); at += piece) {
        const int64_t n = std::min<int64_t>(piece, static_cast<int64_t>(in.size()) - at);
        std::vector<float> buf(static_cast<size_t>(std::max<int64_t>(n, t.transformedCount(n)) + 1));
        std::copy(in.begin() + at, in.begin() + at + n, buf.begin());
        const int64_t got = t.apply(buf.data(), n, at);
        out.insert(out.end(), buf.begin(), buf.begin() + std::max<int64_t>(got, 0));
    }
    return out;
}

bool same(const std::vector<float>& a, const std::vector<float>& b, std::string& why) {
    if (a.size() != b.size()) { why = std::to_string(a.size()) + " vs " + std::to_string(b.size()) + " samples"; return false; }
    for (size_t i = 0; i < a.size(); i++) {
        const bool both_nan = std::isnan(a[i]) && std::isnan(b[i]);
        if (!both_nan && std::fabs(a[i] - b[i]) > 1e-4f * (1.0f + std::fabs(a[i]))) {
            why = "sample " + std::to_string(i) + ": " + std::to_string(a[i]) + " vs " + std::to_string(b[i]);
            return false;
        }
    }
    return true;
}

// Every stage that builds from its defaults (the ones with their own GUI
// editor and no ParamSpecs don't), with its registry id.
std::vector<std::pair<std::string, std::shared_ptr<ITransform>>> stages() {
    std::vector<std::pair<std::string, std::shared_ptr<ITransform>>> out;
    for (const TransformInfo& t : TransformRegistry::instance().all())
        if (auto tx = TransformRegistry::instance().make(t.id, {}))
            out.emplace_back(t.id.toStdString(), std::move(tx));
    return out;
}

}  // namespace

TEST(ModuleContract, NoRegistryRefusedAnEntry) {
    EXPECT_TRUE(TransformRegistry::instance().refused().empty())
        << TransformRegistry::instance().refused().join(", ").toStdString();
    EXPECT_TRUE(FileFormatRegistry::instance().refused().empty())
        << FileFormatRegistry::instance().refused().join(", ").toStdString();
}

TEST(ModuleContract, StagesBuildFromTheirDefaults) {
    // A stage that lists ParamSpecs builds from their defaults. One without
    // may need its own GUI editor (test_gui_contract checks it has one).
    for (const TransformInfo& t : TransformRegistry::instance().all())
        if (!t.params.empty())
            EXPECT_NE(TransformRegistry::instance().make(t.id, {}), nullptr) << t.id.toStdString();
    EXPECT_GE(stages().size(), 10u);
}

TEST(ModuleContract, StagesReturnTheirTransformedCount) {
    for (auto& [id, tx] : stages())
        for (int64_t n : {0, 1, 7, 1000}) {
            const auto out = runWhole(*tx, signal(n));
            EXPECT_EQ(static_cast<int64_t>(out.size()), tx->transformedCount(n)) << id << " on " << n << " samples";
        }
}

TEST(ModuleContract, ACloneAndAResetRepeatTheOutput) {
    const auto in = signal(1000);
    for (auto& [id, tx] : stages()) {
        const auto first = runWhole(*tx, in);
        auto copy = tx->clone();
        ASSERT_NE(copy, nullptr) << id;
        std::string why;
        // A stage that adds noise (Gaussian Noise) draws new values on every
        // call: only its length is checked.
        const bool random = id == "gaussian_noise";
        const auto again = runWhole(*tx, in);
        const auto cloned = runWhole(*copy, in);
        EXPECT_EQ(again.size(), first.size()) << id;
        EXPECT_EQ(cloned.size(), first.size()) << id;
        if (random) continue;
        EXPECT_TRUE(same(first, again, why)) << id << " after reset(): " << why;
        EXPECT_TRUE(same(first, cloned, why)) << id << " clone: " << why;
    }
}

TEST(ModuleContract, PiecesGiveWhatOneCallGives) {
    const auto in = signal(1000);
    for (auto& [id, tx] : stages()) {
        if (tx->requiresWholeTrace() || id == "gaussian_noise") continue;
        const auto whole = runWhole(*tx, in);
        for (int64_t piece : {1, 64, 333}) {
            std::string why;
            EXPECT_TRUE(same(whole, runPieces(*tx, in, piece), why)) << id << " in pieces of " << piece << ": " << why;
        }
    }
}

TEST(ModuleContract, FileFormatsAreCompleteAndDistinct) {
    QSet<QString> exts;
    for (const FileFormatInfo& f : FileFormatRegistry::instance().all()) {
        const std::string id = f.id.toStdString();
        EXPECT_FALSE(f.name.isEmpty()) << id;
        EXPECT_FALSE(f.extensions.isEmpty()) << id;
        EXPECT_TRUE(f.open || f.create) << id;
        for (const QString& e : f.extensions) {
            EXPECT_EQ(e, e.toLower()) << id;
            EXPECT_FALSE(e.startsWith('.')) << id;
            EXPECT_FALSE(exts.contains(e)) << id << " ." << e.toStdString();
            exts.insert(e);
            EXPECT_EQ(FileFormatRegistry::instance().forPath("x." + e), &f) << id;
        }
    }
}
