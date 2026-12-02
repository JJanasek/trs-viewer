// Clip: limit every sample to [low, high].
//
// This is also the example module (docs/modules.md): a pipeline stage is one
// file with an ITransform and a registry entry. Nothing else in the tree
// names it. The entry puts it in the pipeline drop-down, gives it a
// parameter dialog, and makes it usable in chain files and trs-cli pipelines.

#include "transform_registry.h"

#include <algorithm>

namespace {

class ClipTransform : public ITransform {
public:
    ClipTransform(float low, float high) : low_(std::min(low, high)), high_(std::max(low, high)) {}

    // Shown in the pipeline list. Starts with the registered name, which is
    // how the list finds this stage's help text.
    std::string name() const override {
        return "Clip [" + std::to_string(low_) + ", " + std::to_string(high_) + "]";
    }

    // Sample by sample, no state: safe on any chunk of a trace, from any thread
    // (each thread works on its own clone()).
    int64_t apply(float* buf, int64_t count, int64_t) override {
        for (int64_t i = 0; i < count; i++) buf[i] = std::clamp(buf[i], low_, high_);
        return count;
    }

    std::shared_ptr<ITransform> clone() const override {
        return std::make_shared<ClipTransform>(*this);
    }

private:
    float low_, high_;
};

const RegisterTransform reg([] {
    TransformInfo t;
    t.id = "clip";   // saved in chain files: never rename
    t.name = "Clip";
    t.summary = "Limit every sample to a range.";
    t.use_for =
        "Taming a few huge glitches or a saturated trigger edge, so they don't dominate "
        "an alignment or the display scale.";
    t.watch_out =
        "Clipped samples all carry the same value, so leakage in them is gone. Keep the "
        "range wide enough that only outliers are hit.";
    t.params = {
        ParamSpec::real("low", "Lowest value", -1.0, -1e9, 1e9, 4,
                        "Samples below this become this value."),
        ParamSpec::real("high", "Highest value", 1.0, -1e9, 1e9, 4,
                        "Samples above this become this value."),
    };
    t.make = [](const Params& p) {
        return std::make_shared<ClipTransform>(static_cast<float>(paramReal(p, "low", -1.0)),
                                               static_cast<float>(paramReal(p, "high", 1.0)));
    };
    return t;
}());

}  // namespace
