// Registration of the sca25519 target: the capture replay the timeline's
// --capture runs (replay.py), its label check and replay meta
// (timeline.py _capture_run), the dep-bit flip and the lead-in.
#include "sca25519.h"

#include "py_compat.h"

namespace emu::sca25519 {
namespace {

std::string hexOf(const Bytes& b)
{
    static const char* hx = "0123456789abcdef";
    std::string t;
    for (uint8_t c : b) {
        t += hx[c >> 4];
        t += hx[c & 15];
    }
    return t;
}

class Replay : public CaptureReplay {
public:
    explicit Replay(ReplayPlan p) : plan_(std::move(p)) {}

    std::string entry() const override { return plan_.entry(); }
    bool wholeCall() const override { return plan_.region == "full"; }
    std::string region() const override { return plan_.region; }
    int64_t first() const override { return plan_.first; }
    int64_t last() const override { return plan_.last; }

    Status args(const ElfImage& img, std::vector<EmuArg>& out) const override
    {
        const auto point = img.resolve("input_point");
        if (!point)
            return Status::error(missingSymbolText(img, "input_point"), "KeyError");
        out.clear();
        out.push_back(EmuArg::buffer(Bytes(32, 0)));
        if (plan_.usePoint)
            out.push_back(EmuArg::integer(*point));
        return Status::ok();
    }

    Status apply(Emulator& emu, const RunContext& ctx, bool progress) const override
    {
        return applyPlan(emu, plan_, ctx, progress);
    }

    Status replayMeta(Emulator& emu, json::Value& out, std::vector<std::string>& bad) const override
    {
        std::vector<std::pair<std::string, int>> widths;
        for (const auto& [name, want] : plan_.labelsRow)
            widths.push_back({name, static_cast<int>(want.size())});
        const auto got = readLabels(emu, widths);
        // check_labels
        json::Value labels = json::Value::object();
        bool all = true;
        for (const auto& [name, want] : plan_.labelsRow)
            for (const auto& [gn, gb] : got)
                if (gn == name) {
                    const bool eq = Bytes(gb.begin(), gb.begin() + static_cast<long>(std::min(gb.size(), want.size())))
                        == want;
                    labels.set(name, eq);
                    all = all && eq;
                    if (!eq)
                        bad.push_back(name);
                }
        json::Value notes = json::Value::strings(plan_.notes);
        if (got.empty())
            notes.push("the ELF has no g_sca_labels: the replay can't be checked");
        out = json::Value::object();
        out.set("capture", py::resolvePath(plan_.capture));
        out.set("trace", static_cast<long long>(plan_.trace));
        out.set("mode", plan_.mode);
        out.set("plan_sha", planIdentity(plan_));
        out.set("runs", static_cast<long long>(plan_.runs()));
        out.set("region", plan_.region);
        out.set("first", static_cast<long long>(plan_.first));
        out.set("last", static_cast<long long>(plan_.last));
        out.set("dev_seed", plan_.devSeed);
        out.set("seed", plan_.seed ? json::Value(static_cast<long long>(*plan_.seed)) : json::Value());
        out.set("host_seed", plan_.hostSeed);
        out.set("key", plan_.key);
        out.set("point_hex", hexOf(plan_.points[static_cast<size_t>(plan_.trace)]));
        out.set("ok", plan_.ok ? json::Value(static_cast<long long>(*plan_.ok)) : json::Value());
        const bool any = !labels.members().empty();
        out.set("labels", std::move(labels));
        out.set("match", any ? json::Value(all) : json::Value());
        out.set("notes", std::move(notes));
        return Status::ok();
    }

    std::string iterationFunction() const override { return sca25519::iterationFunction(plan_.region); }
    std::string depLabel() const override { return sca25519::depLabel(plan_.region); }

    std::vector<uint8_t> depKnown(Emulator& emu) const override
    {
        const std::string l = depLabel();
        const auto got = readLabels(emu, {{l, labelWidth(l)}});
        return got.empty() ? Bytes() : got[0].second;
    }

    Status installBitFlip(Emulator& emu, int bit, const std::vector<uint8_t>& known,
                          std::shared_ptr<int> patched) const override
    {
        return sca25519::installBitFlip(emu, depLabel(), bit, known, std::move(patched));
    }

    std::optional<int64_t> leadIn(const ElfImage& img, const Board& board) const override
    {
        return leadInCycles(img, board, plan_.entry(), plan_.usePoint);
    }

private:
    ReplayPlan plan_;
};

class Target : public FirmwareTarget {
public:
    std::string name() const override { return "sca25519"; }
    bool matches(const ElfImage& img) const override
    {
        return img.resolve("g_sca_trig_region").has_value() && img.resolve("cmd_commit_key").has_value();
    }
    bool supportsCapture() const override { return true; }
    bool captureNativeOk(const CaptureRequest& req, std::string& whyNot) const override
    {
        return sca25519::captureNativeOk(req, whyNot);
    }
    Status planCapture(const CaptureRequest& req, std::unique_ptr<CaptureReplay>& out) const override
    {
        ReplayPlan plan;
        Status st = sca25519::planCapture(req, plan);
        if (st)
            out = std::make_unique<Replay>(std::move(plan));
        return st;
    }
};

const RegisterFirmwareTarget reg(std::make_unique<Target>());

} // namespace
} // namespace emu::sca25519
