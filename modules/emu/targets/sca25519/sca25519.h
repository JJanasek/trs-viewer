// The sca25519 firmware target (sca-sim-trace's replay.py and
// targets/sca25519.py): reading a capture folder into a replay plan,
// bringing an emulator to the state before trace N, the key-bit flip of
// --dep-bits and the lead-in of region 'full'.
#pragma once

#include "emulator.h"
#include "npz.h"
#include "json_py.h"
#include "run_context.h"
#include "target_registry.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace emu::sca25519 {

using Bytes = std::vector<uint8_t>;

// crypto/include/sca25519_profiling.h
int trigRegionCode(const std::string& region);          // -1 if unknown
extern const std::vector<std::pair<const char*, int>> kLabelOffsets;   // LABEL_OFFSETS, in order
int labelOffset(const std::string& name);              // -1 if none
int fieldWidth(const std::string& name);               // FIELD_WIDTHS (0 if none)
int labelWidth(const std::string& name);               // LABEL_WIDTHS.get(name, 32)
std::string iterationFunction(const std::string& region);
std::string depLabel(const std::string& region);       // DEP_LABELS

struct ReplayPlan {
    std::string capture;                  // resolved folder
    int64_t trace = 0;
    std::string region;
    int regionCode = 0;
    int64_t first = 0, last = 0;
    std::vector<Bytes> points;            // 0..trace
    bool usePoint = false;
    std::string mode;
    json::Value devSeed;                  // null or the seed (raw from meta.json for pico)
    std::optional<int64_t> seed;
    std::vector<std::vector<Bytes>> keyBlobs;
    std::vector<std::pair<std::string, Bytes>> labelsRow;
    std::optional<int64_t> ok;
    json::Value hostSeed;                 // raw
    json::Value keyMode = "none";         // raw
    std::string key = "none";
    std::vector<std::string> notes;
    std::vector<Bytes> initBlobs;
    bool sanityRun = false;
    std::optional<std::vector<int64_t>> seeds;

    size_t runs() const { return keyBlobs.size(); }
    std::string entry() const
    {
        return usePoint ? "crypto_scalarmult_curve25519" : "crypto_scalarmult_base_curve25519";
    }
};

// Whether the native planner can follow this capture (the host key
// generator is the one it was ported from, the label dtypes are readable).
// true also when planCapture will fail with Python's own error.
bool captureNativeOk(const CaptureRequest& req, std::string& whyNot);
// plan_capture
Status planCapture(const CaptureRequest& req, ReplayPlan& plan);
// plan_identity
std::string planIdentity(const ReplayPlan& plan);
// apply_plan
Status applyPlan(Emulator& emu, const ReplayPlan& plan, const RunContext& ctx, bool progress);
// commit_key
Status commitKey(Emulator& emu, const Bytes& blob, const RunContext& ctx);
// read_labels: empty if the ELF has no g_sca_labels
std::vector<std::pair<std::string, Bytes>> readLabels(Emulator& emu,
                                                      const std::vector<std::pair<std::string, int>>& widths);
// install_bit_flip for one label (no extra targets)
Status installBitFlip(Emulator& emu, const std::string& label, int bit, const Bytes& known,
                      std::shared_ptr<int> patched);
// lead_in_cycles
std::optional<int64_t> leadInCycles(const ElfImage& img, const Board& board, const std::string& entry,
                                    bool usePoint, const std::string& caller = "cmd_go");

// one labels.npz array as np.load gives it
struct LabelArray {
    NpyArray a;
    bool usable = false;                 // a supported dtype in C order
    int64_t rows() const { return a.shape.empty() ? 1 : a.shape[0]; }
    int64_t rowElems() const;            // elements per row (1 for 1-D)
    int64_t asInt(int64_t i) const { return npyElementAsInt64(a, i); }      // int(), floats truncated
    double asDouble(int64_t i) const { return npyElementAsDouble(a, i); }
    bool anyNonZero() const;             // a.any()
    Bytes rowBytes(int64_t r) const;     // row r's bytes, little-endian elements
};
// np.load: the entries named without ".npy"
Status loadLabels(const std::string& path, std::map<std::string, LabelArray>& out, bool& missing);

} // namespace emu::sca25519
