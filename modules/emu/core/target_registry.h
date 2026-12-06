// Firmware-specific parts of the timeline: each folder under targets/
// registers one FirmwareTarget. A target that can replay a capture folder
// (--capture) plans the replay into a CaptureReplay, which the generic
// front door (timeline_cli) then runs: the setup before the recorded call,
// the label check and the replay meta afterwards, the dep-bit flips and the
// lead-in. Python: replay.py and targets/<t>.py of sca-sim-trace.
#pragma once

#include "boards.h"
#include "elf_image.h"
#include "emulate.h"
#include "emulator.h"
#include "json_py.h"
#include "run_context.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace emu {

// What --capture and its options asked for.
struct CaptureRequest {
    std::string capture;               // DIR as given
    std::optional<int64_t> trace;
    std::optional<std::string> hostDir;
    std::string elf;                   // the ELF path as given
    bool noKey = false;
    int64_t maxReplay = 1000;
};

// One planned replay (ReplayPlan plus what the timeline does with it).
class CaptureReplay {
public:
    virtual ~CaptureReplay() = default;

    virtual std::string entry() const = 0;          // the scalar multiplication it ran
    virtual bool wholeCall() const = 0;             // region 'full': window call, no gate
    virtual std::string region() const = 0;
    virtual int64_t first() const = 0;
    virtual int64_t last() const = 0;
    // the recorded call's arguments (the ELF's own input buffer by address)
    virtual Status args(const ElfImage& img, std::vector<EmuArg>& out) const = 0;
    // apply_plan: bring a fresh emulator to the state before the recorded
    // call. ctx.status gets the progress lines only if `progress`.
    virtual Status apply(Emulator& emu, const RunContext& ctx, bool progress) const = 0;
    // after the recorded call: meta "replay"; `bad` gets the labels that
    // differ (for the WARNING line)
    virtual Status replayMeta(Emulator& emu, json::Value& out, std::vector<std::string>& bad) const = 0;
    // ITERATION_FUNCTION[region], or empty
    virtual std::string iterationFunction() const = 0;
    // DEP_LABELS[region], or empty when the region has no key-bit flip
    virtual std::string depLabel() const = 0;
    // read_labels of the dep label after the base run (its known value)
    virtual std::vector<uint8_t> depKnown(Emulator& emu) const = 0;
    // install_bit_flip: the one-shot write hook; *patched counts the copies
    virtual Status installBitFlip(Emulator& emu, int bit, const std::vector<uint8_t>& known,
                                  std::shared_ptr<int> patched) const = 0;
    // lead_in_cycles for region 'full' (nullopt: not measurable)
    virtual std::optional<int64_t> leadIn(const ElfImage& img, const Board& board) const = 0;
};

class FirmwareTarget {
public:
    virtual ~FirmwareTarget() = default;
    virtual std::string name() const = 0;
    virtual bool matches(const ElfImage& img) const = 0;
    virtual bool supportsCapture() const { return false; }
    // Whether planCapture can do this natively (false: whyNot says what
    // needs the Python emulator, e.g. another host key generator).
    virtual bool captureNativeOk(const CaptureRequest&, std::string& whyNot) const
    {
        whyNot = name() + ": no capture replay";
        return false;
    }
    // plan_capture (errors: Python's SystemExit texts)
    virtual Status planCapture(const CaptureRequest&, std::unique_ptr<CaptureReplay>&) const
    {
        return Status::error(name() + ": no capture replay", "NotImplementedError");
    }
};

struct RegisterFirmwareTarget {
    explicit RegisterFirmwareTarget(std::unique_ptr<FirmwareTarget> t);
};

const std::vector<std::unique_ptr<FirmwareTarget>>& firmwareTargets();
const FirmwareTarget* firmwareTarget(const std::string& name);
// the target that replays captures (sca-sim-trace has one: sca25519)
const FirmwareTarget* captureTarget();

} // namespace emu
