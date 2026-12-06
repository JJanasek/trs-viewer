// The front door of `python -m scasim.timeline`, natively: the same argv
// (argparse's rules: long-option prefixes, --opt=value, -oVALUE, choices,
// int types, its error texts with exit code 2), the same checks and the
// same output files. Used by trs-emu-timeline and by the timeline dialog.
#pragma once

#include "run_context.h"

#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

namespace emu {

struct TimelineRequest {
    std::vector<std::string> argv;       // as given (argv[1:]), for meta "argv"
    std::optional<std::string> elf, entry, out;
    bool listFunctions = false, features = false, help = false;
    std::vector<std::string> arg, buf, set, mark;
    std::optional<std::string> target;
    std::string window = "auto";
    bool legacyWindow = false, refill = false, inlineCol = false, values = false;
    int64_t maxRows = 1'000'000;
    // capture replay (the target that replays captures: targets/sca25519)
    std::optional<std::string> capture, hostDir, depBits;
    std::optional<int64_t> trace;
    bool noKey = false;
    int64_t maxReplay = 1000;
    // native extension: only index,cycle,cycles,pc,mnemonic (parity checks)
    bool cyclesOnly = false;
};

// argparse: 0 on success, 2 with err = the message after "error: ".
int parseTimelineArgs(const std::vector<std::string>& argv, TimelineRequest& req, std::string& err);

// Whether runTimeline can do this request (false: why_not names what needs
// the Python emulator).
bool supportsNatively(const TimelineRequest& req, std::string& whyNot);

// A run (not --features / --list-functions): emulate, then write the CSV
// (and the sidecar) to req.out, or to `stdoutFile` without --out. Returns 0,
// 1 (st: Python's exception text, or Cancelled) or 2 (st.message: a usage
// error). summary gets run.summary(). A replay that doesn't match its
// capture gives the "WARNING: replay does not match ..." line: into
// *warnings if given (to print after the summary, as Python does), else
// through ctx.status.
int runTimeline(const TimelineRequest& req, const RunContext& ctx, std::string& summary, Status& st,
                FILE* stdoutFile = stdout, std::vector<std::string>* warnings = nullptr);

// The whole command line as `python -m scasim.timeline` behaves: output to
// out, progress and errors to err. Returns the exit code.
int timelineMain(const std::vector<std::string>& argv, const RunContext& ctx, FILE* out, FILE* err);

extern const char* const kTimelineFeatures;   // the --features line

} // namespace emu
