// trs-emu-timeline: the native drop-in for `python -m scasim.timeline`.
//
// Same argv, same files (timeline CSV, values sidecar), same --features and
// --list-functions output, Python's error texts and exit codes (1 for an
// exception's last traceback line, 2 for a usage error). Native extension:
// --cycles-only writes only index,cycle,cycles,pc,mnemonic. --capture
// replays through the registered target (targets/sca25519).
#include "run_context.h"
#include "timeline_cli.h"

#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv)
{
    std::vector<std::string> args(argv + 1, argv + argc);
    emu::RunContext ctx;
    ctx.status = [](const std::string& s) { std::fprintf(stderr, "%s\n", s.c_str()); };
    return emu::timelineMain(args, ctx, stdout, stderr);
}
