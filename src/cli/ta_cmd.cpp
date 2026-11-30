// trs-cli ta …: template attacks. Flags map onto the same keys as recipes
// ("--min-dist 5" is min_dist), through ta::apply*Key.
#include "ta_cmd.h"

#include "cli_common.h"
#include "ta/run.h"

#include <cstdio>
#include <string>

namespace {

const char* kTaUsage =
    "usage: trs-cli ta <command> [options]\n"
    "\n"
    "commands:\n"
    "  poi      statistics of the traces per class, point-of-interest scores\n"
    "  profile  templates from profiling traces → model .npz\n"
    "  attack   score traces with a model → posteriors .npz\n"
    "\n"
    "data:    --data FILE|FOLDER|LIST (repeatable)  --traces A:B  --window A:B (raw samples)\n"
    "         --shuffle SEED  --split-file idx.npy  --require LABEL  --chain pipeline.json\n"
    "         --shifts shifts.csv\n"
    "targets: --target SPEC (repeatable): lam:bits  lam[3]:byte  lam[0]:low4  lam:hw\n"
    "         lam[0:4]:hw32  x:hw16  inputs[0:256]:value[-3328..3328]  data[0]:byte\n"
    "poi:     --method snr,sosd,sost,t,corr,f  --k 20  --min-dist 1  --min-class-count 2\n"
    "         --out poi.npz  --stats-out stats.npz  --stats-in stats.npz (merge)\n"
    "profile: --poi snr|sosd|sost|t|corr|f  --k 20  --min-dist 1  --reduce samples|pca|lda\n"
    "         --pre-k N  --dims N  --shrink none|oas|ALPHA  --ridge R  --prior auto|uniform|binomial|empirical\n"
    "         --min-class-count 2  --model model.npz\n"
    "attack:  --model model.npz  --out post.npz  --format logpmf|prob|llr (the window and pipeline\n"
    "         come from the model; give the attack traces' own --shifts)\n"
    "general: --threads 4  --mem 4G  --quiet\n";

std::string keyOf(std::string flag) {
    for (char& c : flag) if (c == '-') c = '_';
    return flag;
}

// Flags → a step through the step's key function, then run it.
template <class Step, class ApplyFn, class RunFn>
int runCmd(const char* name, const Args& args, ApplyFn apply, RunFn run) {
    Step step;
    ta::RunSettings rs;
    for (const auto& [flag, value] : args.all()) {
        const std::string key = keyOf(flag);
        std::string err;
        ta::KeyResult r = ta::applySettingsKey(rs, key, value, err);
        if (r == ta::KeyResult::Unknown) r = apply(step, key, value, err);
        if (r == ta::KeyResult::Error) { std::fprintf(stderr, "ta %s: %s\n", name, err.c_str()); return 2; }
        if (r == ta::KeyResult::Unknown) { std::fprintf(stderr, "ta %s: unknown option --%s\n", name, flag.c_str()); return 2; }
    }
    for (const std::string& p : args.positional()) step.data.files.push_back(p);
    setQuiet(rs.quiet);
    std::string err;
    const bool ok = run(step, rs, &progress,
                        [&](const std::string& s) { if (!rs.quiet) std::fprintf(stdout, "%s\n", s.c_str()); }, err);
    if (!ok) { std::fprintf(stderr, "ta %s: %s\n", name, err.c_str()); return err == "Cancelled." ? 130 : 1; }
    return 0;
}

}  // namespace

int taCommand(int argc, char** argv, int start) {
    if (start >= argc || std::string(argv[start]) == "--help") {
        std::fputs(kTaUsage, start >= argc ? stderr : stdout);
        return start >= argc ? 2 : 0;
    }
    const std::string cmd = argv[start];
    const Args args(argc, argv, start + 1, {"quiet"});
    if (cmd == "poi") return runCmd<ta::PoiStep>("poi", args, ta::applyPoiKey, ta::runPoi);
    if (cmd == "profile") return runCmd<ta::ProfileStep>("profile", args, ta::applyProfileKey, ta::runProfile);
    if (cmd == "attack") return runCmd<ta::AttackStep>("attack", args, ta::applyAttackKey, ta::runAttack);
    std::fprintf(stderr, "trs-cli ta: unknown command '%s'\n\n%s", cmd.c_str(), kTaUsage);
    return 2;
}
