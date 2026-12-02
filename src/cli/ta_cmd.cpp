// trs-cli ta …: template attacks. Flags map onto the same keys as recipes
// ("--min-dist 5" is min_dist), through ta::apply*Key.
#include "ta_cmd.h"

#include "cli_common.h"
#include "ta/run.h"

#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

#include <cstdio>
#include <string>
#include <type_traits>

namespace {

const char* kTaUsage =
    "usage: trs-cli ta <command> [options]\n"
    "\n"
    "commands:\n"
    "  poi      statistics of the traces per class, point-of-interest scores\n"
    "  profile  templates from profiling traces → model .npz\n"
    "  attack   score traces with a model → posteriors .npz\n"
    "  evaluate accuracy, guessing entropy, perceived information, group ranks\n"
    "  calibrate  temperatures from validation posteriors → a calibrated copy of the model\n"
    "  crossfit   k-fold profile + attack: posteriors for every trace from models that never saw it\n"
    "  scan     a template on every tile of the window, scored on held-out traces: where the leakage is\n"
    "  run      a recipe: steps as JSON, keys named like the options (trs-cli ta run r.json\n"
    "           [--set steps.1.k=40]); any command with --dump-recipe prints its recipe\n"
    "\n"
    "data:    --data FILE|FOLDER|LIST (repeatable)  --traces A:B  --window A:B (raw samples)\n"
    "         --shuffle SEED  --split-file idx.npy  --require LABEL  --chain pipeline.json\n"
    "         --shifts shifts.csv\n"
    "targets: --target SPEC (repeatable): lam:bits  lam[3]:byte  lam[0]:low4  lam:hw\n"
    "         lam[0:4]:hw32  x:hw16  inputs[0:256]:value[-3328..3328]  data[0]:byte\n"
    "         SPEC@+A:+B  its own window, raw samples from the --window start (@A:B: from\n"
    "         the trace start); the traces are read over all targets' windows\n"
    "poi:     --method snr,sosd,sost,t,corr,f  --k 20  --min-dist 1  --min-class-count 2\n"
    "         --out poi.npz  --stats-out stats.npz  --stats-in stats.npz (merge)\n"
    "profile: --poi snr|sosd|sost|t|corr|f  --k 20  --min-dist 1  --reduce samples|pca|lda\n"
    "         --pre-k N  --dims N  --shrink none|oas|ALPHA  --ridge R  --prior auto|uniform|binomial|empirical\n"
    "         --min-class-count 2  --missing shrink|exclude  --model model.npz\n"
    "         --cov pooled|per-class|shrunk:ALPHA  one covariance for all classes (first order), one per\n"
    "         class (also class-dependent variances and covariances: second order within the points),\n"
    "         or each class's blended with the pooled one (ALPHA: the pooled one's weight)\n"
    "attack:  --model model.npz  --out post.npz  --format logpmf|prob|llr|topk:K (the window and pipeline\n"
    "         come from the model; give the attack traces' own --shifts)\n"
    "         --allow-overlap (score the model's own traces)  --allow-unaligned (an aligned model without --shifts)\n"
    "linear:  --model-kind linear [--basis bits|hw] [--basis-bits N]: a stochastic model (mean linear in\n"
    "         the value's bits or HW, one noise covariance); every class gets a template; POIs by R²;\n"
    "         --beta-ridge R regularises the regression\n"
    "calibrate: --posteriors val_post.npz --model m.npz --out m_cal.npz [--global]\n"
    "crossfit: profile options + --folds K --out post.npz [--format logpmf|prob|llr]\n"
    "scan:    --tile W[,W2,...] (several sizes compared on the same split)  [--stride S (W/2)]\n"
    "         [--k N (the N best points per tile, for wide tiles; 0 = every sample)  --poi snr|...  --min-dist 1]\n"
    "         [--holdout 0.25]  [--split-seed 1]  [--null-seed 1|off]  [--out scan.npz]\n"
    "         [--cov ...  --shrink oas|none|ALPHA  --ridge R  --prior ...  --min-class-count 2  --missing ...]\n"
    "evaluate: --posteriors post.npz  --groups auto|words|bytes|all|none  --bins 4000  --report r.json\n"
    "profile --null-labels SEED: shuffle the labels first (a control; nothing should be learnt)\n"
    "general: --threads 4  --mem 4G  --quiet\n";

std::string keyOf(std::string flag) {
    for (char& c : flag) if (c == '-') c = '_';
    return flag;
}

bool isSettingsKey(const std::string& key) { return key == "threads" || key == "mem" || key == "quiet"; }

// key/value pairs (flags or recipe entries) → a step, through the step's key function.
template <class Step, class ApplyFn>
bool applyPairs(const char* name, const std::vector<std::pair<std::string, std::string>>& pairs, Step& step,
                ta::RunSettings& rs, ApplyFn apply) {
    for (const auto& [key, value] : pairs) {
        std::string err;
        ta::KeyResult r = ta::applySettingsKey(rs, key, value, err);
        if (r == ta::KeyResult::Unknown) r = apply(step, key, value, err);
        if (r == ta::KeyResult::Error) { std::fprintf(stderr, "ta %s: %s\n", name, err.c_str()); return false; }
        if (r == ta::KeyResult::Unknown) {
            std::fprintf(stderr, "ta %s: unknown option --%s\n", name, key.c_str());
            return false;
        }
    }
    return true;
}

template <class Step, class RunFn>
int runStep(const char* name, const Step& step, const ta::RunSettings& rs, RunFn run) {
    setQuiet(rs.quiet);
    std::string err;
    const bool ok = run(step, rs, &progress,
                        [&](const std::string& s) { if (!rs.quiet) std::fprintf(stdout, "%s\n", s.c_str()); }, err);
    if (!ok) { std::fprintf(stderr, "ta %s: %s\n", name, err.c_str()); return err == "Cancelled." ? 130 : 1; }
    return 0;
}

// The flags as a one-step recipe.
void dumpRecipe(const char* name, const std::vector<std::pair<std::string, std::string>>& pairs) {
    QJsonObject step, settings;
    step["kind"] = name;
    for (const auto& [key, value] : pairs) {
        QJsonObject& o = isSettingsKey(key) ? settings : step;
        const QString k = QString::fromStdString(key);
        if (key == "target" || key == "data") {
            QJsonArray a = o.value(k).toArray();
            a.append(QString::fromStdString(value));
            o[k] = a;
        } else {
            o[k] = QString::fromStdString(value);
        }
    }
    QJsonObject root;
    root["version"] = 1;
    if (!settings.isEmpty()) root["settings"] = settings;
    root["steps"] = QJsonArray{step};
    std::fputs(QJsonDocument(root).toJson(QJsonDocument::Indented).constData(), stdout);
}

std::vector<std::pair<std::string, std::string>> flagPairs(const Args& args, bool& dump) {
    std::vector<std::pair<std::string, std::string>> out;
    dump = false;
    for (const auto& [flag, value] : args.all()) {
        if (flag == "dump-recipe") { dump = true; continue; }
        out.push_back({keyOf(flag), value});
    }
    return out;
}

template <class Step, class ApplyFn, class RunFn>
int runCmd(const char* name, const Args& args, ApplyFn apply, RunFn run) {
    bool dump = false;
    auto pairs = flagPairs(args, dump);
    if constexpr (!std::is_same_v<Step, ta::EvaluateStep> && !std::is_same_v<Step, ta::CalibrateStep>)
        for (const std::string& p : args.positional()) pairs.push_back({"data", p});
    Step step;
    ta::RunSettings rs;
    if (!applyPairs(name, pairs, step, rs, apply)) return 2;
    if (dump) { dumpRecipe(name, pairs); return 0; }
    return runStep(name, step, rs, run);
}

// A JSON value as option values: arrays repeat the key. Objects and null
// aren't option values.
bool jsonPairs(const QString& key, const QJsonValue& v, std::vector<std::pair<std::string, std::string>>& out,
               std::string& err) {
    if (v.isArray()) {
        for (const QJsonValue& e : v.toArray()) {
            if (e.isArray()) { err = key.toStdString() + ": a list inside a list"; return false; }
            if (!jsonPairs(key, e, out, err)) return false;
        }
        return true;
    }
    if (v.isNull() || v.isUndefined() || v.isObject()) {
        err = key.toStdString() + ": expected a string, number, true/false or a list of them";
        return false;
    }
    QString s;
    if (v.isBool()) s = v.toBool() ? "true" : "false";
    else if (v.isDouble()) {
        const double d = v.toDouble();
        s = d == static_cast<double>(static_cast<int64_t>(d)) ? QString::number(static_cast<qint64>(d)) : QString::number(d, 'g', 17);
    } else s = v.toString();
    out.push_back({keyOf(key.toStdString()), s.toStdString()});   // model-kind = model_kind
    return true;
}

// "steps.1.k=40", "data.window=0:100", "settings.threads=2"
bool applySet(QJsonObject& root, const std::string& expr, std::string& err) {
    const auto eq = expr.find('=');
    if (eq == std::string::npos) { err = "--set: expected path=value"; return false; }
    const QStringList path = QString::fromStdString(expr.substr(0, eq)).split('.');
    const QString value = QString::fromStdString(expr.substr(eq + 1));
    if (path.size() == 3 && path[0] == "steps") {
        QJsonArray steps = root.value("steps").toArray();
        bool ok = false;
        const int i = path[1].toInt(&ok);
        if (!ok || i < 0 || i >= steps.size()) { err = "--set: no step " + path[1].toStdString(); return false; }
        QJsonObject st = steps[i].toObject();
        st[path[2]] = value;
        steps[i] = st;
        root["steps"] = steps;
        return true;
    }
    if (path.size() == 2 && (path[0] == "data" || path[0] == "settings")) {
        QJsonObject o = root.value(path[0]).toObject();
        o[path[1]] = value;
        root[path[0]] = o;
        return true;
    }
    err = "--set: use steps.N.key=value, data.key=value or settings.key=value";
    return false;
}

int runRecipe(const Args& args) {
    if (args.positional().size() != 1) { std::fputs("ta run: give one recipe file\n", stderr); return 2; }
    const std::string path = args.positional()[0];
    QFile f(QString::fromStdString(path));
    if (!f.open(QIODevice::ReadOnly)) { std::fprintf(stderr, "ta run: cannot read %s\n", path.c_str()); return 1; }
    QJsonParseError perr;
    QJsonObject root = QJsonDocument::fromJson(f.readAll(), &perr).object();
    if (perr.error != QJsonParseError::NoError) {
        std::fprintf(stderr, "ta run: %s: %s\n", path.c_str(), perr.errorString().toUtf8().constData());
        return 1;
    }
    if (root.value("version").toInt(1) > 1) { std::fprintf(stderr, "ta run: %s: made for a newer trs-cli\n", path.c_str()); return 1; }
    for (auto it = root.begin(); it != root.end(); ++it) {
        static const QStringList known{"version", "settings", "data", "steps", "name", "description", "comment"};
        if (!known.contains(it.key())) {
            std::fprintf(stderr, "ta run: %s: unknown key '%s' (version, settings, data, steps, name, description)\n",
                         path.c_str(), it.key().toUtf8().constData());
            return 2;
        }
    }
    if (!root.value("settings").isUndefined() && !root.value("settings").isObject()) { std::fprintf(stderr, "ta run: %s: settings must be an object\n", path.c_str()); return 2; }
    if (!root.value("data").isUndefined() && !root.value("data").isObject()) { std::fprintf(stderr, "ta run: %s: data must be an object\n", path.c_str()); return 2; }
    if (!root.value("steps").isArray()) { std::fprintf(stderr, "ta run: %s: steps must be a list\n", path.c_str()); return 2; }
    for (const std::string& e : args.getAll("set")) {
        std::string err;
        if (!applySet(root, e, err)) { std::fprintf(stderr, "ta run: %s\n", err.c_str()); return 2; }
    }
    // Settings from the recipe, then the command line's.
    std::vector<std::pair<std::string, std::string>> settings;
    const QJsonObject set = root.value("settings").toObject();
    for (auto it = set.begin(); it != set.end(); ++it) {
        std::string err;
        if (!jsonPairs(it.key(), it.value(), settings, err)) { std::fprintf(stderr, "ta run: %s: settings.%s\n", path.c_str(), err.c_str()); return 2; }
    }
    for (const auto& [flag, value] : args.all())
        if (isSettingsKey(keyOf(flag))) settings.push_back({keyOf(flag), value});
        else if (flag != "set") { std::fprintf(stderr, "ta run: unknown option --%s\n", flag.c_str()); return 2; }
    const QJsonObject data = root.value("data").toObject();
    const QJsonArray steps = root.value("steps").toArray();
    if (steps.isEmpty()) { std::fprintf(stderr, "ta run: the recipe has no steps\n"); return 2; }
    for (int i = 0; i < steps.size(); i++) {
        if (!steps[i].isObject()) { std::fprintf(stderr, "ta run: %s: step %d is not an object\n", path.c_str(), i); return 2; }
        const QJsonObject st = steps[i].toObject();
        const std::string kind = st.value("kind").toString().toStdString();
        std::vector<std::pair<std::string, std::string>> pairs = settings;
        std::string err;
        bool ok = true;
        // The recipe's data block: defaults for the steps that read traces.
        // attack takes the window and pipeline from its model, and its targets too.
        if (kind != "evaluate" && kind != "calibrate")
            for (auto it = data.begin(); ok && it != data.end(); ++it) {
                if (st.contains(it.key())) continue;
                if (kind == "attack" && (it.key() == "window" || it.key() == "chain" || it.key() == "target")) continue;
                ok = jsonPairs(it.key(), it.value(), pairs, err);
                if (!ok) err = "data." + err;
            }
        for (auto it = st.begin(); ok && it != st.end(); ++it)
            if (it.key() != "kind") {
                ok = jsonPairs(it.key(), it.value(), pairs, err);
                if (!ok) err = "steps." + std::to_string(i) + "." + err;
            }
        if (!ok) { std::fprintf(stderr, "ta run: %s: %s\n", path.c_str(), err.c_str()); return 2; }
        std::fprintf(stdout, "== step %d: %s\n", i, kind.c_str());
        std::fflush(stdout);
        int rc = 2;
        ta::RunSettings rs;
        if (kind == "poi") {
            ta::PoiStep s;
            rc = applyPairs("poi", pairs, s, rs, ta::applyPoiKey) ? runStep("poi", s, rs, ta::runPoi) : 2;
        } else if (kind == "profile") {
            ta::ProfileStep s;
            rc = applyPairs("profile", pairs, s, rs, ta::applyProfileKey) ? runStep("profile", s, rs, ta::runProfile) : 2;
        } else if (kind == "attack") {
            ta::AttackStep s;
            rc = applyPairs("attack", pairs, s, rs, ta::applyAttackKey) ? runStep("attack", s, rs, ta::runAttack) : 2;
        } else if (kind == "calibrate") {
            ta::CalibrateStep s;
            rc = applyPairs("calibrate", pairs, s, rs, ta::applyCalibrateKey) ? runStep("calibrate", s, rs, ta::runCalibrate) : 2;
        } else if (kind == "crossfit") {
            ta::CrossfitStep s;
            rc = applyPairs("crossfit", pairs, s, rs, ta::applyCrossfitKey) ? runStep("crossfit", s, rs, ta::runCrossfit) : 2;
        } else if (kind == "scan") {
            ta::ScanStep s;
            rc = applyPairs("scan", pairs, s, rs, ta::applyScanKey) ? runStep("scan", s, rs, ta::runScan) : 2;
        } else if (kind == "evaluate") {
            ta::EvaluateStep s;
            rc = applyPairs("evaluate", pairs, s, rs, ta::applyEvaluateKey) ? runStep("evaluate", s, rs, ta::runEvaluate) : 2;
        } else {
            std::fprintf(stderr, "ta run: %s: step %d: unknown kind '%s' (poi, profile, attack, evaluate, calibrate, crossfit, scan)\n", path.c_str(), i, kind.c_str());
        }
        if (rc != 0) return rc;
    }
    return 0;
}

}  // namespace

int taCommand(int argc, char** argv, int start) {
    if (start >= argc || std::string(argv[start]) == "--help") {
        std::fputs(kTaUsage, start >= argc ? stderr : stdout);
        return start >= argc ? 2 : 0;
    }
    const std::string cmd = argv[start];
    const Args args(argc, argv, start + 1, {"quiet", "dump-recipe", "global", "allow-overlap", "allow-unaligned"});
    if (cmd == "run") return runRecipe(args);
    if (cmd == "poi") return runCmd<ta::PoiStep>("poi", args, ta::applyPoiKey, ta::runPoi);
    if (cmd == "profile") return runCmd<ta::ProfileStep>("profile", args, ta::applyProfileKey, ta::runProfile);
    if (cmd == "attack") return runCmd<ta::AttackStep>("attack", args, ta::applyAttackKey, ta::runAttack);
    if (cmd == "evaluate") return runCmd<ta::EvaluateStep>("evaluate", args, ta::applyEvaluateKey, ta::runEvaluate);
    if (cmd == "calibrate") return runCmd<ta::CalibrateStep>("calibrate", args, ta::applyCalibrateKey, ta::runCalibrate);
    if (cmd == "crossfit") return runCmd<ta::CrossfitStep>("crossfit", args, ta::applyCrossfitKey, ta::runCrossfit);
    if (cmd == "scan") return runCmd<ta::ScanStep>("scan", args, ta::applyScanKey, ta::runScan);
    std::fprintf(stderr, "trs-cli ta: unknown command '%s'\n\n%s", cmd.c_str(), kTaUsage);
    return 2;
}
