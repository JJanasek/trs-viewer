#include "timeline_cli.h"

#include "inline_table.h"

#include "dep.h"
#include "target_registry.h"

#include "boards.h"
#include "elf_image.h"
#include "emulate.h"
#include "json_py.h"
#include "py_compat.h"
#include "timeline_writer.h"

#include <algorithm>
#include <cstdlib>

namespace emu {

const char* const kTimelineFeatures =
    "[\"capture\", \"strict-window\", \"marks\", \"provenance\", \"functions\", \"dep\", \"refill\", "
    "\"iterations\", \"lead-in\", \"stabs\", \"inline\", \"values\"]";

namespace {

// Python's emulator keeps a negative max_record (it is truthy) and stops at
// the first recorded instruction, len(pc) >= -1: the run fails, it is not
// unlimited.
Status negativeMaxRows(long long n)
{
    return Status::error("the recorded window passed " + std::to_string(n)
                         + " instructions; narrow the window (fewer iterations, a gate) or raise the limit "
                           "(--max-rows, 0 = none)");
}

const char* kProg = "python -m scasim.timeline";

enum class Kind { Flag, Value, Int, Choice };

struct Opt {
    std::vector<std::string> strings;    // as registered ("--out", "-o")
    Kind kind;
    std::string id;
};

const std::vector<Opt>& options()
{
    static const std::vector<Opt> o = {
        {{"-h", "--help"}, Kind::Flag, "help"},
        {{"--out", "-o"}, Kind::Value, "out"},
        {{"--list-functions"}, Kind::Flag, "list-functions"},
        {{"--features"}, Kind::Flag, "features"},
        {{"--arg"}, Kind::Value, "arg"},
        {{"--buf"}, Kind::Value, "buf"},
        {{"--target"}, Kind::Choice, "target"},
        {{"--window"}, Kind::Choice, "window"},
        {{"--set"}, Kind::Value, "set"},
        {{"--legacy-window"}, Kind::Flag, "legacy-window"},
        {{"--refill"}, Kind::Flag, "refill"},
        {{"--max-rows"}, Kind::Int, "max-rows"},
        {{"--mark"}, Kind::Value, "mark"},
        {{"--capture"}, Kind::Value, "capture"},
        {{"--trace"}, Kind::Int, "trace"},
        {{"--host-dir"}, Kind::Value, "host-dir"},
        {{"--no-key"}, Kind::Flag, "no-key"},
        {{"--max-replay"}, Kind::Int, "max-replay"},
        {{"--dep-bits"}, Kind::Value, "dep-bits"},
        {{"--inline"}, Kind::Flag, "inline"},
        {{"--values"}, Kind::Flag, "values"},
        {{"--cycles-only"}, Kind::Flag, "cycles-only"},     // native only
    };
    return o;
}

// argparse's _negative_number_matcher: '^-\d+$|^-\d*\.\d+$'
bool negativeNumber(const std::string& s)
{
    if (s.size() < 2 || s[0] != '-')
        return false;
    const std::string r = s.substr(1);
    const size_t dot = r.find('.');
    auto digits = [](const std::string& t) {
        return std::all_of(t.begin(), t.end(), [](char c) { return c >= '0' && c <= '9'; });
    };
    if (dot == std::string::npos)
        return !r.empty() && digits(r);
    return digits(r.substr(0, dot)) && dot + 1 < r.size() && digits(r.substr(dot + 1));
}

bool looksLikeOption(const std::string& s)
{
    return s.size() > 1 && s[0] == '-' && !negativeNumber(s);
}

std::string argName(const Opt& o)
{
    std::string n;
    for (size_t i = 0; i < o.strings.size(); ++i)
        n += (i ? "/" : "") + o.strings[i];
    return n;
}

std::string choices(const std::vector<std::string>& v)
{
    std::string o;
    for (size_t i = 0; i < v.size(); ++i)
        o += (i ? ", " : "") + py::repr(v[i]);
    return o;
}

std::vector<std::string> sortedTargets()
{
    std::vector<std::string> t = boardCliNames();
    std::sort(t.begin(), t.end());
    return t;
}

Status fail(std::string msg, std::string type) { return Status::error(std::move(msg), std::move(type)); }

} // namespace

int parseTimelineArgs(const std::vector<std::string>& argv, TimelineRequest& req, std::string& err)
{
    req = TimelineRequest();
    req.argv = argv;
    std::vector<std::string> pos, unknown;
    const std::vector<std::string> windows = {"auto", "trigger", "call", "gate"};
    const std::vector<std::string> targets = sortedTargets();
    bool onlyPos = false;
    for (size_t i = 0; i < argv.size(); ++i) {
        const std::string& t = argv[i];
        if (onlyPos || !looksLikeOption(t)) {
            pos.push_back(t);
            continue;
        }
        if (t == "--") {
            onlyPos = true;
            continue;
        }
        const Opt* opt = nullptr;
        std::optional<std::string> explicitVal;
        std::string name = t;
        if (t.rfind("--", 0) == 0) {
            const size_t eq = t.find('=');
            if (eq != std::string::npos) {
                name = t.substr(0, eq);
                explicitVal = t.substr(eq + 1);
            }
            for (const Opt& o : options())
                for (const auto& s : o.strings)
                    if (s == name)
                        opt = &o;
            if (!opt) {
                std::vector<std::string> matches;
                const Opt* m = nullptr;
                for (const Opt& o : options())
                    for (const auto& s : o.strings)
                        if (s.rfind("--", 0) == 0 && s.rfind(name, 0) == 0) {
                            matches.push_back(s);
                            m = &o;
                        }
                if (matches.size() > 1) {
                    std::string ms;
                    for (size_t k = 0; k < matches.size(); ++k)
                        ms += (k ? ", " : "") + matches[k];
                    err = "ambiguous option: " + t + " could match " + ms;
                    return 2;
                }
                opt = m;
            }
        } else {
            // a short option: exact, or -oVALUE
            for (const Opt& o : options())
                for (const auto& s : o.strings)
                    if (s.size() == 2 && s[1] != '-' && t.rfind(s, 0) == 0) {
                        opt = &o;
                        if (t.size() > 2)
                            explicitVal = t.substr(2);
                    }
        }
        if (!opt) {
            unknown.push_back(t);
            continue;
        }
        const std::string an = argName(*opt);
        std::string v;
        if (opt->kind == Kind::Flag) {
            if (explicitVal) {
                err = "argument " + an + ": ignored explicit argument " + py::repr(*explicitVal);
                return 2;
            }
        } else if (explicitVal) {
            v = *explicitVal;
        } else if (i + 1 < argv.size() && !looksLikeOption(argv[i + 1])) {
            v = argv[++i];
        } else {
            err = "argument " + an + ": expected one argument";
            return 2;
        }
        const std::string& id = opt->id;
        if (opt->kind == Kind::Int) {
            const auto n = py::intBase10(v);
            if (!n) {
                err = "argument " + an + ": invalid int value: " + py::repr(v);
                return 2;
            }
            const int64_t x = static_cast<int64_t>(*n);
            if (id == "max-rows")
                req.maxRows = x;
            else if (id == "trace")
                req.trace = x;
            else
                req.maxReplay = x;
            continue;
        }
        if (opt->kind == Kind::Choice) {
            const auto& ch = id == "target" ? targets : windows;
            if (std::find(ch.begin(), ch.end(), v) == ch.end()) {
                err = "argument " + an + ": invalid choice: " + py::repr(v) + " (choose from " + choices(ch) + ")";
                return 2;
            }
            if (id == "target")
                req.target = v;
            else
                req.window = v;
            continue;
        }
        if (id == "help") req.help = true;
        else if (id == "out") req.out = v;
        else if (id == "list-functions") req.listFunctions = true;
        else if (id == "features") req.features = true;
        else if (id == "arg") req.arg.push_back(v);
        else if (id == "buf") req.buf.push_back(v);
        else if (id == "set") req.set.push_back(v);
        else if (id == "legacy-window") req.legacyWindow = true;
        else if (id == "refill") req.refill = true;
        else if (id == "mark") req.mark.push_back(v);
        else if (id == "capture") req.capture = v;
        else if (id == "host-dir") req.hostDir = v;
        else if (id == "no-key") req.noKey = true;
        else if (id == "dep-bits") req.depBits = v;
        else if (id == "inline") req.inlineCol = true;
        else if (id == "values") req.values = true;
        else if (id == "cycles-only") req.cyclesOnly = true;
    }
    for (size_t k = 2; k < pos.size(); ++k)
        unknown.push_back(pos[k]);
    if (!pos.empty())
        req.elf = pos[0];
    if (pos.size() > 1)
        req.entry = pos[1];
    if (!unknown.empty() && !req.help) {
        std::string u;
        for (size_t k = 0; k < unknown.size(); ++k)
            u += (k ? " " : "") + unknown[k];
        err = "unrecognized arguments: " + u;
        return 2;
    }
    return 0;
}

namespace {

CaptureRequest captureRequest(const TimelineRequest& a)
{
    CaptureRequest c;
    c.capture = *a.capture;
    c.trace = a.trace;
    c.hostDir = a.hostDir;
    c.elf = a.elf ? *a.elf : std::string();
    c.noKey = a.noKey;
    c.maxReplay = a.maxReplay;
    return c;
}

} // namespace

bool supportsNatively(const TimelineRequest& req, std::string& whyNot)
{
    if (req.capture && !req.capture->empty()) {
        const FirmwareTarget* t = captureTarget();
        if (!t) {
            whyNot = "capture replay (--capture): no native target replays captures";
            return false;
        }
        std::string w;
        if (!t->captureNativeOk(captureRequest(req), w)) {
            whyNot = "capture replay (--capture): " + w;
            return false;
        }
    }
    return true;
}

namespace {

// _argv_without_out
json::Value argvWithoutOut(const std::vector<std::string>& in)
{
    json::Value argv = json::Value::array();
    bool skip = false;
    for (const std::string& x : in) {
        if (skip)
            skip = false;
        else if (x == "--out" || x == "-o")
            skip = true;
        else if (x.rfind("--out=", 0) != 0)
            argv.push(x);
    }
    return argv;
}

// The --capture half of _main and _capture_run / _dep_runs.
int runCapture(const TimelineRequest& a, const RunContext& ctx, std::string& summary, Status& st, FILE* stdoutFile,
               std::vector<std::string>* warnings)
{
    auto usage = [&](const std::string& m) {
        st = Status::error(m, "usage");
        return 2;
    };
    auto error = [&](Status s) {
        st = std::move(s);
        return 1;
    };
    if (a.entry && a.entry->rfind("0x", 0) == 0)
        return usage("--capture runs a named scalar multiplication entry");
    std::vector<SetWrite> sets;
    if (Status s = parseSets(a.set, sets); !s)
        return error(s);
    if (!a.arg.empty() || !a.buf.empty())
        return usage("--capture sets the arguments itself: drop --arg/--buf");
    const FirmwareTarget* target = captureTarget();
    if (!target)
        return error(Status::error("no native target replays captures", "NotImplementedError"));
    const CaptureRequest creq = captureRequest(a);
    std::unique_ptr<CaptureReplay> plan;
    if (Status s = target->planCapture(creq, plan); !s)
        return error(s);
    const std::string entry = a.entry && !a.entry->empty() ? *a.entry : plan->entry();
    if (entry != plan->entry())
        return usage("this capture ran " + plan->entry() + " (point_mode), not " + entry);
    const bool whole = plan->wholeCall();
    if (a.window != "auto" && a.window != (whole ? "call" : "gate"))
        return usage("--capture records the trigger window itself (region " + plan->region() + "); drop --window "
                     + a.window);

    ElfImage img;
    std::string err;
    if (!ElfImage::load(*a.elf, img, err))
        return error(fail(err, err.rfind("[Errno 2]", 0) == 0 ? "FileNotFoundError" : "ValueError"));
    EmulateOptions opt;
    if (Status s = plan->args(img, opt.args); !s)
        return error(s);
    const std::string depLabel = plan->depLabel();
    const bool dep = a.depBits && !a.depBits->empty();
    if (dep && depLabel.empty())
        return usage("--dep-bits flips a ladder bit: this capture records region " + plan->region()
                     + ", not ladder or ladder64");
    std::vector<int64_t> bits;
    if (dep && !parseDepBits(*a.depBits, plan->first(), plan->last(), bits, err))
        return usage(err);

    Board tc;
    if (!resolveBoard(img, a.target ? boardByCliName(*a.target) : nullptr, !a.legacyWindow,
                      a.refill ? std::optional<bool>(true) : std::nullopt, tc, err))
        return error(fail(err, "ValueError"));
    opt.window = whole ? "call" : "trigger";
    opt.gate = !whole;
    opt.maxRecord = a.maxRows > 0 ? static_cast<uint64_t>(a.maxRows) : 0;
    if (a.maxRows < 0)
        return error(negativeMaxRows(a.maxRows));
    const CaptureReplay& pl = *plan;
    opt.setup = [&](Emulator& e) {
        if (Status s = pl.apply(e, ctx, true); !s)
            return s;
        return sets.empty() ? Status::ok() : applySets(e, sets);
    };
    EmulateResult run;
    if (Status s = emulate(img, tc, EmuEntry{entry, std::nullopt}, opt, ctx, run); !s)
        return error(s);

    json::Value replay;
    std::vector<std::string> bad;
    if (Status s = plan->replayMeta(*run.emu, replay, bad); !s)
        return error(s);
    std::vector<std::string> marks = a.mark;
    if (marks.empty() && !plan->iterationFunction().empty())
        marks.push_back(plan->iterationFunction());
    json::Value extra = json::Value::object();
    extra.set("replay", replay);
    extra.set("gated", !whole);
    if (whole) {
        if (const auto lead = plan->leadIn(img, run.target)) {
            json::Value l = json::Value::object();
            l.set("cycles", static_cast<long long>(*lead));
            l.set("caller", "cmd_go");
            extra.set("lead_in", l);
        }
    }
    std::vector<std::string> depCol;
    if (dep) {
        const std::vector<uint8_t> known = plan->depKnown(*run.emu);
        std::vector<std::string> notes;
        std::vector<std::pair<int64_t, std::pair<int64_t, int64_t>>> ranges;
        if (Status s = iterationRows(run.trace, img, plan->iterationFunction(), plan->first(), plan->last(), ranges,
                                     notes);
            !s)
            return error(s);
        if (ranges.empty())
            notes.push_back("dep: the ladder iterations could not be numbered, so only control-flow changes are marked");
        depCol.assign(run.trace.size(), std::string());
        json::Value patched = json::Value::array();
        json::Value rows = json::Value::object();
        // the base run's emulator is not needed any more
        run.emu.reset();
        for (size_t k = 0; k < bits.size(); ++k) {
            const int64_t b = bits[k];
            if (ctx.status)
                ctx.status("dep: bit " + std::to_string(b) + " (" + std::to_string(k + 1) + " of "
                           + std::to_string(bits.size()) + "), a full replay");
            auto count = std::make_shared<int>(0);
            bool installed = false;
            EmulateOptions fo = opt;
            fo.setup = [&](Emulator& e) {
                if (Status s = pl.apply(e, ctx, false); !s)
                    return s;
                if (!sets.empty())
                    if (Status s = applySets(e, sets); !s)
                        return s;
                Status s = pl.installBitFlip(e, static_cast<int>(b), known, count);
                installed = static_cast<bool>(s);
                return s;
            };
            EmulateResult flip;
            Status fs = emulate(img, tc, EmuEntry{entry, std::nullopt}, fo, ctx, flip);
            if (!fs) {
                if (fs.code == Status::Error && fs.pyType == "RuntimeError") {
                    notes.push_back("dep: the replay with bit " + std::to_string(b) + " flipped failed ("
                                    + fs.message + ")");
                    patched.push(0);
                    continue;
                }
                return error(fs);
            }
            const int n = installed ? *count : 0;
            patched.push(n);
            if (n == 0) {
                notes.push_back("dep: flipping bit " + std::to_string(b) + " patched no copy of " + depLabel
                                + ", so its dep marks mean nothing");
                continue;
            }
            std::pair<int64_t, int64_t> r = {0, 0};
            bool inRanges = false;
            for (const auto& kv : ranges)
                if (kv.first == b) {
                    r = kv.second;
                    inRanges = true;
                }
            mergeDep(depCol, depRows(run.trace, flip.trace, r.first, r.second), b);
            const auto split = depSplit(run.trace, flip.trace);
            if (inRanges) {
                const int64_t hi = split ? std::min<int64_t>(r.second, static_cast<int64_t>(*split)) : r.second;
                if (r.first < hi) {
                    json::Value v = json::Value::array();
                    v.push(static_cast<long long>(r.first));
                    v.push(static_cast<long long>(hi));
                    rows.set(std::to_string(b), v);
                }
            }
        }
        json::Value d = json::Value::object();
        json::Value bv = json::Value::array();
        for (int64_t b : bits)
            bv.push(static_cast<long long>(b));
        d.set("bits", bv);
        d.set("method", depLabel + " flip");
        d.set("patched", patched);
        d.set("rows", rows);
        extra.set("dep", d);
        extra.set("dep_bits", *a.depBits);
        if (!notes.empty())
            extra.set("notes", json::Value::strings(notes));
    }
    extra.set("args", json::Value::array());
    extra.set("set", json::Value::strings(a.set));
    if (a.values && !a.out)
        return usage("--values writes a file beside the timeline: give --out");
    extra.set("argv", argvWithoutOut(a.argv));

    WriteRequest w;
    w.out = a.out ? *a.out : std::string();
    w.elfPath = *a.elf;
    w.entry = entry;
    w.extra = std::move(extra);
    w.marks = marks;
    if (dep)
        w.dep = &depCol;
    InlineTable inl;
    if (a.inlineCol) {
        inl = inlineTable(img);
        w.inlineOf = [&inl](uint32_t pc) { return inl.at(pc); };
    }
    w.values = a.values;
    w.stdoutFile = stdoutFile;
    if (Status s = writeTimeline(run, img, w, ctx); !s)
        return error(s);
    summary = run.summary();
    if (!bad.empty()) {
        std::string t;
        for (size_t k = 0; k < bad.size(); ++k)
            t += (k ? ", " : "") + bad[k];
        const std::string line = "WARNING: replay does not match the capture: " + t + " differ";
        if (warnings)
            warnings->push_back(line);
        else if (ctx.status)
            ctx.status(line);
    }
    return 0;
}

} // namespace

int runTimeline(const TimelineRequest& a, const RunContext& ctx, std::string& summary, Status& st,
                FILE* stdoutFile, std::vector<std::string>* warnings)
{
    st = Status::ok();
    auto usage = [&](const std::string& m) {
        st = Status::error(m, "usage");
        return 2;
    };
    auto error = [&](Status s) {
        st = std::move(s);
        return 1;
    };
    if (!a.elf || a.elf->empty())
        return usage("the firmware ELF is needed");
    if (a.capture && !a.capture->empty())
        return runCapture(a, ctx, summary, st, stdoutFile, warnings);
    if (!a.entry || a.entry->empty())
        return usage("an entry function is needed (or --capture, --list-functions)");
    if (a.trace || (a.hostDir && !a.hostDir->empty()) || a.noKey || (a.depBits && !a.depBits->empty()))
        return usage("--trace, --host-dir, --no-key and --dep-bits go with --capture");

    // parse_run_arguments
    EmulateOptions opt;
    json::Value metaArgs = json::Value::array();
    for (const std::string& s : a.arg) {
        const auto v = py::intBase0(s);
        if (!v)
            return error(fail(py::intBase0Error(s), "ValueError"));
        opt.args.push_back(EmuArg::integer(*v));
        metaArgs.push(*v);
    }
    for (const std::string& b : a.buf) {
        std::vector<uint8_t> bytes;
        if (py::isDigit(b) && b.size() < 6) {
            bytes.assign(static_cast<size_t>(*py::intBase10(b)), 0);
        } else {
            const auto h = py::bytesFromHex(b);
            if (!h)
                return error(fail("non-hexadecimal number found in fromhex() arg", "ValueError"));
            bytes = *h;
        }
        static const char* hx = "0123456789abcdef";
        std::string t;
        for (uint8_t c : bytes) {
            t += hx[c >> 4];
            t += hx[c & 15];
        }
        metaArgs.push(t);
        opt.args.push_back(EmuArg::buffer(std::move(bytes)));
    }
    EmuEntry entry;
    std::string entryText = *a.entry;
    if (a.entry->rfind("0x", 0) == 0) {
        const auto v = py::intBase0(*a.entry);
        if (!v)
            return error(fail(py::intBase0Error(*a.entry), "ValueError"));
        entry.address = static_cast<uint32_t>(*v);
        // f"0x{entry:08x}"
        std::string h;
        unsigned __int128 x = static_cast<unsigned __int128>(*v);
        do {
            h.insert(h.begin(), "0123456789abcdef"[static_cast<int>(x & 15)]);
            x >>= 4;
        } while (x);
        while (h.size() < 8)
            h.insert(h.begin(), '0');
        entryText = "0x" + h;
    } else {
        entry.name = *a.entry;
    }
    std::vector<SetWrite> sets;
    if (Status s = parseSets(a.set, sets); !s)
        return error(s);

    ElfImage img;
    std::string err;
    if (!ElfImage::load(*a.elf, img, err))
        return error(fail(err, err.rfind("[Errno 2]", 0) == 0 ? "FileNotFoundError" : "ValueError"));
    Board tc;
    if (!resolveBoard(img, a.target ? boardByCliName(*a.target) : nullptr, !a.legacyWindow,
                      a.refill ? std::optional<bool>(true) : std::nullopt, tc, err))
        return error(fail(err, "ValueError"));

    const bool gate = a.window == "gate";
    opt.gate = gate;
    opt.window = gate ? "trigger" : a.window;
    opt.maxRecord = a.maxRows > 0 ? static_cast<uint64_t>(a.maxRows) : 0;
    if (a.maxRows < 0)
        return error(negativeMaxRows(a.maxRows));
    if (!sets.empty())
        opt.setup = [&](Emulator& e) { return applySets(e, sets); };

    EmulateResult run;
    if (Status s = emulate(img, tc, entry, opt, ctx, run); !s)
        return error(s);
    if (a.values && !a.out)
        return usage("--values writes a file beside the timeline: give --out");

    if (a.cyclesOnly) {
        FILE* f = a.out ? std::fopen(a.out->c_str(), "wb") : stdoutFile;
        if (!f)
            return error(fail("[Errno 2] No such file or directory: " + py::repr(*a.out), "FileNotFoundError"));
        std::fputs("index,cycle,cycles,pc,mnemonic\n", f);
        int64_t cycle = 0;
        const Trace& tr = run.trace;
        for (size_t i = 0; i < tr.size(); ++i) {
            const TraceRow& r = tr.rows[i];
            std::fprintf(f, "%zu,%lld,%d,0x%08x,%s\n", i, static_cast<long long>(cycle), r.cycles, r.pc & ~1u,
                         tr.mnemonic(i).c_str());
            cycle += r.cycles;
        }
        if (a.out)
            std::fclose(f);
        summary = run.summary();
        return 0;
    }

    WriteRequest w;
    w.out = a.out ? *a.out : std::string();
    w.elfPath = *a.elf;
    w.entry = entryText;
    w.extra.set("args", std::move(metaArgs));
    w.extra.set("set", json::Value::strings(a.set));
    w.extra.set("gated", gate);
    // _argv_without_out
    json::Value argv = json::Value::array();
    bool skip = false;
    for (const std::string& x : a.argv) {
        if (skip)
            skip = false;
        else if (x == "--out" || x == "-o")
            skip = true;
        else if (x.rfind("--out=", 0) != 0)
            argv.push(x);
    }
    w.extra.set("argv", std::move(argv));
    w.marks = a.mark;
    InlineTable inl;
    if (a.inlineCol) {
        inl = inlineTable(img);
        w.inlineOf = [&inl](uint32_t pc) { return inl.at(pc); };
    }
    w.values = a.values;
    w.stdoutFile = stdoutFile;
    if (Status s = writeTimeline(run, img, w, ctx); !s)
        return error(s);
    summary = run.summary();
    return 0;
}

int timelineMain(const std::vector<std::string>& argv, const RunContext& ctx, FILE* out, FILE* errf)
{
    auto usageError = [&](const std::string& m) {
        std::fprintf(errf, "usage: %s [-h] [--out CSV] [--list-functions] [--features] ... [elf] [entry]\n"
                           "%s: error: %s\n", kProg, kProg, m.c_str());
        return 2;
    };
    auto fail = [&](const Status& st) {
        if (st.code == Status::Cancelled)
            std::fprintf(errf, "cancelled\n");
        else if (st.pyType == "SystemExit")
            std::fprintf(errf, "%s\n", st.message.c_str());
        else
            std::fprintf(errf, "%s: %s\n", st.pyType.c_str(), st.message.c_str());
        return 1;
    };
    TimelineRequest req;
    std::string err;
    if (parseTimelineArgs(argv, req, err) != 0)
        return usageError(err);
    if (req.help) {
        std::fprintf(out, "usage: %s [-h] [--out CSV] [--list-functions] [--features] ... [elf] [entry]\n\n"
                          "Emulate one function of a firmware ELF and write what ran when, one row per "
                          "instruction (native port of sca-sim-trace's timeline).\n", kProg);
        return 0;
    }
    if (req.features) {
        std::fprintf(out, "%s\n", kTimelineFeatures);
        return 0;
    }
    if (!req.elf || req.elf->empty())
        return usageError("the firmware ELF is needed");
    if (req.listFunctions) {
        ElfImage img;
        if (!ElfImage::load(*req.elf, img, err))
            return fail(Status::error(err, err.rfind("[Errno 2]", 0) == 0 ? "FileNotFoundError" : "ELFError"));
        const std::string j = listFunctionsJson(img);
        std::fprintf(out, "%s\n", j.c_str());
        return 0;
    }
    std::string summary;
    Status st;
    std::vector<std::string> warnings;
    const int rc = runTimeline(req, ctx, summary, st, out, &warnings);
    if (rc == 2)
        return usageError(st.message);
    if (rc != 0)
        return fail(st);
    if (req.out)
        std::fprintf(errf, "%s\n", summary.c_str());
    for (const std::string& w : warnings)
        std::fprintf(errf, "%s\n", w.c_str());
    return 0;
}

} // namespace emu
