#include "timeline_writer.h"

#include "capstone_rt.h"
#include "line_table.h"
#include "npy.h"
#include "npz.h"
#include "py_compat.h"
#include "reg_names.h"

#include <QCryptographicHash>
#include <QFile>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <map>
#include <set>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace emu {
namespace {

constexpr int kNativeVersion = 1;
constexpr uint16_t kNoValue = 0xFFFF;

std::string dirOf(const std::string& p)
{
    const size_t k = p.rfind('/');
    if (k == std::string::npos)
        return ".";
    return k == 0 ? "/" : p.substr(0, k);
}

std::string baseName(const std::string& p)
{
    const size_t k = p.rfind('/');
    return k == std::string::npos ? p : p.substr(k + 1);
}

std::string hex(const QByteArray& b) { return b.toHex().toStdString(); }

std::string sha256Hex(const std::string& s)
{
    return hex(QCryptographicHash::hash(QByteArray(s.data(), static_cast<int>(s.size())),
                                        QCryptographicHash::Sha256));
}

bool sha256File(const std::string& path, std::string& out)
{
    QFile f(QString::fromStdString(path));
    if (!f.open(QIODevice::ReadOnly))
        return false;
    QCryptographicHash h(QCryptographicHash::Sha256);
    if (!h.addData(&f))
        return false;
    out = hex(h.result());
    return true;
}

// csv.writer QUOTE_MINIMAL, lineterminator "\n"
void csvField(std::string& o, const std::string& f)
{
    if (f.find_first_of(",\"\r\n") == std::string::npos) {
        o += f;
        return;
    }
    o += '"';
    for (char c : f) {
        if (c == '"')
            o += '"';
        o += c;
    }
    o += '"';
}

std::string csvQuoted(const std::string& f)
{
    std::string o;
    csvField(o, f);
    return o;
}

void appendInt(std::string& o, int64_t v)
{
    char b[24];
    const auto r = std::to_chars(b, b + sizeof(b), v);
    o.append(b, r.ptr);
}

std::string utcNow()
{
    std::time_t t = std::time(nullptr);
    std::tm tm{};
    gmtime_r(&t, &tm);
    char b[32];
    std::strftime(b, sizeof(b), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return b;
}

mode_t currentUmask()
{
    const mode_t m = ::umask(0);
    ::umask(m);
    return m;
}

// A temporary file beside `target` (mkstemp), renamed over it by commit().
struct TempFile {
    std::string path;
    FILE* f = nullptr;
    bool open(const std::string& target, std::string& err)
    {
        std::string tmpl = dirOf(target) + "/." + baseName(target) + ".XXXXXX";
        std::vector<char> b(tmpl.begin(), tmpl.end());
        b.push_back(0);
        const int fd = ::mkstemp(b.data());
        if (fd < 0) {
            err = "[Errno " + std::to_string(errno) + "] " + std::strerror(errno) + ": " + py::repr(dirOf(target));
            return false;
        }
        path = b.data();
        f = ::fdopen(fd, "w+b");
        return f != nullptr;
    }
    bool commit(const std::string& target, std::string& err)
    {
        const bool ok = std::fflush(f) == 0 && ::fchmod(::fileno(f), 0666 & ~currentUmask()) == 0;
        std::fclose(f);
        f = nullptr;
        if (!ok || ::rename(path.c_str(), target.c_str()) != 0) {
            err = "[Errno " + std::to_string(errno) + "] " + std::strerror(errno) + ": " + py::repr(target);
            ::unlink(path.c_str());
            path.clear();
            return false;
        }
        path.clear();
        return true;
    }
    ~TempFile()
    {
        if (f)
            std::fclose(f);
        if (!path.empty())
            ::unlink(path.c_str());
    }
};

struct Static {
    size_t fn;               // index into the function names
    bool entered;
    std::string pcHex, line;
    std::string ops, file, inl;   // CSV-ready (quoted where csv.writer quotes)
};

template <typename T>
std::vector<uint8_t> npy(const char* dtype, const std::vector<T>& v)
{
    return buildNpy(dtype, {static_cast<int64_t>(v.size())}, v.data(), v.size() * sizeof(T));
}

// values_arrays + write_values; returns the meta "values" block
Status writeValues(const std::string& path, const Trace& tr, const std::string& key, json::Value& block)
{
    const size_t n = tr.size();
    std::set<int> used;
    for (const TraceRow& r : tr.rows) {
        if (r.wb_reg >= 0)
            used.insert(r.wb_reg);
        if (r.wb_reg2 >= 0)
            used.insert(r.wb_reg2);
    }
    for (const TraceRegWrite& w : tr.rw)
        if (w.reg >= 0)
            used.insert(w.reg);
    std::vector<int> ids(used.begin(), used.end());
    std::vector<std::string> names;
    std::unordered_map<int, int16_t> lut;
    for (size_t k = 0; k < ids.size(); ++k) {
        names.push_back(timelineRegName(ids[k]));
        lut[ids[k]] = static_cast<int16_t>(k);
    }
    auto idx = [&](int r) -> int16_t {
        auto it = lut.find(r);
        return it == lut.end() ? int16_t(-1) : it->second;
    };
    auto u32 = [](int64_t v) { return static_cast<uint32_t>(static_cast<uint64_t>(v)); };

    // stable order by row
    std::vector<size_t> bo(tr.beats.size()), ro(tr.rw.size());
    for (size_t i = 0; i < bo.size(); ++i)
        bo[i] = i;
    for (size_t i = 0; i < ro.size(); ++i)
        ro[i] = i;
    std::stable_sort(bo.begin(), bo.end(), [&](size_t a, size_t b) { return tr.beats[a].row < tr.beats[b].row; });
    std::stable_sort(ro.begin(), ro.end(), [&](size_t a, size_t b) { return tr.rw[a].row < tr.rw[b].row; });

    QString qerr;
    NpzStream z(QString::fromStdString(path));
    if (!z.open(qerr))
        return Status::error(qerr.toStdString(), "OSError");
    auto put = [&](const std::string& name, std::vector<uint8_t> bytes) {
        return z.beginEntry(name + ".npy", bytes.size(), qerr) && z.append(bytes.data(), bytes.size(), qerr)
            && z.endEntry(qerr);
    };
    std::vector<std::string> columns;
    auto col16 = [&](const char* name, auto get) {
        std::vector<int16_t> v(n);
        for (size_t i = 0; i < n; ++i)
            v[i] = get(tr.rows[i]);
        columns.push_back(name);
        return put(name, npy("<i2", v));
    };
    auto colU32 = [&](const char* name, auto get) {
        std::vector<uint32_t> v(n);
        for (size_t i = 0; i < n; ++i)
            v[i] = get(tr.rows[i]);
        columns.push_back(name);
        return put(name, npy("<u4", v));
    };
    bool ok = col16("reg", [&](const TraceRow& r) { return idx(r.wb_reg); })
        && colU32("val", [&](const TraceRow& r) { return u32(r.res); })
        && colU32("prev", [&](const TraceRow& r) { return u32(r.wb_prev); })
        && col16("reg2", [&](const TraceRow& r) { return idx(r.wb_reg2); })
        && colU32("val2", [&](const TraceRow& r) { return u32(r.res2); })
        && colU32("prev2", [&](const TraceRow& r) { return u32(r.wb_prev2); });
    if (ok) {
        std::vector<uint8_t> v(n);
        for (size_t i = 0; i < n; ++i)
            v[i] = tr.rows[i].access;
        columns.push_back("access");
        ok = put("access", npy("|u1", v));
    }
    ok = ok && colU32("addr", [&](const TraceRow& r) { return r.addr; })
        && colU32("data", [&](const TraceRow& r) { return u32(r.data); });
    if (ok) {
        std::vector<int64_t> hwStore(n, 0), hwReg(n, 0), hdReg(n, 0);
        std::vector<uint8_t> stored(n, 0), wrote(n, 0);
        for (const TraceBeat& b : tr.beats)
            if (b.access == 2 && b.row < n) {
                stored[b.row] = 1;
                hwStore[b.row] += py::popcount32(u32(b.data));
            }
        for (const TraceRegWrite& w : tr.rw)
            if (w.row < n) {
                wrote[w.row] = 1;
                hwReg[w.row] += py::popcount32(u32(w.val));
                hdReg[w.row] += py::popcount32(u32(w.val) ^ u32(w.prev));
            }
        std::vector<uint16_t> hw(n), hd(n);
        for (size_t i = 0; i < n; ++i) {
            hw[i] = static_cast<uint16_t>(stored[i] ? hwStore[i] : wrote[i] ? hwReg[i] : kNoValue);
            hd[i] = static_cast<uint16_t>(wrote[i] && !stored[i] ? hdReg[i] : kNoValue);
        }
        columns.push_back("hw");
        columns.push_back("hd");
        ok = put("hw", npy("<u2", hw)) && put("hd", npy("<u2", hd));
    }
    if (ok) {
        std::vector<int32_t> row(bo.size());
        std::vector<uint8_t> acc(bo.size());
        std::vector<uint32_t> addr(bo.size()), data(bo.size());
        for (size_t k = 0; k < bo.size(); ++k) {
            const TraceBeat& b = tr.beats[bo[k]];
            row[k] = static_cast<int32_t>(b.row);
            acc[k] = b.access;
            addr[k] = b.addr;
            data[k] = u32(b.data);
        }
        for (const char* c : {"beat_row", "beat_access", "beat_addr", "beat_data"})
            columns.push_back(c);
        ok = put("beat_row", npy("<i4", row)) && put("beat_access", npy("|u1", acc))
            && put("beat_addr", npy("<u4", addr)) && put("beat_data", npy("<u4", data));
    }
    if (ok) {
        std::vector<int32_t> row(ro.size());
        std::vector<int16_t> reg(ro.size());
        std::vector<uint32_t> val(ro.size()), prev(ro.size());
        for (size_t k = 0; k < ro.size(); ++k) {
            const TraceRegWrite& w = tr.rw[ro[k]];
            row[k] = static_cast<int32_t>(w.row);
            reg[k] = idx(w.reg);
            val[k] = u32(w.val);
            prev[k] = u32(w.prev);
        }
        for (const char* c : {"rw_row", "rw_reg", "rw_val", "rw_prev"})
            columns.push_back(c);
        ok = put("rw_row", npy("<i4", row)) && put("rw_reg", npy("<i2", reg))
            && put("rw_val", npy("<u4", val)) && put("rw_prev", npy("<u4", prev));
    }
    if (ok) {
        json::Value meta = json::Value::object();
        meta.set("format", "scasim-timeline-values");
        meta.set("version", 1);
        meta.set("rows", static_cast<long long>(n));
        meta.set("key", key);
        meta.set("reg_names", json::Value::strings(names));
        meta.set("no_value", static_cast<int>(kNoValue));
        const std::string text = json::dumps(meta, json::Style::Default);
        std::vector<uint8_t> v(text.begin(), text.end());
        ok = put("meta", npy("|u1", v));
    }
    if (!ok || !z.commit(qerr))
        return Status::error(qerr.toStdString(), "OSError");
    std::string sha;
    if (!sha256File(path, sha))
        return Status::error("cannot read back " + path, "OSError");
    std::sort(columns.begin(), columns.end());
    block = json::Value::object();
    block.set("file", baseName(path));
    block.set("sha256", sha);
    block.set("rows", static_cast<long long>(n));
    block.set("columns", json::Value::strings(columns));
    block.set("reg_names", json::Value::strings(names));
    return Status::ok();
}

} // namespace

std::string nativeTimelineSha()
{
    if (const char* e = std::getenv("TRS_EMU_TIMELINE_SHA"); e && *e)
        return e;
    return "native-" + std::to_string(kNativeVersion);
}

std::string listFunctionsJson(const ElfImage& img)
{
    struct F {
        std::string name;
        uint32_t address, size;
    };
    std::vector<F> out;
    std::unordered_map<std::string, size_t> seen;
    for (const ElfSymbol& s : img.rawSymbols()) {
        if (s.type() != ElfImage::STT_FUNC || s.name.empty())
            continue;
        if (seen.count(s.name))
            continue;
        seen.emplace(s.name, out.size());
        out.push_back({s.name, s.value & ~1u, s.size});
    }
    std::stable_sort(out.begin(), out.end(), [](const F& a, const F& b) {
        return a.address != b.address ? a.address < b.address : a.name < b.name;
    });
    json::Value v = json::Value::array();
    for (const F& f : out) {
        json::Value o = json::Value::object();
        o.set("name", py::utf8Replace(f.name));
        o.set("address", f.address);
        o.set("size", f.size);
        v.push(std::move(o));
    }
    return json::dumps(v, json::Style::Default);
}

std::string valuesPath(const std::string& csvPath)
{
    const std::string name = baseName(csvPath);
    std::string lower = name;
    for (char& c : lower)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    const std::string stem = lower.size() >= 4 && lower.compare(lower.size() - 4, 4, ".csv") == 0
        ? name.substr(0, name.size() - 4) : name;
    const size_t k = csvPath.rfind('/');
    return (k == std::string::npos ? std::string() : csvPath.substr(0, k + 1)) + stem + ".values.npz";
}

std::string runKey(const json::Value& meta)
{
    static const json::Value kNull;
    auto get = [&](const json::Value& o, const char* k) -> const json::Value& {
        const json::Value* p = o.kind() == json::Value::Obj ? o.find(k) : nullptr;
        return p ? *p : kNull;
    };
    const json::Value& replay = get(meta, "replay");
    json::Value what = json::Value::object();
    for (const char* k : {"elf_sha256", "entry", "target", "window", "gated", "strict_window", "args", "set",
                          "marks_for"})
        what.set(k, get(meta, k));
    what.set("capture", get(replay, "capture"));
    what.set("trace", get(replay, "trace"));
    what.set("code", get(get(meta, "scasim"), "timeline_sha"));
    const json::Value& flags = get(meta, "cycle_flags");
    if (get(flags, "refill_on_pc_write").truthy() || get(flags, "skipped_cost").truthy())
        what.set("cycle_flags", flags);
    if (replay.truthy()) {
        json::Value r = json::Value::object();
        r.set("mode", get(replay, "mode"));
        r.set("plan", get(replay, "plan_sha"));
        what.set("replay", r);
    }
    if (!get(meta, "dep_bits").isNull())
        what.set("dep_bits", get(meta, "dep_bits"));
    if (get(meta, "inline").truthy())
        what.set("inline", true);
    return sha256Hex(json::dumps(what, json::Style::Compact, true));
}

json::Value iterationHeads(const std::vector<uint32_t>& pcs, const std::vector<int64_t>& starts,
                           const std::vector<std::string>& functions, const std::vector<int64_t>& entries,
                           int64_t first, int64_t last)
{
    json::Value out = json::Value::array();
    const int64_t n = (first > last ? first - last : last - first) + 1;
    if (static_cast<int64_t>(entries.size()) != n || entries.empty() || entries[0] < 1)
        return out;
    const size_t e0 = static_cast<size_t>(entries[0]);
    if (e0 >= functions.size())
        return out;
    const std::string& loopFn = functions[e0 - 1];
    if (loopFn.empty() || loopFn == functions[e0])
        return out;
    const int64_t step = first >= last ? -1 : 1;
    std::set<uint32_t> tried;
    for (size_t i = 0; i < e0; ++i) {
        const uint32_t pc = pcs[i];
        if (functions[i] != loopFn || tried.count(pc))
            continue;
        tried.insert(pc);
        std::vector<int64_t> rows;
        for (size_t r = 0; r < pcs.size(); ++r)
            if (pcs[r] == pc)
                rows.push_back(static_cast<int64_t>(r));
        if (static_cast<int64_t>(rows.size()) != n)
            continue;
        bool good = true;
        for (int64_t k = 0; k < n && good; ++k)
            good = rows[k] <= entries[k] && (k == 0 || entries[k - 1] < rows[k]);
        if (!good)
            continue;
        for (int64_t k = 0; k < n; ++k) {
            json::Value h = json::Value::object();
            h.set("bit", static_cast<long long>(first + step * k));
            h.set("row", static_cast<long long>(rows[k]));
            h.set("cycle", static_cast<long long>(starts[rows[k]]));
            out.push(std::move(h));
        }
        return out;
    }
    return out;
}

namespace {

// _trig_iterations
std::optional<std::pair<int64_t, int64_t>> trigIterations(const json::Value& meta)
{
    if (const json::Value* r = meta.find("replay"); r && r->truthy() && r->find("first")) {
        const int64_t f = static_cast<int64_t>(r->find("first")->integer());
        const json::Value* l = r->find("last");
        return std::make_pair(f, l ? static_cast<int64_t>(l->integer()) : f);
    }
    std::map<std::string, int64_t> got;
    if (const json::Value* s = meta.find("set"); s && s->kind() == json::Value::Arr) {
        for (const json::Value& spec : s->items()) {
            const std::string& t = spec.str();
            const size_t eq = t.find('=');
            const std::string name = t.substr(0, eq);
            const std::string rest = eq == std::string::npos ? std::string() : t.substr(eq + 1);
            const auto v = py::intBase0(rest.substr(0, rest.find(':')));
            if (!v)
                continue;
            // name.strip()
            size_t a = 0, b = name.size();
            while (a < b && std::isspace(static_cast<unsigned char>(name[a])))
                ++a;
            while (b > a && std::isspace(static_cast<unsigned char>(name[b - 1])))
                --b;
            got[name.substr(a, b - a)] = static_cast<int64_t>(*v);
        }
    }
    auto f = got.find("g_sca_trig_first");
    if (f == got.end())
        return std::nullopt;
    auto l = got.find("g_sca_trig_last");
    return std::make_pair(f->second, l == got.end() ? f->second : l->second);
}

} // namespace

Status writeTimeline(const EmulateResult& run, const ElfImage& img, const WriteRequest& req,
                     const RunContext& ctx, json::Value* metaOut)
{
    const Trace& tr = run.trace;
    const Board& tc = run.target;
    const size_t n = tr.size();
    if (req.dep && req.dep->size() != n)
        return Status::error("dep has " + std::to_string(req.dep->size()) + " rows, the run " + std::to_string(n),
                             "ValueError");
    const std::string elfPath = py::resolvePath(req.elfPath);
    const int64_t cycles = tr.totalCycles();

    json::Value meta = json::Value::object();
    meta.set("format", "scasim-timeline");
    meta.set("version", 1);
    meta.set("elf", elfPath);
    meta.set("elf_sha256", img.sha256());
    meta.set("entry", req.entry);
    meta.set("target", tc.name);
    meta.set("cycle_model", tc.cycle_model);
    json::Value flags = json::Value::object();
    flags.set("refill_on_pc_write", tc.refill_on_pc_write);
    flags.set("fetch_line_bytes", tc.fetch_line_bytes);
    flags.set("flash_contention", tc.flash_contention);
    flags.set("branch_compare_penalty", tc.branch_compare_penalty);
    flags.set("skipped_cost", tc.skipped_cost);
    meta.set("cycle_flags", flags);
    meta.set("window", run.triggered ? "trigger" : "call");
    meta.set("strict_window", tc.strict_window);
    meta.set("origin", run.triggered ? "first instruction after the store that raises the trigger" : "call entry");
    meta.set("instructions", static_cast<long long>(n));
    meta.set("cycles", static_cast<long long>(cycles));
    meta.set("created_utc", utcNow());
    json::Value scasim = json::Value::object();
    scasim.set("timeline_sha", nativeTimelineSha());
    // The one key Python's meta lacks: which emulator wrote the file, also
    // when the sha is pinned (TRS_EMU_TIMELINE_SHA).
    scasim.set("emulator", "native");
    meta.set("scasim", scasim);
    if (run.triggered) {
        json::Value t = json::Value::object();
        t.set("high_cycle", 0);
        t.set("low_cycle", static_cast<long long>(cycles));
        meta.set("trigger", t);
    }
    for (const auto& m : req.extra.members())
        meta.set(m.first, m.second);
    std::vector<std::string> marks;
    for (const std::string& m : req.marks)
        if (std::find(marks.begin(), marks.end(), m) == marks.end())
            marks.push_back(m);
    if (!marks.empty())
        meta.set("marks_for", json::Value::strings(marks));
    if (req.inlineOf)
        meta.set("inline", true);

    // the rows, into a temporary file (the meta goes before them)
    // As write_timeline: "/dev/stdout" and other existing files that are not
    // regular (a FIFO, a device) are opened and written in place; any other
    // path gets a temporary file beside its resolved target (a symlink is
    // written through, not replaced), renamed over it at the end.
    const bool toStdout = req.out.empty();
    const bool devStdout = req.out == "/dev/stdout";
    struct stat outStat;
    const bool inPlace = !toStdout
        && (devStdout || (::stat(req.out.c_str(), &outStat) == 0 && !S_ISREG(outStat.st_mode)));
    const std::string target = toStdout || inPlace ? req.out : py::resolvePath(req.out);
    const std::string tmpDir = toStdout || devStdout ? std::string() : dirOf(py::resolvePath(req.out));
    FILE* body = nullptr;
    std::string bodyPath;
    if (toStdout || devStdout) {
        body = std::tmpfile();
    } else {
        std::string tmpl = tmpDir + "/.trs-emu-rows.XXXXXX";
        std::vector<char> b(tmpl.begin(), tmpl.end());
        b.push_back(0);
        const int fd = ::mkstemp(b.data());
        if (fd >= 0) {
            ::unlink(b.data());
            body = ::fdopen(fd, "w+b");
        }
    }
    if (!body)
        return Status::error("[Errno " + std::to_string(errno) + "] " + std::strerror(errno) + ": "
                                 + py::repr(tmpDir),
                             errno == ENOENT ? "FileNotFoundError" : "OSError");
    struct Closer {
        FILE* f;
        ~Closer() { std::fclose(f); }
    } closer{body};

    CsHandle cs;
    std::string err;
    if (!cs.open(static_cast<cs_mode>(CS_MODE_THUMB | CS_MODE_MCLASS), false, &err))
        return Status::error(err);
    const LineTable lines = lineTable(img, elfPath);
    const auto& funcs = img.sizedFunctions();
    std::vector<uint32_t> fstarts;
    for (const auto& f : funcs)
        fstarts.push_back(f.start);

    std::vector<std::string> fnNames, fnCsv;
    std::unordered_map<std::string, size_t> fnIndex;
    auto fnId = [&](const std::string& name) {
        auto it = fnIndex.find(name);
        if (it != fnIndex.end())
            return it->second;
        fnNames.push_back(name);
        fnCsv.push_back(csvQuoted(name));
        fnIndex.emplace(name, fnNames.size() - 1);
        return fnNames.size() - 1;
    };
    std::unordered_map<uint32_t, Static> statics;
    auto lookup = [&](uint32_t pc) -> const Static& {
        auto it = statics.find(pc);
        if (it != statics.end())
            return it->second;
        Static s;
        const size_t j = py::bisectRight(fstarts, pc);
        if (j > 0 && pc < funcs[j - 1].end) {
            s.fn = fnId(funcs[j - 1].name);
            s.entered = pc == funcs[j - 1].start;
        } else {
            s.fn = fnId(img.symbolAt(pc).value_or(""));
            s.entered = false;
        }
        char b[16];
        std::snprintf(b, sizeof(b), "0x%08x", pc);
        s.pcHex = b;
        if (const Segment* seg = img.segmentAt(pc)) {
            const size_t off = pc - seg->addr;
            const size_t len = std::min<size_t>(4, seg->data.size() - off);
            cs_insn* insn = nullptr;
            const size_t got = cs.api()->disasm(cs.handle(), seg->data.data() + off, len, pc, 1, &insn);
            if (got) {
                s.ops = csvQuoted(insn[0].op_str);
                cs.api()->free(insn, got);
            }
        }
        if (!lines.empty())
            if (const auto* l = lines.at(pc); l && !l->first.empty()) {
                s.file = csvQuoted(l->first);
                s.line = std::to_string(l->second);
            }
        if (req.inlineOf)
            s.inl = csvQuoted(req.inlineOf(pc));
        return statics.emplace(pc, std::move(s)).first->second;
    };

    std::string line = "index,cycle,cycles,pc,mnemonic,operands,function,call,file,line";
    if (req.inlineOf)
        line += ",inline";
    if (req.dep)
        line += ",dep";
    line += '\n';
    std::fwrite(line.data(), 1, line.size(), body);

    struct PerFn {
        int64_t calls = 0, instructions = 0, cycles = 0;
    };
    std::vector<PerFn> perFn;
    std::vector<size_t> perFnOrder;           // fn ids in first-appearance order
    std::vector<int64_t> calls, current;      // per fn id, -1 = none yet
    const std::set<std::string> marked(marks.begin(), marks.end());
    const auto iters = marks.size() == 1 ? trigIterations(meta) : std::nullopt;
    std::vector<std::string> prefixFns;
    json::Value found = json::Value::array();
    std::vector<int64_t> foundIndex, foundCycle;

    std::vector<std::string> mnemCsv;
    mnemCsv.reserve(tr.mnemonics.size());
    for (const std::string& m : tr.mnemonics)
        mnemCsv.push_back(csvQuoted(m));
    // rows go out in blocks, not one fwrite per row
    std::string rowsBuf;
    rowsBuf.reserve(1 << 17);
    auto flushRows = [&] {
        std::fwrite(rowsBuf.data(), 1, rowsBuf.size(), body);
        rowsBuf.clear();
    };

    int64_t cycle = 0;
    for (size_t i = 0; i < n; ++i) {
        if ((i & 0xFFFF) == 0 && ctx.cancelled())
            return Status::cancelled();
        const TraceRow& r = tr.rows[i];
        const uint32_t pc = r.pc & ~1u;
        const Static& s = lookup(pc);
        if (calls.size() < fnNames.size()) {
            calls.resize(fnNames.size(), -1);
            current.resize(fnNames.size(), -1);
            perFn.resize(fnNames.size());
        }
        if (s.entered || current[s.fn] < 0) {
            current[s.fn] = calls[s.fn] + 1;
            calls[s.fn] = current[s.fn];
        }
        const int64_t call = current[s.fn];
        std::string& o = rowsBuf;
        appendInt(o, static_cast<int64_t>(i));
        o += ',';
        appendInt(o, cycle);
        o += ',';
        appendInt(o, r.cycles);
        o += ',';
        o += s.pcHex;
        o += ',';
        o += mnemCsv[r.mnem];
        o += ',';
        o += s.ops;
        o += ',';
        o += fnCsv[s.fn];
        o += ',';
        appendInt(o, call);
        o += ',';
        o += s.file;
        o += ',';
        o += s.line;
        if (req.inlineOf) {
            o += ',';
            o += s.inl;
        }
        if (req.dep) {
            o += ',';
            csvField(o, (*req.dep)[i]);
        }
        o += '\n';
        if (o.size() >= (1 << 16))
            flushRows();

        PerFn& pf = perFn[s.fn];
        if (pf.instructions == 0)
            perFnOrder.push_back(s.fn);
        pf.calls = std::max(pf.calls, call + 1);
        pf.instructions += 1;
        pf.cycles += r.cycles;
        if (iters && foundIndex.empty())
            prefixFns.push_back(fnNames[s.fn]);
        if (s.entered && marked.count(fnNames[s.fn])) {
            json::Value m = json::Value::object();
            m.set("function", fnNames[s.fn]);
            m.set("call", static_cast<long long>(call));
            m.set("index", static_cast<long long>(i));
            m.set("cycle", static_cast<long long>(cycle));
            found.push(std::move(m));
            foundIndex.push_back(static_cast<int64_t>(i));
            foundCycle.push_back(cycle);
        }
        cycle += r.cycles;
    }
    flushRows();
    if (std::ferror(body))
        return Status::error("writing the rows failed", "OSError");

    // functions: by cycles, heaviest first (stable on first appearance)
    std::vector<size_t> order = perFnOrder;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return perFn[a].cycles > perFn[b].cycles; });
    json::Value functions = json::Value::array();
    for (size_t id : order) {
        json::Value f = json::Value::object();
        f.set("name", fnNames[id]);
        f.set("calls", static_cast<long long>(perFn[id].calls));
        f.set("instructions", static_cast<long long>(perFn[id].instructions));
        f.set("cycles", static_cast<long long>(perFn[id].cycles));
        functions.push(std::move(f));
    }
    meta.set("functions", std::move(functions));
    if (!marks.empty()) {
        std::vector<std::string> missing;
        for (const std::string& m : marks) {
            bool any = false;
            for (const json::Value& f : found.items())
                any = any || f.find("function")->str() == m;
            if (!any)
                missing.push_back(m);
        }
        json::Value& marksV = meta.set("marks", found);
        if (!missing.empty()) {
            std::string t;
            for (size_t k = 0; k < missing.size(); ++k)
                t += (k ? ", " : "") + missing[k];
            meta.setdefault("notes", json::Value::array()).push("no entry of " + t + " in the window");
        }
        const json::Value* replay = meta.find("replay");
        if (replay && replay->truthy() && marks.size() == 1 && !found.items().empty()) {
            const int64_t first = static_cast<int64_t>(replay->find("first")->integer());
            const int64_t last = static_cast<int64_t>(replay->find("last")->integer());
            const int64_t want = (first > last ? first - last : last - first) + 1;
            if (static_cast<int64_t>(marksV.items().size()) == want) {
                // number_iterations
                const int64_t step = first >= last ? -1 : 1;
                for (size_t k = 0; k < marksV.items().size(); ++k)
                    marksV.items()[k].set("iteration", static_cast<long long>(first + step * static_cast<int64_t>(k)));
                if (foundCycle.size() > 1) {
                    std::vector<int64_t> gaps;
                    for (size_t k = 1; k < foundCycle.size(); ++k)
                        gaps.push_back(foundCycle[k] - foundCycle[k - 1]);
                    std::sort(gaps.begin(), gaps.end());
                    meta.set("period_cycles", static_cast<long long>(gaps[gaps.size() / 2]));
                }
            } else {
                meta.setdefault("notes", json::Value::array())
                    .push(std::to_string(found.items().size()) + " calls of " + marks[0] + " for "
                          + std::to_string(want) + " iterations: not numbered");
            }
        }
        if (iters && !foundIndex.empty()) {
            std::vector<uint32_t> pcs(n);
            std::vector<int64_t> starts(n);
            int64_t c = 0;
            for (size_t i = 0; i < n; ++i) {
                pcs[i] = tr.rows[i].pc & ~1u;
                starts[i] = c;
                c += tr.rows[i].cycles;
            }
            json::Value heads = iterationHeads(pcs, starts, prefixFns, foundIndex, iters->first, iters->second);
            if (!heads.items().empty())
                meta.set("iterations", std::move(heads));
        }
    }
    const std::string key = runKey(meta);
    meta.set("key", key);
    if (ctx.cancelled())
        return Status::cancelled();
    if (req.values) {
        if (toStdout)
            return Status::error("--values writes a file beside the timeline: give --out", "SystemExit");
        json::Value block;
        std::string vp = valuesPath(req.out);
        vp = py::resolvePath(vp);
        if (Status st = writeValues(vp, tr, key, block); !st)
            return st;
        meta.set("values", std::move(block));
    }

    // the file: header, meta, rows
    const std::string head = "# scasim-timeline 1\n# " + json::dumps(meta, json::Style::Compact) + "\n";
    auto copyBody = [&](FILE* to) {
        std::fflush(body);
        std::rewind(body);
        std::vector<char> buf(1 << 20);
        size_t k;
        while ((k = std::fread(buf.data(), 1, buf.size(), body)) > 0)
            if (std::fwrite(buf.data(), 1, k, to) != k)
                return false;
        return !std::ferror(body);
    };
    if (toStdout) {
        FILE* so = req.stdoutFile ? req.stdoutFile : stdout;
        std::fwrite(head.data(), 1, head.size(), so);
        if (!copyBody(so))
            return Status::error("writing the timeline failed", "OSError");
        std::fflush(so);
    } else if (inPlace) {
        FILE* f = std::fopen(req.out.c_str(), "wb");
        if (!f)
            return Status::error("[Errno " + std::to_string(errno) + "] " + std::strerror(errno) + ": "
                                     + py::repr(req.out),
                                 errno == ENOENT ? "FileNotFoundError" : "OSError");
        const bool ok = std::fwrite(head.data(), 1, head.size(), f) == head.size() && copyBody(f);
        if (std::fclose(f) != 0 || !ok)
            return Status::error("writing " + req.out + " failed", "OSError");
    } else {
        TempFile out;
        if (!out.open(target, err))
            return Status::error(err, "OSError");
        if (std::fwrite(head.data(), 1, head.size(), out.f) != head.size() || !copyBody(out.f))
            return Status::error("writing " + req.out + " failed", "OSError");
        if (!out.commit(target, err))
            return Status::error(err, "OSError");
    }
    if (metaOut)
        *metaOut = std::move(meta);
    return Status::ok();
}

} // namespace emu
