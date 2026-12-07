// plan_capture (replay.py 293-517): a capture folder's meta.json and
// labels.npz into a ReplayPlan, with the host's key and point draws
// regenerated natively (pcg64 + x25519_host), and plan_identity.
#include "sca25519.h"

#include "pcg64.h"
#include "py_compat.h"
#include "x25519_host.h"

#include <QCryptographicHash>
#include <QFile>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <sys/stat.h>

namespace emu::sca25519 {

// ---- firmware constants ----------------------------------------------------

namespace {
const std::vector<std::pair<const char*, int>> kTrigRegions = {
    {"none", 0}, {"full", 1}, {"init", 2}, {"prep", 3}, {"ladder", 4},
    {"ladder64", 5}, {"final", 6}, {"keyupdate", 7}, {"lambda", 8}};
const std::map<std::string, int> kFieldWidths = {
    {"s_eff", 32}, {"s_prep", 32}, {"itoh", 32}, {"itoh_sh", 32}, {"r", 8}, {"r_prep", 12},
    {"itoh64", 12}, {"itoh64_sh", 12}, {"retval", 4}, {"fid_counter", 4}, {"lambda", 32}, {"x0", 32}};
const std::map<std::string, int> kLabelWidths = {
    {"s_eff", 32}, {"s_prep", 32}, {"itoh", 32}, {"itoh_sh", 32}, {"r_prep", 12},
    {"itoh64", 12}, {"itoh64_sh", 12}, {"lambda", 32}, {"x0", 32}};
} // namespace

const std::vector<std::pair<const char*, int>> kLabelOffsets = {
    {"s_eff", 0}, {"s_prep", 32}, {"itoh", 64}, {"itoh_sh", 96}, {"r", 128}, {"r_prep", 136},
    {"itoh64", 148}, {"itoh64_sh", 160}, {"retval", 172}, {"fid_counter", 176}, {"lambda", 192}, {"x0", 224}};

int trigRegionCode(const std::string& region)
{
    for (const auto& [n, c] : kTrigRegions)
        if (region == n)
            return c;
    return -1;
}

int labelOffset(const std::string& name)
{
    for (const auto& [n, o] : kLabelOffsets)
        if (name == n)
            return o;
    return -1;
}

int fieldWidth(const std::string& name)
{
    auto it = kFieldWidths.find(name);
    return it == kFieldWidths.end() ? 0 : it->second;
}

int labelWidth(const std::string& name)
{
    auto it = kLabelWidths.find(name);
    return it == kLabelWidths.end() ? 32 : it->second;
}

std::string iterationFunction(const std::string& region)
{
    return region == "ladder" || region == "ladder64" ? "curve25519_ladderstep" : "";
}

std::string depLabel(const std::string& region)
{
    if (region == "ladder")
        return "s_prep";
    if (region == "ladder64")
        return "r_prep";
    return "";
}

// ---- labels.npz ------------------------------------------------------------

int64_t LabelArray::rowElems() const
{
    int64_t n = 1;
    for (size_t i = 1; i < a.shape.size(); ++i)
        n *= a.shape[i];
    return n;
}

bool LabelArray::anyNonZero() const
{
    const int64_t n = npyElementCount(a);
    for (int64_t i = 0; i < n; ++i)
        if (a.is_float ? asDouble(i) != 0.0 : asInt(i) != 0)
            return true;
    return false;
}

Bytes LabelArray::rowBytes(int64_t r) const
{
    const size_t w = static_cast<size_t>(rowElems() * a.elem_size);
    const size_t off = static_cast<size_t>(r) * w;
    if (off + w > a.payload.size())
        return {};
    return Bytes(a.payload.begin() + static_cast<long>(off), a.payload.begin() + static_cast<long>(off + w));
}

Status loadLabels(const std::string& path, std::map<std::string, LabelArray>& out, bool& missing)
{
    out.clear();
    struct stat st{};
    missing = ::stat(path.c_str(), &st) != 0;
    if (missing)
        return Status::error("no labels.npz", "SystemExit");
    std::map<std::string, std::vector<uint8_t>> entries;
    QString err;
    if (!loadNpz(QString::fromStdString(path), entries, err))
        return Status::error(err.toStdString(), "BadZipFile");
    for (auto& [name, bytes] : entries) {
        std::string key = name;
        if (key.size() > 4 && key.compare(key.size() - 4, 4, ".npy") == 0)
            key.resize(key.size() - 4);
        LabelArray la;
        QString e;
        la.usable = parseNpyArray(bytes, la.a, e) && !la.a.fortran_order && la.a.elem_size > 0
            && !la.a.shape.empty();
        out.emplace(key, std::move(la));
    }
    return Status::ok();
}

namespace {

// ---- JSON (json.loads) -----------------------------------------------------
// Floats are kept as strings marked with a leading \x01: nothing the plan
// reads may be one (captureNativeOk refuses them).

struct JsonParser {
    const std::string& s;
    size_t i = 0;
    std::string err;

    void ws()
    {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r'))
            ++i;
    }
    bool fail(const std::string& m)
    {
        if (err.empty())
            err = m + " at char " + std::to_string(i);
        return false;
    }
    static void utf8(std::string& o, uint32_t c)
    {
        if (c < 0x80) {
            o += static_cast<char>(c);
        } else if (c < 0x800) {
            o += static_cast<char>(0xC0 | (c >> 6));
            o += static_cast<char>(0x80 | (c & 0x3F));
        } else if (c < 0x10000) {
            o += static_cast<char>(0xE0 | (c >> 12));
            o += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
            o += static_cast<char>(0x80 | (c & 0x3F));
        } else {
            o += static_cast<char>(0xF0 | (c >> 18));
            o += static_cast<char>(0x80 | ((c >> 12) & 0x3F));
            o += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
            o += static_cast<char>(0x80 | (c & 0x3F));
        }
    }
    bool hex4(uint32_t& v)
    {
        if (i + 4 > s.size())
            return fail("bad \\u escape");
        v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s[i++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= c - '0';
            else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
            else return fail("bad \\u escape");
        }
        return true;
    }
    bool str(std::string& o)
    {
        ++i;   // "
        while (i < s.size() && s[i] != '"') {
            char c = s[i++];
            if (c != '\\') {
                o += c;
                continue;
            }
            if (i >= s.size())
                return fail("unterminated string");
            c = s[i++];
            switch (c) {
            case '"': o += '"'; break;
            case '\\': o += '\\'; break;
            case '/': o += '/'; break;
            case 'b': o += '\b'; break;
            case 'f': o += '\f'; break;
            case 'n': o += '\n'; break;
            case 'r': o += '\r'; break;
            case 't': o += '\t'; break;
            case 'u': {
                uint32_t v;
                if (!hex4(v))
                    return false;
                if (v >= 0xD800 && v < 0xDC00 && i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                    const size_t save = i;
                    i += 2;
                    uint32_t lo;
                    if (hex4(lo) && lo >= 0xDC00 && lo < 0xE000)
                        v = 0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00);
                    else
                        i = save;
                }
                utf8(o, v);
                break;
            }
            default: return fail("bad escape");
            }
        }
        if (i >= s.size())
            return fail("unterminated string");
        ++i;
        return true;
    }
    bool value(json::Value& v)
    {
        ws();
        if (i >= s.size())
            return fail("Expecting value");
        const char c = s[i];
        if (c == '{') {
            ++i;
            v = json::Value::object();
            ws();
            if (i < s.size() && s[i] == '}') {
                ++i;
                return true;
            }
            while (true) {
                ws();
                if (i >= s.size() || s[i] != '"')
                    return fail("Expecting property name");
                std::string k;
                if (!str(k))
                    return false;
                ws();
                if (i >= s.size() || s[i] != ':')
                    return fail("Expecting ':'");
                ++i;
                json::Value x;
                if (!value(x))
                    return false;
                v.set(k, std::move(x));
                ws();
                if (i < s.size() && s[i] == ',') {
                    ++i;
                    continue;
                }
                if (i < s.size() && s[i] == '}') {
                    ++i;
                    return true;
                }
                return fail("Expecting ',' delimiter");
            }
        }
        if (c == '[') {
            ++i;
            v = json::Value::array();
            ws();
            if (i < s.size() && s[i] == ']') {
                ++i;
                return true;
            }
            while (true) {
                json::Value x;
                if (!value(x))
                    return false;
                v.push(std::move(x));
                ws();
                if (i < s.size() && s[i] == ',') {
                    ++i;
                    continue;
                }
                if (i < s.size() && s[i] == ']') {
                    ++i;
                    return true;
                }
                return fail("Expecting ',' delimiter");
            }
        }
        if (c == '"') {
            std::string o;
            if (!str(o))
                return false;
            v = json::Value(o);
            return true;
        }
        auto word = [&](const char* w) { return s.compare(i, std::strlen(w), w) == 0; };
        if (word("true")) { i += 4; v = json::Value(true); return true; }
        if (word("false")) { i += 5; v = json::Value(false); return true; }
        if (word("null")) { i += 4; v = json::Value(); return true; }
        if (word("NaN") || word("Infinity") || word("-Infinity")) {
            const size_t a = i;
            i += word("NaN") ? 3 : word("Infinity") ? 8 : 9;
            v = json::Value("\x01" + s.substr(a, i - a));
            return true;
        }
        const size_t a = i;
        if (i < s.size() && s[i] == '-')
            ++i;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i])))
            ++i;
        bool isFloat = false;
        while (i < s.size() && (s[i] == '.' || s[i] == 'e' || s[i] == 'E' || s[i] == '+' || s[i] == '-'
                                || std::isdigit(static_cast<unsigned char>(s[i])))) {
            isFloat = true;
            ++i;
        }
        const std::string t = s.substr(a, i - a);
        if (t.empty() || t == "-")
            return fail("Expecting value");
        if (isFloat) {
            v = json::Value("\x01" + t);
            return true;
        }
        const auto n = py::intBase10(t);
        if (!n)
            return fail("bad number");
        v = json::Value(*n);
        return true;
    }
};

bool isFloat(const json::Value& v) { return v.kind() == json::Value::Str && !v.str().empty() && v.str()[0] == '\x01'; }

const json::Value* mget(const json::Value& meta, const char* k)
{
    return meta.kind() == json::Value::Obj ? meta.find(k) : nullptr;
}

bool isNone(const json::Value* v) { return !v || v->isNull(); }

std::string strOr(const json::Value* v, const std::string& def)
{
    if (!v)
        return def;
    return v->kind() == json::Value::Str ? v->str() : std::string("\x02");   // \x02: not a str
}

// int(v) for an int, a bool or a decimal string
std::optional<int64_t> pyInt(const json::Value& v)
{
    switch (v.kind()) {
    case json::Value::Int: return static_cast<int64_t>(v.integer());
    case json::Value::Bool: return v.boolean() ? 1 : 0;
    case json::Value::Str: {
        if (isFloat(v))
            return std::nullopt;
        const auto n = py::intBase10(v.str());
        return n ? std::optional<int64_t>(static_cast<int64_t>(*n)) : std::nullopt;
    }
    default: return std::nullopt;
    }
}

// ---- paths ------------------------------------------------------------------

std::string expandUser(const std::string& p)
{
    if (!p.empty() && p[0] == '~' && (p.size() == 1 || p[1] == '/')) {
        const char* h = std::getenv("HOME");
        return std::string(h ? h : "") + p.substr(1);
    }
    return p;
}

bool isFile(const std::string& p)
{
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::string parentOf(const std::string& p)   // Path.parent of a normalised path
{
    const size_t k = p.rfind('/');
    if (k == std::string::npos)
        return ".";
    if (k == 0)
        return "/";
    return p.substr(0, k);
}

std::string joinPath(const std::string& a, const std::string& b)
{
    return a == "/" ? "/" + b : a + "/" + b;
}

bool sha256File(const std::string& path, std::string& out)
{
    QFile f(QString::fromStdString(path));
    if (!f.open(QIODevice::ReadOnly))
        return false;
    QCryptographicHash h(QCryptographicHash::Sha256);
    if (!h.addData(&f))
        return false;
    out = h.result().toHex().toStdString();
    return true;
}

// find_host_dir; error = SystemExit text for a bad explicit folder
std::optional<std::string> findHostDir(const std::string& elf, const std::string& cap,
                                       const std::optional<std::string>& explicitDir, Status& err)
{
    std::vector<std::string> cands;
    if (explicitDir && !explicitDir->empty())
        cands.push_back(*explicitDir);
    if (const char* e = std::getenv("SCASIM_HOST_DIR"); e && *e)
        cands.push_back(e);
    if (!cands.empty()) {
        const std::string p = py::pathlibNormalize(expandUser(cands[0]));
        if (!isFile(joinPath(p, "x25519_host.py"))) {
            err = Status::error(p + ": no x25519_host.py there", "SystemExit");
            return std::nullopt;
        }
        return p;
    }
    for (const std::string& start : {elf, cap}) {
        if (start.empty())
            continue;
        std::string d = py::resolvePath(start);
        while (true) {
            for (const std::string& sub : {d, joinPath(d, "pico_capture")})
                if (isFile(joinPath(sub, "x25519_host.py")))
                    return sub;
            if (d == "/")
                break;
            d = parentOf(d);
        }
    }
    return std::nullopt;
}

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

std::string duration(double s)
{
    char b[64];
    if (s < 120)
        std::snprintf(b, sizeof(b), "%.0f s", s);
    else
        std::snprintf(b, sizeof(b), "%.0f min", s / 60);
    return b;
}

std::string rowsText(const std::vector<int64_t>& rows, size_t limit = 12)
{
    std::string head;
    for (size_t k = 0; k < rows.size() && k < limit; ++k)
        head += (k ? ", " : "") + std::to_string(rows[k]);
    if (rows.size() <= limit)
        return head;
    return head + ", ... (" + std::to_string(rows.size()) + " in all)";
}

std::string sortedNonzeroRegions()
{
    std::vector<std::string> v;
    for (const auto& [n, c] : kTrigRegions)
        if (c)
            v.push_back(n);
    std::sort(v.begin(), v.end());
    std::string o = "[";
    for (size_t k = 0; k < v.size(); ++k)
        o += (k ? ", " : "") + py::repr(v[k]);
    return o + "]";
}

std::string reprValue(const json::Value* v)
{
    if (!v || v->isNull())
        return "None";
    if (v->kind() == json::Value::Str)
        return isFloat(*v) ? v->str().substr(1) : py::repr(v->str());
    if (v->kind() == json::Value::Bool)
        return v->boolean() ? "True" : "False";
    if (v->kind() == json::Value::Int)
        return py::toString(v->integer());
    return json::dumps(*v, json::Style::Default);
}

// what plan_capture reads from the folder
struct Folder {
    std::string cap;                       // str(cap)
    json::Value meta;
    std::map<std::string, LabelArray> lab;
};

Status readFolder(const CaptureRequest& req, Folder& f)
{
    std::string cap = py::pathlibNormalize(expandUser(req.capture));
    if (isFile(cap))
        cap = parentOf(cap);
    f.cap = cap;
    std::ifstream in(joinPath(cap, "meta.json"), std::ios::binary);
    if (!in)
        return Status::error(cap + ": no meta.json, not a capture folder", "SystemExit");
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();
    JsonParser p{text, 0, {}};
    if (!p.value(f.meta))
        return Status::error(p.err, "json.decoder.JSONDecodeError");
    bool missing = false;
    Status st = loadLabels(joinPath(cap, "labels.npz"), f.lab, missing);
    if (missing)
        return Status::error(cap + ": no labels.npz", "SystemExit");
    return st;
}

bool has(const Folder& f, const std::string& k) { return f.lab.count(k) != 0; }

// Python's `a in (x, y)` on a JSON value that should be a str
bool strIn(const json::Value* v, std::initializer_list<const char*> opts)
{
    if (!v || v->kind() != json::Value::Str || isFloat(*v))
        return false;
    for (const char* o : opts)
        if (v->str() == o)
            return true;
    return false;
}

// the key and point draws of the host, generated natively
struct HostKeys {
    // pico_host_stream: per trace (blobs, u)
    static void pico(uint64_t seed, const json::Value* keyMode, const std::string& pointMode, size_t n,
                     std::vector<std::pair<std::vector<Bytes>, std::optional<Bytes>>>& out)
    {
        Pcg64 rng(seed);
        std::vector<Bytes> pending;
        if (strIn(keyMode, {"host", "random"}))
            pending.push_back(genStaticKey(rng).deviceBytes());
        for (size_t j = 0; j < n; ++j) {
            if (strIn(keyMode, {"random"}))
                pending.push_back(genStaticKey(rng).deviceBytes());
            std::optional<Bytes> u;
            if (pointMode == "random")
                u = drawPoint(rng);
            out.emplace_back(std::move(pending), std::move(u));
            pending.clear();
        }
    }
};

} // namespace

// ---- captureNativeOk -------------------------------------------------------

namespace {

// Every labels.npz array the plan reads must have parsed (a dtype the native
// reader knows, C order): an unparsed one has no payload, and a Fortran-order
// one would be sliced as C order.
bool labelsReadable(const Folder& f, std::string& whyNot)
{
    std::vector<std::string> used = {"point", "ok", "seed", "static_key", "lam"};
    for (const auto& [n, o] : kLabelOffsets)
        used.push_back(n);
    for (const std::string& k : used) {
        auto it = f.lab.find(k);
        if (it != f.lab.end() && !it->second.usable) {
            const NpyArray& a = it->second.a;
            whyNot = "labels.npz's " + k
                + (a.fortran_order && a.elem_size > 0
                       ? std::string(" is a Fortran-order array, which the native replay doesn't read")
                       : " has a dtype the native replay doesn't read (" + a.descr + ")");
            return false;
        }
    }
    return true;
}

} // namespace

bool captureNativeOk(const CaptureRequest& req, std::string& whyNot)
{
    Folder f;
    if (!readFolder(req, f))
        return true;           // the native planner fails with Python's text
    for (const char* k : {"region", "iter_first", "iter_last", "n_captured", "point_mode", "key_mode",
                          "host_seed", "dev_seed", "reseed", "tvla"})
        if (const json::Value* v = mget(f.meta, k); v && isFloat(*v)) {
            whyNot = std::string("meta.json's ") + k + " is a float";
            return false;
        }
    if (!labelsReadable(f, whyNot))
        return false;
    if (has(f, "point") && f.lab.at("point").a.descr.find("u1") == std::string::npos) {
        whyNot = "labels.npz's point is not uint8";
        return false;
    }
    // the host key generator: only the one the native draws were ported from
    Status err;
    const auto hd = findHostDir(req.elf, f.cap, req.hostDir, err);
    if (!hd)
        return true;
    std::string sha;
    if (!sha256File(joinPath(*hd, "x25519_host.py"), sha) || sha != kX25519HostSha256) {
        whyNot = *hd + "/x25519_host.py is not the host key generator the native replay was ported from "
                       "(sha256 " + std::string(kX25519HostSha256).substr(0, 8) + "...)";
        return false;
    }
    return true;
}

// ---- plan_capture ----------------------------------------------------------

Status planCapture(const CaptureRequest& req, ReplayPlan& plan)
{
    plan = ReplayPlan();
    Folder f;
    if (Status st = readFolder(req, f); !st)
        return st;
    const std::string& cap = f.cap;
    const json::Value& meta = f.meta;
    auto sysexit = [](std::string m) { return Status::error(std::move(m), "SystemExit"); };
    auto notNative = [](std::string m) {
        return Status::error(m + "; run it with the Python emulator", "NotImplementedError");
    };

    const json::Value* regionV = mget(meta, "region");
    const std::string region = regionV ? strOr(regionV, "") : std::string();
    const int code = trigRegionCode(region);
    if (code <= 0)
        return sysexit(cap + "/meta.json: trigger region " + (regionV ? reprValue(regionV) : std::string("''"))
                       + " is not one of " + sortedNonzeroRegions());
    int64_t first = 0, last;
    if (const json::Value* v = mget(meta, "iter_first")) {
        const auto x = pyInt(*v);
        if (!x)
            return notNative("meta.json's iter_first is not an int");
        first = *x;
    }
    last = first;
    if (const json::Value* v = mget(meta, "iter_last")) {
        const auto x = pyInt(*v);
        if (!x)
            return notNative("meta.json's iter_last is not an int");
        last = *x;
    }

    if (!has(f, "point"))
        return sysexit(cap + "/labels.npz has no 'point'");
    const LabelArray& pa = f.lab.at("point");
    if (!pa.usable || pa.a.descr.find("u1") == std::string::npos || pa.a.shape.size() != 2)
        return notNative("labels.npz's point is not a 2-D uint8 array");
    // captureNativeOk's check, which only the GUI asks before planning
    if (std::string why; !labelsReadable(f, why))
        return notNative(why);
    const int64_t np = pa.rows();
    std::vector<Bytes> points(static_cast<size_t>(np));
    for (int64_t j = 0; j < np; ++j)
        points[j] = pa.rowBytes(j);
    std::vector<uint8_t> okv(static_cast<size_t>(np), 0);
    if (has(f, "ok")) {
        const LabelArray& o = f.lab.at("ok");
        const int64_t m = std::min<int64_t>(npyElementCount(o.a), np);
        for (int64_t j = 0; j < m; ++j)
            okv[j] = o.a.is_float ? o.asDouble(j) != 0.0 : o.asInt(j) != 0;
    }
    std::vector<char> unrec(static_cast<size_t>(np));
    for (int64_t j = 0; j < np; ++j)
        unrec[j] = std::all_of(points[j].begin(), points[j].end(), [](uint8_t b) { return b == 0; }) && okv[j] == 0;
    int64_t n = np;
    if (const json::Value* v = mget(meta, "n_captured"); !isNone(v)) {
        const auto x = pyInt(*v);
        if (!x)
            return notNative("meta.json's n_captured is not an int");
        n = std::min(n, *x);
    }
    int64_t trace;
    if (req.trace) {
        trace = *req.trace;
    } else {
        trace = 0;
        if (has(f, "ok")) {
            const LabelArray& o = f.lab.at("ok");
            const int64_t m = npyElementCount(o.a);
            for (int64_t j = 0; j < m; ++j)
                if (o.a.is_float ? o.asDouble(j) == 1.0 : o.asInt(j) == 1) {
                    trace = j;
                    break;
                }
        }
    }
    if (!(0 <= trace && trace < n))
        return sysexit(cap + ": trace " + std::to_string(trace) + " is out of range, the capture has "
                       + std::to_string(n) + " traces (0.." + std::to_string(n - 1) + ")");
    if (unrec[trace])
        return sysexit(cap + ": trace " + std::to_string(trace)
                       + " was not recorded (its labels are all zero and it is not ok)");
    const json::Value* pointModeV = mget(meta, "point_mode");
    const std::string pointMode = pointModeV ? strOr(pointModeV, "random") : "random";
    const json::Value* keyModeV = mget(meta, "key_mode");
    const json::Value keyMode = keyModeV ? *keyModeV : json::Value("none");
    const json::Value* hostSeedV = mget(meta, "host_seed");
    const json::Value hostSeed = hostSeedV ? *hostSeedV : json::Value();
    std::vector<std::string> notes;

    const json::Value* reseedV = mget(meta, "reseed");
    const bool isStatic = has(f, "seed") || reseedV != nullptr;
    bool perTrace;
    if (isStatic && !isNone(reseedV)) {
        perTrace = strIn(reseedV, {"increment", "constant"});
    } else {
        perTrace = false;
        if (has(f, "seed")) {
            const LabelArray& s = f.lab.at("seed");
            if (trace >= npyElementCount(s.a))
                return Status::error("index " + std::to_string(trace) + " is out of bounds for axis 0 with size "
                                         + std::to_string(s.rows()),
                                     "IndexError");
            perTrace = s.asInt(trace * s.rowElems()) >= 0;
        }
    }
    const std::string mode = perTrace ? "per-trace-seed" : isStatic ? "static-sequential" : "pico-sequential";
    if (const json::Value* t = mget(meta, "tvla"); t && t->truthy() && isStatic)
        return sysexit(cap + ": a --tvla capture can't be replayed");

    const bool needsKey = strIn(&keyMode, {"host", "random"});
    const bool single = mode == "per-trace-seed" && strIn(&keyMode, {"random"}) && !req.noKey;
    json::Value devSeed;
    const json::Value* devV = mget(meta, "dev_seed");
    if (mode == "pico-sequential") {
        devSeed = devV ? *devV : json::Value();
        if (devSeed.isNull())
            notes.push_back("meta.json has no dev_seed: the device PRNG is not seeded as on the device, so "
                            "randomised values differ");
        else if (devSeed.kind() != json::Value::Int)
            return notNative("meta.json's dev_seed is not an int");
    } else if ((strIn(reseedV, {"never", "once"}) || (isNone(reseedV) && !perTrace)) && !isNone(devV)) {
        const auto x = pyInt(*devV);
        if (!x)
            return notNative("meta.json's dev_seed is not an int");
        devSeed = json::Value(static_cast<long long>(*x));
    } else if (mode == "static-sequential") {
        notes.push_back("no dev_seed: the replay starts from the emulated boot PRNG state, not the device's, "
                        "so randomised values may differ");
    }
    if (!single && trace > req.maxReplay)
        return sysexit("trace " + std::to_string(trace) + " needs " + std::to_string(trace + 1)
                       + " scalar multiplications replayed (about " + duration((trace + 1) * 0.05)
                       + "); the limit is " + std::to_string(req.maxReplay) + " (--max-replay)");

    std::optional<std::string> hd;
    if (needsKey || (mode == "pico-sequential" && pointMode == "random")
        || (isStatic && !single && pointMode == "random")) {
        Status err;
        hd = findHostDir(req.elf, cap, req.hostDir, err);
        if (!err)
            return err;
        if (!hd) {
            // No x25519_host.py next to the ELF or capture (a machine without
            // sca-sim-trace / pico_capture): its draws are ported here
            // (HostKeys, genStaticKey, drawPoint; pinned to kX25519HostSha256),
            // so the built-in copy regenerates them. Python would stop here.
            // The draws are still checked against the recorded static_key and
            // points below, so another generator would fail loudly.
            hd = std::string();
            notes.push_back(std::string("host keys: built-in port of x25519_host.py (sha256 ")
                            + std::string(kX25519HostSha256).substr(0, 12) + ")");
        } else {
            std::string sha;
            if (!sha256File(joinPath(*hd, "x25519_host.py"), sha) || sha != kX25519HostSha256)
                return notNative(*hd + "/x25519_host.py is not the host key generator the native replay "
                                       "was ported from");
        }
    }
    uint64_t hostSeedInt = 0;
    if (hostSeed.truthy()) {
        const auto x = pyInt(hostSeed);
        if (!x || *x < 0)
            return notNative("meta.json's host_seed is not a non-negative int");
        hostSeedInt = static_cast<uint64_t>(*x);
    }

    const size_t runs = single ? 1 : static_cast<size_t>(trace + 1);
    std::vector<std::vector<Bytes>> keyBlobs(runs);
    std::vector<Bytes> initBlobs;
    std::string key = "none";
    std::vector<int64_t> filled;
    const char* noKeyNote = "no key: the ELF's own key state ran, not the captured key";

    auto checkPoint = [&](size_t j, const std::optional<Bytes>& u) -> Status {
        if (!u || *u == points[j])
            return Status::ok();
        if (unrec[j]) {
            points[j] = *u;
            unrec[j] = 0;
            filled.push_back(static_cast<int64_t>(j));
            return Status::ok();
        }
        return sysexit("host RNG replay out of sync at trace " + std::to_string(j)
                       + ": its point is not the recorded one (another host seed, or another draw order in "
                         "the capture script)");
    };
    auto staticKeyRow = [&](int64_t j) -> Bytes {
        const LabelArray& s = f.lab.at("static_key");
        return j < s.rows() ? s.rowBytes(j) : Bytes();
    };

    if (needsKey && !hd) {
        if (!req.noKey)
            return sysexit("the capture's key (key_mode " + strOr(&keyMode, "") + ") is regenerated with the "
                           "capture host's x25519_host.py, which was not found: pass --host-dir, set "
                           "SCASIM_HOST_DIR, or --no-key to run with the ELF's own key state (not the "
                           "captured one)");
        notes.push_back(noKeyNote);
    } else if (mode == "pico-sequential" && hd) {
        std::vector<std::pair<std::vector<Bytes>, std::optional<Bytes>>> stream;
        HostKeys::pico(hostSeedInt, &keyMode, pointMode, runs, stream);
        for (size_t j = 0; j < stream.size(); ++j) {
            if (Status st = checkPoint(j, stream[j].second); !st)
                return st;
            if (needsKey && !req.noKey)
                keyBlobs[j] = stream[j].first;
        }
        if (needsKey && !req.noKey)
            key = strIn(&keyMode, {"host"}) ? "host draw 0" : "host draw per trace";
        else if (needsKey)
            notes.push_back(noKeyNote);
    } else if (single) {
        // HostKeyReplay: its own generator, keys only
        Pcg64 rng(hostSeedInt);
        std::vector<StaticKey> drawn;
        auto drawAt = [&](size_t j) -> const StaticKey& {
            while (drawn.size() <= j)
                drawn.push_back(genStaticKey(rng));
            return drawn[j];
        };
        int64_t skip = 1;
        if (has(f, "static_key")) {
            const Bytes label = staticKeyRow(trace);
            std::optional<int64_t> found;
            for (int64_t s = 0; s <= 6; ++s)
                if (int2le(drawAt(static_cast<size_t>(trace + s)).staticKey) == label) {
                    found = s;
                    break;
                }
            if (!found)
                return sysexit(cap + ": trace " + std::to_string(trace)
                               + ": could not align the host key stream to the recorded static_key; different "
                                 "host seed or draw order");
            skip = *found;
            std::vector<int64_t> bad;
            const int64_t nk = f.lab.at("static_key").rows();
            for (int64_t j : {1, 2, 5, 10}) {
                if (j >= nk)
                    continue;
                const Bytes want = staticKeyRow(j);
                if (std::all_of(want.begin(), want.end(), [](uint8_t b) { return b == 0; }))
                    continue;
                if (int2le(drawAt(static_cast<size_t>(j + skip)).staticKey) != want)
                    bad.push_back(j);
            }
            if (!bad.empty()) {
                std::string b = "[";
                for (size_t k = 0; k < bad.size(); ++k)
                    b += (k ? ", " : "") + std::to_string(bad[k]);
                b += "]";
                return sysexit(cap + ": trace " + std::to_string(trace) + ": key stream aligns at index "
                               + std::to_string(trace) + " (skip=" + std::to_string(skip) + ") but NOT at indices "
                               + b + ": this capture's host RNG is also consumed elsewhere (e.g. --point random), "
                                     "so the stride is not constant. Per-trace replay is not valid here.");
            }
        }
        keyBlobs[0] = {drawAt(static_cast<size_t>(trace + skip)).deviceBytes()};
        key = "host draw " + std::to_string(trace + skip);
    } else if (isStatic && hd) {
        // static_host_stream: the initial key (draw 0), then per run
        Pcg64 rng(hostSeedInt);
        std::optional<StaticKey> cur;
        if (needsKey)
            cur = genStaticKey(rng);
        const Bytes init = cur ? cur->deviceBytes() : Bytes();
        struct Run {
            std::vector<Bytes> blobs;
            std::optional<Bytes> u;
            std::optional<StaticKey> key;
        };
        std::vector<Run> stream;
        for (size_t j = 0; j < runs; ++j) {
            Run r;
            if (strIn(&keyMode, {"random"})) {
                cur = genStaticKey(rng);
                r.blobs.push_back(cur->deviceBytes());
            }
            if (pointMode == "random")
                r.u = drawPoint(rng);
            r.key = cur;
            stream.push_back(std::move(r));
        }
        const bool haveKeys = has(f, "static_key");
        for (size_t j = 0; j < stream.size(); ++j) {
            if (Status st = checkPoint(j, stream[j].u); !st)
                return st;
            const Bytes want = haveKeys ? staticKeyRow(static_cast<int64_t>(j)) : Bytes();
            const bool anyWant = std::any_of(want.begin(), want.end(), [](uint8_t b) { return b != 0; });
            if (needsKey && anyWant && (!stream[j].key || int2le(stream[j].key->staticKey) != want))
                return sysexit(cap + ": the regenerated key of trace " + std::to_string(j)
                               + " is not the recorded static_key (another host seed, or another draw order in "
                                 "the capture script)");
            if (needsKey && !req.noKey)
                keyBlobs[j] = stream[j].blobs;
        }
        if (needsKey && !req.noKey) {
            initBlobs = {init};
            key = strIn(&keyMode, {"host"}) ? "host draw 0" : "host draw per trace";
        } else if (needsKey) {
            notes.push_back(noKeyNote);
        }
    } else if (needsKey) {
        notes.push_back(noKeyNote);
    }

    const int64_t firstRun = trace + 1 - static_cast<int64_t>(runs);
    std::vector<int64_t> gaps;
    for (int64_t j = firstRun; j <= trace; ++j)
        if (unrec[j])
            gaps.push_back(j);
    if (!gaps.empty()) {
        Bytes fill;
        if (pointMode == "fixed") {
            for (int64_t j = 0; j < np; ++j)
                if (!unrec[j]) {
                    fill = points[j];
                    break;
                }
        } else if (pointMode == "base") {
            fill.assign(32, 0);
            fill[0] = 9;
        } else {
            return sysexit(cap + ": trace " + std::to_string(trace) + " needs the points of traces "
                           + rowsText(gaps) + ", which were not recorded; with random points they are "
                             "regenerated with the capture host's x25519_host.py, which was not found (pass "
                             "--host-dir or set SCASIM_HOST_DIR)");
        }
        for (int64_t j : gaps)
            points[j] = fill;
        filled.insert(filled.end(), gaps.begin(), gaps.end());
    }
    if (!filled.empty()) {
        std::sort(filled.begin(), filled.end());
        const char* how = pointMode == "random" ? "the host's draw"
            : pointMode == "fixed"              ? "the fixed point"
                                                : "the base point";
        notes.push_back("traces " + rowsText(filled) + " were not recorded; their points were filled in with " + how);
    }

    std::optional<std::vector<int64_t>> seeds;
    if (mode == "per-trace-seed") {
        if (!has(f, "seed"))
            return Status::error("'seed is not a file in the archive'", "KeyError");
        const LabelArray& s = f.lab.at("seed");
        std::vector<int64_t> all;
        const int64_t m = std::min<int64_t>(trace + 1, s.rows());
        for (int64_t j = 0; j < m; ++j)
            all.push_back(s.asInt(j * s.rowElems()));
        const std::string reseed = strOr(reseedV, "");
        if (!isNone(devV)) {
            const auto dv = pyInt(*devV);
            if (!dv)
                return notNative("meta.json's dev_seed is not an int");
            for (size_t j = 0; j < all.size(); ++j) {
                if (all[j] < 0 && reseed == "increment")
                    all[j] = (*dv + static_cast<int64_t>(j)) & 0xFFFFFFFF;
                else if (all[j] < 0 && reseed == "constant")
                    all[j] = *dv & 0xFFFFFFFF;
            }
        }
        std::vector<int64_t> tail;
        const int64_t from = trace + 1 - static_cast<int64_t>(runs);
        for (int64_t j = std::max<int64_t>(from, 0); j < static_cast<int64_t>(all.size()); ++j)
            tail.push_back(all[j]);
        if (tail.empty() || tail.back() < 0)
            return sysexit(cap + ": trace " + std::to_string(trace) + " has no recorded seed");
        seeds = tail;
    }
    const bool sanity = isStatic && !single && needsKey && pointMode == "base";

    std::optional<int64_t> ok;
    if (has(f, "ok")) {
        const LabelArray& o = f.lab.at("ok");
        if (trace >= o.rows())
            return Status::error("index " + std::to_string(trace) + " is out of bounds for axis 0 with size "
                                     + std::to_string(o.rows()),
                                 "IndexError");
        ok = o.asInt(trace * o.rowElems());
        if (*ok == 0)
            notes.push_back("trace " + std::to_string(trace) + " is not ok in the capture (its result was wrong)");
    }

    // _labels_row
    std::vector<std::pair<std::string, Bytes>> labelsRow;
    for (const auto& [name, off] : kLabelOffsets) {
        (void)off;
        std::string k = name;
        if (!has(f, k) && k == std::string("lambda"))
            k = "lam";
        if (!has(f, k))
            continue;
        const LabelArray& a = f.lab.at(k);
        const std::string nm = name;
        if ((nm == "lambda" || nm == "x0") && !a.anyNonZero())
            continue;
        if (a.a.shape.size() == 1) {
            const uint32_t v = static_cast<uint32_t>(a.asInt(trace));
            labelsRow.push_back({nm, Bytes{uint8_t(v), uint8_t(v >> 8), uint8_t(v >> 16), uint8_t(v >> 24)}});
        } else {
            Bytes b = a.rowBytes(trace);
            const size_t w = static_cast<size_t>(fieldWidth(nm) ? fieldWidth(nm) : static_cast<int>(b.size()));
            if (b.size() > w && std::all_of(b.begin() + static_cast<long>(w), b.end(), [](uint8_t c) { return c == 0; }))
                b.resize(w);
            labelsRow.push_back({nm, std::move(b)});
        }
    }

    plan.capture = py::resolvePath(cap);
    plan.trace = trace;
    plan.region = region;
    plan.regionCode = code;
    plan.first = first;
    plan.last = last;
    plan.points.assign(points.begin(), points.begin() + trace + 1);
    plan.usePoint = pointMode == "random" || pointMode == "fixed";
    plan.mode = mode;
    plan.devSeed = single ? json::Value() : devSeed;
    if (seeds)
        plan.seed = seeds->back();
    plan.keyBlobs = std::move(keyBlobs);
    plan.labelsRow = std::move(labelsRow);
    plan.ok = ok;
    plan.hostSeed = hostSeed;
    plan.keyMode = keyMode;
    plan.key = key;
    plan.notes = std::move(notes);
    plan.initBlobs = std::move(initBlobs);
    plan.sanityRun = sanity;
    plan.seeds = seeds;
    return Status::ok();
}

std::string planIdentity(const ReplayPlan& plan)
{
    const size_t base = static_cast<size_t>(plan.trace + 1) - plan.runs();
    json::Value w = json::Value::object();
    w.set("mode", plan.mode);
    w.set("region", plan.region);
    w.set("region_code", plan.regionCode);
    w.set("first", static_cast<long long>(plan.first));
    w.set("last", static_cast<long long>(plan.last));
    w.set("use_point", plan.usePoint);
    w.set("dev_seed", plan.devSeed);
    w.set("seed", plan.seed ? json::Value(static_cast<long long>(*plan.seed)) : json::Value());
    if (plan.seeds) {
        json::Value s = json::Value::array();
        for (int64_t v : *plan.seeds)
            s.push(static_cast<long long>(v));
        w.set("seeds", s);
    } else {
        w.set("seeds", json::Value());
    }
    w.set("host_seed", plan.hostSeed);
    w.set("key_mode", plan.keyMode);
    w.set("key", plan.key);
    json::Value init = json::Value::array();
    for (const Bytes& b : plan.initBlobs)
        init.push(hexOf(b));
    w.set("init_blobs", init);
    json::Value kb = json::Value::array();
    for (const auto& run : plan.keyBlobs) {
        json::Value r = json::Value::array();
        for (const Bytes& b : run)
            r.push(hexOf(b));
        kb.push(std::move(r));
    }
    w.set("key_blobs", kb);
    json::Value pts = json::Value::array();
    for (size_t j = base; j <= static_cast<size_t>(plan.trace); ++j)
        pts.push(hexOf(plan.points[j]));
    w.set("points", pts);
    w.set("sanity_run", plan.sanityRun);
    const std::string text = json::dumps(w, json::Style::Compact, true);
    return QCryptographicHash::hash(QByteArray(text.data(), static_cast<int>(text.size())),
                                    QCryptographicHash::Sha256)
        .toHex()
        .toStdString();
}

} // namespace emu::sca25519
