#include "ta/target.h"

#include <cmath>
#include <algorithm>
#include <map>
#include <cstring>

namespace ta {

namespace {

bool toInt(const std::string& s, int64_t& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    out = std::strtoll(s.c_str(), &end, 10);
    return end && *end == '\0';
}

int popcount(uint64_t x) { return __builtin_popcountll(x); }

// log of the binomial(n, k)/2^n prior, as class values for HW kinds.
std::vector<double> range(int n) {
    std::vector<double> v(static_cast<size_t>(n));
    for (int i = 0; i < n; i++) v[static_cast<size_t>(i)] = i;
    return v;
}

}  // namespace

const char* priorName(Prior p) {
    switch (p) {
    case Prior::Uniform:   return "uniform";
    case Prior::Binomial:  return "binomial";
    case Prior::Empirical: return "empirical";
    }
    return "?";
}

namespace {
ClassScript& classScript() {
    static ClassScript fn;
    return fn;
}
}  // namespace

void setClassScript(ClassScript fn) { classScript() = std::move(fn); }

bool splitTargetWindow(const std::string& text, std::string& spec, TargetWindow& w, std::string& err) {
    w = TargetWindow{};
    spec = text;
    const auto at = text.rfind('@');
    if (at == std::string::npos) return true;
    const std::string win = text.substr(at + 1);
    const auto colon = win.find(':');
    auto side = [](std::string part, bool& plus, int64_t& v) {
        plus = !part.empty() && part[0] == '+';
        if (plus) part.erase(0, 1);
        return toInt(part, v) && v >= 0;
    };
    bool plus_lo = false, plus_hi = false;
    if (colon == std::string::npos || !side(win.substr(0, colon), plus_lo, w.lo) || !side(win.substr(colon + 1), plus_hi, w.hi)
        || plus_lo != plus_hi || w.hi <= w.lo) {
        err = "target '" + text + "': its window is @+A:+B (raw samples after the --window start) or @A:B "
              "(from the trace start), with A < B";
        return false;
    }
    w.given = true;
    w.relative = plus_lo;
    spec = text.substr(0, at);
    return true;
}

bool parseTargetSpec(const std::string& full, TargetSpec& out, std::string& err) {
    out = TargetSpec{};
    std::string text;
    TargetWindow w;
    if (!splitTargetWindow(full, text, w, err)) return false;
    out.window = w;
    out.text = full;
    if (text.rfind("python:", 0) == 0) {
        out.kind = Kind::Python;
        out.source = "python";
        out.script = text.substr(7);
        if (out.script.empty()) { err = "target '" + text + "': python:path/to/script.py"; return false; }
        return true;
    }
    // source[sel]:kind — the selection may hold a colon itself, the kind may hold brackets.
    const auto first_colon = text.find(':');
    const auto lb = text.find('[');
    size_t kind_colon = first_colon;
    if (lb != std::string::npos && lb < first_colon) {
        const auto rb = text.find(']', lb);
        kind_colon = rb == std::string::npos ? std::string::npos : text.find(':', rb);
    }
    if (kind_colon == std::string::npos) {
        err = "target '" + text + "': expected source:kind, e.g. lam:bits or lam[3]:byte";
        return false;
    }
    std::string src = text.substr(0, kind_colon), kind = text.substr(kind_colon + 1);
    if (const auto lb = src.find('['); lb != std::string::npos) {
        if (src.back() != ']') { err = "target '" + text + "': unclosed ["; return false; }
        const std::string sel = src.substr(lb + 1, src.size() - lb - 2);
        src.resize(lb);
        const auto c = sel.find(':');
        if (c == std::string::npos) {
            if (!toInt(sel, out.sel_lo)) { err = "target '" + text + "': bad index"; return false; }
            out.sel_hi = out.sel_lo + 1;
        } else if (!toInt(sel.substr(0, c), out.sel_lo) || !toInt(sel.substr(c + 1), out.sel_hi)
                   || out.sel_hi <= out.sel_lo) {
            err = "target '" + text + "': bad range [i:j]";
            return false;
        }
        if (out.sel_lo < 0) { err = "target '" + text + "': negative index"; return false; }
    }
    if (src.empty()) { err = "target '" + text + "': no label name"; return false; }
    out.source = src;
    if (kind == "bits" || kind == "bit") out.kind = Kind::Bits;
    else if ((kind.rfind("bits[", 0) == 0 || kind.rfind("bit[", 0) == 0) && kind.back() == ']') {
        // bits[i] / bits[i:j]: only those bits of each selected byte (0 = LSB)
        const std::string r = kind.substr(kind.find('[') + 1, kind.size() - kind.find('[') - 2);
        const auto c = r.find(':');
        int64_t lo = 0, hi = 0;
        bool ok = c == std::string::npos ? toInt(r, lo) && (hi = lo + 1, true)
                                         : toInt(r.substr(0, c), lo) && toInt(r.substr(c + 1), hi);
        if (!ok || lo < 0 || hi > 8 || hi <= lo) {
            err = "target '" + text + "': bits[i] or bits[i:j] with bits 0..7 of each byte (0 = least significant)";
            return false;
        }
        out.kind = Kind::Bits;
        out.bit_lo = static_cast<int>(lo);
        out.bit_hi = static_cast<int>(hi);
    }
    else if (kind == "byte") out.kind = Kind::Byte;
    else if (kind == "hw") out.kind = Kind::Hw;
    else if (kind == "hw16") out.kind = Kind::Hw16;
    else if (kind == "hw32") out.kind = Kind::Hw32;
    else if (kind.rfind("low", 0) == 0) {
        int64_t k = 0;
        if (!toInt(kind.substr(3), k) || k < 1 || k > 8) { err = "target '" + text + "': lowK needs K from 1 to 8"; return false; }
        out.kind = Kind::LowK;
        out.k = static_cast<int>(k);
    } else if (kind.rfind("value[", 0) == 0 && kind.back() == ']') {
        const std::string r = kind.substr(6, kind.size() - 7);
        const auto dots = r.find("..");
        if (dots == std::string::npos || !toInt(r.substr(0, dots), out.v_lo) || !toInt(r.substr(dots + 2), out.v_hi)
            || out.v_hi < out.v_lo || out.v_hi - out.v_lo + 1 > 65535) {
            err = "target '" + text + "': value[lo..hi] with at most 65535 values";
            return false;
        }
        out.kind = Kind::Value;
    } else {
        err = "target '" + text + "': unknown kind '" + kind + "' (bits, bits[i:j], byte, lowK, hw, hw16, hw32, value[lo..hi])";
        return false;
    }
    return true;
}

namespace {

// Two variables with one name would be indistinguishable in every output.
bool uniqueNames(const std::vector<Variable>& vars, std::string& err) {
    std::map<std::string, size_t> seen;
    for (size_t i = 0; i < vars.size(); i++) {
        const auto [it, fresh] = seen.emplace(vars[i].name, i);
        if (!fresh) {
            err = "variable '" + vars[i].name + "' comes from two targets; overlapping targets aren't allowed";
            return false;
        }
    }
    return true;
}

struct Source { uint16_t offset = 0, length = 0; uint8_t type = TrsParamType::BYTE; int elem = 1; bool is_unsigned = true; };

bool findSource(const TargetSpec& s, const TrsHeader& h, Source& src, std::string& err) {
    if (s.source == "data") {
        src.offset = 0;
        src.length = static_cast<uint16_t>(std::max<int16_t>(0, h.data_length));
    } else {
        const auto it = h.param_map.find(s.source);
        if (it == h.param_map.end()) {
            err = "target '" + s.text + "': no label named '" + s.source + "'";
            if (!h.param_map.empty()) {
                err += " (labels:";
                for (const auto& kv : h.param_map) err += " " + kv.first;
                err += ")";
            } else if (h.data_length <= 0) {
                err += "; the traces have no per-trace data";
            }
            return false;
        }
        src.offset = it->second.offset;
        src.length = it->second.length;
        src.type = it->second.type;
        src.elem = trsParamElemSize(it->second.type);
        src.is_unsigned = it->second.is_unsigned;
    }
    if (src.length == 0) { err = "target '" + s.text + "': the label is empty"; return false; }
    return true;
}

// The bytes (or elements, for value) of the selection, as offsets into the data.
struct Plan { std::vector<int64_t> at; int width = 1; };

bool planSelection(const TargetSpec& s, const Source& src, Plan& p, std::string& err) {
    const bool by_elem = s.kind == Kind::Value;
    const int unit = by_elem ? src.elem : 1;
    const int64_t n_units = src.length / unit;
    int64_t lo = s.sel_lo, hi = s.sel_hi < 0 ? n_units : s.sel_hi;
    if (hi > n_units) {
        err = "target '" + s.text + "': selection past the label's " + std::to_string(n_units)
            + (by_elem ? " elements" : " bytes");
        return false;
    }
    int width = 1;
    if (s.kind == Kind::Hw16) width = 2;
    if (s.kind == Kind::Hw32) width = 4;
    if ((hi - lo) % width != 0 || lo % width != 0) {
        err = "target '" + s.text + "': " + std::to_string(width) + "-byte words must start on a word boundary and be whole";
        return false;
    }
    p.width = width;
    for (int64_t u = lo; u < hi; u += width) p.at.push_back(src.offset + u * unit);
    if (by_elem && src.type != TrsParamType::BYTE && src.type != TrsParamType::SHORT
        && src.type != TrsParamType::INT && src.type != TrsParamType::LONG && src.type != TrsParamType::BOOL) {
        err = "target '" + s.text + "': value needs an integer label";
        return false;
    }
    return true;
}

void addVariables(const TargetSpec& s, int32_t spec_idx, const Source& src, const Plan& p, VariableSet& out) {
    const std::string base = s.source;
    auto add = [&](const std::string& name, int nc, std::vector<double> values, Prior prior, int64_t off = 0) {
        Variable v;
        v.numeric = s.kind == Kind::Bits || s.kind == Kind::Byte || s.kind == Kind::LowK || s.kind == Kind::Value;
        v.elem_bits = s.kind == Kind::Value ? src.elem * 8 : s.kind == Kind::Bits ? 1 : s.kind == Kind::LowK ? s.k : 8;
        v.name = name;
        v.n_classes = nc;
        v.class_value = std::move(values);
        v.prior = prior;
        v.value_offset = off;
        v.spec = spec_idx;
        out.vars.push_back(std::move(v));
    };
    for (size_t i = 0; i < p.at.size(); i++) {
        const int64_t byte_in_label = p.at[i] - src.offset;
        switch (s.kind) {
        case Kind::Bits:
            for (int b = s.bit_lo; b < s.bit_hi; b++)
                add(base + ".b" + std::to_string(byte_in_label * 8 + b), 2, {0, 1}, Prior::Uniform);
            break;
        case Kind::Byte:
            add(base + "[" + std::to_string(byte_in_label) + "]", 256, range(256), Prior::Uniform);
            break;
        case Kind::LowK:
            add(base + "[" + std::to_string(byte_in_label) + "].low" + std::to_string(s.k), 1 << s.k,
                range(1 << s.k), Prior::Uniform);
            break;
        case Kind::Hw:
            add(base + "[" + std::to_string(byte_in_label) + "].hw", 9, range(9), Prior::Binomial);
            break;
        case Kind::Hw16:
            add(base + ".h" + std::to_string(byte_in_label / 2) + ".hw", 17, range(17), Prior::Binomial);
            break;
        case Kind::Hw32:
            add(base + ".w" + std::to_string(byte_in_label / 4) + ".hw", 33, range(33), Prior::Binomial);
            break;
        case Kind::Python:
            break;
        case Kind::Value: {
            const int nc = static_cast<int>(s.v_hi - s.v_lo + 1);
            std::vector<double> values(static_cast<size_t>(nc));
            for (int c = 0; c < nc; c++) values[static_cast<size_t>(c)] = static_cast<double>(s.v_lo + c);
            add(base + "[" + std::to_string(byte_in_label / src.elem) + "]", nc, std::move(values), Prior::Uniform, s.v_lo);
            break;
        }
        }
    }
}

int64_t readElement(const uint8_t* p, const Source& src) {
    if (src.type == TrsParamType::BOOL) return p[0] != 0;
    switch (src.elem) {
    case 1: return src.is_unsigned ? int64_t(p[0]) : int64_t(static_cast<int8_t>(p[0]));
    case 2: { uint16_t x; std::memcpy(&x, p, 2); return src.is_unsigned ? int64_t(x) : int64_t(static_cast<int16_t>(x)); }
    case 4: { uint32_t x; std::memcpy(&x, p, 4); return src.is_unsigned ? int64_t(x) : int64_t(static_cast<int32_t>(x)); }
    default: { int64_t x; std::memcpy(&x, p, 8); return x; }   // u8 above 2^63 can't be a class anyway
    }
}

}  // namespace

bool describeVariables(const std::vector<std::string>& specs, const TrsHeader& h, VariableSet& out,
                       std::string& err) {
    out = VariableSet{};
    for (size_t i = 0; i < specs.size(); i++) {
        TargetSpec s;
        Source src;
        Plan p;
        if (!parseTargetSpec(specs[i], s, err)) return false;
        if (s.kind == Kind::Python) { err = "target '" + s.text + "': a Python target needs the traces"; return false; }
        if (!findSource(s, h, src, err) || !planSelection(s, src, p, err)) return false;
        out.specs.push_back(s);
        addVariables(s, static_cast<int32_t>(i), src, p, out);
    }
    if (out.vars.empty()) { err = "No variables (give --target)."; return false; }
    return uniqueNames(out.vars, err);
}

namespace {

// One spec's variables and their classes (n × its variables).
bool specColumns(const TargetSpec& s, int32_t spec_idx, const TrsFile& file, const std::vector<int32_t>& traces,
                 std::vector<Variable>& vars, std::vector<uint16_t>& cols, std::string& err) {
    const size_t n = traces.size();
    if (s.kind == Kind::Python) {
        if (!classScript()) { err = "target '" + s.text + "': Python targets need trs-cli"; return false; }
        ScriptClasses sc;
        if (!classScript()(s.script, file, traces, sc, err)) { err = "target '" + s.text + "': " + err; return false; }
        const std::string stem = s.script.substr(s.script.find_last_of('/') + 1);
        for (int m = 0; m < sc.M; m++) {
            int64_t mx = -1;
            for (size_t t = 0; t < n; t++) mx = std::max(mx, sc.classes[t * static_cast<size_t>(sc.M) + static_cast<size_t>(m)]);
            int32_t nc = m < static_cast<int>(sc.n_classes.size()) && sc.n_classes[static_cast<size_t>(m)] > 0
                ? sc.n_classes[static_cast<size_t>(m)] : static_cast<int32_t>(mx + 1);
            if (nc < 2 || nc > 65535) { err = "target '" + s.text + "': each column needs 2 to 65535 classes"; return false; }
            Variable v;
            v.name = m < static_cast<int>(sc.names.size()) && !sc.names[static_cast<size_t>(m)].empty()
                ? sc.names[static_cast<size_t>(m)] : stem + "[" + std::to_string(m) + "]";
            v.n_classes = nc;
            v.class_value = range(nc);
            v.spec = spec_idx;
            vars.push_back(std::move(v));
        }
        cols.assign(n * static_cast<size_t>(sc.M), kUnknownClass);
        for (size_t t = 0; t < n; t++)
            for (int m = 0; m < sc.M; m++) {
                const int64_t c = sc.classes[t * static_cast<size_t>(sc.M) + static_cast<size_t>(m)];
                if (c >= 0 && c < vars[static_cast<size_t>(m)].n_classes) cols[t * static_cast<size_t>(sc.M) + static_cast<size_t>(m)] = static_cast<uint16_t>(c);
            }
        return true;
    }
    Source src;
    Plan p;
    if (!findSource(s, file.header(), src, err) || !planSelection(s, src, p, err)) return false;
    VariableSet tmp;
    addVariables(s, spec_idx, src, p, tmp);
    vars = std::move(tmp.vars);
    const size_t V = vars.size();
    cols.assign(n * V, kUnknownClass);
    for (size_t t = 0; t < n; t++) {
        const auto d = file.readData(traces[t]);
        uint16_t* row = cols.data() + t * V;
        size_t v = 0;
        // Bytes this target reads at each position: only a Value reads a
        // whole element; byte, bit and HW targets read p.width bytes, so they
        // still work on the last bytes of a wider (SHORT/INT/LONG) label.
        const int64_t need = s.kind == Kind::Value ? std::max(p.width, src.elem) : p.width;
        for (int64_t at : p.at) {
            const bool have = at + need <= static_cast<int64_t>(d.size());
            const uint8_t* q = have ? d.data() + at : nullptr;
            switch (s.kind) {
            case Kind::Bits:
                for (int b = s.bit_lo; b < s.bit_hi; b++, v++) if (q) row[v] = (q[0] >> b) & 1;
                continue;
            case Kind::Byte:  if (q) row[v] = q[0]; break;
            case Kind::LowK:  if (q) row[v] = static_cast<uint16_t>(q[0] & ((1 << s.k) - 1)); break;
            case Kind::Hw:    if (q) row[v] = static_cast<uint16_t>(popcount(q[0])); break;
            case Kind::Hw16:  if (q) row[v] = static_cast<uint16_t>(popcount(q[0] | (q[1] << 8))); break;
            case Kind::Hw32: {
                if (q) { uint32_t w; std::memcpy(&w, q, 4); row[v] = static_cast<uint16_t>(popcount(w)); }
                break;
            }
            case Kind::Value:
                if (q) {
                    const int64_t x = readElement(q, src);
                    if (x >= s.v_lo && x <= s.v_hi) row[v] = static_cast<uint16_t>(x - s.v_lo);
                }
                break;
            case Kind::Python:
                break;
            }
            v++;
        }
    }
    return true;
}

}  // namespace

bool buildVariables(const std::vector<std::string>& specs, const TrsFile& file,
                    const std::vector<int32_t>& traces, VariableSet& out, std::string& err) {
    out = VariableSet{};
    std::vector<std::vector<uint16_t>> cols(specs.size());
    std::vector<size_t> width(specs.size());
    for (size_t i = 0; i < specs.size(); i++) {
        TargetSpec s;
        if (!parseTargetSpec(specs[i], s, err)) return false;
        std::vector<Variable> vars;
        if (!specColumns(s, static_cast<int32_t>(i), file, traces, vars, cols[i], err)) return false;
        width[i] = vars.size();
        out.specs.push_back(s);
        for (Variable& v : vars) out.vars.push_back(std::move(v));
    }
    if (out.vars.empty()) { err = "No variables (give --target)."; return false; }
    if (!uniqueNames(out.vars, err)) return false;
    const size_t V = out.vars.size(), n = traces.size();
    out.classes.resize(n * V);
    for (size_t t = 0; t < n; t++) {
        size_t at = 0;
        for (size_t i = 0; i < specs.size(); i++) {
            std::copy_n(cols[i].begin() + static_cast<int64_t>(t * width[i]), width[i], out.classes.begin() + static_cast<int64_t>(t * V + at));
            at += width[i];
        }
    }
    return true;
}

int64_t bitIndexOfName(const std::string& name, std::string* src) {
    const auto dot = name.rfind(".b");
    if (dot == std::string::npos) return -1;
    // Digits only, at least one: strtoll would read "x.b" as bit 0 and take a sign or spaces.
    const size_t from = dot + 2;
    if (from >= name.size() || name.size() - from > 18) return -1;
    int64_t i = 0;
    for (size_t k = from; k < name.size(); k++) {
        if (name[k] < '0' || name[k] > '9') return -1;
        i = i * 10 + (name[k] - '0');
    }
    if (src) *src = name.substr(0, dot);
    return i;
}

}  // namespace ta
