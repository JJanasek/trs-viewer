#include "ta/target.h"

#include <cmath>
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

bool parseTargetSpec(const std::string& text, TargetSpec& out, std::string& err) {
    out = TargetSpec{};
    out.text = text;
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
        err = "target '" + text + "': unknown kind '" + kind + "' (bits, byte, lowK, hw, hw16, hw32, value[lo..hi])";
        return false;
    }
    return true;
}

namespace {

struct Source { uint16_t offset = 0, length = 0; uint8_t type = TrsParamType::BYTE; int elem = 1; };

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
    if ((hi - lo) % width != 0) {
        err = "target '" + s.text + "': the selection must be a whole number of " + std::to_string(width) + "-byte words";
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
            for (int b = 0; b < 8; b++)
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
    switch (src.elem) {
    case 1: return src.type == TrsParamType::BOOL ? int64_t(p[0] != 0) : int64_t(static_cast<int8_t>(p[0]));
    case 2: { int16_t x; std::memcpy(&x, p, 2); return x; }
    case 4: { int32_t x; std::memcpy(&x, p, 4); return x; }
    default: { int64_t x; std::memcpy(&x, p, 8); return x; }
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
        if (!parseTargetSpec(specs[i], s, err) || !findSource(s, h, src, err) || !planSelection(s, src, p, err))
            return false;
        out.specs.push_back(s);
        addVariables(s, static_cast<int32_t>(i), src, p, out);
    }
    if (out.vars.empty()) { err = "No variables (give --target)."; return false; }
    return true;
}

bool buildVariables(const std::vector<std::string>& specs, const TrsFile& file,
                    const std::vector<int32_t>& traces, VariableSet& out, std::string& err) {
    if (!describeVariables(specs, file.header(), out, err)) return false;
    const size_t V = out.vars.size();
    out.classes.assign(traces.size() * V, kUnknownClass);
    std::vector<Source> srcs(out.specs.size());
    std::vector<Plan> plans(out.specs.size());
    for (size_t i = 0; i < out.specs.size(); i++) {
        findSource(out.specs[i], file.header(), srcs[i], err);
        planSelection(out.specs[i], srcs[i], plans[i], err);
    }
    for (size_t t = 0; t < traces.size(); t++) {
        const auto d = file.readData(traces[t]);
        uint16_t* row = out.classes.data() + t * V;
        size_t v = 0;
        for (size_t i = 0; i < out.specs.size(); i++) {
            const TargetSpec& s = out.specs[i];
            for (int64_t at : plans[i].at) {
                const bool have = at + std::max(plans[i].width, srcs[i].elem) <= static_cast<int64_t>(d.size());
                const uint8_t* p = have ? d.data() + at : nullptr;
                switch (s.kind) {
                case Kind::Bits:
                    for (int b = 0; b < 8; b++, v++) if (p) row[v] = (p[0] >> b) & 1;
                    continue;
                case Kind::Byte:  if (p) row[v] = p[0]; break;
                case Kind::LowK:  if (p) row[v] = static_cast<uint16_t>(p[0] & ((1 << s.k) - 1)); break;
                case Kind::Hw:    if (p) row[v] = static_cast<uint16_t>(popcount(p[0])); break;
                case Kind::Hw16:  if (p) row[v] = static_cast<uint16_t>(popcount(p[0] | (p[1] << 8))); break;
                case Kind::Hw32: {
                    if (p) { uint32_t w; std::memcpy(&w, p, 4); row[v] = static_cast<uint16_t>(popcount(w)); }
                    break;
                }
                case Kind::Value:
                    if (p) {
                        const int64_t x = readElement(p, srcs[i]);
                        if (x >= s.v_lo && x <= s.v_hi) row[v] = static_cast<uint16_t>(x - s.v_lo);
                    }
                    break;
                }
                v++;
            }
        }
    }
    return true;
}

}  // namespace ta
