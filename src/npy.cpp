#include "npy.h"

#include "trs_file.h"   // TrsParamType

#include <climits>
#include <cstdlib>
#include <cstring>

namespace {

// The value of `key` in the header dict: the text after "'key':" (or "\"key\":"),
// blanks skipped. npos if the key isn't there.
size_t valueOf(const std::string& hdr, const char* key) {
    for (const char q : {'\'', '"'}) {
        const std::string k = std::string(1, q) + key + q;
        size_t p = hdr.find(k);
        if (p == std::string::npos) continue;
        p = hdr.find(':', p + k.size());
        if (p == std::string::npos) return p;
        return hdr.find_first_not_of(" \t", p + 1);
    }
    return std::string::npos;
}

}  // namespace

bool parseNpyHeader(const uint8_t* buf, size_t n, NpyHeader& out, std::string& err) {
    out = NpyHeader{};
    if (n < 10 || std::memcmp(buf, "\x93NUMPY", 6) != 0) { err = "Not a NumPy (.npy) file."; return false; }
    const uint8_t major = buf[6];
    size_t start = 10;
    uint32_t len = static_cast<uint32_t>(buf[8]) | (static_cast<uint32_t>(buf[9]) << 8);
    if (major >= 2) {
        if (n < 12) { err = "Truncated NPY header."; return false; }
        len |= (static_cast<uint32_t>(buf[10]) << 16) | (static_cast<uint32_t>(buf[11]) << 24);
        start = 12;
    }
    if (start + len > n) { err = "Truncated NPY header."; return false; }
    const std::string hdr(reinterpret_cast<const char*>(buf + start), len);
    out.data_offset = start + len;

    // shape: the integers inside the parentheses
    const size_t sp = valueOf(hdr, "shape");
    const size_t rp = sp == std::string::npos || hdr[sp] != '(' ? std::string::npos : hdr.find(')', sp);
    if (rp == std::string::npos) { err = "Cannot parse the NPY shape."; return false; }
    const char* p = hdr.c_str() + sp + 1;
    const char* end = hdr.c_str() + rp;
    int64_t count = 1;
    while (p < end) {
        if (*p == ' ' || *p == ',' || *p == 'L') { p++; continue; }
        char* q = nullptr;
        const long long d = std::strtoll(p, &q, 10);
        if (q == p || d < 0 || (d > 0 && count > INT64_MAX / d)) { err = "Invalid NPY shape."; return false; }
        count *= d;
        out.shape.push_back(d);
        p = q;
    }

    const size_t fp = valueOf(hdr, "fortran_order");
    out.fortran_order = fp != std::string::npos && (hdr.compare(fp, 4, "True") == 0 || hdr.compare(fp, 4, "true") == 0);

    // dtype: the quoted string (a structured dtype has a list there)
    const size_t dp = valueOf(hdr, "descr");
    if (dp != std::string::npos && (hdr[dp] == '\'' || hdr[dp] == '"')) {
        const size_t close = hdr.find(hdr[dp], dp + 1);
        if (close != std::string::npos) out.descr = hdr.substr(dp + 1, close - dp - 1);
    }
    static const struct { const char* descr; int size; uint8_t type; } kDtypes[] = {
        {"|u1", 1, TrsParamType::BYTE},  {"|i1", 1, TrsParamType::BYTE},
        {"u1",  1, TrsParamType::BYTE},  {"i1",  1, TrsParamType::BYTE},
        {"<i1", 1, TrsParamType::BYTE},  {"<u1", 1, TrsParamType::BYTE},
        {"|b1", 1, TrsParamType::BOOL},
        {"<u2", 2, TrsParamType::SHORT}, {"<i2", 2, TrsParamType::SHORT},
        {"<u4", 4, TrsParamType::INT},   {"<i4", 4, TrsParamType::INT},
        {"<u8", 8, TrsParamType::LONG},  {"<i8", 8, TrsParamType::LONG},
        {"<f4", 4, TrsParamType::FLOAT}, {"<f8", 8, TrsParamType::DOUBLE},
    };
    for (const auto& d : kDtypes)
        if (out.descr == d.descr) {
            out.elem_size   = d.size;
            out.param_type  = d.type;
            out.is_float    = d.type == TrsParamType::FLOAT || d.type == TrsParamType::DOUBLE;
            out.is_unsigned = out.descr.find('u') != std::string::npos || out.descr == "|b1";
            break;
        }
    return true;
}

int64_t npyElementCount(const NpyHeader& h) {
    int64_t n = 1;
    for (int64_t d : h.shape) n *= d;
    return n;
}

int64_t npyValueAsInt64(const NpyHeader& h, const uint8_t* p) {
    if (h.is_float) return static_cast<int64_t>(npyValueAsDouble(h, p));
    switch (h.elem_size) {
    case 1: return h.is_unsigned ? p[0] : static_cast<int8_t>(p[0]);
    case 2: { uint16_t x; std::memcpy(&x, p, 2); return h.is_unsigned ? x : static_cast<int16_t>(x); }
    case 4: { uint32_t x; std::memcpy(&x, p, 4); return h.is_unsigned ? x : static_cast<int32_t>(x); }
    default: { int64_t x; std::memcpy(&x, p, 8); return x; }
    }
}

double npyValueAsDouble(const NpyHeader& h, const uint8_t* p) {
    if (h.param_type == TrsParamType::FLOAT) { float x; std::memcpy(&x, p, 4); return x; }
    if (h.param_type == TrsParamType::DOUBLE) { double x; std::memcpy(&x, p, 8); return x; }
    if (h.elem_size == 8 && h.is_unsigned) { uint64_t x; std::memcpy(&x, p, 8); return static_cast<double>(x); }
    return static_cast<double>(npyValueAsInt64(h, p));
}

std::vector<uint8_t> buildNpyHeader(const std::string& dtype, const std::vector<int64_t>& shape) {
    std::string dims;
    for (int64_t d : shape) dims += std::to_string(d) + ", ";
    if (shape.size() > 1) dims.resize(dims.size() - 2);   // a 1-D shape keeps its trailing comma
    else if (!shape.empty()) dims.resize(dims.size() - 1);
    std::string dict = "{'descr': '" + dtype + "', 'fortran_order': False, 'shape': (" + dims + "), }";
    // The prefix (magic, version, length) and the dict, ending in '\n', fill a
    // multiple of 64 bytes.
    const bool v2 = dict.size() + 1 + 10 > 0xFFFF;
    const size_t prefix = v2 ? 12 : 10;
    const size_t total = ((prefix + dict.size() + 1 + 63) / 64) * 64;
    const size_t len = total - prefix;
    dict.resize(len - 1, ' ');
    dict += '\n';
    std::vector<uint8_t> out = {0x93, 'N', 'U', 'M', 'P', 'Y', static_cast<uint8_t>(v2 ? 2 : 1), 0};
    for (size_t i = 0; i < prefix - 8; i++) out.push_back(static_cast<uint8_t>(len >> (8 * i)));
    out.insert(out.end(), dict.begin(), dict.end());
    return out;
}

std::vector<uint8_t> buildNpy(const std::string& dtype, const std::vector<int64_t>& shape,
                              const void* data, size_t data_bytes) {
    std::vector<uint8_t> out = buildNpyHeader(dtype, shape);
    const auto* d = static_cast<const uint8_t*>(data);
    out.reserve(out.size() + data_bytes);
    out.insert(out.end(), d, d + data_bytes);
    return out;
}
