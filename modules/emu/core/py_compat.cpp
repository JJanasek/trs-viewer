#include "py_compat.h"

#include <cstdio>

namespace emu::py {
namespace {

bool isSpace(char c)
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

std::string_view strip(std::string_view s)
{
    while (!s.empty() && isSpace(s.front()))
        s.remove_prefix(1);
    while (!s.empty() && isSpace(s.back()))
        s.remove_suffix(1);
    return s;
}

int digitValue(char c)
{
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'a' && c <= 'z')
        return c - 'a' + 10;
    if (c >= 'A' && c <= 'Z')
        return c - 'A' + 10;
    return 99;
}

// A literal int() accepts: sign, base and the digit values in order.
struct Literal {
    bool neg = false;
    int base = 10;
    std::vector<uint8_t> digits;
};

// Digits in `base` with single underscores between them; `leadingUnderscore`
// allows one underscore before the first digit (after a 0x/0o/0b prefix).
bool digits(std::string_view s, int base, bool leadingUnderscore, std::vector<uint8_t>& out)
{
    out.clear();
    if (s.empty())
        return false;
    bool prevUnderscore = false;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '_') {
            if (prevUnderscore || (out.empty() && !(leadingUnderscore && i == 0)))
                return false;
            prevUnderscore = true;
            continue;
        }
        const int d = digitValue(c);
        if (d >= base)
            return false;
        out.push_back(static_cast<uint8_t>(d));
        prevUnderscore = false;
    }
    return !prevUnderscore && !out.empty();
}

std::optional<Literal> literal(std::string_view s, bool base0)
{
    s = strip(s);
    Literal lit;
    if (!s.empty() && (s.front() == '+' || s.front() == '-')) {
        lit.neg = s.front() == '-';
        s.remove_prefix(1);
    }
    if (base0 && s.size() >= 2 && s[0] == '0'
        && (s[1] == 'x' || s[1] == 'X' || s[1] == 'o' || s[1] == 'O' || s[1] == 'b' || s[1] == 'B')) {
        const char p = static_cast<char>(s[1] | 0x20);
        lit.base = p == 'x' ? 16 : p == 'o' ? 8 : 2;
        if (!digits(s.substr(2), lit.base, true, lit.digits))
            return std::nullopt;
    } else {
        if (!digits(s, 10, false, lit.digits))
            return std::nullopt;
        // base 0: a decimal literal may not start with 0 unless it is all
        // zeros ("0", "00", "0_0")
        if (base0 && lit.digits.front() == 0)
            for (uint8_t d : lit.digits)
                if (d != 0)
                    return std::nullopt;
    }
    return lit;
}

std::optional<__int128> signed_(std::string_view s, bool base0)
{
    const auto lit = literal(s, base0);
    if (!lit)
        return std::nullopt;
    unsigned __int128 v = 0;
    const unsigned __int128 limit = ~static_cast<unsigned __int128>(0) >> 1;
    const unsigned base = static_cast<unsigned>(lit->base);
    for (uint8_t d : lit->digits) {
        if (v > (limit - d) / base)
            return std::nullopt;            // too big for the port
        v = v * base + d;
    }
    return lit->neg ? -static_cast<__int128>(v) : static_cast<__int128>(v);
}

} // namespace

std::optional<__int128> intBase0(std::string_view s)
{
    return signed_(s, true);
}

std::optional<__int128> intBase10(std::string_view s)
{
    return signed_(s, false);
}

std::optional<BigInt> intBase0Big(std::string_view s)
{
    const auto lit = literal(s, true);
    if (!lit)
        return std::nullopt;
    BigInt r;
    r.neg = lit->neg;
    const unsigned base = static_cast<unsigned>(lit->base);
    for (uint8_t d : lit->digits) {
        unsigned carry = d;                 // mag = mag * base + d
        for (uint8_t& b : r.mag) {
            const unsigned t = b * base + carry;
            b = static_cast<uint8_t>(t & 0xFF);
            carry = t >> 8;
        }
        while (carry) {
            r.mag.push_back(static_cast<uint8_t>(carry & 0xFF));
            carry >>= 8;
        }
    }
    while (!r.mag.empty() && r.mag.back() == 0)
        r.mag.pop_back();
    if (r.mag.empty())
        r.neg = false;                      // -0 == 0
    return r;
}

std::vector<uint8_t> BigInt::toBytes(size_t n) const
{
    std::vector<uint8_t> out(n, 0);
    for (size_t i = 0; i < n && i < mag.size(); ++i)
        out[i] = mag[i];
    if (neg) {                              // two's complement mod 2^(8n)
        unsigned carry = 1;
        for (uint8_t& b : out) {
            const unsigned t = static_cast<uint8_t>(~b) + carry;
            b = static_cast<uint8_t>(t & 0xFF);
            carry = t >> 8;
        }
    }
    return out;
}

std::string intBase0Error(std::string_view s)
{
    return "invalid literal for int() with base 0: " + repr(s);
}

std::optional<std::vector<uint8_t>> bytesFromHex(std::string_view s)
{
    std::vector<uint8_t> out;
    size_t i = 0;
    while (i < s.size()) {
        if (isSpace(s[i])) {
            ++i;
            continue;
        }
        if (i + 1 >= s.size())
            return std::nullopt;
        const int hi = digitValue(s[i]), lo = digitValue(s[i + 1]);
        if (hi >= 16 || lo >= 16)
            return std::nullopt;
        out.push_back(static_cast<uint8_t>(hi * 16 + lo));
        i += 2;
    }
    return out;
}

bool isDigit(std::string_view s)
{
    if (s.empty())
        return false;
    for (char c : s)
        if (c < '0' || c > '9')
            return false;
    return true;
}

std::string repr(std::string_view s)
{
    const bool dq = s.find('\'') != std::string_view::npos && s.find('"') == std::string_view::npos;
    const char q = dq ? '"' : '\'';
    std::string out(1, q);
    for (char ch : s) {
        const auto c = static_cast<unsigned char>(ch);
        if (ch == q || ch == '\\') {
            out += '\\';
            out += ch;
        } else if (ch == '\n') {
            out += "\\n";
        } else if (ch == '\r') {
            out += "\\r";
        } else if (ch == '\t') {
            out += "\\t";
        } else if (c < 0x20 || c == 0x7f) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\x%02x", c);
            out += buf;
        } else {
            out += ch;
        }
    }
    out += q;
    return out;
}

int bitLength(uint64_t v)
{
    return v ? 64 - __builtin_clzll(v) : 0;
}

int popcount32(uint32_t v)
{
    return __builtin_popcount(v);
}

std::string toString(__int128 v)
{
    if (v == 0)
        return "0";
    const bool neg = v < 0;
    unsigned __int128 m = neg ? -static_cast<unsigned __int128>(v) : static_cast<unsigned __int128>(v);
    std::string s;
    while (m) {
        s.insert(s.begin(), static_cast<char>('0' + static_cast<int>(m % 10)));
        m /= 10;
    }
    return neg ? "-" + s : s;
}

} // namespace emu::py

#include <climits>
#include <cstdlib>
#include <unistd.h>

namespace emu::py {

std::string utf8Replace(std::string_view s)
{
    static const char kRep[] = "\xEF\xBF\xBD";
    std::string o;
    o.reserve(s.size());
    size_t i = 0;
    const size_t n = s.size();
    auto u = [&](size_t k) { return static_cast<unsigned char>(s[k]); };
    while (i < n) {
        const unsigned char c = u(i);
        if (c < 0x80) {
            o += static_cast<char>(c);
            ++i;
            continue;
        }
        int need;
        unsigned char lo = 0x80, hi = 0xBF;
        if (c >= 0xC2 && c <= 0xDF) {
            need = 1;
        } else if (c >= 0xE0 && c <= 0xEF) {
            need = 2;
            if (c == 0xE0) lo = 0xA0;
            if (c == 0xED) hi = 0x9F;
        } else if (c >= 0xF0 && c <= 0xF4) {
            need = 3;
            if (c == 0xF0) lo = 0x90;
            if (c == 0xF4) hi = 0x8F;
        } else {
            o += kRep;
            ++i;
            continue;
        }
        size_t k = 1;
        bool ok = true;
        for (; k <= static_cast<size_t>(need); ++k) {
            if (i + k >= n) { ok = false; break; }
            const unsigned char d = u(i + k);
            const unsigned char l = k == 1 ? lo : 0x80, h = k == 1 ? hi : 0xBF;
            if (d < l || d > h) { ok = false; break; }
        }
        if (ok) {
            o.append(s.data() + i, need + 1);
            i += need + 1;
        } else {
            o += kRep;     // the valid prefix (at least the lead byte) as one
            i += k;
        }
    }
    return o;
}

std::string pathJoin(std::string_view a, std::string_view b)
{
    if (!b.empty() && b.front() == '/')
        return std::string(b);
    if (a.empty() || a.back() == '/')
        return std::string(a) + std::string(b);
    return std::string(a) + "/" + std::string(b);
}

std::string pathlibNormalize(std::string_view p)
{
    std::string root;
    if (!p.empty() && p[0] == '/')
        root = (p.size() >= 2 && p[1] == '/' && (p.size() < 3 || p[2] != '/')) ? "//" : "/";
    std::string o = root;
    size_t i = 0;
    bool first = true;
    while (i <= p.size()) {
        size_t j = p.find('/', i);
        if (j == std::string_view::npos)
            j = p.size();
        std::string_view part = p.substr(i, j - i);
        if (!part.empty() && part != ".") {
            if (!first)
                o += '/';
            o += part;
            first = false;
        }
        i = j + 1;
    }
    if (o.empty())
        return ".";
    return o;
}

std::string resolvePath(const std::string& p)
{
    std::string abs = p;
    if (abs.empty() || abs[0] != '/') {
        char buf[PATH_MAX];
        if (getcwd(buf, sizeof(buf)))
            abs = pathJoin(buf, p);
    }
    if (char* r = realpath(abs.c_str(), nullptr)) {
        std::string out = r;
        std::free(r);
        return out;
    }
    // the longest existing prefix, then the rest
    std::string norm = pathlibNormalize(abs);
    size_t cut = norm.size();
    while (true) {
        cut = norm.rfind('/', cut - 1);
        if (cut == std::string::npos || cut == 0)
            break;
        const std::string head = norm.substr(0, cut);
        if (char* r = realpath(head.c_str(), nullptr)) {
            std::string out = r;
            std::free(r);
            return pathlibNormalize(out + norm.substr(cut));
        }
    }
    return norm;
}

} // namespace emu::py
