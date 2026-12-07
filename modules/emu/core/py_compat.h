// Python semantics the port has to reproduce exactly (numeric parts).
//
// sca-sim-trace parses its command line with Python built-ins, so the native
// front door must accept and reject exactly the same strings: int(x, 0),
// bytes.fromhex, str.isdigit. bisect_right and the bit helpers are here so
// that every module uses the same definition.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace emu::py {

// int(s, 0): optional surrounding whitespace, optional sign, a 0x/0o/0b
// prefix (any case) or a decimal literal without a leading zero ("0", "00"
// are fine, "062" is not), single underscores between digits (also right
// after the prefix). nullopt on anything Python rejects, and on values that
// do not fit an __int128 (Python would accept those; the port reports them).
std::optional<__int128> intBase0(std::string_view s);

// int(s, 0) without a size limit: the same syntax as intBase0, the value as
// a sign and a little-endian magnitude (no trailing zero bytes; zero is
// {false, {}}). toBytes(n) is (v & ((1 << 8n) - 1)).to_bytes(n, "little").
struct BigInt {
    bool neg = false;
    std::vector<uint8_t> mag;
    std::vector<uint8_t> toBytes(size_t n) const;
};
std::optional<BigInt> intBase0Big(std::string_view s);

// int(s) for base 10 (used for --buf counts, sizes): same whitespace, sign
// and underscore rules, digits only.
std::optional<__int128> intBase10(std::string_view s);

// Python's ValueError text for int(s, 0): "invalid literal for int() with
// base 0: 's'" (repr quoting as Python does for plain ASCII).
std::string intBase0Error(std::string_view s);

// bytes.fromhex(s): pairs of hex digits, ASCII whitespace allowed between
// pairs (not inside one). nullopt on error.
std::optional<std::vector<uint8_t>> bytesFromHex(std::string_view s);

// str.isdigit() for ASCII text: non-empty and every character 0-9.
bool isDigit(std::string_view s);

// Python repr() of a str that is plain printable ASCII-or-not: single
// quotes unless the text contains ' and no ", backslash escapes for \\, the
// quote, \n \r \t and other control characters (\xNN). Non-ASCII bytes are
// passed through (UTF-8 text prints as itself in Python).
std::string repr(std::string_view s);

// int.bit_length() of an unsigned value.
int bitLength(uint64_t v);

// popcount of the low 32 bits (numpy's bit counting on uint32 values).
int popcount32(uint32_t v);

// bisect.bisect_right(a, x) over a sorted vector.
template <typename T, typename K>
size_t bisectRight(const std::vector<T>& a, const K& x)
{
    size_t lo = 0, hi = a.size();
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (x < a[mid])
            hi = mid;
        else
            lo = mid + 1;
    }
    return lo;
}

// Decimal text of an __int128 (str(int)).
std::string toString(__int128 v);


// bytes.decode("utf-8", errors="replace"): valid UTF-8 passes, every
// maximal invalid subpart becomes U+FFFD (as CPython's decoder does).
std::string utf8Replace(std::string_view bytes);

// os.path.join(a, b) for POSIX paths (no normalisation): b if it is
// absolute, else a + "/" + b ("/" not doubled when a ends with one; a
// empty gives b).
std::string pathJoin(std::string_view a, std::string_view b);

// str(pathlib.PurePosixPath(p)): "//" collapsed (a leading exactly-two
// slashes kept), "." parts and a trailing "/" dropped, ".." kept, "" -> ".".
std::string pathlibNormalize(std::string_view p);

// Path(p).resolve() (strict=False): realpath of the longest existing
// prefix, the rest appended and normalised; relative paths against the cwd.
std::string resolvePath(const std::string& p);

} // namespace emu::py
