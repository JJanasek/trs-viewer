#include "x25519_host.h"

#include <mutex>

namespace emu::sca25519 {

const char* const kX25519HostSha256 = "493753a062e0c8bfd0ffbc27b92b1da96172710a802702fe2c3db17bb3a7fca8";

namespace {

using u128 = unsigned __int128;

// p = 2^255 - 19
constexpr U256 kP = {0xFFFFFFFFFFFFFFEDULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL};
// L = 2^252 + 27742317777372353535851937790883648493
constexpr U256 kL = {0x5812631A5CF5D3EDULL, 0x14DEF9DEA2F79CD6ULL, 0x0000000000000000ULL, 0x1000000000000000ULL};

bool geq(const U256& a, const U256& b)
{
    for (int i = 3; i >= 0; --i)
        if (a[i] != b[i])
            return a[i] > b[i];
    return true;
}

bool isZero(const U256& a) { return !(a[0] | a[1] | a[2] | a[3]); }

// a - b (mod 2^256), borrow out
uint64_t subTo(U256& r, const U256& a, const U256& b)
{
    uint64_t borrow = 0;
    for (int i = 0; i < 4; ++i) {
        const u128 d = u128(a[i]) - b[i] - borrow;
        r[i] = static_cast<uint64_t>(d);
        borrow = (d >> 64) ? 1 : 0;
    }
    return borrow;
}

uint64_t addTo(U256& r, const U256& a, const U256& b)
{
    uint64_t carry = 0;
    for (int i = 0; i < 4; ++i) {
        const u128 s = u128(a[i]) + b[i] + carry;
        r[i] = static_cast<uint64_t>(s);
        carry = static_cast<uint64_t>(s >> 64);
    }
    return carry;
}

void mul512(const U256& a, const U256& b, uint64_t out[8])
{
    for (int i = 0; i < 8; ++i)
        out[i] = 0;
    for (int i = 0; i < 4; ++i) {
        uint64_t carry = 0;
        for (int j = 0; j < 4; ++j) {
            const u128 t = u128(a[i]) * b[j] + out[i + j] + carry;
            out[i + j] = static_cast<uint64_t>(t);
            carry = static_cast<uint64_t>(t >> 64);
        }
        out[i + 4] = carry;
    }
}

// x (n limbs) mod m, bit by bit (m < 2^255)
U256 reduce(const uint64_t* x, int n, const U256& m)
{
    U256 r{};
    for (int i = n * 64 - 1; i >= 0; --i) {
        const uint64_t top = r[3] >> 63;
        r[3] = (r[3] << 1) | (r[2] >> 63);
        r[2] = (r[2] << 1) | (r[1] >> 63);
        r[1] = (r[1] << 1) | (r[0] >> 63);
        r[0] = (r[0] << 1) | ((x[i / 64] >> (i % 64)) & 1);
        if (top || geq(r, m))
            subTo(r, r, m);
    }
    return r;
}

// ---- mod p -------------------------------------------------------------
U256 canonP(U256 v)
{
    while (geq(v, kP))
        subTo(v, v, kP);
    return v;
}

U256 addP(const U256& a, const U256& b)
{
    U256 r;
    if (addTo(r, a, b)) {
        // r + 2^256 = r + 38 (mod p)
        const U256 k38 = {38, 0, 0, 0};
        addTo(r, r, k38);
    }
    return canonP(r);
}

U256 subP(const U256& a, const U256& b)
{
    U256 r;
    if (subTo(r, a, b))
        addTo(r, r, kP);   // wraps back below 2^256
    return canonP(r);
}

U256 mulP(const U256& a, const U256& b)
{
    uint64_t t[8];
    mul512(a, b, t);
    // lo + 38 * hi
    U256 r;
    uint64_t carry = 0;
    for (int i = 0; i < 4; ++i) {
        const u128 s = u128(t[i + 4]) * 38 + t[i] + carry;
        r[i] = static_cast<uint64_t>(s);
        carry = static_cast<uint64_t>(s >> 64);
    }
    // fold the carry (< 39) once more, then propagate
    u128 s = u128(carry) * 38 + r[0];
    r[0] = static_cast<uint64_t>(s);
    uint64_t c = static_cast<uint64_t>(s >> 64);
    for (int i = 1; i < 4 && c; ++i) {
        s = u128(r[i]) + c;
        r[i] = static_cast<uint64_t>(s);
        c = static_cast<uint64_t>(s >> 64);
    }
    if (c) {
        const U256 k38 = {38, 0, 0, 0};
        addTo(r, r, k38);
    }
    return canonP(r);
}

U256 small(uint64_t v) { return {v, 0, 0, 0}; }

U256 powMod(const U256& base, const U256& e, U256 (*mul)(const U256&, const U256&))
{
    U256 r = small(1), b = base;
    for (int i = 0; i < 256; ++i) {
        if ((e[i / 64] >> (i % 64)) & 1)
            r = mul(r, b);
        b = mul(b, b);
    }
    return r;
}

U256 invP(const U256& x)
{
    U256 e = kP;
    e[0] -= 2;
    return powMod(x, e, mulP);
}

const U256 kA = small(486662);

Point pointDouble(const Point& p)
{
    if (p.inf)
        return p;
    if (isZero(p.y))
        return Point{};
    // lam = (3x^2 + 2Ax + 1) / (2y)
    const U256 xx = mulP(p.x, p.x);
    U256 num = addP(addP(mulP(small(3), xx), mulP(mulP(small(2), kA), p.x)), small(1));
    const U256 lam = mulP(num, invP(addP(p.y, p.y)));
    Point r;
    r.inf = false;
    r.x = subP(subP(mulP(lam, lam), kA), addP(p.x, p.x));
    r.y = subP(mulP(lam, subP(p.x, r.x)), p.y);
    return r;
}

Point pointAdd(const Point& a, const Point& b)
{
    if (a.inf)
        return b;
    if (b.inf)
        return a;
    if (a.x == b.x) {
        if (isZero(addP(a.y, b.y)))
            return Point{};
        return pointDouble(a);
    }
    const U256 lam = mulP(subP(b.y, a.y), invP(subP(b.x, a.x)));
    Point r;
    r.inf = false;
    r.x = subP(subP(subP(mulP(lam, lam), kA), a.x), b.x);
    r.y = subP(mulP(lam, subP(a.x, r.x)), a.y);
    return r;
}

const std::vector<Point>& baseTable()
{
    static std::vector<Point> tab;
    static std::once_flag once;
    std::call_once(once, [] {
        Point pt;
        pt.inf = false;
        pt.x = small(9);
        // 14781619447589544791020593568409986887264606134616475288964881837755586237401
        pt.y = {0x29E9C5A27ECED3D9ULL, 0x923D4D7E6D7C61B2ULL, 0xE01EDD2C7748D14CULL, 0x20AE19A1B8A086B4ULL};
        tab.reserve(256);
        for (int i = 0; i < 256; ++i) {
            tab.push_back(pt);
            pt = pointDouble(pt);
        }
    });
    return tab;
}

} // namespace

U256 u256FromLe(const uint8_t* p, size_t n)
{
    U256 r{};
    for (size_t i = 0; i < n && i < 32; ++i)
        r[i / 8] |= uint64_t(p[i]) << (8 * (i % 8));
    return r;
}

std::vector<uint8_t> int2le(const U256& x)
{
    std::vector<uint8_t> o(32);
    for (size_t i = 0; i < 32; ++i)
        o[i] = static_cast<uint8_t>(x[i / 8] >> (8 * (i % 8)));
    return o;
}

U256 modL(const U256& x) { return reduce(x.data(), 4, kL); }

U256 mulModL(const U256& a, const U256& b)
{
    uint64_t t[8];
    mul512(a, b, t);
    return reduce(t, 8, kL);
}

U256 invModL(const U256& a)
{
    U256 e = kL;
    e[0] -= 2;
    return powMod(modL(a), e, mulModL);
}

Point pointMulBase(const U256& k0)
{
    const std::vector<Point>& tab = baseTable();
    U256 k = modL(k0);
    Point res;
    for (int i = 0; i < 256; ++i)
        if ((k[i / 64] >> (i % 64)) & 1)
            res = pointAdd(res, tab[i]);
    return res;
}

std::vector<uint8_t> StaticKey::deviceBytes() const
{
    std::vector<uint8_t> o;
    o.reserve(256);
    for (const U256* w : {&Rx, &Ry, (const U256*)nullptr, &Sx, &Sy, (const U256*)nullptr, &staticKey, &b}) {
        const std::vector<uint8_t> v = int2le(w ? *w : small(1));
        o.insert(o.end(), v.begin(), v.end());
    }
    return o;
}

StaticKey genStaticKey(Pcg64& rng)
{
    StaticKey k;
    std::vector<uint8_t> r = rng.bytes(32);
    U256 k1 = u256FromLe(r.data(), 32);
    // clamp: &= ~7, &= 2^255 - 1, |= 2^254
    k1[0] &= ~uint64_t(7);
    k1[3] &= 0x7FFFFFFFFFFFFFFFULL;
    k1[3] |= 0x4000000000000000ULL;
    k.k1 = k1;
    for (int i = 0; i < 4; ++i)
        k.k2[i] = (k1[i] >> 3) | (i < 3 ? k1[i + 1] << 61 : 0);
    do {
        r = rng.bytes(8);
        k.b = u256FromLe(r.data(), 8);
    } while (isZero(k.b));
    k.staticKey = mulModL(k.k2, invModL(k.b));
    r = rng.bytes(16);
    U256 s = modL(u256FromLe(r.data(), 16));
    if (isZero(s))
        s = small(1);
    const Point R = pointMulBase(s);
    const Point S = pointMulBase(mulModL(k1, s));
    k.Rx = R.x;
    k.Ry = R.y;
    k.Sx = S.x;
    k.Sy = S.y;
    return k;
}

std::vector<uint8_t> drawPoint(Pcg64& rng)
{
    const std::vector<uint8_t> r = rng.bytes(32);
    U256 m = modL(u256FromLe(r.data(), 32));
    if (isZero(m))
        m = small(1);
    return int2le(pointMulBase(m).x);
}

} // namespace emu::sca25519
