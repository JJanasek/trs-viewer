// The capture host's key and point generation (pico_capture/x25519_host.py,
// sha256 493753a0...fca8), natively: affine Montgomery-curve arithmetic
// mod p = 2^255 - 19 with Fermat inverses, scalars mod L, gen_static_key()
// and the 256-byte device blob, and the random point draw of the capture
// scripts. Fixed-width integers, no GMP. Only used when the host file found
// at run time has exactly that sha256 (kX25519HostSha256).
#pragma once

#include "pcg64.h"

#include <array>
#include <cstdint>
#include <vector>

namespace emu::sca25519 {

extern const char* const kX25519HostSha256;

// 256-bit unsigned, little-endian 64-bit limbs
using U256 = std::array<uint64_t, 4>;

U256 u256FromLe(const uint8_t* p, size_t n);        // int.from_bytes(b, "little"), n <= 32
std::vector<uint8_t> int2le(const U256& x);          // 32 bytes
U256 modL(const U256& x);                            // x % L
U256 mulModL(const U256& a, const U256& b);          // a * b % L
U256 invModL(const U256& a);                         // pow(a, -1, L) (L is prime)

struct Point {
    bool inf = true;
    U256 x{}, y{};
};
Point pointMulBase(const U256& k);                   // point_mul_base(k)

struct StaticKey {
    U256 k1{}, k2{}, b{}, staticKey{}, Rx{}, Ry{}, Sx{}, Sy{};
    std::vector<uint8_t> deviceBytes() const;        // to_device_bytes(): 256 bytes
};

// gen_static_key(rng=lambda n: bytes(rng.integers(0, 256, n, dtype=uint8)))
StaticKey genStaticKey(Pcg64& rng);
// the capture scripts' point draw: m = LE(rnd(32)) % L; int2le(point_mul_base(m or 1).x)
std::vector<uint8_t> drawPoint(Pcg64& rng);

} // namespace emu::sca25519
