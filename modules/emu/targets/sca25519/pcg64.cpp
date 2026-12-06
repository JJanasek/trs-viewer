#include "pcg64.h"

namespace emu::sca25519 {
namespace {

constexpr uint32_t kInitA = 0x43b0d7e5, kMultA = 0x931e8875;
constexpr uint32_t kInitB = 0x8b51f9dd, kMultB = 0x58f38ded;
constexpr uint32_t kMixL = 0xca01f9dd, kMixR = 0x4973f715;
constexpr int kPool = 4;

uint32_t mix(uint32_t x, uint32_t y)
{
    uint32_t r = kMixL * x - kMixR * y;
    return r ^ (r >> 16);
}

} // namespace

SeedSequence::SeedSequence(unsigned __int128 entropy)
{
    // _coerce_to_uint32_array: little-endian 32-bit words, [0] for 0
    std::vector<uint32_t> words;
    do {
        words.push_back(static_cast<uint32_t>(entropy));
        entropy >>= 32;
    } while (entropy);
    uint32_t hc = kInitA;
    auto hashmix = [&hc](uint32_t v) {
        v ^= hc;
        hc *= kMultA;
        v *= hc;
        return v ^ (v >> 16);
    };
    for (int i = 0; i < kPool; ++i)
        pool_[i] = hashmix(i < static_cast<int>(words.size()) ? words[i] : 0);
    for (int s = 0; s < kPool; ++s)
        for (int d = 0; d < kPool; ++d)
            if (s != d)
                pool_[d] = mix(pool_[d], hashmix(pool_[s]));
    for (size_t s = kPool; s < words.size(); ++s)
        for (int d = 0; d < kPool; ++d)
            pool_[d] = mix(pool_[d], hashmix(words[s]));
}

std::vector<uint32_t> SeedSequence::generateState(size_t n) const
{
    std::vector<uint32_t> out(n);
    uint32_t hc = kInitB;
    for (size_t i = 0; i < n; ++i) {
        uint32_t v = pool_[i % kPool];
        v ^= hc;
        hc *= kMultB;
        v *= hc;
        out[i] = v ^ (v >> 16);
    }
    return out;
}

namespace {
const unsigned __int128 kMult =
    (static_cast<unsigned __int128>(0x2360ED051FC65DA4ULL) << 64) | 0x4385DF649FCCF645ULL;
}

void Pcg64::step() { state_ = state_ * kMult + inc_; }

Pcg64::Pcg64(unsigned __int128 seed)
{
    const std::vector<uint32_t> w = SeedSequence(seed).generateState(8);
    uint64_t s[4];
    for (int k = 0; k < 4; ++k)
        s[k] = uint64_t(w[2 * k]) | (uint64_t(w[2 * k + 1]) << 32);
    const unsigned __int128 initstate = (static_cast<unsigned __int128>(s[0]) << 64) | s[1];
    const unsigned __int128 initseq = (static_cast<unsigned __int128>(s[2]) << 64) | s[3];
    state_ = 0;
    inc_ = (initseq << 1) | 1;
    step();
    state_ += initstate;
    step();
}

uint64_t Pcg64::next64()
{
    step();
    const uint64_t hi = static_cast<uint64_t>(state_ >> 64), lo = static_cast<uint64_t>(state_);
    const uint64_t x = hi ^ lo;
    const unsigned rot = static_cast<unsigned>(hi >> 58);
    return (x >> rot) | (x << ((64 - rot) & 63));
}

uint32_t Pcg64::next32()
{
    if (hasHalf_) {
        hasHalf_ = false;
        return half_;
    }
    const uint64_t v = next64();
    hasHalf_ = true;
    half_ = static_cast<uint32_t>(v >> 32);
    return static_cast<uint32_t>(v);
}

std::vector<uint8_t> Pcg64::bytes(size_t n)
{
    std::vector<uint8_t> out(n);
    uint32_t buf = 0;
    int left = 0;
    for (size_t i = 0; i < n; ++i) {
        if (left == 0) {
            buf = next32();
            left = 3;
        } else {
            buf >>= 8;
            --left;
        }
        out[i] = static_cast<uint8_t>(buf);
    }
    return out;
}

} // namespace emu::sca25519
