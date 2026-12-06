// numpy's default_rng(seed) for the capture host's draws, bit for bit:
// SeedSequence (hash mixing of the seed's 32-bit words), PCG64 (XSL-RR
// 128/64, numpy's default bit generator) with its persistent next32
// half-word, and Generator.integers(0, 256, n, dtype=uint8).
#pragma once

#include <cstdint>
#include <vector>

namespace emu::sca25519 {

// SeedSequence(entropy).generate_state(nWords, uint32); pool() is the mixed
// pool (pool_size 4).
class SeedSequence {
public:
    explicit SeedSequence(unsigned __int128 entropy);
    const uint32_t* pool() const { return pool_; }
    std::vector<uint32_t> generateState(size_t nWords) const;

private:
    uint32_t pool_[4] = {};
};

class Pcg64 {
public:
    // PCG64(SeedSequence(seed)), as default_rng(seed) builds it
    explicit Pcg64(unsigned __int128 seed);
    unsigned __int128 state() const { return state_; }
    unsigned __int128 inc() const { return inc_; }
    uint64_t next64();
    // numpy's next_uint32: the high half of a 64-bit draw is kept for the
    // next call, across integers() calls
    uint32_t next32();
    // rng.integers(0, 256, n, dtype=np.uint8): one 32-bit draw per 4 bytes,
    // low byte first; the rest of the last word is discarded
    std::vector<uint8_t> bytes(size_t n);

private:
    void step();
    unsigned __int128 state_ = 0, inc_ = 0;
    bool hasHalf_ = false;
    uint32_t half_ = 0;
};

} // namespace emu::sca25519
