#include "label_def.h"
#include "npy.h"

#include <algorithm>
#include <cstring>

namespace {

size_t bytesForBits(int bits) {
    return bits <= 8 ? 1 : bits <= 16 ? 2 : bits <= 32 ? 4 : 8;
}
size_t bytesForBytes(int n) {
    return n <= 1 ? 1 : n == 2 ? 2 : n <= 4 ? 4 : 8;
}

// cnt bytes from data[off], in the given byte order; as many as there are.
uint64_t readInt(const std::vector<uint8_t>& data, int off, int cnt, bool big_endian) {
    const int n = std::min({cnt, static_cast<int>(data.size()) - off, 8});
    if (n <= 0) return 0;
    uint64_t v = 0;
    if (big_endian) for (int i = 0; i < n; i++)      v = (v << 8) | data[static_cast<size_t>(off + i)];
    else            for (int i = n - 1; i >= 0; i--) v = (v << 8) | data[static_cast<size_t>(off + i)];
    return v;
}

}  // namespace

uint64_t LabelDef::compute(const std::vector<uint8_t>& data) const {
    const int avail = static_cast<int>(data.size());
    if (byte_off < 0 || byte_off >= avail) return 0;
    switch (type) {
    case Bit:
        return (data[static_cast<size_t>(byte_off)] >> bit_lo) & 1u;
    case HammingWeight: {
        const int cnt = std::min(byte_cnt, avail - byte_off);
        uint64_t hw = 0;
        for (int i = 0; i < cnt; i++)
            hw += static_cast<uint64_t>(__builtin_popcount(data[static_cast<size_t>(byte_off + i)]));
        return hw;
    }
    case BitRange: {
        const uint64_t v = readInt(data, byte_off, byte_cnt, big_end);
        const int width = bit_hi - bit_lo + 1;
        const uint64_t mask = width >= 64 ? ~0ULL : ((1ULL << width) - 1);
        return (v >> bit_lo) & mask;
    }
    case RawValue:
        return readInt(data, byte_off, byte_cnt, big_end);
    }
    return 0;
}

size_t LabelDef::elemSize() const {
    switch (type) {
    case HammingWeight: case Bit: return 1;
    case BitRange: return bytesForBits(bit_hi - bit_lo + 1);
    case RawValue: return bytesForBytes(byte_cnt);
    }
    return 1;
}

std::string LabelDef::dtype() const {
    switch (elemSize()) {
    case 1:  return "|u1";
    case 2:  return "<u2";
    case 4:  return "<u4";
    default: return "<u8";
    }
}

QString LabelDef::summary() const {
    switch (type) {
    case RawValue:
        return QString("[raw %1B %2] %3  @  byte %4")
            .arg(byte_cnt).arg(big_end ? "BE" : "LE").arg(name).arg(byte_off);
    case HammingWeight:
        return QString("[HW %1B] %2  @  byte %3").arg(byte_cnt).arg(name).arg(byte_off);
    case Bit:
        return QString("[bit%1] %2  @  byte %3").arg(bit_lo).arg(name).arg(byte_off);
    case BitRange:
        return QString("[bits %1:%2, %3B %4] %5  @  byte %6")
            .arg(bit_hi).arg(bit_lo).arg(byte_cnt).arg(big_end ? "BE" : "LE").arg(name).arg(byte_off);
    }
    return name;
}

std::vector<uint8_t> labelColumnNpy(const LabelDef& def, const std::vector<uint64_t>& values) {
    const size_t es = def.elemSize();
    std::vector<uint8_t> buf(values.size() * es);
    for (size_t i = 0; i < values.size(); i++) {
        // Little-endian: the low es bytes of the value.
        for (size_t b = 0; b < es; b++) buf[i * es + b] = static_cast<uint8_t>(values[i] >> (8 * b));
    }
    return buildNpy(def.dtype(), {static_cast<int64_t>(values.size())}, buf.data(), buf.size());
}
