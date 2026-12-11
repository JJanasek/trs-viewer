#include "cpa_model.h"

#include <cstdio>
#include <cstdlib>
#include <sstream>

namespace cpa {

const uint8_t kAesSbox[256] = {
    0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
    0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
    0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
    0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
    0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
    0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
    0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
    0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
    0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
    0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
    0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
    0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
    0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
    0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
    0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
    0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16};

namespace {

int hw8(unsigned v) { return __builtin_popcount(v & 0xFFu); }

uint8_t bitMask(int lo, int hi) {
    unsigned m = 0;
    for (int b = lo; b < hi; b++) m |= 1u << b;
    return static_cast<uint8_t>(m);
}

// The byte's number as the row names show it: within the label, or the data's own.
int shownByte(const ModelSpec& s, int abs_byte) { return s.is_label ? abs_byte - s.offset : abs_byte; }

}  // namespace

bool parseBits(const std::string& text, int& lo, int& hi, std::string& err) {
    std::string t;
    for (char c : text)
        if (c != ' ') t += c;
    if (t.empty() || t == "all") {
        lo = 0;
        hi = 8;
        return true;
    }
    auto num = [&](const std::string& s, int& v) {
        if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos) return false;
        v = std::atoi(s.c_str());
        return true;
    };
    const size_t colon = t.find(':');
    bool ok;
    if (colon == std::string::npos) {
        ok = num(t, lo);
        hi = lo + 1;
    } else {
        ok = num(t.substr(0, colon), lo) && num(t.substr(colon + 1), hi);
    }
    if (!ok || lo < 0 || hi > 8 || lo >= hi) {
        err = "Bits: a bit 0–7 (\"5\"), a range \"lo:hi\" (\"0:4\" = bits 0 to 3), or empty for all 8.";
        return false;
    }
    return true;
}

bool buildRows(const ModelSpec& s, int data_length, std::vector<Row>& rows, std::string& err) {
    rows.clear();
    if (s.length <= 0 || s.offset < 0 || s.offset + s.length > data_length) {
        err = "The data [" + std::to_string(s.offset) + ", " + std::to_string(s.offset + s.length) +
              ") doesn't fit the traces' " + std::to_string(data_length) + " data bytes.";
        return false;
    }
    if (s.byte_lo < 0 || s.byte_hi > s.length || s.byte_lo >= s.byte_hi) {
        err = "The bytes to use must be within the data's " + std::to_string(s.length) + " bytes.";
        return false;
    }
    if (s.bit_lo < 0 || s.bit_hi > 8 || s.bit_lo >= s.bit_hi) {
        err = "The bits must be within 0–7.";
        return false;
    }
    if (s.unit == ModelSpec::Unit::HwAll && s.guess != ModelSpec::Guess::None) {
        err = "A key guess works on one byte at a time: pick value, Hamming weight or bits.";
        return false;
    }
    const int keys = s.guess == ModelSpec::Guess::None ? 1 : 256;
    auto add = [&](int byte, int bit) {
        for (int k = 0; k < keys; k++) rows.push_back({byte, bit, keys == 1 ? -1 : k});
    };
    if (s.unit == ModelSpec::Unit::HwAll) {
        rows.push_back({s.offset + s.byte_lo, -1, -1});
        return true;
    }
    for (int b = s.byte_lo; b < s.byte_hi; b++) {
        if (s.unit == ModelSpec::Unit::Bits)
            for (int bit = s.bit_lo; bit < s.bit_hi; bit++) add(s.offset + b, bit);
        else
            add(s.offset + b, -1);
    }
    return true;
}

std::string rowName(const ModelSpec& s, const Row& r) {
    std::ostringstream o;
    if (s.unit == ModelSpec::Unit::HwAll) {
        o << "HW " << s.name << "[" << shownByte(s, s.offset + s.byte_lo) << ":"
          << shownByte(s, s.offset + s.byte_hi) << "]";
        if (s.bit_lo != 0 || s.bit_hi != 8) o << " bits " << s.bit_lo << ":" << s.bit_hi;
        return o.str();
    }
    const int sb = shownByte(s, r.byte);
    if (s.unit == ModelSpec::Unit::Hw) o << "HW ";
    if (s.guess == ModelSpec::Guess::AesSbox) o << "S(";
    if (r.bit >= 0 && s.is_label && s.guess == ModelSpec::Guess::None)
        o << s.name << ".b" << 8 * sb + r.bit;   // the label's bit, as POI and trs-cli name it
    else
        o << s.name << "[" << sb << "]";
    if (s.guess != ModelSpec::Guess::None) o << (s.guess == ModelSpec::Guess::AesSbox ? "⊕k)" : "⊕k");
    if (r.bit >= 0 && !(s.is_label && s.guess == ModelSpec::Guess::None)) o << ".b" << r.bit;
    if (r.key >= 0) {
        char k[16];
        std::snprintf(k, sizeof k, "0x%02X", static_cast<unsigned>(r.key) & 0xFFu);
        o << " k=" << k;
    }
    return o.str();
}

void leakage(const ModelSpec& s, const std::vector<Row>& rows, int h, const uint8_t* data, int data_len,
             int n, float* out) {
    const Row& r = rows[static_cast<size_t>(h)];
    if (s.unit == ModelSpec::Unit::HwAll) {
        const uint8_t m = bitMask(s.bit_lo, s.bit_hi);
        for (int t = 0; t < n; t++) {
            const uint8_t* d = data + static_cast<size_t>(t) * static_cast<size_t>(data_len);
            int w = 0;
            for (int b = s.byte_lo; b < s.byte_hi; b++) w += hw8(d[s.offset + b] & m);
            out[t] = static_cast<float>(w);
        }
        return;
    }
    for (int t = 0; t < n; t++) {
        unsigned x = data[static_cast<size_t>(t) * static_cast<size_t>(data_len) + static_cast<size_t>(r.byte)];
        if (s.guess == ModelSpec::Guess::Xor) x ^= static_cast<unsigned>(r.key);
        else if (s.guess == ModelSpec::Guess::AesSbox) x = kAesSbox[(x ^ static_cast<unsigned>(r.key)) & 0xFF];
        float v;
        switch (s.unit) {
        case ModelSpec::Unit::Hw: v = static_cast<float>(hw8(x)); break;
        case ModelSpec::Unit::Bits: v = static_cast<float>((x >> r.bit) & 1u); break;
        default: v = static_cast<float>(x & 0xFF); break;
        }
        out[t] = v;
    }
}

std::string toPython(const ModelSpec& s, const std::vector<Row>& rows) {
    std::ostringstream o;
    o << "import numpy as np\n\n";
    o << "# The CPA dialog's model: " << s.name << " = data bytes [" << s.offset << ", " << s.offset + s.length
      << ") of each trace (`plaintexts` holds all of them).\n";
    if (s.guess == ModelSpec::Guess::AesSbox) {
        o << "SBOX = np.array([";
        for (int i = 0; i < 256; i++) o << (i ? (i % 16 ? ", " : ",\n    ") : "") << int(kAesSbox[i]);
        o << "], dtype=np.uint8)\n";
    }
    o << "HW = np.array([bin(x).count('1') for x in range(256)], dtype=np.float32)\n\n";
    if (s.unit == ModelSpec::Unit::HwAll) {
        o << "# One row: the Hamming weight of bits " << s.bit_lo << ".." << s.bit_hi - 1 << " of bytes "
          << s.offset + s.byte_lo << ".." << s.offset + s.byte_hi - 1 << " together.\n";
        o << "def get_leakages(plaintexts, ciphertexts, key_guess):\n";
        o << "    part = plaintexts[:, " << s.offset + s.byte_lo << ":" << s.offset + s.byte_hi << "] & "
          << int(bitMask(s.bit_lo, s.bit_hi)) << "\n";
        o << "    return HW[part].sum(axis=1).astype(np.float32)\n";
        return o.str();
    }
    // The variables (byte, bit), one per row or per 256 rows.
    const bool guess = s.guess != ModelSpec::Guess::None;
    o << "# (data byte, bit or -1): key_guess " << (guess ? "// 256 picks one, key_guess % 256 is the key"
                                                           : "picks one") << ".\n";
    o << "VARS = [";
    size_t n = 0;
    for (size_t i = 0; i < rows.size(); i += guess ? 256 : 1, n++)
        o << (n ? (n % 8 ? ", " : ",\n        ") : "") << "(" << rows[i].byte << ", " << rows[i].bit << ")";
    o << "]\n\n";
    o << "def get_leakages(plaintexts, ciphertexts, key_guess):\n";
    if (guess) {
        o << "    byte, bit = VARS[key_guess // 256]\n";
        o << "    k = key_guess % 256\n";
        o << (s.guess == ModelSpec::Guess::AesSbox ? "    x = SBOX[plaintexts[:, byte] ^ k]\n"
                                                   : "    x = plaintexts[:, byte] ^ k\n");
    } else {
        o << "    byte, bit = VARS[key_guess]\n";
        o << "    x = plaintexts[:, byte]\n";
    }
    switch (s.unit) {
    case ModelSpec::Unit::Hw: o << "    return HW[x]\n"; break;
    case ModelSpec::Unit::Bits: o << "    return ((x >> bit) & 1).astype(np.float32)\n"; break;
    default: o << "    return x.astype(np.float32)\n"; break;
    }
    return o.str();
}

}  // namespace cpa
