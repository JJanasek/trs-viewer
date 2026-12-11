#pragma once
// The CPA dialog's built-in leakage models: a part of the per-trace data
// (bytes, bits of them), correlated as it is or through a key guess. One CPA
// row ("hypothesis") per variable, or per variable and key guess. Evaluated
// in C++, so no Python is needed; toPython() gives the same model as code
// for the editor, to change it from there.

#include <cstdint>
#include <string>
#include <vector>

namespace cpa {

struct ModelSpec {
    // The data: bytes [offset, offset + length) of each trace's data.
    int offset = 0, length = 1;
    // What the rows are called: a label's name, or "data" (then byte numbers
    // are the data's own, offset included).
    std::string name = "data";
    bool is_label = false;
    // The part of it: bytes [byte_lo, byte_hi) of the data above.
    int byte_lo = 0, byte_hi = 1;
    enum class Unit { Value, Hw, Bits, HwAll };
    // Value: the byte; Hw: its Hamming weight; Bits: one row per bit in
    // [bit_lo, bit_hi) (0 = least significant); HwAll: one row, the Hamming
    // weight of bits [bit_lo, bit_hi) of every selected byte together.
    Unit unit = Unit::Value;
    int bit_lo = 0, bit_hi = 8;
    // Key guess: none (correlate the data), data ⊕ k, or AES S-box(data ⊕ k);
    // 256 guesses per variable, the unit then applied to the result.
    enum class Guess { None, Xor, AesSbox };
    Guess guess = Guess::None;
};

// One row of the result.
struct Row {
    int byte = 0;   // absolute data byte
    int bit = -1;   // bit, or -1 (a byte, or HwAll)
    int key = -1;   // key guess, or -1
};

// The rows of `spec`, in hypothesis order: per variable (byte, then bit),
// the 256 key guesses together. False with err when the spec doesn't fit
// data_length bytes or makes no sense (HwAll with a key guess).
bool buildRows(const ModelSpec& spec, int data_length, std::vector<Row>& rows, std::string& err);

// "lam[3]", "lam.b61", "data[20]", "lam[0:4] HW", "lam[3] k=0x2B".
std::string rowName(const ModelSpec& spec, const Row& r);

// The leakage of row `h` for n traces (data: n × data_len bytes, row-major)
// into out[n].
void leakage(const ModelSpec& spec, const std::vector<Row>& rows, int h, const uint8_t* data,
             int data_len, int n, float* out);

// The same model as a get_leakages() for the CPA model editor; key_guess is
// the row number.
std::string toPython(const ModelSpec& spec, const std::vector<Row>& rows);

// Parses a bits box: "" or "all" → [0, 8); "5" → [5, 6); "0:4" → [0, 4).
bool parseBits(const std::string& text, int& lo, int& hi, std::string& err);

extern const uint8_t kAesSbox[256];

}  // namespace cpa
