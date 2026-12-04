#pragma once
// A label derived from each trace's data bytes, for the dataset export
// (File › Export › Dataset): the bytes as a number, their Hamming weight, one
// bit, or a bit range. Each label becomes one column, <name>.npy.

#include <QString>

#include <cstdint>
#include <string>
#include <vector>

struct LabelDef {
    enum Type { RawValue, HammingWeight, Bit, BitRange };

    QString name;
    Type    type     = RawValue;
    int     byte_off = 0;
    int     byte_cnt = 1;      // bytes read (RawValue, HammingWeight, BitRange)
    bool    big_end  = false;  // byte order (RawValue, BitRange)
    int     bit_lo   = 0;      // Bit: the bit (0 = LSB); BitRange: lowest bit, inclusive
    int     bit_hi   = 0;      // BitRange: highest bit, inclusive

    // The label of one trace's data bytes; 0 where they are too short.
    uint64_t compute(const std::vector<uint8_t>& data) const;

    // The column's NumPy type and its element size: the smallest unsigned
    // integer that holds every value.
    std::string dtype() const;
    size_t elemSize() const;

    // "[HW 2B] key  @  byte 4", for the label list.
    QString summary() const;
};

// The .npy bytes of a label column holding `values` (one per trace).
std::vector<uint8_t> labelColumnNpy(const LabelDef& def, const std::vector<uint64_t>& values);
