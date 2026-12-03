#pragma once
// The NumPy .npy format: one header parser and one writer for every reader and
// writer of .npy data (trace matrices, labels, exported curves, NPZ entries).
// No Qt here, so TrsFile can use it.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// What an .npy header says. Supported dtypes: |u1 |i1 |b1 <u2 <i2 <u4 <i4 <u8
// <i8 <f4 <f8 (and u1/i1 without the '|').
struct NpyHeader {
    std::string descr;                // as written: "<f4"
    std::vector<int64_t> shape;       // empty: a scalar
    int     elem_size     = 0;        // 0: the dtype isn't supported
    uint8_t param_type    = 0;        // TrsParamType
    bool    fortran_order = false;
    bool    is_unsigned   = false;
    bool    is_float      = false;
    size_t  data_offset   = 0;        // where the data starts in the file
};

// Parses the header at the start of buf[0, n). False with err when it isn't
// one, or the shape is invalid. An unsupported dtype is not a failure here:
// elem_size stays 0 (check npySupported()), and shape is filled in.
bool parseNpyHeader(const uint8_t* buf, size_t n, NpyHeader& out, std::string& err);

inline bool npySupported(const NpyHeader& h) { return h.elem_size > 0; }

// Elements in the array (the product of its shape; 1 for a scalar).
int64_t npyElementCount(const NpyHeader& h);

// The element at p, as its dtype means it: unsigned stays unsigned, floats are
// converted to an integer by truncation.
double  npyValueAsDouble(const NpyHeader& h, const uint8_t* p);
int64_t npyValueAsInt64(const NpyHeader& h, const uint8_t* p);

// An .npy file (C order) up to the start of its data: format 1.0, or 2.0 when
// the header doesn't fit in 64 KiB.
std::vector<uint8_t> buildNpyHeader(const std::string& dtype, const std::vector<int64_t>& shape);

// The whole file in memory: the header, then data_bytes of data.
std::vector<uint8_t> buildNpy(const std::string& dtype, const std::vector<int64_t>& shape,
                              const void* data, size_t data_bytes);
