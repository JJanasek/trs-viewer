// Labels of the dataset export (inc/label_def.h).
#include <gtest/gtest.h>
#include "label_def.h"
#include "npy.h"

namespace {
LabelDef def(LabelDef::Type t, int off, int cnt = 1, bool be = false, int lo = 0, int hi = 0) {
    LabelDef d;
    d.name = "x"; d.type = t; d.byte_off = off; d.byte_cnt = cnt; d.big_end = be; d.bit_lo = lo; d.bit_hi = hi;
    return d;
}
const std::vector<uint8_t> kData = {0x12, 0x34, 0xF0, 0x0F, 0xFF};
}  // namespace

TEST(LabelDef, RawValueInEitherByteOrder) {
    EXPECT_EQ(def(LabelDef::RawValue, 0).compute(kData), 0x12u);
    EXPECT_EQ(def(LabelDef::RawValue, 0, 2).compute(kData), 0x3412u);
    EXPECT_EQ(def(LabelDef::RawValue, 0, 2, true).compute(kData), 0x1234u);
    EXPECT_EQ(def(LabelDef::RawValue, 3, 4).compute(kData), 0xFF0Fu);   // only 2 bytes left
    EXPECT_EQ(def(LabelDef::RawValue, 9).compute(kData), 0u);            // past the end
}

TEST(LabelDef, HammingWeightBitAndBitRange) {
    EXPECT_EQ(def(LabelDef::HammingWeight, 2, 3).compute(kData), 4u + 4u + 8u);
    EXPECT_EQ(def(LabelDef::Bit, 0, 1, false, 4).compute(kData), 1u);   // 0x12 bit 4
    EXPECT_EQ(def(LabelDef::Bit, 0, 1, false, 0).compute(kData), 0u);
    // bits 11..4 of 0x3412 (LE) = 0x41
    EXPECT_EQ(def(LabelDef::BitRange, 0, 2, false, 4, 11).compute(kData), 0x41u);
}

TEST(LabelDef, SmallestTypeThatHoldsTheValues) {
    EXPECT_EQ(def(LabelDef::RawValue, 0, 1).dtype(), "|u1");
    EXPECT_EQ(def(LabelDef::RawValue, 0, 2).dtype(), "<u2");
    EXPECT_EQ(def(LabelDef::RawValue, 0, 3).dtype(), "<u4");
    EXPECT_EQ(def(LabelDef::RawValue, 0, 5).dtype(), "<u8");
    EXPECT_EQ(def(LabelDef::HammingWeight, 0, 8).dtype(), "|u1");
    EXPECT_EQ(def(LabelDef::BitRange, 0, 4, false, 0, 8).dtype(), "<u2");    // 9 bits
    EXPECT_EQ(def(LabelDef::BitRange, 0, 4, false, 0, 15).elemSize(), 2u);
}

TEST(LabelDef, ColumnIsALittleEndianNpy) {
    const LabelDef d = def(LabelDef::RawValue, 0, 2);
    const auto bytes = labelColumnNpy(d, {0x0102, 0xBEEF, 7});
    NpyHeader h;
    std::string err;
    ASSERT_TRUE(parseNpyHeader(bytes.data(), bytes.size(), h, err)) << err;
    EXPECT_EQ(h.descr, "<u2");
    ASSERT_EQ(h.shape, std::vector<int64_t>{3});
    EXPECT_EQ(npyValueAsInt64(h, bytes.data() + h.data_offset + 2), 0xBEEF);
    EXPECT_EQ(npyValueAsInt64(h, bytes.data() + h.data_offset + 4), 7);
}

TEST(LabelDef, Summary) {
    LabelDef d = def(LabelDef::HammingWeight, 4, 2);
    d.name = "key";
    EXPECT_EQ(d.summary(), "[HW 2B] key  @  byte 4");
}
