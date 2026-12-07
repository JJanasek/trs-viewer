// Minimal DWARF 2-5 reading, as far as pyelftools goes for the timeline:
// unit headers of .debug_info, abbreviation tables, attribute values of any
// form (decoded or skipped), and a byte cursor with LEB128. Used by the line
// table (DW_AT_stmt_list of each CU's top DIE) and the inline table.
#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace emu::dwarf {

struct Cursor {
    const uint8_t* p = nullptr;
    size_t size = 0;
    size_t pos = 0;
    bool big = false;
    bool ok = true;

    Cursor() = default;
    Cursor(const std::vector<uint8_t>& b, bool bigEndian, size_t at = 0)
        : p(b.data()), size(b.size()), pos(at), big(bigEndian) {}

    bool has(size_t n) const { return ok && pos <= size && size - pos >= n; }
    uint64_t un(int n);              // n-byte unsigned in the image's byte order
    uint8_t u8() { return static_cast<uint8_t>(un(1)); }
    uint16_t u16() { return static_cast<uint16_t>(un(2)); }
    uint32_t u32() { return static_cast<uint32_t>(un(4)); }
    uint64_t u64() { return un(8); }
    int8_t s8() { return static_cast<int8_t>(un(1)); }
    uint64_t uleb();
    int64_t sleb();
    std::string cstr();              // NUL-terminated, raw bytes
    void skip(uint64_t n);
};

// DW_FORM_* values used here
enum Form : uint32_t {
    FORM_addr = 0x01, FORM_block2 = 0x03, FORM_block4 = 0x04, FORM_data2 = 0x05, FORM_data4 = 0x06,
    FORM_data8 = 0x07, FORM_string = 0x08, FORM_block = 0x09, FORM_block1 = 0x0a, FORM_data1 = 0x0b,
    FORM_flag = 0x0c, FORM_sdata = 0x0d, FORM_strp = 0x0e, FORM_udata = 0x0f, FORM_ref_addr = 0x10,
    FORM_ref1 = 0x11, FORM_ref2 = 0x12, FORM_ref4 = 0x13, FORM_ref8 = 0x14, FORM_ref_udata = 0x15,
    FORM_indirect = 0x16, FORM_sec_offset = 0x17, FORM_exprloc = 0x18, FORM_flag_present = 0x19,
    FORM_strx = 0x1a, FORM_addrx = 0x1b, FORM_ref_sup4 = 0x1c, FORM_strp_sup = 0x1d, FORM_data16 = 0x1e,
    FORM_line_strp = 0x1f, FORM_ref_sig8 = 0x20, FORM_implicit_const = 0x21, FORM_loclistx = 0x22,
    FORM_rnglistx = 0x23, FORM_ref_sup8 = 0x24, FORM_strx1 = 0x25, FORM_strx2 = 0x26, FORM_strx3 = 0x27,
    FORM_strx4 = 0x28, FORM_addrx1 = 0x29, FORM_addrx2 = 0x2a, FORM_addrx3 = 0x2b, FORM_addrx4 = 0x2c,
    FORM_GNU_addr_index = 0x1f01, FORM_GNU_str_index = 0x1f02, FORM_GNU_ref_alt = 0x1f20,
    FORM_GNU_strp_alt = 0x1f21,
};

struct AttrSpec {
    uint32_t name = 0, form = 0;
    int64_t implicitConst = 0;
};
struct Abbrev {
    uint32_t tag = 0;
    bool children = false;
    std::vector<AttrSpec> attrs;
};
using AbbrevTable = std::map<uint64_t, Abbrev>;
// the table at an offset of .debug_abbrev
bool parseAbbrevs(const std::vector<uint8_t>& sec, bool big, uint64_t off, AbbrevTable& out);

struct UnitHeader {
    uint64_t offset = 0;         // of the unit in .debug_info
    uint64_t end = 0;            // offset past the unit
    uint64_t dieOffset = 0;      // of its first DIE
    int version = 0;
    int addrSize = 4;
    int offsetSize = 4;          // 4 (32-bit DWARF) or 8
    uint64_t abbrevOffset = 0;
    int unitType = 1;            // DW_UT_compile for v2-4
};
// The units of .debug_info, in order. Stops at the first broken header.
std::vector<UnitHeader> units(const std::vector<uint8_t>& info, bool big);

// An attribute value: integer forms in u (sdata/implicit_const as the
// signed value's bits), string forms in s (string, strp, line_strp
// resolved), blocks in block. `form` is the final form (after indirect).
struct AttrValue {
    uint32_t form = 0;
    uint64_t u = 0;
    std::string s;
    bool isString = false;
    bool bad = false;            // an indexed form (strx, addrx, rnglistx) that did not resolve
    std::vector<uint8_t> block;
};

struct Sections {
    const std::vector<uint8_t>* str = nullptr;        // .debug_str
    const std::vector<uint8_t>* lineStr = nullptr;    // .debug_line_str
};

// Read one attribute value at c (whose unit is u). false on a form it
// does not know.
bool readAttr(Cursor& c, const UnitHeader& u, const AttrSpec& spec, const Sections& secs, AttrValue& out);

std::string strAt(const std::vector<uint8_t>* sec, uint64_t off);

} // namespace emu::dwarf
