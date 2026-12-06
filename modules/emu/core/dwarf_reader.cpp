#include "dwarf_reader.h"

namespace emu::dwarf {

uint64_t Cursor::un(int n)
{
    if (!has(static_cast<size_t>(n))) {
        ok = false;
        pos = size;
        return 0;
    }
    uint64_t v = 0;
    for (int i = 0; i < n; ++i) {
        const uint64_t b = p[pos + i];
        if (big)
            v = (v << 8) | b;
        else
            v |= b << (8 * i);
    }
    pos += n;
    return v;
}

uint64_t Cursor::uleb()
{
    uint64_t v = 0;
    int shift = 0;
    while (true) {
        if (!has(1)) {
            ok = false;
            return v;
        }
        const uint8_t b = p[pos++];
        if (shift < 64)
            v |= static_cast<uint64_t>(b & 0x7f) << shift;
        shift += 7;
        if (!(b & 0x80))
            return v;
    }
}

int64_t Cursor::sleb()
{
    int64_t v = 0;
    int shift = 0;
    uint8_t b = 0;
    while (true) {
        if (!has(1)) {
            ok = false;
            return v;
        }
        b = p[pos++];
        if (shift < 64)
            v |= static_cast<int64_t>(static_cast<uint64_t>(b & 0x7f) << shift);
        shift += 7;
        if (!(b & 0x80))
            break;
    }
    if (shift < 64 && (b & 0x40))
        v |= static_cast<int64_t>(~uint64_t(0) << shift);
    return v;
}

std::string Cursor::cstr()
{
    if (!ok || pos >= size) {
        ok = false;
        return {};
    }
    size_t e = pos;
    while (e < size && p[e])
        ++e;
    std::string s(reinterpret_cast<const char*>(p) + pos, e - pos);
    if (e >= size)
        ok = false;
    pos = e + 1;
    return s;
}

void Cursor::skip(uint64_t n)
{
    if (!has(static_cast<size_t>(n))) {
        ok = false;
        pos = size;
        return;
    }
    pos += static_cast<size_t>(n);
}

std::string strAt(const std::vector<uint8_t>* sec, uint64_t off)
{
    if (!sec || off >= sec->size())
        return {};
    size_t e = static_cast<size_t>(off);
    while (e < sec->size() && (*sec)[e])
        ++e;
    return std::string(reinterpret_cast<const char*>(sec->data()) + off, e - off);
}

bool parseAbbrevs(const std::vector<uint8_t>& sec, bool big, uint64_t off, AbbrevTable& out)
{
    out.clear();
    Cursor c(sec, big, static_cast<size_t>(off));
    while (c.ok && c.has(1)) {
        const uint64_t code = c.uleb();
        if (code == 0)
            break;
        Abbrev a;
        a.tag = static_cast<uint32_t>(c.uleb());
        a.children = c.u8() != 0;
        while (c.ok) {
            AttrSpec s;
            s.name = static_cast<uint32_t>(c.uleb());
            s.form = static_cast<uint32_t>(c.uleb());
            if (s.form == FORM_implicit_const)
                s.implicitConst = c.sleb();
            if (s.name == 0 && s.form == 0)
                break;
            a.attrs.push_back(s);
        }
        out.emplace(code, std::move(a));
    }
    return c.ok;
}

std::vector<UnitHeader> units(const std::vector<uint8_t>& info, bool big)
{
    std::vector<UnitHeader> out;
    Cursor c(info, big);
    while (c.has(4)) {
        UnitHeader u;
        u.offset = c.pos;
        uint64_t len = c.u32();
        if (len == 0xffffffffu) {
            u.offsetSize = 8;
            len = c.u64();
        }
        const size_t body = c.pos;
        u.end = body + len;
        u.version = c.u16();
        if (u.version >= 5) {
            u.unitType = c.u8();
            u.addrSize = c.u8();
            u.abbrevOffset = c.un(u.offsetSize);
            if (u.unitType == 4 || u.unitType == 5)          // skeleton, split_compile: dwo_id
                c.skip(8);
            else if (u.unitType == 2 || u.unitType == 6)     // type units: signature, type_offset
                c.skip(8 + u.offsetSize);
        } else {
            u.abbrevOffset = c.un(u.offsetSize);
            u.addrSize = c.u8();
        }
        if (!c.ok || u.end > info.size() || u.end < body)
            break;
        u.dieOffset = c.pos;
        out.push_back(u);
        c.pos = static_cast<size_t>(u.end);
    }
    return out;
}

bool readAttr(Cursor& c, const UnitHeader& u, const AttrSpec& spec, const Sections& secs, AttrValue& out)
{
    out = AttrValue();
    uint32_t form = spec.form;
    while (form == FORM_indirect)
        form = static_cast<uint32_t>(c.uleb());
    out.form = form;
    auto block = [&](uint64_t n) {
        if (!c.has(static_cast<size_t>(n))) {
            c.ok = false;
            return;
        }
        out.block.assign(c.p + c.pos, c.p + c.pos + n);
        c.pos += static_cast<size_t>(n);
    };
    switch (form) {
    case FORM_addr: out.u = c.un(u.addrSize); break;
    case FORM_block2: block(c.u16()); break;
    case FORM_block4: block(c.u32()); break;
    case FORM_data2: case FORM_ref2: case FORM_strx2: case FORM_addrx2: out.u = c.u16(); break;
    case FORM_data4: case FORM_ref4: case FORM_ref_sup4: case FORM_strx4: case FORM_addrx4: out.u = c.u32(); break;
    case FORM_data8: case FORM_ref8: case FORM_ref_sig8: case FORM_ref_sup8: out.u = c.u64(); break;
    case FORM_string: out.s = c.cstr(); out.isString = true; break;
    case FORM_block: case FORM_exprloc: block(c.uleb()); break;
    case FORM_block1: block(c.u8()); break;
    case FORM_data1: case FORM_ref1: case FORM_flag: case FORM_strx1: case FORM_addrx1: out.u = c.u8(); break;
    case FORM_strx3: case FORM_addrx3: out.u = c.un(3); break;
    case FORM_sdata: out.u = static_cast<uint64_t>(c.sleb()); break;
    case FORM_udata: case FORM_ref_udata: case FORM_strx: case FORM_addrx: case FORM_loclistx:
    case FORM_rnglistx: case FORM_GNU_addr_index: case FORM_GNU_str_index:
        out.u = c.uleb();
        break;
    case FORM_strp:
        out.u = c.un(u.offsetSize);
        out.s = strAt(secs.str, out.u);
        out.isString = true;
        break;
    case FORM_line_strp:
        out.u = c.un(u.offsetSize);
        out.s = strAt(secs.lineStr, out.u);
        out.isString = true;
        break;
    case FORM_ref_addr: out.u = c.un(u.version <= 2 ? u.addrSize : u.offsetSize); break;
    case FORM_sec_offset: case FORM_strp_sup: case FORM_GNU_ref_alt: case FORM_GNU_strp_alt:
        out.u = c.un(u.offsetSize);
        break;
    case FORM_flag_present: out.u = 1; break;
    case FORM_data16: block(16); break;
    case FORM_implicit_const: out.u = static_cast<uint64_t>(spec.implicitConst); break;
    default: return false;
    }
    return c.ok;
}

} // namespace emu::dwarf
