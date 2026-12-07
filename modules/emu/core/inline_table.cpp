#include "inline_table.h"

#include "dwarf_reader.h"
#include "py_compat.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <set>

namespace emu {
namespace {

using dwarf::Cursor;

constexpr uint32_t TAG_inlined_subroutine = 0x1d;
constexpr uint32_t AT_name = 0x03, AT_low_pc = 0x11, AT_high_pc = 0x12, AT_abstract_origin = 0x31,
                   AT_specification = 0x47, AT_ranges = 0x55, AT_str_offsets_base = 0x72, AT_addr_base = 0x73,
                   AT_rnglists_base = 0x74;

// The DWARF 5 bases of a unit, from its top DIE (pyelftools _get_base_offset).
struct UnitBases {
    std::optional<uint64_t> strOffsets, addr, rnglists;
};

std::vector<uint8_t> sectionBytes(const ElfImage& img, const char* name)
{
    const ElfSection* s = img.section(name);
    return s ? img.sectionData(*s) : std::vector<uint8_t>();
}

struct Die {
    uint64_t offset = 0;
    bool null = false;
    uint32_t tag = 0;
    bool children = false;
    std::map<uint32_t, dwarf::AttrValue> attrs;   // a repeated attribute: the last wins

    const dwarf::AttrValue* get(uint32_t a) const
    {
        auto it = attrs.find(a);
        return it == attrs.end() ? nullptr : &it->second;
    }
};

class Reader {
public:
    explicit Reader(const ElfImage& img)
        : big_(img.bigEndian()),
          info_(sectionBytes(img, ".debug_info")),
          abbrev_(sectionBytes(img, ".debug_abbrev")),
          str_(sectionBytes(img, ".debug_str")),
          lineStr_(sectionBytes(img, ".debug_line_str")),
          ranges_(sectionBytes(img, ".debug_ranges")),
          rnglists_(sectionBytes(img, ".debug_rnglists")),
          addr_(sectionBytes(img, ".debug_addr")),
          strOffsets_(sectionBytes(img, ".debug_str_offsets")),
          hasRanges_(img.section(".debug_ranges") != nullptr),
          hasRnglists_(img.section(".debug_rnglists") != nullptr)
    {
        secs_ = {&str_, &lineStr_};
        units_ = dwarf::units(info_, big_);
    }

    const std::vector<dwarf::UnitHeader>& units() const { return units_; }

    // The DIE at an offset of .debug_info, read in its unit; its indexed
    // forms (strx*, addrx*, rnglistx) resolved through the unit's bases as
    // pyelftools' _translate_attr_value does, unless !resolve.
    bool readDie(Cursor& c, const dwarf::UnitHeader& u, Die& d, bool resolve = true)
    {
        d = Die();
        d.offset = c.pos;
        const uint64_t code = c.uleb();
        if (!c.ok)
            return false;
        if (code == 0) {
            d.null = true;
            return true;
        }
        const dwarf::AbbrevTable& t = abbrevs(u.abbrevOffset);
        const auto ab = t.find(code);
        if (ab == t.end())
            return false;
        d.tag = ab->second.tag;
        d.children = ab->second.children;
        for (const dwarf::AttrSpec& s : ab->second.attrs) {
            dwarf::AttrValue v;
            if (!dwarf::readAttr(c, u, s, secs_, v))
                return false;
            d.attrs[s.name] = std::move(v);
        }
        if (resolve) {
            const UnitBases* b = nullptr;
            for (auto& [name, v] : d.attrs) {
                if (!isIndexed(v.form))
                    continue;
                if (!b)
                    b = &bases(u);
                resolveIndexed(v, u, *b);
            }
        }
        return true;
    }

    const dwarf::UnitHeader* unitAt(uint64_t off) const
    {
        for (const auto& u : units_)
            if (off >= u.dieOffset && off < u.end)
                return &u;
        return nullptr;
    }

    // name_of(die, hops): DW_AT_name, else the first of abstract_origin /
    // specification followed (up to 8 hops); "" on any broken reference.
    std::string nameOf(const Die& d, const dwarf::UnitHeader& u, int hops, bool& failed)
    {
        if (const dwarf::AttrValue* n = d.get(AT_name)) {
            if (!n->isString || n->bad) {
                failed = true;           // bytes.decode on an int: an exception
                return {};
            }
            return py::utf8Replace(n->s);
        }
        for (uint32_t ref : {AT_abstract_origin, AT_specification}) {
            const dwarf::AttrValue* r = d.get(ref);
            if (!r || hops >= 8)
                continue;
            uint64_t target = 0;
            const dwarf::UnitHeader* tu = nullptr;
            switch (r->form) {
            case dwarf::FORM_ref1: case dwarf::FORM_ref2: case dwarf::FORM_ref4: case dwarf::FORM_ref8:
            case dwarf::FORM_ref_udata:
                target = u.offset + r->u;
                if (target >= u.dieOffset && target < u.end)
                    tu = &u;
                break;
            case dwarf::FORM_ref_addr:
                target = r->u;
                tu = unitAt(target);
                break;
            default:
                break;
            }
            if (!tu)
                return {};
            Cursor c(info_, big_, static_cast<size_t>(target));
            Die t;
            if (!readDie(c, *tu, t) || t.null)
                return {};
            bool f = false;
            std::string s = nameOf(t, *tu, hops + 1, f);
            return f ? std::string() : s;
        }
        return {};
    }

    // ranges_of(die, cu, cu_base)
    std::vector<std::pair<int64_t, int64_t>> rangesOf(const Die& d, const dwarf::UnitHeader& u,
                                                      const Die& top, int64_t cuBase)
    {
        std::vector<std::pair<int64_t, int64_t>> out;
        const dwarf::AttrValue* lo = d.get(AT_low_pc);
        const dwarf::AttrValue* hi = d.get(AT_high_pc);
        if ((lo && lo->bad) || (hi && hi->bad))
            return out;
        if (lo && hi) {
            const int64_t l = intValue(*lo);
            int64_t h = intValue(*hi);
            if (hi->form != dwarf::FORM_addr)
                h += l;
            out.emplace_back(l, h);
            return out;
        }
        const dwarf::AttrValue* r = d.get(AT_ranges);
        if (!r || r->bad || (!hasRanges_ && !hasRnglists_))
            return out;
        const uint64_t off = r->u;
        // RangeListsPair picks by the unit's version; a single section is
        // read in its own format whatever the unit.
        const bool v5 = hasRnglists_ && (!hasRanges_ || u.version >= 5);
        int64_t base = cuBase;
        if (!v5) {
            Cursor c(ranges_, big_, static_cast<size_t>(off));
            if (off > ranges_.size())
                return out;
            while (c.has(8)) {
                const uint64_t b = c.u32(), e = c.u32();
                if (b == 0 && e == 0)
                    break;
                if (b == 0xFFFFFFFFu)
                    base = static_cast<int64_t>(e);
                else
                    out.emplace_back(base + static_cast<int64_t>(b), base + static_cast<int64_t>(e));
            }
            return out;
        }
        if (off > rnglists_.size())
            return out;
        Cursor c(rnglists_, big_, static_cast<size_t>(off));
        (void)top;
        const UnitBases& ub = bases(u);
        auto addrx = [&](uint64_t idx, bool& ok) -> int64_t {
            uint64_t v = 0;
            if (!ub.addr || !tableAt(addr_, *ub.addr, idx, u.addrSize, v)) {
                ok = false;
                return 0;
            }
            return static_cast<int64_t>(v);
        };
        while (c.has(1)) {
            const uint8_t kind = c.u8();
            bool ok = true;
            switch (kind) {
            case 0: return out;                                    // end_of_list
            case 1: base = addrx(c.uleb(), ok); break;             // base_addressx
            case 2: {                                              // startx_endx
                const int64_t s = addrx(c.uleb(), ok), e = addrx(c.uleb(), ok);
                out.emplace_back(s, e);
                break;
            }
            case 3: {                                              // startx_length
                const int64_t s = addrx(c.uleb(), ok);
                out.emplace_back(s, s + static_cast<int64_t>(c.uleb()));
                break;
            }
            case 4: {                                              // offset_pair
                const uint64_t s = c.uleb(), e = c.uleb();
                out.emplace_back(base + static_cast<int64_t>(s), base + static_cast<int64_t>(e));
                break;
            }
            case 5: base = static_cast<int64_t>(c.u32()); break;   // base_address
            case 6: {                                              // start_end
                const uint64_t s = c.u32(), e = c.u32();
                out.emplace_back(static_cast<int64_t>(s), static_cast<int64_t>(e));
                break;
            }
            case 7: {                                              // start_length
                const uint64_t s = c.u32();
                out.emplace_back(static_cast<int64_t>(s), static_cast<int64_t>(s + c.uleb()));
                break;
            }
            default: return out;
            }
            if (!ok || !c.ok)
                return out;
        }
        return out;
    }

private:
    static bool isIndexed(uint32_t form)
    {
        switch (form) {
        case dwarf::FORM_strx: case dwarf::FORM_strx1: case dwarf::FORM_strx2: case dwarf::FORM_strx3:
        case dwarf::FORM_strx4: case dwarf::FORM_addrx: case dwarf::FORM_addrx1: case dwarf::FORM_addrx2:
        case dwarf::FORM_addrx3: case dwarf::FORM_addrx4: case dwarf::FORM_rnglistx:
            return true;
        default:
            return false;
        }
    }

    // entry idx of a table of n-byte values at base in sec
    bool tableAt(const std::vector<uint8_t>& sec, uint64_t base, uint64_t idx, int n, uint64_t& v) const
    {
        if (n <= 0 || n > 8 || idx > (UINT64_MAX - base) / static_cast<uint64_t>(n))
            return false;
        const uint64_t at = base + idx * static_cast<uint64_t>(n);
        if (at > sec.size() || sec.size() - at < static_cast<uint64_t>(n))
            return false;
        Cursor c(sec, big_, static_cast<size_t>(at));
        v = c.un(n);
        return c.ok;
    }

    // The unit's DW_AT_str_offsets_base, addr_base, rnglists_base (its top
    // DIE read without resolving), once per unit.
    const UnitBases& bases(const dwarf::UnitHeader& u)
    {
        auto it = basesCache_.find(u.offset);
        if (it != basesCache_.end())
            return it->second;
        UnitBases b;
        Cursor c(info_, big_, static_cast<size_t>(u.dieOffset));
        Die top;
        if (readDie(c, u, top, false) && !top.null) {
            if (const dwarf::AttrValue* v = top.get(AT_str_offsets_base))
                b.strOffsets = v->u;
            if (const dwarf::AttrValue* v = top.get(AT_addr_base))
                b.addr = v->u;
            if (const dwarf::AttrValue* v = top.get(AT_rnglists_base))
                b.rnglists = v->u;
        }
        return basesCache_.emplace(u.offset, b).first->second;
    }

    // strx -> the .debug_str text (via .debug_str_offsets), addrx -> the
    // .debug_addr address, rnglistx -> the .debug_rnglists offset. A missing
    // base or table entry (pyelftools raises): bad.
    void resolveIndexed(dwarf::AttrValue& v, const dwarf::UnitHeader& u, const UnitBases& b) const
    {
        uint64_t x = 0;
        switch (v.form) {
        case dwarf::FORM_strx: case dwarf::FORM_strx1: case dwarf::FORM_strx2: case dwarf::FORM_strx3:
        case dwarf::FORM_strx4:
            if (!b.strOffsets || !tableAt(strOffsets_, *b.strOffsets, v.u, u.offsetSize, x) || x >= str_.size()) {
                v.bad = true;
                return;
            }
            v.s = dwarf::strAt(&str_, x);
            v.isString = true;
            return;
        case dwarf::FORM_rnglistx:
            if (!b.rnglists || !tableAt(rnglists_, *b.rnglists, v.u, u.offsetSize, x)) {
                v.bad = true;
                return;
            }
            v.u = *b.rnglists + x;
            return;
        default:                                               // addrx*
            if (!b.addr || !tableAt(addr_, *b.addr, v.u, u.addrSize, x)) {
                v.bad = true;
                return;
            }
            v.u = x;
            return;
        }
    }

    static int64_t intValue(const dwarf::AttrValue& v)
    {
        return static_cast<int64_t>(v.u);    // sdata keeps the signed value's bits
    }

    const dwarf::AbbrevTable& abbrevs(uint64_t off)
    {
        auto it = abbrevCache_.find(off);
        if (it == abbrevCache_.end()) {
            dwarf::AbbrevTable t;
            dwarf::parseAbbrevs(abbrev_, big_, off, t);
            it = abbrevCache_.emplace(off, std::move(t)).first;
        }
        return it->second;
    }

    bool big_;
    std::vector<uint8_t> info_, abbrev_, str_, lineStr_, ranges_, rnglists_, addr_, strOffsets_;
    bool hasRanges_, hasRnglists_;
    dwarf::Sections secs_;
    std::vector<dwarf::UnitHeader> units_;
    std::map<uint64_t, dwarf::AbbrevTable> abbrevCache_;
    std::map<uint64_t, UnitBases> basesCache_;
};

} // namespace

const std::string& InlineTable::at(uint64_t pc) const
{
    static const std::string none;
    const auto it = std::upper_bound(addrs.begin(), addrs.end(), pc);
    if (it == addrs.begin())
        return none;
    return names[static_cast<size_t>(it - addrs.begin()) - 1];
}

std::vector<InlineSpan> inlineSpans(const ElfImage& img)
{
    std::vector<InlineSpan> spans;
    if (!img.section(".debug_info"))
        return spans;
    Reader rd(img);
    const std::vector<uint8_t> info = sectionBytes(img, ".debug_info");
    for (const dwarf::UnitHeader& u : rd.units()) {
        Cursor c(info, img.bigEndian(), static_cast<size_t>(u.dieOffset));
        Die top;
        if (!rd.readDie(c, u, top) || top.null)
            continue;
        const dwarf::AttrValue* low = top.get(AT_low_pc);
        const int64_t cuBase = low && !low->bad ? static_cast<int64_t>(low->u) : 0;
        if (!top.children)
            continue;
        std::vector<int> stack{0};     // inline depth of each open parent
        while (!stack.empty() && c.pos < u.end) {
            Die d;
            if (!rd.readDie(c, u, d))
                break;
            if (d.null) {
                stack.pop_back();
                continue;
            }
            int depth = stack.back();
            if (d.tag == TAG_inlined_subroutine) {
                depth += 1;
                bool failed = false;
                const std::string name = rd.nameOf(d, u, 0, failed);
                if (!failed && !name.empty())
                    for (const auto& [lo, hi] : rd.rangesOf(d, u, top, cuBase))
                        if (hi > lo)
                            spans.push_back({static_cast<uint64_t>(lo) & ~uint64_t(1),
                                             static_cast<uint64_t>(hi) & ~uint64_t(1), depth, name});
            }
            if (d.children)
                stack.push_back(depth);
        }
    }
    return spans;
}

InlineTable resolveInline(std::vector<InlineSpan> spans)
{
    InlineTable t;
    if (spans.empty())
        return t;
    std::set<uint64_t> cutSet;
    for (const auto& s : spans) {
        cutSet.insert(s.lo);
        cutSet.insert(s.hi);
    }
    // sorted(spans): tuples (lo, hi, d, name)
    std::sort(spans.begin(), spans.end(), [](const InlineSpan& a, const InlineSpan& b) {
        if (a.lo != b.lo) return a.lo < b.lo;
        if (a.hi != b.hi) return a.hi < b.hi;
        if (a.depth != b.depth) return a.depth < b.depth;
        return a.name < b.name;
    });
    for (uint64_t a : cutSet) {
        const InlineSpan* best = nullptr;
        for (const InlineSpan& s : spans) {
            if (s.lo > a)
                break;
            if (a < s.hi) {
                // key (d, lo - hi): deeper, then shorter; a tie keeps the first
                const int64_t len = static_cast<int64_t>(s.lo) - static_cast<int64_t>(s.hi);
                if (!best || s.depth > best->depth
                    || (s.depth == best->depth
                        && len > static_cast<int64_t>(best->lo) - static_cast<int64_t>(best->hi)))
                    best = &s;
            }
        }
        const std::string v = best ? best->name : std::string();
        if (t.names.empty() || t.names.back() != v) {
            t.addrs.push_back(a);
            t.names.push_back(v);
        }
    }
    return t;
}

InlineTable inlineTable(const ElfImage& img)
{
    return resolveInline(inlineSpans(img));
}

} // namespace emu
