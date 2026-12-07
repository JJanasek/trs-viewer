#include "line_table.h"

#include "dwarf_reader.h"
#include "py_compat.h"

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <sys/stat.h>
#include <tuple>
#include <unordered_map>

namespace emu {
namespace {

using dwarf::Cursor;

struct Row {
    uint64_t addr;
    int kind;               // 0 end, 1 start
    std::string file;
    int64_t line;
};

LineTable finish(std::vector<Row>& rows)
{
    std::stable_sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) {
        return std::tie(a.addr, a.kind) < std::tie(b.addr, b.kind);
    });
    LineTable t;
    t.addrs.reserve(rows.size());
    t.lines.reserve(rows.size());
    for (Row& r : rows) {
        t.addrs.push_back(r.addr);
        t.lines.emplace_back(std::move(r.file), r.line);
    }
    return t;
}

std::vector<uint8_t> sectionBytes(const ElfImage& img, const char* name)
{
    const ElfSection* s = img.section(name);
    return s ? img.sectionData(*s) : std::vector<uint8_t>();
}

struct FileEntry {
    std::string name;           // raw bytes
    int64_t dirIndex = -1;      // as stored (v5: 0-based; v2-4: 1-based)
    bool hasDir = false;
};

// One line program (pyelftools _parse_line_program_at_offset +
// _decode_line_program), its rows appended to `rows`.
void lineProgram(const std::vector<uint8_t>& sec, bool big, uint64_t off, const dwarf::UnitHeader& cu,
                 const dwarf::Sections& secs, std::vector<Row>& rows)
{
    Cursor c(sec, big, static_cast<size_t>(off));
    if (!c.has(4))
        return;
    int offsetSize = 4;
    uint64_t unitLength = c.u32();
    if (unitLength == 0xffffffffu) {
        offsetSize = 8;
        unitLength = c.u64();
    }
    // pyelftools takes the initial length size of the CU's format
    const uint64_t end = off + unitLength + (cu.offsetSize == 8 ? 12 : 4);
    const int version = c.u16();
    int addrSize = cu.addrSize;
    if (version >= 5) {
        c.u8();                 // address_size (the CU's is used for set_address)
        c.u8();                 // segment_selector_size
    }
    c.un(offsetSize);           // header_length (pyelftools does not use it)
    const unsigned minInst = c.u8();
    unsigned maxOps = 1;
    if (version >= 4)
        maxOps = c.u8();
    const bool defaultIsStmt = c.u8() != 0;
    (void)defaultIsStmt;
    const int lineBase = c.s8();
    const unsigned lineRange = c.u8();
    const unsigned opcodeBase = c.u8();
    std::vector<uint8_t> stdLengths;
    for (unsigned i = 1; i < opcodeBase; ++i)
        stdLengths.push_back(c.u8());
    if (!c.ok || lineRange == 0 || maxOps == 0)
        return;

    dwarf::UnitHeader fu = cu;
    fu.offsetSize = offsetSize;
    fu.addrSize = addrSize;
    std::vector<std::string> dirs;
    std::vector<FileEntry> files;
    const bool v5 = version >= 5;
    if (!v5) {
        while (c.ok) {
            std::string d = c.cstr();
            if (d.empty())
                break;
            dirs.push_back(d);
        }
        while (c.ok) {
            FileEntry fe;
            fe.name = c.cstr();
            if (fe.name.empty())
                break;
            fe.dirIndex = static_cast<int64_t>(c.uleb());
            fe.hasDir = true;
            c.uleb();
            c.uleb();
            files.push_back(fe);
        }
    } else {
        constexpr uint64_t kMaxEntries = 1u << 16;
        auto table = [&](auto&& take) {
            const unsigned nfmt = c.u8();
            std::vector<dwarf::AttrSpec> fmt;
            for (unsigned i = 0; i < nfmt; ++i) {
                dwarf::AttrSpec s;
                s.name = static_cast<uint32_t>(c.uleb());     // content type
                s.form = static_cast<uint32_t>(c.uleb());
                fmt.push_back(s);
            }
            const uint64_t count = c.uleb();
            const size_t before = c.pos;
            for (uint64_t k = 0; k < count && c.ok; ++k) {
                // An entry whose format reads no bytes (no formats, or only
                // flag_present / implicit_const) never runs the cursor out:
                // a broken count would loop on. Real tables hold a few
                // hundred entries.
                if (k >= kMaxEntries && c.pos == before) {
                    c.ok = false;
                    return;
                }
                FileEntry fe;
                for (const auto& s : fmt) {
                    dwarf::AttrValue v;
                    if (!dwarf::readAttr(c, fu, s, secs, v)) {
                        c.ok = false;
                        return;
                    }
                    if (s.name == 1)              // DW_LNCT_path
                        fe.name = v.isString ? v.s : std::string();
                    else if (s.name == 2) {       // DW_LNCT_directory_index
                        fe.dirIndex = static_cast<int64_t>(v.u);
                        fe.hasDir = true;
                    }
                }
                take(fe);
            }
        };
        table([&](const FileEntry& fe) { dirs.push_back(fe.name); });
        table([&](const FileEntry& fe) { files.push_back(fe); });
    }
    if (!c.ok)
        return;

    auto nameOf = [&](uint64_t idx) -> std::string {
        const int64_t i = v5 ? static_cast<int64_t>(idx) : static_cast<int64_t>(idx) - 1;
        if (i < 0 || i >= static_cast<int64_t>(files.size()))
            return {};
        const FileEntry& fe = files[static_cast<size_t>(i)];
        std::string name = py::utf8Replace(fe.name);
        const int64_t d = !fe.hasDir ? -1 : v5 ? fe.dirIndex : fe.dirIndex - 1;
        if (!(name.size() && name[0] == '/') && d >= 0 && d < static_cast<int64_t>(dirs.size()))
            name = py::pathJoin(py::utf8Replace(dirs[static_cast<size_t>(d)]), name);
        return name;
    };

    // the state machine
    struct State {
        uint64_t address = 0;
        uint64_t file = 1;
        int64_t line = 1;
        uint64_t opIndex = 0;
    } st;
    std::unordered_map<uint64_t, std::string> names;
    auto emit = [&](bool endSeq) {
        if (endSeq) {
            rows.push_back({st.address, 0, std::string(), 0});
        } else {
            auto it = names.find(st.file);
            if (it == names.end())
                it = names.emplace(st.file, nameOf(st.file)).first;
            rows.push_back({st.address, 1, it->second, st.line});
        }
    };
    while (c.ok && c.pos < end) {
        const unsigned op = c.u8();
        if (!c.ok)
            break;
        if (op >= opcodeBase) {
            const unsigned adj = op - opcodeBase;
            const uint64_t adv = adj / lineRange;
            st.address += minInst * ((st.opIndex + adv) / maxOps);
            st.opIndex = (st.opIndex + adv) % maxOps;
            st.line += lineBase + static_cast<int>(adj % lineRange);
            emit(false);
        } else if (op == 0) {
            const uint64_t len = c.uleb();
            const unsigned ex = c.u8();
            if (ex == 1) {              // end_sequence
                emit(true);
                st = State();
            } else if (ex == 2) {       // set_address
                st.address = c.un(addrSize);
            } else if (ex == 3) {       // define_file (v2-4 layout)
                FileEntry fe;
                fe.name = c.cstr();
                fe.dirIndex = static_cast<int64_t>(c.uleb());
                fe.hasDir = true;
                c.uleb();
                c.uleb();
                files.push_back(fe);
                names.clear();
            } else if (ex == 4) {       // set_discriminator
                c.uleb();
            } else {
                c.skip(len ? len - 1 : 0);
            }
        } else {
            switch (op) {
            case 1: emit(false); break;                                    // copy
            case 2: st.address += c.uleb() * minInst; break;               // advance_pc
            case 3: st.line += c.sleb(); break;                            // advance_line
            case 4: st.file = c.uleb(); break;                             // set_file
            case 5: c.uleb(); break;                                       // set_column
            case 6: case 7: case 10: case 11: break;  // negate_stmt, basic_block, prologue_end, epilogue_begin
            case 8: st.address += ((255 - opcodeBase) / lineRange) * minInst; break;   // const_add_pc
            case 9: st.address += c.u16(); break;                          // fixed_advance_pc
            case 12: c.uleb(); break;                                      // set_isa
            default:
                // pyelftools stops with an error; skip the operands instead
                for (unsigned k = 0; k < stdLengths[op - 1]; ++k)
                    c.uleb();
            }
        }
    }
}

bool isFile(const std::string& p)
{
    struct stat sb;
    return ::stat(p.c_str(), &sb) == 0 && S_ISREG(sb.st_mode);
}

std::string dirName(const std::string& p)
{
    const size_t k = p.rfind('/');
    if (k == std::string::npos)
        return ".";
    if (k == 0)
        return "/";
    return p.substr(0, k);
}

} // namespace

const std::pair<std::string, int64_t>* LineTable::at(uint64_t pc) const
{
    const size_t k = py::bisectRight(addrs, pc);
    return k ? &lines[k - 1] : nullptr;
}

LineTable dwarfLines(const ElfImage& img)
{
    std::vector<Row> rows;
    const std::vector<uint8_t> info = sectionBytes(img, ".debug_info");
    const std::vector<uint8_t> abbrev = sectionBytes(img, ".debug_abbrev");
    const std::vector<uint8_t> line = sectionBytes(img, ".debug_line");
    const std::vector<uint8_t> str = sectionBytes(img, ".debug_str");
    const std::vector<uint8_t> lineStr = sectionBytes(img, ".debug_line_str");
    if (info.empty() || line.empty())
        return finish(rows);
    dwarf::Sections secs{&str, &lineStr};
    std::map<uint64_t, dwarf::AbbrevTable> abbrevs;
    for (const dwarf::UnitHeader& u : dwarf::units(info, img.bigEndian())) {
        auto it = abbrevs.find(u.abbrevOffset);
        if (it == abbrevs.end()) {
            dwarf::AbbrevTable t;
            dwarf::parseAbbrevs(abbrev, img.bigEndian(), u.abbrevOffset, t);
            it = abbrevs.emplace(u.abbrevOffset, std::move(t)).first;
        }
        Cursor c(info, img.bigEndian(), static_cast<size_t>(u.dieOffset));
        const uint64_t code = c.uleb();
        const auto ab = it->second.find(code);
        if (!c.ok || code == 0 || ab == it->second.end())
            continue;
        std::optional<uint64_t> stmt;
        for (const dwarf::AttrSpec& s : ab->second.attrs) {
            dwarf::AttrValue v;
            if (!dwarf::readAttr(c, u, s, secs, v))
                break;
            if (s.name == 0x10)               // DW_AT_stmt_list
                stmt = v.u;
        }
        if (stmt)
            lineProgram(line, img.bigEndian(), *stmt, u, secs, rows);
    }
    return finish(rows);
}

LineTable stabLines(const ElfImage& img, const std::string& elfPath)
{
    std::vector<Row> rows;
    const ElfSection* stab = img.section(".stab");
    const ElfSection* strs = img.section(".stabstr");
    if (!stab || !strs)
        return finish(rows);
    const std::vector<uint8_t> data = img.sectionData(*stab);
    const std::vector<uint8_t> sdata = img.sectionData(*strs);
    const std::string baseDir = dirName(py::resolvePath(elfPath));
    const auto& funcs = img.sizedFunctions();
    std::vector<uint64_t> fstarts;
    for (const auto& f : funcs)
        fstarts.push_back(f.start);

    auto text = [&](uint64_t off) -> std::string {
        if (off >= sdata.size())
            return {};
        size_t z = static_cast<size_t>(off);
        while (z < sdata.size() && sdata[z])
            ++z;
        return py::utf8Replace(std::string_view(reinterpret_cast<const char*>(sdata.data()) + off, z - off));
    };
    std::unordered_map<std::string, std::string> resolved;
    auto full = [&](const std::string& name) -> const std::string& {
        auto it = resolved.find(name);
        if (it != resolved.end())
            return it->second;
        std::string p = py::pathlibNormalize(name);
        if (p[0] != '/') {
            const std::string cand = py::pathlibNormalize(baseDir + "/" + p);
            if (isFile(cand))
                p = cand;
        }
        return resolved.emplace(name, p).first->second;
    };
    auto unitEnd = [&](uint64_t a) -> uint64_t {
        const size_t j = py::bisectRight(fstarts, a);
        if (j > 0 && a < funcs[j - 1].end)
            return funcs[j - 1].end;
        return a + 2;
    };
    auto isAbs = [](const std::string& s) { return !s.empty() && s[0] == '/'; };

    uint64_t strBase = 0, nextBase = 0;
    std::string soDir, cur;
    std::optional<uint64_t> fun, last;
    bool inUnit = false;
    auto close = [&](std::optional<uint64_t> at) {
        if (inUnit && last)
            rows.push_back({at ? *at : unitEnd(*last), 0, std::string(), 0});
        last.reset();
        inUnit = false;
    };
    Cursor c(data, img.bigEndian());
    for (size_t off = 0; off + 12 <= data.size(); off += 12) {
        c.pos = off;
        const uint32_t strx = c.u32();
        const unsigned typ = c.u8();
        c.u8();
        const unsigned desc = c.u16();
        const uint32_t value = c.u32();
        if (typ == 0x00) {               // N_UNDF
            strBase = nextBase;
            nextBase = nextBase + value;
            continue;
        }
        const std::string s = strx ? text(strBase + strx) : std::string();
        if (typ == 0x64) {               // N_SO
            if (s.empty()) {
                close(value ? std::optional<uint64_t>(value) : std::nullopt);
                soDir.clear();
                cur.clear();
                fun.reset();
            } else if (s.back() == '/') {
                soDir = s;
            } else {
                close(std::nullopt);
                cur = isAbs(s) || soDir.empty() ? s : soDir + s;
                inUnit = true;
                fun.reset();
            }
        } else if (typ == 0x84) {        // N_SOL
            cur = isAbs(s) || soDir.empty() ? s : soDir + s;
        } else if (typ == 0x24) {        // N_FUN
            if (!s.empty()) {
                fun = value & ~1u;
            } else if (fun) {
                close(*fun + value);
                inUnit = true;
                fun.reset();
            }
        } else if (typ == 0x44 && !cur.empty()) {   // N_SLINE
            const uint64_t addr = ((fun && value < *fun) ? value + *fun : uint64_t(value)) & ~uint64_t(1);
            rows.push_back({addr, 1, full(cur), static_cast<int64_t>(desc)});
            last = addr;
            inUnit = true;
        }
    }
    close(std::nullopt);
    return finish(rows);
}

LineTable lineTable(const ElfImage& img, const std::string& elfPath, bool stabs)
{
    LineTable d = dwarfLines(img);
    if (!stabs)
        return d;
    LineTable s = stabLines(img, elfPath);
    if (s.empty())
        return d;
    std::set<uint64_t> all(d.addrs.begin(), d.addrs.end());
    all.insert(s.addrs.begin(), s.addrs.end());
    LineTable out;
    for (uint64_t a : all) {
        const auto* v = d.at(a);
        std::pair<std::string, int64_t> val;
        if (!v || v->first.empty()) {
            const auto* w = s.at(a);
            val = w ? *w : std::pair<std::string, int64_t>("", 0);
        } else {
            val = *v;
        }
        if (out.lines.empty() || out.lines.back() != val) {
            out.addrs.push_back(a);
            out.lines.push_back(std::move(val));
        }
    }
    return out;
}

} // namespace emu
