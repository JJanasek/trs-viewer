#include "elf_image.h"

#include <QCryptographicHash>

#include <zlib.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <tuple>
#include <unordered_map>

namespace emu {
namespace {

struct Reader {
    const std::vector<uint8_t>& b;
    bool big;
    bool ok = true;
    uint32_t u8(size_t o)
    {
        if (o + 1 > b.size()) { ok = false; return 0; }
        return b[o];
    }
    uint32_t u16(size_t o)
    {
        if (o + 2 > b.size()) { ok = false; return 0; }
        return big ? (b[o] << 8 | b[o + 1]) : (b[o] | b[o + 1] << 8);
    }
    uint32_t u32(size_t o)
    {
        if (o + 4 > b.size()) { ok = false; return 0; }
        return big ? (uint32_t(b[o]) << 24 | uint32_t(b[o + 1]) << 16 | uint32_t(b[o + 2]) << 8 | b[o + 3])
                   : (uint32_t(b[o]) | uint32_t(b[o + 1]) << 8 | uint32_t(b[o + 2]) << 16 | uint32_t(b[o + 3]) << 24);
    }
    // NUL-terminated text at o, at most up to `end` (and the file's end)
    std::string cstr(size_t o, size_t end = SIZE_MAX) const
    {
        end = std::min(end, b.size());
        if (o >= end)
            return {};
        size_t e = o;
        while (e < end && b[e])
            ++e;
        return std::string(reinterpret_cast<const char*>(b.data()) + o, e - o);
    }
};

// What parse may copy out of the file (section names, symbol names, loaded
// sections) before it calls the file broken: a hostile header can point
// thousands of entries at the same megabyte. A real image copies about its
// own size; this leaves room for any real one.
constexpr size_t kCopySlack = size_t(64) << 20;
constexpr size_t kCopyPerFileByte = 8;

// The end of a section's bytes in the file (clamped), for names inside it.
size_t sectionEnd(const ElfSection& s, size_t fileSize)
{
    const uint64_t e = uint64_t(s.offset) + s.size;
    return e > fileSize ? fileSize : static_cast<size_t>(e);
}

} // namespace

size_t utf8Length(const std::string& s)
{
    size_t n = 0;
    for (unsigned char c : s)
        if ((c & 0xC0) != 0x80)
            ++n;
    return n;
}

bool ElfImage::load(const std::string& path, ElfImage& out, std::string& err)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "[Errno 2] No such file or directory: '" + path + "'";
        return false;
    }
    // The header first (as pyelftools): a data file or a device picked by
    // mistake is refused before anything else is read.
    std::vector<uint8_t> bytes(52);
    f.read(reinterpret_cast<char*>(bytes.data()), 52);
    if (f.gcount() < 52 || bytes[0] != 0x7f || bytes[1] != 'E' || bytes[2] != 'L' || bytes[3] != 'F') {
        err = "Magic number does not match";
        return false;
    }
    // Then the rest, up to kMaxFileBytes (a FIFO or device that never ends
    // stops there too).
    f.seekg(0, std::ios::end);
    const std::streamoff total = f.good() ? std::streamoff(f.tellg()) : std::streamoff(-1);
    f.clear();
    if (total > std::streamoff(kMaxFileBytes)) {
        err = path + ": " + std::to_string(total) + " bytes, too large for a firmware ELF (the limit is "
              + std::to_string(kMaxFileBytes >> 20) + " MiB)";
        return false;
    }
    if (total >= 52) {
        f.seekg(52);
        bytes.reserve(static_cast<size_t>(total));
    }
    std::vector<char> buf(1 << 16);
    while (f) {
        f.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const size_t k = static_cast<size_t>(f.gcount());
        if (bytes.size() + k > kMaxFileBytes) {
            err = path + ": too large for a firmware ELF (the limit is " + std::to_string(kMaxFileBytes >> 20)
                  + " MiB)";
            return false;
        }
        bytes.insert(bytes.end(), buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(k));
    }
    return parse(std::move(bytes), path, out, err);
}

bool ElfImage::parse(std::vector<uint8_t> bytes, const std::string& path, ElfImage& out,
                     std::string& err)
{
    ElfImage img;
    img.path_ = path;
    img.bytes_ = std::move(bytes);
    const auto& b = img.bytes_;
    if (b.size() < 52 || b[0] != 0x7f || b[1] != 'E' || b[2] != 'L' || b[3] != 'F') {
        err = "Magic number does not match";
        return false;
    }
    if (b[4] != 1) {
        err = path + ": only 32-bit ELF images are supported";
        return false;
    }
    img.big_ = b[5] == 2;
    Reader r{b, img.big_};
    const uint32_t shoff = r.u32(32);
    const uint32_t shentsize = r.u16(46);
    uint32_t shnum = r.u16(48);
    uint32_t shstrndx = r.u16(50);
    if (shoff && shnum == 0)
        shnum = r.u32(shoff + 20);                  // extended numbering: sh_size of section 0
    if (shstrndx == 0xFFFF && shoff)
        shstrndx = r.u32(shoff + 24);               // sh_link of section 0
    if (!r.ok || (shnum && shentsize < 40)) {
        err = path + ": bad ELF header";
        return false;
    }
    size_t copyBudget = kCopySlack + kCopyPerFileByte * b.size();
    auto spend = [&](size_t n) {
        if (n > copyBudget) {
            err = path + ": broken ELF: its tables point at more data than the file holds";
            return false;
        }
        copyBudget -= n;
        return true;
    };
    for (uint32_t i = 0; i < shnum; ++i) {
        const size_t o = size_t(shoff) + size_t(i) * shentsize;
        ElfSection s;
        s.name = std::to_string(r.u32(o));          // resolved below
        s.type = r.u32(o + 4);
        s.flags = r.u32(o + 8);
        s.addr = r.u32(o + 12);
        s.offset = r.u32(o + 16);
        s.size = r.u32(o + 20);
        s.link = r.u32(o + 24);
        s.info = r.u32(o + 28);
        s.entsize = r.u32(o + 36);
        if (!r.ok) {
            err = path + ": truncated section header table";
            return false;
        }
        img.sections_.push_back(s);
    }
    const ElfSection* shstr = shstrndx < img.sections_.size() ? &img.sections_[shstrndx] : nullptr;
    for (ElfSection& s : img.sections_) {
        const uint32_t off = static_cast<uint32_t>(std::stoul(s.name));
        s.name = shstr ? r.cstr(size_t(shstr->offset) + off, sectionEnd(*shstr, b.size())) : std::string();
        if (!spend(s.name.size()))
            return false;
    }

    for (const ElfSection& s : img.sections_) {
        if (s.flags & SHF_ALLOC) {
            if (s.type != SHT_NOBITS && s.addr) {
                if (uint64_t(s.offset) + s.size <= b.size() && !spend(s.size))
                    return false;
                std::vector<uint8_t> data = img.sectionData(s);
                if (!data.empty())
                    img.segments_.push_back({s.addr, std::move(data)});
            }
        }
        if (s.type == SHT_SYMTAB) {
            const ElfSection* strtab = s.link < img.sections_.size() ? &img.sections_[s.link] : nullptr;
            const size_t strEnd = strtab ? sectionEnd(*strtab, b.size()) : 0;
            // Elf32_Sym is 16 bytes: a smaller stride is no symbol table
            // (entries would overlap; 1 makes one per byte).
            const uint32_t ent = s.entsize ? s.entsize : 16;
            if (ent < 16)
                continue;
            std::unordered_map<uint32_t, std::string> names;   // by string-table offset
            for (uint64_t o = 0; o + 16 <= s.size; o += ent) {
                const size_t p = size_t(s.offset) + o;
                ElfSymbol sym;
                const uint32_t nameOff = r.u32(p);
                sym.value = r.u32(p + 4);
                sym.size = r.u32(p + 8);
                sym.info = static_cast<uint8_t>(r.u8(p + 12));
                sym.other = static_cast<uint8_t>(r.u8(p + 13));
                sym.shndx = static_cast<uint16_t>(r.u16(p + 14));
                if (!r.ok)
                    break;
                if (strtab && nameOff) {
                    auto it = names.find(nameOff);
                    if (it == names.end())
                        it = names.emplace(nameOff, r.cstr(size_t(strtab->offset) + nameOff, strEnd)).first;
                    sym.name = it->second;
                }
                if (!spend(sym.name.size() + sizeof(ElfSymbol)))
                    return false;
                img.rawSymbols_.push_back(std::move(sym));
            }
        }
    }
    // Symbols only from SYMTAB sections that are allocatable or not: the
    // Python loop reads every SHT_SYMTAB, in section order.
    for (const ElfSymbol& sym : img.rawSymbols_) {
        if (sym.name.empty() || !sym.value)
            continue;
        auto it = img.symIndex_.find(sym.name);
        if (it == img.symIndex_.end()) {
            img.symIndex_.emplace(sym.name, img.symbols_.size());
            img.symbols_.emplace_back(sym.name, sym.value);
        } else {
            img.symbols_[it->second].second = sym.value;
        }
    }
    if (img.segments_.empty()) {
        err = "no loadable sections in " + path;
        return false;
    }
    QCryptographicHash h(QCryptographicHash::Sha256);
    h.addData(QByteArray::fromRawData(reinterpret_cast<const char*>(b.data()), static_cast<int>(b.size())));
    img.sha256_ = h.result().toHex().toStdString();
    img.finish();
    out = std::move(img);
    return true;
}

ElfImage ElfImage::fromSegments(std::vector<Segment> segs,
                                const std::vector<std::pair<std::string, uint32_t>>& syms)
{
    ElfImage img;
    img.path_ = "<memory>";
    img.segments_ = std::move(segs);
    for (const auto& [name, value] : syms) {
        ElfSymbol s;
        s.name = name;
        s.value = value;
        img.rawSymbols_.push_back(s);
        if (name.empty() || !value)
            continue;
        auto it = img.symIndex_.find(name);
        if (it == img.symIndex_.end()) {
            img.symIndex_.emplace(name, img.symbols_.size());
            img.symbols_.emplace_back(name, value);
        } else {
            img.symbols_[it->second].second = value;
        }
    }
    img.finish();
    return img;
}

void ElfImage::finish()
{
    symSorted_.clear();
    for (const auto& [name, value] : symbols_)
        if (name.empty() || name[0] != '$')
            symSorted_.emplace_back(value & ~1u, name);
    std::sort(symSorted_.begin(), symSorted_.end());

    // _function_table: rank (bind != GLOBAL, len(name), name), smallest wins
    std::map<uint32_t, std::tuple<std::tuple<bool, size_t, std::string>, uint32_t, std::string>> best;
    for (const ElfSymbol& s : rawSymbols_) {
        if (s.type() != STT_FUNC || s.name.empty() || !s.size)
            continue;
        const uint32_t a = s.value & ~1u;
        auto rank = std::make_tuple(s.bind() != STB_GLOBAL, utf8Length(s.name), s.name);
        auto it = best.find(a);
        if (it == best.end() || rank < std::get<0>(it->second))
            best[a] = {rank, static_cast<uint32_t>(a + s.size), s.name};
    }
    funcs_.clear();
    for (const auto& [a, v] : best)
        funcs_.push_back({a, std::get<1>(v), std::get<2>(v)});
}

const ElfSection* ElfImage::section(const std::string& name) const
{
    for (const ElfSection& s : sections_)
        if (s.name == name)
            return &s;
    return nullptr;
}

std::vector<uint8_t> ElfImage::sectionData(const ElfSection& s) const
{
    if (s.type == SHT_NOBITS || size_t(s.offset) + s.size > bytes_.size())
        return {};
    const uint8_t* p = bytes_.data() + s.offset;
    if (!(s.flags & SHF_COMPRESSED))
        return std::vector<uint8_t>(p, p + s.size);
    // Elf32_Chdr (ch_type, ch_size, ch_addralign) and a zlib stream, as
    // pyelftools' Section.data() inflates it (gcc -gz,
    // --compress-debug-sections). Other ch_types (zstd): pyelftools fails,
    // here the section reads empty.
    Reader r{bytes_, big_};
    const uint32_t type = r.u32(s.offset), size = r.u32(size_t(s.offset) + 4);
    if (!r.ok || s.size < 12 || type != ELFCOMPRESS_ZLIB || size > kMaxFileBytes)
        return {};
    std::vector<uint8_t> out(size);
    z_stream z{};
    if (inflateInit(&z) != Z_OK)
        return {};
    z.next_in = const_cast<Bytef*>(p + 12);
    z.avail_in = static_cast<uInt>(s.size - 12);
    z.next_out = out.data();
    z.avail_out = static_cast<uInt>(out.size());
    const int rc = inflate(&z, Z_FINISH);
    const size_t got = out.size() - z.avail_out;
    inflateEnd(&z);
    // decompressobj().decompress(data, ch_size), then its length must be
    // ch_size: the first ch_size bytes, whatever follows them
    if ((rc != Z_STREAM_END && rc != Z_OK && rc != Z_BUF_ERROR) || got != out.size())
        return {};
    out.resize(got);
    return out;
}

std::optional<uint32_t> ElfImage::resolve(const std::string& name) const
{
    auto it = symIndex_.find(name);
    if (it == symIndex_.end())
        return std::nullopt;
    return symbols_[it->second].second;
}

uint32_t ElfImage::base() const
{
    uint32_t b = 0xFFFFFFFFu;
    for (const Segment& s : segments_)
        b = std::min(b, s.addr);
    return b;
}

const Segment* ElfImage::segmentAt(uint32_t a) const
{
    for (const Segment& s : segments_)
        if (s.contains(a))
            return &s;
    return nullptr;
}

std::optional<std::string> ElfImage::symbolAt(uint32_t pc) const
{
    pc &= ~1u;
    const Segment* seg = segmentAt(pc);
    if (!seg)
        return std::nullopt;
    // bisect_right(table, (pc, "￿")) - 1
    static const std::string kMax = "\xEF\xBF\xBF";
    const std::pair<uint32_t, std::string> key{pc, kMax};
    size_t i = static_cast<size_t>(std::upper_bound(symSorted_.begin(), symSorted_.end(), key)
                                   - symSorted_.begin());
    if (i == 0)
        return std::nullopt;
    const auto& e = symSorted_[i - 1];
    if (e.first < seg->addr)
        return std::nullopt;
    return e.second;
}

} // namespace emu
