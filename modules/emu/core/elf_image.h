// An ELF32 firmware image as sca-sim-trace's Firmware.load_elf sees it.
//
// Segments are the allocatable sections that carry file content (SHF_ALLOC,
// not SHT_NOBITS, sh_addr != 0, non-empty), at their VMA, in section order:
// a SAM4S `.relocate` section is typed SHT_REL and still loads. Symbols are
// every SHT_SYMTAB entry with a name and a non-zero value; a later duplicate
// name overwrites the value but keeps the first position (Python dict).
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace emu {

struct ElfSection {
    std::string name;
    uint32_t type = 0, flags = 0, addr = 0, offset = 0, size = 0, link = 0, info = 0, entsize = 0;
};

struct ElfSymbol {
    std::string name;
    uint32_t value = 0, size = 0;
    uint8_t info = 0, other = 0;
    uint16_t shndx = 0;
    int type() const { return info & 0xF; }     // STT_*
    int bind() const { return info >> 4; }      // STB_*
};

struct Segment {
    uint32_t addr = 0;
    std::vector<uint8_t> data;
    bool contains(uint32_t a) const { return a >= addr && a - addr < data.size(); }
};

struct SizedFunction {
    uint32_t start = 0, end = 0;
    std::string name;
};

class ElfImage {
public:
    static constexpr uint32_t SHT_SYMTAB = 2, SHT_NOBITS = 8, SHF_ALLOC = 2, SHF_COMPRESSED = 0x800;
    static constexpr uint32_t ELFCOMPRESS_ZLIB = 1;
    // the largest file load() reads (a firmware ELF with debug info is a
    // few MiB; a data file picked by mistake is refused, not read)
    static constexpr size_t kMaxFileBytes = size_t(512) << 20;
    static constexpr int STT_FUNC = 2, STB_GLOBAL = 1;

    // Parse an ELF32 (LE or BE) file. false with err set on failure; "no
    // loadable sections in PATH" as Python says when nothing loads. The
    // magic is checked before the rest is read; files over kMaxFileBytes
    // and tables that would copy far more than the file holds (a broken or
    // hostile ELF) are refused.
    static bool load(const std::string& path, ElfImage& out, std::string& err);
    // Parse from memory (path is only used in messages).
    static bool parse(std::vector<uint8_t> bytes, const std::string& path, ElfImage& out,
                      std::string& err);
    // A synthetic image (tests): segments and symbols in the given order.
    static ElfImage fromSegments(std::vector<Segment> segs,
                                 const std::vector<std::pair<std::string, uint32_t>>& syms);

    const std::string& path() const { return path_; }
    const std::string& sha256() const { return sha256_; }      // hex of the file bytes
    bool bigEndian() const { return big_; }
    const std::vector<uint8_t>& bytes() const { return bytes_; }
    const std::vector<ElfSection>& sections() const { return sections_; }
    const ElfSection* section(const std::string& name) const;
    // the section's bytes (empty for NOBITS or out of range); an
    // SHF_COMPRESSED (zlib) section inflated, as pyelftools reads it
    std::vector<uint8_t> sectionData(const ElfSection& s) const;
    const std::vector<Segment>& segments() const { return segments_; }
    // every SHT_SYMTAB entry, in file order (index 0 and nameless ones too)
    const std::vector<ElfSymbol>& rawSymbols() const { return rawSymbols_; }

    // Firmware.symbols, in dict order: (name, value) with the Thumb bit kept
    const std::vector<std::pair<std::string, uint32_t>>& symbols() const { return symbols_; }
    std::optional<uint32_t> resolve(const std::string& name) const;   // raw value
    // min segment address (Firmware.base)
    uint32_t base() const;
    // the segment holding a (first match), or nullptr
    const Segment* segmentAt(uint32_t a) const;

    // Firmware.symbol_at: the nearest symbol at or below pc (Thumb bit and
    // "$" mapping symbols ignored) within pc's segment; at one address the
    // code-point-greatest name. Empty optional for none.
    std::optional<std::string> symbolAt(uint32_t pc) const;

    // timeline._function_table: STT_FUNC with a name and a size, one per
    // start address (GLOBAL first, then shortest, then alphabetical), sorted.
    const std::vector<SizedFunction>& sizedFunctions() const { return funcs_; }

private:
    void finish();

    std::string path_, sha256_;
    bool big_ = false;
    std::vector<uint8_t> bytes_;
    std::vector<ElfSection> sections_;
    std::vector<Segment> segments_;
    std::vector<ElfSymbol> rawSymbols_;
    std::vector<std::pair<std::string, uint32_t>> symbols_;
    std::unordered_map<std::string, size_t> symIndex_;
    std::vector<std::pair<uint32_t, std::string>> symSorted_;   // symbol_at table
    std::vector<SizedFunction> funcs_;
};

// Number of code points of UTF-8 text (Python's len(str)).
size_t utf8Length(const std::string& s);

} // namespace emu
