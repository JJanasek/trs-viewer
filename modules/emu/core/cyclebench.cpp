#include "cyclebench.h"

#include "emulator.h"

#include <cstdio>
#include <unordered_map>

namespace emu {

const std::vector<std::string>& cyclebenchVariants()
{
    static const std::vector<std::string> v = {
        "sam4s", "sam4s-refill", "sam4s-legacy", "sam4s-skipcost1", "measured-on-sam4s-map",
        "table-m4-contention-on-sam4s-map"};
    return v;
}

bool cyclebenchBoard(const ElfImage& img, const std::string& variant, Board& out, std::string& err)
{
    Board tc = *boardByCliName("sam4s");
    tc.strict_window = true;
    if (variant == "sam4s") {
    } else if (variant == "sam4s-refill") {
        tc.refill_on_pc_write = true;
    } else if (variant == "sam4s-legacy") {
        tc.strict_window = false;
    } else if (variant == "sam4s-skipcost1") {
        tc.skipped_cost = 1;
    } else if (variant == "measured-on-sam4s-map") {
        tc.cycle_model = "cortex-m4-measured";
        tc.fetch_line_bytes = 0;
    } else if (variant == "table-m4-contention-on-sam4s-map") {
        tc.flash_contention = true;
        tc.branch_compare_penalty = true;
        tc.fetch_line_bytes = 0;
    } else {
        err = "unknown variant " + variant;
        return false;
    }
    Board s;
    return stackFromElf(tc, img, s, err) && freeReturnMagic(s, img, out, err);
}

bool runCyclebench(const ElfImage& img, const std::string& variant, std::vector<BenchSnippet>& out,
                   std::string& err, const RunContext& ctx)
{
    out.clear();
    Board tc;
    if (!cyclebenchBoard(img, variant, tc, err))
        return false;
    auto emu = Emulator::create(img, tc, err);
    if (!emu)
        return false;

    // by_addr = {v & ~1: k for k, v in fw.symbols.items() if k.startswith(...)}
    std::unordered_map<uint32_t, std::string> byAddr;
    for (const auto& [name, value] : img.symbols()) {
        const char c = name.empty() ? 0 : name[0];
        if (name.size() >= 2 && name[1] == '_'
            && (c == 'b' || c == 'r' || c == 't' || c == 'p' || c == 'u' || c == 'a'))
            byAddr[value & ~1u] = name;
    }
    std::vector<uint32_t> table;
    for (const char* t : {"bench", "prefix"}) {
        const auto cnt = img.resolve(std::string(t) + "_count");
        const auto tab = img.resolve(std::string(t) + "_table");
        if (!cnt || !tab) {
            err = std::string("symbol '") + t + "_count' or '" + t + "_table' not in firmware";
            return false;
        }
        uint32_t n = 0;
        emu->read(*cnt, &n, 4);
        std::vector<uint32_t> v(n);
        if (n && !emu->read(*tab, v.data(), 4 * size_t(n))) {
            err = std::string("cannot read ") + t + "_table";
            return false;
        }
        table.insert(table.end(), v.begin(), v.end());
    }
    for (size_t i = 0; i < table.size(); ++i) {
        Trace tr;
        Status st = emu->call("bench_core", {static_cast<int64_t>(i)}, false, true, kMaxInstructions, 0,
                              &tr, ctx);
        if (!st) {
            err = st.message;
            return false;
        }
        char idx[32];
        std::snprintf(idx, sizeof(idx), "%03zu_", i);
        BenchSnippet s;
        auto it = byAddr.find(table[i] & ~1u);
        if (it != byAddr.end()) {
            s.name = idx + it->second;
        } else {
            char h[16];
            std::snprintf(h, sizeof(h), "0x%x", table[i]);
            s.name = idx + std::string(h);
        }
        for (size_t k = 0; k < tr.size(); ++k)
            s.rows.push_back({tr.rows[k].pc, tr.rows[k].cycles, tr.rows[k].skipped, tr.mnemonic(k)});
        out.push_back(std::move(s));
    }
    return true;
}

std::string jsonString(const std::string& s)
{
    std::string o = "\"";
    for (size_t i = 0; i < s.size(); ++i) {
        const auto c = static_cast<unsigned char>(s[i]);
        switch (c) {
        case '"': o += "\\\""; break;
        case '\\': o += "\\\\"; break;
        case '\n': o += "\\n"; break;
        case '\r': o += "\\r"; break;
        case '\t': o += "\\t"; break;
        case '\b': o += "\\b"; break;
        case '\f': o += "\\f"; break;
        default:
            if (c < 0x20) {
                char b[8];
                std::snprintf(b, sizeof(b), "\\u%04x", c);
                o += b;
            } else if (c < 0x80) {
                o += static_cast<char>(c);
            } else {
                // decode one UTF-8 sequence, write \uXXXX (surrogate pairs above the BMP)
                uint32_t cp = 0;
                int extra = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : 1;
                cp = c & (0x3F >> extra);
                for (int k = 0; k < extra && i + 1 < s.size(); ++k)
                    cp = (cp << 6) | (static_cast<unsigned char>(s[++i]) & 0x3F);
                char b[16];
                if (cp >= 0x10000) {
                    cp -= 0x10000;
                    std::snprintf(b, sizeof(b), "\\u%04x\\u%04x", 0xD800 + (cp >> 10), 0xDC00 + (cp & 0x3FF));
                } else {
                    std::snprintf(b, sizeof(b), "\\u%04x", cp);
                }
                o += b;
            }
        }
    }
    return o + "\"";
}

std::string cyclebenchJson(const std::vector<BenchSnippet>& snippets)
{
    std::string o = "{";
    for (size_t i = 0; i < snippets.size(); ++i) {
        if (i)
            o += ",";
        o += jsonString(snippets[i].name) + ":[";
        const auto& rows = snippets[i].rows;
        for (size_t k = 0; k < rows.size(); ++k) {
            if (k)
                o += ",";
            o += "[" + std::to_string(rows[k].pc) + "," + std::to_string(rows[k].cycles) + ","
               + std::to_string(rows[k].skipped) + "," + jsonString(rows[k].mnemonic) + "]";
        }
        o += "]";
    }
    return o + "}";
}

} // namespace emu
