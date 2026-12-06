#include "reg_names.h"

#include <algorithm>
#include <cctype>
#include <map>
#include <tuple>
#include <vector>

namespace emu {
namespace {

struct Entry { const char* name; int id; };

// sorted by name (tools/gen_reg_names.py)
const Entry kRegs[] = {
#include "reg_names_table.inc"
};

// _reg_name_table's rank: (0, s) for sp/lr/pc, (1, s) for r0..r12,
// (2, len(s), s) otherwise.
std::tuple<int, size_t, std::string> rank(const std::string& s)
{
    if (s == "sp" || s == "lr" || s == "pc")
        return {0, 0, s};
    if (s.size() >= 2 && s[0] == 'r'
        && std::all_of(s.begin() + 1, s.end(), [](char c) { return c >= '0' && c <= '9'; })
        && s.size() <= 4 && std::stoi(s.substr(1)) <= 12)
        return {1, 0, s};
    return {2, s.size(), s};
}

const std::map<int, std::string>& nameTable()
{
    static const std::map<int, std::string> table = [] {
        std::map<int, std::string> t;
        for (const Entry& e : kRegs) {
            std::string n = e.name;
            auto it = t.find(e.id);
            if (it == t.end() || rank(n) < rank(it->second))
                t[e.id] = n;
        }
        return t;
    }();
    return table;
}

} // namespace

int ucRegFromName(std::string_view name)
{
    if (name.empty())
        return -1;
    std::string lower(name);
    for (char& c : lower) {
        // Python's str.upper() on the capstone name, compared against the
        // upper-case constant: the same as lower-casing ASCII both sides.
        if (static_cast<unsigned char>(c) >= 0x80)
            return -1;
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    const Entry* end = kRegs + sizeof(kRegs) / sizeof(kRegs[0]);
    const Entry* it = std::lower_bound(kRegs, end, lower,
        [](const Entry& e, const std::string& k) { return k.compare(e.name) > 0; });
    if (it != end && lower == it->name)
        return it->id;
    return -1;
}

std::string timelineRegName(int ucId)
{
    const auto& t = nameTable();
    auto it = t.find(ucId);
    if (it != t.end())
        return it->second;
    return "reg" + std::to_string(ucId);
}

} // namespace emu
