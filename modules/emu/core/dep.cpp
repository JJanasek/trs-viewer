#include "dep.h"

#include "emulate.h"
#include "py_compat.h"
#include "timeline_writer.h"

#include <algorithm>

namespace emu {
namespace {

std::string strip(const std::string& s)
{
    size_t a = 0, b = s.size();
    auto ws = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; };
    while (a < b && ws(s[a]))
        ++a;
    while (b > a && ws(s[b - 1]))
        --b;
    return s.substr(a, b - a);
}

// (addr, data) beats per row in [lo, hi), in table order
std::map<uint32_t, std::vector<std::pair<uint32_t, int64_t>>> beatsByRow(const Trace& t, size_t lo, size_t hi)
{
    std::map<uint32_t, std::vector<std::pair<uint32_t, int64_t>>> out;
    for (const TraceBeat& b : t.beats)
        if (b.row >= lo && b.row < hi)
            out[b.row].emplace_back(b.addr, b.data);
    return out;
}

} // namespace

bool parseDepBits(const std::string& spec, int64_t first, int64_t last, std::vector<int64_t>& bits,
                  std::string& err)
{
    const int64_t lo = std::min(first, last), hi = std::max(first, last);
    bits.clear();
    if (spec == "auto") {
        for (int64_t v = hi; v >= lo; --v)
            bits.push_back(v);
        return true;
    }
    size_t start = 0;
    while (true) {
        const size_t comma = spec.find(',', start);
        const std::string part = strip(spec.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
        const size_t dash = part.find('-');
        const std::string a = part.substr(0, dash);
        const auto x = py::intBase10(a);
        std::optional<__int128> y = x;
        if (dash != std::string::npos)
            y = py::intBase10(part.substr(dash + 1));
        if (!x || !y) {
            err = "--dep-bits " + py::repr(spec) + ": expected auto or bits like 62,61 or 62-60";
            return false;
        }
        const int64_t xv = static_cast<int64_t>(*x), yv = static_cast<int64_t>(*y);
        const int64_t step = xv >= yv ? -1 : 1;
        std::vector<int64_t> add;
        for (int64_t v = xv; v != yv + step; v += step)
            if (std::find(bits.begin(), bits.end(), v) == bits.end())
                add.push_back(v);
        bits.insert(bits.end(), add.begin(), add.end());
        if (comma == std::string::npos)
            break;
        start = comma + 1;
    }
    std::string bad;
    for (int64_t v : bits)
        if (v < lo || v > hi)
            bad += (bad.empty() ? "" : ", ") + std::to_string(v);
    if (!bad.empty()) {
        err = "--dep-bits: " + bad + " not among the recorded iterations " + std::to_string(hi) + ".."
            + std::to_string(lo);
        return false;
    }
    return true;
}

std::optional<size_t> depSplit(const Trace& base, const Trace& flip)
{
    const size_t n = std::min(base.size(), flip.size());
    for (size_t i = 0; i < n; ++i)
        if ((base.rows[i].pc & ~1u) != (flip.rows[i].pc & ~1u))
            return i;
    if (flip.size() != base.size())
        return n;
    return std::nullopt;
}

std::vector<std::string> depRows(const Trace& base, const Trace& flip, int64_t lo, int64_t hi)
{
    const size_t nb = base.size();
    std::vector<std::string> tags(nb);
    const size_t n = std::min(nb, flip.size());
    const auto split = depSplit(base, flip);
    const size_t stop = split ? *split : nb;
    lo = std::max<int64_t>(lo, 0);
    const int64_t e = std::min<int64_t>({hi, static_cast<int64_t>(stop), static_cast<int64_t>(n)});
    if (lo < e) {
        const size_t L = static_cast<size_t>(lo), E = static_cast<size_t>(e);
        std::vector<char> addr(E - L), val(E - L);
        for (size_t i = L; i < E; ++i) {
            const TraceRow& b = base.rows[i];
            const TraceRow& f = flip.rows[i];
            addr[i - L] = b.addr != f.addr;
            val[i - L] = b.op1 != f.op1 || b.op2 != f.op2 || b.op3 != f.op3 || b.res != f.res
                || b.res2 != f.res2 || b.data != f.data;
        }
        auto bb = beatsByRow(base, L, E), bf = beatsByRow(flip, L, E);
        std::vector<uint32_t> rows;
        for (const auto& kv : bb)
            rows.push_back(kv.first);
        for (const auto& kv : bf)
            rows.push_back(kv.first);
        std::sort(rows.begin(), rows.end());
        rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
        static const std::vector<std::pair<uint32_t, int64_t>> none;
        for (uint32_t r : rows) {
            auto ib = bb.find(r), iff = bf.find(r);
            const auto& xb = ib == bb.end() ? none : ib->second;
            const auto& xf = iff == bf.end() ? none : iff->second;
            bool sameAddr = xb.size() == xf.size();
            for (size_t k = 0; sameAddr && k < xb.size(); ++k)
                sameAddr = xb[k].first == xf[k].first;
            if (!sameAddr)
                addr[r - L] = 1;
            else if (xb != xf)
                val[r - L] = 1;
        }
        for (size_t k = 0; k < addr.size(); ++k)
            if (addr[k] || val[k])
                tags[L + k] = addr[k] ? "a" : "v";
    }
    if (split && nb) {
        const int64_t r = std::min<int64_t>(std::max<int64_t>(static_cast<int64_t>(*split) - 1, 0),
                                            static_cast<int64_t>(nb) - 1);
        tags[static_cast<size_t>(r)] = "c";
    }
    return tags;
}

void mergeDep(std::vector<std::string>& acc, const std::vector<std::string>& tags, int64_t bit)
{
    for (size_t i = 0; i < tags.size() && i < acc.size(); ++i)
        if (!tags[i].empty())
            acc[i] = acc[i].empty() ? tags[i] + std::to_string(bit) : acc[i] + " " + tags[i] + std::to_string(bit);
}

Status iterationRows(const Trace& tr, const ElfImage& img, const std::string& function, int64_t first,
                     int64_t last, std::vector<std::pair<int64_t, std::pair<int64_t, int64_t>>>& out,
                     std::vector<std::string>& notes)
{
    out.clear();
    const auto sym = img.resolve(function);
    if (!sym)
        return Status::error(missingSymbolText(img, function), "KeyError");
    const uint32_t start = *sym & ~1u;
    const size_t n = tr.size();
    std::vector<int64_t> entries;
    for (size_t i = 0; i < n; ++i)
        if ((tr.rows[i].pc & ~1u) == start)
            entries.push_back(static_cast<int64_t>(i));
    const int64_t want = (first > last ? first - last : last - first) + 1;
    if (entries.empty() || static_cast<int64_t>(entries.size()) != want)
        return Status::ok();
    const int64_t step = first >= last ? -1 : 1;
    // the timeline's function resolver over rows 0..entries[0]
    const auto& funcs = img.sizedFunctions();
    std::vector<uint32_t> fstarts;
    for (const auto& f : funcs)
        fstarts.push_back(f.start);
    std::vector<std::string> fns;
    std::vector<uint32_t> pcs(n);
    std::vector<int64_t> starts(n);
    int64_t c = 0;
    for (size_t i = 0; i < n; ++i) {
        pcs[i] = tr.rows[i].pc & ~1u;
        starts[i] = c;
        c += tr.rows[i].cycles;
    }
    for (size_t i = 0; i <= static_cast<size_t>(entries[0]); ++i) {
        const uint32_t pc = pcs[i];
        const size_t j = py::bisectRight(fstarts, pc);
        if (j > 0 && pc < funcs[j - 1].end)
            fns.push_back(funcs[j - 1].name);
        else
            fns.push_back(img.symbolAt(pc).value_or(""));
    }
    const json::Value heads = iterationHeads(pcs, starts, fns, entries, first, last);
    if (!heads.items().empty()) {
        std::vector<int64_t> edges;
        for (const json::Value& h : heads.items())
            edges.push_back(static_cast<int64_t>(h.find("row")->integer()));
        edges.push_back(static_cast<int64_t>(n));
        for (size_t k = 0; k < heads.items().size(); ++k)
            out.push_back({static_cast<int64_t>(heads.items()[k].find("bit")->integer()), {edges[k], edges[k + 1]}});
        return Status::ok();
    }
    notes.push_back("dep: no iteration head was found, so each bit's rows are approximate (its entry of "
                    + function + " shifted back): rows near the iteration edges may be credited to the "
                                 "neighbouring bit");
    const int64_t off = entries[0];
    std::vector<int64_t> edges;
    for (int64_t e : entries)
        edges.push_back(e - off);
    edges.push_back(static_cast<int64_t>(n));
    for (size_t k = 0; k < entries.size(); ++k)
        out.push_back({first + step * static_cast<int64_t>(k), {edges[k], edges[k + 1]}});
    return Status::ok();
}

} // namespace emu
