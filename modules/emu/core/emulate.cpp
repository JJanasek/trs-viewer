#include "emulate.h"

#include "py_compat.h"

#include <algorithm>
#include <cstdio>

namespace emu {
namespace {

// "[hex(x) for x in tc.trigger_set]" as str() shows the list
std::string hexList(const std::vector<uint32_t>& v)
{
    std::string o = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        char b[16];
        std::snprintf(b, sizeof(b), "'0x%x'", v[i]);
        o += (i ? ", " : "") + std::string(b);
    }
    return o + "]";
}

std::string neverRaised(const EmuEntry& entry, const Board& tc)
{
    return entry.repr() + " never raised the trigger (" + tc.name + ": writes to "
        + hexList(tc.trigger_set) + ")";
}

std::string strip(const std::string& s)
{
    // str.strip(): ASCII whitespace (enough for command-line names)
    size_t a = 0, b = s.size();
    auto ws = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; };
    while (a < b && ws(s[a]))
        ++a;
    while (b > a && ws(s[b - 1]))
        --b;
    return s.substr(a, b - a);
}

} // namespace

std::string EmuEntry::repr() const
{
    if (address)
        return std::to_string(*address);
    return py::repr(name);
}

std::string EmulateResult::summary() const
{
    return std::to_string(trace.size()) + " instructions, " + std::to_string(trace.totalCycles())
        + " cycles (" + (triggered ? "trigger window" : "whole call") + ", " + target.name
        + ", cycle model " + target.cycle_model + ")";
}

std::string missingSymbolText(const ElfImage& img, const std::string& name)
{
    std::vector<std::string> names;
    for (const auto& s : img.symbols())
        names.push_back(s.first);
    std::sort(names.begin(), names.end());
    std::string have;
    for (size_t i = 0; i < names.size(); ++i)
        have += (i ? ", " : "") + names[i];
    return py::repr("symbol " + py::repr(name) + " not in firmware (have: " + have + ")");
}

Status parseSets(const std::vector<std::string>& specs, std::vector<SetWrite>& out)
{
    out.clear();
    for (const std::string& spec : specs) {
        // name, _, rest = spec.partition("="); value, _, size = rest.partition(":")
        const size_t eq = spec.find('=');
        const std::string name = spec.substr(0, eq);
        const std::string rest = eq == std::string::npos ? std::string() : spec.substr(eq + 1);
        const size_t colon = rest.find(':');
        const std::string value = rest.substr(0, colon);
        const std::string size = colon == std::string::npos ? std::string() : rest.substr(colon + 1);
        if (name.empty() || value.empty())
            return Status::error("--set " + py::repr(spec) + ": expected SYMBOL=VALUE[:SIZE]", "SystemExit");
        __int128 n = 4;
        if (!size.empty()) {
            const auto v = py::intBase10(size);
            if (!v)
                return Status::error("invalid literal for int() with base 10: " + py::repr(size), "ValueError");
            n = *v;
        }
        const auto v = py::intBase0(value);
        if (!v)
            return Status::error(py::intBase0Error(value), "ValueError");
        if (n < 0)
            return Status::error("negative shift count", "ValueError");
        if (n > 4096)
            return Status::error("--set " + py::repr(spec) + ": SIZE too large", "OverflowError");
        // (v & ((1 << 8n) - 1)).to_bytes(n, "little"): two's complement bytes
        std::vector<uint8_t> data(static_cast<size_t>(n));
        for (size_t i = 0; i < data.size(); ++i) {
            if (i < 16)
                data[i] = static_cast<uint8_t>(static_cast<unsigned __int128>(*v >> (8 * i)) & 0xFF);
            else
                data[i] = *v < 0 ? 0xFF : 0x00;
        }
        out.push_back({strip(name), std::move(data)});
    }
    return Status::ok();
}

Status applySets(Emulator& emu, const std::vector<SetWrite>& writes)
{
    for (const SetWrite& w : writes) {
        uint32_t addr;
        if (w.name.rfind("0x", 0) == 0) {
            const auto v = py::intBase0(w.name);
            if (!v)
                return Status::error("invalid literal for int() with base 16: " + py::repr(w.name), "ValueError");
            addr = static_cast<uint32_t>(*v);
        } else {
            const auto a = emu.image().resolve(w.name);
            if (!a)
                return Status::error(missingSymbolText(emu.image(), w.name), "KeyError");
            addr = *a;
        }
        if (!w.data.empty() && !emu.write(addr, w.data.data(), w.data.size()))
            return Status::error("Invalid memory write (UC_ERR_WRITE_UNMAPPED)", "unicorn.unicorn_py3.unicorn.UcError");
    }
    return Status::ok();
}

Status emulate(const ElfImage& img, const Board& board, const EmuEntry& entry,
               const EmulateOptions& opt, const RunContext& ctx, EmulateResult& out)
{
    if (opt.window != "auto" && opt.window != "trigger" && opt.window != "call")
        return Status::error("window must be 'auto', 'trigger' or 'call'", "ValueError");
    out = EmulateResult();
    std::string err;
    out.emu = Emulator::create(img, board, err);
    if (!out.emu)
        return Status::error(err, "ValueError");
    out.target = board;
    Emulator& e = *out.emu;

    std::vector<int64_t> regs;
    for (const EmuArg& a : opt.args) {
        if (a.isBytes) {
            uint32_t ptr = 0;
            if (!e.alloc(static_cast<uint32_t>(a.bytes.size()), a.bytes.data(), ptr, err))
                return Status::error(err, "MemoryError");
            regs.push_back(ptr);
            out.argPointers.push_back(ptr);
        } else {
            regs.push_back(static_cast<int64_t>(static_cast<uint64_t>(static_cast<unsigned __int128>(a.value))));
            out.argPointers.push_back(0);
        }
    }
    if (opt.setup) {
        Status st = opt.setup(e);
        if (!st)
            return st;
    }

    auto call = [&](std::optional<bool> record, std::optional<bool> rot, Trace& tr) {
        if (entry.address)
            return e.call(*entry.address, regs, record, rot, opt.maxInstructions, opt.maxRecord, &tr, ctx);
        return e.call(entry.name, regs, record, rot, opt.maxInstructions, opt.maxRecord, &tr, ctx);
    };
    if (opt.gate) {
        Status st = call(std::nullopt, true, out.trace);
        if (!st)
            return st;
        if (out.trace.empty())
            return Status::error(neverRaised(entry, board));
        out.triggered = true;
        return Status::ok();
    }
    Status st = call(true, false, out.trace);
    if (!st)
        return st;
    const bool any = out.trace.anyTrigger();
    const bool useTrigger = opt.window == "trigger" || (opt.window == "auto" && any);
    if (opt.window == "trigger" && !any)
        return Status::error(neverRaised(entry, board));
    if (useTrigger)
        out.trace.window();
    out.triggered = useTrigger;
    return Status::ok();
}

} // namespace emu
