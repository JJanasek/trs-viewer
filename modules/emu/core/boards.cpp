#include "boards.h"

#include <algorithm>
#include <cstdio>

namespace emu {
namespace {

std::string hex8(uint32_t v)
{
    char b[16];
    std::snprintf(b, sizeof(b), "0x%08x", v);
    return b;
}

Board sam4s()
{
    Board b;
    b.name = "CW308-ATSAM4S";
    b.regions = {{0x00400000, 0x00100000}, {0x20000000, 0x00020000},
                 {0x40000000, 0x10000000}, {0xE000E000, 0x00001000}};
    b.flash_base = 0x00400000;
    b.stack_top = 0x20001608;
    b.heap_base = 0x20002000;
    b.heap_limit = 0x20010000;
    b.return_magic = 0x0040FFF0;
    b.cycle_model = "cortex-m4";
    b.flash_range = {0x00400000, 0x00500000};
    b.fetch_line_bytes = 16;
    b.trigger_set = {0x400E0E30};
    b.trigger_clear = {0x400E0E34};
    b.trigger_mask = 0x80;
    b.cpu = "cortex-m4";
    return b;
}

Board stm32f3Table()
{
    Board b;
    b.name = "CW308-STM32F303";
    b.regions = {{0x08000000, 0x00040000}, {0x20000000, 0x00010000},
                 {0x40000000, 0x10000000}, {0xE000E000, 0x00001000}};
    b.flash_base = 0x08000000;
    b.stack_top = 0x20009F00;
    b.heap_base = 0x20001000;
    b.heap_limit = 0x20009000;
    b.return_magic = 0x0800FFF0;
    b.cycle_model = "cortex-m4";
    b.flash_contention = true;
    b.branch_compare_penalty = true;
    b.trigger_set = {0x48000018};
    b.trigger_clear = {0x48000028};
    b.trigger_mask = 0x1000;
    b.cpu = "cortex-m4";
    return b;
}

Board simM3()
{
    Board b;
    b.name = "sim-cortex-m3";
    b.regions = {{0x08000000, 0x00020000}, {0x20000000, 0x00010000}, {0x40020000, 0x00001000}};
    b.flash_base = 0x08000000;
    b.stack_top = 0x2000FF00;
    b.heap_base = 0x20000100;
    b.heap_limit = 0x2000FB00;
    b.return_magic = 0x0800FFF0;
    b.trigger_set = {0x40020000};
    b.trigger_level = true;
    return b;
}

struct Named { std::string cli; Board board; };

const std::vector<Named>& table()
{
    static const std::vector<Named> t = [] {
        std::vector<Named> v;
        Board m = stm32f3Table();
        m.name = "CW308-STM32F303-measured";
        m.cycle_model = "cortex-m4-measured";
        m.flash_contention = false;
        m.branch_compare_penalty = false;
        v.push_back({"stm32f3", m});
        v.push_back({"stm32f3-table", stm32f3Table()});
        v.push_back({"sam4s", sam4s()});
        Board r = sam4s();
        r.name = "CW308-ATSAM4S-refill";
        r.refill_on_pc_write = true;
        v.push_back({"sam4s-refill", r});
        v.push_back({"sim-m3", simM3()});
        return v;
    }();
    return t;
}

bool inSegments(const ElfImage& img, uint32_t a)
{
    return img.segmentAt(a) != nullptr;
}

} // namespace

const Board* boardByCliName(const std::string& name)
{
    for (const Named& n : table())
        if (n.cli == name)
            return &n.board;
    return nullptr;
}

const std::vector<std::string>& boardCliNames()
{
    static const std::vector<std::string> names = [] {
        std::vector<std::string> v;
        for (const Named& n : table())
            v.push_back(n.cli);
        return v;
    }();
    return names;
}

bool targetFor(const ElfImage& img, Board& out, std::string& err)
{
    const uint32_t base = img.base();
    if (base >= 0x08000000 && base < 0x08100000) {
        out = *boardByCliName("stm32f3");
        return true;
    }
    if (base >= 0x00400000 && base < 0x00500000) {
        out = *boardByCliName("sam4s");
        return true;
    }
    // sorted(TARGETS) as Python prints a list of str
    err = "cannot tell the board from an image linked at " + hex8(base)
        + "; pass target= one of ['sam4s', 'sam4s-refill', 'sim-m3', 'stm32f3', 'stm32f3-table']"
          " or a TargetConfig";
    return false;
}

bool stackFromElf(const Board& tc, const ElfImage& img, Board& out, std::string& err)
{
    out = tc;
    const auto top = img.resolve("_estack");
    if (!top || *top == tc.stack_top)
        return true;
    bool inside = false;
    for (const auto& [b, n] : tc.regions)
        if (uint64_t(b) <= *top && uint64_t(*top) <= uint64_t(b) + n)
            inside = true;
    if (!inside)
        return true;
    const uint32_t floor = std::max({*top, img.resolve("end").value_or(0), img.resolve("_ebss").value_or(0)});
    uint32_t heap = tc.heap_base;
    if (floor > heap) {
        heap = static_cast<uint32_t>((uint64_t(floor) + 15) & ~uint64_t(15));
        if (heap >= tc.heap_limit) {
            err = "the image's stack/.bss end at " + hex8(floor)
                + ", above the board's argument area (up to " + hex8(tc.heap_limit) + ")";
            return false;
        }
    }
    out.stack_top = *top;
    out.heap_base = heap;
    return true;
}

bool freeReturnMagic(const Board& tc, const ElfImage& img, Board& out, std::string& err)
{
    out = tc;
    const uint32_t magic = tc.return_magic & ~1u;
    if (!inSegments(img, magic))
        return true;
    uint64_t lo = 0, hi = 0;
    bool found = false;
    for (const auto& [b, s] : tc.regions)
        if (b <= tc.flash_base && tc.flash_base - b < s) {
            lo = b;
            hi = uint64_t(b) + s;
            found = true;
            break;
        }
    if (!found) {
        err = "StopIteration";          // next() on an empty generator
        return false;
    }
    for (int64_t cand = int64_t(hi) - 0x10; cand > int64_t(lo); cand -= 0x1000)
        if (!inSegments(img, static_cast<uint32_t>(cand))) {
            out.return_magic = static_cast<uint32_t>(cand);
            return true;
        }
    err = "no free address for the return sentinel in flash";
    return false;
}

bool resolveBoard(const ElfImage& img, const Board* given, std::optional<bool> strict,
                  std::optional<bool> refill, Board& out, std::string& err)
{
    Board tc;
    if (given)
        tc = *given;
    else if (!targetFor(img, tc, err))
        return false;
    if (strict)
        tc.strict_window = *strict;
    if (refill) {
        if (*refill && tc.measured()) {
            err = "--refill applies to the modelled cycle targets, not " + tc.name + " (measured costs)";
            return false;
        }
        tc.refill_on_pc_write = *refill;
    }
    Board s;
    if (!stackFromElf(tc, img, s, err))
        return false;
    return freeReturnMagic(s, img, out, err);
}

} // namespace emu
