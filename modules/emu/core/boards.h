// Target boards: sca-sim-trace's TargetConfig and the five CLI boards, plus
// the adjustments api.emulate makes to a board for one image.
#pragma once

#include "elf_image.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace emu {

struct Board {
    std::string name;
    std::vector<std::pair<uint32_t, uint32_t>> regions;   // (base, size)
    uint32_t flash_base = 0;
    uint32_t stack_top = 0;
    uint32_t heap_base = 0;
    uint32_t heap_limit = 0;
    uint32_t return_magic = 0;
    std::string cycle_model = "cortex-m3";
    bool flash_contention = false;
    std::pair<uint32_t, uint32_t> flash_range{0x08000000, 0x08040000};
    bool branch_compare_penalty = false;
    int fetch_line_bytes = 0;
    int skipped_cost = 0;
    std::vector<uint32_t> trigger_set;
    std::vector<uint32_t> trigger_clear;
    uint32_t trigger_mask = 0xFFFFFFFF;
    std::string cpu = "legacy-a15";
    bool trigger_level = false;
    bool strict_window = false;
    bool refill_on_pc_write = false;

    bool mclass() const { return cpu != "legacy-a15"; }
    bool measured() const { return cycle_model == "cortex-m4-measured"; }
};

// "sam4s", "sam4s-refill", "stm32f3", "stm32f3-table", "sim-m3"; nullptr otherwise
const Board* boardByCliName(const std::string& name);
// the CLI names, in api.TARGETS order
const std::vector<std::string>& boardCliNames();

// api.target_for: the board from the lowest segment address
bool targetFor(const ElfImage& img, Board& out, std::string& err);
// api._stack_from_elf
bool stackFromElf(const Board& tc, const ElfImage& img, Board& out, std::string& err);
// api._free_return_magic
bool freeReturnMagic(const Board& tc, const ElfImage& img, Board& out, std::string& err);

// api.emulate's target resolution: given (or target_for), strict_window
// (nullopt: the board's), refill (true: on, an error on the measured model;
// nullopt: unchanged), then _stack_from_elf and _free_return_magic.
bool resolveBoard(const ElfImage& img, const Board* given, std::optional<bool> strict,
                  std::optional<bool> refill, Board& out, std::string& err);

} // namespace emu
