// install_bit_flip (targets/sca25519.py 98-157): a one-shot ranged write
// hook on the label's slot in g_sca_labels. When the firmware starts
// storing the label (before the store lands), every other copy of its known
// value in SRAM gets the bit flipped; overlapping copies are all patched.
#include "sca25519.h"

#include "emulate.h"
#include "py_compat.h"

#include <algorithm>
#include <memory>

namespace emu::sca25519 {

Status installBitFlip(Emulator& emu, const std::string& label, int bit, const Bytes& known,
                      std::shared_ptr<int> patched)
{
    const ElfImage& img = emu.image();
    const auto base = img.resolve("g_sca_labels");
    if (!base)
        return Status::error(missingSymbolText(img, "g_sca_labels"), "KeyError");
    const int off = labelOffset(label);
    if (off < 0)
        return Status::error(py::repr(label), "KeyError");
    // sram_region
    std::optional<std::pair<uint32_t, uint32_t>> sram;
    for (const auto& r : emu.board().regions)
        if (r.first == 0x20000000u) {
            sram = r;
            break;
        }
    if (!sram)
        return Status::error(emu.board().name + ": no SRAM region at 0x20000000", "ValueError");
    const uint32_t laddr = *base + static_cast<uint32_t>(off);
    const int width = labelWidth(label);
    auto done = std::make_shared<bool>(false);
    *patched = 0;
    const auto region = *sram;
    auto fire = [=](Emulator& e, uint32_t, int, int64_t) {
        if (*done)
            return;
        *done = true;
        const size_t n = static_cast<size_t>(labelWidth(label));
        Bytes want;
        if (!known.empty()) {
            want.assign(known.begin(), known.begin() + static_cast<long>(std::min(n, known.size())));
        } else {
            want.resize(n);
            e.read(laddr, want.data(), n);
        }
        if (std::all_of(want.begin(), want.end(), [](uint8_t b) { return b == 0; }))
            return;
        if (bit < 0 || bit >= 8 * static_cast<int>(want.size()))
            return;
        Bytes blob(region.second);
        e.read(region.first, blob.data(), blob.size());
        const size_t byte = static_cast<size_t>(bit / 8);
        const uint8_t mask = static_cast<uint8_t>(1u << (bit % 8));
        size_t start = 0;
        while (true) {
            auto it = std::search(blob.begin() + static_cast<long>(start), blob.end(), want.begin(), want.end());
            if (it == blob.end())
                break;
            const size_t k = static_cast<size_t>(it - blob.begin());
            start = k + 1;
            if (region.first + k == laddr)
                continue;
            Bytes p = want;
            p[byte] ^= mask;
            e.write(region.first + static_cast<uint32_t>(k), p.data(), p.size());
            ++*patched;
        }
    };
    if (!emu.addWriteHook(laddr, laddr + static_cast<uint32_t>(width) - 1, fire))
        return Status::error("hook_add failed", "unicorn.unicorn_py3.unicorn.UcError");
    return Status::ok();
}

} // namespace emu::sca25519
