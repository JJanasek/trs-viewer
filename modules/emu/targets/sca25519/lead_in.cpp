// lead_in_cycles (replay.py 633-678): for region 'full', the cycles from
// the trigger edge in cmd_go to the scalar multiplication's first
// instruction, measured on a fresh emulator with both entries and
// simpleserial_put stubbed by `bx lr`, for SimpleSerial v1 then v2.
#include "sca25519.h"

namespace emu::sca25519 {

std::optional<int64_t> leadInCycles(const ElfImage& img, const Board& board, const std::string& entry,
                                    bool usePoint, const std::string& caller)
{
    const auto want = img.resolve(entry);
    if (!want)
        return std::nullopt;
    std::vector<uint32_t> stubs;
    for (const char* n : {"crypto_scalarmult_curve25519", "crypto_scalarmult_base_curve25519", "simpleserial_put"}) {
        const auto a = img.resolve(n);
        if (!a)
            return std::nullopt;
        stubs.push_back(*a & ~1u);
    }
    const auto region = img.resolve("g_sca_trig_region");
    if (!img.resolve(caller) || !region)
        return std::nullopt;
    const uint8_t bxLr[2] = {0x70, 0x47};
    const uint8_t flag[4] = {static_cast<uint8_t>(usePoint ? 1 : 0), 0, 0, 0};
    RunContext ctx;
    for (int conv = 0; conv < 2; ++conv) {
        std::string err;
        auto emu = Emulator::create(img, board, err);
        if (!emu)
            return std::nullopt;
        for (uint32_t a : stubs)
            emu->write(a, bxLr, 2);
        const uint8_t full = static_cast<uint8_t>(trigRegionCode("full"));
        emu->write(*region, &full, 1);
        uint32_t data;
        if (!emu->alloc(4, flag, data, err))
            return std::nullopt;
        const std::vector<int64_t> args = conv == 0 ? std::vector<int64_t>{data, 1}
                                                    : std::vector<int64_t>{'g', 0, 1, data};
        Trace tr;
        Status st = emu->call(caller, args, std::nullopt, true, 200'000, 0, &tr, ctx);
        if (!st)
            continue;
        int64_t sum = 0;
        for (const TraceRow& r : tr.rows) {
            if ((r.pc & ~1u) == (*want & ~1u))
                return sum;
            sum += r.cycles;
        }
    }
    return std::nullopt;
}

} // namespace emu::sca25519
