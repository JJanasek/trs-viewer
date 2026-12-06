// apply_plan (replay.py 520-567) and commit_key / read_labels
// (targets/sca25519.py 61-81): the host's command order on the device,
// every call unrecorded (the fast path, 2M-instruction limit).
#include "sca25519.h"

#include "emulate.h"

namespace emu::sca25519 {
namespace {

Status resolve(const Emulator& emu, const std::string& name, uint32_t& out)
{
    const auto a = emu.image().resolve(name);
    if (!a)
        return Status::error(missingSymbolText(emu.image(), name), "KeyError");
    out = *a;
    return Status::ok();
}

Status write(Emulator& emu, uint32_t addr, const void* p, size_t n)
{
    if (!emu.write(addr, p, n))
        return Status::error("Invalid memory write (UC_ERR_WRITE_UNMAPPED)", "unicorn.unicorn_py3.unicorn.UcError");
    return Status::ok();
}

Status fastCall(Emulator& emu, const std::string& fn, const std::vector<int64_t>& args, const RunContext& ctx)
{
    return emu.call(fn, args, false, false, kMaxInstructions, 0, nullptr, ctx);
}

Status srand(Emulator& emu, int64_t v, const RunContext& ctx)
{
    if (v < 0)
        return Status::error("srand() of a seed the host never sent", "AssertionError");
    return fastCall(emu, "srand", {v & 0xFFFFFFFF}, ctx);
}

} // namespace

Status commitKey(Emulator& emu, const Bytes& blob, const RunContext& ctx)
{
    if (blob.size() != 256)
        return Status::error("key blob must be 8x32 bytes, got " + std::to_string(blob.size()), "ValueError");
    uint32_t keyBuf;
    if (Status st = resolve(emu, "key_buf", keyBuf); !st)
        return st;
    if (Status st = write(emu, keyBuf, blob.data(), blob.size()); !st)
        return st;
    const uint8_t zeros[4] = {};
    uint32_t scratch;
    std::string err;
    if (!emu.alloc(4, zeros, scratch, err))
        return Status::error(err, "MemoryError");
    return fastCall(emu, "cmd_commit_key", {scratch, 1}, ctx);
}

std::vector<std::pair<std::string, Bytes>> readLabels(Emulator& emu,
                                                      const std::vector<std::pair<std::string, int>>& widths)
{
    std::vector<std::pair<std::string, Bytes>> out;
    const auto base = emu.image().resolve("g_sca_labels");
    if (!base)
        return out;
    for (const auto& [name, n] : widths) {
        const int off = labelOffset(name);
        if (off < 0)
            continue;
        Bytes b(static_cast<size_t>(n));
        emu.read(*base + static_cast<uint32_t>(off), b.data(), b.size());
        out.push_back({name, std::move(b)});
    }
    return out;
}

Status applyPlan(Emulator& emu, const ReplayPlan& plan, const RunContext& ctx, bool progress)
{
    auto say = [&](const std::string& s) {
        if (progress && ctx.status)
            ctx.status(s);
    };
    auto trigger = [&](int code) -> Status {
        uint32_t a;
        if (Status st = resolve(emu, "g_sca_trig_region", a); !st)
            return st;
        const uint8_t b = static_cast<uint8_t>(code);
        return write(emu, a, &b, 1);
    };
    auto i16 = [&](const char* sym, int64_t v) -> Status {
        uint32_t a;
        if (Status st = resolve(emu, sym, a); !st)
            return st;
        if (v < -32768 || v > 32767)
            return Status::error("int too big to convert", "OverflowError");
        const uint16_t u = static_cast<uint16_t>(static_cast<int16_t>(v));
        const uint8_t b[2] = {uint8_t(u), uint8_t(u >> 8)};
        return write(emu, a, b, 2);
    };
    if (Status st = trigger(plan.regionCode); !st)
        return st;
    if (Status st = i16("g_sca_trig_first", plan.first); !st)
        return st;
    if (Status st = i16("g_sca_trig_last", plan.last); !st)
        return st;
    uint32_t pointAddr;
    if (Status st = resolve(emu, "input_point", pointAddr); !st)
        return st;

    if (!plan.devSeed.isNull())
        if (Status st = srand(emu, static_cast<int64_t>(plan.devSeed.integer()), ctx); !st)
            return st;
    for (const Bytes& blob : plan.initBlobs)
        if (Status st = commitKey(emu, blob, ctx); !st)
            return st;
    uint32_t result;
    std::string err;
    if (!emu.alloc(32, nullptr, result, err))
        return Status::error(err, "MemoryError");
    if (plan.sanityRun) {
        if (Status st = trigger(trigRegionCode("full")); !st)
            return st;
        if (Status st = fastCall(emu, "crypto_scalarmult_base_curve25519", {result}, ctx); !st)
            return st;
        if (Status st = trigger(plan.regionCode); !st)
            return st;
        say("replay: sanity-check run");
    }
    const size_t runs = plan.runs();
    const size_t base = static_cast<size_t>(plan.trace + 1) - runs;
    for (size_t k = 0; k < runs; ++k) {
        const size_t j = base + k;
        for (const Bytes& blob : plan.keyBlobs[k])
            if (Status st = commitKey(emu, blob, ctx); !st)
                return st;
        if (Status st = write(emu, pointAddr, plan.points[j].data(), plan.points[j].size()); !st)
            return st;
        if (plan.seeds && (*plan.seeds)[k] >= 0)
            if (Status st = srand(emu, (*plan.seeds)[k], ctx); !st)
                return st;
        if (static_cast<int64_t>(j) == plan.trace)
            break;
        std::vector<int64_t> args = {result};
        if (plan.usePoint)
            args.push_back(pointAddr);
        if (Status st = fastCall(emu, plan.entry(), args, ctx); !st)
            return st;
        say("replay: run " + std::to_string(k + 1) + " of " + std::to_string(runs));
        if (ctx.progress)
            ctx.progress(0, static_cast<int64_t>(k + 1));
    }
    return Status::ok();
}

} // namespace emu::sca25519
