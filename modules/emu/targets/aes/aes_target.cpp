// The aes128 demo firmware (sca-sim-trace's firmware/aes128): a plain
// `ELF ENTRY --buf ...` run, so the target registers no capture replay.
#include "target_registry.h"

namespace emu {
namespace {

class AesTarget : public FirmwareTarget {
public:
    std::string name() const override { return "aes"; }
    bool matches(const ElfImage& img) const override
    {
        return img.resolve("aes128_encrypt_with_key").has_value() || img.resolve("aes128_encrypt").has_value();
    }
};

const RegisterFirmwareTarget reg(std::make_unique<AesTarget>());

} // namespace
} // namespace emu
