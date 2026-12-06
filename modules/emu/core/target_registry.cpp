#include "target_registry.h"

namespace emu {
namespace {
std::vector<std::unique_ptr<FirmwareTarget>>& registry()
{
    static std::vector<std::unique_ptr<FirmwareTarget>> r;
    return r;
}
} // namespace

RegisterFirmwareTarget::RegisterFirmwareTarget(std::unique_ptr<FirmwareTarget> t)
{
    registry().push_back(std::move(t));
}

const std::vector<std::unique_ptr<FirmwareTarget>>& firmwareTargets() { return registry(); }

const FirmwareTarget* firmwareTarget(const std::string& name)
{
    for (const auto& t : registry())
        if (t->name() == name)
            return t.get();
    return nullptr;
}

const FirmwareTarget* captureTarget()
{
    for (const auto& t : registry())
        if (t->supportsCapture())
            return t.get();
    return nullptr;
}

} // namespace emu
