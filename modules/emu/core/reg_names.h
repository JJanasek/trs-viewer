// Unicorn ARM register ids <-> names, as sca-sim-trace maps them.
//
// sca-sim-trace turns a capstone register name into a Unicorn id purely by
// NAME: getattr(arm_const, "UC_ARM_REG_" + name.upper()). Capstone's
// "sb"/"sl"/"fp"/"ip" therefore land on the R9..R12 aliases, and a name
// with no UC_ARM_REG_ constant is dropped. The other direction (the values
// sidecar's reg_names) ranks every alias of an id: sp/lr/pc first, then
// r0..r12, then the shortest, then alphabetical. The table behind both is
// generated from the vendored unicorn 2.1.4 arm.h (tools/gen_reg_names.py).
#pragma once

#include <string>
#include <string_view>

namespace emu {

// Value of UC_ARM_REG_<upper(name)>, or -1 if Unicorn has no such constant.
// 0 (UC_ARM_REG_INVALID, name "invalid") is returned as is: callers drop
// falsy ids the way the Python does.
int ucRegFromName(std::string_view capstoneName);

// The timeline's name for a Unicorn id ("r9" for 75, "sp" for 12, ...), or
// "reg<id>" when no UC_ARM_REG_ constant has that value.
std::string timelineRegName(int ucId);

} // namespace emu
