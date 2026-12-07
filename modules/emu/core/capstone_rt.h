// Capstone at run time: the sca-sim-trace venv's libcapstone, dlopen'ed.
//
// The venv's libcapstone.so has SONAME libcapstone.so.5, but no file of that
// name sits next to it, so a binary LINKED against it would silently load
// the system's libcapstone.so.5 (another patch release, whose mnemonics,
// operand text and regs_access lists may differ). The module therefore
// copies the venv file to <build>/lib/trs-capstone.so at configure time,
// records its sha256, and opens exactly that file here (RTLD_LOCAL), refusing
// any file with another hash. Only capstone's headers are used at compile
// time (cs_insn, cs_detail, cs_arm).
#pragma once

#include <capstone/capstone.h>

// module.cmake refuses other versions at configure time; this catches a
// header swapped in the venv after configuring.
#if CS_API_MAJOR != 5 || CS_API_MINOR != 0
#error "modules/emu needs the capstone 5.0 headers"
#endif

#include <string>

namespace emu {

struct CapstoneApi {
    cs_err (*open)(cs_arch, cs_mode, csh*) = nullptr;
    cs_err (*option)(csh, cs_opt_type, size_t) = nullptr;
    size_t (*disasm)(csh, const uint8_t*, size_t, uint64_t, size_t, cs_insn**) = nullptr;
    void (*free)(cs_insn*, size_t) = nullptr;
    cs_err (*regs_access)(csh, const cs_insn*, cs_regs, uint8_t*, cs_regs, uint8_t*) = nullptr;
    const char* (*reg_name)(csh, unsigned int) = nullptr;
    cs_err (*close)(csh*) = nullptr;
    cs_err (*errno_)(csh) = nullptr;
    unsigned int (*version)(int*, int*) = nullptr;

    std::string path;     // the file that was opened
    std::string sha256;   // its sha256 (hex), == TRS_CAPSTONE_SHA256
    int major = 0, minor = 0;
};

// The loaded library, or nullptr (with the reason) if no file with the
// expected sha256 could be opened. Loads once; thread-safe.
const CapstoneApi* capstone(std::string* reason = nullptr);

// The sha256 the build expects (the venv file copied at configure time).
const char* expectedCapstoneSha256();

// Whether the native emulator can run in this process: unicorn is linked in,
// so this is capstone's availability. On false, *reason says why.
bool nativeEmuAvailable(std::string* reason = nullptr);

// One capstone handle (cs_open + CS_OPT_DETAIL on, as the Python binding
// with .detail = True). Not copyable.
class CsHandle {
public:
    CsHandle() = default;
    ~CsHandle();
    CsHandle(const CsHandle&) = delete;
    CsHandle& operator=(const CsHandle&) = delete;

    // false with *err set if capstone is unavailable or cs_open fails
    bool open(cs_mode mode, bool detail, std::string* err = nullptr);
    csh handle() const { return h_; }
    const CapstoneApi* api() const { return api_; }
    explicit operator bool() const { return api_ != nullptr; }

private:
    const CapstoneApi* api_ = nullptr;
    csh h_ = 0;
};

} // namespace emu
