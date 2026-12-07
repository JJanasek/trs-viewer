#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define TRS_EMU_SANITIZED 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define TRS_EMU_SANITIZED 1
#endif
#endif
#ifndef TRS_EMU_SANITIZED
#define TRS_EMU_SANITIZED 0
#endif
#include "capstone_rt.h"

#include <QCryptographicHash>
#include <QFile>

#include <dlfcn.h>
#include <limits.h>
#include <unistd.h>

#include <mutex>
#include <vector>

#ifndef TRS_CAPSTONE_SHA256
#error "TRS_CAPSTONE_SHA256 must be defined by modules/emu/module.cmake"
#endif
#ifndef TRS_CAPSTONE_BUILD_PATH
#define TRS_CAPSTONE_BUILD_PATH ""
#endif
#ifndef TRS_CAPSTONE_INSTALL_REL
#define TRS_CAPSTONE_INSTALL_REL "../lib/trs-viewer/trs-capstone.so"
#endif

namespace emu {
namespace {

std::string exeDir()
{
    char buf[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0)
        return {};
    std::string p(buf, static_cast<size_t>(n));
    size_t slash = p.rfind('/');
    return slash == std::string::npos ? std::string() : p.substr(0, slash);
}

std::string fileSha256(const std::string& path)
{
    QFile f(QString::fromStdString(path));
    if (!f.open(QIODevice::ReadOnly))
        return {};
    QCryptographicHash h(QCryptographicHash::Sha256);
    if (!h.addData(&f))
        return {};
    return h.result().toHex().toStdString();
}

template <typename F>
bool sym(void* lib, const char* name, F& out, std::string& missing)
{
    out = reinterpret_cast<F>(dlsym(lib, name));
    if (!out) {
        if (!missing.empty())
            missing += ", ";
        missing += name;
    }
    return out != nullptr;
}

CapstoneApi g_api;
const CapstoneApi* g_loaded = nullptr;
std::string g_reason;
std::once_flag g_once;

void load()
{
    std::vector<std::string> cands;
    const std::string dir = exeDir();
    if (!dir.empty()) {
        cands.push_back(dir + "/lib/trs-capstone.so");          // build tree: <build>/<exe>
        cands.push_back(dir + "/../lib/trs-capstone.so");       // build tree: <build>/tests/<exe>
        cands.push_back(dir + "/" TRS_CAPSTONE_INSTALL_REL); // installed: bindir -> libdir
    }
    if (*TRS_CAPSTONE_BUILD_PATH)
        cands.push_back(TRS_CAPSTONE_BUILD_PATH);

    std::string tried;
    for (const std::string& path : cands) {
        if (access(path.c_str(), R_OK) != 0)
            continue;
        const std::string sha = fileSha256(path);
        if (sha != TRS_CAPSTONE_SHA256) {
            tried += "\n  " + path + ": sha256 " + (sha.empty() ? "unreadable" : sha);
            continue;
        }
        void* lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL
#if defined(RTLD_DEEPBIND) && !TRS_EMU_SANITIZED
                                         // its own symbols first, whatever the process exports
                                         // (ASan refuses DEEPBIND: left out there)
                                         | RTLD_DEEPBIND
#endif
                           );
        if (!lib) {
            const char* e = dlerror();
            tried += "\n  " + path + ": " + (e ? e : "dlopen failed");
            continue;
        }
        CapstoneApi a;
        std::string missing;
        sym(lib, "cs_open", a.open, missing);
        sym(lib, "cs_option", a.option, missing);
        sym(lib, "cs_disasm", a.disasm, missing);
        sym(lib, "cs_free", a.free, missing);
        sym(lib, "cs_regs_access", a.regs_access, missing);
        sym(lib, "cs_reg_name", a.reg_name, missing);
        sym(lib, "cs_close", a.close, missing);
        sym(lib, "cs_errno", a.errno_, missing);
        sym(lib, "cs_version", a.version, missing);
        if (!missing.empty()) {
            tried += "\n  " + path + ": missing " + missing;
            dlclose(lib);
            continue;
        }
        a.version(&a.major, &a.minor);
        if (a.major != 5 || a.minor != 0) {
            tried += "\n  " + path + ": capstone " + std::to_string(a.major) + "."
                   + std::to_string(a.minor) + ", need 5.0";
            dlclose(lib);
            continue;
        }
        a.path = path;
        a.sha256 = sha;
        g_api = a;           // the library stays open for the process' lifetime
        g_loaded = &g_api;
        return;
    }
    g_reason = "the native emulator's capstone library (trs-capstone.so, sha256 "
               TRS_CAPSTONE_SHA256 ") was not found";
    if (!tried.empty())
        g_reason += "; rejected:" + tried;
}

} // namespace

const CapstoneApi* capstone(std::string* reason)
{
    std::call_once(g_once, load);
    if (!g_loaded && reason)
        *reason = g_reason;
    return g_loaded;
}

const char* expectedCapstoneSha256()
{
    return TRS_CAPSTONE_SHA256;
}

bool nativeEmuAvailable(std::string* reason)
{
    return capstone(reason) != nullptr;
}

CsHandle::~CsHandle()
{
    if (api_ && h_)
        api_->close(&h_);
}

bool CsHandle::open(cs_mode mode, bool detail, std::string* err)
{
    if (api_ && h_) {
        api_->close(&h_);
        h_ = 0;
    }
    api_ = nullptr;
    const CapstoneApi* a = capstone(err);
    if (!a)
        return false;
    cs_err e = a->open(CS_ARCH_ARM, mode, &h_);
    if (e != CS_ERR_OK) {
        if (err)
            *err = "cs_open failed (error " + std::to_string(static_cast<int>(e)) + ")";
        h_ = 0;
        return false;
    }
    if (detail && a->option(h_, CS_OPT_DETAIL, CS_OPT_ON) != CS_ERR_OK) {
        if (err)
            *err = "cs_option(CS_OPT_DETAIL) failed";
        a->close(&h_);
        h_ = 0;
        return false;
    }
    api_ = a;
    return true;
}

} // namespace emu
