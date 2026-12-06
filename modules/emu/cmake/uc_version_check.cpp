// try_run by module.cmake: the unicorn library links into a PIE, opens an
// M-class Cortex-M4 engine, and is version 2.1.4.
#include <unicorn/unicorn.h>
#include <cstdio>
int main()
{
    unsigned int major = 0, minor = 0;
    unsigned int v = uc_version(&major, &minor);
    std::printf("%u.%u.%u\n", (v >> 24) & 0xff, (v >> 16) & 0xff, (v >> 8) & 0xff);
    uc_engine* uc = nullptr;
    if (uc_open(UC_ARCH_ARM, static_cast<uc_mode>(UC_MODE_THUMB | UC_MODE_MCLASS), &uc) != UC_ERR_OK)
        return 3;
    uc_err e = uc_ctl_set_cpu_model(uc, UC_CPU_ARM_CORTEX_M4);
    uc_close(uc);
    if (e != UC_ERR_OK)
        return 4;
    return (v >> 8) == 0x020104 ? 0 : 1;
}
