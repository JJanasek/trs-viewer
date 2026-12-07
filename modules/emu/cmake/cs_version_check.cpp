// try_run by module.cmake: dlopen the capstone library given as argv[1] (the
// way core/capstone_rt.cpp opens it) and check cs_version() is 5.0. Prints
// "<major>.<minor>"; exit 0 only for 5.0.
#include <dlfcn.h>
#include <cstdio>
int main(int argc, char** argv)
{
    if (argc < 2)
        return 2;
    void* lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        std::printf("dlopen failed: %s\n", dlerror());
        return 3;
    }
    using VersionFn = unsigned int (*)(int*, int*);
    auto fn = reinterpret_cast<VersionFn>(dlsym(lib, "cs_version"));
    if (!fn) {
        std::printf("no cs_version\n");
        return 4;
    }
    int major = 0, minor = 0;
    fn(&major, &minor);
    std::printf("%d.%d\n", major, minor);
    return major == 5 && minor == 0 ? 0 : 1;
}
