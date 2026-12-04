#include "memory_info.h"

#include <cstdlib>
#include <fstream>
#include <string>

int64_t memoryAvailableBytes() {
    if (const char* mb = std::getenv("TRS_MEMORY_AVAILABLE_MB"))
        if (const long long v = std::atoll(mb); v > 0) return static_cast<int64_t>(v) << 20;
    std::ifstream f("/proc/meminfo");
    std::string key, unit;
    int64_t kb = 0;
    while (f >> key >> kb >> unit)
        if (key == "MemAvailable:") return kb * 1024;
    return 0;
}
