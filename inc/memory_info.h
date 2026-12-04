#pragma once
// Memory free right now: MemAvailable from /proc/meminfo — what can be
// allocated without pushing other programs into swap. 0 if unknown.
//
// TRS_MEMORY_AVAILABLE_MB=<n> pretends n MiB are free (for tests: the GUI
// soak test's low-memory paths).

#include <cstdint>

int64_t memoryAvailableBytes();
