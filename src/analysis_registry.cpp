#include "analysis_registry.h"

#include <algorithm>
#include <cstdio>

AnalysisRegistry& AnalysisRegistry::instance() {
    static AnalysisRegistry r;
    return r;
}
