#include "analysis_registry.h"

#include <algorithm>
#include <cstdio>

AnalysisRegistry& AnalysisRegistry::instance() {
    static AnalysisRegistry r;
    return r;
}

bool AnalysisRegistry::add(AnalysisInfo info) {
    if (info.id.isEmpty() || !info.run || find(info.id)) {
        std::fprintf(stderr, "analysis registry: \"%s\" not registered (%s)\n", qPrintable(info.id),
                     info.id.isEmpty() ? "no id" : !info.run ? "no run()" : "id already taken");
        return false;
    }
    infos_.push_back(std::move(info));
    return true;
}

const AnalysisInfo* AnalysisRegistry::find(const QString& id) const {
    for (const AnalysisInfo& a : infos_)
        if (a.id == id) return &a;
    return nullptr;
}

std::vector<const AnalysisInfo*> AnalysisRegistry::sorted() const {
    std::vector<const AnalysisInfo*> out;
    out.reserve(infos_.size());
    for (const AnalysisInfo& a : infos_) out.push_back(&a);
    // By id within one order, so the menu never depends on link order.
    std::sort(out.begin(), out.end(), [](const AnalysisInfo* a, const AnalysisInfo* b) {
        return a->order != b->order ? a->order < b->order : a->id < b->id;
    });
    return out;
}

RegisterAnalysis::RegisterAnalysis(AnalysisInfo info) {
    AnalysisRegistry::instance().add(std::move(info));
}
