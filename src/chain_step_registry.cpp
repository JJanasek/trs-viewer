#include "chain_step_registry.h"

#include <algorithm>

ChainStepRegistry& ChainStepRegistry::instance() {
    static ChainStepRegistry reg;
    return reg;
}

bool ChainStepRegistry::add(ChainStepInfo info) {
    if (info.id.isEmpty() || !info.run || find(info.id)) return false;
    infos_.push_back(std::move(info));
    return true;
}

const ChainStepInfo* ChainStepRegistry::find(const QString& id) const {
    for (const auto& i : infos_)
        if (i.id == id) return &i;
    return nullptr;
}

std::vector<const ChainStepInfo*> ChainStepRegistry::sorted() const {
    std::vector<const ChainStepInfo*> out;
    out.reserve(infos_.size());
    for (const auto& i : infos_) out.push_back(&i);
    std::stable_sort(out.begin(), out.end(), [](const ChainStepInfo* a, const ChainStepInfo* b) {
        return a->order != b->order ? a->order < b->order : a->id < b->id;
    });
    return out;
}

RegisterChainStep::RegisterChainStep(ChainStepInfo info) {
    ChainStepRegistry::instance().add(std::move(info));
}

ChainStep makeModuleStep(const QString& id, const QJsonObject& params) {
    ChainStep s;
    s.kind          = ChainStep::Kind::Module;
    s.module_kind   = id;
    s.module_params = params;
    return s;
}

QString chainStepLabel(const ChainStep& step) {
    if (step.kind != ChainStep::Kind::Module) return step.summary();
    const ChainStepInfo* info = ChainStepRegistry::instance().find(step.module_kind);
    if (!info) return step.summary();
    if (info->summary) return info->summary(step.module_params);
    QString text = info->menu_text;
    text.remove('&');
    if (text.endsWith(QChar(0x2026))) text.chop(1);
    return text;
}

QString chainStepUnavailable(const ChainStep& step) {
    switch (step.kind) {
    case ChainStep::Kind::AddTransform:
        if (!buildTransformFromStep(step))
            return step.transform_id.isEmpty()
                ? QString("The step names no transform.")
                : QString("This build has no transform \"%1\" (a module that is not built in).")
                      .arg(step.transform_id);
        return {};
    case ChainStep::Kind::Module:
        if (!ChainStepRegistry::instance().find(step.module_kind))
            return QString("This build has no step \"%1\" (a module that is not built in).")
                .arg(step.module_kind);
        return {};
    default:
        return {};
    }
}

QStringList unavailableChainSteps(const std::vector<ChainStep>& steps) {
    QStringList out;
    for (size_t i = 0; i < steps.size(); i++)
        if (const QString why = chainStepUnavailable(steps[i]); !why.isEmpty())
            out += QString("Step %1 (%2): %3").arg(i + 1).arg(chainStepLabel(steps[i]), why);
    return out;
}
