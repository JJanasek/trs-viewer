#include "chain_step_registry.h"

#include <algorithm>

ChainStepRegistry& ChainStepRegistry::instance() {
    static ChainStepRegistry reg;
    return reg;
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
