#include "transform_registry.h"

#include <QJsonDocument>
#include <QJsonValue>

#include <algorithm>
#include <cmath>
#include <cstdio>

// ---------------------------------------------------------------------------
// ParamSpec
// ---------------------------------------------------------------------------
ParamSpec ParamSpec::integer(const QString& key, const QString& label, int64_t def,
                             int64_t min, int64_t max, const QString& tooltip) {
    ParamSpec s;
    s.type = Type::Int; s.key = key; s.label = label; s.tooltip = tooltip;
    s.def = static_cast<double>(def);
    s.min = static_cast<double>(min);
    s.max = static_cast<double>(max);
    return s;
}

ParamSpec ParamSpec::real(const QString& key, const QString& label, double def,
                          double min, double max, int decimals, const QString& tooltip) {
    ParamSpec s;
    s.type = Type::Real; s.key = key; s.label = label; s.tooltip = tooltip;
    s.def = def; s.min = min; s.max = max; s.decimals = decimals;
    return s;
}

ParamSpec ParamSpec::boolean(const QString& key, const QString& label, bool def,
                             const QString& tooltip) {
    ParamSpec s;
    s.type = Type::Bool; s.key = key; s.label = label; s.tooltip = tooltip;
    s.def = def ? 1.0 : 0.0;
    return s;
}

ParamSpec ParamSpec::choice(const QString& key, const QString& label,
                            const QStringList& choices, int def, const QString& tooltip) {
    ParamSpec s;
    s.type = Type::Choice; s.key = key; s.label = label; s.tooltip = tooltip;
    s.choices = choices;
    s.def = def;
    s.min = 0.0;
    s.max = std::max<double>(0.0, static_cast<double>(choices.size()) - 1.0);
    return s;
}

ParamSpec ParamSpec::text(const QString& key, const QString& label, const QString& def,
                          const QString& tooltip) {
    ParamSpec s;
    s.type = Type::Text; s.key = key; s.label = label; s.tooltip = tooltip;
    s.def_text = def;
    return s;
}

// ---------------------------------------------------------------------------
// Params
// ---------------------------------------------------------------------------
int64_t paramInt(const Params& p, const QString& key, int64_t def) {
    const QJsonValue v = p.value(key);
    if (v.isBool()) return v.toBool() ? 1 : 0;
    if (!v.isDouble()) return def;
    return static_cast<int64_t>(std::llround(v.toDouble()));
}

double paramReal(const Params& p, const QString& key, double def) {
    const QJsonValue v = p.value(key);
    return v.isDouble() ? v.toDouble() : def;
}

bool paramBool(const Params& p, const QString& key, bool def) {
    const QJsonValue v = p.value(key);
    if (v.isBool()) return v.toBool();
    if (v.isDouble()) return v.toDouble() != 0.0;
    return def;
}

QString paramText(const Params& p, const QString& key, const QString& def) {
    const QJsonValue v = p.value(key);
    return v.isString() ? v.toString() : def;
}

Params normalizedParams(const std::vector<ParamSpec>& specs, const Params& in) {
    Params out = in;
    for (const ParamSpec& s : specs) {
        switch (s.type) {
        case ParamSpec::Type::Int:
        case ParamSpec::Type::Choice: {
            const int64_t v = paramInt(in, s.key, static_cast<int64_t>(s.def));
            out[s.key] = static_cast<double>(std::clamp<int64_t>(
                v, static_cast<int64_t>(s.min), static_cast<int64_t>(s.max)));
            break;
        }
        case ParamSpec::Type::Real: {
            double v = paramReal(in, s.key, s.def);
            if (!std::isfinite(v)) v = s.def;
            out[s.key] = std::clamp(v, s.min, s.max);
            break;
        }
        case ParamSpec::Type::Bool:
            out[s.key] = paramBool(in, s.key, s.def != 0.0);
            break;
        case ParamSpec::Type::Text:
            out[s.key] = paramText(in, s.key, s.def_text);
            break;
        }
    }
    return out;
}

QString describeParams(const std::vector<ParamSpec>& specs, const Params& p) {
    QStringList parts;
    for (const ParamSpec& s : specs) {
        QString v;
        switch (s.type) {
        case ParamSpec::Type::Int:
            v = QString::number(paramInt(p, s.key, static_cast<int64_t>(s.def)));
            break;
        case ParamSpec::Type::Real:
            v = QString::number(paramReal(p, s.key, s.def));
            break;
        case ParamSpec::Type::Bool:
            v = paramBool(p, s.key, s.def != 0.0) ? "yes" : "no";
            break;
        case ParamSpec::Type::Choice: {
            const int64_t i = paramInt(p, s.key, static_cast<int64_t>(s.def));
            v = (i >= 0 && i < s.choices.size()) ? s.choices[static_cast<int>(i)]
                                                 : QString::number(i);
            break;
        }
        case ParamSpec::Type::Text:
            v = paramText(p, s.key, s.def_text);
            break;
        }
        parts << QString("%1=%2").arg(s.key, v);
    }
    return parts.join(", ");
}

// ---------------------------------------------------------------------------
// TransformRegistry
// ---------------------------------------------------------------------------
TransformRegistry& TransformRegistry::instance() {
    static TransformRegistry r;
    // The built-in stages first, so their order in the drop-down never depends
    // on which module's static happened to run before the first lookup.
    static const bool builtins = (registerBuiltinTransforms(r), true);
    (void)builtins;
    return r;
}

bool TransformRegistry::add(TransformInfo info) {
    if (info.id.isEmpty() || !info.make || find(info.id)) {
        std::fprintf(stderr, "transform registry: \"%s\" not registered (%s)\n",
                     qPrintable(info.id),
                     info.id.isEmpty() ? "no id" : !info.make ? "no make()" : "id already taken");
        return false;
    }
    infos_.push_back(std::move(info));
    return true;
}

const TransformInfo* TransformRegistry::find(const QString& id) const {
    for (const TransformInfo& i : infos_)
        if (i.id == id) return &i;
    return nullptr;
}

const TransformInfo* TransformRegistry::findLegacy(int legacy_index) const {
    if (legacy_index < 0) return nullptr;
    for (const TransformInfo& i : infos_)
        if (i.legacy_index == legacy_index) return &i;
    return nullptr;
}

const TransformInfo* TransformRegistry::findForStage(const QString& stage_name) const {
    for (const TransformInfo& i : infos_) {
        if (i.matches) {
            if (i.matches(stage_name)) return &i;
            continue;
        }
        const QString prefix = i.stage_prefix.isEmpty() ? i.shortName() : i.stage_prefix;
        if (stage_name.startsWith(prefix)) return &i;
    }
    return nullptr;
}

std::shared_ptr<ITransform> TransformRegistry::make(const QString& id, const Params& params) const {
    const TransformInfo* i = find(id);
    if (!i) return nullptr;
    return i->make(i->params.empty() ? params : normalizedParams(i->params, params));
}

RegisterTransform::RegisterTransform(TransformInfo info) {
    TransformRegistry::instance().add(std::move(info));
}

QString pipelineConfig(const std::vector<std::shared_ptr<ITransform>>& pipeline) {
    QStringList parts;
    for (const auto& t : pipeline) {
        const QString name = QString::fromStdString(t->name());
        const TransformInfo* info = TransformRegistry::instance().findForStage(name);
        if (info && info->describe)
            parts << info->id + QString::fromUtf8(QJsonDocument(info->describe(*t)).toJson(QJsonDocument::Compact));
        else
            parts << name;
    }
    return parts.join('|');
}
