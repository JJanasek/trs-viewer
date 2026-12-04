#include "chain.h"
#include "transform_registry.h"
#include <QStringList>

#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonParseError>

#include <string>
#include <type_traits>
#include <variant>
#include <vector>

// ---------------------------------------------------------------------------
// ChainStep::summary()
// ---------------------------------------------------------------------------
QString ChainStep::summary() const {
    switch (kind) {
    case Kind::AddTransform: {
        const TransformInfo* info = TransformRegistry::instance().find(transform_id);
        if (!info) return QString("Add Transform → Unknown transform");
        const QString detail = info->detail ? info->detail(transform_params)
                                            : describeParams(info->params, transform_params);
        return detail.isEmpty()
            ? QString("Add Transform → %1").arg(info->shortName())
            : QString("Add Transform → %1 (%2)").arg(info->shortName(), detail);
    }
    case Kind::ClearPipeline:
        return "Clear Pipeline";
    case Kind::Align: {
        QString method = (align_method == 0) ? "Peak" : "XCorr";
        QString extra;
        if (align_method == 0)
            extra = peak_use_abs ? ", |peak|" : ", signed peak";
        else if (discard_enabled)
            extra = QString(", discard<%1").arg(min_corr, 0, 'f', 2);
        if (align_tile_size > 0)
            extra += QString(", tile=%1 (preview tile %2)").arg(align_tile_size).arg(align_preview_tile);
        QString ref = (ref_count > 1) ? QString("ref#%1 (avg×%2)").arg(ref_offset).arg(ref_count)
                                       : QString("ref#%1").arg(ref_offset);
        return QString("Align — %1, %2, region[%3,%4], search±%5%6")
            .arg(method).arg(ref).arg(ref_first).arg(ref_first + ref_len)
            .arg(search_half).arg(extra);
    }
    case Kind::Reload:
        return "Reload Traces";
    case Kind::Export: {
        static const char* kFmt[3] = {"TRS", "NPY", "NPZ"};
        QString fmt = (export_format >= 0 && export_format < 3) ? kFmt[export_format] : QString("?");
        QString dest = path.isEmpty() ? QString("(prompt for path)") : path;
        return QString("Export %1 → %2%3%4%5").arg(fmt).arg(dest)
            .arg(use_last_alignment ? QString(", apply alignment") : QString())
            .arg(tile_idx >= 0 ? QString(", tile %1").arg(tile_idx) : QString())
            .arg(export_crop ? QString(", cropped") : QString());
    }
    case Kind::ExportShifts:
        return QString("Export Shifts → %1").arg(path.isEmpty() ? QString("(prompt for path)") : path);
    case Kind::LoadShifts:
        return QString("Load Shifts ← %1").arg(path.isEmpty() ? QString("(prompt for path)") : path);
    case Kind::RunTTest: {
        QString range = trace_count > 0
            ? QString("trace[%1,%2)").arg(first_trace).arg(first_trace + trace_count)
            : QString("last alignment's range");
        if (ttest_use_patterns)
            return QString("Run T-test — %1patterns, trace[%2,%3)%4%5")
                .arg(ttest_order == 2 ? QString("2nd order%1, ").arg(ttest_integrate > 1
                         ? QString(" (window %1)").arg(ttest_integrate) : QString()) : QString())
                .arg(first_trace).arg(first_trace + trace_count)
                .arg(ttest_abs ? QString(", |t|") : QString())
                .arg(ttest_sanity ? QString(", sanity split") : QString());
        return QString("Run T-test — %1%2%3%4%5%6")
            .arg(ttest_order == 2 ? QString("2nd order%1, ").arg(ttest_integrate > 1
                     ? QString(" (window %1)").arg(ttest_integrate) : QString()) : QString())
            .arg(use_last_alignment ? QString("apply alignment, ") : QString())
            .arg(range)
            .arg(ttest_n_samples > 0
                     ? QString(", sample[%1,%2)").arg(ttest_first_sample).arg(ttest_first_sample + ttest_n_samples)
                     : QString())
            .arg(ttest_abs ? QString(", |t|") : QString())
            .arg(tile_idx >= 0 ? QString(", tile %1").arg(tile_idx) : QString())
            + (ttest_sanity ? QString(", sanity split") : QString());
    }
    case Kind::AlignPatterns: {
        QStringList names;
        for (const auto& d : pattern_defs) names << QString::fromStdString(d.name);
        if (names.size() > 4) names = names.mid(0, 4) << "…";
        return QString("Align Patterns — %1 (%2)%3")
            .arg(pattern_defs.size()).arg(names.join(", "))
            .arg(pattern_strip ? QString(", then clear pipeline") : QString());
    }
    case Kind::Module:
        // What the Chain Editor shows comes from the step's registry entry
        // (chainStepLabel); this is the fallback without one.
        return QString("Module step \"%1\"").arg(module_kind);
    }
    return QString("?");
}

// ---------------------------------------------------------------------------
// Transform build / describe
// ---------------------------------------------------------------------------
std::shared_ptr<ITransform> buildTransformFromStep(const ChainStep& step) {
    // A chain written by a newer build (or with another set of modules) can
    // name a transform this one has never heard of. nullptr lets the caller
    // report that step as unavailable instead of replaying something arbitrary
    // in its place.
    return TransformRegistry::instance().make(step.transform_id, step.transform_params);
}

ChainStep makeTransformStep(const QString& id, const QJsonObject& params) {
    ChainStep s;
    s.kind             = ChainStep::Kind::AddTransform;
    s.transform_id     = id;
    s.transform_params = params;
    return s;
}

ChainStep describeTransformStep(const QString& id, const ITransform& tx) {
    const TransformInfo* info = TransformRegistry::instance().find(id);
    return makeTransformStep(id, info && info->describe ? info->describe(tx) : QJsonObject());
}

// ---------------------------------------------------------------------------
// JSON persistence
//
// Every kind of step is a list of fields: its JSON key and the ChainStep
// member it holds. The same list writes and reads the step, so the two can't
// disagree. A key that is missing (or a file from before it existed) keeps
// the member's default. The keys are in chain files on disk: never rename one.
// ---------------------------------------------------------------------------
namespace {

template <class T>
struct JsonField {
    const char* key;
    std::variant<int T::*, int64_t T::*, double T::*, float T::*, bool T::*, uint8_t T::*,
                 QString T::*, std::string T::*, QJsonObject T::*> member;
};

template <class T>
void writeFields(const std::vector<JsonField<T>>& fields, const T& t, QJsonObject& o) {
    for (const auto& f : fields) {
        std::visit([&](auto m) {
            using V = std::decay_t<decltype(t.*m)>;
            if constexpr (std::is_same_v<V, int64_t> || std::is_same_v<V, float>)
                o[f.key] = static_cast<double>(t.*m);   // JSON numbers are doubles
            else if constexpr (std::is_same_v<V, uint8_t>)
                o[f.key] = static_cast<int>(t.*m);
            else if constexpr (std::is_same_v<V, std::string>)
                o[f.key] = QString::fromStdString(t.*m);
            else
                o[f.key] = t.*m;
        }, f.member);
    }
}

template <class T>
void readFields(const std::vector<JsonField<T>>& fields, const QJsonObject& o, T& t) {
    for (const auto& f : fields) {
        if (!o.contains(f.key)) continue;
        const QJsonValue v = o.value(f.key);
        std::visit([&](auto m) {
            using V = std::decay_t<decltype(t.*m)>;
            if constexpr (std::is_same_v<V, bool>)              t.*m = v.toBool(t.*m);
            else if constexpr (std::is_same_v<V, int> || std::is_same_v<V, uint8_t>)
                t.*m = static_cast<V>(v.toInt(t.*m));
            else if constexpr (std::is_arithmetic_v<V>)
                t.*m = static_cast<V>(v.toDouble(static_cast<double>(t.*m)));
            else if constexpr (std::is_same_v<V, QString>)      t.*m = v.toString(t.*m);
            else if constexpr (std::is_same_v<V, std::string>)  t.*m = v.toString().toStdString();
            else                                                t.*m = v.toObject();
        }, f.member);
    }
}

using Kind = ChainStep::Kind;
using S    = ChainStep;

struct KindFields {
    Kind kind;
    const char* name;   // "kind" in the file
    std::vector<JsonField<ChainStep>> fields;
};

const std::vector<KindFields>& kindTable() {
    static const std::vector<KindFields> t = {
        {Kind::AddTransform, "add_transform", {{"transform", &S::transform_id}, {"params", &S::transform_params}}},
        {Kind::ClearPipeline, "clear_pipeline", {}},
        {Kind::Align, "align", {
            {"align_method", &S::align_method}, {"first_trace", &S::first_trace},
            {"trace_count", &S::trace_count}, {"ref_offset", &S::ref_offset},
            {"ref_count", &S::ref_count}, {"ref_first", &S::ref_first}, {"ref_len", &S::ref_len},
            {"search_half", &S::search_half}, {"peak_use_abs", &S::peak_use_abs},
            {"discard_enabled", &S::discard_enabled}, {"min_corr", &S::min_corr},
            {"output_mode", &S::output_mode}, {"align_tile_size", &S::align_tile_size},
            {"align_preview_tile", &S::align_preview_tile}}},
        {Kind::Reload, "reload", {}},
        {Kind::Export, "export", {
            {"export_format", &S::export_format}, {"exp_first", &S::exp_first},
            {"exp_count", &S::exp_count}, {"use_last_alignment", &S::use_last_alignment},
            {"path", &S::path}, {"tile_idx", &S::tile_idx}, {"export_crop", &S::export_crop}}},
        {Kind::ExportShifts, "export_shifts", {{"path", &S::path}}},
        {Kind::LoadShifts, "load_shifts", {{"path", &S::path}}},
        {Kind::RunTTest, "run_ttest", {
            {"first_trace", &S::first_trace}, {"trace_count", &S::trace_count},
            {"use_last_alignment", &S::use_last_alignment},
            {"ttest_first_sample", &S::ttest_first_sample}, {"ttest_n_samples", &S::ttest_n_samples},
            {"ttest_byte_idx", &S::ttest_byte_idx}, {"ttest_bit_mask", &S::ttest_bit_mask},
            {"ttest_abs", &S::ttest_abs}, {"tile_idx", &S::tile_idx},
            {"ttest_order", &S::ttest_order}, {"ttest_integrate", &S::ttest_integrate},
            {"ttest_sanity", &S::ttest_sanity}, {"ttest_show_first", &S::ttest_show_first},
            {"ttest_use_patterns", &S::ttest_use_patterns}}},
        // Plus "patterns", the PatternDefs below.
        {Kind::AlignPatterns, "align_patterns", {
            {"first_trace", &S::first_trace}, {"trace_count", &S::trace_count},
            {"pattern_strip", &S::pattern_strip}}},
        {Kind::Module, "module", {{"module", &S::module_kind}, {"params", &S::module_params}}},
    };
    return t;
}

const KindFields* kindFields(Kind k) {
    for (const auto& kf : kindTable()) if (kf.kind == k) return &kf;
    return nullptr;
}

// PatternDef::method is an enum, stored as its number, so it is not in here.
const std::vector<JsonField<PatternDef>>& patternFields() {
    using P = PatternDef;
    static const std::vector<JsonField<PatternDef>> f = {
        {"name", &P::name}, {"raw_start", &P::raw_start}, {"raw_end", &P::raw_end},
        {"search_half", &P::search_half}, {"peak_abs", &P::peak_abs}, {"min_corr", &P::min_corr},
        {"ref_offset", &P::ref_offset}, {"ref_count", &P::ref_count}, {"refine_raw", &P::refine_raw},
    };
    return f;
}

}  // namespace

QJsonObject chainStepToJson(const ChainStep& s) {
    QJsonObject o;
    const KindFields* kf = kindFields(s.kind);
    if (!kf) return o;
    o["kind"] = kf->name;
    writeFields(kf->fields, s, o);
    if (s.kind == Kind::AlignPatterns) {
        QJsonArray pa;
        for (const PatternDef& d : s.pattern_defs) {
            QJsonObject po;
            writeFields(patternFields(), d, po);
            po["method"] = static_cast<int>(d.method);
            pa.append(po);
        }
        o["patterns"] = pa;
    }
    return o;
}

bool saveChain(const QString& path, const std::vector<ChainStep>& steps, QString& err) {
    QJsonArray arr;
    for (const auto& s : steps) arr.append(chainStepToJson(s));

    QJsonObject root;
    root["version"] = 2;   // 2: stages by registry id ("transform"), not by number
    root["steps"]   = arr;

    QFile f(path);
    if (!f.open(QIODevice::WriteOnly | QIODevice::Text)) {
        err = "Cannot create file:\n" + path;
        return false;
    }
    f.write(QJsonDocument(root).toJson(QJsonDocument::Indented));
    f.close();
    return true;
}

bool chainStepFromJson(const QJsonObject& o, ChainStep& s, QString& err) {
    const QString kind = o.value("kind").toString();
    const KindFields* kf = nullptr;
    for (const auto& k : kindTable()) if (kind == k.name) kf = &k;
    if (!kf) {
        err = "Unknown step kind \"" + kind + "\"";
        return false;
    }
    s = ChainStep{};
    s.kind = kf->kind;
    readFields(kf->fields, o, s);
    switch (s.kind) {
    case Kind::AddTransform:
        if (!o.value("transform").isString()) {
            err = "Add Transform step without a \"transform\" id (chain files from before "
                  "the transform registry are no longer read: rebuild and save the chain again)";
            return false;
        }
        break;
    case Kind::AlignPatterns:
        for (const auto& v : o.value("patterns").toArray()) {
            const QJsonObject po = v.toObject();
            PatternDef d;
            readFields(patternFields(), po, d);
            d.method = static_cast<PatternDef::Method>(po.value("method").toInt(0));
            s.pattern_defs.push_back(d);
        }
        break;
    case Kind::Module:
        if (s.module_kind.isEmpty()) {
            err = "A module step without its \"module\" id";
            return false;
        }
        break;
    default:
        break;
    }
    return true;
}

bool loadChain(const QString& path, std::vector<ChainStep>& steps, QString& err) {
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly | QIODevice::Text)) {
        err = "Cannot open file:\n" + path;
        return false;
    }
    QByteArray data = f.readAll();
    f.close();

    QJsonParseError perr;
    QJsonDocument doc = QJsonDocument::fromJson(data, &perr);
    if (doc.isNull()) {
        err = "Invalid JSON (" + perr.errorString() + "):\n" + path;
        return false;
    }
    QJsonArray arr = doc.object().value("steps").toArray();

    std::vector<ChainStep> out;
    out.reserve(static_cast<size_t>(arr.size()));
    for (const auto& v : arr) {
        ChainStep s;
        if (!chainStepFromJson(v.toObject(), s, err)) {
            err += " in:\n" + path;
            return false;
        }
        out.push_back(s);
    }
    steps = std::move(out);
    return true;
}
