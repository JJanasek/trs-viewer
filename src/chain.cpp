#include "chain.h"
#include "transform_registry.h"
#include <QStringList>

#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonParseError>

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
// ---------------------------------------------------------------------------
static QString kindToStr(ChainStep::Kind k) {
    switch (k) {
    case ChainStep::Kind::AddTransform:  return "add_transform";
    case ChainStep::Kind::ClearPipeline: return "clear_pipeline";
    case ChainStep::Kind::Align:         return "align";
    case ChainStep::Kind::Reload:        return "reload";
    case ChainStep::Kind::Export:        return "export";
    case ChainStep::Kind::ExportShifts:  return "export_shifts";
    case ChainStep::Kind::LoadShifts:    return "load_shifts";
    case ChainStep::Kind::RunTTest:      return "run_ttest";
    case ChainStep::Kind::AlignPatterns: return "align_patterns";
    case ChainStep::Kind::Module:        return "module";
    }
    return QString();
}

static bool kindFromStr(const QString& s, ChainStep::Kind& out) {
    if (s == "add_transform")  { out = ChainStep::Kind::AddTransform;  return true; }
    if (s == "clear_pipeline") { out = ChainStep::Kind::ClearPipeline; return true; }
    if (s == "align")          { out = ChainStep::Kind::Align;         return true; }
    if (s == "reload")         { out = ChainStep::Kind::Reload;        return true; }
    if (s == "export")         { out = ChainStep::Kind::Export;        return true; }
    if (s == "export_shifts")  { out = ChainStep::Kind::ExportShifts;  return true; }
    if (s == "load_shifts")    { out = ChainStep::Kind::LoadShifts;    return true; }
    if (s == "run_ttest")      { out = ChainStep::Kind::RunTTest;      return true; }
    if (s == "align_patterns") { out = ChainStep::Kind::AlignPatterns; return true; }
    if (s == "module")         { out = ChainStep::Kind::Module;        return true; }
    return false;
}

QJsonObject chainStepToJson(const ChainStep& s) {
    QJsonObject o;
    o["kind"] = kindToStr(s.kind);
    switch (s.kind) {
    case ChainStep::Kind::AddTransform:
        o["transform"] = s.transform_id;
        o["params"]    = s.transform_params;
        break;
    case ChainStep::Kind::ClearPipeline:
    case ChainStep::Kind::Reload:
        break; // no parameters
    case ChainStep::Kind::Align:
        o["align_method"]    = s.align_method;
        o["first_trace"]     = s.first_trace;
        o["trace_count"]     = s.trace_count;
        o["ref_offset"]      = s.ref_offset;
        o["ref_count"]       = s.ref_count;
        o["ref_first"]       = static_cast<double>(s.ref_first);
        o["ref_len"]         = static_cast<double>(s.ref_len);
        o["search_half"]     = s.search_half;
        o["peak_use_abs"]    = s.peak_use_abs;
        o["discard_enabled"] = s.discard_enabled;
        o["min_corr"]        = s.min_corr;
        o["output_mode"]     = s.output_mode;
        o["align_tile_size"]    = s.align_tile_size;
        o["align_preview_tile"] = s.align_preview_tile;
        break;
    case ChainStep::Kind::Export:
        o["export_format"]      = s.export_format;
        o["exp_first"]          = s.exp_first;
        o["exp_count"]          = s.exp_count;
        o["use_last_alignment"] = s.use_last_alignment;
        o["path"]                = s.path;
        o["tile_idx"]             = s.tile_idx;
        o["export_crop"]           = s.export_crop;
        break;
    case ChainStep::Kind::ExportShifts:
    case ChainStep::Kind::LoadShifts:
        o["path"] = s.path;
        break;
    case ChainStep::Kind::RunTTest:
        o["first_trace"]        = s.first_trace;
        o["trace_count"]        = s.trace_count;
        o["use_last_alignment"] = s.use_last_alignment;
        o["ttest_first_sample"] = static_cast<double>(s.ttest_first_sample);
        o["ttest_n_samples"]    = static_cast<double>(s.ttest_n_samples);
        o["ttest_byte_idx"]     = s.ttest_byte_idx;
        o["ttest_bit_mask"]     = s.ttest_bit_mask;
        o["ttest_abs"]          = s.ttest_abs;
        o["tile_idx"]            = s.tile_idx;
        o["ttest_order"]        = s.ttest_order;
        o["ttest_integrate"]    = s.ttest_integrate;
        o["ttest_sanity"]       = s.ttest_sanity;
        o["ttest_show_first"]   = s.ttest_show_first;
        o["ttest_use_patterns"] = s.ttest_use_patterns;
        break;
    case ChainStep::Kind::AlignPatterns: {
        o["first_trace"]   = s.first_trace;
        o["trace_count"]   = s.trace_count;
        o["pattern_strip"] = s.pattern_strip;
        QJsonArray pa;
        for (const auto& d : s.pattern_defs) {
            QJsonObject po;
            po["name"]        = QString::fromStdString(d.name);
            po["raw_start"]   = static_cast<double>(d.raw_start);
            po["raw_end"]     = static_cast<double>(d.raw_end);
            po["search_half"] = d.search_half;
            po["method"]      = static_cast<int>(d.method);
            po["peak_abs"]    = d.peak_abs;
            po["min_corr"]    = d.min_corr;
            po["ref_offset"]  = d.ref_offset;
            po["ref_count"]   = d.ref_count;
            po["refine_raw"]  = d.refine_raw;
            pa.append(po);
        }
        o["patterns"] = pa;
        break;
    }
    case ChainStep::Kind::Module:
        o["module"] = s.module_kind;
        o["params"] = s.module_params;
        break;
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
    if (!kindFromStr(o.value("kind").toString(), s.kind)) {
        err = "Unknown step kind \"" + o.value("kind").toString() + "\"";
        return false;
    }
    switch (s.kind) {
    case ChainStep::Kind::AddTransform:
        if (o.value("transform").isString()) {
            s.transform_id     = o.value("transform").toString();
            s.transform_params = o.value("params").toObject();
        } else {
            // Before stages had ids: a number, and one fixed set of fields
            // shared by every stage. The registry entry with that number
            // knows which of the fields are its own.
            const int legacy = o.value("transform_type").toInt();
            const TransformInfo* info = TransformRegistry::instance().findLegacy(legacy);
            if (info) {
                s.transform_id     = info->id;
                s.transform_params = info->from_legacy ? info->from_legacy(o) : QJsonObject();
            } else {
                s.transform_id     = QString("legacy_%1").arg(legacy);
                s.transform_params = QJsonObject();
            }
        }
        break;
    case ChainStep::Kind::ClearPipeline:
    case ChainStep::Kind::Reload:
        break;
    case ChainStep::Kind::Align:
        s.align_method    = o.value("align_method").toInt();
        s.first_trace     = o.value("first_trace").toInt();
        s.trace_count     = o.value("trace_count").toInt();
        s.ref_offset      = o.value("ref_offset").toInt();
        s.ref_count       = o.value("ref_count").toInt(1); // pre-averaging chains: 1 trace
        s.ref_first       = static_cast<int64_t>(o.value("ref_first").toDouble());
        s.ref_len         = static_cast<int64_t>(o.value("ref_len").toDouble());
        s.search_half     = o.value("search_half").toInt();
        s.peak_use_abs    = o.value("peak_use_abs").toBool(true);
        s.discard_enabled = o.value("discard_enabled").toBool(false);
        s.min_corr        = o.value("min_corr").toDouble(0.5);
        s.output_mode     = o.value("output_mode").toInt();
        s.align_tile_size    = o.value("align_tile_size").toInt(0);
        s.align_preview_tile = o.value("align_preview_tile").toInt(0);
        break;
    case ChainStep::Kind::Export:
        s.export_format      = o.value("export_format").toInt();
        s.exp_first           = o.value("exp_first").toInt();
        s.exp_count            = o.value("exp_count").toInt();
        s.use_last_alignment    = o.value("use_last_alignment").toBool(true);
        s.path                    = o.value("path").toString();
        s.tile_idx                 = o.value("tile_idx").toInt(-1);
        s.export_crop               = o.value("export_crop").toBool(false);
        break;
    case ChainStep::Kind::ExportShifts:
    case ChainStep::Kind::LoadShifts:
        s.path = o.value("path").toString();
        break;
    case ChainStep::Kind::RunTTest:
        s.first_trace        = o.value("first_trace").toInt();
        s.trace_count        = o.value("trace_count").toInt();
        s.use_last_alignment = o.value("use_last_alignment").toBool(true);
        s.ttest_first_sample = static_cast<int64_t>(o.value("ttest_first_sample").toDouble());
        s.ttest_n_samples    = static_cast<int64_t>(o.value("ttest_n_samples").toDouble());
        s.ttest_byte_idx     = o.value("ttest_byte_idx").toInt();
        s.ttest_bit_mask     = static_cast<uint8_t>(o.value("ttest_bit_mask").toInt(0xFF));
        s.ttest_abs          = o.value("ttest_abs").toBool(false);
        s.tile_idx           = o.value("tile_idx").toInt(-1);
        s.ttest_order        = o.value("ttest_order").toInt(1);
        s.ttest_integrate    = o.value("ttest_integrate").toInt(1);
        s.ttest_sanity       = o.value("ttest_sanity").toBool(false);
        s.ttest_show_first   = o.value("ttest_show_first").toBool(true);
        s.ttest_use_patterns = o.value("ttest_use_patterns").toBool(false);
        break;
    case ChainStep::Kind::AlignPatterns:
        s.first_trace   = o.value("first_trace").toInt();
        s.trace_count   = o.value("trace_count").toInt();
        s.pattern_strip = o.value("pattern_strip").toBool(true);
        for (const auto& v : o.value("patterns").toArray()) {
            const QJsonObject po = v.toObject();
            PatternDef d;
            d.name        = po.value("name").toString().toStdString();
            d.raw_start   = static_cast<int64_t>(po.value("raw_start").toDouble());
            d.raw_end     = static_cast<int64_t>(po.value("raw_end").toDouble());
            d.search_half = po.value("search_half").toInt(100);
            d.method      = static_cast<PatternDef::Method>(po.value("method").toInt(0));
            d.peak_abs    = po.value("peak_abs").toBool(true);
            d.min_corr    = static_cast<float>(po.value("min_corr").toDouble(-2.0));
            d.ref_offset  = po.value("ref_offset").toInt(0);
            d.ref_count   = po.value("ref_count").toInt(1);
            d.refine_raw  = po.value("refine_raw").toBool(true);
            s.pattern_defs.push_back(d);
        }
        break;
    case ChainStep::Kind::Module:
        s.module_kind   = o.value("module").toString();
        s.module_params = o.value("params").toObject();
        if (s.module_kind.isEmpty()) {
            err = "A module step without its \"module\" id";
            return false;
        }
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
