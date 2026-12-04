#pragma once

// ---------------------------------------------------------------------------
// Transform registry: every pipeline stage the app knows, by a stable id.
//
// A transform is registered once, with its id, its names and help text, its
// parameters and a factory. Everything else is driven from that entry: the
// pipeline drop-down, the parameter dialog, chain files (docs/features/chain.md)
// and trs-cli pipelines. Adding a stage is one file: see docs/modules.md and
// modules/clip/ for a complete example.
//
// The built-in stages (processing.h) are registered by the registry itself, in
// src/transforms_builtin.cpp. A module registers its own with a file-level
//
//     static const RegisterTransform reg({ ... });
//
// Registration happens before main(); afterwards the registry is only read,
// so it needs no locking.
// ---------------------------------------------------------------------------

#include "registry.h"
#include "processing.h"

#include <QJsonObject>
#include <QString>
#include <QStringList>

#include <functional>
#include <memory>
#include <vector>

// A transform's parameter values, by ParamSpec::key. JSON so that they are
// stored in a chain file as they are.
using Params = QJsonObject;

// One parameter: what it is called, its type, range and default. The generic
// parameter dialog builds one input per ParamSpec.
struct ParamSpec {
    enum class Type { Int, Real, Bool, Choice, Text };

    Type        type = Type::Int;
    QString     key;        // name in Params and in chain files; never change it
    QString     label;      // shown in the dialog
    QString     tooltip;
    double      def = 0.0;  // Int, Real; Bool (0/1); Choice (index)
    double      min = 0.0;  // Int, Real
    double      max = 0.0;
    int         decimals = 3;       // Real
    QStringList choices;            // Choice: the stored value is the index
    QString     def_text;           // Text

    static ParamSpec integer(const QString& key, const QString& label, int64_t def,
                             int64_t min, int64_t max, const QString& tooltip = {});
    static ParamSpec real(const QString& key, const QString& label, double def,
                          double min, double max, int decimals = 3,
                          const QString& tooltip = {});
    static ParamSpec boolean(const QString& key, const QString& label, bool def,
                             const QString& tooltip = {});
    static ParamSpec choice(const QString& key, const QString& label,
                            const QStringList& choices, int def = 0,
                            const QString& tooltip = {});
    static ParamSpec text(const QString& key, const QString& label,
                          const QString& def = {}, const QString& tooltip = {});
};

// Reading Params. A missing key (or one of the wrong type) gives def.
int64_t paramInt(const Params& p, const QString& key, int64_t def = 0);
double  paramReal(const Params& p, const QString& key, double def = 0.0);
bool    paramBool(const Params& p, const QString& key, bool def = false);
QString paramText(const Params& p, const QString& key, const QString& def = {});

// `in` with every parameter of `specs` present and inside its range: missing
// ones get their default, numbers are clamped. Keys not in specs are kept.
Params normalizedParams(const std::vector<ParamSpec>& specs, const Params& in);

// "window=64, overlap=0.25": the default one-line description of Params.
QString describeParams(const std::vector<ParamSpec>& specs, const Params& p);

struct TransformInfo {
    // Stable identifier, saved in chain files: lower_snake_case, never renamed.
    QString id;
    // In the pipeline drop-down.
    QString name;
    // In chain step lists; empty = name.
    QString short_name;
    // What the stage's ITransform::name() starts with, to find this entry for
    // a stage already in a pipeline; empty = short_name.
    QString stage_prefix;

    // Help: one line, then "Use for" and "Watch out". doc_anchor is the
    // heading in docs/features/pipeline.md; empty = no "More…" link.
    QString summary;
    QString use_for;
    QString watch_out;
    QString doc_anchor;

    // The parameters. May be empty: a stage without any, or one whose own
    // editor (GUI) collects them.
    std::vector<ParamSpec> params;

    // Builds the stage. Must cope with any Params (a hand-edited chain file):
    // read with paramInt() and friends and clamp. nullptr = cannot be built.
    std::function<std::shared_ptr<ITransform>(const Params&)> make;

    // The Params that make() would rebuild `tx` from. Only needed when a stage
    // is created by an editor that returns the ITransform itself.
    std::function<Params(const ITransform& tx)> describe;

    // The text in brackets after the name in a chain step list; unset =
    // describeParams(params, p).
    std::function<QString(const Params&)> detail;

    // A line the parameter dialog keeps up to date under the inputs, e.g.
    // the output length for traces of n_samples; unset = none.
    std::function<QString(const Params&, int64_t n_samples)> preview;

    // Finds this entry for a stage name; unset = starts with stage_prefix.
    std::function<bool(const QString& stage_name)> matches;

    // The built-in frequency-domain cleaners only: which of the GUI's own
    // editors makes this stage (MainWindow::createTransform). Every other
    // stage leaves it unset and gets the ParamSpec editor.
    int editor_index = -1;

    QString shortName() const { return short_name.isEmpty() ? name : short_name; }
};

// all() is in registration order: the built-in stages first, then the modules'.
class TransformRegistry : public Registry<TransformInfo> {
public:
    // The one registry, with the built-in stages already in it.
    static TransformRegistry& instance();

    // False (and nothing added) if the id is empty or already taken, or there
    // is no make().
    bool add(TransformInfo info) {
        const char* problem = info.make ? nullptr : "no make()";
        return accept(std::move(info), "transform", problem);
    }

    // For a stage already in a pipeline, from its ITransform::name().
    const TransformInfo* findForStage(const QString& stage_name) const;

    // nullptr for an unknown id, or when the stage cannot be built.
    std::shared_ptr<ITransform> make(const QString& id, const Params& params) const;

private:
    TransformRegistry() = default;
};

// Every stage with all its settings (its registry Params where it has them,
// else its name): equal strings mean the pipelines process alike.
QString pipelineConfig(const std::vector<std::shared_ptr<ITransform>>& pipeline);

// Registers a transform from a file-level static (see the top of this file).
using RegisterTransform = Registrar<TransformRegistry>;

// The built-in stages (src/transforms_builtin.cpp). Called by instance().
void registerBuiltinTransforms(TransformRegistry& r);
