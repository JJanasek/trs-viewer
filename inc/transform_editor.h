#pragma once
// A pipeline stage's own GUI editor, for a stage whose parameters the generic
// ParamSpec dialog cannot ask for well: frequencies in Hz against the file's
// sample rate, a table of bands. Every other stage lists ParamSpecs in its
// TransformInfo and needs nothing here.
//
// A module adds one next to its stage, from a file-level static:
//
//     static const RegisterTransformEditor reg({"my_stage", [](QWidget* parent,
//         const TrsHeader& h, const Params& initial) { ...; return stage; }});
//
// The stage's TransformInfo must have describe(), which reads the editor's
// stage back into the Params a chain step stores (the contract test checks).

#include "registry.h"
#include "transform_registry.h"
#include "trs_file.h"

#include <functional>
#include <memory>

class QWidget;

struct TransformEditorInfo {
    // The TransformInfo id this edits.
    QString id;
    // Asks for the parameters, starting from `initial` (empty = the editor's
    // defaults; a caller may pass some, e.g. a band list). h is the active
    // file's header, for its sample rate, or a default one. nullptr when
    // cancelled or the input was refused (the editor says why).
    std::function<std::shared_ptr<ITransform>(QWidget* parent, const TrsHeader& h,
                                              const Params& initial)> edit;
};

class TransformEditorRegistry : public Registry<TransformEditorInfo> {
public:
    static TransformEditorRegistry& instance();

    bool add(TransformEditorInfo info) {
        const char* problem = info.edit ? nullptr : "no edit()";
        return accept(std::move(info), "transform editor", problem);
    }
};

using RegisterTransformEditor = Registrar<TransformEditorRegistry>;
