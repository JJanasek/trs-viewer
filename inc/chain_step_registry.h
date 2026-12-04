#pragma once

// ---------------------------------------------------------------------------
// Chain step registry: the Chain Editor's steps that live outside the main
// window, by a stable id.
//
// A step registers itself with a file-level
//
//     static const RegisterChainStep reg({ ... });
//
// in a `*_gui.cpp` file of a module (docs/modules.md); modules/average/ is
// the example. In a chain it is a ChainStep of Kind::Module (chain.h) holding
// the id and the step's parameters, and is saved as
//
//     {"kind": "module", "module": "<id>", "params": { ... }}
//
// A chain with a step this build has no entry for still loads and saves; it
// fails with a message when that step is reached.
// ---------------------------------------------------------------------------

#include "chain.h"
#include "workspace.h"

#include <QJsonObject>
#include <QString>
#include <QStringList>

#include <functional>
#include <vector>

class QWidget;

struct ChainStepInfo {
    // Stable identifier, lower_snake_case: it is written to chain files.
    QString id;
    // The entry in the editor's "Add Step" menu: "Average Trace…".
    QString menu_text;
    // Position among the registered steps in that menu: lower first.
    int order = 1000;
    // Asks for the step's parameters when it is added (`params` comes in
    // empty). False cancels. Leave empty for a step without parameters.
    std::function<bool(Workspace&, QWidget* parent, QJsonObject& params)> edit;
    // One line for the editor's list. Leave empty to show menu_text.
    std::function<QString(const QJsonObject& params)> summary;
    // Runs the step on the active traces, on the GUI thread, and returns when
    // it is done: no background job. Long work shows a QProgressDialog on
    // `parent`. False (with err set) stops the chain. A step may add result
    // tabs; the chain goes back to the trace tab before its next step.
    std::function<bool(Workspace&, const QJsonObject& params, QWidget* parent, QString& err)> run;
};

class ChainStepRegistry {
public:
    static ChainStepRegistry& instance();

    // False (and nothing added) if the id is empty or taken, or there is no run().
    bool add(ChainStepInfo info);

    const ChainStepInfo* find(const QString& id) const;
    // In menu order.
    std::vector<const ChainStepInfo*> sorted() const;

private:
    ChainStepRegistry() = default;
    std::vector<ChainStepInfo> infos_;
};

struct RegisterChainStep {
    explicit RegisterChainStep(ChainStepInfo info);
};

// A Kind::Module step for the entry `id` with these parameters.
ChainStep makeModuleStep(const QString& id, const QJsonObject& params);

// The line the Chain Editor shows for a step: ChainStep::summary(), or for a
// module's step what its registry entry says.
QString chainStepLabel(const ChainStep& step);

// Why this build cannot run `step`: its transform or its module's step is not
// in the registries (a chain saved by a build with other modules). Empty when
// it can.
QString chainStepUnavailable(const ChainStep& step);

// One line for every step of `steps` this build cannot run, "Step 2 (label):
// reason". A chain is checked with this before its first step runs, so it is
// not left half applied at such a step.
QStringList unavailableChainSteps(const std::vector<ChainStep>& steps);
