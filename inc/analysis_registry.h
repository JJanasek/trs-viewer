#pragma once

// ---------------------------------------------------------------------------
// Analysis registry: the analyses, tools and result loaders the menus run,
// by a stable id.
//
// An analysis registers itself with a file-level
//
//     static const RegisterAnalysis reg({ ... });
//
// in a `*_gui.cpp` file of a module (docs/modules.md); modules/snr/ is the
// example. Its run() gets the Workspace (workspace.h) and does the rest:
// dialog, background job, result tab.
// ---------------------------------------------------------------------------

#include "registry.h"
#include "workspace.h"

#include <QString>

#include <functional>
#include <vector>

struct AnalysisInfo {
    // Stable identifier, lower_snake_case.
    QString id;
    // The menu entry, with its mnemonic: "&SNR…".
    QString menu_text;
    QString tooltip;
    // Which menu has the entry: Analyze (compute a result), Process (change
    // the traces: Patterns, Range Editor), File › Load Result (open a saved
    // result), or None (run only by id, Workspace::runAnalysis()).
    enum class Menu { Analyze, Process, LoadResult, None };
    Menu menu = Menu::Analyze;
    // Position in its menu: lower first; the same order sorts by id. In
    // Analyze, a separator falls before 90 and before 150.
    int order = 1000;
    // Runs the analysis, on the GUI thread, when its menu entry is chosen.
    std::function<void(Workspace&)> run;
};

class AnalysisRegistry : public Registry<AnalysisInfo> {
public:
    static AnalysisRegistry& instance();

    // False (and nothing added) if the id is empty or taken, or there is no run().
    bool add(AnalysisInfo info) {
        const char* problem = info.run ? nullptr : "no run()";
        return accept(std::move(info), "analysis", problem);
    }

private:
    AnalysisRegistry() = default;
};

using RegisterAnalysis = Registrar<AnalysisRegistry>;
