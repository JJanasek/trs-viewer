#pragma once

// ---------------------------------------------------------------------------
// Analysis registry: the analyses in the Analyze menu that live outside the
// main window, by a stable id.
//
// An analysis registers itself with a file-level
//
//     static const RegisterAnalysis reg({ ... });
//
// in a `*_gui.cpp` file of a module (docs/modules.md); modules/snr/ is the
// example. Its run() gets the Workspace (workspace.h) and does the rest:
// dialog, background job, result tab.
// ---------------------------------------------------------------------------

#include "workspace.h"

#include <QString>

#include <functional>
#include <vector>

struct AnalysisInfo {
    // Stable identifier, lower_snake_case.
    QString id;
    // The Analyze menu entry, with its mnemonic: "&SNR…".
    QString menu_text;
    QString tooltip;
    // Position in the menu: lower first; the same order sorts by id.
    int order = 1000;
    // False: not in the Analyze menu. The main window runs it by its id from
    // a place of its own (Crop & Merge, in the Process menu).
    bool listed = true;
    // Runs the analysis, on the GUI thread, when its menu entry is chosen.
    std::function<void(Workspace&)> run;
};

class AnalysisRegistry {
public:
    static AnalysisRegistry& instance();

    // False (and nothing added) if the id is empty or taken, or there is no run().
    bool add(AnalysisInfo info);

    const AnalysisInfo* find(const QString& id) const;
    // In menu order.
    std::vector<const AnalysisInfo*> sorted() const;

private:
    AnalysisRegistry() = default;
    std::vector<AnalysisInfo> infos_;
};

struct RegisterAnalysis {
    explicit RegisterAnalysis(AnalysisInfo info);
};
