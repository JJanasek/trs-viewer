#pragma once

// The t-test's two entry points for the main window: its menu entry and the
// Chain Editor's built-in "Run T-test" step (ChainStep::Kind::RunTTest, whose
// place in chain files predates the chain step registry). Implemented in
// modules/ttest/.

#include "chain.h"
#include "workspace.h"

#include <QString>

#include <functional>

class QWidget;

// The t-test configuration dialog, then the run and its result tab. A
// non-null onAddToChain adds an "Add to Chain" checkbox that, alongside
// running the t-test as normal, hands the parameters just used to it as a
// ChainStep.
void showTTestDialog(Workspace& ws, std::function<void(const ChainStep&)> onAddToChain = nullptr);

// Runs a RunTTest step on the active traces: the step's own trace range, with
// the last alignment's shifts if use_last_alignment and there is one. False
// (with err set) on failure.
bool runTTestChainStep(Workspace& ws, const ChainStep& step, QWidget* msg_parent, QString& err);
