#pragma once

// Align Traces' entry point for the main window: its menu entry and toolbar
// button, and the Chain Editor's built-in "Align Traces" step. Implemented in
// modules/align/.

#include "chain.h"
#include "workspace.h"

#include <functional>

// The Align Traces dialog. A non-null onAddToChain makes "Use Alignment for This Dataset"
// also hand the parameters just used to it as a ChainStep.
void showAlignDialog(Workspace& ws, std::function<void(const ChainStep&)> onAddToChain = nullptr);
