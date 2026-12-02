#pragma once

// The generic parameter dialog: one input per ParamSpec (transform_registry.h),
// for stages and analyses that don't bring an editor of their own.

#include "transform_registry.h"

class QWidget;

// Shows the dialog with `io` as the starting values. True with `io` updated
// when the user accepts; false (io untouched) when they cancel. `intro` is an
// optional line of text above the inputs.
bool editParams(QWidget* parent, const QString& title, const QString& intro,
                const std::vector<ParamSpec>& specs, Params& io);
