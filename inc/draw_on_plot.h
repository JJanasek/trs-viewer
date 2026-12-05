#pragma once
// "Draw on plot →": pick a sample range by dragging it on the main plot.

#include <QString>

#include <cstdint>
#include <functional>
#include <memory>

class QDialog;
class QPushButton;
class TrsFile;
class Workspace;

// A button that puts the main plot of `file` into crop-select mode; the
// range dragged there, in raw samples [start, end), goes to on_range and the
// plot returns to Pan. Closing `dlg` mid-drawing returns it to Pan as well.
// The plot is the one active now (the dialog's file), not whichever is later.
QPushButton* makeDrawOnPlotButton(Workspace& ws, QDialog* dlg, std::shared_ptr<TrsFile> file,
                                  const QString& tooltip,
                                  std::function<void(int64_t start, int64_t end)> on_range);
