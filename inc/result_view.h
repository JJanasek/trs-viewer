#pragma once

// Where a result that is more than curves goes (a matrix, CPA's guesses, the
// t-test on every bit): a new result tab of the main window, so it sits with
// the other results, tiles with them and closes like them, instead of in a
// window of its own.
//
// The main window registers itself as the host when it starts. Without one
// (a widget test, a tool run on its own) the view gets its own window.

#include <QSize>
#include <QString>

#include <functional>

class QWidget;

using ResultViewHost = std::function<void(QWidget* view, const QString& title)>;

// Replaces the host; an empty function removes it.
void setResultViewHost(ResultViewHost host);

// Shows `view` (no parent yet, ownership passes) as a result titled `title`.
// parent and window_size are only used for the window of its own.
void showResultView(QWidget* parent, QWidget* view, const QString& title,
                    QSize window_size = QSize(1000, 700));
