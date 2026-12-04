#include "result_view.h"

#include <QDialog>
#include <QVBoxLayout>

namespace {
ResultViewHost& host() {
    static ResultViewHost h;
    return h;
}
}  // namespace

void setResultViewHost(ResultViewHost h) { host() = std::move(h); }

void showResultView(QWidget* parent, QWidget* view, const QString& title, QSize window_size) {
    if (host()) {
        host()(view, title);
        return;
    }
    auto* dlg = new QDialog(parent);
    dlg->setAttribute(Qt::WA_DeleteOnClose);
    dlg->setWindowTitle(title);
    auto* vl = new QVBoxLayout(dlg);
    vl->setContentsMargins(0, 0, 0, 0);
    vl->addWidget(view);
    dlg->resize(window_size);
    dlg->show();
}
