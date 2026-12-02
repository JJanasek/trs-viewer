#pragma once
// QDialog::exec() without the modality. GNOME attaches a modal dialog to its
// parent window ("attach-modal-dialogs"), so it can only be moved together
// with the whole app. This shows the dialog non-modal and waits for it to
// finish, returning the same result exec() would. The rest of the app stays
// usable meanwhile: callers keep their file alive (a shared_ptr) and go back
// to it afterwards (MainWindow::returnToFile).

#include <QDialog>
#include <QEventLoop>

inline int execMovable(QDialog& d) {
    int res = QDialog::Rejected;
    QEventLoop wait;
    QObject::connect(&d, &QDialog::finished, &wait, [&](int r) { res = r; wait.quit(); });
    d.show();
    d.raise();
    d.activateWindow();
    wait.exec();
    return res;
}
