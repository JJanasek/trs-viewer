#pragma once
// QDialog::exec() without the modality. GNOME attaches a modal dialog to its
// parent window ("attach-modal-dialogs"), so it can only be moved together
// with the whole app. This shows the dialog non-modal and waits for it to
// finish, returning the same result exec() would. The rest of the app stays
// usable meanwhile: callers keep their file alive (a shared_ptr) and go back
// to it afterwards (MainWindow::returnToFile).

#include <QDialog>
#include <QEventLoop>
#include <QFileDialog>
#include <QPointer>
#include <QStringList>

inline int execMovable(QDialog& d) {
    int res = QDialog::Rejected;
    QEventLoop wait;
    QObject::connect(&d, &QDialog::finished, &wait, [&](int r) { res = r; wait.quit(); });
    // The dialog's parent window can be closed meanwhile, taking the dialog
    // with it: stop waiting then too.
    QObject::connect(&d, &QObject::destroyed, &wait, &QEventLoop::quit);
    d.show();
    d.raise();
    d.activateWindow();
    wait.exec();
    return res;
}

// Movable stand-ins for QFileDialog::getOpenFileName() & co. The dialog lives
// on the heap: if its parent window is closed while it is open, Qt deletes it
// with the parent and the QPointer notices.
inline QStringList pickFilesMovable(QWidget* parent, const QString& caption, const QString& dir,
                                    const QString& filter, QFileDialog::FileMode mode,
                                    QFileDialog::AcceptMode accept) {
    QPointer<QFileDialog> fd = new QFileDialog(parent, caption, dir, filter);
    fd->setFileMode(mode);
    fd->setAcceptMode(accept);
    const int res = execMovable(*fd);
    if (!fd) return {};
    const QStringList files = res == QDialog::Accepted ? fd->selectedFiles() : QStringList{};
    delete fd.data();
    return files;
}

inline QString movableOpenFileName(QWidget* parent, const QString& caption,
                                   const QString& dir = {}, const QString& filter = {}) {
    return pickFilesMovable(parent, caption, dir, filter, QFileDialog::ExistingFile,
                            QFileDialog::AcceptOpen).value(0);
}

inline QStringList movableOpenFileNames(QWidget* parent, const QString& caption,
                                        const QString& dir = {}, const QString& filter = {}) {
    return pickFilesMovable(parent, caption, dir, filter, QFileDialog::ExistingFiles,
                            QFileDialog::AcceptOpen);
}

inline QString movableSaveFileName(QWidget* parent, const QString& caption,
                                   const QString& dir = {}, const QString& filter = {}) {
    return pickFilesMovable(parent, caption, dir, filter, QFileDialog::AnyFile,
                            QFileDialog::AcceptSave).value(0);
}
