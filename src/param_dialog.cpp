#include "param_dialog.h"

#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QLabel>
#include <QLineEdit>
#include <QSpinBox>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>

bool editParams(QWidget* parent, const QString& title, const QString& intro,
                const std::vector<ParamSpec>& specs, Params& io) {
    QDialog d(parent);
    d.setWindowTitle(title);
    auto* fl = new QFormLayout(&d);

    if (!intro.isEmpty()) {
        auto* lbl = new QLabel(intro);
        lbl->setWordWrap(true);
        fl->addRow(lbl);
    }

    const Params start = normalizedParams(specs, io);
    // One reader per input, run when the dialog is accepted.
    std::vector<std::function<void(Params&)>> readers;

    for (const ParamSpec& s : specs) {
        QWidget* w = nullptr;
        switch (s.type) {
        case ParamSpec::Type::Int: {
            // QSpinBox holds an int: a wider range is cut to what it can show.
            const double lim = std::numeric_limits<int>::max();
            auto* sp = new QSpinBox;
            sp->setRange(static_cast<int>(std::clamp(s.min, -lim, lim)),
                         static_cast<int>(std::clamp(s.max, -lim, lim)));
            sp->setValue(static_cast<int>(paramInt(start, s.key)));
            readers.push_back([sp, key = s.key](Params& p) { p[key] = sp->value(); });
            w = sp;
            break;
        }
        case ParamSpec::Type::Real: {
            auto* sp = new QDoubleSpinBox;
            sp->setDecimals(s.decimals);
            sp->setRange(s.min, s.max);
            sp->setSingleStep(std::pow(10.0, -std::min(s.decimals, 2)));
            sp->setValue(paramReal(start, s.key));
            readers.push_back([sp, key = s.key](Params& p) { p[key] = sp->value(); });
            w = sp;
            break;
        }
        case ParamSpec::Type::Bool: {
            auto* cb = new QCheckBox;
            cb->setChecked(paramBool(start, s.key));
            readers.push_back([cb, key = s.key](Params& p) { p[key] = cb->isChecked(); });
            w = cb;
            break;
        }
        case ParamSpec::Type::Choice: {
            auto* cmb = new QComboBox;
            cmb->addItems(s.choices);
            cmb->setCurrentIndex(static_cast<int>(paramInt(start, s.key)));
            readers.push_back([cmb, key = s.key](Params& p) { p[key] = cmb->currentIndex(); });
            w = cmb;
            break;
        }
        case ParamSpec::Type::Text: {
            auto* le = new QLineEdit(paramText(start, s.key));
            readers.push_back([le, key = s.key](Params& p) { p[key] = le->text(); });
            w = le;
            break;
        }
        }
        w->setToolTip(s.tooltip);
        auto* lbl = new QLabel(s.label + ":");
        lbl->setToolTip(s.tooltip);
        fl->addRow(lbl, w);
    }

    auto* bb = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    fl->addRow(bb);
    QObject::connect(bb, &QDialogButtonBox::accepted, &d, &QDialog::accept);
    QObject::connect(bb, &QDialogButtonBox::rejected, &d, &QDialog::reject);
    // Modal, like the built-in stages' own parameter dialogs: the stage goes
    // into the tab that was active when Add was clicked.
    if (d.exec() != QDialog::Accepted) return false;

    Params out = start;
    for (const auto& read : readers) read(out);
    io = out;
    return true;
}
