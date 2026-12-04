#include "param_dialog.h"
#include "gui_common.h"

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
                const std::vector<ParamSpec>& specs, Params& io,
                const std::function<QString(const Params&)>& preview) {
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
    auto* lbl_preview = new QLabel;
    auto refresh = [&]() {
        if (!preview) return;
        Params now = start;
        for (const auto& read : readers) read(now);
        lbl_preview->setText(preview(now));
    };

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
            QObject::connect(sp, QOverload<int>::of(&QSpinBox::valueChanged), &d, [&](int) { refresh(); });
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
            QObject::connect(sp, QOverload<double>::of(&QDoubleSpinBox::valueChanged), &d, [&](double) { refresh(); });
            w = sp;
            break;
        }
        case ParamSpec::Type::Bool: {
            auto* cb = new QCheckBox;
            cb->setChecked(paramBool(start, s.key));
            readers.push_back([cb, key = s.key](Params& p) { p[key] = cb->isChecked(); });
            QObject::connect(cb, &QCheckBox::toggled, &d, [&](bool) { refresh(); });
            w = cb;
            break;
        }
        case ParamSpec::Type::Choice: {
            auto* cmb = new QComboBox;
            cmb->addItems(s.choices);
            cmb->setCurrentIndex(static_cast<int>(paramInt(start, s.key)));
            readers.push_back([cmb, key = s.key](Params& p) { p[key] = cmb->currentIndex(); });
            QObject::connect(cmb, QOverload<int>::of(&QComboBox::currentIndexChanged), &d, [&](int) { refresh(); });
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

    if (preview) {
        fl->addRow("Output:", lbl_preview);
        refresh();
    } else {
        delete lbl_preview;
    }
    addOkCancel(fl, &d);
    // Modal, like the built-in stages' own parameter dialogs: the stage goes
    // into the tab that was active when Add was clicked.
    if (d.exec() != QDialog::Accepted) return false;

    Params out = start;
    for (const auto& read : readers) read(out);
    io = out;
    return true;
}
