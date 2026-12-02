#include "heatmap_window.h"
#include "movable_dialog.h"
#include "crash_handler.h"
#include "spectral.h"
#include "heatmap_widget.h"
#include "ttest.h"
#include "ttest_run.h"
#include "ttest_bivariate.h"
#include "combine_dialog.h"
#include "dcor.h"
#include "ttest_dcor.h"
#include "pattern_align.h"
#include "theme.h"
#include "figure_dialog.h"
#include "align.h"
#include "xcorr.h"
#include "cpa.h"
#include "snr.h"
#include "leakage_model.h"
#include "leakage_model_dialog.h"
#include "chain.h"
#include "transform_registry.h"
#include "param_dialog.h"
#include "gui_common.h"
#include "analysis_registry.h"
#include "flow_layout.h"
#include "job_manager.h"
#include "npz.h"
#include "shifts_io.h"
#include "bit_scan.h"
#include <QDockWidget>
#include <QProgressBar>
#include <set>
#include <QActionGroup>
#include <QWidgetAction>
#include <QToolButton>
#include <QStyleHints>
#include <QAbstractButton>
#include <QPointer>
#include <QListWidgetItem>
#include <QDir>
#include <QMimeData>
#include <QDropEvent>
#include <QDragEnterEvent>
#include <QApplication>
#include <QDesktopServices>
#include <QUrl>
#include <QButtonGroup>
#include <QCheckBox>
#include <QComboBox>
#include <QColorDialog>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFileInfo>
#include <QSettings>
#include <QFormLayout>
#include <QFrame>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QEventLoop>
#include <QInputDialog>
#include <QLineEdit>
#include <QLabel>
#include <QMenu>
#include <QMenuBar>
#include <QLocale>
#include <QMessageBox>
#include <QPainter>
#include <QPdfWriter>
#include <QPageLayout>
#include <QPageSize>
#include <QProgressDialog>
#include <QPushButton>
#include <QShortcut>
#include <QRadioButton>
#include <QGuiApplication>
#include <QScreen>
#include <QScrollArea>
#include <QScrollBar>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QSplitter>
#include <QStandardItemModel>
#include <QHeaderView>
#include <QStatusBar>
#include <QTableWidget>
#include <QTextBrowser>
#include <QClipboard>
#include <QVBoxLayout>
#include <unsupported/Eigen/FFT>
#include <algorithm>
#include <chrono>
#include <numeric>
#include <mutex>
#include <cmath>
#include <cstdio>
#include <limits>

// "Auto-clip [98.0] %" — a button plus the percentile it clips to, used by
// both heatmap viewers (Load heatmap NPY and the cross-correlation result).
// Clicking sets the colour range to [p-th percentile from the bottom, p-th
// from the top] of the displayed values (see HeatmapWidget::computeClipRange),
// so 98 discards the 2 % of outliers at each tail. The percentile used to be
// fixed at 98; how much to clip depends on how heavy the matrix's tails are,
// so it is a spinbox now.
// ---------------------------------------------------------------------------
// Heatmap window layout: a slim top bar, then the heatmap with a collapsible
// settings panel to its right. Used by the cross-correlation, loaded-heatmap
// and leakage-plane windows so their many display controls don't stack up
// as rows above the matrix.
// ---------------------------------------------------------------------------
QWidget* widgetRow(std::initializer_list<QWidget*> ws) {
    auto* w = new QWidget;
    auto* l = new QHBoxLayout(w);
    l->setContentsMargins(0, 0, 0, 0);
    l->setSpacing(6);
    for (QWidget* x : ws) l->addWidget(x);
    l->addStretch();
    return w;
}

QLabel* sectionCaption(const QString& text) {
    auto* l = new QLabel(text);
    QFont f = l->font();
    f.setBold(true);
    l->setFont(f);
    l->setContentsMargins(0, 6, 0, 0);
    return l;
}

QWidget* panelSection(const QString& title, QWidget* content) {
    auto* g = new QGroupBox(title);
    auto* l = new QVBoxLayout(g);
    l->addWidget(content);
    return g;
}

// The colour controls every heatmap window has, as one form.
QWidget* makeHeatmapColourSection(QComboBox* scheme, QDoubleSpinBox* vmin,
                                         QDoubleSpinBox* vmax, QWidget* autoclip,
                                         QCheckBox* abs, QDoubleSpinBox* sigma,
                                         QDoubleSpinBox* gamma, QCheckBox* thresh_chk,
                                         QDoubleSpinBox* thresh)
{
    auto* w = new QWidget;
    auto* f = new QFormLayout(w);
    f->setContentsMargins(0, 0, 0, 0);
    f->addRow("Scheme:", scheme);
    f->addRow("Min:", vmin);
    f->addRow("Max:", vmax);
    f->addRow(autoclip);
    f->addRow(abs);
    f->addRow(sectionCaption("Filter"));
    f->addRow("Gaussian σ:", sigma);
    f->addRow("Power γ:", gamma);
    f->addRow(thresh_chk);
    f->addRow("Level:", thresh);
    return w;
}

// A drop-down button whose entries click existing (hidden) buttons, so their
// handlers stay exactly as they were.
QToolButton* makeMenuButton(const QString& text, QWidget* parent,
                                   std::initializer_list<std::pair<QString, QPushButton*>> items)
{
    auto* tb = new QToolButton(parent);
    tb->setText(text);
    tb->setPopupMode(QToolButton::InstantPopup);
    tb->setToolButtonStyle(Qt::ToolButtonTextOnly);
    auto* m = new QMenu(tb);
    for (const auto& [label, target] : items) {
        target->setParent(parent);
        target->hide();
        QObject::connect(m->addAction(label), &QAction::triggered, target, &QPushButton::click);
    }
    tb->setMenu(m);
    return tb;
}

void layoutHeatmapWindow(QDialog* dlg, HeatmapWidget* heatmap,
                                const std::vector<QWidget*>& top_rows,
                                QBoxLayout* toolbar_l,
                                const std::vector<QWidget*>& sections)
{
    auto* panel = new QWidget;
    auto* pl    = new QVBoxLayout(panel);
    pl->setContentsMargins(2, 0, 4, 0);
    pl->setSpacing(6);
    for (QWidget* sct : sections) pl->addWidget(sct);
    pl->addStretch();

    auto* scroll = new QScrollArea;
    scroll->setWidget(panel);
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    scroll->setMinimumWidth(280);

    auto* split = new QSplitter(Qt::Horizontal);
    split->addWidget(heatmap);
    split->addWidget(scroll);
    split->setStretchFactor(0, 1);
    split->setStretchFactor(1, 0);
    split->setCollapsible(0, false);
    split->setSizes({900, 300});

    auto* toggle = new QPushButton("Display");
    toggle->setCheckable(true);
    toggle->setToolTip("Show or hide the colour, region, navigation and annotation settings");
    const bool shown = QSettings("trs-viewer", "trs-viewer").value("heatmap/panel", true).toBool();
    toggle->setChecked(shown);
    scroll->setVisible(shown);
    QObject::connect(toggle, &QPushButton::toggled, scroll, [scroll](bool on) {
        scroll->setVisible(on);
        QSettings("trs-viewer", "trs-viewer").setValue("heatmap/panel", on);
    });
    toolbar_l->addWidget(toggle);

    auto* vl = new QVBoxLayout(dlg);
    vl->setContentsMargins(4, 4, 4, 4);
    vl->setSpacing(4);
    for (QWidget* r : top_rows) if (r) vl->addWidget(r);
    vl->addWidget(split, 1);
}

QWidget* makeAutoClipRow(HeatmapWidget* heatmap,
                                QDoubleSpinBox* sp_vmin, QDoubleSpinBox* sp_vmax,
                                QDoubleSpinBox** sp_pct_out)
{
    auto* row = new QWidget;
    auto* hl  = new QHBoxLayout(row);
    hl->setContentsMargins(0, 0, 0, 0);
    hl->setSpacing(2);
    auto* btn = new QPushButton("Auto-clip");
    auto* sp  = new QDoubleSpinBox;
    sp->setRange(50.0, 99.9);
    sp->setDecimals(1);
    sp->setSingleStep(0.5);
    sp->setValue(98.0);
    sp->setSuffix(" %");
    sp->setToolTip("Percentile to clip the colour range to, symmetrically: "
                   "98 % keeps values between the 2nd and 98th percentile, "
                   "so a few extreme cells can't wash out the rest.");
    QObject::connect(btn, &QPushButton::clicked, heatmap, [=]() {
        float cmin, cmax;
        heatmap->computeClipRange(static_cast<float>(sp->value() / 100.0), cmin, cmax);
        sp_vmin->setValue(static_cast<double>(cmin));
        sp_vmax->setValue(static_cast<double>(cmax));
        heatmap->setColorRange(cmin, cmax);
    });
    hl->addWidget(btn);
    hl->addWidget(sp);
    if (sp_pct_out) *sp_pct_out = sp;
    return row;
}

// Third row of heatmap controls, shared by both heatmap viewers: render-time
// Contrast/Brightness (see HeatmapWidget::setContrast) and a "Reset colours"
// button that puts every display control back to how the viewer opened —
// colour range, scheme, blur, abs, gamma, threshold and the two tone knobs.
// Distinct from "Reset View", which only undoes pan/zoom. Must be called
// after the dialog has applied its own defaults, since that is the state it
// captures as "original". Every control here already pushes its value into
// the heatmap from its own change handler, so resetting is just setting the
// widgets; ordering matters only for abs, whose toggle snaps vmin, which is
// why the range is restored last.
QWidget* makeHeatmapToneRow(HeatmapWidget* heatmap,
                                   QComboBox* combo_scheme, QDoubleSpinBox* sp_sigma,
                                   QCheckBox* chk_abs, QDoubleSpinBox* sp_gamma,
                                   QCheckBox* chk_thresh, QDoubleSpinBox* sp_thresh,
                                   QDoubleSpinBox* sp_vmin, QDoubleSpinBox* sp_vmax,
                                   QDoubleSpinBox* sp_clip_pct)
{
    auto* row = new QWidget;
    auto* hl  = new QFormLayout(row);
    hl->setContentsMargins(0, 0, 0, 0);

    auto* sp_contrast = new QDoubleSpinBox;
    sp_contrast->setRange(0.1, 10.0); sp_contrast->setDecimals(2);
    sp_contrast->setSingleStep(0.1);  sp_contrast->setValue(1.0);
    sp_contrast->setToolTip("Stretches the colour mapping about its midpoint. "
                            "1 = as is; >1 pushes values toward the ends of the "
                            "scale, <1 flattens them toward the middle.");
    QObject::connect(sp_contrast, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
                     heatmap, [=](double v) { heatmap->setContrast(static_cast<float>(v)); });

    auto* sp_bright = new QDoubleSpinBox;
    // Range ±10, not ±1. The two controls are coupled: brightness shifts by a
    // fraction of the *stretched* scale, so how far it is useful to push it
    // depends on contrast. Together they map input t to
    //     t' = (t - 0.5)·contrast + 0.5 + brightness
    // and the visible slice of the data is the t for which t' lands in [0,1] —
    // a window of width 1/contrast centred at 0.5 - brightness/contrast.
    //
    // At contrast 1 that window is the whole range and ±1 already pushes
    // everything off the scale, which is why ±1 looked sufficient. At contrast
    // 10 the window is a tenth of the range, and reaching the top decile needs
    // brightness -4.5 — unreachable at the old limit, so the two controls
    // could not be combined to isolate the strongest cells at all.
    //
    // Over-driving is harmless: interpColormap clamps t' to [0,1], so values
    // past the useful bound (|brightness| > 0.5·contrast + 0.5) simply
    // saturate the whole map rather than misbehaving.
    sp_bright->setRange(-10.0, 10.0); sp_bright->setDecimals(2);
    sp_bright->setSingleStep(0.05); sp_bright->setValue(0.0);
    sp_bright->setToolTip(
        "Shifts the colour mapping, in units of the full range.\n"
        "0 = as is; +0.2 brightens everything by a fifth of the scale.\n\n"
        "Works together with Contrast: the two select a window of width "
        "1/contrast, centred at 0.5 − brightness/contrast. So to isolate just "
        "the strongest cells, raise Contrast first and then push Brightness "
        "negative — e.g. contrast 10 with brightness −4.5 shows only the top "
        "10 % of the range.\n\n"
        "Beyond roughly ±(0.5 × contrast + 0.5) the whole map saturates.");
    QObject::connect(sp_bright, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
                     heatmap, [=](double v) { heatmap->setBrightness(static_cast<float>(v)); });

    const int    init_scheme = combo_scheme->currentIndex();
    const bool   init_abs    = chk_abs->isChecked();
    const double init_vmin   = sp_vmin->value();
    const double init_vmax   = sp_vmax->value();

    auto* btn_reset = new QPushButton("Reset colours");
    btn_reset->setToolTip("Back to how this view opened: colour range, scheme, blur, "
                          "abs, gamma, threshold, contrast and brightness. "
                          "Pan/zoom are left alone — that's \"Reset View\".");

    // Region boost: drag a rectangle (Shift+drag always works; the button
    // makes plain drag select instead of pan) and, inside it only, cells are
    // colour-mapped against the region's own value range (at the Auto-clip
    // percentile) rather than the global one. The rest of the heatmap is
    // untouched — that's the point: the neighbourhood's strongest
    // correlations light up at full scale against a background that still
    // reads normally, so they stand out in the full picture.
    auto* btn_select = new QPushButton("Select region");
    btn_select->setCheckable(true);
    btn_select->setToolTip("Drag a rectangle on the heatmap; inside it, colours are re-scaled "
                           "to that region's own values (at the Auto-clip percentile) so its "
                           "strongest correlations stand out. The rest of the heatmap is left "
                           "as is. Shift+drag does the same without switching modes.");
    QObject::connect(btn_select, &QPushButton::toggled, heatmap, &HeatmapWidget::setSelectMode);

    auto* sp_boost = new QDoubleSpinBox;
    sp_boost->setRange(0.0, 100.0); sp_boost->setDecimals(0);
    sp_boost->setSingleStep(10.0);  sp_boost->setValue(100.0);
    sp_boost->setSuffix(" %");
    sp_boost->setToolTip("How far cells inside the region move from the global colour scale "
                         "to the region's own: 100 % = fully local, 0 % = off.");
    QObject::connect(sp_boost, QOverload<double>::of(&QDoubleSpinBox::valueChanged), heatmap,
                     [=](double v) { heatmap->setRegionBoost(static_cast<float>(v / 100.0)); });

    // The region's local range uses the same percentile as Auto-clip, and
    // follows it live.
    heatmap->setSelectionPercentile(static_cast<float>(sp_clip_pct->value() / 100.0));
    QObject::connect(sp_clip_pct, QOverload<double>::of(&QDoubleSpinBox::valueChanged), heatmap,
                     [=](double v) { heatmap->setSelectionPercentile(static_cast<float>(v / 100.0)); });

    auto* chk_dim = new QCheckBox("Dim outside");
    chk_dim->setChecked(false);
    chk_dim->setToolTip("Also darken everything outside the region. Off by default so the "
                        "full heatmap keeps its normal appearance around the boosted region.");
    QObject::connect(chk_dim, &QCheckBox::toggled, heatmap, &HeatmapWidget::setDimOutsideSelection);

    auto* btn_clear = new QPushButton("Clear region");
    QObject::connect(btn_clear, &QPushButton::clicked, heatmap, &HeatmapWidget::clearSelection);

    QObject::connect(btn_reset, &QPushButton::clicked, heatmap, [=]() {
        heatmap->clearSelection();
        sp_boost->setValue(100.0);
        chk_dim->setChecked(false);
        combo_scheme->setCurrentIndex(init_scheme);
        sp_sigma->setValue(0.0);
        sp_gamma->setValue(1.0);
        chk_thresh->setChecked(false);
        sp_thresh->setValue(0.5);
        sp_contrast->setValue(1.0);
        sp_bright->setValue(0.0);
        chk_abs->setChecked(init_abs);
        sp_vmin->setValue(init_vmin);
        sp_vmax->setValue(init_vmax);
    });

    hl->addRow("Contrast:", sp_contrast);
    hl->addRow("Brightness:", sp_bright);
    hl->addRow(btn_reset);
    hl->addRow(sectionCaption("Region"));
    hl->addRow(widgetRow({btn_select, btn_clear}));
    hl->addRow("Boost:", sp_boost);
    hl->addRow(chk_dim);
    return row;
}

// Fourth row of heatmap controls, for matrices far too large to drive by
// mouse (a 30k×30k correlation matrix on a ~1000 px view is ~900 cells per
// pixel): how zoomed-out pixels are formed, jumping to a region by
// coordinates, and finding the strongest cells automatically.
// ---------------------------------------------------------------------------
// Annotation row — persistent red boxes marking cells worth pointing at.
//
// Two ways in, because there are two reasons to want one: you have spotted a
// peak yourself and want to mark it, or you want the strongest peaks found and
// boxed for you. Both end up in the same list, both survive pan/zoom and every
// colour change, and both are drawn into the exported PNG.
// ---------------------------------------------------------------------------
QWidget* makeHeatmapAnnotateRow(HeatmapWidget* heatmap,
                                        int32_t rows, int32_t cols, QWidget* dlg)
{
    auto* row = new QWidget;
    auto* hl  = new QFormLayout(row);
    hl->setContentsMargins(0, 0, 0, 0);

    auto* btn_mode = new QPushButton("Annotate");
    btn_mode->setCheckable(true);
    btn_mode->setToolTip(
        "Drag on the heatmap to draw a red box around a peak. The box is "
        "labelled with the strongest value it covers.\n\n"
        "Right-click a box to delete it. Boxes stick to their cells through "
        "pan and zoom, and are included in the exported PNG.");
    QObject::connect(btn_mode, &QPushButton::toggled, heatmap, [=](bool on) {
        heatmap->setAnnotateMode(on);
    });

    auto* sp_top = new QSpinBox;
    sp_top->setRange(1, 50);
    sp_top->setValue(5);
    sp_top->setToolTip("How many of the strongest peaks to box.");

    auto* sp_pad = new QSpinBox;
    sp_pad->setRange(0, 100000);
    sp_pad->setValue(std::clamp(std::max(rows, cols) / 100, 1, 200));
    sp_pad->setToolTip("Half-size of each box, in cells. A peak is a single cell; "
                        "this is how much context to draw around it.");

    auto* btn_peaks = new QPushButton("Box top peaks");
    btn_peaks->setToolTip(
        "Find the strongest cells — at most one per tile, so they spread across "
        "the matrix rather than clustering on one blob — and box each of them. "
        "On a square matrix the main diagonal is skipped, since a "
        "self-correlation matrix is trivially 1.0 there.");
    QObject::connect(btn_peaks, &QPushButton::clicked, heatmap, [=]() {
        const int block = std::max(1, std::max(rows, cols) / 200);
        const auto spots = heatmap->findHotspots(sp_top->value(), block);
        if (spots.empty()) {
            QMessageBox::information(dlg, "Annotate", "No cells to rank.");
            return;
        }
        const int pad = sp_pad->value();
        for (const auto& h : spots)
            heatmap->addAnnotation(h.row - pad, h.col - pad, h.row + pad, h.col + pad,
                                    QString::number(h.value, 'g', 3));
    });

    auto* btn_sel = new QPushButton("Box region");
    btn_sel->setToolTip("Turn the current selection (shift-drag, or Mark && zoom) "
                         "into a permanent box.");
    QObject::connect(btn_sel, &QPushButton::clicked, heatmap, [=]() {
        if (!heatmap->hasSelection()) {
            QMessageBox::information(dlg, "Annotate",
                "Nothing is selected. Shift-drag on the heatmap first, or use "
                "\"Mark && zoom\" to select by coordinates.");
            return;
        }
        // Read the selection back through the same signal the nav row uses;
        // HeatmapWidget keeps it internally, so re-emit by re-selecting.
        heatmap->annotateCurrentSelection();
    });

    auto* btn_clear = new QPushButton("Clear boxes");
    QObject::connect(btn_clear, &QPushButton::clicked, heatmap, [=]() {
        heatmap->clearAnnotations();
    });

    auto* lbl_count = new QLabel;
    lbl_count->setStyleSheet(QString("color:%1;").arg(currentTheme().muted.name()));
    auto refresh = [=]() {
        const int n = static_cast<int>(heatmap->annotations().size());
        lbl_count->setText(n == 0 ? QString("no boxes")
                                  : QString("%1 box%2").arg(n).arg(n == 1 ? "" : "es"));
    };
    QObject::connect(heatmap, &HeatmapWidget::annotationsChanged, lbl_count, refresh);
    refresh();

    hl->addRow(btn_mode);
    hl->addRow("Top peaks:", sp_top);
    hl->addRow("± cells:", sp_pad);
    hl->addRow(widgetRow({btn_peaks, btn_sel}));
    hl->addRow(widgetRow({btn_clear, lbl_count}));
    return row;
}

QWidget* makeHeatmapNavRow(HeatmapWidget* heatmap, int32_t rows, int32_t cols,
                                  QWidget* dlg)
{
    auto* row = new QWidget;
    auto* hl  = new QFormLayout(row);
    hl->setContentsMargins(0, 0, 0, 0);

    auto* cmb_ds = new QComboBox;
    cmb_ds->addItem("Peak |v|");
    cmb_ds->addItem("Mean");
    cmb_ds->addItem("Nearest");
    cmb_ds->setToolTip("What a pixel shows when it covers many cells (zoomed out).\n"
                       "Peak |v|: the strongest cell of the block — small hotspots stay "
                       "visible at any zoom.\nMean: the block average.\nNearest: one "
                       "arbitrary cell (the old behaviour) — on a huge matrix most cells "
                       "are never drawn, so a 300×300 hotspot in 30k×30k just disappears.");
    QObject::connect(cmb_ds, QOverload<int>::of(&QComboBox::currentIndexChanged), heatmap, [=](int i) {
        heatmap->setDownsample(i == 0 ? HeatmapWidget::Downsample::Peak
                             : i == 1 ? HeatmapWidget::Downsample::Mean
                                      : HeatmapWidget::Downsample::Nearest);
    });

    auto* sp_row  = new QSpinBox; sp_row->setRange(0, std::max(0, rows - 1));
    auto* sp_col  = new QSpinBox; sp_col->setRange(0, std::max(0, cols - 1));
    auto* sp_size = new QSpinBox; sp_size->setRange(1, std::max(rows, cols));
    sp_size->setValue(std::clamp(300, 1, std::max(rows, cols)));
    for (auto* sp : {sp_row, sp_col, sp_size}) sp->setToolTip(
        "Centre and side length (cells) of a region to mark and zoom to — the way to "
        "reach a specific spot when one screen pixel spans dozens of cells.");

    auto* btn_goto = new QPushButton("Mark && zoom");
    QObject::connect(btn_goto, &QPushButton::clicked, heatmap, [=]() {
        const int h = sp_size->value() / 2;
        heatmap->setSelection(sp_row->value() - h, sp_col->value() - h,
                               sp_row->value() + (sp_size->value() - h) - 1,
                               sp_col->value() + (sp_size->value() - h) - 1);
        heatmap->zoomToSelection(0.1);
    });
    auto* btn_zoom_sel = new QPushButton("Zoom to region");
    QObject::connect(btn_zoom_sel, &QPushButton::clicked, heatmap, [=]() { heatmap->zoomToSelection(0.1); });

    // A region drawn by mouse fills the boxes in, so it can be re-centred or
    // tweaked numerically afterwards.
    QObject::connect(heatmap, &HeatmapWidget::regionSelected, heatmap, [=](int r0, int c0, int r1, int c1) {
        sp_row->setValue((r0 + r1) / 2);
        sp_col->setValue((c0 + c1) / 2);
        sp_size->setValue(std::max(r1 - r0, c1 - c0) + 1);
    });

    // Hotspot finder: the strongest cells, one per tile, listed strongest
    // first; picking one marks a region around it and zooms there.
    auto* btn_find = new QPushButton("Find hotspots…");
    btn_find->setToolTip("List the strongest |value| cells, at most one per tile so they "
                         "spread across the matrix; on a square matrix the main diagonal "
                         "is skipped. Pick one to mark a region around it and zoom in.");
    QObject::connect(btn_find, &QPushButton::clicked, heatmap, [=]() {
        const int block = std::max(1, std::max(rows, cols) / 200);   // <= ~40k tiles
        const auto spots = heatmap->findHotspots(25, block);
        if (spots.empty()) {
            QMessageBox::information(dlg, "Hotspots", "No cells to rank.");
            return;
        }
        auto* d = new QDialog(dlg);
        d->setAttribute(Qt::WA_DeleteOnClose);
        d->setWindowTitle(QString("Hotspots — top %1, one per %2×%2 tile").arg(spots.size()).arg(block));
        auto* vl   = new QVBoxLayout(d);
        auto* list = new QListWidget;
        for (const auto& h : spots)
            list->addItem(QString("(%1, %2)    %3").arg(h.row).arg(h.col).arg(h.value, 0, 'g', 4));
        vl->addWidget(new QLabel("Pick one to mark a region around it and zoom there:"));
        vl->addWidget(list, 1);
        const int half = std::max(sp_size->value(), block) / 2;
        QObject::connect(list, &QListWidget::currentRowChanged, heatmap, [=](int i) {
            if (i < 0 || i >= static_cast<int>(spots.size())) return;
            const auto& h = spots[static_cast<size_t>(i)];
            heatmap->setSelection(h.row - half, h.col - half, h.row + half, h.col + half);
            heatmap->zoomToSelection(0.1);
        });
        d->resize(360, 420);
        d->show();
    });

    hl->addRow("Zoomed-out:", cmb_ds);
    hl->addRow(btn_find);
    hl->addRow(sectionCaption("Go to"));
    hl->addRow("Row:", sp_row);
    hl->addRow("Col:", sp_col);
    hl->addRow("Size:", sp_size);
    hl->addRow(widgetRow({btn_goto, btn_zoom_sel}));
    return row;
}

void showMatrixWindow(QWidget* parent, std::vector<float> data, int32_t rows, int32_t cols,
                             const MatrixWindowOptions& opt)
{
    auto* dlg = new QDialog(parent);
    dlg->setAttribute(Qt::WA_DeleteOnClose);
    dlg->setWindowTitle(opt.title);
    dlg->resize(820, 760);

    auto* heatmap = new HeatmapWidget(dlg);
    heatmap->setMatrix(data, rows, cols);

    auto* lbl_hover = new QLabel("Hover over matrix to inspect values");
    lbl_hover->setTextInteractionFlags(Qt::TextSelectableByMouse);

    auto* lbl_vmin = new QLabel("Color min:");
    auto* lbl_vmax = new QLabel("Color max:");
    auto* sp_vmin  = new QDoubleSpinBox;
    auto* sp_vmax  = new QDoubleSpinBox;
    sp_vmin->setRange(-1e9, 1e9); sp_vmin->setDecimals(4); sp_vmin->setSingleStep(0.1);
    sp_vmax->setRange(-1e9, 1e9); sp_vmax->setDecimals(4); sp_vmax->setSingleStep(0.1);

    {
        float dmin = 1e38f, dmax = -1e38f;
        for (float v : data) { dmin = std::min(dmin, v); dmax = std::max(dmax, v); }
        float abs_max = std::max(std::abs(dmin), std::abs(dmax));
        sp_vmin->setValue(static_cast<double>(-abs_max));
        sp_vmax->setValue(static_cast<double>( abs_max));
        heatmap->setColorRange(-abs_max, abs_max);
    }

    QObject::connect(sp_vmin, QOverload<double>::of(&QDoubleSpinBox::valueChanged), [=](double v) {
        heatmap->setColorRange(static_cast<float>(v), static_cast<float>(sp_vmax->value()));
    });
    QObject::connect(sp_vmax, QOverload<double>::of(&QDoubleSpinBox::valueChanged), [=](double v) {
        heatmap->setColorRange(static_cast<float>(sp_vmin->value()), static_cast<float>(v));
    });

    QObject::connect(heatmap, &HeatmapWidget::hoverInfo, dlg, [lbl_hover, hover = opt.hover](int s1, int s2, float val) {
        lbl_hover->setText(hover(s1, s2, val));
    });

    // Processing controls
    auto* lbl_scheme  = new QLabel("Color scheme:");
    auto* combo_scheme = new QComboBox;
    combo_scheme->addItems({"RdBu", "Grayscale", "Hot", "Viridis", "Plasma"});
    QObject::connect(combo_scheme, QOverload<int>::of(&QComboBox::currentIndexChanged), [=](int idx) {
        heatmap->setColorScheme(static_cast<ColorScheme>(idx));
    });

    auto* lbl_sigma   = new QLabel("Gaussian σ:");
    auto* sp_sigma    = new QDoubleSpinBox;
    sp_sigma->setRange(0.0, 50.0); sp_sigma->setDecimals(1); sp_sigma->setSingleStep(0.5);
    sp_sigma->setValue(0.0); sp_sigma->setSpecialValueText("off");
    QObject::connect(sp_sigma, QOverload<double>::of(&QDoubleSpinBox::valueChanged), [=](double v) {
        heatmap->setGaussianSigma(static_cast<float>(v));
    });

    auto* chk_abs    = new QCheckBox("Abs value");

    // A magnitude map wants a sequential colormap, a signed one a diverging
    // one: follow Abs value between RdBu (0) and Viridis (3) unless the user
    // picked something else.
    QObject::connect(chk_abs, &QCheckBox::toggled, combo_scheme, [combo_scheme](bool on) {
        if (on && combo_scheme->currentIndex() == 0)       combo_scheme->setCurrentIndex(3);
        else if (!on && combo_scheme->currentIndex() == 3) combo_scheme->setCurrentIndex(0);
    });
    QObject::connect(chk_abs, &QCheckBox::toggled, [=](bool on) {
        heatmap->setAbsValue(on);
        // Abs collapses all values to [0, vmax] — snap vmin to 0 so the
        // colour range is correct; restore symmetric range when unchecked.
        if (on) {
            sp_vmin->setValue(0.0);
            heatmap->setColorRange(0.0f, static_cast<float>(sp_vmax->value()));
        } else {
            double vm = sp_vmax->value();
            sp_vmin->setValue(-vm);
            heatmap->setColorRange(static_cast<float>(-vm), static_cast<float>(vm));
        }
    });

    auto* lbl_gamma  = new QLabel("Power γ:");
    auto* sp_gamma   = new QDoubleSpinBox;
    // min=1.0 so setSpecialValueText shows "off" at the off-state (gamma=1)
    sp_gamma->setRange(1.0, 10.0); sp_gamma->setDecimals(2); sp_gamma->setSingleStep(0.1);
    sp_gamma->setValue(1.0); sp_gamma->setSpecialValueText("off");
    QObject::connect(sp_gamma, QOverload<double>::of(&QDoubleSpinBox::valueChanged), [=](double v) {
        heatmap->setPowerGamma(static_cast<float>(v));
    });

    auto* chk_thresh  = new QCheckBox("Binary threshold |v|≥");
    auto* sp_thresh   = new QDoubleSpinBox;
    sp_thresh->setRange(0.0, 1e9); sp_thresh->setDecimals(4);
    sp_thresh->setSingleStep(0.05); sp_thresh->setValue(opt.threshold > 0.0f ? opt.threshold : 0.5);
    sp_thresh->setEnabled(false);
    QObject::connect(chk_thresh, &QCheckBox::toggled, [=](bool on) {
        sp_thresh->setEnabled(on);
        heatmap->setBinaryThreshold(on, static_cast<float>(sp_thresh->value()));
    });
    QObject::connect(sp_thresh, QOverload<double>::of(&QDoubleSpinBox::valueChanged), [=](double v) {
        if (chk_thresh->isChecked())
            heatmap->setBinaryThreshold(true, static_cast<float>(v));
    });

    auto* btn_reset_view = new QPushButton("Reset View");
    QObject::connect(btn_reset_view, &QPushButton::clicked, heatmap, &HeatmapWidget::resetView);

    QDoubleSpinBox* sp_clip_pct = nullptr;
    auto* btn_autoclip = makeAutoClipRow(heatmap, sp_vmin, sp_vmax, &sp_clip_pct);

    // Keep a shared_ptr so the export lambda can safely capture the data
    auto data_ptr = std::make_shared<std::vector<float>>(std::move(data));

    auto* btn_exp_png = new QPushButton("Export PNG…");
    QObject::connect(btn_exp_png, &QPushButton::clicked, dlg, [=]() {
        QString p = QFileDialog::getSaveFileName(dlg, "Export as PNG", recentDir("export"), "PNG images (*.png)");
        if (p.isEmpty()) return;
        updateRecentDir("export", p);
        if (!heatmap->exportPng(p))
            QMessageBox::critical(dlg, "Export failed", "Could not write:\n" + p);
        else
            QMessageBox::information(dlg, "Saved", "Saved: " + p);
    });

    auto* btn_exp_npy = new QPushButton("Export .npy…");
    QObject::connect(btn_exp_npy, &QPushButton::clicked, dlg, [=]() {
        QString p = QFileDialog::getSaveFileName(dlg, "Export as NumPy", recentDir("npy"), "NumPy files (*.npy)");
        if (p.isEmpty()) return;
        updateRecentDir("npy", p);
        FILE* fp = std::fopen(p.toLocal8Bit().constData(), "wb");
        if (!fp) { QMessageBox::critical(dlg, "Export failed", "Cannot create:\n" + p); return; }
        const uint8_t magic[] = {0x93,'N','U','M','P','Y',0x01,0x00};
        std::fwrite(magic, 1, 8, fp);
        std::string dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (" +
                           std::to_string(rows) + ", " + std::to_string(cols) + "), }";
        size_t content_len = dict.size() + 1;
        size_t header_len  = ((content_len + 10 + 63) / 64) * 64 - 10;
        dict.resize(header_len - 1, ' '); dict += '\n';
        uint16_t hl = static_cast<uint16_t>(header_len);
        uint8_t hl_b[2] = {uint8_t(hl & 0xFF), uint8_t(hl >> 8)};
        std::fwrite(hl_b, 1, 2, fp);
        std::fwrite(dict.c_str(), 1, dict.size(), fp);
        std::fwrite(data_ptr->data(), sizeof(float),
                    static_cast<size_t>(rows) * static_cast<size_t>(cols), fp);
        std::fclose(fp);
        QMessageBox::information(dlg, "Saved", "Saved: " + p);
    });

    auto* tone_row = makeHeatmapToneRow(heatmap, combo_scheme, sp_sigma, chk_abs, sp_gamma,
                                        chk_thresh, sp_thresh, sp_vmin, sp_vmax, sp_clip_pct);

    auto* bar   = new QWidget(dlg);
    auto* bar_l = new QHBoxLayout(bar);
    bar_l->setContentsMargins(4, 2, 4, 2);
    bar_l->addWidget(lbl_hover, 1);
    bar_l->addWidget(btn_reset_view);
    bar_l->addWidget(makeMenuButton("Export", dlg, {{"PNG image…", btn_exp_png},
                                                    {"Matrix as .npy…", btn_exp_npy}}));
    delete lbl_vmin; delete lbl_vmax; delete lbl_scheme; delete lbl_sigma; delete lbl_gamma;

    layoutHeatmapWindow(dlg, heatmap, {bar}, bar_l, {
        panelSection("Colour", makeHeatmapColourSection(combo_scheme, sp_vmin, sp_vmax, btn_autoclip,
                                                        chk_abs, sp_sigma, sp_gamma, chk_thresh, sp_thresh)),
        panelSection("Tone", tone_row),
        panelSection("Navigate", makeHeatmapNavRow(heatmap, rows, cols, dlg)),
        panelSection("Annotate", makeHeatmapAnnotateRow(heatmap, rows, cols, dlg)),
    });
    dlg->show();
}
