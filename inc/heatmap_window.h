#pragma once

// The layout and control rows shared by the app's heatmap windows (loaded
// heatmaps, cross-correlation, CPA, the leakage time-frequency map): a slim
// top bar, the heatmap, and a collapsible settings panel of titled sections.
// See the comments at the definitions in src/heatmap_window.cpp.

#include "heatmap_widget.h"

#include <QString>

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <utility>
#include <vector>

class QCheckBox;
class QComboBox;
class QDialog;
class QDoubleSpinBox;
class QBoxLayout;
class QHBoxLayout;
class QPushButton;
class QLabel;
class QMenu;
class QSpinBox;
class QToolButton;
class QWidget;

QWidget* widgetRow(std::initializer_list<QWidget*> ws);

QLabel* sectionCaption(const QString& text);

QWidget* panelSection(const QString& title, QWidget* content);

// The colour range (symmetric, ±abs_max to start), scheme and Abs value of a
// heatmap, wired to it. Abs value snaps Min to 0 and back, and switches
// RdBu ↔ Viridis unless another scheme was picked.
struct HeatmapColourControls {
    QDoubleSpinBox* vmin = nullptr;
    QDoubleSpinBox* vmax = nullptr;
    QComboBox* scheme = nullptr;
    QCheckBox* abs = nullptr;
};
HeatmapColourControls makeHeatmapColourControls(HeatmapWidget* heatmap, float abs_max);

QWidget* makeHeatmapColourSection(QComboBox* scheme, QDoubleSpinBox* vmin,
                                         QDoubleSpinBox* vmax, QWidget* autoclip,
                                         QCheckBox* abs, QDoubleSpinBox* sigma,
                                         QDoubleSpinBox* gamma, QCheckBox* thresh_chk,
                                         QDoubleSpinBox* thresh);

QToolButton* makeMenuButton(const QString& text, QWidget* parent,
                            const std::vector<std::pair<QString, QPushButton*>>& items);

void layoutHeatmapWindow(QWidget* dlg, HeatmapWidget* heatmap,
                                const std::vector<QWidget*>& top_rows,
                                QBoxLayout* toolbar_l,
                                const std::vector<QWidget*>& sections);

QWidget* makeAutoClipRow(HeatmapWidget* heatmap,
                                QDoubleSpinBox* sp_vmin, QDoubleSpinBox* sp_vmax,
                                QDoubleSpinBox** sp_pct_out = nullptr);

QWidget* makeHeatmapToneRow(HeatmapWidget* heatmap,
                                   QComboBox* combo_scheme, QDoubleSpinBox* sp_sigma,
                                   QCheckBox* chk_abs, QDoubleSpinBox* sp_gamma,
                                   QCheckBox* chk_thresh, QDoubleSpinBox* sp_thresh,
                                   QDoubleSpinBox* sp_vmin, QDoubleSpinBox* sp_vmax,
                                   QDoubleSpinBox* sp_clip_pct);

QWidget* makeHeatmapAnnotateRow(HeatmapWidget* heatmap,
                                        int32_t rows, int32_t cols, QWidget* dlg);

QWidget* makeHeatmapNavRow(HeatmapWidget* heatmap, int32_t rows, int32_t cols,
                                  QWidget* dlg);

// A matrix in a result tab (result_view.h) with the heatmap panel (colour, tone, navigate, annotate,
// PNG / .npy export). Used by Load heatmap NPY, the bivariate t-test and
// cross-correlation.
struct MatrixWindowOptions {
    QString title;
    std::function<QString(int row, int col, float v)> hover;
    float threshold = 0.0f;   // > 0: preset the binary-threshold level (off until ticked)
    ColorScheme scheme = ColorScheme::RdBu;
    bool abs_value = false;   // start with Abs value ticked
    // The save-file dialog of the exports (default: movableSaveFileName).
    std::function<QString(QWidget* parent, const QString& caption, const QString& dir,
                          const QString& filter)> pick_save;

    // What a caller adds to the window: rows above the top bar, buttons in
    // it (after Reset View) and entries at the end of its Export menu.
    struct Extras {
        std::vector<QWidget*> rows;
        std::vector<QWidget*> buttons;
        std::vector<std::pair<QString, QPushButton*>> exports;
    };
    std::function<void(QWidget* view, HeatmapWidget* heatmap, Extras& extras)> extend;
};
void showMatrixWindow(QWidget* parent, std::shared_ptr<const std::vector<float>> data, int32_t rows,
                      int32_t cols, const MatrixWindowOptions& opt);
inline void showMatrixWindow(QWidget* parent, std::vector<float> data, int32_t rows, int32_t cols,
                             const MatrixWindowOptions& opt) {
    showMatrixWindow(parent, std::make_shared<const std::vector<float>>(std::move(data)), rows, cols, opt);
}
