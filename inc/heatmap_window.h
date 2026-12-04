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

QWidget* makeHeatmapColourSection(QComboBox* scheme, QDoubleSpinBox* vmin,
                                         QDoubleSpinBox* vmax, QWidget* autoclip,
                                         QCheckBox* abs, QDoubleSpinBox* sigma,
                                         QDoubleSpinBox* gamma, QCheckBox* thresh_chk,
                                         QDoubleSpinBox* thresh);

QToolButton* makeMenuButton(const QString& text, QWidget* parent,
                                   std::initializer_list<std::pair<QString, QPushButton*>> items);

void layoutHeatmapWindow(QDialog* dlg, HeatmapWidget* heatmap,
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

// A matrix in the heatmap window (colour, tone, navigate, annotate panel,
// PNG / .npy export). Used by Load heatmap NPY and the bivariate t-test.
struct MatrixWindowOptions {
    QString title;
    std::function<QString(int row, int col, float v)> hover;
    float threshold = 0.0f;   // > 0: preset the binary-threshold level (off until ticked)
};
void showMatrixWindow(QWidget* parent, std::vector<float> data, int32_t rows, int32_t cols,
                      const MatrixWindowOptions& opt);
