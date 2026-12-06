#pragma once

// The t-test's result views, shared by the dialog's runs and the chain step
// (ttest_gui.cpp): the result tab, the live view, and the pattern, bivariate
// and every-bit results. Internal to modules/ttest/.

#include "align.h"
#include "bit_scan.h"
#include "chain.h"
#include "cpa.h"
#include "dcor.h"
#include "figure_dialog.h"
#include "flow_layout.h"
#include "gui_common.h"
#include "heatmap_widget.h"
#include "heatmap_window.h"
#include "job_manager.h"
#include "movable_dialog.h"
#include "npz.h"
#include "pattern_align.h"
#include "plot_widget.h"
#include "theme.h"
#include "ttest.h"
#include "ttest_bivariate.h"
#include "ttest_dcor.h"
#include "ttest_run.h"
#include "workspace.h"

#include <QDockWidget>
#include <QProgressBar>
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

#include <deque>
#include <memory>
#include <vector>

struct LiveTTestView;
QString formatEta(double secs);
void finishLiveTTestView(LiveTTestView& v, bool ok, const QString& err);

struct LiveTTestView {
    QPointer<QWidget>      holder;    // the tab's extra toolbar; null once the tab is closed
    QPointer<PlotWidget>   curve;     // t-curve: current snapshot + faded earlier ones
    QPointer<PlotWidget>   history;   // max|t| vs traces processed
    QPointer<QLabel>       status;
    QPointer<QProgressBar> bar;
    QPointer<QPushButton>  btn_pause, btn_stop, btn_cancel;
    QPointer<QCheckBox>    chk_overlay;

    std::shared_ptr<TTestLive> live;
    int     job_id    = -1;
    int32_t total     = 0;
    float   threshold = 4.5f;
    bool    finished  = false;

    struct Curve { std::shared_ptr<std::vector<float>> t; int64_t done = 0; };
    std::deque<Curve> earlier;   // oldest first, ≤ 3
    Curve current;
    std::shared_ptr<std::vector<float>> hist = std::make_shared<std::vector<float>>();
    int64_t first_cross     = -1;
    bool    curve_started   = false;
    bool    history_started = false;
    std::shared_ptr<const LiveTTestSnapshot> last;

    std::mutex m;
    std::shared_ptr<const LiveTTestSnapshot> pending;
    bool posted = false;
};

// "Welch t-test" and what kind of run it was: the group note, the order,
// its window, a sanity split.
QString ttestRunKind(const TTestOptions& o, const QString& group_note);

// The 1st-order curve, faded, behind a 2nd-order result (nothing if empty).
void addFirstOrderTrace(PlotWidget* pw, std::vector<float> t1);

// A finished t-test's tab: buildTTestResultTab, titled unless a plain
// 1st-order run, the 1st-order overlay (t1), and the axis in file samples
// (from first_sample) when the pipeline keeps sample positions.
void showTTestOutcome(Workspace& ws, const std::shared_ptr<TTestAccumulator>& acc, std::vector<float> t,
                      int64_t n0, int64_t n1, int32_t n_used, bool abs_value, const TTestOptions& o,
                      const QString& group_note, std::vector<float> t1,
                      const std::vector<std::shared_ptr<ITransform>>& pipeline, const TrsHeader& h,
                      int64_t first_sample);

// A new result tab with the full interactive t-test view (threshold line,
// Calc TH, Style, exports, Cut) from an already computed result. abs_value:
// the values are |t|. df_override / bands / title: pattern runs, whose result
// is several patterns' curves joined side by side.
void buildTTestResultTab(Workspace& ws, const std::shared_ptr<TTestAccumulator>& acc_ptr, std::vector<float> tstat, int64_t n0, int64_t n1, int32_t eff_count, bool abs_value,
                         const std::vector<double>* df_override = nullptr,
                         const std::vector<PlotWidget::PatternBand>& bands = {},
                         const QString& title_override = {},
                         const QString& value_label_override = {});

void showLagResult(Workspace& ws, const LagResult& r, const BivariateWindow& w, const std::vector<std::shared_ptr<ITransform>>& pipeline, const std::shared_ptr<TrsFile>& file, const QString& file_name, int32_t trace_count, bool abs_value, bool sanity);

void showBivariateResult(Workspace& ws, const BivariateResult& r, const BivariateWindow& a, const BivariateWindow& b, const std::vector<std::shared_ptr<ITransform>>& pipeline, const QString& file_name, bool sanity);

void showPatternTTestResult(Workspace& ws, const std::vector<Pattern>& pats, const std::vector<std::shared_ptr<TTestAccumulator>>& accs, std::vector<std::vector<float>> ts, const std::vector<std::vector<float>>& t1s, const std::vector<int64_t>& n0s, const std::vector<int64_t>& n1s, int32_t count, bool abs_value, const QString& run_kind, bool show_first);

std::shared_ptr<LiveTTestView> createLiveTTestTab(Workspace& ws, const QString& title, int32_t total, bool abs_value, const std::shared_ptr<TTestLive>& live);

void applyLiveTTestSnapshot(Workspace& ws, LiveTTestView& v, const std::shared_ptr<const LiveTTestSnapshot>& snap);

// col0: the sample of column 0. raw_positions: whether the columns are raw
// samples (the pipeline keeps positions), so a curve tab's axis is set from
// col0 and dt (seconds per raw sample).
void showBitScanResult(Workspace& ws, std::shared_ptr<BitScanResult> r, const QString& label, int64_t col0, const QString& fname,
                       bool raw_positions = false, double dt = 0.0);
