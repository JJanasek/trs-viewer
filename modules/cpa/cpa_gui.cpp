// Analyze › CPA: the configuration dialog, the run (the leakage model editor,
// the model's leakages, the correlation as a background job) and the result
// window. The computation is in the core (inc/cpa.h), the model in Python
// (inc/leakage_model.h).

#include "align.h"
#include "analysis_registry.h"
#include "cpa.h"
#include "figure_dialog.h"
#include "gui_common.h"
#include "heatmap_widget.h"
#include "heatmap_window.h"
#include "job_manager.h"
#include "leakage_model.h"
#include "leakage_model_dialog.h"
#include "movable_dialog.h"
#include "npz.h"
#include "plot_widget.h"
#include "theme.h"
#include "ttest_bivariate.h"   // processedLength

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
#include <QSaveFile>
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

#include <algorithm>
#include <cmath>
#include <numeric>

namespace {

// A CPA run as configured in runCpaDialog()'s dialog.
struct CpaRun {
    std::shared_ptr<TrsFile> file;
    std::vector<std::shared_ptr<ITransform>> pipeline;
    int32_t first = 0, count = 0;      // traces
    int64_t s_first = 0, s_count = 0;  // raw samples (0 = to the end)
    int32_t M = 256;
    std::vector<int32_t> shifts;       // per trace of the run; empty = none
    QString model_code;                // what the model editor starts from; empty = its template
    int32_t outside_alignment = 0;     // traces left out: not covered by the alignment
};

void showCpaResult(Workspace& ws, std::shared_ptr<CpaResult> result_ptr, int64_t col0);

// Leakage models CPA can start from for a file's byte-array labels.
struct LabelModel { QString name; int32_t M; QString code; };
std::vector<LabelModel> labelModels(const TrsHeader& h) {
    std::vector<LabelModel> out;
    if (h.param_map.count("LEGACY_DATA")) return out;
    std::vector<std::pair<std::string, TrsTraceParam>> params(h.param_map.begin(), h.param_map.end());
    std::stable_sort(params.begin(), params.end(),
                     [](const auto& a, const auto& b) { return a.second.offset < b.second.offset; });
    for (const auto& [std_name, p] : params) {
        if (p.type != TrsParamType::BYTE || p.length < 2) continue;
        // The name comes from the file: it only labels the entry and, reduced
        // to identifier characters, the comment. The code uses a fixed variable
        // (`label`), so no name can add statements or clash with Python.
        const QString name = QString::fromStdString(std_name);
        QString safe;
        for (const QChar ch : name)
            safe += (ch.isLetterOrNumber() && ch.unicode() < 128) || ch == '_' ? ch : QChar('_');
        out.push_back({QString("%1: each bit").arg(name), p.length * 8,
            QString("import numpy as np\n\n"
                    "# One hypothesis per bit of %1: key_guess = 8 * byte + bit, so M = %2.\n"
                    "def get_leakages(plaintexts, ciphertexts, key_guess):\n"
                    "    label = plaintexts[:, %3:%4]\n"
                    "    return ((label[:, key_guess // 8] >> (key_guess %% 8)) & 1).astype(np.float32)\n")
                .arg(safe).arg(p.length * 8).arg(p.offset).arg(p.offset + p.length).replace("%%", "%")});
        out.push_back({QString("%1: Hamming weight of each byte").arg(name), p.length,
            QString("import numpy as np\n\n"
                    "HW = np.array([bin(x).count('1') for x in range(256)], dtype=np.float32)\n\n"
                    "# One hypothesis per byte of %1: key_guess = byte, so M = %2.\n"
                    "def get_leakages(plaintexts, ciphertexts, key_guess):\n"
                    "    label = plaintexts[:, %3:%4]\n"
                    "    return HW[label[:, key_guess]]\n")
                .arg(safe).arg(p.length).arg(p.offset).arg(p.offset + p.length)});
    }
    return out;
}

// The CPA run itself, from the settings captured in runCpaDialog(): the leakage
// model editor, the model's leakages (here: Python), the correlation (a
// background job) and the result window (showCpaResult).
void runCpa(Workspace& ws, const CpaRun& run) {
    Workspace* const wsp = &ws;      // by value into the lambdas
    QWidget* const win = ws.window();

    const int32_t first_trace      = run.first;
    const int32_t num_traces       = run.count;
    const int64_t eff_first_sample = run.s_first;
    const int64_t eff_n_samples    = run.s_count;
    const int32_t n_hypotheses     = run.M;
    // Result columns are raw samples from First sample on, if the pipeline
    // keeps sample positions; otherwise pipeline output indices.
    const int64_t col0 = keepsSamplePositions(run.pipeline) ? run.s_first : 0;
    if (run.outside_alignment > 0)
        wsp->showStatus(QString("CPA: %1 traces outside the alignment are left out.")
                                     .arg(run.outside_alignment), 10000);

    // ---- Step 2: Initialise Python (once) ----
    {
        std::string py_err;
        if (!LeakageModel::isInitialized() && !LeakageModel::globalInit(py_err)) {
            QMessageBox::critical(win, "CPA",
                "Failed to initialise Python:\n" + QString::fromStdString(py_err));
            return;
        }
    }

    // ---- Step 3: Leakage model editor dialog ----
    LeakageModelDialog model_dlg(run.file.get(), first_trace,
                                 std::min(5, num_traces), win);
    if (!run.model_code.isEmpty()) model_dlg.setCode(run.model_code);
    if (model_dlg.exec() != QDialog::Accepted) return;

    // Get the compiled model (re-compile if user didn't click Test first)
    LeakageModel* raw_model = model_dlg.compiledModel();
    std::unique_ptr<LeakageModel> owned_model;
    if (!raw_model) {
        owned_model = std::make_unique<LeakageModel>();
        std::string err;
        if (!owned_model->compile(model_dlg.code(), err)) {
            QMessageBox::critical(win, "CPA",
                "Failed to compile leakage model:\n" + QString::fromStdString(err));
            return;
        }
        raw_model = owned_model.get();
    }

    // ---- Step 4: the model's leakage for every guess and trace ----
    // On this thread: the model is Python, whose interpreter lives here.
    const std::vector<int32_t> traces = cpaTraces(run.count, run.shifts);
    if (traces.size() < 2) {
        QMessageBox::critical(win, "CPA failed", "Need at least 2 traces after excluding discarded ones.");
        return;
    }
    LeakageModel* model_ptr = raw_model;
    LeakageFn leakage_fn = [model_ptr](
        const std::vector<uint8_t>& data, int data_len,
        int n_tr, int hypothesis,
        std::vector<float>& out, std::string& err) -> bool
    {
        return model_ptr->evaluate(data, data_len, n_tr, hypothesis, out, err);
    };
    // The leakage matrix (M × traces floats) and the traces' data bytes are
    // allocated before the correlation's own memory check below.
    if (!confirmMemory(win, static_cast<int64_t>(traces.size())
                                * (static_cast<int64_t>(n_hypotheses) * 4 + run.file->header().data_length),
                       "The leakage model's output"))
        return;
    auto leakages = std::make_shared<std::vector<float>>();
    {
        QProgressDialog prog("Evaluating the leakage model…", "Cancel", 0, n_hypotheses, win);
        prog.setWindowModality(Qt::WindowModal);
        prog.setMinimumDuration(300);
        std::string err;
        const bool ok = evaluateCpaLeakages(run.file.get(), first_trace, traces, n_hypotheses,
                                            leakage_fn, *leakages,
                                            [&](int32_t done, int32_t total) {
                                                prog.setMaximum(total);
                                                prog.setValue(done);
                                                QApplication::processEvents();
                                                return !prog.wasCanceled();
                                            },
                                            err);
        if (!ok) {
            if (!err.empty()) QMessageBox::critical(win, "CPA failed", QString::fromStdString(err));
            return;
        }
    }

    // ---- Step 5: memory — every curve if it fits easily, else the strongest ----
    const int64_t raw_ns = eff_n_samples == 0
        ? run.file->header().num_samples - eff_first_sample
        : std::min<int64_t>(eff_n_samples, run.file->header().num_samples - eff_first_sample);
    const int64_t ns_out = processedLength(run.pipeline, raw_ns);
    const int64_t n_tr   = static_cast<int64_t>(traces.size());
    // All curves: CPA's own, plus the heatmap's copy and its display matrix.
    const int64_t all_bytes = estimateCpaBytes(n_tr, n_hypotheses, ns_out, n_hypotheses)
                            + 2 * static_cast<int64_t>(n_hypotheses) * ns_out * 4;
    const int64_t avail = memoryAvailableBytes();
    constexpr int32_t kTopCurves = 10;
    int32_t max_curves = n_hypotheses;
    if (n_hypotheses > kTopCurves && avail > 0 && all_bytes > avail / 2) {
        max_curves = kTopCurves;
        if (!confirmMemory(win, estimateCpaBytes(n_tr, n_hypotheses, ns_out, max_curves)
                                     + static_cast<int64_t>(max_curves) * ns_out * 4,
                           "CPA, keeping the 10 strongest curves"))
            return;
        wsp->showStatus(
            QString("CPA: all %1 curves would need %2 — keeping the %3 strongest; the table ranks every guess.")
                .arg(n_hypotheses).arg(gigabytes(all_bytes)).arg(max_curves), 15000);
    } else if (!confirmMemory(win, all_bytes, "CPA")) {
        return;
    }

    // ---- Step 6: the correlation, in the background ----
    struct CpaOut { CpaResult result; std::string err; };
    auto out = std::make_shared<CpaOut>();
    const CpaRun job = run;
    const QString title = QString("CPA — %1 guesses × %2 traces").arg(n_hypotheses).arg(n_tr);
    wsp->submitJob(title,
        [job, traces, leakages, max_curves, out](JobContext& ctx) {
            return correlateCpa(job.file.get(), job.first, traces, job.s_first, job.s_count, job.shifts,
                                job.pipeline, *leakages, job.M, max_curves, out->result,
                                [&ctx](int64_t done, int64_t total) {
                                    ctx.setProgress(done, total);
                                    return !ctx.cancelled();
                                },
                                out->err);
        },
        [wsp, win, out, col0](bool ok) {
            if (!ok) {
                if (!out->err.empty() && out->err != "Cancelled.")
                    QMessageBox::critical(win, "CPA failed", QString::fromStdString(out->err));
                return;
            }
            showCpaResult(*wsp, std::make_shared<CpaResult>(std::move(out->result)), col0);
        });
}

// The CPA result window: every guess ranked by its peak |r|, and the curves
// kept — as a guess × sample heatmap when there are all of them, as curves
// when only the strongest are.
void showCpaResult(Workspace& ws, std::shared_ptr<CpaResult> result_ptr, int64_t col0) {
    Workspace* const wsp = &ws;      // by value into the lambdas
    QWidget* const win = ws.window();

    const int32_t NS = result_ptr->n_samples;
    const int32_t n_hypotheses = result_ptr->n_hypotheses;
    if (n_hypotheses <= 0 || NS <= 0) return;
    const bool all_curves = result_ptr->allCurves();

    // Rank all hypotheses by peak absolute correlation
    struct HypPeak { int32_t hyp; float peak_r; int32_t peak_sample; };
    std::vector<HypPeak> ranked(static_cast<size_t>(n_hypotheses));
    for (int32_t k = 0; k < n_hypotheses; k++)
        ranked[static_cast<size_t>(k)] = {k, std::abs(result_ptr->peak_r[static_cast<size_t>(k)]),
                                          result_ptr->peak_sample[static_cast<size_t>(k)]};
    std::sort(ranked.begin(), ranked.end(),
              [](const HypPeak& a, const HypPeak& b){ return a.peak_r > b.peak_r; });

    auto* dlg = new QDialog(win);
    dlg->setAttribute(Qt::WA_DeleteOnClose);
    dlg->setWindowTitle(QString("CPA  n=%1  M=%2  samples %3–%4  best=h%5 (r=%6)")
        .arg(result_ptr->n_traces).arg(n_hypotheses).arg(col0).arg(col0 + NS - 1)
        .arg(ranked[0].hyp).arg(ranked[0].peak_r, 0, 'f', 4));
    dlg->resize(1100, 720);

    // The rows of result_ptr->corr: every guess in order, or the strongest few.
    const int32_t n_rows = static_cast<int32_t>(result_ptr->curve_hyp.size());
    auto curve = [result_ptr, NS](int32_t row) {
        const float* p = result_ptr->corr.data() + static_cast<size_t>(row) * static_cast<size_t>(NS);
        return std::make_shared<std::vector<float>>(p, p + NS);
    };

    auto* lbl_hover = new QLabel;
    QWidget* view = nullptr;
    HeatmapWidget* hm = nullptr;
    if (all_curves) {
        hm = new HeatmapWidget(dlg);
        hm->setMatrix(result_ptr->corr, n_hypotheses, NS);
        hm->setColorScheme(ColorScheme::RdBu);
        lbl_hover->setText("Hover over heatmap to inspect");
        QObject::connect(hm, &HeatmapWidget::hoverInfo, dlg, [lbl_hover, col0](int row, int col, float val) {
            if (row >= 0 && col >= 0)
                lbl_hover->setText(QString("hyp=%1  sample=%2  corr=%3")
                    .arg(row).arg(col0 + col).arg(val, 0, 'g', 5));
            else
                lbl_hover->setText("Hover over heatmap to inspect");
        });
        view = hm;
    } else {
        // Too many samples to keep every guess's curve: the strongest ones,
        // drawn as curves (a heatmap of a few rows that long would need
        // several copies of them).
        auto* pw = new PlotWidget(dlg);
        for (int32_t j = 0; j < n_rows; j++) {
            QColor c = themeTraceColor(j);
            if (j > 0) c.setAlpha(170);
            pw->addTrace(curve(j), c, QString("h%1").arg(result_ptr->curve_hyp[static_cast<size_t>(j)]));
        }
        pw->setAxisLabels("Sample", "Correlation r");
        pw->setXScale(1.0, static_cast<double>(col0));
        pw->resetView();
        lbl_hover->setText(QString("The %1 strongest of %2 guesses (all %2 would need too much memory "
                                   "at %3 samples); the table ranks every guess.")
                               .arg(n_rows).arg(n_hypotheses).arg(NS));
        lbl_hover->setWordWrap(true);
        view = pw;
    }

    // Top candidates table
    const int show_n = std::min<int>(static_cast<int>(ranked.size()), 16);
    const bool show_hex = (n_hypotheses <= 256);
    auto* tbl = new QTableWidget(show_n, show_hex ? 5 : 4, dlg);
    tbl->setEditTriggers(QAbstractItemView::NoEditTriggers);
    tbl->setSelectionBehavior(QAbstractItemView::SelectRows);
    tbl->horizontalHeader()->setStretchLastSection(false);
    tbl->verticalHeader()->hide();
    tbl->setHorizontalHeaderLabels(
        show_hex ? QStringList{"#", "Hyp", "Hex", "Peak |r|", "Sample"}
                 : QStringList{"#", "Hyp", "Peak |r|", "Sample"});
    for (int r = 0; r < show_n; r++) {
        const auto& p = ranked[static_cast<size_t>(r)];
        int col = 0;
        auto* rank_item = new QTableWidgetItem(QString::number(r + 1));
        rank_item->setTextAlignment(Qt::AlignCenter);
        tbl->setItem(r, col++, rank_item);
        auto* hyp_item = new QTableWidgetItem(QString::number(p.hyp));
        hyp_item->setTextAlignment(Qt::AlignCenter);
        tbl->setItem(r, col++, hyp_item);
        if (show_hex) {
            auto* hex_item = new QTableWidgetItem(
                QString("0x%1").arg(p.hyp, 2, 16, QLatin1Char('0')).toUpper());
            hex_item->setTextAlignment(Qt::AlignCenter);
            tbl->setItem(r, col++, hex_item);
        }
        auto* r_item = new QTableWidgetItem(QString::number(static_cast<double>(p.peak_r), 'f', 4));
        r_item->setTextAlignment(Qt::AlignCenter);
        if (r == 0) {
            QFont f = r_item->font(); f.setBold(true); r_item->setFont(f);
        }
        tbl->setItem(r, col++, r_item);
        auto* s_item = new QTableWidgetItem(QString::number(col0 + p.peak_sample));
        s_item->setTextAlignment(Qt::AlignCenter);
        tbl->setItem(r, col++, s_item);
    }
    tbl->resizeColumnsToContents();
    tbl->setFixedWidth(show_hex ? 280 : 220);
    tbl->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Expanding);

    // Buttons
    auto* btn_show_key = new QPushButton("Show corr traces...");
    auto* btn_exp_npy  = new QPushButton("Export .npy...");
    auto* btn_close    = new QPushButton("Close");
    btn_show_key->setVisible(all_curves);   // the plot already is these, otherwise
    btn_exp_npy->setToolTip(all_curves
        ? QString("The guess × sample matrix, float32 (%1, %2).").arg(n_hypotheses).arg(NS)
        : QString("The %1 curves shown, float32 (%1, %2), strongest first (guesses %3).")
              .arg(n_rows).arg(NS).arg([&]() {
                  QStringList l;
                  for (int32_t h : result_ptr->curve_hyp) l << QString::number(h);
                  return l.join(", ");
              }()));

    // Control row (above the view)
    auto* ctrl = new QHBoxLayout;
    ctrl->addWidget(lbl_hover, 1);
    if (hm) {
        // Color range, scheme and |r| for the heatmap.
        auto* sp_vmin = new QDoubleSpinBox; sp_vmin->setRange(-1e9, 1e9); sp_vmin->setDecimals(4); sp_vmin->setValue(-1.0);
        auto* sp_vmax = new QDoubleSpinBox; sp_vmax->setRange(-1e9, 1e9); sp_vmax->setDecimals(4); sp_vmax->setValue(1.0);
        {
            float lim = 0.0f;
            for (float v : result_ptr->corr) lim = std::max(lim, std::abs(v));
            sp_vmin->setValue(-lim); sp_vmax->setValue(lim);
            hm->setColorRange(-lim, lim);
        }
        QObject::connect(sp_vmin, QOverload<double>::of(&QDoubleSpinBox::valueChanged), [hm, sp_vmax](double v) { hm->setColorRange(v, sp_vmax->value()); });
        QObject::connect(sp_vmax, QOverload<double>::of(&QDoubleSpinBox::valueChanged), [hm, sp_vmin](double v) { hm->setColorRange(sp_vmin->value(), v); });

        auto* combo_scheme = new QComboBox;
        combo_scheme->addItems({"RdBu", "Grayscale", "Hot", "Viridis", "Plasma"});
        QObject::connect(combo_scheme, QOverload<int>::of(&QComboBox::currentIndexChanged), [hm](int i) {
            hm->setColorScheme(static_cast<ColorScheme>(i));
        });
        auto* chk_abs = new QCheckBox("Abs value");
        // A magnitude map wants a sequential colormap, a signed one a diverging
        // one: follow Abs value between RdBu (0) and Viridis (3) unless the user
        // picked something else.
        QObject::connect(chk_abs, &QCheckBox::toggled, combo_scheme, [combo_scheme](bool on) {
            if (on && combo_scheme->currentIndex() == 0)       combo_scheme->setCurrentIndex(3);
            else if (!on && combo_scheme->currentIndex() == 3) combo_scheme->setCurrentIndex(0);
        });
        QObject::connect(chk_abs, &QCheckBox::toggled, [hm, sp_vmin](bool on) {
            hm->setAbsValue(on);
            if (on) { sp_vmin->setValue(0); }
        });
        ctrl->addWidget(new QLabel("Min:")); ctrl->addWidget(sp_vmin);
        ctrl->addWidget(new QLabel("Max:")); ctrl->addWidget(sp_vmax);
        ctrl->addWidget(combo_scheme);
        ctrl->addWidget(chk_abs);
    }
    ctrl->addWidget(btn_show_key);
    ctrl->addWidget(btn_exp_npy);
    ctrl->addWidget(btn_close);

    // Show correlation traces for each hypothesis
    QObject::connect(btn_show_key, &QPushButton::clicked, dlg, [result_ptr, n_rows, curve, dlg]() {
        auto* td = new QDialog(dlg);
        td->setAttribute(Qt::WA_DeleteOnClose);
        td->setWindowTitle("CPA — Correlation traces per hypothesis");
        td->resize(900, 500);
        auto* pw = new PlotWidget(td);
        for (int32_t j = 0; j < n_rows; j++) {
            QColor c = themeTraceColor(j);
            c.setAlpha(180);
            pw->addTrace(curve(j), c, QString("h%1").arg(result_ptr->curve_hyp[static_cast<size_t>(j)]));
        }
        pw->setAxisLabels("Sample index", "Hypothesis");
        auto* vl = new QVBoxLayout(td);
        vl->addWidget(pw);
        td->show();
    });

    // Export .npy
    QObject::connect(btn_exp_npy, &QPushButton::clicked, dlg, [wsp, win, result_ptr, n_rows, NS]() {
        QString path = wsp->pickSaveFile(win, "Export CPA result", recentDir("npy"), "NumPy (*.npy)");
        if (path.isEmpty()) return;
        updateRecentDir("npy", path);
        // float32 (rows, NS): the header, then the result as it is (no copy of
        // a possibly large matrix); QSaveFile keeps an existing file if writing fails
        const std::vector<uint8_t> header = buildNpyBytes("<f4", n_rows, NS, nullptr, 0);
        const qint64 body = static_cast<qint64>(result_ptr->corr.size() * sizeof(float));
        QSaveFile f(path);
        if (!f.open(QIODevice::WriteOnly)
            || f.write(reinterpret_cast<const char*>(header.data()), static_cast<qint64>(header.size()))
                   != static_cast<qint64>(header.size())
            || f.write(reinterpret_cast<const char*>(result_ptr->corr.data()), body) != body
            || !f.commit()) {
            QMessageBox::critical(win, "Export CPA result", "Writing " + path + " failed: " + f.errorString());
        }
    });

    QObject::connect(btn_close, &QPushButton::clicked, dlg, &QDialog::close);

    // Left side: ctrl + view
    auto* left_widget = new QWidget(dlg);
    auto* left_vl = new QVBoxLayout(left_widget);
    left_vl->setContentsMargins(0, 0, 0, 0);
    left_vl->addLayout(ctrl);
    left_vl->addWidget(view, 1);

    // Right side: top candidates table
    auto* right_widget = new QWidget(dlg);
    auto* right_vl = new QVBoxLayout(right_widget);
    right_vl->setContentsMargins(4, 0, 0, 0);
    auto* lbl_top = new QLabel(
        QString("<b>Top %1 candidates</b>").arg(show_n));
    lbl_top->setTextFormat(Qt::RichText);
    right_vl->addWidget(lbl_top);
    right_vl->addWidget(tbl, 1);

    auto* splitter = new QSplitter(Qt::Horizontal, dlg);
    splitter->addWidget(left_widget);
    splitter->addWidget(right_widget);
    splitter->setStretchFactor(0, 1);
    splitter->setStretchFactor(1, 0);

    auto* vl_dlg = new QVBoxLayout(dlg);
    vl_dlg->addWidget(splitter, 1);

    dlg->show();
}

// The configuration dialog.
void runCpaDialog(Workspace& ws) {
    Workspace* const wsp = &ws;      // by value into the lambdas
    QWidget* const win = ws.window();
    // The active tab as it is while the dialog is built.
    const TraceSource src = ws.activeTraces();
    if (!src.file) {
        QMessageBox::information(win, "CPA", "No file loaded.");
        return;
    }
    const TrsHeader& h = src.file->header();
    if (h.data_length <= 0) {
        QMessageBox::warning(win, "CPA",
            noDataBytesText(*src.file) + "\n"
            "CPA requires plaintext/ciphertext data stored in each trace.");
        return;
    }

    const int n_total   = h.num_traces;
    const int n_samples = h.num_samples;

    // ---- Step 1: Configuration dialog ----
    // Non-modal, like the FFT's: "Draw on plot" has to reach the main plot
    // while the dialog stays open. Run captures everything and closes it.
    auto* cfg = new QDialog(win);
    cfg->setAttribute(Qt::WA_DeleteOnClose);
    cfg->setWindowTitle("CPA — Configuration");
    auto* vl_cfg = new QVBoxLayout(cfg);
    const std::shared_ptr<TrsFile> cfg_file = src.file;

    auto* grp_traces = new QGroupBox("Traces");
    auto* fl_traces  = new QFormLayout(grp_traces);
    auto* sp_first   = new QSpinBox; sp_first->setRange(0, std::max(0, n_total - 1)); sp_first->setValue(0);
    auto* sp_count   = new QSpinBox; sp_count->setRange(2, n_total); sp_count->setValue(n_total);
    fl_traces->addRow("First trace:", sp_first);
    fl_traces->addRow("Count:",       sp_count);
    addSelectAllTracesButton(fl_traces, sp_first, sp_count, n_total);

    auto* grp_samples = new QGroupBox("Samples");
    auto* fl_samples  = new QFormLayout(grp_samples);
    auto* sp_s_first  = new QSpinBox; sp_s_first->setRange(0, std::max(0, n_samples - 1)); sp_s_first->setValue(0);
    auto* sp_s_count  = new QSpinBox; sp_s_count->setRange(0, n_samples); sp_s_count->setValue(0);
    sp_s_count->setSpecialValueText("All");
    fl_samples->addRow("First sample:", sp_s_first);
    fl_samples->addRow("Count (0=all):", sp_s_count);

    // "Draw on plot": drag the sample range on the main plot (raw samples,
    // the same units as the spin boxes), as in the FFT dialog.
    auto* btn_draw = new QPushButton("Draw on plot →");
    btn_draw->setToolTip("Switch the main plot to crop-select mode and drag the region to "
                         "run CPA over — releasing the mouse sets First sample and Count.");
    fl_samples->addRow(btn_draw);
    // The plot of the file this dialog was opened for, not whichever is active later.
    const QPointer<PlotWidget> draw_plot = wsp->activePlot();
    QObject::connect(btn_draw, &QPushButton::clicked, cfg, [=]() {
        if (!draw_plot || !wsp->returnToFile(cfg_file, cfg)) return;   // draw on this dialog's file
        draw_plot->clearCropRanges();
        draw_plot->setCropAutoConfirm(true);
        draw_plot->setMode(InteractionMode::CropSelect);
        btn_draw->setText("Drawing… (drag on plot)");
        btn_draw->setEnabled(false);
    });
    auto* crop_guard = new QObject(cfg);
    QObject::connect(draw_plot, &PlotWidget::cropRangesChanged, crop_guard, [=]() {
        if (!draw_plot) return;
        const auto& ranges = draw_plot->cropRanges();
        if (ranges.empty()) return;
        auto [a, b] = ranges.back();
        sp_s_first->setValue(static_cast<int>(a));
        sp_s_count->setValue(static_cast<int>(std::max<int64_t>(1, b - a)));
        draw_plot->setCropAutoConfirm(false);
        draw_plot->setMode(InteractionMode::Pan);
        btn_draw->setText("Draw on plot →");
        btn_draw->setEnabled(true);
    });
    QObject::connect(cfg, &QDialog::finished, cfg, [=](int) {
        if (!draw_plot || btn_draw->isEnabled()) return;   // only a drawing this dialog started
        draw_plot->setCropAutoConfirm(false);
        if (draw_plot->mode() == InteractionMode::CropSelect)
            draw_plot->setMode(InteractionMode::Pan);
    });

    auto* grp_hyp = new QGroupBox("Hypotheses");
    auto* fl_hyp  = new QFormLayout(grp_hyp);
    auto* sp_m = new QSpinBox;
    sp_m->setRange(1, 65536);
    sp_m->setValue(256);
    sp_m->setToolTip("Number of model evaluations (0 to M-1). 256 for a full AES key byte.");
    fl_hyp->addRow("M:", sp_m);
    const std::vector<LabelModel> label_models = labelModels(h);
    auto* cmb_model = new QComboBox(grp_hyp);   // owned even when it gets no row below
    cmb_model->setObjectName("cpa_model");
    cmb_model->addItem("AES S-box, key byte (a template to edit)");
    for (const LabelModel& lm : label_models) cmb_model->addItem(lm.name);
    cmb_model->setToolTip("What the next step's editor starts from; it sets M to match. "
                          "You can change the code there, or load a saved model.");
    cmb_model->setVisible(!label_models.empty());
    if (!label_models.empty()) fl_hyp->addRow("Model:", cmb_model);
    QObject::connect(cmb_model, QOverload<int>::of(&QComboBox::currentIndexChanged), cfg, [=](int i) {
        if (i > 0) sp_m->setValue(label_models[static_cast<size_t>(i - 1)].M);
    });
    auto* mem = new DialogMemory("cpa");
    mem->bind(sp_m, "hypotheses");
    QObject::connect(cfg, &QObject::destroyed, cfg, [mem]() { delete mem; });

    // Alignment shifts option — populated by the last "Use Alignment for This Dataset"
    // run. Tiled alignment isn't supported here yet, so it counts as "no
    // alignment" (checkbox off and disabled, with its own tooltip).
    const bool has_alignment  = (src.alignment.n_samples > 0) && (src.alignment.tile_size <= 0);
    const bool tiled_alignment = (src.alignment.n_samples > 0) && (src.alignment.tile_size > 0);
    const int  n_align_discarded = static_cast<int>(std::count(
        src.alignment.shifts.begin(), src.alignment.shifts.end(), kAlignDiscardShift));
    const int32_t align_first = src.alignment.first_trace;
    const std::vector<int32_t> align_shifts = src.alignment.shifts;
    const int64_t align_s_first = src.alignment.first_sample, align_s_count = src.alignment.n_samples;
    auto* grp_align  = new QGroupBox("Alignment");
    auto* fl_align   = new QFormLayout(grp_align);
    auto* chk_shifts = new QCheckBox("Apply last alignment shifts");
    chk_shifts->setChecked(has_alignment);
    chk_shifts->setEnabled(has_alignment);
    chk_shifts->setToolTip(tiled_alignment
        ? "The last alignment run used tiling — CPA doesn't support tiled alignment yet."
        : has_alignment
              ? QString("Use shifts from the last alignment run (%1 traces from %2, samples %3–%4). "
                        "Ticking it fills in the aligned range; you can then narrow the traces and "
                        "samples to any part of it. Traces outside the alignment are left out.%5")
                    .arg(align_shifts.size()).arg(align_first)
                    .arg(align_s_first).arg(align_s_first + align_s_count - 1)
                    .arg(n_align_discarded > 0
                             ? QString(" %1 of those are marked discarded and will be skipped.").arg(n_align_discarded)
                             : QString())
              : "No alignment has been applied to the main view yet.");
    fl_align->addRow(chk_shifts);

    // Ticking fills in the aligned range as a starting point; the ranges
    // stay editable, since each trace's shift is looked up by its own index.
    auto applyAlignmentToSpinboxes = [=](bool on) {
        if (!on) return;
        sp_first ->setValue(align_first);
        sp_count ->setValue(static_cast<int>(align_shifts.size()));
        sp_s_first->setValue(static_cast<int>(align_s_first));
        sp_s_count->setValue(static_cast<int>(align_s_count));
    };
    QObject::connect(chk_shifts, &QCheckBox::toggled, cfg, applyAlignmentToSpinboxes);
    if (has_alignment) applyAlignmentToSpinboxes(true);  // apply immediately if pre-checked

    auto* cfg_bb = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    cfg_bb->button(QDialogButtonBox::Ok)->setText("Run CPA");
    QObject::connect(cfg_bb, &QDialogButtonBox::rejected, cfg, &QDialog::reject);
    // The leakage model is Python, evaluated through the embedded CPython
    // interpreter on this (the GUI) thread, which owns it: only that step
    // runs here, as M calls over the traces' data bytes. The correlation over
    // the samples then runs as a background job like every other analysis.
    auto* lbl_blocking = new QLabel(
        "<i>The leakage model runs first, briefly, in the foreground (Python); "
        "the correlation then runs in the background like other analyses.</i>");
    lbl_blocking->setWordWrap(true);
    lbl_blocking->setTextFormat(Qt::RichText);

    vl_cfg->addWidget(grp_traces);
    vl_cfg->addWidget(grp_samples);
    vl_cfg->addWidget(grp_hyp);
    vl_cfg->addWidget(grp_align);
    vl_cfg->addWidget(lbl_blocking);
    vl_cfg->addWidget(cfg_bb);
    mem->restore();

    QObject::connect(cfg_bb, &QDialogButtonBox::accepted, cfg, [=]() {
        // The dialog is non-modal: make sure it still belongs to the open tab.
        const TraceSource now = wsp->activeTraces();
        if (now.file != cfg_file) {
            QMessageBox::information(cfg, "CPA", "Switch back to the file this dialog was opened for "
                                                 "to run it.");
            return;
        }
        // The ranges and shifts below come from the alignment as it was when
        // the dialog opened: don't mix them with a newer one.
        if (chk_shifts->isChecked()
            && (now.alignment.first_trace != align_first || now.alignment.shifts != align_shifts)) {
            QMessageBox::information(cfg, "CPA", "The alignment of this file has changed since this "
                                                 "dialog was opened. Close it and open CPA again to use "
                                                 "the new alignment.");
            return;
        }
        mem->save();
        CpaRun run;
        run.file    = cfg_file;
        run.pipeline = now.pipeline;
        run.first   = static_cast<int32_t>(sp_first->value());
        run.count   = static_cast<int32_t>(std::min(sp_count->value(), n_total - sp_first->value()));
        run.s_first = sp_s_first->value();
        run.s_count = sp_s_count->value();
        if (cmb_model->currentIndex() > 0)
            run.model_code = label_models[static_cast<size_t>(cmb_model->currentIndex() - 1)].code;
        run.M       = static_cast<int32_t>(sp_m->value());
        // Shifts for exactly these traces, by absolute index; traces the
        // alignment doesn't cover are left out (as discarded ones are).
        if (chk_shifts->isChecked()) {
            run.shifts.resize(static_cast<size_t>(run.count));
            for (int32_t i = 0; i < run.count; i++) {
                const int64_t a = static_cast<int64_t>(run.first) + i - align_first;
                const bool in = a >= 0 && a < static_cast<int64_t>(align_shifts.size());
                run.shifts[static_cast<size_t>(i)] = in ? align_shifts[static_cast<size_t>(a)] : kAlignDiscardShift;
                if (!in) run.outside_alignment++;
            }
        }
        cfg->accept();
        runCpa(*wsp, run);
    });
    cfg->show();
}

const RegisterAnalysis reg([] {
    AnalysisInfo a;
    a.id        = "cpa";
    a.menu_text = "C&PA…";
    a.order     = 150;
    a.run       = runCpaDialog;
    return a;
}());

}  // namespace
