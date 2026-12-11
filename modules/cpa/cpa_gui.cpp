// Analyze › CPA: the configuration dialog, the run (the leakage model editor,
// the model's leakages, the correlation as a background job) and the result
// window. The computation is in the core (inc/cpa.h), the model in Python
// (inc/leakage_model.h).

#include "align.h"
#include "analysis_registry.h"
#include "cpa.h"
#include "cpa_model.h"
#include "figure_dialog.h"
#include "draw_on_plot.h"
#include "gui_common.h"
#include "heatmap_widget.h"
#include "heatmap_window.h"
#include "job_manager.h"
#include "leakage_model.h"
#include "leakage_model_dialog_gui.h"
#include "movable_dialog.h"
#include "npz.h"
#include "plot_widget.h"
#include "theme.h"

#include <QHeaderView>
#include <QLineEdit>
#include <QPointer>
#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QMessageBox>
#include <QProgressDialog>
#include <QPushButton>
#include <QSpinBox>
#include <QSplitter>
#include <QTableWidget>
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
    // The dialog's model (cpa_model.h): evaluated in C++ (native), or its
    // Python (model_code) opened in the editor first.
    bool native = false;
    cpa::ModelSpec spec;
    std::vector<cpa::Row> rows;
    std::shared_ptr<const std::vector<QString>> names;   // per row; null = h<i>
};

// col0: the raw sample of column 0. raw_positions: whether the columns are raw
// samples (the pipeline keeps positions), so the curve tab's axis is set from
// col0 and dt (seconds per raw sample).
// names: what each hypothesis (row) is, or null for plain numbers.
void showCpaResult(Workspace& ws, std::shared_ptr<CpaResult> result_ptr, int64_t col0,
                   bool raw_positions = false, double dt = 0.0,
                   std::shared_ptr<const std::vector<QString>> names = nullptr);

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
    const bool raw_positions = keepsSamplePositions(run.pipeline);
    const int64_t col0 = raw_positions ? run.s_first : 0;
    const double dt = fileSampleInterval(run.file->header());
    if (run.outside_alignment > 0)
        wsp->showStatus(QString("CPA: %1 traces outside the alignment are left out.")
                                     .arg(run.outside_alignment), 10000);

    // ---- Step 2: the model: the dialog's, in C++, or Python from the editor ----
    LeakageFn leakage_fn;
    std::unique_ptr<LeakageModelDialog> model_dlg_owner;
    std::unique_ptr<LeakageModel> owned_model;
    if (run.native) {
        auto spec = std::make_shared<cpa::ModelSpec>(run.spec);
        auto rows = std::make_shared<std::vector<cpa::Row>>(run.rows);
        leakage_fn = [spec, rows](const std::vector<uint8_t>& data, int data_len, int n_tr, int hypothesis,
                                  std::vector<float>& out, std::string&) {
            out.resize(static_cast<size_t>(n_tr));
            cpa::leakage(*spec, *rows, hypothesis, data.data(), data_len, n_tr, out.data());
            return true;
        };
    } else {
        {
            std::string py_err;
            if (!LeakageModel::isInitialized() && !LeakageModel::globalInit(py_err)) {
                QMessageBox::critical(win, "CPA",
                    "Failed to initialise Python:\n" + QString::fromStdString(py_err));
                return;
            }
        }

        // The editor: Test, then Run.
        model_dlg_owner = std::make_unique<LeakageModelDialog>(run.file.get(), first_trace,
                                                               std::min(5, num_traces), win);
        LeakageModelDialog& model_dlg = *model_dlg_owner;
        if (!run.model_code.isEmpty()) model_dlg.setCode(run.model_code);
        if (model_dlg.exec() != QDialog::Accepted) return;

        // Get the compiled model (re-compile if user didn't click Test first)
        LeakageModel* raw_model = model_dlg.compiledModel();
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

        LeakageModel* model_ptr = raw_model;
        leakage_fn = [model_ptr](
            const std::vector<uint8_t>& data, int data_len,
            int n_tr, int hypothesis,
            std::vector<float>& out, std::string& err) -> bool
        {
            return model_ptr->evaluate(data, data_len, n_tr, hypothesis, out, err);
        };
    }

    // ---- Step 4: the model's leakage for every guess and trace ----
    // On this thread: a Python model's interpreter lives here.
    const std::vector<int32_t> traces = keptTraces(run.shifts, 0, 0, run.count);
    if (traces.size() < 2) {
        QMessageBox::critical(win, "CPA failed", "Need at least 2 traces after excluding discarded ones.");
        return;
    }
    // The leakage matrix (M × traces floats) and the traces' data bytes are
    // allocated before the correlation's own memory check below.
    if (!confirmMemory(win, static_cast<int64_t>(traces.size())
                                * (static_cast<int64_t>(n_hypotheses) * 4 + run.file->header().data_length),
                       "The leakage model's output"))
        return;
    auto leakages = std::make_shared<std::vector<float>>();
    {
        ModalProgress prog(win, "Evaluating the leakage model…", 300);
        std::string err;
        const bool ok = evaluateCpaLeakages(run.file.get(), first_trace, traces, n_hypotheses,
                                            leakage_fn, *leakages, prog.fn(), err);
        if (!ok) {
            if (!err.empty()) QMessageBox::critical(win, "CPA failed", QString::fromStdString(err));
            return;
        }
    }

    // ---- Step 5: memory — every curve if it fits easily, else the strongest ----
    const int64_t raw_ns = rawWindowLength(run.file->header().num_samples, eff_first_sample, eff_n_samples);
    const int64_t ns_out = processedCountForRaw(run.pipeline, raw_ns);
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
    const QString title = QString("CPA — %1 rows × %2 traces").arg(n_hypotheses).arg(n_tr);
    const auto names = run.native ? run.names : nullptr;   // an edited Python model may mean other rows
    wsp->submitJob(title,
        [job, traces, leakages, max_curves, out](JobContext& ctx) {
            return correlateCpa(job.file.get(), job.first, traces, job.s_first, job.s_count, job.shifts,
                                job.pipeline, *leakages, job.M, max_curves, out->result,
                                ctx.progressFn(),
                                out->err);
        },
        [wsp, win, out, col0, raw_positions, dt, names](bool ok) {
            if (jobFailed(ok, win, "CPA failed", out->err)) return;
            showCpaResult(*wsp, std::make_shared<CpaResult>(std::move(out->result)), col0, raw_positions, dt,
                          names);
        });
}

// The CPA result window: every guess ranked by its peak |r|, and the curves
// kept — as a guess × sample heatmap when there are all of them, as curves
// when only the strongest are.
void showCpaResult(Workspace& ws, std::shared_ptr<CpaResult> result_ptr, int64_t col0,
                   bool raw_positions, double dt, std::shared_ptr<const std::vector<QString>> names) {
    Workspace* const wsp = &ws;      // by value into the lambdas
    QWidget* const win = ws.window();

    const int32_t NS = result_ptr->n_samples;
    const int32_t n_hypotheses = result_ptr->n_hypotheses;
    if (n_hypotheses <= 0 || NS <= 0) return;
    const bool all_curves = result_ptr->allCurves();
    if (names && static_cast<int32_t>(names->size()) != n_hypotheses) names = nullptr;
    // A row as the user knows it: its name, or h<number>.
    auto rowLabel = [names](int32_t h) {
        return names ? (*names)[static_cast<size_t>(h)] : QString("h%1").arg(h);
    };

    // Rank all hypotheses by peak absolute correlation
    struct HypPeak { int32_t hyp; float peak_r; int32_t peak_sample; };
    std::vector<HypPeak> ranked(static_cast<size_t>(n_hypotheses));
    for (int32_t k = 0; k < n_hypotheses; k++)
        ranked[static_cast<size_t>(k)] = {k, std::abs(result_ptr->peak_r[static_cast<size_t>(k)]),
                                          result_ptr->peak_sample[static_cast<size_t>(k)]};
    std::sort(ranked.begin(), ranked.end(),
              [](const HypPeak& a, const HypPeak& b){ return a.peak_r > b.peak_r; });

    // The result's own tab (Workspace::addResultView).
    auto* dlg = new QWidget;
    const QString view_title = QString("CPA  n=%1  M=%2  samples %3–%4  best=%5 (r=%6)")
        .arg(result_ptr->n_traces).arg(n_hypotheses).arg(col0).arg(col0 + NS - 1)
        .arg(rowLabel(ranked[0].hyp)).arg(ranked[0].peak_r, 0, 'f', 4);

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
        QObject::connect(hm, &HeatmapWidget::hoverInfo, dlg, [lbl_hover, col0, names, rowLabel](int row, int col, float val) {
            if (row >= 0 && col >= 0)
                lbl_hover->setText(QString("row=%1%2  sample=%3  corr=%4")
                    .arg(row).arg(names ? "  " + rowLabel(row) : QString())
                    .arg(col0 + col).arg(val, 0, 'g', 5));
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
            pw->addTrace(curve(j), c, rowLabel(result_ptr->curve_hyp[static_cast<size_t>(j)]));
        }
        pw->setAxisLabels("Sample", "Correlation r");
        pw->setXScale(1.0, static_cast<double>(col0));
        if (raw_positions) pw->setAxisMeta(dt, col0);   // the timeline places its strip from it
        pw->resetView();
        lbl_hover->setText(QString("The %1 strongest of %2 guesses (all %2 would need too much memory "
                                   "at %3 samples); the table ranks every guess.")
                               .arg(n_rows).arg(n_hypotheses).arg(NS));
        lbl_hover->setWordWrap(true);
        view = pw;
    }

    // Top candidates table
    const int show_n = std::min<int>(static_cast<int>(ranked.size()), 16);
    // A named row shows its name; a numbered one its number and, up to 256, the hex byte.
    const bool show_hex = !names && n_hypotheses <= 256;
    auto* tbl = new QTableWidget(show_n, show_hex ? 5 : 4, dlg);
    tbl->setEditTriggers(QAbstractItemView::NoEditTriggers);
    tbl->setSelectionBehavior(QAbstractItemView::SelectRows);
    tbl->horizontalHeader()->setStretchLastSection(false);
    tbl->verticalHeader()->hide();
    tbl->setHorizontalHeaderLabels(
        show_hex ? QStringList{"#", "Hyp", "Hex", "Peak |r|", "Sample"}
                 : QStringList{"#", names ? "Row" : "Hyp", "Peak |r|", "Sample"});
    for (int r = 0; r < show_n; r++) {
        const auto& p = ranked[static_cast<size_t>(r)];
        int col = 0;
        auto* rank_item = new QTableWidgetItem(QString::number(r + 1));
        rank_item->setTextAlignment(Qt::AlignCenter);
        tbl->setItem(r, col++, rank_item);
        auto* hyp_item = new QTableWidgetItem(names ? rowLabel(p.hyp) : QString::number(p.hyp));
        if (names) hyp_item->setToolTip(QString("row %1").arg(p.hyp));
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
    if (names) {
        int w = 24;
        for (int c = 0; c < tbl->columnCount(); c++) w += tbl->columnWidth(c);
        tbl->setFixedWidth(std::max(220, w));
    } else {
        tbl->setFixedWidth(show_hex ? 280 : 220);
    }
    tbl->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Expanding);

    // Buttons
    auto* btn_show_key = new QPushButton("Show corr traces...");
    auto* btn_exp_npy  = new QPushButton("Export .npy…");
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
        float lim = 0.0f;
        for (float v : result_ptr->corr) lim = std::max(lim, std::abs(v));
        const HeatmapColourControls colour = makeHeatmapColourControls(hm, lim);
        QDoubleSpinBox* sp_vmin = colour.vmin;
        QDoubleSpinBox* sp_vmax = colour.vmax;
        QComboBox* combo_scheme = colour.scheme;
        QCheckBox* chk_abs = colour.abs;
        ctrl->addWidget(new QLabel("Min:")); ctrl->addWidget(sp_vmin);
        ctrl->addWidget(new QLabel("Max:")); ctrl->addWidget(sp_vmax);
        ctrl->addWidget(combo_scheme);
        ctrl->addWidget(chk_abs);
    }
    ctrl->addWidget(btn_show_key);
    ctrl->addWidget(btn_exp_npy);

    // Show correlation traces for each hypothesis
    // ... as curves in a result tab of their own, for the plot tools.
    QObject::connect(btn_show_key, &QPushButton::clicked, dlg, [wsp, result_ptr, n_rows, curve, col0, raw_positions, dt, rowLabel]() {
        auto label = [&](int32_t j) { return rowLabel(result_ptr->curve_hyp[static_cast<size_t>(j)]); };
        PlotWidget* pw = wsp->addResultTab(*curve(0), "CPA — correlation per guess", themeTraceColor(0), label(0));
        for (int32_t j = 1; j < n_rows; j++) {
            QColor c = themeTraceColor(j);
            c.setAlpha(180);
            pw->addTrace(curve(j), c, label(j));
        }
        pw->setAxisLabels("Sample", "Correlation r");
        pw->setXScale(1.0, static_cast<double>(col0));
        if (raw_positions) pw->setAxisMeta(dt, col0);   // so the instruction strip and figures know where it sits
        pw->resetView();
    });

    // Export .npy
    QObject::connect(btn_exp_npy, &QPushButton::clicked, dlg, [wsp, win, result_ptr, n_rows, NS]() {
        saveNpyReport(win, wsp->pickSaveFile(win, "Export CPA result", recentDir("npy"), kNpyFilter),
                      {n_rows, NS}, result_ptr->corr.data());
    });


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
    vl_dlg->setContentsMargins(4, 4, 4, 4);
    vl_dlg->addWidget(splitter, 1);

    ws.addResultView(dlg, view_title);
}

// The configuration dialog.
void runCpaDialog(Workspace& ws) {
    Workspace* const wsp = &ws;      // by value into the lambdas
    QWidget* const win = ws.window();
    // The active tab as it is while the dialog is built.
    const TraceSource src = ws.activeTraces();
    if (!requireFile(src.file, win, "CPA")) return;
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
    const auto trace_rows = addTraceRangeFields(fl_traces, n_total, 2);
    QSpinBox* sp_first = trace_rows.first;
    QSpinBox* sp_count = trace_rows.count;

    auto* grp_samples = new QGroupBox("Samples");
    auto* fl_samples  = new QFormLayout(grp_samples);
    const auto sample_rows = addSampleRangeFields(fl_samples, n_samples);
    QSpinBox* sp_s_first = sample_rows.first;
    QSpinBox* sp_s_count = sample_rows.count;

    // "Draw on plot": drag the sample range on the main plot (raw samples,
    // the same units as the spin boxes).
    fl_samples->addRow(makeDrawOnPlotButton(*wsp, cfg, cfg_file,
        "Switch the main plot to crop-select mode and drag the region to "
        "run CPA over — releasing the mouse sets First sample and Count.",
        [=](int64_t a, int64_t b) {
            sp_s_first->setValue(static_cast<int>(a));
            sp_s_count->setValue(static_cast<int>(std::max<int64_t>(1, b - a)));
        }));

    // ---- What to correlate: data, the part of it, and a key guess or not ----
    auto* grp_hyp = new QGroupBox("Leakage");
    auto* fl_hyp  = new QFormLayout(grp_hyp);
    const int data_len = h.data_length;
    // 1. The data: the file's named labels, or bytes by offset and length.
    struct DataField { QString name; int offset, length; };
    std::vector<DataField> fields;
    for (const auto& [name, p] : h.param_map)
        if (name != "LEGACY_DATA" && p.length > 0 && p.offset + p.length <= data_len)
            fields.push_back({QString::fromStdString(name), p.offset, p.length});
    std::stable_sort(fields.begin(), fields.end(),
                     [](const DataField& x, const DataField& y) { return x.offset < y.offset; });
    auto* cmb_data = new QComboBox;
    cmb_data->setObjectName("cpa_data");
    cmb_data->addItem("Data bytes");
    for (const DataField& f : fields)
        cmb_data->addItem(QString("%1  (bytes %2–%3)").arg(f.name).arg(f.offset).arg(f.offset + f.length - 1));
    cmb_data->setToolTip("The per-trace data to use: a named label, or any bytes of the data by "
                         "offset and length.");
    auto* sp_off = new QSpinBox;
    sp_off->setObjectName("cpa_offset");
    sp_off->setRange(0, std::max(0, data_len - 1));
    auto* sp_len = new QSpinBox;
    sp_len->setObjectName("cpa_length");
    sp_len->setRange(1, std::max(1, data_len));
    sp_len->setValue(std::min(16, data_len));
    auto* row_data = new QHBoxLayout;
    row_data->addWidget(cmb_data, 1);
    row_data->addWidget(new QLabel("offset"));
    row_data->addWidget(sp_off);
    row_data->addWidget(new QLabel("length"));
    row_data->addWidget(sp_len);
    fl_hyp->addRow("Data:", row_data);

    // 2. The part of it: bytes from–to, and what of each.
    auto* sp_b0 = new QSpinBox;
    sp_b0->setObjectName("cpa_byte_from");
    auto* sp_b1 = new QSpinBox;
    sp_b1->setObjectName("cpa_byte_to");
    for (QSpinBox* sb : {sp_b0, sp_b1}) sb->setToolTip("Bytes of the data above, from 0.");
    auto* cmb_unit = new QComboBox;
    cmb_unit->setObjectName("cpa_unit");
    cmb_unit->addItems({"value of each byte", "Hamming weight of each byte", "each bit",
                        "Hamming weight of all of them"});
    cmb_unit->setToolTip("value: one row per byte, its value. Hamming weight: one row per byte. "
                         "each bit: one row per bit (the bits box picks which). Hamming weight of all "
                         "of them: one row, the weight of the chosen bits of every byte together.");
    auto* le_bits = new QLineEdit;
    le_bits->setObjectName("cpa_bits");
    le_bits->setPlaceholderText("all");
    le_bits->setMaximumWidth(60);
    le_bits->setToolTip("Which bits of each byte, 0 = least significant: 5, or 0:4 for bits 0 to 3 "
                        "(empty: all 8).");
    auto* row_use = new QHBoxLayout;
    row_use->addWidget(new QLabel("bytes"));
    row_use->addWidget(sp_b0);
    row_use->addWidget(new QLabel("to"));
    row_use->addWidget(sp_b1);
    row_use->addWidget(cmb_unit, 1);
    row_use->addWidget(new QLabel("bits"));
    row_use->addWidget(le_bits);
    fl_hyp->addRow("Use:", row_use);

    // 3. Correlate the data as it is, or guess a key byte.
    auto* cmb_guess = new QComboBox;
    cmb_guess->setObjectName("cpa_guess");
    cmb_guess->addItems({"none: correlate the data itself", "data ⊕ k (256 guesses per byte)",
                         "AES S-box(data ⊕ k) (256 guesses per byte)"});
    cmb_guess->setToolTip("none: one row per byte or bit, where the data itself leaks.\n"
                          "A key guess: 256 rows per byte (or bit), one per key k; the value, weight "
                          "or bit is then taken of data ⊕ k or of S-box(data ⊕ k). The right key "
                          "correlates best.");
    fl_hyp->addRow("Key guess:", cmb_guess);
    auto* chk_python = new QCheckBox("Edit as Python first");
    chk_python->setObjectName("cpa_python");
    chk_python->setToolTip("Open the model editor with this model as Python code, to change it "
                           "(or load a saved one) before running. Unticked, the model runs as it is, "
                           "without Python.");
    auto* lbl_rows = new QLabel;
    lbl_rows->setWordWrap(true);
    lbl_rows->setTextFormat(Qt::RichText);
    fl_hyp->addRow("", chk_python);
    fl_hyp->addRow("Rows:", lbl_rows);

    auto* mem = new DialogMemory("cpa");
    mem->bind(cmb_unit, "unit");
    mem->bind(le_bits, "bits");
    mem->bind(cmb_guess, "guess");
    mem->bind(chk_python, "python");
    QObject::connect(cfg, &QObject::destroyed, cfg, [mem]() { delete mem; });

    // The spec the widgets describe; false with err when they don't make one.
    auto specNow = [=](cpa::ModelSpec& spec, std::vector<cpa::Row>& rows, std::string& err) {
        const int di = cmb_data->currentIndex();
        spec.offset = sp_off->value();
        spec.length = sp_len->value();
        spec.is_label = di > 0;
        spec.name = di > 0 ? fields[static_cast<size_t>(di - 1)].name.toStdString() : std::string("data");
        spec.byte_lo = sp_b0->value();
        spec.byte_hi = std::max(sp_b0->value(), sp_b1->value()) + 1;
        spec.unit = static_cast<cpa::ModelSpec::Unit>(cmb_unit->currentIndex());
        spec.guess = static_cast<cpa::ModelSpec::Guess>(cmb_guess->currentIndex());
        if (!cpa::parseBits(le_bits->text().toStdString(), spec.bit_lo, spec.bit_hi, err)) return false;
        if (!cpa::buildRows(spec, data_len, rows, err)) return false;
        if (rows.size() > 65536) {
            err = std::to_string(rows.size()) + " rows: at most 65536. Fewer bytes or bits.";
            return false;
        }
        return true;
    };
    // Run, once the button box exists: enabled while the spec is good.
    auto run_btn = std::make_shared<QPointer<QPushButton>>();
    auto refresh = [=]() {
        const bool label = cmb_data->currentIndex() > 0;
        sp_off->setEnabled(!label);
        sp_len->setEnabled(!label);
        sp_len->setMaximum(std::max(1, data_len - sp_off->value()));
        sp_b0->setMaximum(sp_len->value() - 1);
        sp_b1->setMaximum(sp_len->value() - 1);
        const int unit = cmb_unit->currentIndex();
        le_bits->setEnabled(unit == 2 || unit == 3);
        cpa::ModelSpec spec;
        std::vector<cpa::Row> rows;
        std::string err;
        const bool good = specNow(spec, rows, err);
        if (*run_btn) (*run_btn)->setEnabled(good);
        if (!good) {
            lbl_rows->setText("<span style='color:#d32f2f'>" + QString::fromStdString(err).toHtmlEscaped() + "</span>");
            return;
        }
        QString t = QString("<b>%1</b>: ").arg(rows.size());
        const size_t step = spec.guess == cpa::ModelSpec::Guess::None ? 1 : 256;
        QStringList shown;
        for (size_t i = 0; i < rows.size() && shown.size() < 4; i += step)
            shown << QString::fromStdString(cpa::rowName(spec, rows[i])).toHtmlEscaped();
        const size_t vars = (rows.size() + step - 1) / step;
        if (vars > 4) shown << "…";
        t += shown.join(", ");
        if (step > 1) t += QString(" — each × 256 key guesses");
        lbl_rows->setText(t);
    };
    QObject::connect(cmb_data, QOverload<int>::of(&QComboBox::currentIndexChanged), cfg, [=](int i) {
        if (i > 0) {
            const DataField& f = fields[static_cast<size_t>(i - 1)];
            sp_off->setValue(f.offset);
            sp_len->setMaximum(std::max(1, data_len - f.offset));
            sp_len->setValue(f.length);
            sp_b0->setValue(0);
            sp_b1->setValue(0);
        }
        refresh();
    });
    for (QSpinBox* sb : {sp_off, sp_len, sp_b0, sp_b1})
        QObject::connect(sb, QOverload<int>::of(&QSpinBox::valueChanged), cfg, [=]() { refresh(); });
    for (QComboBox* cb : {cmb_unit, cmb_guess})
        QObject::connect(cb, QOverload<int>::of(&QComboBox::currentIndexChanged), cfg, [=]() { refresh(); });
    QObject::connect(le_bits, &QLineEdit::textChanged, cfg, [=]() { refresh(); });

    // Alignment shifts option — populated by the last "Use Alignment for This
    // Dataset" run. Tiled alignment isn't supported here yet.
    const int32_t align_first = src.alignment.first_trace;
    const std::vector<int32_t> align_shifts = src.alignment.shifts;
    AlignmentGroupOptions al_opt;
    al_opt.allow_tiled = false;
    al_opt.s_first = sp_s_first;
    al_opt.s_count = sp_s_count;
    const AlignmentGroup al_group = addAlignmentGroup(nullptr, src.alignment, h.num_samples,
                                                      sp_first, sp_count, al_opt);
    QCheckBox* chk_shifts = al_group.apply;
    QGroupBox* grp_align = al_group.box;

    auto* cfg_bb = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    cfg_bb->button(QDialogButtonBox::Ok)->setText("Run CPA");
    *run_btn = cfg_bb->button(QDialogButtonBox::Ok);
    QObject::connect(cfg_bb, &QDialogButtonBox::rejected, cfg, &QDialog::reject);
    // The leakage model is Python, evaluated through the embedded CPython
    // interpreter on this (the GUI) thread, which owns it: only that step
    // runs here, as M calls over the traces' data bytes. The correlation over
    // the samples then runs as a background job like every other analysis.
    auto* lbl_blocking = new QLabel(
        "<i>The model runs first, briefly, in the foreground (with Edit as Python, the editor "
        "comes first); the correlation then runs in the background like other analyses.</i>");
    lbl_blocking->setWordWrap(true);
    lbl_blocking->setTextFormat(Qt::RichText);

    vl_cfg->addWidget(grp_traces);
    vl_cfg->addWidget(grp_samples);
    vl_cfg->addWidget(grp_hyp);
    vl_cfg->addWidget(grp_align);
    vl_cfg->addWidget(lbl_blocking);
    vl_cfg->addWidget(cfg_bb);
    mem->restore();
    // The data last used: the same label by name, or the same bytes when they fit.
    {
        QSettings st = appSettings();
        const QString label = st.value("dialogs/cpa/data_label").toString();
        int li = 0;
        for (size_t i = 0; i < fields.size(); i++)
            if (fields[i].name == label) li = static_cast<int>(i) + 1;
        if (li > 0) {
            cmb_data->setCurrentIndex(li);
        } else if (label.isEmpty() && st.contains("dialogs/cpa/data_offset")) {
            sp_off->setValue(st.value("dialogs/cpa/data_offset").toInt());
            sp_len->setMaximum(std::max(1, data_len - sp_off->value()));
            sp_len->setValue(st.value("dialogs/cpa/data_length").toInt());
        } else if (!fields.empty()) {
            cmb_data->setCurrentIndex(1);
        }
        refresh();
        sp_b0->setValue(st.value("dialogs/cpa/byte_from", 0).toInt());
        sp_b1->setValue(st.value("dialogs/cpa/byte_to", 0).toInt());
        refresh();
    }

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
        cpa::ModelSpec spec;
        std::vector<cpa::Row> rows;
        std::string spec_err;
        if (!specNow(spec, rows, spec_err)) {
            QMessageBox::information(cfg, "CPA", QString::fromStdString(spec_err));
            return;
        }
        mem->save();
        {
            QSettings st = appSettings();
            st.setValue("dialogs/cpa/data_label", spec.is_label ? QString::fromStdString(spec.name) : QString());
            st.setValue("dialogs/cpa/data_offset", sp_off->value());
            st.setValue("dialogs/cpa/data_length", sp_len->value());
            st.setValue("dialogs/cpa/byte_from", sp_b0->value());
            st.setValue("dialogs/cpa/byte_to", sp_b1->value());
        }
        CpaRun run;
        run.file    = cfg_file;
        run.pipeline = clonePipeline(now.pipeline);
        run.first   = static_cast<int32_t>(sp_first->value());
        run.count   = static_cast<int32_t>(std::min(sp_count->value(), n_total - sp_first->value()));
        run.s_first = sp_s_first->value();
        run.s_count = sp_s_count->value();
        run.M       = static_cast<int32_t>(rows.size());
        run.native  = !chk_python->isChecked();
        if (!run.native) run.model_code = QString::fromStdString(cpa::toPython(spec, rows));
        auto names = std::make_shared<std::vector<QString>>();
        names->reserve(rows.size());
        for (const cpa::Row& r : rows) names->push_back(QString::fromStdString(cpa::rowName(spec, r)));
        run.names = std::move(names);
        run.spec  = spec;
        run.rows  = std::move(rows);
        // Shifts for exactly these traces, by absolute index; traces the
        // alignment doesn't cover are left out (as discarded ones are).
        if (chk_shifts->isChecked())
            run.shifts = shiftsForRange(align_shifts, align_first, run.first, run.count, &run.outside_alignment);
        cfg->accept();
        runCpa(*wsp, run);
    });
    cfg->show();
}

const RegisterAnalysis reg([] {
    AnalysisInfo a;
    a.id        = "cpa";
    a.menu_text = "C&PA…";
    a.tooltip   = "Correlation Power Analysis: correlates bytes or bits of the data, directly or through a key guess, with every sample.";
    a.order     = 150;
    a.run       = runCpaDialog;
    return a;
}());

}  // namespace
