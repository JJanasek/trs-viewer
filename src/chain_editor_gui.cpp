// The Chain Editor (Process › Chain Editor…) and the runner of its steps:
// build, save/load and run a saved sequence of steps against the active
// tab. The step model is in inc/chain.h, the modules' steps in
// chain_step_registry.h.

#include "mainwindow.h"

#include "align_gui.h"
#include "alignment_state.h"
#include "chain.h"
#include "chain_step_registry.h"
#include "file_format.h"
#include "gui_common.h"
#include "pattern_align.h"
#include "shifts_io.h"
#include "transform_registry.h"
#include "ttest_gui.h"

#include <QAction>
#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QInputDialog>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMenu>
#include <QMessageBox>
#include <QPointer>
#include <QProgressDialog>
#include <QPushButton>
#include <QSpinBox>
#include <QVBoxLayout>

#include <algorithm>

bool MainWindow::runAlignPatternsChainStep(const ChainStep& step, QWidget* msg_parent, QString& err) {
    if (step.pattern_defs.empty()) { err = "The step has no patterns."; return false; }
    const TrsHeader& h = activeDs().file->header();
    const int32_t first = std::clamp(step.first_trace, 0, std::max(0, h.num_traces - 1));
    const int32_t count = step.trace_count > 0 ? std::min(step.trace_count, h.num_traces - first)
                                               : h.num_traces - first;
    // Synchronous, like every chain step: later steps use the shifts.
    QProgressDialog prog("Aligning patterns…", "Cancel", 0, 1000, msg_parent);
    prog.setWindowModality(Qt::WindowModal);
    prog.setMinimumDuration(400);
    std::vector<Pattern> pats(step.pattern_defs.size());
    const int n = static_cast<int>(pats.size());
    for (int k = 0; k < n; k++) {
        pats[static_cast<size_t>(k)].def = step.pattern_defs[static_cast<size_t>(k)];
        prog.setLabelText(QString("Aligning pattern %1 of %2 (%3)…").arg(k + 1).arg(n)
                              .arg(QString::fromStdString(pats[static_cast<size_t>(k)].def.name)));
        std::string e;
        auto p = [&](int done, int total) {
            prog.setValue((k * 1000 + (total > 0 ? 1000 * done / total : 0)) / n);
            QApplication::processEvents();
            return !prog.wasCanceled();
        };
        if (!alignPattern(activeDs().file.get(), activeDs().pipeline, first, count,
                          pats[static_cast<size_t>(k)].def, pats[static_cast<size_t>(k)].res, p, e)) {
            err = e == "Cancelled." ? QString("Cancelled.")
                : QString("Pattern \"%1\": %2").arg(QString::fromStdString(pats[static_cast<size_t>(k)].def.name),
                                                     QString::fromStdString(e));
            return false;
        }
    }
    prog.setValue(1000);
    saveSnapshot();
    Dataset& ds = activeDs();
    ds.patterns = std::move(pats);
    ds.pattern_pipeline.clear();
    for (const auto& t : ds.pipeline) ds.pattern_pipeline.push_back(t->clone());
    if (step.pattern_strip && !ds.pipeline.empty()) {
        ds.pipeline.clear();
        rebuildTransformList();
        ds.plot_widget->setTransforms(ds.pipeline);
        onApplyTraces();
    }
    refreshPatternBands(ds);
    updateStateIndicators();
    return true;
}


// ---------------------------------------------------------------------------
// Chain: executes one saved step against the active dataset. Returns false
// (with err set) on failure — the Chain Editor's Run loop stops there.
// msg_parent is used for any warning/save-path dialogs a step needs to pop
// (memory warnings, "no path set" export prompts).
// ---------------------------------------------------------------------------
bool MainWindow::runChainStep(const ChainStep& step, QWidget* msg_parent, QString& err) {
    if (!hasTraceDs()) {
        err = "No file loaded.";
        return false;
    }

    switch (step.kind) {
    case ChainStep::Kind::AddTransform: {
        auto tx = buildTransformFromStep(step);
        if (!tx) { err = "Unknown transform type in step."; return false; }
        // Same tail as onAddTransform(), minus the interactive editor.
        saveSnapshot();
        activeDs().pipeline.push_back(tx);
        pipelineChanged(/*prepare=*/false);
        return true;
    }

    case ChainStep::Kind::ClearPipeline: {
        saveSnapshot();
        activeDs().pipeline.clear();
        pipelineChanged(/*prepare=*/false);
        return true;
    }

    case ChainStep::Kind::Align: {
        // Copies: the progress loop below runs the event loop, where the tab
        // can be closed or its pipeline edited.
        const auto pipeline_now = clonePipeline(activeDs().pipeline);
        const std::shared_ptr<TrsFile> file_now = activeDs().file;
        ModalProgress prog(msg_parent, step.align_method == 0 ? "Finding peaks…" : "Cross-correlating…", 300);
        AlignResult result;
        std::string aerr;
        if (!runAlignStep(file_now.get(), pipeline_now, step, result, prog.fn(), aerr)) {
            err = QString::fromStdString(aerr);
            return false;
        }
        const int32_t first_tr = step.first_trace;
        // The progress loop ran the event loop: a finished job may have made
        // another tab active. Commit to the file the shifts were computed on.
        if (!returnToFile(file_now, msg_parent)) {
            err = "The file was closed during alignment.";
            return false;
        }
        return computeAndStoreAlignment(result.shifts, first_tr, step.output_mode,
                                         step.align_tile_size, step.align_preview_tile, msg_parent, err);
    }

    case ChainStep::Kind::Reload: {
        // "Apply the stored shift to the raw traces": drive the reload from
        // the alignment's own range rather than whatever the sidebar's
        // First trace/Count spinboxes currently hold (unrelated global
        // widgets that may be stale from something else entirely) — see the
        // comment on MainWindow::runChainStep in mainwindow.h.
        if (activeDs().align_n_samples > 0) {
            spin_first_->setValue(activeDs().align_first_trace);
            // align_shifts.size() is the flattened num_traces*n_tiles size
            // when tiled — divide back down to the real per-trace count.
            const int32_t n_tiles = activeDs().align_tile_size > 0
                ? static_cast<int32_t>(activeDs().file->header().num_samples / activeDs().align_tile_size) : 1;
            spin_count_->setValue(static_cast<int>(activeDs().align_shifts.size()) / std::max(1, n_tiles));
        }
        onApplyTraces();
        return true;
    }

    case ChainStep::Kind::Export: {
        QString path = step.path;
        if (path.isEmpty()) {
            QString title, filter;
            switch (step.export_format) {
            case 0: title = "Export processed TRS";   filter = "TRS files (*.trs)";        break;
            case 1: title = "Export traces as NPY";    filter = "NumPy files (*.npy)";      break;
            default: title = "Export traces as NPZ";   filter = "NumPy archives (*.npz)";   break;
            }
            path = pickSaveFile(msg_parent, title, recentDir("chain"), filter);
            if (path.isEmpty()) { err = "Export cancelled."; return false; }
            updateRecentDir("chain", path);
        }

        std::vector<int32_t> shifts;
        int64_t base_sample = 0, window_len = 0, read_lo = 0, read_hi = 0;
        if (step.use_last_alignment) {
            // tile_idx < 0 means "unset" (JSON backward compat, or an
            // untiled step) — default to tile 0, which resolveAlignmentTile
            // ignores entirely when the dataset's alignment isn't tiled.
            // Untiled, the stored window is the Align step's (possibly cropped)
            // preview: export the whole trace, as the Export dialog does; crop
            // below narrows it when asked.
            const int64_t n_total = activeDs().file->header().num_samples;
            ResolvedAlignment resolved = activeDs().align_tile_size > 0
                ? resolveAlignmentTile(activeDs(), std::max<int32_t>(0, step.tile_idx))
                : sliceAlignmentTile(activeDs().align_shifts, 0, n_total, 0, 0, n_total);
            shifts      = resolved.shifts;
            base_sample = resolved.first_sample;
            window_len  = resolved.n_samples;
            // Cropping only applies untiled — see ChainStep::export_crop.
            if (step.export_crop && activeDs().align_tile_size == 0 && !shifts.empty()) {
                const int64_t total = activeDs().file->header().num_samples;
                std::string e;
                if (!cropRangeForShifts(shifts, activeDs().align_first_trace,
                                         step.exp_first, step.exp_count, total,
                                         base_sample, window_len, e)) {
                    err = QString::fromStdString(e);
                    return false;
                }
                read_lo = 0;
                read_hi = total;
            }
        }
        // Shifts are looked up by absolute trace index against
        // align_first_trace, so exp_first need not be the alignment's own
        // first trace.
        TraceExportRange range;
        range.first_trace        = step.exp_first;
        range.count              = step.exp_count;
        range.shifts             = shifts;
        range.shifts_first_trace = activeDs().align_first_trace;
        range.first_sample       = base_sample;
        range.num_samples        = window_len;
        range.read_lo            = read_lo;
        range.read_hi            = read_hi;
        // The progress dialog runs the event loop: the file and pipeline as they are now.
        const std::shared_ptr<TrsFile> exp_file = activeDs().file;
        const auto exp_pipeline = clonePipeline(activeDs().pipeline);
        const char* ids[] = {"trs", "npy", "npz"};
        const FileFormatInfo& fmt = *FileFormatRegistry::instance().find(ids[std::clamp(step.export_format, 0, 2)]);
        if (fmt.id == "npz") {
            // An archive is built in memory: the traces, and its bytes.
            const int64_t ns = window_len > 0 ? window_len : exp_file->header().num_samples - base_sample;
            const int64_t bytes = 2 * static_cast<int64_t>(step.exp_count)
                                * processedCountForRaw(exp_pipeline, ns) * static_cast<int64_t>(sizeof(float));
            if (!confirmMemory(msg_parent, bytes, "The export")) { err = "Export cancelled."; return false; }
        }
        int32_t n_written = 0;
        QString note;   // a clamped-values note isn't a failure
        ModalProgress prog(msg_parent, "Chain: exporting traces…");
        return exportTracesWith(fmt, path, exp_file.get(), range, exp_pipeline, prog.fn(), err,
                                &n_written, &note);
    }

    case ChainStep::Kind::ExportShifts: {
        if (activeDs().align_shifts.empty()) {
            err = "No alignment shifts to export — run an Align step first.";
            return false;
        }
        if (activeDs().align_tile_size > 0) {
            err = "Export/Load Shifts doesn't support tiled alignment yet.";
            return false;
        }
        QString path = step.path;
        if (path.isEmpty()) {
            path = pickSaveFile(msg_parent, "Export alignment shifts",
                                                 recentDir("chain"), "CSV files (*.csv)");
            if (path.isEmpty()) { err = "Export cancelled."; return false; }
            updateRecentDir("chain", path);
        }
        return saveShiftsCsv(path, activeDs().align_first_trace, activeDs().align_shifts, err);
    }

    case ChainStep::Kind::LoadShifts: {
        QString path = step.path;
        if (path.isEmpty()) {
            path = pickOpenFile(msg_parent, "Load alignment shifts",
                recentDir("chain"), "Shift tables (*.csv *.txt);;All files (*)");
            if (path.isEmpty()) { err = "Load cancelled."; return false; }
            updateRecentDir("chain", path);
        }
        int32_t first_tr = 0;
        std::vector<int32_t> shifts;
        if (!loadShiftsCsv(path, first_tr, shifts, err)) return false;

        saveSnapshot();
        activeDs().align_first_trace  = first_tr;
        activeDs().align_first_sample = 0;
        activeDs().align_n_samples    = activeDs().file->header().num_samples;
        activeDs().align_shifts       = std::move(shifts);
        // A loaded CSV is always a flat, untiled shift table — reset in case
        // a prior tiled alignment's leftover align_tile_size would otherwise
        // make resolveAlignmentTile() misinterpret it via tiled indexing.
        activeDs().align_tile_size    = 0;
        updateUndoButton();
        return true;
    }

    case ChainStep::Kind::RunTTest:
        return runTTestChainStep(*this, step, msg_parent, err);

    case ChainStep::Kind::AlignPatterns:
        return runAlignPatternsChainStep(step, msg_parent, err);

    case ChainStep::Kind::Module: {
        const ChainStepInfo* info = ChainStepRegistry::instance().find(step.module_kind);
        if (!info) {
            err = QString("This build has no step \"%1\" (a module that is not built in).").arg(step.module_kind);
            return false;
        }
        // A step may leave one of its result tabs active: back to the traces
        // for the steps after it.
        const std::shared_ptr<TrsFile> file = activeDs().file;
        const bool ok = info->run(*this, step.module_params, msg_parent, err);
        if (ok) activateTraceTab(file);
        return ok;
    }
    }
    err = "Unknown step kind.";
    return false;
}

// ---------------------------------------------------------------------------
// Chain Editor — build, save/load, and run a saved sequence of the above
// steps against the active dataset. See inc/chain.h for the step model.
// ---------------------------------------------------------------------------
void MainWindow::onChainEditor() {
    if (!hasTraceDs()) {
        QMessageBox::information(this, "Chain Editor", "No file loaded.");
        return;
    }

    auto* dlg = new QDialog(this);
    dlg->setWindowTitle("Chain Editor");
    dlg->setAttribute(Qt::WA_DeleteOnClose);
    auto* vl = new QVBoxLayout(dlg);

    auto* lbl_workflow = new QLabel(
        "Run executes these steps on the active dataset. Save Workflow writes the step settings as JSON.");
    lbl_workflow->setWordWrap(true);
    vl->addWidget(lbl_workflow);

    auto* list = new QListWidget;
    vl->addWidget(list, 1);

    auto steps = std::make_shared<std::vector<ChainStep>>();
    // Also handed to the Align and t-test dialogs, whose "Add to Chain" can
    // fire after this editor has been closed: the list may be gone by then.
    const QPointer<QListWidget> list_guard = list;
    auto refreshList = [=]() {
        if (!list_guard) return;
        list_guard->clear();
        for (const auto& s : *steps) list_guard->addItem(chainStepLabel(s));
    };

    // ── Add Transform sub-dialog: reuses combo_transform_'s item list and
    // createTransformById() itself (fully interactive, unchanged) — the
    // parameters it reports are stored in the step, so running it later needs
    // no dialogs. ─────────────────────────────────────────────────────────
    auto addTransformStep = [=]() {
        bool ok = false;
        // Two transforms may share a name: those get their ID appended, so
        // every entry maps back to exactly one row.
        QStringList items;
        for (int i = 0; i < combo_transform_->count(); i++) {
            const QString text = combo_transform_->itemText(i);
            const bool shared = combo_transform_->findText(text) != i
                || [&]() { for (int j = i + 1; j < combo_transform_->count(); j++)
                               if (combo_transform_->itemText(j) == text) return true;
                           return false; }();
            items << (shared ? text + " (" + combo_transform_->itemData(i).toString() + ")" : text);
        }
        QString choice = QInputDialog::getItem(dlg, "Add Step — Add Transform",
            "Transform type:", items, 0, false, &ok);
        if (!ok) return;
        const int idx = static_cast<int>(items.indexOf(choice));
        if (idx < 0) return;
        const QString id = combo_transform_->itemData(idx).toString();
        QJsonObject params;
        auto tx = createTransformById(id, &params);   // interactive per-type parameter dialog
        if (!tx) return;                              // user cancelled the parameter dialog
        steps->push_back(makeTransformStep(id, params));
        refreshList();
    };

    // ── Align: opens the real, interactive Align Traces dialog (drag-on-plot region,
    // Run, results table) instead of a blind parameter form — remembering
    // good region/threshold numbers without seeing them applied is hard, so
    // adding an Align step means actually running alignment against the
    // current view first (via that dialog's "Apply to Main View + Add to
    // Chain" button) and capturing the exact parameters that just worked.
    auto addAlignStep = [=]() {
        showAlignDialog(*this, [=](const ChainStep& s) {
            steps->push_back(s);
            refreshList();
        });
    };

    // ── Export sub-dialog ──────────────────────────────────────────────────
    auto addExportStep = [=]() {
        // The Chain Editor stays open while the user switches tabs.
        if (!hasTraceDs() || !activeDs().file) {
            QMessageBox::information(dlg, "Add Step — Export",
                "Select a trace tab first: the export options come from its file.");
            return;
        }
        const TrsHeader& h = activeDs().file->header();

        QDialog d(dlg);
        d.setWindowTitle("Add Step — Export");
        auto* fl = new QFormLayout(&d);

        auto* combo_fmt = new QComboBox;
        combo_fmt->addItems({"TRS", "NPY", "NPZ"});
        fl->addRow("Format:", combo_fmt);

        const bool ds_tiled_now = activeDs().align_tile_size > 0;
        const int32_t n_tiles_now = ds_tiled_now
            ? static_cast<int32_t>(h.num_samples / activeDs().align_tile_size) : 1;
        const int32_t align_trace_count_now = ds_tiled_now
            ? static_cast<int32_t>(activeDs().align_shifts.size()) / std::max(1, n_tiles_now)
            : static_cast<int32_t>(activeDs().align_shifts.size());

        auto* sp_first = new QSpinBox; sp_first->setRange(0, std::max(0, h.num_traces - 1));
        auto* sp_count = new QSpinBox; sp_count->setRange(1, h.num_traces);
        if (activeDs().align_n_samples > 0) {
            sp_first->setValue(activeDs().align_first_trace);
            sp_count->setValue(align_trace_count_now);
        } else {
            sp_first->setValue(0);
            sp_count->setValue(h.num_traces);
        }
        fl->addRow("First trace:", sp_first);
        fl->addRow("Count:",       sp_count);
        addSelectAllTracesButton(fl, sp_first, sp_count, h.num_traces);

        // A plain checkbox rather than addAlignmentGroup(): at authoring
        // time there may be no alignment yet (e.g. an earlier step in this
        // very chain computes it), so this can't reflect or sync against
        // *current* alignment state the way the interactive export dialogs'
        // checkbox does — it just controls what happens when this step runs.
        auto* lbl_processing = new QLabel("Export uses the pipeline active when this step runs.");
        lbl_processing->setWordWrap(true);
        fl->addRow(lbl_processing);
        auto* chk_align = new QCheckBox("Apply alignment shifts (if any) when this step runs");
        chk_align->setChecked(true);
        chk_align->setToolTip("If the dataset has a stored alignment when this step "
                              "executes (e.g. from an earlier Align step in this chain), "
                              "discarded traces are skipped and the rest are read with "
                              "their shift applied. No effect if there is none.");
        fl->addRow(chk_align);

        // Which tile to export if the alignment turns out to be tiled when
        // this step actually runs — harmless/ignored if it isn't. Seeded
        // from the dataset's *current* tiling (if any) purely as a
        // reasonable authoring-time default.
        auto* sp_export_tile = new QSpinBox;
        sp_export_tile->setRange(0, std::max(0, n_tiles_now - 1));
        sp_export_tile->setValue(ds_tiled_now
            ? std::clamp(activeDs().align_baked_tile, 0, std::max(0, n_tiles_now - 1)) : 0);
        sp_export_tile->setToolTip("Which tile's shifts+window to use when this step runs, "
                                   "if the dataset's alignment is tiled at that time. "
                                   "Ignored otherwise.");
        fl->addRow("Tile (if alignment is tiled):", sp_export_tile);

        auto* chk_export_crop = new QCheckBox("Crop to common range (no zero-padded edges)");
        chk_export_crop->setToolTip(
            "When this step runs with an alignment applied, narrow the exported "
            "sample window to the range every exported trace can fill with real "
            "data at its own shift, instead of padding edges with zeros. Ignored "
            "if the alignment turns out to be tiled.");
        fl->addRow(chk_export_crop);

        auto* le_path = new QLineEdit;
        le_path->setPlaceholderText("(leave blank to prompt for a path each run)");
        auto* btn_browse = new QPushButton("Browse…");
        auto* path_row = new QWidget;
        auto* path_hl  = new QHBoxLayout(path_row);
        path_hl->setContentsMargins(0, 0, 0, 0);
        path_hl->addWidget(le_path);
        path_hl->addWidget(btn_browse);
        fl->addRow("Output path:", path_row);
        connect(btn_browse, &QPushButton::clicked, &d, [&]() {
            QString filter = combo_fmt->currentIndex() == 0 ? "TRS files (*.trs)"
                            : combo_fmt->currentIndex() == 1 ? "NumPy files (*.npy)"
                                                               : "NumPy archives (*.npz)";
            QString p = pickSaveFile(&d, "Output path", recentDir("chain"), filter);
            if (!p.isEmpty()) le_path->setText(p);
        });

        addOkCancel(fl, &d);
        if (d.exec() != QDialog::Accepted) return;

        ChainStep s;
        s.kind                = ChainStep::Kind::Export;
        s.export_format       = combo_fmt->currentIndex();
        s.exp_first            = static_cast<int32_t>(sp_first->value());
        s.exp_count             = static_cast<int32_t>(sp_count->value());
        s.use_last_alignment      = chk_align->isChecked();
        s.path                      = le_path->text();
        s.tile_idx                    = static_cast<int32_t>(sp_export_tile->value());
        s.export_crop                   = chk_export_crop->isChecked();
        steps->push_back(s);
        refreshList();
    };

    // ── Export Shifts / Load Shifts sub-dialog: just a path field + browse
    // button, same "blank = prompt at run time" convention as Export. ─────
    auto addShiftsStep = [=](bool is_export) {
        QDialog d(dlg);
        d.setWindowTitle(is_export ? "Add Step — Export Shifts" : "Add Step — Load Shifts");
        auto* fl = new QFormLayout(&d);

        auto* le_path = new QLineEdit;
        le_path->setPlaceholderText("(leave blank to prompt for a path each run)");
        auto* btn_browse = new QPushButton("Browse…");
        auto* path_row = new QWidget;
        auto* path_hl  = new QHBoxLayout(path_row);
        path_hl->setContentsMargins(0, 0, 0, 0);
        path_hl->addWidget(le_path);
        path_hl->addWidget(btn_browse);
        fl->addRow("File:", path_row);
        connect(btn_browse, &QPushButton::clicked, &d, [&]() {
            QString p = is_export
                ? pickSaveFile(&d, "Shift table path", recentDir("chain"),
                                                "CSV files (*.csv)")
                : pickOpenFile(&d, "Shift table path", recentDir("chain"),
                                                "Shift tables (*.csv *.txt);;All files (*)");
            if (!p.isEmpty()) le_path->setText(p);
        });

        addOkCancel(fl, &d);
        if (d.exec() != QDialog::Accepted) return;

        ChainStep s;
        s.kind = is_export ? ChainStep::Kind::ExportShifts : ChainStep::Kind::LoadShifts;
        s.path = le_path->text();
        steps->push_back(s);
        refreshList();
    };

    // ── Run T-test: reuses the real, interactive config dialog (see
    // showAlignDialog()'s "Use Alignment and Add to Chain" for why) — its
    // own "Add to Chain" checkbox captures the parameters and actually runs
    // the t-test, showing the same result tab as the menu action. ─────────
    auto addRunTTestStep = [=]() {
        showTTestDialog(*this, [=](const ChainStep& s) {
            steps->push_back(s);
            refreshList();
        });
    };

    auto* btn_add_step = new QPushButton("Add step ▾");
    auto* btn_remove   = new QPushButton("Remove");
    auto* btn_up       = new QPushButton("↑");
    auto* btn_down     = new QPushButton("↓");
    auto* btn_load     = new QPushButton("Load…");
    auto* btn_save     = new QPushButton("Save Workflow (JSON)…");
    btn_save->setToolTip("Save the listed steps for later. Run executes the workflow.");
    auto* btn_run      = new QPushButton("Run");

    connect(btn_add_step, &QPushButton::clicked, dlg, [=]() {
        QMenu menu(dlg);
        QAction* act_tx      = menu.addAction("Add Transform…");
        QAction* act_clear   = menu.addAction("Clear Pipeline");
        QAction* act_align   = menu.addAction("Align Traces…");
        QAction* act_reload  = menu.addAction("Reload Traces");
        QAction* act_export  = menu.addAction("Export…");
        QAction* act_exp_sh  = menu.addAction("Export Shifts…");
        QAction* act_load_sh = menu.addAction("Load Shifts…");
        QAction* act_ttest   = menu.addAction("Run T-test…");
        QAction* act_patterns = menu.addAction("Align Patterns (current patterns)");
        act_patterns->setEnabled(hasTraceDs() && !activeDs().patterns.empty());
        // Steps from the chain step registry (modules), by their order.
        std::vector<std::pair<QAction*, const ChainStepInfo*>> module_acts;
        const auto module_steps = ChainStepRegistry::instance().sorted();
        if (!module_steps.empty()) menu.addSeparator();
        for (const ChainStepInfo* info : module_steps)
            module_acts.push_back({menu.addAction(info->menu_text), info});
        QAction* chosen = menu.exec(btn_add_step->mapToGlobal(QPoint(0, btn_add_step->height())));
        if (chosen == act_tx) {
            addTransformStep();
        } else if (chosen == act_clear) {
            ChainStep s; s.kind = ChainStep::Kind::ClearPipeline;
            steps->push_back(s);
            refreshList();
        } else if (chosen == act_align) {
            addAlignStep();
        } else if (chosen == act_reload) {
            ChainStep s; s.kind = ChainStep::Kind::Reload;
            steps->push_back(s);
            refreshList();
        } else if (chosen == act_export) {
            addExportStep();
        } else if (chosen == act_exp_sh) {
            addShiftsStep(true);
        } else if (chosen == act_load_sh) {
            addShiftsStep(false);
        } else if (chosen == act_ttest) {
            addRunTTestStep();
        } else if (chosen == act_patterns) {
            // Captures the definitions (not the shifts): replaying re-aligns.
            ChainStep s;
            s.kind        = ChainStep::Kind::AlignPatterns;
            // Same traces the patterns were aligned on (templates are stored
            // relative to that first trace); count 0 = to the end of the file.
            s.first_trace = 0;
            for (const auto& p : activeDs().patterns)
                if (p.res.aligned) { s.first_trace = p.res.first_trace; break; }
            s.trace_count = 0;
            for (const auto& p : activeDs().patterns) s.pattern_defs.push_back(p.def);
            s.pattern_strip = QMessageBox::question(dlg, "Align Patterns",
                "Remove the pipeline stages after aligning, so the following steps "
                "analyse the raw traces?") == QMessageBox::Yes;
            steps->push_back(s);
            refreshList();
        } else {
            for (const auto& [act, info] : module_acts) {
                if (chosen != act) continue;
                QJsonObject params;
                if (info->edit && !info->edit(*this, dlg, params)) break;
                steps->push_back(makeModuleStep(info->id, params));
                refreshList();
                break;
            }
        }
    });

    connect(btn_remove, &QPushButton::clicked, dlg, [=]() {
        int row = list->currentRow();
        if (row < 0 || row >= static_cast<int>(steps->size())) return;
        steps->erase(steps->begin() + row);
        refreshList();
    });
    connect(btn_up, &QPushButton::clicked, dlg, [=]() {
        int row = list->currentRow();
        if (row <= 0 || row >= static_cast<int>(steps->size())) return;
        std::swap((*steps)[static_cast<size_t>(row)], (*steps)[static_cast<size_t>(row - 1)]);
        refreshList();
        list->setCurrentRow(row - 1);
    });
    connect(btn_down, &QPushButton::clicked, dlg, [=]() {
        int row = list->currentRow();
        if (row < 0 || row + 1 >= static_cast<int>(steps->size())) return;
        std::swap((*steps)[static_cast<size_t>(row)], (*steps)[static_cast<size_t>(row + 1)]);
        refreshList();
        list->setCurrentRow(row + 1);
    });

    connect(btn_load, &QPushButton::clicked, dlg, [=]() {
        QString path = pickOpenFile(dlg, "Load Chain",
            recentDir("chain"), "Chain files (*.json);;All files (*)");
        if (path.isEmpty()) return;
        updateRecentDir("chain", path);
        QString err;
        std::vector<ChainStep> loaded;
        if (!loadChain(path, loaded, err)) {
            QMessageBox::critical(dlg, "Load failed", err);
            return;
        }
        *steps = std::move(loaded);
        refreshList();
    });
    connect(btn_save, &QPushButton::clicked, dlg, [=]() {
        if (steps->empty()) return;
        QString path = pickSaveFile(dlg, "Save Chain",
            recentDir("chain"), "Chain files (*.json)");
        if (path.isEmpty()) return;
        updateRecentDir("chain", path);
        QString err;
        if (!saveChain(path, *steps, err))
            QMessageBox::critical(dlg, "Save failed", err);
    });

    connect(btn_run, &QPushButton::clicked, dlg, [=]() {
        if (steps->empty()) return;
        if (!hasTraceDs()) {
            QMessageBox::information(dlg, "Chain Editor", "No file loaded.");
            return;
        }
        int n = static_cast<int>(steps->size());
        QProgressDialog prog("Running chain…", "Cancel", 0, n, dlg);
        prog.setWindowModality(Qt::WindowModal);
        prog.setMinimumDuration(300);
        for (int i = 0; i < n; i++) {
            if (prog.wasCanceled()) return;
            prog.setLabelText(QString("Step %1/%2: %3").arg(i + 1).arg(n).arg(chainStepLabel((*steps)[static_cast<size_t>(i)])));
            prog.setValue(i);
            QApplication::processEvents();
            if (prog.wasCanceled()) return;   // Cancel may arrive during processEvents
            QString err;
            if (!runChainStep((*steps)[static_cast<size_t>(i)], dlg, err)) {
                prog.close();
                QMessageBox::critical(dlg, "Chain failed",
                    QString("Step %1/%2 (%3) failed:\n%4")
                        .arg(i + 1).arg(n).arg(chainStepLabel((*steps)[static_cast<size_t>(i)])).arg(err));
                return;
            }
        }
        prog.setValue(n);
        QMessageBox::information(dlg, "Chain complete", QString("Ran %1 step(s).").arg(n));
    });

    auto* btns_l = new QHBoxLayout;
    btns_l->addWidget(btn_add_step);
    btns_l->addWidget(btn_remove);
    btns_l->addWidget(btn_up);
    btns_l->addWidget(btn_down);
    btns_l->addStretch();
    btns_l->addWidget(btn_load);
    btns_l->addWidget(btn_save);
    btns_l->addWidget(btn_run);
    vl->addLayout(btns_l);

    dlg->resize(560, 420);
    dlg->show();
}
