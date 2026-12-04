# Writing a module

A module is a folder under `modules/` that adds functionality without editing
the rest of the tree. Its sources are found by the build, and it announces
itself to the app through a registry.

A module can add:

- **pipeline stages** (transforms): `modules/clip/` is the example;
- **analyses** in the Analyze menu: `modules/snr/` is the example;
- **chain steps** in the Chain Editor: `modules/average/average_step_gui.cpp`
  is the example;
- **file formats** to open and to export: `modules/csv/` is the example.

| File in a module | Built into | May use |
|---|---|---|
| `*_gui.cpp`, `*_gui.h` | `trs-viewer` only | Qt Widgets, the GUI headers in `inc/` |
| any other `.cpp`, `.h` | `trs-viewer`, `trs-cli`, tests | the core only (no widgets) |
| `tests/test_*.cpp` | one test executable each | GoogleTest, the module's core, `tests/support/trs_test.h` |

## Checklist for a new module

1. **A folder** `modules/<name>/`. Nothing outside it changes: the build finds
   its sources and its tests.
2. **The computation in a core file** (not `*_gui`): a plain function that
   takes the file, the pipeline, the range and a `progress` callback and
   fills a result struct (`computeSpectralLeakageCore` in
   `modules/spectral_leakage/` is the pattern). No widgets, no `Workspace`:
   that is what makes it testable, and usable from `trs-cli`.
3. **The GUI in a `*_gui.cpp`**: the dialog, the job (`Workspace::submitJob`)
   and the result. Keep decisions (ranges, memory estimates, warnings) in
   the core file and only ask and show here.
4. **Results go in tabs**, never in a window of their own:
   `Workspace::addResultTab` for curves (every plot tool, figure export and
   Tile Tabs work on them), `Workspace::addResultView` (or `showResultView()`,
   `inc/result_view.h`) for anything else: a matrix (`showMatrixWindow`), a
   table, a ranking. Dialogs are for asking.
5. **Register** it: `RegisterTransform`, `RegisterAnalysis`,
   `RegisterChainStep` or `RegisterFileFormat`, from a file-level static.
6. **Tests in `modules/<name>/tests/test_<what>.cpp`**: the core function on
   a small synthetic set (`trs_test::TraceSet`), its edge cases (empty range,
   one trace, discarded shifts, a pipeline that changes the length). The
   contract tests cover the registration itself.
7. **A GUI soak scenario** for an analysis (`tests/gui_soak.cpp`), so the whole
   path from the menu to the result tab runs under the memory tools.
8. **Docs**: a page in `docs/features/`.

## A pipeline stage in one file

`modules/clip/clip.cpp` is the complete example. To add your own stage:

1. Create `modules/<your_module>/<anything>.cpp`.
2. Write a class that implements `ITransform` (`inc/processing.h`). Deriving
   from `CopyableTransform<YourClass>` gives it a `clone()` that copies it.
3. Register it with a file-level `RegisterTransform`.
4. Rebuild. No other file changes: CMake picks up every `.cpp` under `modules/`.

```cpp
#include "transform_registry.h"

namespace {

class GainTransform : public CopyableTransform<GainTransform> {
public:
    explicit GainTransform(float gain) : gain_(gain) {}
    std::string name() const override { return "Gain ×" + std::to_string(gain_); }
    int64_t apply(float* buf, int64_t count, int64_t) override {
        for (int64_t i = 0; i < count; i++) buf[i] *= gain_;
        return count;
    }
private:
    float gain_;
};

const RegisterTransform reg([] {
    TransformInfo t;
    t.id      = "gain";                       // saved in chain files
    t.name    = "Gain";                       // in the pipeline drop-down
    t.summary = "Multiply every sample by a factor.";
    t.params  = { ParamSpec::real("gain", "Factor", 1.0, -1e6, 1e6) };
    t.make    = [](const Params& p) {
        return std::make_shared<GainTransform>(static_cast<float>(paramReal(p, "gain", 1.0)));
    };
    return t;
}());

}  // namespace
```

That entry gives the stage:

- a line in the pipeline drop-down, with its help text;
- a parameter dialog, built from `params`;
- a place in chain files (`"transform": "gain", "params": {"gain": 2.5}`), so
  it can be replayed from the Chain Editor and used in `trs-cli` pipelines.

## The registry entry

`TransformInfo` is declared in `inc/transform_registry.h`.

| Field | Meaning |
|---|---|
| `id` | Stable identifier, `lower_snake_case`. Chain files store it, so never rename it. |
| `name` | Label in the pipeline drop-down. |
| `short_name` | Label in chain step lists. Defaults to `name`. |
| `summary`, `use_for`, `watch_out` | Help: one line under the drop-down, the rest in tooltips. |
| `doc_anchor` | Heading in `docs/features/pipeline.md` for the "More…" link. Optional. |
| `params` | The parameters, as `ParamSpec`s. |
| `make` | Builds the stage from `Params`. |
| `detail` | Text in brackets in a chain step list. Defaults to `key=value, …`. |
| `matches` | Finds the entry from a stage's `name()`. Defaults to "starts with `short_name`". |

`describe` reads a stage's `Params` back off the stage. It is needed only by
a stage with its own GUI editor: one whose parameters the generic dialog
can't ask for well (frequencies in Hz against the sample rate, a table of
bands). Such an editor is registered next to the stage, in a `_gui.cpp`:

```cpp
#include "transform_editor.h"

static const RegisterTransformEditor reg_editor({"my_stage",
    [](QWidget* parent, const TrsHeader& h, const Params& initial)
        -> std::shared_ptr<ITransform> {
        // ask, using h.sample rate; nullptr when cancelled
    }});
```

The built-in frequency-domain cleaners do this, in
`src/transform_editors_gui.cpp`. Every other stage just lists `params`.

### Parameters

| Constructor | Dialog input | Read with |
|---|---|---|
| `ParamSpec::integer(key, label, def, min, max)` | spin box | `paramInt` |
| `ParamSpec::real(key, label, def, min, max, decimals)` | decimal spin box | `paramReal` |
| `ParamSpec::boolean(key, label, def)` | check box | `paramBool` |
| `ParamSpec::choice(key, label, {"a", "b"}, def)` | drop-down (stores the index) | `paramInt` |
| `ParamSpec::text(key, label, def)` | text field | `paramText` |

Each takes an optional tooltip as its last argument.

`Params` is a `QJsonObject`. Before `make` is called, values are filled in
with their defaults and clamped to their ranges. A parameter's `key` is stored
in chain files, so treat it like the `id`: never rename it.

## Rules for `ITransform`

The full contract is in the comments of `inc/processing.h`. The parts that
matter most:

- **`clone()` must be a deep copy.** Analyses run on worker threads, each
  with its own clone of every stage. `CopyableTransform`'s copy is one as long
  as the members are values (not raw pointers or shared buffers).
- **`apply()` may be called on a piece of a trace.** If your stage keeps
  state between samples, return `true` from `requiresSequential()` and clear
  the state in `reset()`. If it only works on a whole trace at once (a
  reverse pass, an FFT of the trace), return `true` from
  `requiresWholeTrace()`.
- **If the output has a different length**, return it from `apply()` and
  override `transformedCount()`.
- **`name()` should start with the registered `short_name`**, so the pipeline
  list finds the stage's help. If it can't, set `matches`.
- No Qt widgets and no global state: the same code runs in `trs-cli`.

## An analysis

An analysis is a `*_gui.cpp` file that registers an `AnalysisInfo`
(`inc/analysis_registry.h`). Its `run` function gets a `Workspace`
(`inc/workspace.h`), which is all it sees of the app.

```cpp
// modules/peak/peak_gui.cpp
#include "analysis_registry.h"
#include "gui_common.h"
#include "plot_widget.h"
#include "theme.h"

#include <QMessageBox>

namespace {

void runPeak(Workspace& ws) {
    const TraceSource src = ws.activeTraces();     // file + cloned pipeline
    if (!src.file) {
        QMessageBox::information(ws.window(), "Peak", "No file loaded.");
        return;
    }
    const int32_t n_traces = src.file->header().num_traces;
    const int64_t n_raw    = src.file->header().num_samples;
    const int64_t n_out    = processedCountForRaw(src.pipeline, n_raw);
    if (!confirmMemory(ws.window(), (n_raw + n_out) * 4, "The peak curve")) return;

    auto peak = std::make_shared<std::vector<float>>(static_cast<size_t>(n_out), 0.0f);

    ws.submitJob(QString("Peak — %1").arg(src.name),
        // Worker thread: only what was captured. No widgets, no Workspace.
        [=](JobContext& ctx) {
            std::vector<float> buf(static_cast<size_t>(std::max(n_raw, n_out)));
            for (int32_t t = 0; t < n_traces; t++) {
                if (ctx.cancelled()) return false;
                ctx.setProgress(t, n_traces);
                if (src.file->readSamples(t, 0, n_raw, buf.data()) <= 0) continue;
                int64_t n = n_raw;
                for (const auto& stage : src.pipeline) stage->reset();
                for (const auto& stage : src.pipeline) n = stage->apply(buf.data(), n, 0);
                for (int64_t s = 0; s < n; s++)
                    (*peak)[s] = std::max((*peak)[s], std::abs(buf[s]));
            }
            return true;
        },
        // GUI thread, when the job has ended.
        [=, &ws](bool ok) {
            if (!ok) return;
            PlotWidget* pw = ws.addResultTab(*peak, "Peak |x|", themeTraceColor(0), "peak");
            pw->setAxisLabels("Sample Index", "max |x|");
        });
}

const RegisterAnalysis reg([] {
    AnalysisInfo a;
    a.id        = "peak";
    a.menu_text = "&Peak of all traces…";
    a.tooltip   = "The largest |sample| of each trace, as a curve.";
    a.run       = runPeak;
    return a;
}());

}  // namespace
```

`menu` picks the menu: `Analyze` (the default), `Process` for a tool that
changes the traces, `LoadResult` for File › Load Result, or `None` for one
run only by its id. `order` places it in that menu (in Analyze a separator
falls before 90 and before 150). An entry in a menu needs `menu_text` and a
`tooltip`; the GUI contract test checks both.

What the `Workspace` offers:

| Call | What it does |
|---|---|
| `window()` | The main window: parent for dialogs and message boxes. |
| `activeTraces()` | The active tab's file, a clone of its pipeline, its name and its stored alignment. `file` is null on a result tab. |
| `plannedThreadBudget()` | Threads the next job would get, for a memory estimate. |
| `returnToFile(file, parent)` | After a dialog: makes that file's tab active again. False if it was closed. |
| `submitJob(title, work, on_done)` | Runs `work` on a worker thread with progress and cancel, then `on_done` on the GUI thread. |
| `addResultTab(curve, title, color, label)` | Opens a result tab with the curve; returns its plot. |
| `setResultToolbar(widget)` | Puts the result's own buttons above its plot. |
| `activePlot()` | The active tab's plot, for selecting a range on the traces. |
| `showStatus(text, ms)` | A message in the status bar. |
| `activePatterns()` | The active tab's patterns. |
| `tracesOf(file)` | `activeTraces()` for the tab showing `file`, active or not. |
| `cancelJob(id)` | Asks a job from `submitJob` to stop. |
| `clearPlotMode()`, `resetPlotMode()`, `onPlotModeChosen(ctx, fn)` | For a result tool with a plot mode of its own next to the toolbar's Pan/Measure/Zoom. |
| `applyAlignment(shifts, …)` | Makes shifts the active tab's alignment (undoable) and redraws it aligned. |
| `drawAlignedTraces(plot, alignment, …)` | Draws the tab's traces shifted into a plot, without storing anything. |
| `shownTraceCount()` | How many traces the active tab shows. |
| `pickOpenFile(…)`, `pickSaveFile(…)` | File pickers that can be moved apart from the window; use these, not `QFileDialog::get…`. |
| `onPipelineChanged(ctx, fn)` | Tells a dialog that stays open that a pipeline list was rebuilt (compare `TraceSource::stages`). |
| `patternsOf(file)`, `patternsChanged(file)` | A tab's own pattern list, to change in place, and the redraw after a change. |
| `plotOf(file)` | The plot of the tab showing a file, active or not. |
| `saveUndoPoint()` | Call before changing the active tab: Undo goes back to this. |
| `clearPipeline()`, `setPatternPipeline(file, …)`, `refreshStateIndicators()` | The other changes the Pattern editor makes to a tab. |
| `shownFirstTrace()` | The first trace the active tab shows: a default for a dialog that asks for one trace. |
| `activateTabOf(plot)`, `activateTraceTab(file)` | Make a tab active again from a window that stays open. |
| `addStageWithEditor(id, initial)` | Opens a pipeline stage's editor and appends the stage to the active pipeline. |

`inc/gui_common.h` has the pieces the built-in dialogs share:

- `DialogMemory`: remembers a dialog's settings between runs.
- `GroupPicker`: picks the data byte (and bit) that labels the traces.
- `confirmMemory`: warns or refuses before a run that would not fit in memory.
- `addAlignmentRows`: the "Apply last alignment shifts" group, from
  `TraceSource::alignment`. Read one tile's shifts with `alignment.tile()`.
- `addSelectAllTracesButton`, `recentDir` / `updateRecentDir`.

For .npy files, `inc/npz.h` has `saveNpy` (atomic), `loadNpyFile`, `parseNpyBytes`
and `parseNpyArray`; `inc/npy.h` (no Qt) has the header parser and `buildNpy`.

Two more headers hold larger shared pieces: `inc/freq_entry.h` (sample-rate
and frequency inputs in real units) and `inc/heatmap_window.h` (the layout
and control rows of a heatmap window).

The analyses already built this way are the reference: `modules/snr/`
(simplest), `modules/average/` (uses the alignment, several result tabs),
`modules/spectral_leakage/` (its own core files, a heatmap result view) and
`modules/fft/` (a dialog that stays open, tools on the result's toolbar,
adding a pipeline stage). `modules/xcorr/` is the largest: a dialog that
stays open while a range is drawn on the plot, and a matrix result view.
`modules/cpa/` runs Python on the GUI thread and then a background job.
`modules/align/` changes the tab (it stores an alignment).
`modules/patterns/` edits a tab's state in place (its pattern list), with
undo, from a dialog bound to one file while other tabs come and go.
`modules/crop/` and `modules/patterns/` change the traces, so they go in
the Process menu (`menu = AnalysisInfo::Menu::Process`); the t-test's curve
loader goes in File › Load Result (`Menu::LoadResult`).
`modules/ttest/` is split over several files (the dialog and its runs, the
result views, a header between them) and also serves a built-in chain step.

In a dialog that stays open (non-modal), keep `Workspace* wsp = &ws` and
capture that in its lambdas: they run after `run()` has returned.
`activeTraces()` returns a copy each time: take it once into a local
(`const TraceSource src = ws.activeTraces();`) and read that, and take it
again after `returnToFile()` when a button of such a dialog starts the work.

Rules for an analysis:

- **Put the computation in a core file** (not `*_gui.cpp`) when it is more
  than a few lines, as SNR does with `computeSNR` in `inc/snr.h`. Then it can
  be unit-tested and used from `trs-cli`.
- **The work function touches no widgets and no `Workspace`.** Capture the
  `TraceSource` by value: its file is kept alive by the job, and its pipeline
  is the job's own copy.
- **Poll `ctx.cancelled()`** and report `ctx.setProgress(done, total)`. A
  core function that takes a `progress(done, total)` callback gets
  `ctx.progressFn()`, which does both; when the job is done,
  `reportJobError(window, title, err)` shows its error (not a cancel).
- **Read the traces with `readInParallel()`** (`inc/trace_window.h`): the
  reads and the pipeline run on several threads, each with its own copy of
  the pipeline (`pipelinePerThread()`), and your accumulation gets the traces
  in order on one thread, so it needs no locking and gives the same result as
  a plain loop. `loadProcessedTrace()` does one trace's read, shift and
  pipeline. SNR (`src/snr.cpp`) and the FFT spectrum show the pattern; heavy
  per-trace work (an FFT, an STFT) belongs in the parallel part too.
- **A window too long to hold for every trace** is done a block of samples
  at a time: `planSampleBlocks()`, `blockSpan()` and `loadBlockRows()`
  (`inc/trace_window.h`), as CPA and the bit scan do. A parallel loop of your
  own picks its per-thread buffer with `workerIndex()` (`inc/processing.h`).
- **Dialog rows:** `addRangeFields()`, or `addTraceRangeFields()` and
  `addSampleRangeFields()` for separate groups (`inc/gui_common.h`); the
  window they give is `rawWindowLength()` raw samples (0 means to the end).
- **Call `activeTraces()` again after a dialog** (once `returnToFile`
  succeeded): the user may have edited the pipeline meanwhile.
- `order` places the entry in the menu: the t-test is 10, Leakage vs Frequency 50, Average
  Trace 90, SNR 100, Static SNR 110, CPA 150, Cross-Correlation 190, FFT
  Spectrum 200; the default is 1000, at the end.

## A chain step

A chain step is something the Chain Editor can replay on the active traces
without asking anything. It goes in a `*_gui.cpp` file and registers a
`ChainStepInfo` (`inc/chain_step_registry.h`):

```cpp
#include "chain_step_registry.h"
#include "param_dialog.h"
#include "transform_registry.h"   // ParamSpec, paramInt

namespace {

const std::vector<ParamSpec> kSpecs = {
    ParamSpec::integer("count", "Traces:", 0, 0, 2147483647, "0 = all."),
};

const RegisterChainStep reg([] {
    ChainStepInfo s;
    s.id        = "my_step";              // saved in chain files
    s.menu_text = "My Step…";             // in the editor's Add Step menu
    s.edit = [](Workspace&, QWidget* parent, QJsonObject& params) {
        return editParams(parent, "My Step", "What it does.", kSpecs, params);
    };
    s.summary = [](const QJsonObject& params) {
        return QString("My Step — %1 traces").arg(paramInt(params, "count", 0));
    };
    s.run = [](Workspace& ws, const QJsonObject& params, QWidget* parent, QString& err) {
        const TraceSource src = ws.activeTraces();
        if (!src.file) { err = "No file loaded."; return false; }
        // ... the work, then for example ws.addResultTab(...)
        return true;
    };
    return s;
}());

}  // namespace
```

| Field | Meaning |
|---|---|
| `id` | Stable identifier. Chain files store it, so never rename it. |
| `menu_text` | The entry in the Chain Editor's **Add Step** menu. |
| `order` | Position among the modules' steps in that menu. |
| `edit` | Asks for the parameters when the step is added; `false` cancels. Leave empty for a step without parameters. |
| `summary` | The step's line in the editor's list. Defaults to `menu_text`. |
| `run` | Does the step. `false` with `err` set stops the chain. |

Rules:

- **`run` returns when the work is done.** A chain runs its steps one after
  another on the GUI thread, so there is no background job here: for long work
  show a `QProgressDialog` on `parent` and stop when it is cancelled.
- **No questions in `run`.** Everything it needs is in `params`, which `edit`
  filled in; a step that asks is not replayable.
- **Read the parameters with defaults** (`paramInt(params, "count", 0)`): a
  chain file written by an older version of the module lacks the newer keys.
- A step may add result tabs. The chain makes the trace tab active again
  before the next step.

In a chain file the step is `{"kind": "module", "module": "my_step",
"params": {…}}`. A build without the module still loads and saves such a
chain; running it stops at that step with a message.

## A file format

A format is a reader, a writer, or both, in a file that is not `*_gui.cpp`
(it needs no widgets, so it also works in `trs-cli` and in unit tests). It
registers a `FileFormatInfo` (`inc/file_format.h`):

```cpp
#include "file_format.h"

namespace {

bool openMine(TrsFile& f, const std::string& path, std::string& err) {
    std::vector<float> samples;          // row-major: samples[trace * n_samples + i]
    int32_t n_traces = 0, n_samples = 0;
    // ... read the file ...
    return f.openFromArray(samples.data(), n_traces, n_samples, path);
}

class MineWriter : public TraceWriter {
public:
    bool write(const float* samples, const uint8_t* data, QString& err) override { /* one trace */ return true; }
    bool finish(QString& err) override { /* flush, close */ return true; }
};

const RegisterFileFormat reg([] {
    FileFormatInfo f;
    f.id         = "mine";
    f.name       = "My format";          // in menus and file dialogs
    f.extensions = {"mine"};             // a file is yours by its extension
    f.open       = openMine;
    f.create     = [](const QString& path, const TraceSetShape& shape, QString& err)
                       -> std::unique_ptr<TraceWriter> { return std::make_unique<MineWriter>(); };
    return f;
}());

}  // namespace
```

What the entry gives the format:

- **`open`**: File › Open, drag and drop, Recent files and *Open Several Files
  as One* take its extensions. The file becomes a normal trace tab: pipeline,
  alignment and every analysis work on it.
- **`create`**: an entry *Traces as My format…* in File › Export, with the same
  dialog as the other trace exports (range of traces, pipeline on or off,
  alignment). The app does the reading, shifting and processing and hands the
  writer one finished trace at a time; `shape` says how many traces and
  samples are coming and how many data bytes each trace has.

Rules:

- **`openFromArray` copies into memory**, so a reader written this way is for
  files that fit in RAM. For per-trace data bytes pass them to
  `openFromArray` and name the fields with `setParamMap()`.
- **The writer gets float32 samples** after the pipeline. `shape.source` is
  the header of the file they come from, for its scale and field names.
- **`finish()` is not called** after a failure or a cancelled export: clean up
  in the destructor.
- **Extensions are unique**: the built-in formats (`trs`, `trslist`, `npy`,
  `npz`, registered the same way in `src/trace_writers.cpp`) are there first,
  and an extension another format has is refused.
- **A format read whole** sets `open_memory(path)` to the bytes it will hold,
  so the GUI asks before a large file opens.
- From code, `exportTracesWith(format, path, file, range, pipeline, progress,
  err)` runs the same export, and `openTraceFile()` (`inc/npz.h`) opens any
  registered format.

Not covered yet: the Chain Editor's Export step still offers only TRS, NPY
and NPZ.

## How it is built

The core files of all modules form the `trs-modules` object library, linked
into `trs-viewer`, `trs-cli` and the tests that need it. The `*_gui` files
form `trs-modules-gui`, linked into `trs-viewer` (and the GUI soak test).
They are object libraries rather than part of `trs-core` on purpose: a module
registers itself from a file-level static, and a linker drops such an object
file from a static library because nothing refers to it.

A core file may include anything from `inc/` that `trs-core` provides (trace
files, processing, the analyses). It must not include GUI headers.

## Testing

A module's tests live in the module: every `modules/<name>/tests/test_*.cpp`
is built as its own test executable, linked with the core of every module
and with the module's folder on the include path. No CMake line is needed.
`modules/clip/tests/test_clip.cpp` (a stage) and
`modules/spectral_leakage/tests/test_spectral_leakage.cpp` (an analysis core)
are the examples.

`tests/support/trs_test.h` has what most tests need: `TraceSet`, a set of
traces in memory with data bytes that opens as a `TrsFile`; `noProgress`;
`rowOf`.

Two tests cover every registered entry, so a new module is checked the
moment it registers:

- `tests/test_module_contract.cpp`: every transform returns exactly
  `transformedCount()` samples, repeats its output after `reset()` and as a
  `clone()`, and gives the same output fed in pieces as in one call (unless
  it says `requiresWholeTrace()`); every file format can open or write, by
  extensions of its own; no registry refused an entry at startup.
- `tests/test_transform_registry.cpp`: every stage's entry is complete and
  builds from its defaults.

For an analysis, also add a scenario to `tests/gui_soak.cpp` that runs it by
id (`scenarioSnr`); `drv.onDialog()` answers its dialog and `drv.onView()`
finds its result view in a tab.

```bash
cmake -B build-tests -DBUILD_TESTS=ON
cmake --build build-tests -j2
cd build-tests && ctest -R 'ModuleContract|ClipModule' --output-on-failure
```

Coverage: configure with `-DTRS_COVERAGE=ON` and run `tools/coverage.sh`
(it runs the tests and writes an HTML report with `gcovr`).
