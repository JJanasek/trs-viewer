# Development

```
trs-viewer/
├── CMakeLists.txt
├── scripts/
│   └── install-deps.sh         # Installs build deps for the detected distro
├── modules/                    # Self-registering modules, one folder each (modules.md)
│   ├── clip/                   # Example: a pipeline stage in one file
│   ├── patterns/               # Pattern editor
│   ├── snr/                    # Example: analyses (SNR, Static SNR) as a GUI module
│   ├── align/                  # Align Traces dialog
│   ├── average/                # Average Trace: the analysis and the chain step
│   ├── csv/                    # CSV file format (open and export), the format example
│   ├── cpa/                    # CPA dialog, run, result tab, leakage model editor
│   ├── crop/                   # Crop & Merge dialog
│   ├── fft/                    # FFT Spectrum, line detection, Remove frequencies
│   ├── ttest/                  # t-test dialog, every kind of run, result views, chain step
│   ├── xcorr/                  # Cross-Correlation dialog and result tab
│   └── spectral_leakage/       # Leakage vs Frequency: core + GUI
├── inc/
│   ├── mainwindow.h
│   ├── trs_file.h              # TRS + in-memory trace source
│   ├── plot_widget.h           # Interactive trace plot
│   ├── heatmap_widget.h        # Interactive correlation heatmap
│   ├── processing.h            # ITransform pipeline
│   ├── transform_registry.h    # Every pipeline stage, by id (see modules.md)
│   ├── analysis_registry.h     # Menu entries of the modules (Analyze, Process, Load Result)
│   ├── transform_editor.h      # A stage's own GUI editor, by stage id
│   ├── workspace.h             # What an analysis sees of the app
│   ├── gui_common.h            # Shared dialog helpers (DialogMemory, GroupPicker, …)
│   ├── align.h                 # Trace alignment (xcorr + peak methods)
│   ├── chain.h                 # Saveable/replayable operation chains
│   ├── job_manager.h           # Background analysis jobs (worker pool)
│   ├── flow_layout.h           # Wrapping toolbar layout
│   ├── ttest.h                 # Welch t-test accumulator
│   ├── snr.h                   # Online SNR accumulator
│   ├── xcorr.h                 # Cross-correlation methods
│   ├── cpa.h                   # Correlation Power Analysis
│   └── leakage_model.h         # Python leakage model wrapper
└── src/
    ├── main.cpp
    ├── mainwindow.cpp          # Main window: tabs, menus, open/export, alignment
    ├── chain_editor_gui.cpp    # Chain Editor and the runner of its steps
    ├── result_view.cpp         # Results in tabs (showResultView)
    ├── npz.cpp                 # NPZ archives, per-trace labels in them
    ├── shifts_io.cpp           # alignment shift CSVs (GUI, Chain, trs-cli)
    ├── ta/                     # template attacks: targets, statistics, POIs, templates, metrics, runs
    ├── bit_scan.cpp            # t-test on every bit of a label, one pass over the traces
    ├── trs_file.cpp            # TRS reader + openFromArray()
    ├── plot_widget.cpp         # Rendering, interaction, PDF export
    ├── heatmap_widget.cpp
    ├── processing.cpp
    ├── align.cpp
    ├── chain.cpp               # Chain JSON persistence
    ├── transform_registry.cpp
    ├── transforms_builtin.cpp  # Registry entries of the built-in stages
    ├── transform_editors_gui.cpp # Own editors of the frequency-domain cleaners
    ├── param_dialog.cpp        # Generic parameter dialog (from ParamSpecs)
    ├── job_manager.cpp
    ├── flow_layout.cpp
    ├── ttest.cpp
    ├── snr.cpp
    ├── xcorr.cpp               # Baseline · Dual · MP-Cleaned · Two-Window
    ├── cpa.cpp                 # Online-accumulator CPA engine
    ├── leakage_model.cpp       # Python C API wrapper
    └── cli/                    # trs-cli: commands and option parsing
```

## Building

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

The app is at `build/trs-viewer`, the [command-line tool](cli.md) at
`build/trs-cli`. See [Installation](install.md) for the dependencies and
per-distribution package names.

Targets: `trs-core` (static library: trace files, processing, every analysis,
template attacks; Qt Core only), `trs-python` (the embedded interpreter),
`trs-viewer` and `trs-cli` on top of them. The headless tests link `trs-core`.
`trs-modules` and `trs-modules-gui` hold everything under `modules/`: to add
a pipeline stage or an analysis of your own, see [Writing a module](modules.md).

## Running the tests

The test suite covers the non-GUI cores (trace I/O, processing, alignment,
t-test, SNR, CPA, cross-correlation), the heatmap widget, and the whole app
through the GUI soak test. It is off by default because it fetches
GoogleTest at configure time:

```bash
cmake -B build-tests -DBUILD_TESTS=ON
cmake --build build-tests -j2   # more jobs need much more RAM
cd build-tests && ctest --output-on-failure
```

A module's own tests live in `modules/<name>/tests/test_*.cpp` and are found
by CMake without a line anywhere; shared fixtures are in
`tests/support/trs_test.h`. `test_module_contract` and `test_gui_contract`
check every registered transform, file format, analysis and chain step, so a
new module is covered the moment it registers (see
[Writing a module](modules.md#testing)). `tools/coverage.sh` builds an
instrumented copy in `build-cov/` and writes a gcovr HTML report.

### GUI soak test

`tests/gui_soak.cpp` runs the real main window offscreen and drives it the
way a user would: dialogs filled in and buttons clicked, on trace files it
generates itself. Each scenario loops:

| Scenario | What it does |
|---|---|
| `ttest` | 1st order, 2nd order and dcor t-tests, then closes the results |
| `average` | Average Trace |
| `fft` | FFT of the average trace and of each trace, then Remove frequencies and the inverse FFT |
| `cpa` | CPA: built-in data and key-guess models, or a Python leakage model |
| `snapshots` | 70 view changes past the undo limit, then undo |
| `combined` | opens and closes a `.trslist` |
| `cpa_top_curves` | CPA with less memory (pretended) than every curve needs: keeps the 10 strongest |
| `plot_whole_trace` | a 10M-sample trace with Spectral Excise: left out zoomed out, applied zoomed in |
| `export_npz` | exports as NPZ through the dialogs and opens it again |
| `npy_labels` | `traces.npy` with `labels.npz`: t-test on one bit of a label and on every bit (saved and read back), Average per group, SNR, CPA, Export TRS; also no labels, and labels of another length |
| `combined_npy` | two capture folders opened as one set through **Add Folders…**, then every function in Analyze on it, then reopened from its `.trslist` |
| `quit_dialogs` | quits with non-modal dialogs still open |
| `crash_*` | recipes that once crashed: quitting with a Template Match window open, a job finishing during a modal dialog, closing the tab while drawing, Run in a dialog after switching tabs |

```bash
QT_QPA_PLATFORM=offscreen build-tests/tests/gui_soak --scenario fft --loops 10
```

A scenario fails on a crash, an unexpected message box, a timeout, or memory
that keeps growing after the first loop. `SOAK_KEEP_DIR=1` keeps the generated files for a
look afterwards, and `TRS_MEMORY_AVAILABLE_MB` makes the app believe that
much memory is free.

### Memory checks

Three scripts in `tools/` run the tests under the memory tools:

| Script | Tool | Finds |
|---|---|---|
| `tools/run_asan.sh` | AddressSanitizer, LeakSanitizer, UBSan (`-DTRS_SANITIZE=address,undefined`, in `build-asan/`) | use after free, out-of-bounds access, leaks, undefined behaviour; every test and soak scenario |
| `tools/run_valgrind.sh [--soak <scenario>\|all]` | valgrind memcheck | the same plus reads of uninitialised memory; no special build, but slow (`--soak all`: about 30 minutes) |
| `tools/run_heaptrack.sh <scenario> <loops>` | heaptrack | what is still allocated at exit, and memory that grows with the number of loops |

Suppressions go in `tools/lsan.supp`, `tools/valgrind.supp` and
`tools/heaptrack.supp`. Each entry says why it is there. Today the only one is
the Python interpreter's own memory, which it keeps after it is shut down.

## Building the documentation

The site you are reading is generated from the Markdown in `docs/` with
[MkDocs](https://www.mkdocs.org/) and the Material theme — there is no
hand-written HTML to keep in sync:

```bash
pip install mkdocs-material
mkdocs serve     # live preview on http://127.0.0.1:8000
mkdocs build     # static site into site/
```
