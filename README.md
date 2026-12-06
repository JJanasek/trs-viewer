# trs-viewer

<p align="center">
  <img src="docs/logo.svg" alt="trs-viewer logo" width="320"/>
</p>

Interactive power-trace viewer and side-channel analysis toolkit for Riscure `.trs` files and NumPy trace sets.

![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-blue)
![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)
![Qt6](https://img.shields.io/badge/Qt-6-green)

![Trace browser and pipeline](docs/trace_browser.gif)

Open multi-gigabyte trace sets without loading them into RAM, build a processing
pipeline on top of them, and run the standard side-channel analyses over the
result — each in its own tab, several files at a time.

- **Viewing** — lazily memory-mapped browser, pan/zoom/measure, stacked lanes
- **Pipeline** — filters, resampling, FFT/STFT, applied live to every analysis
- **Alignment** — peak and cross-correlation, per-tile, and per-pattern
  alignment exact to the raw sample
- **Analyses** — Welch t-test (TVLA, 1st and 2nd order, live), CPA, SNR, cross-correlation, FFT,
  leakage-vs-frequency
- **Interference** — find narrowband carriers, switcher combs and clock
  harmonics, then excise, notch, subtract or demodulate them
- **Export** — TRS, NPY, NPZ, plus a dataset export with labels
- **Chains** — save a whole workflow and replay it with one click
- **Template attacks** — `trs-cli ta`: profiled attacks from the command line
  on the same data and preprocessing as the GUI ([docs](docs/features/template-attack.md))

## Quick start

```bash
git clone <repo-url> && cd trs-viewer
make deps                                     # build dependencies for your distro (uses sudo)
make                                          # Release build into build/ (make JOBS=2 with little RAM)
sudo make install                             # trs-viewer, trs-cli, menu entry → /usr/local

trs-viewer                                    # file picker on startup
trs-viewer path/to/file.trs                   # open directly
```

- **Without installing:** run `./build/trs-viewer`.
- **Other targets:** `make help` lists them (`uninstall`, `test`, `clean`), and `PREFIX=/usr` changes where `make install` puts the files.
- **Plain CMake:** the Makefile only wraps `cmake -B build -DCMAKE_BUILD_TYPE=Release`, `cmake --build build` and `cmake --install build`, which work as before.
- **Package list:** `scripts/install-deps.sh --print` shows it without installing anything.

## Licence of the native emulator

trs-viewer is MIT. When the sca-sim-trace venv is found at configure time
(`TRS_NATIVE_EMU=AUTO`, the default), the optional native emulator
(`modules/emu`) links unicorn statically, and unicorn is GPLv2: such a binary
is covered by the GPLv2. It also ships capstone (BSD-3,
`modules/emu/third_party/capstone-LICENSE.TXT`). Configure with
`-DTRS_NATIVE_EMU=OFF` for an MIT-only build; the timeline then runs
sca-sim-trace through Python.

## Documentation

Full documentation lives in [`docs/`](docs/index.md), and is published as a
site built with [MkDocs](https://www.mkdocs.org/) + Material:

| | |
|---|---|
| [Installation](docs/install.md) | Per-distribution packages, WSL, macOS, troubleshooting |
| [Usage](docs/usage.md) | Opening files, navigation, interaction modes, exporting |
| [Features](docs/index.md#what-it-does) | One page per analysis |
| [File formats](docs/formats.md) | TRS, NPY and NPZ layouts trs-viewer reads and writes |
| [Development](docs/development.md) | Project layout |

To build the docs site locally:

```bash
pip install mkdocs-material
mkdocs serve          # live preview on http://127.0.0.1:8000
mkdocs build          # static site into site/
```
