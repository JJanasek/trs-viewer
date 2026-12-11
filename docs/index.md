# trs-viewer

<p align="center">
  <img src="logo.svg" alt="trs-viewer logo" width="320"/>
</p>

Interactive power-trace viewer and side-channel analysis toolkit for Riscure
`.trs` files and NumPy trace sets.

![Trace browser and pipeline](trace_browser.gif)

## What it does

Open multi-gigabyte trace sets without loading them into RAM, build a
processing pipeline on top of them, and run the standard side-channel
analyses over the result — each in its own tab, several files at a time.

| | |
|---|---|
| **[Viewing](features/viewing.md)** | Lazily memory-mapped trace browser, pan/zoom/measure, stacked lanes |
| **[Several files as one](features/combined.md)** | A capture split into parts opened as one trace set, without copying |
| **[Pipeline](features/pipeline.md)** | Filters, resampling, FFT/STFT and more, applied live to every analysis |
| **[Alignment](features/alignment.md)** | Peak and cross-correlation alignment, including per-tile alignment |
| **[Pattern alignment](features/patterns.md)** | Mark several regions, align each on its own (exact to the raw sample), test them side by side |
| **[Welch t-test](features/ttest.md)** | TVLA leakage assessment, 1st and 2nd order (incl. bivariate), any-order distance correlation per sample and over windows, live progress, sanity check |
| **[CPA](features/cpa.md)** | Correlation power analysis of data bytes or bits, directly or through a key guess (or a Python model) |
| **[Average trace](features/average.md)** | Mean ± σ over a range of traces, all together or per t-test group, with the difference of means |
| **[SNR](features/snr.md)** · **[Static SNR](features/static-snr.md)** | Per-sample signal-to-noise |
| **[Points of interest](features/points-of-interest.md)** | SNR, SOST, SOSD, t, correlation or F per label variable, with the points chosen live and the instruction under each; the same statistics as `trs-cli ta poi` |
| **[Cross-correlation](features/xcorr.md)** · **[Heatmap](features/heatmap.md)** | Trace similarity matrices, with red-box peak annotations that export with the figure |
| **[FFT](features/fft.md)** | Averaged spectra over a selected region |
| **[Narrowband interference](features/interference.md)** | Find and remove carriers, switcher combs and clock harmonics; see which frequencies actually leak |
| **[Instruction timeline](features/instruction-timeline.md)** | Which firmware instruction ran at each sample, from the ELF, as a strip under any plot |
| **[Figures](features/figures.md)** | Publication-ready PDF / SVG / PNG of any plot, sized for papers (Springer, CHES/TCHES, IEEE), theses and slides |
| **[Export](features/export.md)** · **[Dataset export](features/export-dataset.md)** | TRS, NPY and NPZ out |
| **[Chain editor](features/chain.md)** | Save a whole workflow and replay it with one click |
| **[Template attacks](features/template-attack.md)** | Profiled attacks from the [command line](cli.md): POI scores, PCA/LDA, pooled Gaussian templates, evaluation |

## Getting started

```bash
scripts/install-deps.sh                       # installs build dependencies
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
./build/trs-viewer path/to/file.trs
```

Full details, per-distribution package lists and troubleshooting are in
**[Installation](install.md)**; the day-to-day controls are in
**[Usage](usage.md)**.
