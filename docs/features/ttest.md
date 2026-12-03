# Welch T-Test

**Analyze → Welch t-test (TVLA)…**

Computes the per-sample Welch t-statistic between two trace groups. No special header fields are required — group assignment is configured in the dialog under **Group by**. If the file's parameter map contains a `ttest` entry, its `offset` field is used automatically and the selector is hidden.

**Group by** picks a data byte, through the file's named labels if it has any, and a bit of it:

- **any bit (byte ≠ 0)**: zero is group 0, anything else group 1. For a byte that flags fixed vs random.
- **bit 0 … bit 7**: traces with that bit set are group 1, the others group 0. For a random value such as a key or a blinding factor, where almost no byte is 0.

When the data is in memory (a `.npy` with [labels](npy-npz.md), an `.npz`), the dialog shows how many traces each group gets, says so if a group is empty, and starts on bit 0 when "≠ 0" would leave one group nearly empty. The result tab's title names the split, e.g. `Welch t-test · lam[3] bit 1`.

**First sample** and **Sample count** pick the part of the traces to test. Press **Draw on plot →** and drag across the region on the main plot to set both. While you drag, the dialog stays open but no longer blocks the main window; pressing the button again cancels, and **Run t-test** runs straight away with the drawn range. With an alignment applied, the plot shows aligned traces and the drawn range is in the same samples the test uses.

### Every bit of a label

Under **Group by**, choose **every bit (one test each)**: a 1st-order t-test on each bit of the label (or of the chosen byte, if the file has no named labels), over the sample range, with the alignment if ticked. The traces are read once, not once per bit: 256 bits over 1000 × 62500 samples takes under a second. The other test options don't apply and are greyed out, and the next dialog starts on a single test again.

One window holds all the results:

- **Heatmap:** |t| per bit (rows, row = 8 × byte + bit) and sample (columns). Code that handles a value bit by bit shows as a staircase.
- **Table:** every bit with its largest |t|, where it is, how many samples exceed 4.5, and the group sizes. Click a header to sort. A bit that never changes has an empty group and t = 0.
- **Show curve**, or double-click a row: that bit's t-curve in a result tab.
- **Save all (.npz):** `t` (bits × samples, float32), and per bit `byte`, `bit`, `peak_t`, `peak_sample` (raw position when the pipeline keeps sample positions), `n_over` (samples with |t| > 4.5), `n0`, `n1`; also `first_sample`. Column `c` of `t` is sample `first_sample + c`. Limit 4 GB.
- **Save table (.csv):** the table.

If all the curves wouldn't fit in memory (at 256 bits, a 62.5M-sample range would need about 190 GB with the display copies), only the table is computed; the status bar and the window say so, and you can run the t-test on one bit for its curve.

Every bit and sample is a separate test: over 62500 samples a bit crosses 4.5 about 0.4 times by chance, so a single sample over the line doesn't mean much. Look for strong peaks, or several samples together.

## Order, jitter window and sanity check

The **Test** group in the dialog:

| Setting | Effect |
|---|---|
| **Order: 1st** | Compares the groups' means at each sample (classic TVLA). |
| **Order: 2nd, univariate** | Compares their **variances** at each sample, for masking whose shares are handled at the same time (hardware). |
| **Order: 2nd, bivariate** | Combines **two samples at different times** — every pair from window A × window B — for masking whose shares are handled one after the other (software). The result is an A × B map. |
| **Jitter window** | 2nd order: adds up the centred squares over this many samples, so leftover misalignment smaller than the window still counts. Use about 2–4× the remaining jitter. |
| **Show the 1st-order curve alongside** | Drawn faded behind a 2nd-order result. For a masked design, expect a flat 1st order and a peaked 2nd order. |
| **Random-split sanity check** | Uses only group-0 traces, split into two random halves. Nothing should leak; if it does, the alignment or preprocessing created it. |

### Second order

The second-order test is the univariate test of Schneider & Moradi
(*Leakage Assessment Methodology*, CHES 2015). It runs in two passes:

1. A first-order pass gives each group's per-sample mean (and the 1st-order
   curve shown alongside).
2. Each trace is transformed into `y = (x − mean of its group)²`, optionally
   summed over the jitter window, and the Welch t-test runs on `y`.

Second order is much more sensitive to misalignment than first order. Align
first. When different parts of the trace need different shifts, use
[pattern alignment](patterns.md). Live progress shows the second pass.

The univariate test finds leakage where the shares are processed at the same
moment (typical of hardware masking). When they are processed at different
times, each sample alone looks random in both groups and only a **pair** of
samples reveals the secret: use the bivariate test.

### Bivariate second order (pairs of samples)

Choose **Order: 2nd order, bivariate** and set **Window A** and **Window B**
in *Sample pairs (A × B)*. Each window is either a raw **sample range** (with
the last alignment's shifts, if applied) or an aligned **pattern** (with its
own shifts). For every pair `(a, b)`, each trace gives

```
y_ab = (x_a − mean_a of its group) · (x_b − mean_b of its group)
```

and the Welch t-test runs on `y_ab` (Schneider & Moradi, §4). The group means
come from a first pass over both windows. Only traces usable in both windows
(a valid shift in each) take part.

The result opens as a heatmap: rows are window A, columns window B, hovering
shows the raw sample of each and the t-value. The title gives the largest
|t|, where it is, and how many pairs exceed 4.5. *Binary threshold* in the
side panel is preset to 4.5, and *Find hotspots…* lists the strongest pairs.
With A = B the map is symmetric and its diagonal is the univariate test.

The number of pairs is |A| · |B|, after the pipeline, and is limited to
16.7 million (4096 × 4096). Typical use: two patterns (e.g. where the mask
is loaded and where the masked value is used) on a *Window Resample*d
pipeline. Memory is about 32 bytes per pair; the dialog shows the estimate.
Live progress and chain steps are not available for bivariate runs yet.
For long or raw windows, use the fixed-offset form below.

Bivariate tests need many more traces than univariate ones, and each pair is
a separate test: with a million pairs, expect a few above 4.5 by chance
(use **Calc TH…**-style reasoning, or the sanity check, before trusting a
lone hit).

### Bivariate second order with a fixed offset (long or raw ranges)

Choose **Order: 2nd order, bivariate — fixed offset Δ**. Only pairs
`(t, t + Δ)` are tested, for every sample `t` of the **Window** (sample range
or pattern) and every offset in **Offsets Δ** (*from*, *to*, *step*, in
samples after the pipeline). These are diagonals of the A × A map, so the
cost grows with length × offsets, not length². No resampling is needed: this
is how Schneider & Moradi ran the bivariate test on raw traces, with offsets
of 1 to 31 clock cycles over all sample points. With a known clock, set the
step to one clock period in samples. Δ = 0 is the univariate second order.

The window is read Δ samples past its end, so every `t` has its partner;
past the end of the trace there is none (t = 0). It works when the two shares
are a fixed distance apart once the traces are aligned. If that distance
varies (random delays), align each part with [patterns](patterns.md) and use
the A × B form.

The result tab shows, for each sample `t`, the t-value of its strongest
offset; the title gives the largest |t| and its Δ. With several offsets, a
heatmap opens as well: rows are offsets, columns samples (columns pooled to
at most 4096, each keeping its strongest value); hovering gives Δ, the raw
sample and the largest |t| at that Δ. At most 67 million (sample, offset)
values per run, e.g. 1M samples × 64 offsets; memory is about 32 bytes per
value. On a 5000-trace file, 1M raw samples × 31 offsets takes about 35 s.

Each (sample, offset) is a separate test, so expect occasional values above
4.5 by chance when there are millions; run the sanity check before trusting
a lone hit.

### Distance correlation: any order (per sample, or over windows)

Two more choices under **Order** test fixed vs random with *distance
correlation* instead of comparing means (Chowdhury & Oswald, *Multivariate
Leakage Detection*, TCHES 2026(2)). Distance correlation is zero only when the
class says nothing at all about the traces, so it reacts to any difference
between the two groups — in the mean, the variance or any higher moment — in
one test, without choosing an order or a combining function.

Both report **z = √(n·R*² + 1)**, where R*² is the unbiased squared distance
correlation (Székely & Rizzo). When nothing leaks, n·R*² + 1 follows (at most)
a χ² distribution with one degree of freedom (Shen, Panda & Vogelstein 2022),
so z behaves like |t| from a t-test on many traces: the same 4.5 line means
the same false-positive rate, and **Calc TH** gives the corrected threshold
for the number of samples (or windows) tested.

**Any order, per sample — distance correlation (dcor).** A curve over the
sample range (or the ticked patterns), like the t-test's. It finds what the
1st-order t-test finds and also leaks that only change the spread or shape of
the distribution (masking whose shares are handled at the same time,
hardware). It does not see leakage that needs two samples combined; use the
bivariate tests or the window test for that. Unlike the t-test it needs every
trace's value at a sample at once, so the range is processed in blocks of up
to 1 GB; raw 8-bit samples without a pipeline are binned, which is fast (1 M
samples × 5000 traces in about 20 s).

**Any order, multivariate — distance correlation over windows.** One test
per window: all samples of the window together, as one point per trace in a
many-dimensional space. It also sees leakage spread over several samples —
masked shares handled at *different* times — without forming pairs. It says
whether a window leaks, not where in it. Windows slide over the sample range
(**Window** length and **step**, in raw samples), or each ticked pattern is a
window with its own shifts. The result tab shows z per window; the status bar
names the strongest window with its p-value.

!!! warning "Keep windows short"
    Leakage that only shows when samples are combined fades roughly as
    1 / (window width) in this test: two shares in a window of 2 samples
    gave z ≈ 18 on 3000 simulated traces, in a window of 20 samples z ≈ 3.
    Use a resampled pipeline (about one point per clock cycle) and windows of
    tens of points, or patterns around the operations. **Scale each sample to
    unit variance** (on by default) keeps noisy samples from drowning quiet
    ones.

Window tests hold a window's values for all traces in memory (up to 1 GB, e.g.
5000 traces × 50 000 samples); the distances between traces are computed with
blocked matrix products, about 0.5 s for a 2000-sample window and 5000
traces. Neither test has live progress or a chain step yet. The random-split
sanity check works for both.

## Using patterns

When the file has aligned [patterns](patterns.md), the dialog shows **Use
patterns** with a checklist. Each selected pattern is tested on the raw traces
with its own shifts, and the results are joined side by side in one tab with
labelled bands. Calc TH uses all samples of all patterns.

## Live progress

With **Show intermediate results while it runs** ticked (the default), a
*Live t-test* tab opens as soon as you click **Run t-test**. While the job runs
it shows:

- **The t-curve so far,** recomputed every *N* traces (**Update every**, and at
  most a few times per second). The previous three snapshots are drawn faded
  behind the current one, so you can watch real leakage peaks grow while noise
  stays put. Overlays switch off automatically for traces longer than 500,000
  samples, to save memory.
- **max |t| vs traces processed,** a small plot under the controls. It is the
  classic "traces to disclosure" view, and the status line notes when |t| first
  went over the threshold.
- **Progress:** traces done, traces per second, time remaining, the number of
  traces per group, and how many samples are currently over the threshold.

The controls:

| Button | Effect |
|---|---|
| **Pause / Resume** | Hold the run between batches. |
| **Stop & Keep Result** | End now and open the full result tab for the traces processed so far. |
| **Cancel** | Abort and discard. |

When the run ends, the normal result tab described below opens next to the
live tab, which keeps the history. The live tab can be closed at any time; the
job carries on.

!!! note "Random trace order"
    **Random trace order** (on by default) processes the traces in a fixed
    pseudo-random order. If a file stores all of one group first and then the
    other, file order would make early snapshots lopsided, or impossible until
    the second group starts. The final result is the same in either order,
    apart from floating-point rounding in the last digits.

!!! note "Memory"
    A run needs about 32 bytes per sample of the result (four running sums)
    plus one trace buffer per worker thread (at most 8), and 20 bytes per
    sample more for 2nd order. Full 33M-sample traces take about 2–3 GB; a
    *Window Resample* in the pipeline or a smaller sample range cuts that
    down. The dialog asks before a run that needs more than 2 GB.

!!! warning "The first crossing is only indicative"
    Looking at the curve after every update and stopping when it crosses 4.5
    is repeated testing, which raises the false-positive rate. Treat the first
    crossing as a hint, and judge the final result with **Calc TH…**.

## Result tab

The result tab has a single row of controls; pan, zoom, measure and amplitude
come from the main toolbar, as for any tab.

- **Threshold ±**: adjustable threshold line (orange dashed). The y axis
  always reaches the line, so a curve that stays below it shows how far
  below; changing the threshold rescales the axis to match.
- **One-sided**: show only the positive threshold (for abs-preprocessed signals)
- **Calc TH…** — significance-threshold calculator. The per-sample level for an overall type-I error rate α over `n_L` samples uses the **Šidák** correction `α_TH = 1 − (1 − α)^(1/n_L)`, and the threshold is `TH = CDF_t⁻¹(1 − α_TH/2, ν̂)` with Welch–Satterthwaite degrees of freedom computed from the trace data. The dialog reports both the median and approximate ν̂. Follows Zhang, Ding, Durvaux, Standaert & Fei, *Towards Sound and Optimal Leakage Detection Procedure* (IACR ePrint 2017/287, EuroS&P 2018)
- **Cut**: drag across the plot to cut a region out of the exported result
- **Trim ▾**: exclude a number of samples at the start or end; the exported length is shown next to it while trimmed
- **Style…**: plot title, line width, trace colour, dark/light theme
- **Export ▾**: figure (PDF / SVG / PNG — see [Figures](figures.md)), copy figure, curve as `.npz`, or curve as TRS

**File → Load Result → t-test Curve (NPY)…** — load a pre-computed 1-D `float32` t-statistic vector (`.npy`), or the `.npz` exported above (`tstat.npy` with its `df.npy`). It opens in the same result tab as a computed t-test. Without `df.npy`, **Calc TH…** asks for the two group sizes and approximates ν̂ from them.

![T-test result and PDF export](../ttest_export.gif)
