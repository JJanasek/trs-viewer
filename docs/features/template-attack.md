# Template attacks (trs-cli)

Profiled template attacks run from the command line, in **`trs-cli ta`**
([CLI reference](../cli.md)). They read traces the same way the GUI does: the
same files and labels (`traces.npy` with `labels.npz`, `.trs`, `.trslist`,
several capture folders as one set), the pipeline from a [Chain](chain.md)
file, and alignment shifts from the GUI's **Export Shifts**. Align in the GUI,
where you can see the result; the CLI applies it.

```bash
trs-cli info CAPTURE                     # which labels the traces carry
trs-cli ta poi      CAPTURE --target lam:bits --method snr,sost --out poi.npz
trs-cli ta profile  CAPTURE --traces 0:1500 --target lam:bits --window 30000:48000 \
                    --poi sost --k 10 --min-dist 3 --model lam.npz
trs-cli ta attack   CAPTURE --traces 1500: --model lam.npz --out post.npz
trs-cli ta evaluate --posteriors post.npz --report report.json
```

## Targets

A target spec says what to classify: `source[selection]:kind`. One spec can
give many variables. Several `--target` options are fitted together, in the
same passes over the traces.

| Spec | Variables | Classes | Prior |
|---|---|---|---|
| `lam:bits`, `lam[0:4]:bits` | one per bit, `lam.b0`, … | 2 | uniform |
| `lam[7]:bits[5]`, `lam[7]:bits[0:4]` | only those bits of each byte (0 = least significant): `lam.b61`; `lam.b56` … `lam.b59` | 2 | uniform |
| `lam[3]:byte` | one per byte | 256 | uniform |
| `lam[0]:low4` (`low1`–`low8`) | the byte's lowest K bits | 2^K | uniform |
| `lam:hw`, `lam[0:4]:hw32`, `x:hw16` | Hamming weight of a byte, or of a little-endian 32- or 16-bit word | 9 / 33 / 17 | binomial |
| `inputs[0:256]:value[-3328..3328]` | each element's value; class = value − lo | hi − lo + 1 | uniform |
| `data[16]:byte` | raw data bytes of a `.trs` without named labels | 256 | uniform |
| `python:classes.py` | whatever the script returns | the script's | uniform |

- **Bit numbering:** bit i of `lam:bits` is bit i % 32 of word i / 32 of
  NumPy's `lam.view('<u4')`.
- **Selection:** counts bytes of the label (elements, for `value`).
- **Missing labels:** a trace whose label is missing, or outside the `value`
  range, is left out.
- **Signed labels:** `value` reads signed and unsigned label types as they
  are stored (`uint8` 200 is 200, `int8` −56 is −56).
- **Names:** two targets that give a variable the same name are an error.
- **Words:** `hw32`/`hw16` selections must start on a word boundary.

### A window per target

Targets that leak in different parts of the trace each take their own
window, appended to the spec:

```bash
trs-cli ta profile --data capture/ --window 0:500000 \
    --target 's_prep[16]:bits@+36000:+104000' \
    --target 'itoh[16]:bits@+356000:+425000' ...
```

- `@+A:+B` counts raw samples from the `--window` start; `@A:B` (no `+`)
  from the trace start. A target without `@` keeps `--window`.
- The traces are read once, over the smallest range that covers every
  target's window; each variable's points (`poi`, `profile`) or tiles
  (`scan`) are only taken inside its own window. In `ta poi` output, scores
  outside it are NaN.
- The model records that covering range as its window, so `attack` and
  `crossfit` need nothing more.
- The window may end past `--window`, but not past the traces' end.
- Only with a pipeline that keeps the number of samples (filters, shifts),
  since the windows are given in raw samples.

With one `--window` for both targets above, the second one gets the first
one's points and reads chance. A typical sequence: `scan` finds the leaking
regions, each becomes its target's window, and `profile` or `crossfit` picks
the top-k points inside it. A list of windows per iteration is easier to
write with a short script that generates the options than as an option.

A Python target is a script with `get_classes(labels)`:
- `labels` is a dict of NumPy arrays by label name; for example,
  `labels["lam"]` is `(n, 32)` `uint8`.
- It returns `(n,)` or `(n, M)` integer classes.
- Optional globals: `n_classes` (an int, or a list with one per column) and
  `names` (a list of strings).

```python
import numpy as np
n_classes = 16
names = ["lam0_low4"]
def get_classes(labels):
    return (labels["lam"][:, 0] & 0xF).astype(np.int64)
```

## Method

### Pass 1: statistics and points of interest

Every trace is read once over `--window` (raw samples). For every class of
every variable, the count, sum and sum of squares of each sample are kept.
Binary variables keep only class 1; class 0 is the total minus class 1. Every
POI score comes from these statistics:

| Score | Definition |
|---|---|
| `snr` | variance of the class means over the mean class variance, weighted by class size |
| `sosd` | sum over class pairs of (μi − μj)² |
| `sost` | sum over class pairs of (μi − μj)² / (σi²/ni + σj²/nj) |
| `t` | Welch \|t\| (two classes only) |
| `corr` | \|Pearson\| of the sample with the class value (the HW, for HW targets) |
| `f` | ANOVA F |

- **Choosing points:** each variable gets `--k` points, best first, at least
  `--min-dist` samples apart.
- **Small classes:** classes with fewer than `--min-class-count` traces are
  ignored.
- **Adding traces later:** `ta poi --stats-out` saves the statistics, and
  `--stats-in` merges them with those of more traces (same targets, window and
  pipeline). A capture can be extended without reading the old traces again.

### Pass 2: templates

The traces are read again. At each variable's points, the class sums and the
scatter matrix are gathered.

**Dimension reduction (`--reduce`):**

| Option | What the template is built on |
|---|---|
| `samples` (default) | the points themselves |
| `pca` | the leading eigenvectors of the between-class scatter (Archambeau et al. 2006); `--dims` of them |
| `lda` | Fisher's discriminant, `Sb v = λ Sw v` (Standaert & Archambeau 2008); at most C − 1 dimensions |

For `pca` and `lda`, `--pre-k` points go in. The default is about 10 traces
per point, max(k, min(200, (n − C) / 10)); the value used is logged and saved
in the model. `--dims` is clamped to the number of trained classes − 1 (and
to the points), with a note.

**Templates:**
- **Covariance:** Gaussian, with one pooled within-class covariance shared by
  all classes (Choudary & Kuhn 2013). The log-likelihood is then linear in the
  trace, so scoring is fast and stable, normalised with log-sum-exp.
- **Regularisation:**
  - `--shrink oas` or `--shrink α` pulls the covariance towards a multiple of
    the identity. OAS follows Chen et al. 2010.
  - `--ridge r` adds r·tr/d to the diagonal.
- **Prior:** `--prior auto` is binomial for HW targets and uniform otherwise;
  `empirical` uses the profiling counts. The prior is added after the
  likelihood, so a temperature (see calibration) scales the evidence only:
  log p = (likelihood) / T + log prior, normalised.
- **Small classes (`--missing`):** with `shrink` (default), the mean of a class
  with fewer than `--min-class-count` traces is pulled towards the mean of all
  classes, (n·μc + κ·μ̄) / (n + κ) with κ = min-class-count; a class never seen
  gets μ̄. Every class keeps a finite probability, so one rare value can't make
  the truth impossible. `exclude` gives such classes probability 0 instead.
- **Variables that can't be templated:** for example, a bit that never
  changes. These are reported, and score as the uniform prior.

**Null control:** `--null-labels SEED` shuffles the labels before profiling.
Its evaluation should show chance accuracy and no information.

### Covariance: pooled or per class

By default every class of a variable shares one covariance (`--cov pooled`).
Scoring is then linear, and only the class means separate the classes:
first order. Where masking makes the means equal, such templates see
nothing.

`--cov per-class` gives each class its own covariance (quadratic
discriminant). Its diagonal holds class-dependent variances and its
off-diagonal class-dependent covariances of two points, so the template
also sees second-order leakage among its points, the same effect as a
centred-square or centred-product t-test, without searching pairs. Leakage
in two samples further apart than the points (or the scan's tile) needs a
pair search, such as the GUI's bivariate t-test with its lag sweep.

A covariance per class needs many traces per class: about 10 per point and
class at least. `--cov shrunk:ALPHA` blends each class's covariance with the
pooled one (ALPHA is the pooled one's weight; Friedman's regularised
discriminant analysis), which degrades gracefully instead. Classes with
fewer than `--min-class-count` traces use the pooled covariance. Both apply
`--shrink` to each class's covariance too. Linear models have one noise
covariance and refuse `--cov`.

The points are still chosen by a first-order score (`--poi`), which can't
see masked leakage; for that, give the points yourself with a narrow
`--window` and a small `--k`, or use `ta scan` without `--k`, where every
sample of the tile is a point.

### Linear (stochastic) model

`--model-kind linear` models each sample's mean as a linear function of the
value, E[x | v] = f(v)·β, with one noise covariance for all values
(Schindler, Lemke & Paar 2005):
- `--basis bits` (default): f(v) is 1 and the value's bits;
- `--basis hw`: f(v) is 1 and the value's Hamming weight.

The value is taken in two's complement, `--basis-bits N` bits wide. The
default is as wide as the values need (for signed HW, the label element's
width); give 16 to match a 16-bit register. Points are picked by R² of the
regression (`r2`). `--beta-ridge R` adds R to the regression's diagonal (not
the intercept) when traces are few for the basis.

The linear model needs targets with values: `bits`, `byte`, `lowK`, `value`.
HW and Python targets have classes without values and are refused.

Every class gets a template, including classes never seen in profiling, and
the fit needs far fewer traces than one template per class. That makes it
the choice for many classes, such as 256 byte values with a few thousand
traces, or 6657 signed coefficients. With few traces per class, class
templates are overconfident; the linear model isn't.

A model file stores β, not the means of every class, so it stays small.
HW templates over values, with the probability of each value following from
its HW, are `--basis hw` on a `value[...]` target.

## Calibration and cross-fitting

**Calibration:** `ta calibrate --posteriors val.npz --model m.npz --out m_cal.npz`
fits one temperature per variable (`--global`: one for all) on posteriors of
validation traces with known labels. It scales the likelihood only (the
prior stays), minimises the negative log-likelihood of the truth and writes
a copy of the model. Its posteriors
are then honest: classes given 90 % are right about 90 % of the time. The
validation traces must be separate from both the profiling and the attack
traces.

**Cross-fitting:** `ta crossfit` takes the profile options plus
`--folds K --out post.npz`. It profiles on all folds but one and attacks
that one, for every fold. The output has posteriors for every trace, each
from a model that never saw it, which is the honest training data for a
GNN or belief propagation. The folds' models are kept next to `--out`, and
the output's `fold` says which fold scored each trace. A variable counts as
templated only if every fold's model templated it.

## Scanning for the leaking windows

`ta scan` answers "where does it leak?" without guessing `--window`. It fits
a template on every tile of the window and scores each tile on held-out
traces:

```bash
trs-cli ta scan --data capture/ --require ok --target 'lam:hw' \
    --tile 200,1000,5000 --k 20 --min-dist 3 --min-class-count 20 \
    --out scan.npz --threads 2 --mem 1G
```

- **Tiles:** `--tile W` samples every `--stride S` (default W/2, so a leak on
  a tile border is still inside one tile). A list of sizes compares them on
  the same split: the right scale isn't known in advance.
- **Template points:** `--k N` uses each tile's N best points by `--poi`
  (default SNR, `--min-dist` apart), chosen on the fit traces only; that is
  what wide tiles need. `--k 0` (the default) uses every sample of the tile,
  which suits narrow tiles.
- **Split:** `--holdout 0.25` of the traces (with every label known), picked
  by a seeded shuffle (`--split-seed 1`), are only scored; the rest are only
  fitted on. The trace numbers of both are in the output, so a later
  profile can use the same split.
- **Score:** perceived information of the held-out traces (bits per trace),
  not accuracy: for HW targets accuracy is high even without leakage,
  because the middle class is the most common. Being held out, it doesn't
  favour bigger tiles or more points; they only win if their template
  generalises, so sizes can be compared.
- **Control:** the same templates fitted on shuffled labels
  (`--null-seed 1`, `off` to skip; with `--k`, the control also picks its
  points on the shuffled labels) and scored on the real ones. With many
  tiles the best one is partly luck; the control's best tile shows how much
  luck alone reaches, and the summary counts the tiles above it and above 0
  (a negative PI is worse than guessing from the prior). Confirm a
  find with `profile` + `attack` on traces the scan never saw.
- **Templates:** the same fit as `profile` (`--shrink` defaults to `oas`
  here; `--cov`, `--ridge`, `--prior`, `--min-class-count`, `--missing` as in
  profile). With `--cov per-class` and no `--k`, every tile's template sees
  second-order leakage between any two of its samples; this keeps a band of
  the covariance per class, so its memory grows with the number of classes. Rare classes, such as the extreme HW values of
  a 32-bit word, need `--min-class-count` around 20.
- **Target windows:** a target with its own window (`lam[0]:hw@+1000:+3000`)
  is only fitted on the tiles inside it; its other tiles are NaN.

The traces are read in blocks, never per tile. With `--k 0`, one pass over
the fit traces gives the class means and the covariance of every pair of
samples less than a tile apart (L × W numbers); every tile's covariance is a
block of it. With `--k`, a first pass gives the class statistics that pick
the points, and one more pass per batch of tiles gives their covariances.
Tiles are fitted and scored in batches that fit `--mem`, with one pass over
the held-out traces per batch. On 1,000 traces of 62,500 samples, 32 HW
targets at three tile sizes with `--k 20` fit in 1 GB with two threads.

## Evaluation

**Per variable**, `ta evaluate` reports, with the chance level beside it:
- accuracy, with a 95 % Wilson interval (chance 1/C)
- top-5 accuracy
- mean rank of the true class (ties count half; a NaN probability counts as
  the worst rank)
- `mean_log2_rank`: the mean of log₂(rank + 1), often called guessing
  entropy (chance about log₂C − 1.44 for large C, 6.58 bits for 256 classes)
- perceived information: H(prior) + the mean of log₂ p(true), in bits per
  trace

Variables without a template (they score as the prior) and traces the attack
couldn't read are left out. Top-K posteriors give the per-variable metrics
from the stored rank of the truth; group ranks need dense posteriors.

**Per group of variables** (`--groups`):
- `words`: each 32-bit word of a bit target
- `bytes`: each byte of a bit target
- `all`: every non-constant variable

For each trace, it reports the log₂ rank of the group's true value among all
its combinations. The rank is estimated by histogram convolution (Glowacz et
al. 2015), with bounds in the JSON report. Impossible classes (probability 0)
rank below every possible combination. `--groups none` skips groups.

## Files

All outputs are `.npz`. Each has a `meta` entry holding JSON, which you read
with `json.loads(z["meta"].tobytes())`.

| File | Contents |
|---|---|
| model | `pois`, `center`, `proj`, `cov`, `log_prior`, `count`, `temperature` per variable; with per-class covariances (model kind `gaussian_class_cov`) also `per_class` and `class_cov` (variables, classes, dims, dims); `means` for class templates, `beta` and `basis` for linear ones; `profile_traces`, the trace numbers it was fitted on. `meta` holds the targets, window, pipeline (as Chain steps), the shift file, and every setting. Loading checks the kind and the arrays' shapes. |
| posteriors (version 2) | `logp` (n, variables, classes) normalised natural logs; or `prob` (linear, for SCALib `set_evidence`); or `llr` (log p1/p0); or `topk:K` — `idx` (n, variables, K) int32 classes, most likely first, `logp` (n, variables, K) their float32 log-probabilities and `log_rest` (n, variables) the log of the rest. Always `truth` (−1 = unknown, or outside the model's classes), `truth_rank` and `truth_logp`, `valid` (0 = the trace couldn't be read; its rows are the prior), `traces`, `n_classes`, `log_prior` (the prior included in `logp`), `fitted`; crossfit adds `fold`. |
| poi | `score_<method>` (variables, samples), `pois_<method>` (variables, k) |
| statistics | per-class sums from pass 1, for `--stats-in` |
| scan | per tile size W: `starts_W` (tiles) first sample of each tile in the window; `pi_W`, `accuracy_W`, `mean_log2_rank_W` (variables, tiles), NaN where no template could be fitted; `null_pi_W` of the control; with `--k`, `points_W` (variables, tiles, k) the template's points. Also `fit_traces`, `test_traces`. `meta` holds the variables, the sizes and strides, k, window, pipeline, split and template settings. |

`attack` takes the window and pipeline from the model and checks:
- the window matches the model's (leave `--window` out);
- a model profiled on aligned traces gets `--shifts` for the attack traces
  (`--allow-unaligned` to skip);
- none of the traces were used to fit the model, when the files are the same
  (`--allow-overlap` to skip);
- the true classes come from labels with the model's variable names; values
  outside the model's classes are left unknown, with a warning.

Traces that can't be read, are cut off by a shift, or contain NaN/inf samples
are counted and reported per reason, in every command.

## Not yet

- **Per-target shifts:** each target window with its own shifts (one
  pattern per region). For now one `--shifts` (a CSV or `FILE#pattern`) for
  all targets.
- **Accumulating over traces for a fixed key:** rank vs. number of traces.
- **Masked or conditional templates.**
- **Whole-word enumeration** of a linear model over 2^32 values, like
  `exact_gauss32.c`.
