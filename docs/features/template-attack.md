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

For `pca` and `lda`, `--pre-k` points go in. The default is
max(k, min(100, n / (4C))).

**Templates:**
- **Covariance:** Gaussian, with one pooled within-class covariance shared by
  all classes (Choudary & Kuhn 2013). The log-likelihood is then linear in the
  trace, so scoring is fast and stable, normalised with log-sum-exp.
- **Regularisation:**
  - `--shrink oas` or `--shrink α` pulls the covariance towards a multiple of
    the identity. OAS follows Chen et al. 2010.
  - `--ridge r` adds r·tr/d to the diagonal.
- **Prior:** `--prior auto` is binomial for HW targets and uniform otherwise.
- **Small classes:** classes with fewer than `--min-class-count` traces get no
  template.
- **Variables that can't be templated:** for example, a bit that never
  changes. These are reported, and score as the uniform prior.

**Null control:** `--null-labels SEED` shuffles the labels before profiling.
Its evaluation should show chance accuracy and no information.

## Evaluation

**Per variable**, `ta evaluate` reports:
- accuracy, with a 95 % Wilson interval
- top-5 accuracy
- mean rank of the true class (ties count half)
- guessing entropy: the mean of log₂(rank + 1)
- perceived information: H(prior) + the mean of log₂ p(true), in bits per
  trace

**Per group of variables** (`--groups`):
- `words`: each 32-bit word of a bit target
- `bytes`: each byte of a bit target
- `all`: every non-constant variable

For each trace, it reports the log₂ rank of the group's true value among all
its combinations. The rank is estimated by histogram convolution (Glowacz et
al. 2015), with bounds in the JSON report.

## Files

All outputs are `.npz`. Each has a `meta` entry holding JSON, which you read
with `json.loads(z["meta"].tobytes())`.

| File | Contents |
|---|---|
| model | `pois`, `center`, `proj`, `means`, `cov`, `log_prior`, `count` per variable. `meta` holds the targets, window, pipeline (as Chain steps), whether shifts were used, and every setting. |
| posteriors | `logp` (n, variables, classes) normalised natural logs; or `prob` (linear, for SCALib `set_evidence`); or `llr` (log p1/p0). Always `truth` (−1 = unknown), `traces`, `log_prior`. |
| poi | `score_<method>` (variables, samples), `pois_<method>` (variables, k) |
| statistics | per-class sums from pass 1, for `--stats-in` |

`attack` takes the window and pipeline from the model. Give the attack traces'
own `--shifts`.
