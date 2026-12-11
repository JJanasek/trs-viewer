# Points of interest

**Analyze → Points of Interest (SNR, SOST)…**

Where in the trace each label variable leaks, and which samples a template
attack would use. It computes the same class statistics as
[`trs-cli ta poi`](../cli.md) (one pass over the traces), so any score method,
the number of points and their spacing can be changed afterwards without
reading the traces again.

## Running it

- **Traces / Samples** and the tab's alignment as in the other analyses; the
  tab's pipeline is applied. Ticking the alignment fills in the sample range
  every aligned trace has (wider, the shifted traces run past their ends and
  are left out). A tiled alignment isn't offered. **Use the visible samples** takes the plot's
  zoom: statistics need two numbers per class and sample, so a whole 1.4 M
  sample trace with many variables is large (the memory needed is asked
  before running; it is worked out from the tab's header, and for a file read
  whole, such as an .npz, it includes the second copy the computation opens).
  **Draw on plot →** sets the range by dragging it on the main plot.
  **Timeline iterations from … to … → Use** (shown when the plot has an
  [instruction timeline](instruction-timeline.md) with *Iterations of* set)
  takes the samples of those iterations instead, with the timeline's value
  lag, so only, say, one ladder step is scored rather than the whole trace.
- **Targets**, as trs-cli takes them, separated by spaces: `r_prep:bits`
  (every bit of the label), `r_prep[7]:bits` (one byte's bits), `r_prep[7]:bits[5]` (bit 5 of byte 7,
  i.e. `r_prep.b61`; `bits[0:4]` for bits 0–3; the **Add** row's bits box),
  `itoh64[0]:byte`, `itoh64[0:4]:hw32`, `key[0]:low4`, `data[3]:hw`. Pick a
  label, a byte (or all) and a kind and press **Add**, or type them. `SPEC@+A:+B` keeps a
  target's points in raw samples [A, B) of the window (no pipeline then).
- **Only where:** leaves out traces whose label is 0 (a capture's `ok`).

## The result

A result tab with the score curve and a **Points** panel (the **Points…**
button reopens it):

- **Score:** SNR, SOST (sum of squared pairwise t), SOSD (sum of squared
  differences of class means), T (Welch, two classes only), CORR
  (|correlation| with the class value) or F (ANOVA); for one variable, or the
  best of all variables at each sample.
- **Points:** the `k` highest scores per variable, at least the minimum
  distance apart, with classes of fewer traces than the minimum left out.
  The strongest are marked on the plot; the table lists them all, by score,
  with each one's rank within its variable. Click one to go to it.
- **instruction** and **function** columns: with the
  [instruction strip](instruction-timeline.md) on this tab (Instruction
  Timeline → **Move strip to active tab**), the instruction and the function call
  under each point. With the Instruction Timeline open, a click on a point
  also selects its instruction there (details, neighbours, **Pin**), and
  Left/Right on the plot then walk from it.
- **list:** *points*, *instructions* or *code locations* (see
  [Code locations](#code-locations)). *instructions*: one row per instruction of the strip
  with the points that fall in it (neighbouring samples of one peak, the bits
  of one byte), by best score: the instruction, its call, the best score and
  variable, how many points, the variables (up to 4) and the best point's raw
  sample. Points between instructions share a "(no instruction)" row. Needs
  the strip, with the result's samples the trace's raw samples. With a
  timeline emulated with `--dep-bits`, a **key dep** column says what flipping
  a key bit changed in the instruction (*value*, *addr*, *control*; *–* when
  it was compared and nothing changed; empty when it was not compared because
  it ran outside the flipped bits' iterations; see
  [Key-bit dependency](instruction-timeline.md#key-bit-dependency)).
- **Copy** puts the table on the clipboard, tab-separated, for notes or a
  spreadsheet; **Save CSV…** writes it as CSV.

### Code locations

*instructions* makes one row per executed instruction, so the same `ldr` in
the ladder steps of bits 62, 61 and 60 shows as three unrelated rows. *code
locations* folds them: one row per address, or per source line when the
Instruction Timeline ranks by **Source line**, across all iterations (the
iterations are those of **Iterations of** in the Instruction Timeline). It
needs the strip as *instructions* does, from this version of the Instruction
Timeline (an older strip has no code locations; the item is greyed out).

- **code location** (file:line and the instruction, or the address and the
  instruction), **function**, **best score**, **best variable**, and
  **variables**: up to 6, each with its best score here.
- One column per iteration when there are at most 8, headed **bit N** (the
  scalar bit that iteration works on, from the timeline's or the capture's
  iterations; **#k** when they don't say): that iteration's best point here
  and its variable. Bold when the variable is that iteration's own bit
  (`r_prep.b61` in the bit 61 column). Click the cell to go to that point,
  and to that iteration's run in the Instruction Timeline.
- **own/other**: the points of bit variables (names ending in `.bN`, as
  `:bits` targets make them) in the iteration working on that bit / in an
  iteration working on another bit. Empty when neither can be said.
- A row whose best points per iteration all belong to another iteration's bit
  gets an amber mark and the tooltip "Peaks outside its own iteration: state
  carried over or misaligned": the variable leaks later, through state
  carried into a following iteration (or the timeline is off by an
  iteration), not where it is processed.
- **raw sample** of the best point. Points between instructions share a
  "(no instruction)" row.

The Instruction Timeline's own ranking sees only the plot's first curve (the
best of all variables), so it can say where something leaks but not which
variable; this list joins the two.

## Files shared with trs-cli

- **Save points (poi.npz)** writes what `ta poi --out` writes, for the
  method shown: `score_<m>` (variables × samples), `pois_<m>` (variables ×
  k) and `meta`, with each variable's window.
- **Save statistics** writes what `ta poi --stats-out` writes;
  `ta poi --stats-in` merges it with more traces when the variables, the
  window and the shifts are the same (the shifts are compared by their
  values, so the tab's alignment and its Export Shifts file match). Made with
  a pipeline on the tab, it doesn't merge: the CLI can't check the stages.
- **Load Result → trs-cli Points / Statistics (.npz)…** opens either file. A
  statistics file scores every method; a poi.npz only has the scores of the
  methods it was written with. With the capture it came from open, a
  statistics file takes its class values (for CORR) from it. A statistics
  file whose arrays don't fit together (a truncated copy, or one edited by
  hand) or that lacks one (from an older trs-cli) is refused with the
  array that is wrong or missing; save it again with
  `trs-cli ta poi --stats-out` or the panel's Save statistics.

- **Load Result → trs-cli Template Model Weights (.npz)…** opens a model from
  `trs-cli ta profile` (`--reduce samples|pca|lda`). PCA and LDA work on
  covariances between samples, so they run after a POI method (`--pre-k`)
  has picked a few hundred points, not on whole traces. A component is a
  weighted sum of those points and has no single time; the tab puts it back
  on the sample axis: per variable, each point's weight is the length of its
  row of the projection, scaled to that variable's largest (1). The toolbar
  picks a variable (its points are marked, largest first) or the largest
  weight of any variable. With the model's window in raw samples (no
  pipeline that moves samples), the instruction timeline on that tab names
  the instructions each template draws on.

The panel scores in the background; the table lists the first 500 points.
Statistics of a variable with fewer than two classes of enough traces (a
constant bit) aren't scored, and the panel says which.
