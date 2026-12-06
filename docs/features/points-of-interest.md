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
  before running).
- **Targets**, as trs-cli takes them, separated by spaces: `r_prep:bits`
  (every bit of the label), `r_prep[7]:bits` (one byte's bits),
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
  Timeline → **Show on active plot**), the instruction and the function call
  under each point. With the Instruction Timeline open, a click on a point
  also selects its instruction there (details, neighbours, **Pin**), and
  Left/Right on the plot then walk from it.
- **list:** *points*, or *instructions*: one row per instruction of the strip
  with the points that fall in it (neighbouring samples of one peak, the bits
  of one byte), by best score: the instruction, its call, the best score and
  variable, how many points, the variables (up to 4) and the best point's raw
  sample. Points between instructions share a "(no instruction)" row. Needs
  the strip, with the result's samples the trace's raw samples.
- **Copy** puts the table on the clipboard, tab-separated, for notes or a
  spreadsheet; **Save CSV…** writes it as CSV.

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
  statistics file takes its class values (for CORR) from it.

The panel scores in the background; the table lists the first 500 points.
Statistics of a variable with fewer than two classes of enough traces (a
constant bit) aren't scored, and the panel says which.
