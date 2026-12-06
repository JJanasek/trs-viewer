# Instruction timeline

**Analyze → Instruction Timeline…**

Shows which firmware instruction ran at each sample, as a strip under the
active plot: a thin row of function calls on top of a row of single
instructions, at any zoom. Over a t-test, SNR or TA score curve, it answers
"which instruction leaks here", and colours the strip by how much each
instruction leaks.

The timeline comes from sca-sim-trace, which runs the
device's own ELF on an emulated Cortex-M core and records every instruction
with its clock cycles, function and source line.

## Getting a timeline

**From a capture folder:** when the open file sits in a capture folder of the
sca25519 firmware (pico_capture: `traces.npy`, `labels.npz`, `meta.json`), the
dialog fills itself in: the function (`crypto_scalarmult_curve25519`, or
`crypto_scalarmult_base_curve25519` for a base-point capture), its arguments,
Window = `gate` (`call` for the `full` region), **Cycle 0 at sample** = the
presamples plus the **Trigger latency** (below), and the sample rate.

The arguments are `--capture <folder>`: the emulator then **replays one
captured trace exactly** (the first one marked ok; pick another with
**Replay trace**, which keeps `--trace N` in the arguments in step). It seeds the device PRNG with `dev_seed`, commits the key the
capture host drew (regenerated from `host_seed` with the host's
`x25519_host.py`, found above the ELF, or in `SCASIM_HOST_DIR`), and runs
the N scalar multiplications before trace N, because key update and the PRNG
advance on every run (about 3 s each; at most 64 unless `--max-replay`). A
`capture_static.py` capture is replayed in the host's own order: `dev_seed`
(with `--reseed never` or `once`), the key, the public-key check run of the
base point when the key is the host's, then per trace its key, point and,
with `--reseed increment` or `constant`, its own seed. Only a capture with
`--key random` and a seed per trace replays trace N alone, because every
trace then commits a fresh key and reseeds. A trace the capture skipped
or never recorded (its `point` row all zeros and not ok) can't be replayed
itself ("trace N was not recorded"), and neither can a trace at or past
`n_captured` in `meta.json`. Skipped traces before the replayed one no longer
stop the replay: their point is filled in with the host's regenerated draw
(random points), the first recorded point (`--point fixed`) or the base
point (`--point base`), and one note lists the filled traces. With random
points and no `x25519_host.py` found, the replay refuses instead. It
then compares what the firmware recorded in `g_sca_labels` (`s_eff`, `s_prep`,
`itoh`, `r_prep`, `itoh64`, `lambda`, …) with the trace's row in `labels.npz`
(a capture may store lambda as `lam`; both names are checked, and labels
saved as wider words, such as `uint32`, are compared as their little-endian
bytes). The
status says "Trace 0 replayed: the firmware's labels match the capture's";
when they don't, a warning names the labels that differ, because the
emulated code may then not be what the device ran. On the stock ladder64
capture, traces 0 and 2 match in every label. With an older sca-sim-trace
(no `scasim/replay.py`) the arguments are trace 0's `point` as `--buf` and
`--set` for the trigger region and iterations, with the emulator's own key
and PRNG state. The ELF is the one whose
loaded bytes equal the firmware `.hex` found in or up to two folders above
the capture, looked for beside the current ELF and the `.hex`; it is checked
by content, so the file names don't have to agree. With several firmware
files there and no `firmware_hex` in `meta.json`, none is guessed: pick the
ELF. **Capture** picks another
folder (with a result tab active, the last one stays), **Fill in** fills it in
again; a capture you switch to doesn't overwrite arguments you edited until
you press it. Fill in does not set the **Clock** (meta.json has none): check
it matches the device (7.37 MHz is the CW308 default) before you rely on the
placement. Then set the sca-sim-trace folder once and **Emulate**.

**From the ELF, in the dialog:**
1. Set the **sca-sim-trace** folder once (or `SCASIM_DIR`). Python defaults
   to its `.venv/bin/python`.
2. **Firmware ELF:** the file the device runs. Its functions fill the
   **Function** list.
3. **Function** and its **Arguments**: `--arg INT` for a register value,
   `--buf N` (N zero bytes) or `--buf HEX` for a buffer whose address is
   passed. Code whose timing depends on the data needs the attacked input.
4. **Target** (`auto` picks the board from the ELF's load address;
   `sam4s-refill` is `sam4s` plus the pipeline refill on every return, see
   **Cycle model** under [Placing it on the samples](#placing-it-on-the-samples)) and **Window**: `trigger` keeps only what runs while the firmware's trigger is
   high, `call` the whole call.
5. **Emulate.** The timeline is written to the cache folder and shown. Its
   file name includes a hash of the arguments, window and target, so two
   captures, two traces (`--capture`, `--trace` are in the arguments) or
   other iterations keep their own file. While it runs, the
   status shows the emulator's latest progress line and the button is
   **Stop** (a window that never closes can run for many minutes). An
   emulator killed by the system, usually for running out of memory, is
   reported as such: emulate a smaller window (a gate, fewer iterations) or
   add a lower `--max-rows` to the arguments.

**From a file:** `python -m scasim.timeline fw.elf FUNCTION --buf 32 ... --out
x.timeline.csv` (or `python -m scasim.api ... --timeline x.timeline.csv`),
then **Open…**.

**Is it the right timeline?** The file's header says what it was emulated
from, and the dialog compares it with what is set up now. A red line under
the status names what differs, with the full list in its tooltip:

- another build of the firmware (the ELF's SHA-256 differs);
- another function, other `--set` values (e.g. `g_sca_trig_first: timeline
  61, here 62`) or other arguments (`--buf 32` and 64 zeros count as equal);
- Window = `gate` on one side only;
- the pipeline refill on returns on one side only (the timeline's
  `cycle_flags` against the **Target**, or `--refill` in the arguments);
- a replayed trace of another capture folder, or another `--trace`, or a
  replay whose labels didn't match the capture's;
- a file cut short (fewer rows than it was written with);
- with a [key-bit dependency](#key-bit-dependency) column: a key bit that
  changes the control flow (`Control flow depends on key bit 61 from row
  4210: not constant-time.`), or a flip that found nothing to patch, whose
  column then says nothing;
- a timeline that runs past the end of the plot, or starts before sample 0:
  a wrong region, iterations or clock. Only checked when the plot's x axis is
  in raw samples.

With a warning the button reads **Emulate again**: one click makes a matching
timeline. Files without these header fields are not checked.

The strip needs to know which raw sample the tab's first point is. The trace
tab, Average, t-test (also after **Trim**, which moves the start by the
samples it leaves out), SNR, static SNR, CPA curves, bit-scan curves, FFT,
POI and an aligned preview (Use Alignment for This Dataset) say so. Where it
isn't known (a pipeline that resamples, joined patterns, a curve with a cut,
an older result) a standing orange line under the status says so: the strip
is then placed as if the first point were sample 0, and may be shifted by the
start of the analysed window.

## Placing it on the samples

`sample = origin + R × cycle`, with `R` = sample rate / clock. The sample rate
is taken from the plot's file when it has a sample interval; set the
**Clock** of the device and **Cycle 0 at sample** (the code usually starts
some cycles after the trigger).

In a trigger or gate window, cycle 0 is the first instruction after the store
that raises the trigger, and neither trigger store is a row (the meta says
`"strict_window":true`). So with a capture, **Cycle 0 at sample** is the
presamples, with no correction of a cycle in the emulator. Timelines made before 2026-12 (no
`strict_window` in the meta) started a cycle early and held the lowering
store: emulate them again rather than reuse their anchors.
`--legacy-window` still gives the old edges.

**Trigger latency** (cycles, default 0) is the latency between the firmware
raising the trigger pin and the scope's trigger. Filling in a capture puts
cycle 0 at `presamples + latency × R`; changing it moves **Cycle 0 at
sample** (and the anchors with it) by the difference. It is kept with the
alignment of each capture (old saved alignments have none: 0), and the last
value used is the start for a new capture. On the **CW308 SAM4S** about **15
cycles** were measured: with 0, cycle 0 lands about 14 to 15 cycles early,
and so does every iteration Fit iterations pins (see below), since the
matching can't see an offset common to all of them. Set it to 15 there.

**Region `full`: the call starts after the trigger.** In every other region
the crypto code raises the trigger itself, so cycle 0 is the first
instruction after it. In `full` the trigger rises in `cmd_go`, which then
reconfigures the pin, tests the point flag and makes the call: the emulated
call (Window = `call`, cycle 0 at its entry) starts **about 75 cycles** (some
6,400 samples at 84.87 samples/cycle) after the trigger edge on the CW308
SAM4S build (about 257 on an `-O0` build). A replay (`--capture`) measures
this lead-in on the same ELF and target (sca-sim-trace runs `cmd_go` with
the call stubbed out and counts the cycles from the trigger to the entry)
and writes it to the timeline's meta (`lead_in`). When that timeline loads,
**Cycle 0 at sample** moves later by it (on top of the trigger latency), and
the status says how many cycles. Loading a timeline without one moves it
back. A restored alignment already has the lead-in in its cycle 0 and is
left as saved. Timelines from an older emulator have no `lead_in`: add the
lead-in to **Trigger latency** by hand, or pin an anchor. The capture
status line says this when it fills in a `full` capture.

The emulator's timing is close but not exact: on long windows it runs a few
percent short of the device. **Anchors** correct it: select an instruction
(click it on the strip), then **Pin selected here** at a typed sample, or
**Pin selected to P1** at the point marked with the Measure tool. Between two
anchors the timeline is stretched to fit; beyond them it keeps the slope of
the nearest pair. Changing **Cycle 0 at sample** moves the anchors with it.
**Clear** removes them all. Repeated code (loop iterations, found with
[Patterns](patterns.md) or [cross-correlation](xcorr.md)) makes good anchors.

**Cycle model.** By default (`sam4s`) a return by `pop {..,pc}` or `ldr pc` is
charged no pipeline refill, while the SAM4S pays about 2 cycles for each:
most of the model's ~1.2 % drift against the device on the ladder (about 58
to 60 cycles per iteration). **Target** `sam4s-refill` (or `--refill` in the
arguments, for any target) charges it. It is opt-in so timelines and anchors
fitted under the old model stay valid; the timeline's meta records which
model ran (`cycle_flags`).

**Fit iterations** pins the later iterations for you. The device runs the
same constant-time code in each iteration, so a mean trace repeats: the
first iteration's stretch of it (800 cycles from the start of the function in
**Iterations of**, below) is looked for near each later iteration, by
normalised cross-correlation, first on block means of about 4 samples a
cycle, then at full resolution. The iterations are fitted in order, each
predicted from the mapping with the ones already found pinned, and searched
within ±5 % of its distance from the last one found (never as far as half
an iteration, so a neighbouring iteration is not in the window). A capture
of all 255 ladder iterations no longer loses those after about the 20th to
their neighbours. A match with NCC ≥ 0.6
that is at least 0.1 better than anywhere else in the window (outside its
own peak) is pinned, and one with nothing else in the window to compare with
isn't; the
status says how much slower (or faster) the device runs and the effective R,
and lists the iterations not found. **Undo fit** puts the anchors back; it
is dropped when another timeline is loaded, the capture changes or the
anchors are cleared, so it never brings one timeline's anchors to another.

- **on** the mean of the first 64 traces of the active trace tab (read one
  trace at a time, as a job; kept for the next fit), or this tab's curve when
  it is an average. Not a t-test or SNR curve: those don't repeat.
- Iteration 0 is placed too, not left where the mapping puts it. The matches
  only give the later iterations relative to iteration 0 (its own stretch is
  the template), so it is put where cycle 0 (or the last anchor before it)
  reaches at the fitted rate: as if the device ran that much slower or faster
  from there on. All the fits move with it, and the status says how far it
  moved. An anchor on iteration 0 keeps it where it is (so fitting again
  doesn't move it; pin it by hand if the code before it drifts differently).
  An offset common to everything, such as the trigger latency, can't be seen
  this way: set **Trigger latency** (or Cycle 0 at sample) first.

A check of the same matching on the stock ladder64 capture (62 to 60), done
outside the app, found both later iterations with the same effective R (85.78
against the nominal 84.80): the device runs about 1.2 % slower than the cycle
model.

The ranking and the colours score whatever curve the plot shows. On an
average tab that is the signal itself, not a leak: every busy instruction
looks hot there; use a t-test, SNR or POI tab for leakage.

**The alignment is kept.** Clock, sample rate, cycle 0, the trigger latency and the anchors are
saved per capture folder and timeline (the ELF's hash, function, arguments,
cycle model and length; also the cycle-model flags when the refill on
returns is on, so an alignment fitted under one model is not restored for
the other) in the cache folder (`timelines/mappings.json`, the
200 most recent), and restored when the same timeline is loaded for the same
capture: after a restart, a re-emulation with the same arguments, or a
capture filled in again. The status says so ("Restored the alignment (3
anchors, saved …)"). A capture without a saved alignment starts without
anchors. Switching the capture (the active tab's file in another capture
folder, **Capture**, or a folder typed in the box) first saves a pending
change to the old capture's alignment, then drops its anchors and restores
the new capture's own alignment, also when its arguments are not filled in
yet: the old capture's anchors are never saved under the new one.

## Reading it

- **The strip** has two rows: the function calls (`fe_mul #37`) on top, the
  instructions below. Zoomed out, each pixel of a row shows the span at its
  middle (or, coloured by |value|, the hottest span in it), and a click on
  the instruction row still picks an instruction. Hover and click pick the
  span the pixel shows, so coloured by |value| they pick the hottest one.
- Hover the strip for an instruction's operands, address, function and call,
  cycles, samples and source line (and its max |value| when coloured by it).
  In a timeline emulated with `--inline` (add it to the **Arguments**), code
  the compiler inlined says which function it came from ("inlined from
  fe25519_add"), here and in the selection line.
  The span under the pointer is shaded faintly across the plot, so you see
  which part of the curve holds its values, and the pointer becomes a hand.
  Click an instruction to highlight it across the plot, or a call to zoom in
  on it. Both bands on the plot sit **Lag** cycles after the instruction
  (where its values show, and where the ranking takes them from), so the
  peak that ranked a row is inside its band; on the strip the outline stays
  on the instruction itself.
- **Keys** (with an instruction selected and the plot focused, as after a
  click on the strip): **Left/Right** step to the previous or next
  instruction, keeping it in view; **Shift+Left/Right** to the previous or
  next call, zoomed to; **Alt+Left/Right** to the same code in the previous
  or next iteration (the same address, or the same source line with *Rank
  by: Source line*; when it runs several times in an iteration, the k-th
  run goes to the k-th). Where there is none, the status line says so. In
  the ranking table the arrow keys walk the rows, selecting each, and
  Left/Right walk a row's iteration cells.
- **Colour:** *kind* colours instructions by multiply, load, store, branch
  and ALU, and calls by function. *|value|* (the default) colours each
  instruction by the largest |value| of the plot's main curve credited to
  it (the same scores as the ranking below), and each call by its hottest
  instruction: dim grey under **Above**, then amber through red to magenta
  at the largest value. A one-cycle leak stays visible zoomed out, because a
  pixel shows the hottest instruction in it, and hovering or clicking that
  pixel picks it. On a raw trace tab (no result
  curve) the strip keeps the kind colours; set **Above** to the method's
  scale (4.5 for a t-test, lower for SNR).
- On a result tab, the table ranks code by the largest |value| of the plot's
  main curve: its first curve, except on a live t-test tab showing earlier
  snapshots, where it is the current one, not the faded overlays (the line above the table says so; on a raw trace tab it says
  why the table is empty). Each sample is credited to exactly one instruction: the one
  that ran **Lag** cycles before it (default 1: a value shows a little after
  it is produced). A wrong lag points at a neighbour rather than smearing
  over two, so check the neighbours shown with the selection.
- **Rank by:** *Each run* lists every executed instruction on its own;
  *Address (PC)*, *Source line* and *Function* put the runs of the same code
  together (rows without a source line fall back to their address; a
  timeline without addresses ranks each run). In a window of several ladder
  iterations, one leaking `ldr` is then one row, with its best |value| in
  each iteration as a column (up to 8), labelled by key bit (`bit 62`,
  `bit 61`, `bit 60`, from the iterations the timeline was emulated with).
  A leak seen in every iteration is real; one seen in a single iteration is
  probably noise or misalignment. With *Each run*, a row's value is in its
  own iteration's column only.
- **best run / median iteration / worst iteration** (next to Rank by): what
  the grouped rows are sorted by. *best run* sorts by the largest value, so
  a one-off spike or a badly fitted iteration can come first. *median
  iteration* and *worst iteration* sort by the median or the smallest of
  each iteration's best value, which puts a leak seen in every iteration
  ahead of one that comes and goes; the score column then shows that value
  (its tooltip the best run). Code that runs outside the iterations keeps
  its best. With two or more iterations (up to 1024), an **iterations
  above** column counts the iterations whose best value is at or over
  **Above** out of those the code ran in, in bold when it is all of them.
- **Above** (4.5 for a t-test) marks the iteration values at or over it in
  bold red, and **runs above** counts the runs at or over it out of those
  scored.
- **Iterations of:** the function called once per iteration, which splits the
  timeline into iterations. It is guessed as the function called exactly as
  many times as there are iterations whose calls cover the most cycles
  (`curve25519_ladderstep` for 62 to 60). In a gated window, which opens
  where an iteration starts, each iteration also takes the code before that
  function (the masking cswap before the ladder step): the boundaries sit as
  far before each call as the window's start is before the first, moved on to
  where the next call begins. A timeline from a newer sca-sim-trace that
  marked one function (a `--capture` replay, or `--mark` with
  `g_sca_trig_first`/`last` set) says exactly where each iteration starts
  (meta `iterations`: key bit, row and cycle of the loop instruction just
  after the trigger check, the same one in every iteration). With that
  function picked, those are the boundaries instead of the estimate, and it
  is the one guessed. The marks (meta `marks`, the function's entries, about
  1300 cycles into each ladder iteration) are still written for older viewers.
  Heads that don't fit the rows are ignored. The strip carries these iterations, and each
  instruction's address (or source line, ranking by **Source line**), to the
  Points of Interest panel's
  [code locations](points-of-interest.md#code-locations) list, which says
  which variable leaks at each location in each iteration.
- A click on a row shows its best run; the raw sample column is where that
  maximum is. A click on an iteration's cell (`bit 61`) shows the run in
  that iteration instead. **Copy** (or right-click → **Copy table**) copies the table as
  tab-separated text for notes or a spreadsheet; **Save CSV…** writes it.
- **Move strip to active tab** moves the strip to another tab: after making
  a t-test, SNR or POI tab, this is the step that turns the ranking on.
  **Remove strip** takes it off.
- **Export Figure… / Copy Figure** on a plot with the strip include it: the
  calls and instructions in view, coloured and labelled as on screen, in a
  band between the axes and the tick labels. A row with more spans than the
  figure has columns (instructions, zoomed out) is left out; zoom in to get
  it.

## Key-bit dependency

Add `--dep-bits auto` to the **Arguments** of a replayed capture
(`--capture`, region `ladder` or `ladder64`) and the emulator replays the
trace again once per recorded iteration, with that iteration's ladder bit
flipped, and compares each run with the normal one. `--dep-bits 61` or
`62-61` picks bits. The flip patches the bit sequence that drives the cswap
(`s_prep`, or `r_prep` for the 65-bit ladder) and bit + 1 of its Itoh copy
(`itoh_sh`, `itoh64_sh`), at the moment the firmware stores it, before the
ladder. It is the ladder's bit that flips, not the raw key bit.

**Cost:** each bit is a whole replay. That is cheap for a capture with a seed
per trace (one run each), but a sequential capture replays every earlier run
again (about 3 s each, per bit). `auto` takes the recorded iterations, which
in a gated window is usually 1-4. Without `--dep-bits` the file is the same as before.

Each row then says how it changed when a bit flipped: a **value** (an
operand, result or bus value differs), an **address** (a memory address
differs), or the **control flow** (the two runs part there: the last
instruction both ran, the branch whose outcome differed). The emulator
compares only the rows of the flipped bit's own iteration: after its cswap
the whole ladder state differs, so every later row would differ. Control
flow is marked wherever it happens, and stops the comparison.

Where it shows:

- **Strip:** a 2 px underline on the instruction row: blue for a value,
  magenta for an address, orange for control flow. Zoomed out, a pixel shows
  the strongest in it. Exported figures carry the underline too. The tooltip
  and the selection's details say `depends on bit 61 (value)`; the details
  also say when a row was not compared (it ran outside the flipped bits'
  iterations).
- **Ranking:** a **key dep** column (*value*, *addr*, *control*, or *–* for
  none). It is empty for code that only ran outside the compared iterations.
- **Points of Interest**, listed by instruction: the same column.

How to read the four cases:

| peak (≥ Above) | key dep | means |
|---|---|---|
| yes | value | the expected leak: the instruction handles key-dependent data |
| yes | – | suspicious: a lag or alignment error (check **Lag** and the anchors), or the peak is from something other than the flipped bits |
| no | value | protected (masked, randomised) or not seen by the probe |
| yes | addr | a confirmed address leak: which memory is touched depends on the key |

*control* on any row means the code is not constant-time in that bit.

A row is tagged when its values change under the same randomness. Masked
values change too, so *value* means "depends on the bit", not "leaks it in
first order": a masked row with no peak is the protected case above. Also,
the cswap swaps whole working values, so most of the ladder step after it is
*value*. The contrast is in the rows that stay *–*: loop counters, pointer
arithmetic and constants.

## File format

CSV, written by `scasim.timeline`:

```
# scasim-timeline 1
# {"format":"scasim-timeline","version":1,"elf":"...","elf_sha256":"...","entry":"fe25519_mul_asm",
#  "target":"CW308-ATSAM4S","cycle_model":"cortex-m4","window":"call","instructions":153,"cycles":232,...}
index,cycle,cycles,pc,mnemonic,operands,function,call,file,line
0,0,15,0x00406dcc,push.w,"{r0, r1, r2, r4, r5, r6, r7, r8, sb, sl, fp, ip, lr}",fe25519_mul_asm,0,,
```

`cycle` is the instruction's start, `cycles` its length; `call` counts the
calls of `function` in the run (0 = the first); `file`/`line` come from the
ELF's DWARF line table and, where that has none, from its `.stab` section
(hand-written `.S` assembly built with `-g`, such as the sca25519
multiply, square and cswap routines, keeps its lines there; relative names
are made absolute against the ELF's folder when the file is there); they
are empty without debug information. Only `cycle`, `cycles` and `mnemonic`
are required; other columns are found by name.

With `--inline`, an `inline` column after `line` names the function the
compiler inlined each instruction from (the innermost DWARF
`DW_TAG_inlined_subroutine`), empty outside any: fe25519_add, fe25519_sub
and fe25519_mpy121666add inside curve25519_ladderstep, whose rows otherwise
all say curve25519_ladderstep. The meta line gets `inline: true` (part of
`key`). Files without the column load as before.

The meta line also holds, in current files: `strict_window` and `origin` (the
window edges, above); `trigger` (`low_cycle`: where the trigger falls);
`functions` (calls, instructions and cycles per function, heaviest first);
`cycle_flags` (the target's cycle-model switches: `refill_on_pc_write`,
`fetch_line_bytes`, `flash_contention`, `branch_compare_penalty`,
`skipped_cost`; part of `key` only when the refill or skipped cost is on, so
other keys are unchanged);
`created_utc`, `argv` and `scasim.timeline_sha` (which emulator code made it);
`key`, a hash of everything that decides the rows (ELF, function, target,
window, arguments, `--set`, emulator code and, for a replay, the capture
folder, trace, replay mode and `replay.plan_sha`), the same for two runs of
the same thing; with `--capture`, `replay` (the capture folder as an absolute
path, trace, mode, runs, seeds, key, point, each label's match and `match`,
and `plan_sha`: a hash of what the replay ran before the recorded call, i.e.
the seeds, the key blobs actually committed and the points, so a replay
without the key or with a key from another host, or of a recaptured folder,
gets another `key`); and with
`--mark FUNC` (or, with `--capture`, the ladder step by default) `marks`: each
entry of the function with its row, cycle and, when there is one per
iteration, its ladder iteration (62, 61, 60), plus `period_cycles`, the median
distance between them. sca-sim-trace's `python -m scasim.timeline --features`
lists what it can do.

With `--dep-bits`, a trailing `dep` column holds each row's dependencies, one
`v62`, `a62` or `c62` per bit (value, address, control flow), separated by
spaces, empty for none. The meta line gets `dep_bits` (as given, so the
`key` changes) and `dep`: `bits`, `method` (`s_prep+itoh_sh flip`),
`patched` (how many copies each flip patched; 0 means that bit's marks mean
nothing, and a note says so) and `rows` (per bit, the rows compared). Older
viewers ignore the column. The saved alignment is the same with or without
it, because the rows are.
