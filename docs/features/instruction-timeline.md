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
presamples and the sample rate.

The arguments are `--capture <folder>`: the emulator then **replays one
captured trace exactly** (the first one marked ok; pick another with
**Replay trace**, which keeps `--trace N` in the arguments in step). It seeds the device PRNG with `dev_seed`, commits the key the
capture host drew (regenerated from `host_seed` with the host's
`x25519_host.py`, found above the ELF, or in `SCASIM_HOST_DIR`), and runs
the N scalar multiplications before trace N, because key update and the PRNG
advance on every run (about 3 s each; at most 64 unless `--max-replay`). It
then compares what the firmware recorded in `g_sca_labels` (`s_eff`, `s_prep`,
`itoh`, `r_prep`, `itoh64`, …) with the trace's row in `labels.npz`. The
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
you press it. Then set the sca-sim-trace folder once and **Emulate**.

**From the ELF, in the dialog:**
1. Set the **sca-sim-trace** folder once (or `SCASIM_DIR`). Python defaults
   to its `.venv/bin/python`.
2. **Firmware ELF:** the file the device runs. Its functions fill the
   **Function** list.
3. **Function** and its **Arguments**: `--arg INT` for a register value,
   `--buf N` (N zero bytes) or `--buf HEX` for a buffer whose address is
   passed. Code whose timing depends on the data needs the attacked input.
4. **Target** (`auto` picks the board from the ELF's load address) and
   **Window**: `trigger` keeps only what runs while the firmware's trigger is
   high, `call` the whole call.
5. **Emulate.** The timeline is written to the cache folder and shown. Its
   file name includes a hash of the arguments, window and target, so two
   captures of other iterations keep their own file.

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
- a replayed trace of another capture folder, or another `--trace`, or a
  replay whose labels didn't match the capture's;
- a file cut short (fewer rows than it was written with);
- a timeline that runs past the end of the plot, or starts before sample 0:
  a wrong region, iterations or clock. Only checked when the plot's x axis is
  in raw samples.

With a warning the button reads **Emulate again**: one click makes a matching
timeline. Files without these header fields are not checked.

## Placing it on the samples

`sample = origin + R × cycle`, with `R` = sample rate / clock. The sample rate
is taken from the plot's file when it has a sample interval; set the
**Clock** of the device and **Cycle 0 at sample** (the code usually starts
some cycles after the trigger).

In a trigger or gate window, cycle 0 is the first instruction after the store
that raises the trigger, and neither trigger store is a row (the meta says
`"strict_window":true`). So with a capture, **Cycle 0 at sample** is the
presamples, with no correction of a cycle. Timelines made before 2026-12 (no
`strict_window` in the meta) started a cycle early and held the lowering
store: emulate them again rather than reuse their anchors.
`--legacy-window` still gives the old edges.

The emulator's timing is close but not exact: on long windows it runs a few
percent short of the device. **Anchors** correct it: select an instruction
(click it on the strip), then **Pin selected here** at a typed sample, or
**Pin selected to P1** at the point marked with the Measure tool. Between two
anchors the timeline is stretched to fit; beyond them it keeps the slope of
the nearest pair. Changing **Cycle 0 at sample** moves the anchors with it.
**Clear** removes them all. Repeated code (loop iterations, found with
[Patterns](patterns.md) or [cross-correlation](xcorr.md)) makes good anchors.

**Fit iterations** pins the later iterations for you. The device runs the
same constant-time code in each iteration, so a mean trace repeats: the
first iteration's stretch of it (800 cycles from the start of the function in
**Iterations of**, below) is looked for within ±5 % of where the mapping puts
each later iteration, by normalised cross-correlation, first on block means
of about 4 samples a cycle, then at full resolution. A match with NCC ≥ 0.6
that is at least 0.1 better than anywhere else in the window (outside its
own peak) is pinned, and one with nothing else in the window to compare with
isn't; the
status says how much slower (or faster) the device runs and the effective R,
and lists the iterations not found. **Undo fit** puts the anchors back.

- **on** the mean of the first 64 traces of the active trace tab (read one
  trace at a time, as a job; kept for the next fit), or this tab's curve when
  it is an average. Not a t-test or SNR curve: those don't repeat.
- Iteration 0 is the reference and is not fitted: nothing before it to match.
  Place it first (Cycle 0 at sample = the presamples, or one anchor).

A check of the same matching on the stock ladder64 capture (62 to 60), done
outside the app, found both later iterations with the same effective R (85.78
against the nominal 84.80): the device runs about 1.2 % slower than the cycle
model.

The ranking and the colours score whatever curve the plot shows. On an
average tab that is the signal itself, not a leak: every busy instruction
looks hot there; use a t-test, SNR or POI tab for leakage.

**The alignment is kept.** Clock, sample rate, cycle 0 and the anchors are
saved per capture folder and timeline (the ELF's hash, function, arguments,
cycle model and length) in the cache folder (`timelines/mappings.json`, the
200 most recent), and restored when the same timeline is loaded for the same
capture: after a restart, a re-emulation with the same arguments, or a
capture filled in again. The status says so ("Restored the alignment (3
anchors, saved …)"). A capture without a saved alignment starts without
anchors.

## Reading it

- **The strip** has two rows: the function calls (`fe_mul #37`) on top, the
  instructions below. Zoomed out, each pixel of a row shows the span at its
  middle (or, coloured by |value|, the hottest span in it), and a click on
  the instruction row still picks an instruction.
- Hover the strip for an instruction's operands, address, function and call,
  cycles, samples and source line (and its max |value| when coloured by it).
  The span under the pointer is shaded faintly across the plot, so you see
  which part of the curve it covers, and the pointer becomes a hand. Click an
  instruction to highlight it across the plot, or a call to zoom in on it.
- **Keys** (with an instruction selected and the plot focused, as after a
  click on the strip): **Left/Right** step to the previous or next
  instruction, keeping it in view; **Shift+Left/Right** to the previous or
  next call, zoomed to. In the ranking table the arrow keys walk the rows,
  selecting each.
- **Colour:** *kind* colours instructions by multiply, load, store, branch
  and ALU, and calls by function. *|value|* (the default) colours each
  instruction by the largest |value| of the plot's first curve credited to
  it (the same scores as the ranking below), and each call by its hottest
  instruction: dim grey under **Above**, then amber through red to magenta
  at the largest value. A one-cycle leak stays visible zoomed out, because a
  pixel shows the hottest instruction in it. On a raw trace tab (no result
  curve) the strip keeps the kind colours; set **Above** to the method's
  scale (4.5 for a t-test, lower for SNR).
- On a result tab, the table ranks code by the largest |value| of the plot's
  first curve. Each sample is credited to exactly one instruction: the one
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
  probably noise or misalignment.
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
  where the next call begins.
- A click on a row shows its best run; the raw sample column is where that
  maximum is. **Copy** (or right-click → **Copy table**) copies the table as
  tab-separated text for notes or a spreadsheet; **Save CSV…** writes it.
- **Show on active plot** moves the strip to another tab; **Remove strip**
  takes it off.
- **Export Figure… / Copy Figure** on a plot with the strip include it: the
  calls and instructions in view, coloured and labelled as on screen, in a
  band between the axes and the tick labels. A row with more spans than the
  figure has columns (instructions, zoomed out) is left out; zoom in to get
  it.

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
calls of `function` in the run (0 = the first); `file`/`line` are empty
without debug information. Only `cycle`, `cycles` and `mnemonic` are required.

The meta line also holds, in current files: `strict_window` and `origin` (the
window edges, above); `trigger` (`low_cycle`: where the trigger falls);
`functions` (calls, instructions and cycles per function, heaviest first);
`created_utc`, `argv` and `scasim.timeline_sha` (which emulator code made it);
`key`, a hash of everything that decides the rows (ELF, function, target,
window, arguments, `--set`, replayed capture and trace, emulator code), the
same for two runs of the same thing; with `--capture`, `replay` (capture,
trace, runs, seeds, key, point, each label's match and `match`); and with
`--mark FUNC` (or, with `--capture`, the ladder step by default) `marks`: each
entry of the function with its row, cycle and, when there is one per
iteration, its ladder iteration (62, 61, 60), plus `period_cycles`, the median
distance between them. sca-sim-trace's `python -m scasim.timeline --features`
lists what it can do.
