# Instruction timeline

**Analyze → Instruction Timeline…**

Shows which firmware instruction ran at each sample, as a strip under the
active plot: a thin row of function calls on top of a row of single
instructions, at any zoom. Over a t-test, SNR or TA score curve, it answers
"which instruction leaks here", and colours the strip by how much each
instruction leaks.

The timeline comes from sca-sim-trace's emulator, which runs the
device's own ELF on an emulated Cortex-M core and records every instruction
with its clock cycles, function and source line. A build with the
[native emulator](#native-emulator) runs the same emulation inside the
viewer, without Python; sca-sim-trace is then only needed for what the
native one can't do.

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
advance on every run. Those earlier runs are not recorded, and the emulator
runs them without its per-instruction hooks, so each takes about 0.05 s
(it was about 3 s): trace 20 replays in a few seconds. At most 1000 earlier
runs unless `--max-replay` (it was 64). The results are the same, and the
firmware's labels still match. A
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
bytes; a row stored wider than its firmware field, as capture_static
stores the 8-byte `r` and the 12-byte `r_prep`, `itoh64` and `itoh64_sh` in
32 bytes, is compared over the field only when the extra bytes are zero;
a `lambda` or `x0` column that is zero in every trace is skipped,
because capture_static allocates those zeroed and fills them only with
`--region lambda`, while the firmware always writes them). The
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
   to its `.venv/bin/python`. With the [native emulator](#native-emulator)
   it is only needed for the runs that go to Python.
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
from, and the dialog compares it with what is set up now. Red lines under
the status name what differs, most severe first: a replay that didn't
reproduce the trace, then a file cut short, then a setup that differs, then
a timeline that doesn't fit the plot, then what the dependency column found
about the code. Up to three are shown; the full list is in the tooltip:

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

When emulating again would fix a warning (another build, function,
arguments, window or cycle model, or a file cut short) the button reads
**Emulate again**: one click makes a matching timeline. A replay that didn't
match, a timeline that doesn't fit the plot or a finding about the code
doesn't change it: emulating the same setup again gives the same result.
Files without these header fields are not checked.

**Status lines.** Each step has its own: the line next to **Emulate** is
about the source (emulating, loading, filling in a capture), the line under
**Fit iterations** about the alignment (a restored alignment, the fit's
result, a measured clock, the latency's lead-in), and the line next to
**Find** about the ranking and moving around in it (the lag scan, a search,
Alt+arrows). So loading a timeline no longer hides the fit's result.

The strip needs to know which raw sample the tab's first point is. The trace
tab, Average, t-test (also after **Trim**, which moves the start by the
samples it leaves out), SNR, static SNR, CPA curves, bit-scan curves, FFT,
POI and an aligned preview (Use Alignment for This Dataset) say so. Where it
isn't known (a pipeline that resamples, joined patterns, a curve with a cut,
an older result) a standing orange line under the status says so: the strip
is then placed as if the first point were sample 0, and may be shifted by the
start of the analysed window.

## Native emulator

A C++ port of sca-sim-trace's timeline emulator (`modules/emu`), built into
the viewer when its libraries are found (Linux only). It reads the same arguments and
writes the same files as `python -m scasim.timeline`, so everything below
works the same with either.

**How it is found.** At configure time CMake looks for the sca-sim-trace
venv's `site-packages` (`TRS_SCASIM_SITE`, else `$SCASIM_DIR/.venv`, else
`~/sca/sca-sim-trace/.venv`) and needs there unicorn 2.1.4 as a static
library (`unicorn/lib/libunicorn.a`, linked in) and capstone 5.0
(`capstone/lib/libcapstone.so` and its headers). Both versions are
checked, on the headers and by running the libraries. Capstone is copied
beside the binaries as `trs-capstone.so` (installed in
`<libdir>/trs-viewer/`) and loaded at run time only if its SHA-256 is the
one configured, so the viewer does not depend on the venv once built. The
configure output says which libraries it took, or why it fell back.

**On a machine without sca-sim-trace.** Run `tools/setup_native_emu.sh`
once: it makes a venv in `~/.local/share/trs-viewer/emu-venv` with pip's
`unicorn==2.1.4` and `capstone` 5.0 wheels (they carry the static library
and headers), which CMake then finds by itself (as it does a `pip --user`
install of both). Reconfigure (`cmake -S . -B build`) and build. The built
viewer needs neither the venv nor sca-sim-trace at run time. Capture replay
does not need sca-sim-trace either: when no `x25519_host.py` is found next
to the ELF or the capture (nor `--host-dir` / `SCASIM_HOST_DIR`), the native
replay regenerates the host keys and points with its built-in port of it
(checked against the capture's recorded keys and points) and notes
"host keys: built-in port of x25519_host.py" in the timeline. Python
sca-sim-trace is then needed only for what the native emulator refuses
(the status line names the reason).

**`-DTRS_NATIVE_EMU=AUTO|ON|OFF`.** `AUTO` (the default) builds it in when
the libraries are found and otherwise builds without it, with a warning
when it does build it (the licence, below). `ON` requires it: a missing or
wrong library stops the configure. `OFF` leaves it out; the dialog then has
no **Emulator** choice and runs sca-sim-trace.

**Licence.** unicorn is GPLv2 (its `COPYING` and `COPYING.LGPL2` are in
`modules/emu/third_party/unicorn-2.1.4/` and installed beside
`trs-capstone.so`). A trs-viewer binary built with the native emulator
contains it, so that binary is covered by the GPLv2. Build with
`-DTRS_NATIVE_EMU=OFF` for a binary without it.

**In the dialog.** **Emulator: Auto** (the default) runs a run natively
whenever the native emulator takes its arguments, and otherwise runs
sca-sim-trace through Python. **Native** runs only natively: a run it can't
do is refused, with the reason, instead of going to Python. **Python** always
runs sca-sim-trace. When the built-in emulator can't start (its capstone
doesn't load) the choice is locked to Python and its tooltip says why. While
it runs, the status says which emulator is working (`Emulating (native)…`,
`Emulating (Python)…`); a Python run that Auto chose says why the native
emulator didn't take it. Once loaded, the status ends with the emulator that
wrote the file (`…, by the native emulator.`), read from the file itself, so
an opened file says so too; after a fallback the reason stays there.
Native and Python runs of the same setup keep their own cache files, so the
two can be [compared](#comparing-timelines). The function list is read
natively too.

**Parity.** On the same arguments the native emulator writes the rows of
the timeline byte for byte as sca-sim-trace does, and the same meta line,
apart from `created_utc`, `elf`, `argv`, the values file's `sha256`,
`scasim.timeline_sha` (`native-<N>` instead of the sca-sim-trace commit,
which also changes the run `key`) and the one key Python's meta doesn't
have: `"scasim": {..., "emulator": "native"}`, which is how the viewer
tells a native file. The values sidecar holds the same arrays. The error
messages and exit codes are Python's too. This was checked on reference
runs of the AES, multiplication, cycle-bench and sca25519 ladder firmware
(call, trigger and gate windows, each cycle model, values, `--mark`,
key-bit dependency and capture replays); `modules/emu/tests` keep
some of them as tests.

**`trs-emu-timeline`.** The build also makes this command-line drop-in for
`python -m scasim.timeline`: the same arguments, files, `--list-functions`
and `--features` output, error texts and exit codes, e.g.

```
build/trs-emu-timeline fw.elf crypto_scalarmult_curve25519 --capture <folder> --trace 2 \
    --window gate --values --out x.timeline.csv
```

It adds `--cycles-only` (only index, cycle, cycles, pc and mnemonic), and
is how parity is checked: run both on the same arguments and compare.

**What still needs Python.** The native emulator refuses these, and Auto
sends them to sca-sim-trace:

- capture replay (`--capture`) for any firmware but sca25519's: the AES
  target has no replay;
- an sca25519 capture it can't read the way Python does: a `labels.npz`
  array in a dtype it doesn't know or in Fortran order, a `point` that isn't
  `uint8`, a float in `meta.json`'s region, iteration, seed or mode fields,
  or an `x25519_host.py` other than the one the native key generation was
  ported from;
- arguments it rejects as a usage error (Python then reports its own).

The other sca-sim-trace tools (`python -m scasim.api` and the rest) have no
native version.

## Placing it on the samples

`sample = origin + R × cycle`, with `R` = sample rate / clock. The sample rate
is taken from the plot's file when it has a sample interval; set the
**Clock** of the device and **Cycle 0 at sample** (the code usually starts
some cycles after the trigger).

**Measure** (next to Clock) measures the clock from the trace: every cycle
switches, so a mean trace has a narrow line at the clock frequency. It works
on the same trace as Fit iterations (its **on** choice, below: the mean of
the first 64 traces of the active trace tab, or this tab's curve when it is
an average) and looks for the strongest frequency within ±3 % of the Clock
box, in a Hann-windowed, zero-padded FFT of up to the first 4M samples,
placed between bins by a parabola through the log magnitudes (a fraction
of a bin: on synthetic traces of 300k samples at 625 MS/s, within 100 Hz). It sets Clock when the line stands at least
10 dB above the rest of the band, and otherwise leaves it and says so (a
t-test or SNR curve has no such line); a strongest frequency on the band's
edge means the clock is outside it. A crystal's nominal value can be off:
on the CW308 SAM4S the FFT gives about 7.3635 MHz, not 7.37 (0.09 %, about
5 cycles per 5,000-cycle ladder iteration). The answer is in the units of
the Sample rate: a wrong sample rate gives a clock off by the same factor,
but R = rate / clock comes out right. Clock has 6 decimals (1 Hz) for it.
With two or more anchors, the timeline between them follows the anchors,
not the Clock: fit again (or clear them) for a new clock to take effect.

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
back. A saved alignment keeps the lead-in its cycle 0 was set with; restoring
it on a timeline with another lead-in (the same window emulated again by a
newer sca-sim-trace, say) moves cycle 0 and the anchors by the difference,
and the status says so. Alignments saved before this was kept count as no
lead-in. Timelines from an older emulator have no `lead_in`: add the
lead-in to **Trigger latency** by hand, or pin an anchor. The capture
status line says this when it fills in a `full` capture.

The emulator's timing is close but not exact: on long windows it runs a few
percent short of the device. **Anchors** correct it: select an instruction
(click it on the strip), then **Pin selected here** at a typed sample, or
**Pin selected to P1** at the point marked with the Measure tool. Between two
anchors the timeline is stretched to fit; beyond them it keeps the slope of
the nearest pair. Changing **Cycle 0 at sample** moves the anchors with it.
In the list, double-click an anchor to select its instruction and show it
on the plot; **Delete** (or **Remove**) removes the selected one, and the
next one is selected so you can keep pressing it. **Clear** removes them
all. On the strip, an anchor is a green diamond with a dark outline at the
bottom of the instruction row; hover it for its cycle and sample. Repeated code (loop iterations, found with
[Patterns](patterns.md) or [cross-correlation](xcorr.md)) makes good anchors.

**How straight the anchors lie.** With two anchors or more, the text after
R shows the rate they give (the least-squares line through them, and the
clock that rate means) and, from three on, how many cycles rms they lie off
that straight line. Each anchor in the list says how far it is off the line
(in cycles, `+` when later), and an anchor Fit iterations pinned shows its
match's NCC, as long as it stays where the fit put it. A clock error alone
puts every anchor on the line; what is left is the emulator's timing being
off locally (a few cycles per call), or an anchor in the wrong place: one
far off when its neighbours are not is worth a look.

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
**Iterations of**, the row just above the Fit button; see below) is looked for near each later iteration, by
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
  from there on. With anchors only after iteration 0, it is reached back from
  the first of them instead. All the fits move with it, and the status says
  how far it moved. An anchor on or inside iteration 0 (before iteration 1)
  keeps it where the mapping has it (so fitting again doesn't move it; pin it
  by hand if the code before it drifts differently). If iteration 0's fitted
  place would still clash with a pin, nothing is fitted and the status says so.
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
  In a timeline emulated with **Record values**, it also shows the values
  the instruction wrote (see [Emulated values](#emulated-values)).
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
  or next iteration: the same address whatever *Rank by* says, so an extra
  multiply that runs only for a 1 bit doesn't shift it onto another
  instruction of the function or line (when it runs several times in an
  iteration, the k-th run goes to the k-th). Only an old timeline without
  addresses steps by function or source line, by position. Where there is none, the status line next to
  **Find** says so. **Esc** clears the highlight (and the selection). In
  the ranking table the arrow keys walk the rows, selecting each, and
  Left/Right walk a row's iteration cells.
- **Find** (above the table, or **Ctrl+F**): type a mnemonic or a part of
  one (`umaal`, `ldr r3`), a function, an address (`0x80001a4`) or a source
  line (`fe25519.c:118`, or `:118` in any file) and press **Enter** or
  **F3** for the next match after the highlighted instruction, wrapping
  around; **Shift+Enter** or **Shift+F3** for the previous one. The match is
  selected and shown on the plot as a click on the strip would.
- **Contrast.** Labels inside a span are black or white, whichever contrasts
  more with its colour (by relative luminance, as WCAG measures it), on
  screen and in exported figures: amber and the store colour get black. The
  highlight outline is in the theme's text colour with a thin halo of the
  background, so it shows on both themes and on any span colour.
- **Colour:** *kind* colours instructions by multiply, load, store, branch
  and ALU, and calls by function. *|value|* (the default) colours each
  instruction by the largest |value| of the plot's main curve credited to
  it (the same scores as the ranking below), and each call by its hottest
  instruction: dim grey under **Leak if |value| ≥**, then amber through red to magenta
  at the largest value. A one-cycle leak stays visible zoomed out, because a
  pixel shows the hottest instruction in it, and hovering or clicking that
  pixel picks it. On a raw trace tab (no result
  curve) the strip keeps the kind colours.
- On a result tab, the table ranks code by the largest |value| of the plot's
  main curve: its first curve, except on a live t-test tab showing earlier
  snapshots, where it is the current one, not the faded overlays (the line above the table says so; on a raw trace tab it says
  why the table is empty). Each sample is credited to exactly one instruction: the one
  that ran **Lag** cycles before it (default 1: a value shows a little after
  it is produced). A wrong lag points at a neighbour rather than smearing
  over two, so check the neighbours shown with the selection.
- **Scan** (next to Lag) scores the curve at each lag from 0 to 6 cycles in
  half-cycle steps and sets the one whose values over the leak threshold fall on the
  same code location in every iteration (it needs **Iterations of**). With a
  key-bit dependency column, the lag with the most such locations that
  depend on the key wins first. Without one, be aware that in straight-line
  constant-time code a wrong lag moves a peak onto the same neighbour in
  every iteration, which is just as consistent: the status line then says
  how many lags tie (the smallest is kept). Only where an instruction's
  length differs between iterations does consistency alone pick the lag.
  Hover the status line next to **Find** for the counts at each lag. The lag is not saved
  per capture.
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
  **Leak if |value| ≥** out of those the code ran in, in bold when it is all of them.
- **Leak if |value| ≥** (the leak threshold) marks the iteration values at or over it in bold red, and
  **runs above** counts the runs at or over it out of those scored. With
  **auto** (the default unless a threshold other than 4.5 was kept from
  before) it is set from the curve each time the strip is placed: 4.5 on a
  t-test (as TVLA uses), and on other curves 4.5 standard deviations of
  their noise. What a curve is comes from its y-axis label: `t-value`,
  `|t|-value`, a POI tab's `T` and the distance-correlation z are t-tests;
  `SNR`, `|μ/σ|`, `SOSD` and `F` are SNR-like; `Correlation r` and `CORR`
  are correlations. The noise is estimated robustly from the curve itself
  (nearly every sample is noise): a signed curve from the median of
  |value| (/0.6745), a curve that is never negative (an SNR) from its
  median and median absolute deviation, tested above the median. So a CPA
  tab over 10,000 traces gets about 0.045 and the strip is no longer blank
  there. Typing a value turns **auto** off.
- **max |value| / size-corrected** (next to the sort): a group's max over
  more samples is larger by chance, so plain max |value| favours long
  instructions, code that runs often and whole functions: over 19,000
  noise samples the max is about 4.3 already. *size-corrected* sorts by
  how unlikely the max is for the number of cycles it covers: -log10 of the
  Šidák-corrected p, 1 - (1 - p)^m, with p that of one value under the
  noise model above and m the cycles covered (samples / samples per cycle,
  since samples within a cycle are strongly correlated; at least 1). The
  **-log10 p** column shows it (2 = p 0.01), max |value| stays as a
  column, and rows under 2 are grey. With *median* or *worst iteration*
  each iteration's max is corrected for that iteration's cycles, then the
  median or worst is taken. The line above the table gives what chance
  alone reaches for a typical group here and for one cycle (the median of
  the null max). It is an approximation: real curves are not exactly
  normal and neighbouring cycles are not independent, so treat -log10 p as
  a ranking, not an exact probability. Without an estimate of the noise
  (a constant curve), the table falls back to max |value| and says so.

- **Iterations of** (in the alignment group, with the fit that needs it):
  the function called once per iteration, which splits the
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

### Long timelines

A timeline of all 255 ladder iterations has millions of rows. Reading the
CSV, placing the strip, scoring the curve and ranking all run in the
background, so the window stays responsive. While they run, the strip and
the table keep showing the last result. After a few hundred milliseconds
the line above the table says what is being worked on. Edits to Clock,
Sample rate, Cycle 0, Latency, Lag or the leak threshold wait until you stop typing,
then start one rebuild. A newer rebuild replaces one that is still running,
and only the newest result is shown. **Lag scan** also runs in the
background; its button stays off until the scan is done. Scoring takes one
pass over the curve's samples (about 50 ms for 3.5 million samples
against a million rows).

## Emulated values

Tick **Record values** next to **Emulate** and the emulator also saves what
each instruction wrote (sca-sim-trace `--values`): a `.values.npz` beside the
timeline, about 40 bytes per instruction before compression. A timeline that
has one says "With the emulated values" in the status line, and then:

- **Hovering** an instruction, and the selection line, show what it wrote:
  `writes r3 = 0x000000ff (was 0x0000000f)` (every register a `pop` or
  `umull` writes), the bus beats (`loads [0x20000010] = 0x00000007`, every
  beat of a `push`, `pop`, `ldm` or `stm`), and `HW 8, HD 4`: the Hamming
  weight of what it wrote and the Hamming distance from what the registers
  held before. A store gets the weight of the data it stored and no
  distance (the memory it overwrote isn't recorded). An instruction that
  wrote nothing (a compare, a branch) has none of these lines.
- **Show predicted** (under the selection line) adds a curve to the plot:
  for each sample, the Hamming weight (or, with the box beside it, the
  distance) of what the instruction behind that sample wrote. "Behind" is
  as the ranking takes it, **Lag** cycles earlier. It is scaled onto the
  plot's main curve by a least-squares fit, so it sits on the curve's own
  scale whatever that is (volts, ADC counts, a t-value). The fit's
  correlation is shown as `r = 0.31 over 52000 samples (HW × 0.0021 + 0.13)`:
  how much of the curve the Hamming-weight model explains with this
  mapping. Compare it on a mean trace (power), or on a CPA tab. A good
  alignment raises r, and a lag that is a cycle off lowers it. The curve has
  gaps where an instruction wrote nothing. It follows the mapping, the lag
  and the curve: move an anchor and it is drawn again. It needs a curve in
  memory (a mean trace or a result tab), not a tab of raw traces. Unticking
  it or **Remove strip** takes it off, unless another curve was added after
  it.

The values are of the one emulated run: the replayed trace (`--capture`,
**Replay trace**), or the arguments given. They are what that trace's
device computed only when the replay matched its labels. A timeline loaded
without its `.values.npz`, or with one from another emulation (see the
format below), works as before, and the status line says why the values are
off.

## Key-bit dependency

Add `--dep-bits auto` to the **Arguments** of a replayed capture
(`--capture`, region `ladder` or `ladder64`) and the emulator replays the
trace again once per recorded iteration, with that iteration's ladder bit
flipped, and compares each run with the normal one. `--dep-bits 61` or
`62-61` picks bits. The flip patches the bit sequence that drives the cswap
(`s_prep`, or `r_prep` for the 65-bit ladder) at the moment the firmware
stores it, before the ladder. It is the ladder's bit that flips, not the raw
key bit: `s_prep[b]` is `s_eff[b] ^ s_eff[b-1]` masked, so the flip changes
the effective key, and the iteration's opening cswap swaps the other way.
Its closing cswap runs on the Itoh mask (`itoh_sh`), which a key flip leaves
alone, so it stays the same in both runs.

**Cost:** each bit is a whole replay. That is cheap for a capture with a seed
per trace (one run each), but a sequential capture replays every earlier run
again (about 0.05 s each, per bit). `auto` takes the recorded iterations, which
in a gated window is usually 1-4. Without `--dep-bits` the file is the same as before.

Each row then says how it changed when a bit flipped: a **value** (an
operand, result or bus value differs), an **address** (a memory address
differs), or the **control flow** (the two runs part there: the last
instruction both ran, the branch whose outcome differed). The emulator
compares only the rows of the flipped bit's own iteration: after its cswap
the whole ladder state differs, so every later row would differ. An
iteration runs from its head (the same row as the iteration lines in the
strip) to the next one's head. Files made before this fix started each
iteration a few dozen rows early on the SAM4S, inside the end of the
iteration before (the first iteration's trigger tail was taken as every
iteration's lead-in), and left out its own last rows; emulate again to get
exact edges. Control
flow is marked wherever it happens, and stops the comparison: rows after
it count as not compared, so they show no dependency rather than *–*. (The
viewer applies this to files made before the emulator cut `rows` at the
split, too.)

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

| peak (≥ leak threshold) | key dep | means |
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

## Comparing timelines

The **Compare** box under the mapping compares the timeline with another one,
or its iterations with each other. Both line up the two instruction streams
first, so one extra row doesn't make every later row differ. Then they list
what differs.

**Iterations.** As soon as **Iterations of** splits the timeline into two or
more iterations, a line says whether they all run the same instructions in
the same cycles: *All 3 iterations run the same instructions in the same
cycles*, or, in red, *Not constant time: compared with iteration 1,
iteration 4 runs other instructions; iteration 2 takes a different number of
cycles*. Each iteration is compared with the first iteration of the most
common kind. In a gated or trigger window, the first iteration starts with
the trigger's own code. The last is cut short where the window closes and
runs into what follows the loop. A single stretch of differences at that end
is listed as a *window edge* and is not counted. **Fit iterations** repeats
the warning in its status line, because the fit assumes that every iteration
looks the same. **Compare iterations** marks the differences on the strip
and lists them.

**Another timeline.** **Compare with…** opens a second CSV, for example
another build, another input, the same trace emulated by an older
sca-sim-trace, or a different `--refill` setting. Rows are matched by
address when both files come from the same build. That means the same
`elf_sha256`, or, in files without one, that no address holds a different
instruction in the two files. Otherwise rows are matched by function, source
line (or operands) and mnemonic. Call numbers are never compared, because
older emulators number calls differently. A summary line gives the counts,
for example *1 stretch differs: 1 instruction only in old.csv. 4 cycles
shorter than old.csv (matched by address)*.

On the strip, a 3 px band along the top of the instruction row marks:

- **yellow:** the same instruction, with a different number of cycles
- **green:** an instruction the other timeline doesn't run
- **cyan tick:** the other timeline runs instructions here that this one
  doesn't

Zoomed out, a pixel shows the strongest mark in it. The tooltip gives the
cycles on both sides, or how many instructions the other side runs there.
The list has one row per stretch. Click a row, or move through the list with
the arrow keys, to select that stretch's first instruction on the plot.
**Stop comparing** removes the marks.

The streams are matched by function runs first, then row by row (Myers'
diff) inside the runs that differ. A stretch too different to match in
reasonable time (two unrelated files) is counted as replaced: all of it as
only in one side, then only in the other. The summary then says that its
counts are upper bounds. Data differences (other values in the same
instruction) are not compared yet.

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
`key` changes) and `dep`: `bits`, `method` (`s_prep flip`, or `r_prep flip`; files made before
this fix say `s_prep+itoh_sh flip`),
`patched` (how many copies each flip patched; 0 means that bit's marks mean
nothing, and a note says so) and `rows` (per bit, the rows compared: the bit's iteration, from its
head in `iterations` to the next head, up to and including its `c` row if
it has one; when no head is found, an approximate range and a note saying
so). Older
viewers ignore the column. The saved alignment is the same with or without
it, because the rows are.

### The values file

With `--values` (and `--out x.timeline.csv`), sca-sim-trace also writes
`x.timeline.values.npz`: the CSV's name with `.csv` replaced by
`.values.npz`, in the same folder. The meta line then gets `values`:

```
"values":{"file":"x.timeline.values.npz","sha256":"…","rows":4844,
          "columns":["access","addr",…],"reg_names":["lr","sp","r0",…]}
```

The rows and `key` are the same with or without it. The viewer looks for
the file only when the meta has `values`, takes only its name (the folder is
the CSV's, so the pair can be moved together), and uses it only when it
belongs to the timeline. It must have the same `rows`, the same `key` in its
own meta, and, when the timeline gives one, the same `sha256`. A stale file
beside a timeline emulated without `--values` is ignored.

The archive is NumPy `.npz` (DEFLATE). Its `meta` entry is a uint8 array
holding JSON: `format` (`scasim-timeline-values`), `version` (1; a newer
version is refused), `rows`, `key` (the timeline's), `reg_names` and
`no_value` (65535). Entries with one element per timeline row:

| entry | dtype | meaning |
|---|---|---|
| `reg`, `reg2` | int16 | the first two destination registers, an index into `reg_names`; -1 none |
| `val`, `prev` | uint32 | `reg`'s value after and before the write |
| `val2`, `prev2` | uint32 | `reg2`'s (64-bit multiplies) |
| `access` | uint8 | the last bus beat: 0 none, 1 load, 2 store |
| `addr`, `data` | uint32 | its address and data |
| `hw` | uint16 | Hamming weight of everything the row wrote: for a store, all the data it stored (every beat); otherwise every register it wrote (not the pc or the flags) |
| `hd` | uint16 | Hamming distance of those registers from their previous values; `no_value` for a store |

`hw` and `hd` are `no_value` for a row that wrote nothing. They are 16-bit
because a `pop {r4-r11}` can weigh 256. Two tables follow, sorted by row. A
reader may find either one missing:

| entry | dtype | meaning |
|---|---|---|
| `beat_row`, `beat_access`, `beat_addr`, `beat_data` | int32, uint8, uint32, uint32 | every bus beat (a `push` of four registers has four) |
| `rw_row`, `rw_reg`, `rw_val`, `rw_prev` | int32, int16, uint32, uint32 | every register write (a `pop` writes up to eight) |

New entries can be added without a version change; readers find entries by
name and ignore the rest. The version goes up only when an existing entry
changes its meaning.
