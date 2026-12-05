# Instruction timeline

**Analyze → Instruction Timeline…**

Shows which firmware instruction ran at each sample, as a strip under the
active plot: the function calls when zoomed out, single instructions
(coloured by kind: multiply, load, store, branch, ALU) when zoomed in. Over a
t-test, SNR or TA score curve, it answers "which instruction leaks here".

The timeline comes from sca-sim-trace, which runs the
device's own ELF on an emulated Cortex-M core and records every instruction
with its clock cycles, function and source line.

## Getting a timeline

**From a capture folder:** when the open file sits in a capture folder of the
sca25519 firmware (pico_capture: `traces.npy`, `labels.npz`, `meta.json`), the
dialog fills itself in: the function (`crypto_scalarmult_curve25519`), its
arguments (trace 0's `point` from `labels.npz`, and `--set` for the trigger
region and iterations from `meta.json`), Window = `gate`, **Cycle 0 at
sample** = the presamples and the sample rate. The ELF is the one whose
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
5. **Emulate.** The timeline is written to the cache folder and shown.

**From a file:** `python -m scasim.timeline fw.elf FUNCTION --buf 32 ... --out
x.timeline.csv` (or `python -m scasim.api ... --timeline x.timeline.csv`),
then **Open…**.

## Placing it on the samples

`sample = origin + R × cycle`, with `R` = sample rate / clock. The sample rate
is taken from the plot's file when it has a sample interval; set the
**Clock** of the device and **Cycle 0 at sample** (the code usually starts
some cycles after the trigger).

The emulator's timing is close but not exact: on long windows it runs a few
percent short of the device. **Anchors** correct it: select an instruction
(click it on the strip), then **Pin selected here** at a typed sample, or
**Pin selected to P1** at the point marked with the Measure tool. Between two
anchors the timeline is stretched to fit; beyond them it keeps the slope of
the nearest pair. Changing **Cycle 0 at sample** moves the anchors with it; filling in another
capture clears them. Repeated code (loop iterations, found with
[Patterns](patterns.md) or [cross-correlation](xcorr.md)) makes good anchors.

## Reading it

- Hover the strip for an instruction's operands, address, function and call,
  cycles, samples and source line. Click an instruction to highlight it across
  the plot, or a function (zoomed out) to zoom in on it.
- On a result tab, the table ranks instructions by the largest |value| of the
  curve inside them, one cycle after included (a value often shows a little
  after it is produced, or at a later store or reload, so check the
  neighbours shown with the selection).
- **Show on active plot** moves the strip to another tab; **Remove strip**
  takes it off.

## File format

CSV, written by `scasim.timeline`:

```
# scasim-timeline 1
# {"format":"scasim-timeline","version":1,"elf":"...","elf_sha256":"...","entry":"fe25519_mul_asm",
#  "target":"CW308-ATSAM4S","cycle_model":"cortex-m4","window":"call","instructions":153,"cycles":232}
index,cycle,cycles,pc,mnemonic,operands,function,call,file,line
0,0,15,0x00406dcc,push.w,"{r0, r1, r2, r4, r5, r6, r7, r8, sb, sl, fp, ip, lr}",fe25519_mul_asm,0,,
```

`cycle` is the instruction's start, `cycles` its length; `call` counts the
calls of `function` in the run (0 = the first); `file`/`line` are empty
without debug information. Only `cycle`, `cycles` and `mnemonic` are required.
