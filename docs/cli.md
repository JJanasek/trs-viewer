# Command line (trs-cli)

`trs-cli` runs analyses without the GUI. It is built with the app
(`cmake --build build --target trs-cli`; `-DBUILD_CLI=OFF` leaves it out) and
uses the same core library, so results match the GUI.

```bash
trs-cli info PATH...          # traces, samples, per-trace labels, files of a set
trs-cli ta <command> ...      # template attacks: poi, profile, attack, evaluate, calibrate, crossfit, scan, run
trs-cli ta --help
```

## Data options (all `ta` commands that read traces)

| Option | Meaning |
|---|---|
| `--data PATH` (repeatable, or positional) | trace file, capture folder, `.trslist`; several are one set |
| `--traces A:B` | trace numbers A to B−1 of the file (either side optional, negative counts from the end), before `--require` and `--shifts` leave any out — so the same `--traces` picks the same traces whatever the filters |
| `--window A:B` | raw samples to use (a target can have its own: `--target 'lam:bits@+100:+900'`, see [Targets](features/template-attack.md#a-window-per-target)) |
| `--shuffle SEED` | shuffle the traces (the same on every machine) before `--traces` |
| `--split-file idx.npy` | exactly these trace numbers (e.g. a NumPy split) |
| `--require LABEL` | leave out traces where the label is 0 (e.g. `ok`) |
| `--chain pipeline.json` | the pipeline: a Chain file's transform steps |
| `--shifts shifts.csv` | alignment from the GUI's Export Shifts; traces it doesn't cover, or marks discarded, are left out. A pattern-shift export with several patterns takes `FILE#pattern` |

General: `--threads N` (default 4), `--mem 4G` (memory budget; default the
smaller of 4 GB and half of the free memory — a run that wouldn't fit stops
before allocating), `--quiet`.

## Recipes

Any command's options can be stored as a recipe and replayed. Keys are the
option names with `-` written as `_`:

```json
{ "version": 1,
  "settings": { "threads": 2, "mem": "2G" },
  "data": { "data": "sam4s_lam_O0_2k", "window": "30000:48000" },
  "steps": [
    { "kind": "profile", "traces": "0:1500", "target": ["lam:bits"], "poi": "sost", "k": 10, "model": "lam.npz" },
    { "kind": "attack", "traces": "1500:", "model": "lam.npz", "out": "post.npz" },
    { "kind": "evaluate", "posteriors": "post.npz", "report": "report.json" } ] }
```

```bash
trs-cli ta run recipe.json --set steps.0.k=20     # change one value for this run
trs-cli ta profile ... --dump-recipe              # print the options as a recipe
```

The `data` block gives defaults for every step that reads traces; a step's own
keys override it. `attack` doesn't take `window`, `chain` or `target` from it:
those come from the model. Keys may be written with `-` or `_`. Unknown keys,
`null` and objects as values are errors, reported with the recipe's path.

## Exit codes

0 success, 1 failed, 2 bad options, 130 cancelled (Ctrl+C; a second Ctrl+C
stops at once).

See [Template attacks](features/template-attack.md) for the methods and file
formats.
