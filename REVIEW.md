# Review rules

What a reviewer, human or AI, checks on every pull request. CI already covers
"does it build and pass the tests on each distribution and desktop"; review is
for what CI can't see.

## 1. Is it correct?

- Bugs the change adds: wrong results, crashes, lifetime problems (Qt object
  ownership, a job outliving its dialog or tab), data races with the worker
  threads, sample-index and off-by-one errors.
- Statistics and attack code (t-test, CPA, SNR, template attacks): the formula
  matches the cited reference, and a test compares it against a naive
  computation.
- Large traces: nothing loads a whole file into memory that used to stream.
- Compiles on Qt 6.2 (no API newer than Qt 6.4) and stays buildable on Qt 5.

## 2. Is it slop?

Reject, or ask for removal of:

- Code nothing calls: helpers, parameters, options, config keys added "for later".
- A second copy of something the codebase already has. Search before accepting
  a new helper.
- Abstraction with one user: interfaces, factories, option structs wrapping one value.
- Error handling for things that can't happen, or that swallows the error and carries on.
- Comments that narrate the change ("now we also…", "fixed the bug where…") or
  restate the line below them. Comments explain why the code is this way.
- Tests that can't fail: no assertion on the result, asserting what the mock
  returns, or copying the implementation into the expectation.
- Docs or PR text claiming something the diff doesn't do, or "verified" without
  saying how.
- Unrelated reformatting or renames mixed into a functional change.
- Data files, plots, notes and build output committed to the repository.

## 3. Is it reviewable?

- One purpose per pull request. Split refactors from behaviour changes.
- Over ~600 changed lines of source needs a reason (label `large-change`).
- GUI changes say which desktop they were tried on. GNOME and KDE behave
  differently for modal dialogs, window placement and Wayland vs X11.

## For the AI reviewer (CodeRabbit, configured in .coderabbit.yaml)

Report only what you verified by reading the surrounding code, most severe
first, at most 8 findings, each with file, line and a concrete failing
scenario. No praise, no summary of the diff, no style opinions beyond section
2. If you find nothing, say "No findings" in one line.
