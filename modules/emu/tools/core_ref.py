#!/usr/bin/env python3
"""Reference rows for modules/emu/tests/test_emu_core.cpp.

Run with the sca-sim-trace venv's python, from anywhere:

    ~/sca/sca-sim-trace/.venv/bin/python -I modules/emu/tools/core_ref.py \
        modules/emu/tests/data/core.S modules/emu/tests/data/core_ref.json

Assembles core.S (arm-none-eabi-as), loads it at 0x00400000 as a one-segment
Firmware, and runs scasim's CortexMEmulator on it under several boards and
recording modes. Every recorded row (all ExecTrace columns), bus beat and
register write goes into the JSON; the C++ test runs the same cases.
"""
import json
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.expanduser("~/sca/sca-sim-trace/src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("UC_IGNORE_REG_BREAK", "1")

from smoke_ref import assemble  # noqa: E402
from scasim.emulator import (CW308_SAM4S, CortexMEmulator,  # noqa: E402
                             Firmware)

BASE = 0x00400000
COLS = ("pc", "cycles", "skipped", "op1", "op2", "op3", "res", "res2",
        "wb_reg", "wb_reg2", "wb_prev", "wb_prev2", "addr", "data", "access",
        "flags", "trigger", "opcode", "mul_a", "mul_b", "mul_res")

# name -> (TargetConfig overrides, calls); a call is (record, record_on_trigger,
# window()); several calls run in order on one emulator, every one is stored
CASES = {
    "sam4s-gate": (dict(strict_window=True), [(False, True, False)]),
    "sam4s-gate-legacy": (dict(strict_window=False), [(False, True, False)]),
    "sam4s-record": (dict(strict_window=True), [(True, False, False)]),
    "sam4s-record-window": (dict(strict_window=True), [(True, False, True)]),
    "sam4s-legacy-record-window": (dict(strict_window=False),
                                   [(True, False, True)]),
    "sam4s-fast-then-record": (dict(strict_window=True),
                               [(False, False, False), (True, False, False)]),
    "sam4s-refill-gate": (dict(strict_window=True, refill_on_pc_write=True),
                          [(False, True, False)]),
    "m3-contention-skipcost": (dict(strict_window=True, cycle_model="cortex-m3",
                                    flash_contention=True,
                                    flash_range=(0x400000, 0x500000),
                                    branch_compare_penalty=True,
                                    fetch_line_bytes=0, skipped_cost=1),
                               [(True, False, False)]),
    "m4-fetch8-gate-twice": (dict(strict_window=True, fetch_line_bytes=8),
                             [(False, True, False), (False, True, False)]),
    # cortex-m4-measured: pipelined loads (the previous row decremented),
    # dep stalls, udiv early termination, the IT/skip rules, bx lr
    "measured-record": (dict(strict_window=True,
                             cycle_model="cortex-m4-measured"),
                        [(True, False, False)]),
    "measured-gate-twice": (dict(strict_window=True,
                                 cycle_model="cortex-m4-measured",
                                 fetch_line_bytes=0),
                            [(False, True, False), (False, True, False)]),
    "measured-legacy-record-window": (dict(strict_window=False,
                                           cycle_model="cortex-m4-measured"),
                                      [(True, False, True)]),
}


def dump(tr):
    rows = [[int(getattr(tr, c)[i]) for c in COLS] + [tr.mnemonics[i]]
            for i in range(len(tr))]
    beats = [[int(tr.beat_instr[k]), int(tr.beat_access[k]),
              int(tr.beat_addr[k]), int(tr.beat_data[k])]
             for k in range(len(tr.beat_instr))]
    rw = [[int(tr.rw_instr[k]), int(tr.rw_reg[k]), int(tr.rw_prev[k]),
           int(tr.rw_val[k])] for k in range(len(tr.rw_instr))]
    return {"rows": rows, "beats": beats, "rw": rw}


def main():
    src, out = sys.argv[1], sys.argv[2]
    code, syms = assemble(src)
    fw = Firmware([(BASE, code)], {k: BASE + v for k, v in syms.items()})
    res = {"format": "trs-emu-core-ref", "version": 1, "code_base": BASE,
           "columns": list(COLS) + ["mnemonic"],
           "code_hex": code.hex(),
           "symbols": {k: BASE + v for k, v in syms.items()}, "cases": {}}
    for name, (kw, calls) in CASES.items():
        tc = replace(CW308_SAM4S, **kw)
        emu = CortexMEmulator(fw, target=tc)
        runs = []
        for k, (record, rot, window) in enumerate(calls):
            tr = emu.call("core", [0x11 * (k + 1), 0, 0, 0x44], record=record,
                          record_on_trigger=rot)
            if window:
                tr = tr.window()
            runs.append(dump(tr))
        res["cases"][name] = {"overrides": {k: list(v) if isinstance(v, tuple)
                                            else v for k, v in kw.items()},
                              "calls": [list(c) for c in calls], "runs": runs}
    with open(out, "w") as f:
        # one run per line: small, and diffs stay readable
        cases = res.pop("cases")
        f.write(json.dumps(res, separators=(",", ":"))[:-1] + ',"cases":{\n')
        for i, (name, case) in enumerate(cases.items()):
            f.write(json.dumps(name) + ":" + json.dumps(case, separators=(",", ":"))
                    + ("," if i + 1 < len(cases) else "") + "\n")
        f.write("}}\n")


if __name__ == "__main__":
    main()
