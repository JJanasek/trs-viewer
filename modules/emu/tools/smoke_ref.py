#!/usr/bin/env python3
"""Reference log for modules/emu/tests/test_emu_smoke.cpp.

Run with the sca-sim-trace venv's python (its unicorn 2.1.4 and capstone
bindings), from anywhere:

    ~/sca/sca-sim-trace/.venv/bin/python -I modules/emu/tools/smoke_ref.py \
        modules/emu/tests/data/smoke.S modules/emu/tests/data/smoke_ref.json

Assembles smoke.S with arm-none-eabi-as, runs it in Unicorn the way
scasim's CortexMEmulator does (SAM4S map, THUMB|MCLASS, Cortex-M4, hooks
UNMAPPED, CODE, MEM_WRITE, MEM_READ, a TB flush, emu_start with a count)
three times: recorded, fast (hooks removed, TBs flushed), recorded again. It
logs every hook call, every register the hook sees, and capstone's decoding
of each executed instruction. The C++ test produces the same lines.
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile

os.environ["UC_IGNORE_REG_BREAK"] = "1"

import capstone                                            # noqa: E402
from capstone import (Cs, CS_ARCH_ARM, CS_MODE_THUMB,      # noqa: E402
                      CS_MODE_MCLASS)
from unicorn import (Uc, UC_ARCH_ARM, UC_MODE_THUMB,       # noqa: E402
                     UC_MODE_MCLASS, UC_HOOK_CODE, UC_HOOK_MEM_WRITE,
                     UC_HOOK_MEM_READ, UC_HOOK_MEM_UNMAPPED, UC_MEM_WRITE,
                     uc_version)
from unicorn import arm_const as A                         # noqa: E402

CODE_BASE = 0x00400000
REGIONS = [(0x00400000, 0x100000), (0x20000000, 0x20000),
           (0x40000000, 0x10000000), (0xE000E000, 0x1000)]
STACK_TOP = 0x20001608
RETURN_MAGIC = 0x0040FFF0
COUNT = 1000
LOG_REGS = [("r0", A.UC_ARM_REG_R0), ("r1", A.UC_ARM_REG_R1),
            ("r2", A.UC_ARM_REG_R2), ("r3", A.UC_ARM_REG_R3),
            ("r4", A.UC_ARM_REG_R4), ("r12", A.UC_ARM_REG_R12),
            ("sp", A.UC_ARM_REG_SP), ("lr", A.UC_ARM_REG_LR),
            ("apsr", A.UC_ARM_REG_APSR)]


def assemble(src):
    with tempfile.TemporaryDirectory() as d:
        o = os.path.join(d, "s.o")
        b = os.path.join(d, "s.bin")
        subprocess.run(["arm-none-eabi-as", "-mthumb", "-mcpu=cortex-m4",
                        "-o", o, src], check=True)
        subprocess.run(["arm-none-eabi-objcopy", "-O", "binary",
                        "--only-section=.text", o, b], check=True)
        nm = subprocess.run(["arm-none-eabi-nm", o], check=True,
                            capture_output=True, text=True).stdout
        syms = {}
        for line in nm.splitlines():
            v, _t, name = line.split()
            syms[name] = int(v, 16)
        return open(b, "rb").read(), syms


def regs_line(uc):
    vals = uc.reg_read_batch([r for _n, r in LOG_REGS])
    return " ".join(f"{n}={v & 0xFFFFFFFF:08x}" for (n, _r), v in zip(LOG_REGS, vals))


def main():
    src, out = sys.argv[1], sys.argv[2]
    code, syms = assemble(src)
    log = []
    cs = Cs(CS_ARCH_ARM, CS_MODE_THUMB | CS_MODE_MCLASS)
    cs.detail = True
    decoded = set()

    uc = Uc(UC_ARCH_ARM, UC_MODE_THUMB | UC_MODE_MCLASS)
    uc.ctl_set_cpu_model(A.UC_CPU_ARM_CORTEX_M4)
    for base, size in REGIONS:
        uc.mem_map(base, size)
    uc.mem_write(CODE_BASE, code)

    def decode(pc, size):
        raw = bytes(uc.mem_read(pc, max(size, 4)))
        insn = next(cs.disasm(raw, pc, count=1), None)
        if insn is None:
            log.append(f"D pc={pc:08x} undef")
            return
        rr, rw = insn.regs_access()
        rn = [insn.reg_name(x) or "" for x in rr]
        wn = [insn.reg_name(x) or "" for x in rw]
        ur = [getattr(A, "UC_ARM_REG_" + n.upper(), -1) for n in rn]
        uw = [getattr(A, "UC_ARM_REG_" + n.upper(), -1) for n in wn]
        ops = ";".join(f"{o.type}" for o in insn.operands)
        log.append(f"D pc={pc:08x} size={insn.size} bytes={raw[:insn.size].hex()} "
                   f"mnem={insn.mnemonic} ops=[{insn.op_str}] optypes=[{ops}] "
                   f"read=[{','.join(rn)}] write=[{','.join(wn)}] "
                   f"uc_read=[{','.join(map(str, ur))}] uc_write=[{','.join(map(str, uw))}]")

    def hook_code(uc, address, size, _u):
        log.append(f"C pc={address:08x} size={size} {regs_line(uc)}")
        if address not in decoded:
            decoded.add(address)
            decode(address, size)

    def hook_mem(uc, access, address, size, value, _u):
        if access == UC_MEM_WRITE:
            log.append(f"W addr={address:08x} size={size} value={value & 0xFFFFFFFF:08x}")
        else:
            raw = bytes(uc.mem_read(address, size))
            log.append(f"R addr={address:08x} size={size} reported={value} "
                       f"value={int.from_bytes(raw, 'little'):08x}")

    def hook_unmapped(uc, access, address, size, value, _u):
        log.append(f"U addr={address:08x}")
        return False

    uc.hook_add(UC_HOOK_MEM_UNMAPPED, hook_unmapped)

    def hooks_on():
        h = (uc.hook_add(UC_HOOK_CODE, hook_code),
             uc.hook_add(UC_HOOK_MEM_WRITE, hook_mem),
             uc.hook_add(UC_HOOK_MEM_READ, hook_mem))
        uc.ctl_flush_tb()
        return h

    def hooks_off(h):
        for x in h:
            uc.hook_del(x)
        uc.ctl_flush_tb()

    hooks = hooks_on()
    for run, fast in ((1, False), (2, True), (3, False)):
        for i in range(4):
            uc.reg_write(A.UC_ARM_REG_R0 + i, 0x11111111 * (i + 1) * run & 0xFFFFFFFF)
        uc.reg_write(A.UC_ARM_REG_R12, 0)
        uc.reg_write(A.UC_ARM_REG_APSR, 0)
        uc.reg_write(A.UC_ARM_REG_SP, STACK_TOP)
        uc.reg_write(A.UC_ARM_REG_LR, RETURN_MAGIC | 1)
        log.append(f"RUN {run} {'fast' if fast else 'recorded'}")
        if fast:
            hooks_off(hooks)
        uc.emu_start(CODE_BASE | 1, RETURN_MAGIC, count=COUNT)
        if fast:
            hooks = hooks_on()
        pc = uc.reg_read(A.UC_ARM_REG_PC)
        log.append(f"END pc={pc:08x} {regs_line(uc)} mem={bytes(uc.mem_read(0x20000100, 16)).hex()}")

    skipped = [CODE_BASE + (syms["skip1"] & ~1), CODE_BASE + (syms["skip2"] & ~1)]
    for line in log:
        if line.startswith("C ") and int(line[5:13], 16) in skipped:
            raise SystemExit(f"an IT-skipped instruction fired the code hook: {line}")
    lib = os.path.join(os.path.dirname(capstone.__file__), "lib", "libcapstone.so")
    ref = {
        "format": "trs-emu-smoke",
        "version": 1,
        "unicorn": "%d.%d" % uc_version()[:2],
        "capstone": capstone.__version__,
        "capstone_sha256": hashlib.sha256(open(lib, "rb").read()).hexdigest(),
        "code_base": CODE_BASE,
        "code_hex": code.hex(),
        "it_skipped": skipped,
        "log": log,
    }
    with open(out, "w") as fh:
        json.dump(ref, fh, indent=1)
        fh.write("\n")
    print(f"{len(log)} log lines -> {out}")


if __name__ == "__main__":
    main()
