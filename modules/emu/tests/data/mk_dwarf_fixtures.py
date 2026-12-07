"""Small hand-made ELF32 files for the native DWARF readers (test_emu_timeline).

    python3 mk_dwarf_fixtures.py OUTDIR

  * dwarf5_indexed.elf: one DWARF 5 unit as clang writes it, every name,
    address and range list through the indexed forms (DW_FORM_strx1/2,
    addrx/addrx1, rnglistx with str_offsets_base, addr_base, rnglists_base;
    the unit's own name read before its str_offsets_base). Two inlined
    subroutines, one by low/high pc, one by a range list (offset_pair and
    startx_length). sca-sim-trace's inline_table() of it:
        addrs 0x08000010 0x08000040 0x08000050 0x08000060 0x08000080 0x08000090
        names inl_a      inl_b      inl_a      ""         inl_b      ""
  * dwarf5_indexed_gz.elf: the same with every .debug_* section
    SHF_COMPRESSED (Elf32_Chdr + zlib, as gcc -gz writes it); the same table.
  * line5_zero_entries.elf: a DWARF 5 line program whose directory table has
    no formats and a count of 2^63 (each entry reads no bytes). Broken on
    purpose: do not hand it to pyelftools, which loops on it.
"""
import struct
import sys
import zlib
from pathlib import Path


def uleb(v):
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def elf(sections):
    """sections: [(name, type, flags, addr, data)] after the null section."""
    names = [s[0] for s in sections] + [".shstrtab"]
    shstr = b"\0"
    name_off = {}
    for n in names:
        name_off[n] = len(shstr)
        shstr += n.encode() + b"\0"
    body = bytearray(52)
    offs = []
    for _, _, _, _, data in sections:
        while len(body) % 4:
            body.append(0)
        offs.append(len(body))
        body += data
    shstr_off = len(body)
    body += shstr
    while len(body) % 4:
        body.append(0)
    shoff = len(body)
    hdrs = [struct.pack("<10I", *[0] * 10)]
    for (n, t, f, a, data), o in zip(sections, offs):
        hdrs.append(struct.pack("<10I", name_off[n], t, f, a, o, len(data), 0, 0, 1, 0))
    hdrs.append(struct.pack("<10I", name_off[".shstrtab"], 3, 0, 0, shstr_off, len(shstr), 0, 0, 1, 0))
    body += b"".join(hdrs)
    body[:52] = (b"\x7fELF" + bytes([1, 1, 1]) + b"\0" * 9
                 + struct.pack("<HHIIIIIHHHHHH", 2, 40, 1, 0x08000001, 0, shoff, 0x5000200,
                               52, 0, 0, 40, len(hdrs), len(hdrs) - 1))
    return bytes(body)


TEXT = (".text", 1, 6, 0x08000000, b"\x70\x47" * 0x80)

# DW_TAG / DW_AT / DW_FORM
TAG_cu, TAG_sub, TAG_inl = 0x11, 0x2E, 0x1D
AT_name, AT_low, AT_high, AT_inline, AT_origin, AT_ranges = 0x03, 0x11, 0x12, 0x20, 0x31, 0x55
AT_stmt, AT_stro, AT_addrb, AT_rngb = 0x10, 0x72, 0x73, 0x74
F_data1, F_data4, F_ref4, F_secoff = 0x0B, 0x06, 0x13, 0x17
F_strx1, F_strx2, F_addrx, F_addrx1, F_rnglistx = 0x25, 0x26, 0x1B, 0x29, 0x23


def abbrev(code, tag, children, attrs):
    out = uleb(code) + uleb(tag) + bytes([1 if children else 0])
    for a, f in attrs:
        out += uleb(a) + uleb(f)
    return out + b"\0\0"


def indexed():
    strs = [b"cu.c", b"inl_a", b"inl_b", b"outer"]
    debug_str = b"\0"
    str_offs = []
    for s in strs:
        str_offs.append(len(debug_str))
        debug_str += s + b"\0"
    str_offsets = struct.pack("<IHH", 4 + 4 * len(strs), 5, 0) + b"".join(struct.pack("<I", o) for o in str_offs)
    addrs = [0x08000000, 0x08000010, 0x08000000, 0x08000080]
    debug_addr = struct.pack("<IHBB", 4 + 4 * len(addrs), 5, 4, 0) + b"".join(struct.pack("<I", a) for a in addrs)
    # one list: offset_pair 0x40..0x50 (from the unit's base), startx_length [3] + 0x10
    rlist = bytes([4]) + uleb(0x40) + uleb(0x50) + bytes([3]) + uleb(3) + uleb(0x10) + bytes([0])
    rng_body = struct.pack("<HBBI", 5, 4, 0, 1) + struct.pack("<I", 4) + rlist
    debug_rnglists = struct.pack("<I", len(rng_body)) + rng_body

    debug_abbrev = (abbrev(1, TAG_cu, True, [(AT_name, F_strx1), (AT_stro, F_secoff), (AT_addrb, F_secoff),
                                             (AT_rngb, F_secoff), (AT_low, F_addrx1), (AT_high, F_data4)])
                    + abbrev(2, TAG_sub, False, [(AT_name, F_strx1), (AT_inline, F_data1)])
                    + abbrev(3, TAG_sub, False, [(AT_name, F_strx2), (AT_inline, F_data1)])
                    + abbrev(4, TAG_sub, True, [(AT_name, F_strx1), (AT_low, F_addrx), (AT_high, F_data4)])
                    + abbrev(5, TAG_inl, True, [(AT_origin, F_ref4), (AT_low, F_addrx1), (AT_high, F_data4)])
                    + abbrev(6, TAG_inl, False, [(AT_origin, F_ref4), (AT_ranges, F_rnglistx)])
                    + b"\0")
    die0 = 12                                              # after the v5 unit header
    cu = bytes([1, 0]) + struct.pack("<III", 8, 8, 12) + bytes([0]) + struct.pack("<I", 0x100)
    sub_a = die0 + len(cu)
    d_a = bytes([2, 1, 1])
    sub_b = sub_a + len(d_a)
    d_b = bytes([3]) + struct.pack("<H", 2) + bytes([1])
    outer = bytes([4, 3]) + uleb(2) + struct.pack("<I", 0x100)
    inl1 = bytes([5]) + struct.pack("<I", sub_a) + bytes([1]) + struct.pack("<I", 0x50)
    inl2 = bytes([6]) + struct.pack("<I", sub_b) + uleb(0)
    dies = cu + d_a + d_b + outer + inl1 + inl2 + b"\0" + b"\0" + b"\0"   # ends inl1, outer, cu
    unit = struct.pack("<HBBI", 5, 1, 4, 0) + dies
    debug_info = struct.pack("<I", len(unit)) + unit
    return [(".debug_abbrev", 1, 0, 0, debug_abbrev), (".debug_info", 1, 0, 0, debug_info),
            (".debug_str", 1, 0x30, 0, debug_str), (".debug_str_offsets", 1, 0, 0, str_offsets),
            (".debug_addr", 1, 0, 0, debug_addr), (".debug_rnglists", 1, 0, 0, debug_rnglists)]


def compressed(secs):
    out = []
    for n, t, f, a, data in secs:
        z = struct.pack("<III", 1, len(data), 1) + zlib.compress(data)
        out.append((n, t, f | 0x800, a, z))
    return out


def line5_zero_entries():
    debug_abbrev = abbrev(1, TAG_cu, False, [(AT_stmt, F_secoff)]) + b"\0"
    unit = struct.pack("<HBBI", 5, 1, 4, 0) + bytes([1]) + struct.pack("<I", 0)
    debug_info = struct.pack("<I", len(unit)) + unit
    rest = (bytes([2, 1, 1]) + struct.pack("<b", -5) + bytes([14, 13]) + bytes([0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1])
            + bytes([0]) + uleb(1 << 63)                    # directories: no formats, 2^63 of them
            + bytes([0]) + uleb(0))                         # files: none
    hdr = struct.pack("<HBB", 5, 4, 0) + struct.pack("<I", len(rest)) + rest
    debug_line = struct.pack("<I", len(hdr)) + hdr
    return [(".debug_abbrev", 1, 0, 0, debug_abbrev), (".debug_info", 1, 0, 0, debug_info),
            (".debug_line", 1, 0, 0, debug_line)]


if __name__ == "__main__":
    out = Path(sys.argv[1])
    (out / "dwarf5_indexed.elf").write_bytes(elf([TEXT] + indexed()))
    (out / "dwarf5_indexed_gz.elf").write_bytes(elf([TEXT] + compressed(indexed())))
    (out / "line5_zero_entries.elf").write_bytes(elf([TEXT] + line5_zero_entries()))
