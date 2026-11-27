#!/usr/bin/env python3
"""patch_vmovdqa.py — produce an alignment-tolerant copy of libamdhip64.

Rewrites every 256-bit `vmovdqa` (aligned YMM load/store) in a COPY of the
library to `vmovdqu` (identical semantics/results on aligned operands, no
#GP on 16B-aligned operands, no penalty on Zen unless a page is crossed).
This neutralizes the ROCm 10.1.0 misaligned-YMM-store defect at the
instruction level, regardless of heap/stack layout luck.

128-bit xmm vmovdqa is left untouched: the defect victims are always
16B-aligned (stack ASLR granularity 16B, glibc malloc 16B, posix_memalign(16)),
so 16B-requiring instructions are safe by construction.
"""
import glob
import re
import shutil
import subprocess
import sys

def _default_lib():
    """Newest libamdhip64.so.7.* under /opt/rocm, ignoring earlier patched copies."""
    cands = sorted(c for c in glob.glob("/opt/rocm/lib*/libamdhip64.so.7.*") if not c.endswith(".patched"))
    return cands[-1] if cands else "/opt/rocm/lib/libamdhip64.so.7"


SRC = sys.argv[1] if len(sys.argv) > 1 else _default_lib()
DST = sys.argv[2] if len(sys.argv) > 2 else "libamdhip64.so.7.patched"

shutil.copyfile(SRC, DST)
with open(DST, "r+b") as f:
    blob = bytearray(f.read())

dis = subprocess.run(
    ["objdump", "-d", SRC],
    capture_output=True, text=True,
).stdout

line_re = re.compile(r"^\s*([0-9a-f]+):\t((?:[0-9a-f]{2} )+ [0-9a-f]{1,2}|\s*)\s*([a-z0-9]+)\s*(.*)$")
patched, skipped = 0, 0
seen_lines = 0
for line in dis.splitlines():
    m = re.match(r"^\s*([0-9a-f]+):\t([0-9a-f]{2}(?: [0-9a-f]{2})*)\s*\t([a-z0-9]+)\s*(\S.*)?$", line)
    if not m:
        continue
    seen_lines += 1
    vaddr = int(m.group(1), 16)
    raw = bytes.fromhex(m.group(2).replace(" ", ""))
    mnem = m.group(3)
    ops = m.group(4) or ""
    if mnem != "vmovdqa" or "%ymm" not in ops:
        continue
    if raw[0] == 0xC5:
        pp_pos = 1          # VEX2: byte1 = R vvvv L pp
    elif raw[0] == 0xC4:
        pp_pos = 2          # VEX3: byte2 = R vvvv L pp
    elif raw[0] == 0x62:
        pp_pos = 2          # EVEX: P1 carries pp in [1:0]
    else:
        skipped += 1
        continue
    off = vaddr             # this lib maps vaddr == file offset (verified below)
    assert blob[off:off + len(raw)] == raw, f"byte mismatch at 0x{off:x}"
    old = blob[off + pp_pos]
    blob[off + pp_pos] = old ^ 0x03   # pp: 66 <-> F3
    patched += 1

with open(DST, "wb") as f:
    f.write(blob)

print(f"inspected {seen_lines} instructions, patched {patched} ymm vmovdqa -> vmovdqu, skipped {skipped} unknown-encodings")
print(f"wrote {DST}")
