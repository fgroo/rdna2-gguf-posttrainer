#!/usr/bin/env python3
"""Gradient-accumulation equivalence pair (use with the weights and
description from gen_tiny_workload.py):
  accumA.rtok: 1024 marked sequences, 16380 tokens -> one batch, one step at --grad-accum 1
  accumB.rtok: the same sequences twice           -> two batches, one step at --grad-accum 2
Both runs compute the same objective. How closely their gradients agree
depends on the number of questions per batch, because the K=1 path divides
by it before the FP16 kernels (see "Gradient precision" in the README)."""
import numpy as np, sys

if len(sys.argv) != 2:
    sys.exit("usage: gen_accum_pair.py <outdir>")
OUT = sys.argv[1]
import os
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(4321)

def write_rtok(path, rows, ids_by_row, mp_by_row, gold_by_row, vocab=97):
    cu, ids, nmk, gold, qt, mp = [0], [], [], [], [], []
    for i, (ln, nm, q) in enumerate(rows):
        cu.append(cu[-1] + ln)
        ids.extend(ids_by_row[i])
        nmk.append(nm)
        gold.append(gold_by_row[i])
        qt.append(q)
        mp.extend(mp_by_row[i])
    hdr = struct_pack(len(rows), cu[-1], vocab)
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(np.array(cu, "<i4").tobytes())
        f.write(np.array(ids, "<i4").tobytes())
        f.write(np.array(ids, "<i4").tobytes())
        f.write(np.array(nmk, "<i4").tobytes())
        f.write(np.array(gold, "<i4").tobytes())
        f.write(np.array(qt, "<i4").tobytes())
        f.write(np.array(mp, "<i4").tobytes())

import struct
def struct_pack(nseq, total, vocab):
    return struct.pack("<4sIIIII40x", b"RTOK", 2, nseq, total, vocab, 0)

# 1023 seqs of len 16 + 1 seq of len 12 = 16380 tokens: span-aligned copy so
# B's spans split exactly at the duplicate boundary (16380 + 12 > 16384).
marked = [(16, int(rng.integers(2, 5)), int(rng.integers(0, 3))) for _ in range(1023)]
marked.append((12, int(rng.integers(2, 5)), int(rng.integers(0, 3))))
ids_by_row = [rng.integers(0, 97, r[0]).astype(np.int32).tolist() for r in marked]
mp_by_row = [sorted(rng.choice(r[0], r[1], replace=False).tolist()) for r in marked]
gold_by_row = [int(rng.integers(0, r[1])) for r in marked]
tokens_marked = sum(r[0] for r in marked)
print(f"marked: {len(marked)} seqs {tokens_marked} toks")
assert 16384 - tokens_marked < 12, "next seq (len>=12) must NOT fit span 1"
assert tokens_marked <= 16384, "A must be exactly 1 span at BT=16384"
assert 16384 < 2 * tokens_marked <= 32768, "B (= A duplicated) must be 2 spans at BT=16384"

write_rtok(f"{OUT}/accumA.rtok", marked, ids_by_row, mp_by_row, gold_by_row)
write_rtok(f"{OUT}/accumB.rtok", marked + marked, ids_by_row + ids_by_row,
           mp_by_row + mp_by_row, gold_by_row + gold_by_row)
print("wrote accumA.rtok / accumB.rtok (B = A duplicated, identical content)")
