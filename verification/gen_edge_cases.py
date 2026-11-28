#!/usr/bin/env python3
"""Out-of-contract and stress datasets for the green smoke model
(gen_green_workload.py, vocab 512). Each file targets one documented limit:

  seq_over_bt.rtok    one 300-token sequence   refused when the batch is capped at 256 tokens
  seq_over_3840.rtok  one 3900-token sequence  refused: hard cap of 3840 tokens per sequence
  zero_marker.rtok    one sequence with no option markers   refused

With --stress it also writes stress_30x3500.rtok: 30 sequences of 3500 tokens
each — the long-sequence stress input listed under known issues in the README.

Every refused case must exit with code 2 and a message before anything is
uploaded. Standard library only.

Usage: gen_edge_cases.py <outdir> [--stress]"""
import os
import random
import struct
import sys

if len(sys.argv) < 2:
    sys.exit("usage: gen_edge_cases.py <outdir> [--stress]")
OUT = sys.argv[1]
STRESS = "--stress" in sys.argv
os.makedirs(OUT, exist_ok=True)
VOCAB = 512


def write_rtok_v2(path, seqs, seed):
    """seqs: list of (length, marker positions relative to the sequence start)."""
    rng = random.Random(seed)
    cu, ids, n_markers, markers = [0], [], [], []
    for ln, mp in seqs:
        cu.append(cu[-1] + ln)
        ids += [rng.randrange(100, VOCAB) for _ in range(ln)]
        n_markers.append(len(mp))
        markers += mp
    with open(path, "wb") as f:
        f.write(struct.pack("<4sIIIII", b"RTOK", 2, len(seqs), cu[-1], VOCAB, 0))
        f.write(b"\x00" * 40)
        columns = (cu, ids, [0] * cu[-1], n_markers, [0] * len(seqs), [0] * len(seqs), markers)
        for values in columns:
            f.write(struct.pack(f"<{len(values)}i", *values))
    print(f"{os.path.basename(path)}: {len(seqs)} seqs, {cu[-1]} tokens, {len(markers)} markers")


write_rtok_v2(f"{OUT}/seq_over_bt.rtok", [(300, [10, 20])], 101)
write_rtok_v2(f"{OUT}/seq_over_3840.rtok", [(3900, [10, 20])], 102)
write_rtok_v2(f"{OUT}/zero_marker.rtok", [(12, [])], 103)
write_rtok_v2(f"{OUT}/wide_full_batch.rtok", [(10, [2, 7])] * 1638, 105)   # 16380 tokens: one batch at the 16384 ceiling
if STRESS:
    write_rtok_v2(f"{OUT}/stress_30x3500.rtok", [(3500, [1, 1000, 3000])] * 30, 104)
