#!/usr/bin/env python3
"""Compare two queue-mode output directories.

Every .safetensors file present in both directories is compared tensor by
tensor. Four kinds of tensors are summarized separately: weights, gradients
(names ending in ".__g__"), optimizer moments (".__m__" and ".__v__") and
the fitted calibration tensors (names containing "temperature"). For each
kind the tool reports

  - the largest absolute difference,
  - the largest relative difference among tensors whose largest magnitude
    is at least 1e-4 (tiny tensors have meaningless relative differences),
  - the lowest cosine similarity among those tensors.

Use it to bound run-to-run noise (the same command twice), to compare
resident against streaming mode, or to compare two builds. The host build
gives exactly identical files. On a GPU, non-deterministic atomics make
runs differ slightly; anything well beyond the same-command noise floor
deserves a look. Standard library only.

Usage: compare_exports.py <runA> <runB>"""
import array
import json
import math
import os
import struct
import sys

if len(sys.argv) != 3:
    sys.exit("usage: compare_exports.py <runA> <runB>")
A, B = sys.argv[1], sys.argv[2]
for d in (A, B):
    if not os.path.isdir(d):
        sys.exit(f"usage: compare_exports.py <runA> <runB>  (not a directory: {d})")
SIGNIFICANT = 1e-4     # tensors below this largest magnitude are skipped for relative/cosine


def load(path):
    raw = open(path, "rb").read()
    n = struct.unpack_from("<Q", raw, 0)[0]
    header = json.loads(raw[8:8 + n])
    base = 8 + n
    tensors = {}
    for name, info in header.items():
        a, z = info["data_offsets"]
        blob = raw[base + a:base + z]
        dtype = info["dtype"]
        if dtype == "F32":
            values = array.array("f")
            values.frombytes(blob)
        elif dtype == "F16":
            values = array.array("f", struct.unpack("<%de" % (len(blob) // 2), blob))
        elif dtype == "BF16":
            words = struct.unpack("<%dI" % (len(blob) // 4), blob)
            values = array.array("f", [struct.unpack("<f", struct.pack("<I", w << 16))[0] for w in words])
        else:
            print(f"   skipped {name}: unsupported dtype {dtype}")
            continue
        tensors[name] = values
    return tensors


def kind_of(name):
    if "temperature" in name:
        return "calibration"
    if name.endswith(".__g__"):
        return "gradients"
    if name.endswith(".__m__") or name.endswith(".__v__"):
        return "moments"
    return "weights"


def compare(x, y):
    """(largest |a-b|, largest |a|, cosine or None)."""
    if len(x) != len(y):
        return None
    dot = norm_x = norm_y = 0.0
    max_diff = max_abs = 0.0
    for p, q in zip(x, y):
        d = p - q
        if d < 0:
            d = -d
        if d > max_diff:
            max_diff = d
        magnitude = -p if p < 0 else p
        if magnitude > max_abs:
            max_abs = magnitude
        dot += p * q
        norm_x += p * p
        norm_y += q * q
    cosine = dot / math.sqrt(norm_x * norm_y) if norm_x > 0 and norm_y > 0 else None
    return max_diff, max_abs, cosine


class Stat:
    def __init__(self):
        self.abs = (0.0, "")
        self.rel = (0.0, "")
        self.cos = (1.0, "")


names_a = sorted(f for f in os.listdir(A) if f.endswith(".safetensors"))
names_b = set(f for f in os.listdir(B) if f.endswith(".safetensors"))
if not names_a:
    sys.exit(f"no .safetensors files in {A}")
missing = [f for f in names_a if f not in names_b]
for f in missing:
    print(f"MISSING in {B}: {f}")

total = Stat()
total.__class__ = Stat
kinds = ("weights", "gradients", "moments", "calibration")
overall = {k: Stat() for k in kinds}
compared = 0
for f in names_a:
    if f not in names_b:
        continue
    ta, tb = load(os.path.join(A, f)), load(os.path.join(B, f))
    per_file = {k: [0.0, 0.0, 1.0] for k in kinds}       # abs, rel, cos
    identical = True
    for name in ta:
        if name not in tb:
            print(f"   MISSING tensor in {f}: {name}")
            continue
        r = compare(ta[name], tb[name])
        if r is None:
            print(f"   LENGTH MISMATCH {f}:{name}: {len(ta[name])} vs {len(tb[name])}")
            continue
        compared += 1
        max_diff, max_abs, cosine = r
        if max_diff > 0:
            identical = False
        kind = kind_of(name)
        where = f"{f}:{name}"
        s = overall[kind]
        if max_diff > s.abs[0]:
            s.abs = (max_diff, where)
        if max_abs >= SIGNIFICANT:
            rel = max_diff / max_abs
            if rel > s.rel[0]:
                s.rel = (rel, where)
            per_file[kind][1] = max(per_file[kind][1], rel)
            if cosine is not None:
                if cosine < s.cos[0]:
                    s.cos = (cosine, where)
                per_file[kind][2] = min(per_file[kind][2], cosine)
        per_file[kind][0] = max(per_file[kind][0], max_diff)
    summary = " | ".join(f"{k}: max|d| {per_file[k][0]:.2e}, rel {per_file[k][1]:.1e}, cos {per_file[k][2]:.6f}" for k in kinds)
    print(f"{f}: {'identical' if identical else 'differs'} | {summary}")

print()
print(f"{compared} tensors compared")
for k in kinds:
    s = overall[k]
    print(f"{k:11s}: max |difference| {s.abs[0]:.3e} ({s.abs[1] or 'n/a'})")
    print(f"             largest relative difference {s.rel[0]:.3e}, lowest cosine {s.cos[0]:.6f}  (tensors with max |w| >= {SIGNIFICANT:g})")
sys.exit(1 if missing else 0)
