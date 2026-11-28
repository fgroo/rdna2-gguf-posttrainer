#!/usr/bin/env python3
"""Compare two queue-mode output directories.

Every .safetensors file present in both directories is compared tensor by
tensor: the largest absolute difference, the largest magnitude in the first
run, and the cosine similarity between the two. Gradient tensors (names
ending in ".__g__") are summarized separately from weights.

Use it to bound run-to-run noise (the same command twice), to compare
resident against streaming mode, or to compare two builds. On a GPU the
first case gives the noise floor of non-deterministic atomics; anything
larger deserves a look. Standard library only.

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


def compare(name, x, y):
    """Returns (largest |a-b|, largest |a|, cosine) or None on a length mismatch."""
    if len(x) != len(y):
        print(f"   LENGTH MISMATCH {name}: {len(x)} vs {len(y)}")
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
    cosine = dot / math.sqrt(norm_x * norm_y) if norm_x > 0 and norm_y > 0 else float("nan")
    return max_diff, max_abs, cosine


if not os.path.isdir(A) or not os.path.isdir(B):
    sys.exit(f"usage: compare_exports.py <runA> <runB>  (not a directory: {A if not os.path.isdir(A) else B})")
names_a = sorted(f for f in os.listdir(A) if f.endswith(".safetensors"))
names_b = set(f for f in os.listdir(B) if f.endswith(".safetensors"))
if not names_a:
    sys.exit(f"no .safetensors files in {A}")
missing = [f for f in names_a if f not in names_b]
for f in missing:
    print(f"MISSING in {B}: {f}")

# per kind: largest relative difference (with its location) and lowest cosine
worst_rel = {"weights": (0.0, ""), "gradients": (0.0, "")}
min_cos = {"weights": 1.0, "gradients": 1.0}
compared = 0
for f in names_a:
    if f not in names_b:
        continue
    ta, tb = load(os.path.join(A, f)), load(os.path.join(B, f))
    file_rel = {"weights": 0.0, "gradients": 0.0}
    file_cos = {"weights": 1.0, "gradients": 1.0}
    for name in ta:
        if name not in tb:
            print(f"   MISSING tensor in {f}: {name}")
            continue
        r = compare(name, ta[name], tb[name])
        if r is None:
            continue
        compared += 1
        max_diff, max_abs, cosine = r
        rel = max_diff / max_abs if max_abs > 0 else 0.0
        kind = "gradients" if name.endswith(".__g__") else "weights"
        file_rel[kind] = max(file_rel[kind], rel)
        file_cos[kind] = min(file_cos[kind], cosine)
        if rel > worst_rel[kind][0]:
            worst_rel[kind] = (rel, f"{f}:{name}")
        min_cos[kind] = min(min_cos[kind], cosine)
    print(f"{f}: {'identical' if max(file_rel.values()) == 0.0 else 'differs'}"
          f" | weights: max rel diff {file_rel['weights']:.3e}, min cosine {file_cos['weights']:.6f}"
          f" | gradients: max rel diff {file_rel['gradients']:.3e}, min cosine {file_cos['gradients']:.6f}")

print()
print(f"{compared} tensors compared")
for kind in ("weights", "gradients"):
    print(f"{kind:9s}: worst relative diff {worst_rel[kind][0]:.3e} ({worst_rel[kind][1] or 'n/a'}),"
          f" min cosine {min_cos[kind]:.6f}")
sys.exit(1 if missing else 0)
