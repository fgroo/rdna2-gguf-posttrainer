#!/usr/bin/env python3
"""GPU-clean queue-mode workload generator: the small synthetic model used for
smoke tests and soaks on the GPU (val NLL ~0.672 after one epoch).

The even smaller bit-diff workload (gen_tiny_workload.py) is for the host
build only; it is known to produce NaN scores on the GPU. This generator
produces the robust modernbert_tiny family: L=2, D=256, H_q=4, H_kv=2, M=512,
V=512, norm weights 1.0, other weights gauss(0, 0.02). Standard library only.

Usage: gen_green_workload.py <outdir> [--soak]
  default: 4-seq train + 2-seq val (impl-da's smoke config)
  --soak : adds train_soak.rtok, 300 short seqs -> 15 batches with --batch-tokens-cap 256
"""
import os
import struct
import json
import random
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/qtest"
SOAK = "--soak" in sys.argv
os.makedirs(OUT, exist_ok=True)

D, D_KV, M, V, L = 256, 128, 512, 512, 2

desc = """# tiny synthetic ModernBERT for queue-mode smoke test
model_name = modernbert_tiny
architecture_family = modernbert_encoder
num_layers = 2
d_model = 256
num_q_heads = 4
num_kv_heads = 2
head_dim = 64
ffn_hidden_dim = 512
vocab_size = 512
num_classes = 5
full_attention_interval = 3
attention_window_size = 16
layer_type_schedule = ATTN_GLOBAL,ATTN_LOCAL
rope_theta = 160000.0
rope_partial_rotary_factor = 1.0
local_rope_theta = 10000.0
moe_num_experts = 0
moe_top_k = 0
learning_rate = 0.0006
max_grad_norm = 1.0
lora_rank = 16
lora_alpha = 32.0
bce_pos_weight = 50.0
w_q_dtype = Q8_0
w_k_dtype = Q8_0
w_v_dtype = Q8_0
w_o_dtype = Q8_0
w_gate_dtype = Q8_0
w_up_dtype = Q8_0
w_down_dtype = Q8_0
w_vocab_dtype = Q8_0
w_expert_dtype = Q8_0
"""
with open(f"{OUT}/tiny.desc", "w") as f:
    f.write(desc)

rng = random.Random(42)

def rand_tensor(r, c, scale=0.02):
    return [rng.gauss(0.0, scale) for _ in range(r * c)]

tensors = [
    ("encoder.embeddings.tok_embeddings.weight", V, D, rand_tensor(V, D)),
    ("encoder.embeddings.norm.weight", 1, D, [1.0] * D),
    ("encoder.final_norm.weight", 1, D, [1.0] * D),
]
for l in range(L):
    p = f"encoder.layers.{l}."
    tensors += [
        (p + "attn.Wqkv.weight", D + 2 * D_KV, D, rand_tensor(D + 2 * D_KV, D)),
        (p + "attn.Wo.weight", D, D, rand_tensor(D, D)),
        (p + "mlp.Wi.weight", 2 * M, D, rand_tensor(2 * M, D)),
        (p + "mlp.Wo.weight", D, M, rand_tensor(D, M)),
        (p + "attn_norm.weight", 1, D, [1.0] * D),
        (p + "mlp_norm.weight", 1, D, [1.0] * D),
    ]

hdr, blobs, off = {}, [], 0
for name, r, c, data in tensors:
    b = struct.pack(f"<{len(data)}f", *data)
    hdr[name] = {"dtype": "F32", "shape": [r, c], "data_offsets": [off, off + len(b)]}
    off += len(b)
    blobs.append(b)
hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
hb += b" " * (-len(hb) % 8)
with open(f"{OUT}/tiny.safetensors", "wb") as f:
    f.write(struct.pack("<Q", len(hb)))
    f.write(hb)
    for b in blobs:
        f.write(b)

def write_rtok_v2(path, seqs, vocab, golds, qtypes, seed):
    r2 = random.Random(seed)
    cu, ids, n_markers, markers = [0], [], [], []
    for (ln, mp) in seqs:
        cu.append(cu[-1] + ln)
        ids += [r2.randrange(100, vocab) for _ in range(ln)]
        n_markers.append(len(mp))
        markers += mp
    T = cu[-1]
    with open(path, "wb") as f:
        f.write(struct.pack("<4sIIIII", b"RTOK", 2, len(seqs), T, vocab, 0))
        f.write(b"\x00" * 40)
        f.write(struct.pack(f"<{len(cu)}i", *cu))
        f.write(struct.pack(f"<{T}i", *ids))
        f.write(struct.pack(f"<{T}i", *([0] * T)))
        f.write(struct.pack(f"<{len(seqs)}i", *n_markers))
        f.write(struct.pack(f"<{len(seqs)}i", *golds))
        f.write(struct.pack(f"<{len(seqs)}i", *qtypes))
        f.write(struct.pack(f"<{len(markers)}i", *markers))
    print(f"{path}: {len(seqs)} seqs, {T} toks, {len(markers)} markers")

write_rtok_v2(f"{OUT}/train.rtok",
              [(10, [2, 7]), (12, [1, 5, 9]), (14, [3, 10]), (12, [0, 6, 11])],
              V, [1, 2, 0, 1], [0, 1, 2, 0], 7)   # CHOICE, SCORE, NOUL, CHOICE
write_rtok_v2(f"{OUT}/val.rtok",
              [(8, [1, 5]), (9, [2, 7])],
              V, [0, 1], [0, 2], 9)

if SOAK:
    r = random.Random(23)
    seqs = []
    for i in range(300):
        ln = 10 + r.randrange(0, 5)           # 10..14 tokens
        k = 2 + (i % 3)                        # 2..4 markers
        mp = sorted(r.sample(range(ln), k))
        seqs.append((ln, mp))
    write_rtok_v2(f"{OUT}/train_soak.rtok", seqs, V,
                  [i % 3 for i in range(300)],
                  [i % 3 for i in range(300)], 31)

print("done:", sorted(os.listdir(OUT)))
