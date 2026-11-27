#!/usr/bin/env python3
"""Generate a tiny synthetic queue-mode workload for the host-stub bit-diff:
tiny.model_desc, tiny_weights.safetensors, tiny_train.rtok, tiny_val.rtok.
Dims: D=128, H_q=4, H_kv=4 (Dh=32, D_kv=128), M_ffn=320, L=2, vocab=97."""
import json, struct, sys
import numpy as np

if len(sys.argv) != 2:
    sys.exit("usage: gen_tiny_workload.py <outdir>")
OUT = sys.argv[1]
import os
os.makedirs(OUT, exist_ok=True)
D, Hq, Hkv, Dh, M, L, V = 128, 4, 4, 32, 320, 2, 97
Dkv = Hkv * Dh
rng = np.random.default_rng(1234)

desc = f"""# synthetic tiny model for queue bit-diff
model_name = tiny_bitdiff
architecture_family = modernbert_encoder
num_layers = {L}
d_model = {D}
num_q_heads = {Hq}
num_kv_heads = {Hkv}
head_dim = {Dh}
ffn_hidden_dim = {M}
vocab_size = {V}
num_classes = 3
full_attention_interval = 2
attention_window_size = 16
layer_type_schedule = ATTN_GLOBAL,ATTN_LOCAL
rope_theta = 10000.0
rope_partial_rotary_factor = 1.0
local_rope_theta = 10000.0
moe_num_experts = 0
moe_top_k = 0
learning_rate = 0.0006
lora_rank = 4
lora_alpha = 8.0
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
with open(f"{OUT}/tiny.model_desc", "w") as f:
    f.write(desc)

tensors = []  # (name, ndarray F32)
for l in range(L):
    tensors.append((f"encoder.layers.{l}.attn.Wqkv.weight",
                    (rng.standard_normal((D + 2 * Dkv, D)) * 0.02).astype(np.float32)))
    tensors.append((f"encoder.layers.{l}.attn.Wo.weight",
                    (rng.standard_normal((D, D)) * 0.02).astype(np.float32)))
    tensors.append((f"encoder.layers.{l}.mlp.Wi.weight",
                    (rng.standard_normal((2 * M, D)) * 0.02).astype(np.float32)))
    tensors.append((f"encoder.layers.{l}.mlp.Wo.weight",
                    (rng.standard_normal((D, M)) * 0.02).astype(np.float32)))
    if l > 0:  # layer 0 has Identity norms in the real export
        tensors.append((f"encoder.layers.{l}.attn_norm.weight", np.ones(D, np.float32)))
        tensors.append((f"encoder.layers.{l}.mlp_norm.weight", np.ones(D, np.float32)))
tensors.append(("encoder.embeddings.tok_embeddings.weight",
                (rng.standard_normal((V, D)) * 0.02).astype(np.float32)))
tensors.append(("encoder.embeddings.norm.weight", np.ones(D, np.float32)))
tensors.append(("encoder.final_norm.weight", np.ones(D, np.float32)))

hdr = {}
off = 0
blobs = []
for name, arr in tensors:
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    b = arr.astype("<f4").tobytes()
    hdr[name] = {"dtype": "F32", "shape": [arr.shape[0], arr.shape[1]],
                 "data_offsets": [off, off + len(b)]}
    off += len(b)
    blobs.append(b)
js = json.dumps(hdr, separators=(",", ":"))
pad = (-len(js)) % 8
js += " " * pad
with open(f"{OUT}/tiny_weights.safetensors", "wb") as f:
    f.write(struct.pack("<Q", len(js)))
    f.write(js.encode())
    for b in blobs:
        f.write(b)

def write_rtok(path, seqs, vocab):
    # seqs: list of (len, n_markers, qtype)
    cu, ids, nmk, gold, qt, mp = [0], [], [], [], [], []
    for (ln, nm, q) in seqs:
        cu.append(cu[-1] + ln)
        ids.extend(rng.integers(0, vocab, ln).astype(np.int32))
        nmk.append(nm)
        gold.append(int(rng.integers(0, nm)))
        qt.append(q)
        pos = sorted(rng.choice(ln, nm, replace=False).tolist())
        mp.extend(pos)
    total = cu[-1]
    hdr_bin = struct.pack("<4sIIIII40x", b"RTOK", 2, len(seqs), total, vocab, 0)
    with open(path, "wb") as f:
        f.write(hdr_bin)
        f.write(np.array(cu, "<i4").tobytes())
        f.write(np.array(ids, "<i4").tobytes())
        f.write(np.array(ids, "<i4").tobytes())  # dummy targets
        f.write(np.array(nmk, "<i4").tobytes())
        f.write(np.array(gold, "<i4").tobytes())
        f.write(np.array(qt, "<i4").tobytes())
        f.write(np.array(mp, "<i4").tobytes())

train_seqs = [(int(rng.integers(12, 21)), int(rng.integers(2, 5)), int(rng.integers(0, 3)))
              for _ in range(2600)]   # ~44k tokens -> 3 spans/epoch at BT=16384
val_seqs = [(int(rng.integers(12, 21)), int(rng.integers(2, 5)), int(rng.integers(0, 3)))
            for _ in range(60)]
write_rtok(f"{OUT}/tiny_train.rtok", train_seqs, V)
write_rtok(f"{OUT}/tiny_val.rtok", val_seqs, V)
print(f"train: {len(train_seqs)} seqs, tokens ~{sum(s[0] for s in train_seqs)}; "
      f"val: {len(val_seqs)} seqs")
