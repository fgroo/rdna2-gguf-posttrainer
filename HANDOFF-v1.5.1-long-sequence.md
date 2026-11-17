# FIX REQUEST #2 — rocm_dp4a_and_fp16_dot2_gguf_lora_trainer v1.5.1: queue-mode long-sequence / oversize-batch handling

> 2026-11-17, follow-up to `HANDOFF-v1.5-queue-mode-bugs.md` (all fixes from that
> request are applied, committed as `362c704` and verified — suite PARTs 1-9
> PASS; tiny-GQA soak 10/10 finite; production-dim 5/5 finite; 150-batch
> realistic run clean). This file is SELF-CONTAINED for the next issue.
> Audience: a reasoning AI proposing a fix; the implementing agent applies it
> on the machine and re-runs the verification below.

## 0. TL;DR

`run_laya_queue_mode` (the laya SFT trainer) is unsafe whenever sequences
approach or exceed the batching capacity:

- **Failure A (deterministic)**: a single sequence longer than
  `--batch-tokens` (BT). `make_batches`' single-sequence fallback
  (`if (e == b) e = b + 1;`) produces a batch with `T > BT`, overflowing the
  BT-sized device buffers (`d_ids` gets `T*4` bytes written into a `BT*4`
  allocation, etc.) -> `HSA_STATUS_ERROR_MEMORY_FAULT` -> abort(134), or
  SIGSEGV(139). Repro below, crashes within the first batch.
- **Failure B (flaky, pre-existing)**: sequences in ~(2048, 3840] tokens —
  below the applied `sc[3840]` guard, above the author's tested envelope
  (suite gates certify S=2048 max) — nondeterministically SIGSEGV(139) on the
  host; one clean pass was observed with per-phase debug syncs
  (`V14DBG=1`). Root cause unknown.

Request: (1) decide and implement EITHER clean enforcement (reject
unsupported shapes with a clear error before any H2D/launch) OR proper
support (resize the BT-bound buffers to the true max sequence length);
(2) audit and fix every BT-bound buffer access for the oversize case;
(3) if "support" is chosen, establish what the encoder path actually
supports above S=2048 and gate accordingly.

Context: production training data is <=512-token sequences
(`head_max_len`), so this is robustness work — but the trainer silently
accepts the toxic configurations today and dies mid-run.

## 1. Environment

Identical to request #1: single-file HIP/C++ trainer
(`rocm_dp4a_and_fp16_dot2_gguf_lora_trainer_v1.5.cpp`, ~9.4k lines, commit
`362c704`), RX 6800 (gfx1030), ROCm 10.1.0 (upgraded from 7.2.4 on
2026-11-17), AMD X3D 16-core, 62 GB RAM. Dual compile: hipcc (GPU) and the
source's CPU-stub path. Suite = `./BIN served_model_runtime.model_desc`
(PARTs 1-9, exit 0 iff all gates pass) — currently PASSING, must stay so.

## 2. Failure A — oversize single sequence vs batch_tokens (deterministic)

### 2.1 Reproduction

Generate a v2 RTOK dataset whose sequences (1100-1250 tokens) are longer
than `--batch-tokens 1024` (generator in §4), then:

```bash
/tmp/v15_v7 --desc tiny.desc --weights tiny.safetensors \
    --rtok train_oversize.rtok --out out_os --epochs 1 --lr 0.0005 \
    --batch-tokens 1024
```

Observed (multiple runs, both manifestations):

```text
[queue] modernbert_tiny L=2 D=256 lr=0.0005 epochs=1 batch_tokens=1024
[queue] real encoder loaded (15 tensors)
Warning: Queue error - HSA_STATUS_ERROR_MEMORY_FAULT
Abort (exit 134)                       # or SIGSEGV (139) in other runs
```

Earlier occurrence of the same class (40x~3700-token sequences, BT=4096
default — there batch = 1 sequence <= BT so Failure A does NOT apply; this
was Failure B):

```text
:0:rocdevice.cpp:4463: Callback: Queue ... aborting with error :
HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION: The agent attempted to access
memory beyond the largest legal address. code: 0x29
kernel: kernel_gather_rows(float const*, int const*, float*, int, int)
grid=[512, 1, 1], workgroup=[64, 1, 1]
```

### 2.2 Mechanism (Failure A)

`make_batches` (§6.1) packs sequences while they fit BT; a single sequence
longer than BT hits `if (e == b) e = b + 1;` and is emitted as a batch with
`T = seq_len > BT`. Every BT-sized device buffer then over- or under-flows:

- `hipMemcpy(d_ids.data, ids.data(), T*4, H2D)` writes `T*4` bytes into a
  `BT*4` allocation (arena slice) — overflows into the adjacent arena
  slices (`d_cu`!) with GPU-visible garbage;
- `d_cu` gets `(B+1)` ints and is sized `BT+2` — B can also exceed BT-1
  when sequences are short;
- `d_mpos`/`d_tqt` uploads are `M`/`T` ints (<= T, can exceed BT);
- kernels index `src[pos*D + d]` (gather) and rows `[b*K + n]` with
  `b < T > BT` -> out-of-bounds reads beyond the arena -> aperture violation;
- `emb_stage` (pinned, `BT*D*4`) host gather loop writes `T*D` floats.

The exact fault surfaces at whichever access crosses an unmapped page first
(HSA memory fault -> abort) or corrupts a pointer that later derefs wild
(SIGSEGV).

## 3. Failure B — sequences in (2048, 3840]: nondeterministic SIGSEGV

40 sequences of 3400-3800 tokens, default BT=4096 (batch = 1 sequence <= BT,
so all BT-bound accesses are in-bounds by size): 1 of 2 runs SIGSEGV(139)
host-side with empty logs (lost buffered stdout); the same binary+data ran
end-to-end clean (30 batches, finite loss 3.33 ->, snapshot 0 NaN) once with
`V14DBG=1` per-phase `hipDeviceSynchronize()`. Also crashed once at 2/3
finite in other builds. Nothing in the kernel log (no amdgpu VM fault —
host-side SIGSEGV inside or right after HIP calls).

Unknown root cause. Candidate regions to scrutinize: encoder windowed
attention at L~3700 (`win=16` local / `win=0` global), rope, the head MHA
`sc[3840]` shared buffer at L just under the cap, and every `int` product
on T-scale counts (48x3700x256 ~ 45M — fits int32, but audit; note the
attention kernel's `q_idx = blockIdx.x*blockDim.x + threadIdx.x` reaches
`T*H_q` = 14800, fine).

Note: the author's gates certify S=2048 ("real-scale S=2048/E=512 gate")
and real training data is <=512 tokens. If supporting S>2048 is expensive,
clean enforcement (clear error) is acceptable — say which you chose.

## 4. Reproduction kit

### 4.1 Generator (tiny model + RTOK v2 datasets, including the oversize one)

```python
#!/usr/bin/env python3
import struct, json, random, os
OUT = "/tmp/qtest2"; os.makedirs(OUT, exist_ok=True)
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
open(f"{OUT}/tiny.desc", "w").write(desc)

rng = random.Random(42)
def rt(r, c, s=0.02): return [rng.gauss(0.0, s) for _ in range(r * c)]
tensors = [("encoder.embeddings.tok_embeddings.weight", V, D, rt(V, D)),
           ("encoder.embeddings.norm.weight", 1, D, [1.0] * D),
           ("encoder.final_norm.weight", 1, D, [1.0] * D)]
for l in range(L):
    p = f"encoder.layers.{l}."
    tensors += [(p + "attn.Wqkv.weight", D + 2 * D_KV, D, rt(D + 2 * D_KV, D)),
                (p + "attn.Wo.weight", D, D, rt(D, D)),
                (p + "mlp.Wi.weight", 2 * M, D, rt(2 * M, D)),
                (p + "mlp.Wo.weight", D, M, rt(D, M)),
                (p + "attn_norm.weight", 1, D, [1.0] * D),
                (p + "mlp_norm.weight", 1, D, [1.0] * D)]
hdr, blobs, off = {}, [], 0
for name, r, c, data in tensors:
    b = struct.pack(f"<{len(data)}f", *data)
    hdr[name] = {"dtype": "F32", "shape": [r, c], "data_offsets": [off, off + len(b)]}
    off += len(b); blobs.append(b)
hb = json.dumps(hdr, separators=(",", ":")).encode(); hb += b" " * (-len(hb) % 8)
with open(f"{OUT}/tiny.safetensors", "wb") as f:
    f.write(struct.pack("<Q", len(hb))); f.write(hb)
    for b in blobs: f.write(b)

def write_rtok_v2(path, seqs, vocab, golds, qtypes, seed):
    # seqs: list of (length, sorted local marker positions); gold < K
    r2 = random.Random(seed)
    cu, ids, nm, mk = [0], [], [], []
    for (ln, mp) in seqs:
        cu.append(cu[-1] + ln)
        ids += [r2.randrange(100, vocab) for _ in range(ln)]
        nm.append(len(mp)); mk += mp
    T = cu[-1]
    with open(path, "wb") as f:
        f.write(struct.pack("<4sIIIII", b"RTOK", 2, len(seqs), T, vocab, 0))
        f.write(b"\x00" * 40)                                   # header is 64 bytes total
        f.write(struct.pack(f"<{len(cu)}i", *cu))
        f.write(struct.pack(f"<{T}i", *ids))
        f.write(struct.pack(f"<{T}i", *([0] * T)))              # dummy targets
        f.write(struct.pack(f"<{len(seqs)}i", *nm))
        f.write(struct.pack(f"<{len(seqs)}i", *golds))
        f.write(struct.pack(f"<{len(seqs)}i", *qtypes))         # CHOICE=0, SCORE=1, NOUL=2
        f.write(struct.pack(f"<{len(mk)}i", *mk))
    print(f"{path}: {len(seqs)} seqs {T} toks {len(mk)} markers")

write_rtok_v2(f"{OUT}/train.rtok",
              [(10, [2, 7]), (12, [1, 5, 9]), (14, [3, 10]), (12, [0, 6, 11])],
              V, [1, 2, 0, 1], [0, 1, 2, 0], 7)
write_rtok_v2(f"{OUT}/val.rtok", [(8, [1, 5]), (9, [2, 7])], V, [0, 1], [0, 2], 9)
# Failure A data: sequences LONGER than batch-tokens=1024
r = random.Random(11); seqs = []
for i in range(40):
    ln = 1100 + r.randrange(0, 150); k = 2 + (i % 4)
    seqs.append((ln, sorted(r.sample(range(ln), k))))
write_rtok_v2(f"{OUT}/train_oversize.rtok", seqs, V,
              [i % 3 for i in range(40)], [i % 3 for i in range(40)], 5)
# Failure B data: 3400-3800 token sequences (below sc[3840], above S=2048)
r = random.Random(11); seqs = []
for i in range(30):
    ln = 3400 + r.randrange(0, 400); k = 2 + (i % 4)
    seqs.append((ln, sorted(r.sample(range(ln), k))))
write_rtok_v2(f"{OUT}/train_long.rtok", seqs, V,
              [i % 3 for i in range(30)], [i % 3 for i in range(30)], 5)
```

### 4.2 Commands and expected outputs

```bash
hipcc -O3 -std=c++17 --offload-arch=gfx1030 -fopenmp -mavx2 -mf16c -mfma \
    -o /tmp/bin rocm_dp4a_and_fp16_dot2_gguf_lora_trainer_v1.5.cpp -lpthread
cd /tmp/qtest2
# Failure A (deterministic): T=1250 > BT=1024
/tmp/bin --desc tiny.desc --weights tiny.safetensors \
    --rtok train_oversize.rtok --out out_os --epochs 1 --lr 0.0005 \
    --batch-tokens 1024
#   -> "Warning: Queue error - HSA_STATUS_ERROR_MEMORY_FAULT"; exit 134 or 139
# Failure B (flaky): L=3400..3800 <= 3840 guard, > 2048 gate envelope
/tmp/bin --desc tiny.desc --weights tiny.safetensors \
    --rtok train_long.rtok --out out_long --epochs 1 --lr 0.0005
#   -> sometimes SIGSEGV(139), sometimes completes; syncs (V14DBG=1) mask it
# in-envelope control (must stay clean, loss finite and decreasing):
#   40 seqs x ~1160 toks with default BT=4096, or 150 seqs x ~400 toks
#   with --batch-tokens 512  -> both verified clean on v1.5.1
```

### 4.3 Realistic-envelope control (already verified clean on v1.5.1)

150 sequences of 350-450 tokens, `--batch-tokens 512` (1 seq per batch):
150 batches, exit 0, losses 3.34 -> 3.19 -> ... -> 3.33 finite, export OK.
This is the configuration that must not regress.

## 5. Relevant source — verbatim from the CURRENT patched file (line anchors for splices)

### 6.1 `make_batches` + `BatchSpan` + the oversize fallback — lines 6247-6263

The `if (e == b) e = b + 1;` fallback is Failure A's entry point.

```cpp
  6247:     struct BatchSpan { int s0, s1, t0, t1; };
  6248:     auto make_batches = [&](const TokenIdBridgeBatchV2& ds) {
  6249:         std::vector<BatchSpan> out;
  6250:         int b = 0;
  6251:         while (b < int(ds.num_sequences)) {
  6252:             int e = b, tok = 0;
  6253:             while (e < int(ds.num_sequences) && tok + (ds.cu_seqlens[e + 1] - ds.cu_seqlens[e]) <= BT) {
  6254:                 tok += ds.cu_seqlens[e + 1] - ds.cu_seqlens[e];
  6255:                 ++e;
  6256:             }
  6257:             if (e == b) e = b + 1;
  6258:             out.push_back({b, e, ds.cu_seqlens[b], ds.cu_seqlens[e]});
  6259:             b = e;
  6260:         }
  6261:         return out;
  6262:     };
  6263: 
```

### 6.2 BT-bound buffer inventory — lines 6117-6151 (setup) and 6243 (head markers)

EVERY buffer below is sized from BT; audit each for `T > BT`:

```cpp
  6115:     // (pinned stage) and only the batch's rows cross PCIe
  6116:     float* emb_stage = nullptr;
  6117:     if (hipHostMalloc(&emb_stage, size_t(BT) * D * 4, hipHostMallocDefault) != hipSuccess) {
  6118:         std::cerr << "[v1.5] pinned emb stage alloc failed\n";
  6119:         exit(3);
  6120:     }
  6121:     GpuBuf<float> d_emb_norm(D), d_final_norm(D);
  6122:     hipMemcpy(d_emb_norm.data, emb_norm_w.data(), 4 * D, hipMemcpyHostToDevice);
  6123:     hipMemcpy(d_final_norm.data, final_norm_w.data(), 4 * D, hipMemcpyHostToDevice);
  6124:     std::vector<GpuBuf<float>> d_anw(num_layers), d_fnw(num_layers);
  6125:     std::vector<char> has_anw(num_layers, 0), has_fnw(num_layers, 0);
  6126:     for (int l = 0; l < num_layers; ++l) {
  6127:         has_anw[l] = host_attn_norm[l].empty() ? 0 : 1;
  6128:         has_fnw[l] = host_ffn_norm[l].empty() ? 0 : 1;
  6129:         if (has_anw[l]) { d_anw[l].allocate(D); hipMemcpy(d_anw[l].data, host_attn_norm[l].data(), 4 * D, hipMemcpyHostToDevice); }
  6130:         if (has_fnw[l]) { d_fnw[l].allocate(D); hipMemcpy(d_fnw[l].data, host_ffn_norm[l].data(), 4 * D, hipMemcpyHostToDevice); }
  6131:     }
  6132: 
  6133:     // v1.5: pin host weight pages — per-layer H2D streams become stable DMA
  6134:     // (pageable bounce copies under display load were the v1.4 instability)
  6135:     // v1.5.1: pinning now happens inside HostFrozenGGUFMatrix::pinned_blocks
  6136:     // (hipHostMalloc staging, allocated lazily on first stream) — the previous
  6137:     // hipHostRegister-on-heap-vector scheme produced overlapping page
  6138:     // registrations (adjacent std::vector allocations share malloc pages) and
  6139:     // corrupted weight DMA under ROCm 10.1.
  6140: 
  6141:     GPUWeightStreamStaging gpu_staging;
  6142:     gpu_staging.allocate(model_desc, BT);
  6143:     Arena enc_arena(size_t(BT) * 86016u + (1u << 20));
  6144:     GpuBuf<float> xa(enc_arena.slice<float>(BT * D), BT * D), xb(enc_arena.slice<float>(BT * D), BT * D), xn(enc_arena.slice<float>(BT * D), BT * D);
  6145:     GpuBuf<float> ql(enc_arena.slice<float>(BT * D), BT * D), kl(enc_arena.slice<float>(BT * D_kv), BT * D_kv), vl(enc_arena.slice<float>(BT * D_kv), BT * D_kv);
  6146:     GpuBuf<float> qr(enc_arena.slice<float>(BT * D), BT * D), kr(enc_arena.slice<float>(BT * D_kv), BT * D_kv), ao(enc_arena.slice<float>(BT * D), BT * D);
  6147:     GpuBuf<float> etmp(enc_arena.slice<float>(BT * D), BT * D);
  6148:     GpuBuf<float> fa(enc_arena.slice<float>(BT * M_ffn), BT * M_ffn), fb(enc_arena.slice<float>(BT * M_ffn), BT * M_ffn), fg(enc_arena.slice<float>(BT * M_ffn), BT * M_ffn);
  6149:     GpuBuf<float> emn(enc_arena.slice<float>(BT), BT), ers(enc_arena.slice<float>(BT), BT);
  6150:     GpuBuf<block_q8_1> q8D(enc_arena.slice<block_q8_1>(BT * nb_D), BT * nb_D), q8M(enc_arena.slice<block_q8_1>(BT * nb_M), BT * nb_M);
  6151:     GpuBuf<int> d_cu(enc_arena.slice<int>(BT + 2), BT + 2), d_ids(enc_arena.slice<int>(BT), BT);
  6152: 
  6243:     GpuBuf<int> d_mpos(head_arena.slice<int>(BT), BT), d_tqt(head_arena.slice<int>(BT), BT);
```

Full list (from these lines + surrounding slices): pinned `emb_stage`
`BT*D*4`; `enc_arena` (`BT*86016 + 1MB`) slices `xa/xb/xn/ql` `BT*D`,
`kl/vl/kr` `BT*D_kv`, `qr/ao/etmp` `BT*D`, `fa/fb/fg` `BT*M_ffn`,
`emn/ers` `BT`, `q8D` `BT*nb_D` blocks, `q8M` `BT*nb_M` blocks,
`d_cu` `BT+2` ints, `d_ids` `BT` ints; `head_arena` (`BT*153600 + 1MB`)
slices `r0/h1/h2/xn1/xn2/attn/attnp/f2/G/tmpA/tmpB/dxn1/dxn2/dattn/mhid/
sn/s1v/s2v/gsc/dsc/n2in_a/n2in_b` `BT*D`, `qkv/dqkv` `3*BT*D`,
`f1/g1` `4*BT*D`, `m1a/r1a/m2a/r2a/m1b/r1b/m2b/r2b/mm/rr/s3v` `BT`,
`Drow/Mrow/Srow` `BT*H_q`, `d_mpos/d_tqt` `BT` ints; staging
`d_ple_gathered_fp16` `BT*D` (line 3599).

### 6.3 Per-batch uploads + applied sc[3840] guard — lines 6296-6306

(Already applied in v1.5.1 — do not regress. Note the guard runs AFTER the
two `hipMemcpy` uploads, so an over-BT `T`/`M` already overflowed by the
time the guard fires; a pre-upload check is needed.)

```cpp
  6294:         int T = sp.t1 - sp.t0, B = sp.s1 - sp.s0;
  6295:         std::vector<int> cu, tqt, gp_, gv, qt, ocu;
  6296:         build_meta(ds, sp, cu, tqt, gp_, gv, qt, ocu);
  6297:         int M = int(gp_.size()), Bq = int(gv.size());
  6298:         if (T > 0) hipMemcpy(d_tqt.data, tqt.data(), size_t(T) * sizeof(int), hipMemcpyHostToDevice);
  6299:         if (M > 0) hipMemcpy(d_mpos.data, gp_.data(), size_t(M) * sizeof(int), hipMemcpyHostToDevice);
  6300:         for (int b = 0; b < B; ++b)
  6301:             if (cu[b + 1] - cu[b] > 3840) {
  6302:                 std::cerr << "[queue] sequence longer than 3840 tokens unsupported (shared softmax buffer sc[3840])\n";
  6303:                 exit(2);
  6304:             }
  6305:         // v1.5: Pcache removed — probs recomputed in the backward kernels
  6306:         std::vector<int> ids(ds.input_token_ids.begin() + sp.t0, ds.input_token_ids.begin() + sp.t1);
```

### 6.4 Head MHA kernels with `sc[3840]` — lines 5288-5292, 5329-5333, 5360-5364

Applied guard covers sequences > 3840; the (2048, 3840] range remains
inside the cap but outside the author's tested envelope.

```cpp
  5288:     if (t >= L || e >= Dh || Dh > 64) return;
  5289:     __shared__ float red[64];
  5290:     __shared__ float sc[3840];
  5291:     const float* q = qkv + (int64_t)t * 3 * H * Dh + h * Dh;
  5292:     const float inv8 = rsqrtf((float)Dh);
  5329:     if (t >= L || e >= Dh || Dh > 64) return;
  5330:     __shared__ float red[64];
  5331:     __shared__ float sc[3840];
  5332:     const float* q = qkv + (int64_t)t * 3 * H * Dh + h * Dh;
  5333:     const float inv8 = rsqrtf((float)Dh);
  5360:     if (t >= L || e >= Dh || Dh > 64) return;
  5361:     __shared__ float red[64];
  5362:     __shared__ float sc[3840];
  5363:     const float* q = qkv + (int64_t)t * 3 * H * Dh + h * Dh;
  5364:     const float inv8 = rsqrtf((float)Dh);
```

### 6.5 `kernel_gather_rows` (the Failure-A-aperture kernel) — lines 5266-5273

```cpp
  5266: __global__ void kernel_gather_rows(const float* __restrict__ src, const int* __restrict__ pos,
  5267:                                    float* __restrict__ dst, int M, int D) {
  5268:     int idx = blockIdx.x * blockDim.x + threadIdx.x;
  5269:     if (idx < M * D) dst[idx] = src[static_cast<int64_t>(pos[idx / D]) * D + (idx % D)];
  5270: }
  5271: 
  5272: __global__ void kernel_add_rows(float* __restrict__ dst, const float* __restrict__ src,
  5273:                                 const int* __restrict__ pos, int M, int D) {
```

### 6.6 Varlen/window-bounds helpers + windowed attention fwd — lines 1562-1600, 3034-3110

For judging what the encoder supports above S=2048.

```cpp
  1562: __host__ __device__ __forceinline__ void resolve_varlen_token(
  1563:     int global_t,
  1564:     const int* __restrict__ cu_seqlens,
  1565:     int B, int default_S,
  1566:     int& out_b, int& out_s, int& out_seq_start, int& out_seq_end
  1567: ) {
  1568:     if (cu_seqlens == nullptr) {
  1569:         out_b = global_t / default_S;
  1570:         out_s = global_t % default_S;
  1571:         out_seq_start = out_b * default_S;
  1572:         out_seq_end   = out_seq_start + default_S;
  1573:         return;
  1574:     }
  1575:     int lo = 0, hi = B - 1;
  1576:     while (lo < hi) {
  1577:         int mid = (lo + hi + 1) >> 1;
  1578:         if (cu_seqlens[mid] <= global_t) lo = mid;
  1579:         else hi = mid - 1;
  1580:     }
  1581:     out_b = lo;
  1582:     out_seq_start = cu_seqlens[lo];
  1583:     out_seq_end   = cu_seqlens[lo + 1];
  1584:     out_s = global_t - out_seq_start;
  1585: }
  1586: 
  1587: // 5A. RMSNorm Forward & Parallel Backward
  1588: __global__ void kernel_rmsnorm_forward(
  1589:     const float* __restrict__ x,       // [T, D]
  1590:     const float* __restrict__ gamma,   // [D]
  1591:     float*       __restrict__ out_y,   // [T, D]
  1592:     float*       __restrict__ inv_rms, // [T] cached for backward pass
  1593:     int T, int D, float eps
  1594: ) {
  1595: #if defined(__HIP_DEVICE_COMPILE__)
  1596:     int t = blockIdx.x * blockDim.x + threadIdx.x;
  1597:     if (t >= T) return;
  1598:     float sum_sq = 0.0f;
  1599:     for (int i = 0; i < D; ++i) {
  1600:         float v = x[t * D + i];
  3034: __host__ __device__ __forceinline__ void compute_attn_window_bounds(
  3035:     int global_t, int seq_start, int seq_end, int window_size, bool is_causal,
  3036:     int& out_j_start, int& out_j_end
  3037: ) {
  3038:     if (window_size <= 0) {
  3039:         out_j_start = seq_start;
  3040:         out_j_end   = is_causal ? (global_t + 1) : seq_end;
  3041:     } else if (is_causal) {
  3042:         out_j_start = (global_t - window_size + 1 > seq_start) ? (global_t - window_size + 1) : seq_start;
  3043:         out_j_end   = global_t + 1;
  3044:     } else {
  3045:         int half_w  = window_size >> 1;
  3046:         out_j_start = (global_t - half_w > seq_start) ? (global_t - half_w) : seq_start;
  3047:         out_j_end   = (global_t + half_w + 1 < seq_end) ? (global_t + half_w + 1) : seq_end;
  3048:     }
  3049: }
  3050: 
  3051: __global__ void kernel_flash_attention_windowed_forward(
  3052:     const float* __restrict__ Q,
  3053:     const float* __restrict__ K,
  3054:     const float* __restrict__ V,
  3055:     const int*   __restrict__ cu_seqlens,
  3056:     float*       __restrict__ attn_lse,
  3057:     float*       __restrict__ out_O,
  3058:     int T_tot, int B, int default_S, int H_q, int H_kv, int Dh, bool is_causal, int window_size
  3059: ) {
  3060:     const int total_queries = T_tot * H_q;
  3061: #if defined(__HIP_DEVICE_COMPILE__)
  3062:     int q_idx = blockIdx.x * blockDim.x + threadIdx.x;
  3063:     if (q_idx < total_queries) {
  3064:         const int h_q      = q_idx % H_q;
  3065:         const int global_t = q_idx / H_q;
  3066:         const int h_kv     = h_q / (H_q / H_kv);
  3067:         int b, s_t, seq_start, seq_end;
  3068:         resolve_varlen_token(global_t, cu_seqlens, B, default_S, b, s_t, seq_start, seq_end);
  3069:         int j_start, j_end;
  3070:         compute_attn_window_bounds(global_t, seq_start, seq_end, window_size, is_causal, j_start, j_end);
  3071: 
  3072:         const float scale  = 1.0f / sqrtf(static_cast<float>(Dh));
  3073:         const float* q_vec = Q + (global_t * H_q + h_q) * Dh;
  3074:         float*       o_vec = out_O + (global_t * H_q + h_q) * Dh;
  3075:         for (int d = 0; d < Dh; ++d) o_vec[d] = 0.0f;
  3076: 
  3077:         float m_i = -1e30f, l_i = 0.0f;
  3078:         for (int global_j = j_start; global_j < j_end; ++global_j) {
  3079:             const float* k_vec = K + (global_j * H_kv + h_kv) * Dh;
  3080:             const float* v_vec = V + (global_j * H_kv + h_kv) * Dh;
  3081:             float score   = fdot2_vector_product(q_vec, k_vec, Dh) * scale;
  3082:             float m_new   = (score > m_i) ? score : m_i;
  3083:             float exp_old = expf(m_i - m_new);
  3084:             float exp_new = expf(score - m_new);
  3085:             l_i = l_i * exp_old + exp_new;
  3086:             for (int d = 0; d < Dh; ++d) o_vec[d] = o_vec[d] * exp_old + exp_new * v_vec[d];
  3087:             m_i = m_new;
  3088:         }
  3089:         float inv_l = 1.0f / (l_i + 1e-12f);
  3090:         for (int d = 0; d < Dh; ++d) o_vec[d] *= inv_l;
  3091:         attn_lse[global_t * H_q + h_q] = m_i + logf(l_i + 1e-12f);
  3092:     }
  3093: #else
  3094:     #pragma omp parallel for schedule(static)
  3095:     for (int q_idx = 0; q_idx < total_queries; ++q_idx) {
  3096:         const int h_q      = q_idx % H_q;
  3097:         const int global_t = q_idx / H_q;
  3098:         const int h_kv     = h_q / (H_q / H_kv);
  3099:         int b, s_t, seq_start, seq_end;
  3100:         resolve_varlen_token(global_t, cu_seqlens, B, default_S, b, s_t, seq_start, seq_end);
  3101:         int j_start, j_end;
  3102:         compute_attn_window_bounds(global_t, seq_start, seq_end, window_size, is_causal, j_start, j_end);
  3103: 
  3104:         const float scale  = 1.0f / std::sqrt(static_cast<float>(Dh));
  3105:         const float* q_vec = Q + (global_t * H_q + h_q) * Dh;
  3106:         float*       o_vec = out_O + (global_t * H_q + h_q) * Dh;
  3107:         for (int d = 0; d < Dh; ++d) o_vec[d] = 0.0f;
  3108: 
  3109:         float m_i = -1e30f, l_i = 0.0f;
  3110:         for (int global_j = j_start; global_j < j_end; ++global_j) {
```

### 6.7 CLI: `--batch-tokens` parse — lines 5019-5024

```cpp
  5019:             } else if (arg == "--epochs" && i + 1 < argc) {
  5020:                 epochs = std::stoi(argv[++i]);
  5021:             } else if (arg == "--batch-tokens" && i + 1 < argc) {
  5022:                 batch_tokens = std::stoi(argv[++i]);
  5023:             } else if (arg == "--lr" && i + 1 < argc) {
  5024:                 lr = std::stof(argv[++i]);
```

### 6.8 Staging `d_ple_gathered_fp16` allocation — lines 3595-3601

```cpp
  3595:         d_w_o.allocate(size_t(D)    * nb_D, desc.w_o_dtype);
  3596:         d_w_gate.allocate(size_t(M) * nb_D, desc.w_gate_dtype);
  3597:         d_w_up.allocate(size_t(M)   * nb_D, desc.w_up_dtype);
  3598:         d_w_down.allocate(size_t(D) * nb_M, desc.w_down_dtype);
  3599:         d_ple_gathered_fp16.allocate(size_t(T) * D);
  3600:     }
  3601: 
```

## 6. Constraints (same as request #1)

1. Single file, dual compile (hipcc GPU / CPU-stub path) — no new deps.
2. Suite PARTs 1-9 must stay green (`served_model_runtime.model_desc`,
   exit 0); respect the MERGE-CHECKLIST standing regressions.
3. Minimal diff; do not regress the in-envelope configuration (150x400
   toks @ BT=512 and 4x12 toks @ BT=4096 — both verified clean).
4. Keep all v1.5.1 fixes (see the constraints section): V-loader `D + D_kv + r`, the
   `d_tqt`/`d_mpos` uploads, per-seq MHA stat offsets, linear2 grads,
   layer-0 recompute, sc[3840] guard, hipHostMalloc staging, int flag.

## 7. Requested answer format

1. **Chosen strategy** per failure: enforce (recommended for >3840 and for
   single-sequence > BT) vs support (if cheap and safe) — with reasoning.
2. **BT-bound buffer audit table**: buffer, size expression, all write
   sites, all read sites, safe/unsafe at T > BT.
3. **Concrete patches** as splices anchored on the line numbers above.
4. **Verification plan** — we will run: oversize case expects clean
   non-zero exit with a clear message and NO GPU hang; long-sequence case
   10x stable; in-envelope controls unchanged; suite PASS.

We apply patches verbatim, rebuild GPU + OMP, and report compiler errors
and verification results back.
