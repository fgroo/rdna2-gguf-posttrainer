# FIX REQUEST — rocm_dp4a_and_fp16_dot2_gguf_lora_trainer v1.5, laya-queue (SFT) mode

> Prepared 2026-11-17 by the implementing agent ("lead") on the owner's machine.
> Audience: a reasoning AI that should analyze the code below and propose a concrete fix.
> The proposing AI does NOT have machine access; everything needed is in this file.
> The implementing agent WILL apply the proposed fix, rebuild, and re-run the tests.

## 0. TL;DR

Single-file HIP/C++ trainer. The GPU gate suite (PARTs 1-9: GRPO, SFT-style
token-CE loop, MOPD, ModernBERT/28L, Laya option-marker + calibration) PASSES
under ROCm 10.1 (freshly rebuilt AND with the old prebuilt binary). The
**laya-queue training mode** (`run_laya_queue_mode`, not covered by the suite)
has two confirmed defects on the GPU path:

- **BUG 1**: nondeterministic NaN poisoning of all head gradients/weights at
  small batch sizes (1 of 3 identical runs), and occasional host SIGSEGV.
  CPU/OpenMP build of the SAME code on the SAME inputs is always clean;
  GPU forward-only (`--epochs 0`) is always clean; large-T batches on GPU
  are clean. Signature matches an out-of-bounds / uninitialized-device-memory
  read in the head backward path that only touches rows `[T, BT)` when T is
  small (BT = buffer capacity = `batch_tokens`, default 4096).
- **BUG 2**: the head's second FFN layer (`head.layers.N.linear2.weight/bias`)
  never receives weight gradients — no `kernel_dense_gemm_backward_dw_db_fdot2`
  launch exists for it in `run_laya_queue_mode`. Verified: its `__g__` tensors
  are all-zero after training; grep shows `linear2` appears only in forward
  (line 6285) and backward-dx (line 6341).

We need: (a) the exact faulty memory access for BUG 1 and a minimal fix,
(b) the missing `linear2` weight-grad computation for BUG 2, (c) any related
hazards you can see in the same code paths (we list suspects below).

## 1. Environment

| item | value |
|---|---|
| file | `rocm_dp4a_and_fp16_dot2_gguf_lora_trainer_v1.5.cpp` (9327 lines, single file) |
| GPU | AMD Radeon RX 6800 (gfx1030, Navi 21), idle during tests |
| ROCm | upgraded 7.2.4 → 10.1.0 on 2026-11-17 (today) |
| CPU | AMD X3D, 16 cores, 62 GB RAM |
| build (GPU) | `hipcc -O3 -std=c++17 --offload-arch=gfx1030 -fopenmp -mavx2 -mf16c -mfma -o BIN SRC -lpthread` |
| build (CPU) | same file via g++ `-O3 -std=c++17 -fopenmp -mavx2 -mf16c -mfma` — the source dual-compiles: HIP calls are stubbed to plain C++/OpenMP when not compiled by hipcc (see §6.1) |
| suite | `./BIN served_model_runtime.model_desc` → runs PARTs 1-9, exit 0 iff every gate passes |

## 2. What already works under ROCm 10.1 (all exit 0, `[Success]` banner)

- Fresh rebuild of v1.5: full suite PASS.
- Old prebuilt binary (built under ROCm 7.2): full suite PASS (soname
  `libamdhip64.so.7` kept by 10.1 — no missing libraries).
- Key suite numbers (fresh build): GRPO FD analytic -0.477409 vs FD -0.477374;
  100-row parity vs PyTorch 3.657746 vs 3.657738; resume parity max|diff|
  0.000000; Laya PART 8: option-CE loss 2.793→0.016, argmax acc 0→100%,
  ECE 0.217→0.094; PART 9 loss 2.148→0.0029. Full log excerpt in §5.4.

## 3. BUG 1 — queue mode, GPU only: nondeterministic NaN / SIGSEGV

### 3.1 Reproduction matrix (all with the same tiny synthetic model, §5)

| binary | data | command | result |
|---|---|---|---|
| fresh hipcc-10.1 build | 4 seqs / 48 toks / 1 batch | `--epochs 2 --lr 0.001` | exit 0 but **all head grads+weights NaN** (first step already NaN) |
| fresh build, rerun ×3 | same | `--epochs 1 --lr 0.0005` | run1 val NLL 0.694159 (finite), run2 0.693147 (finite), run3 **val NLL nan** |
| fresh build | 30 seqs / 107k toks / 30 batches | `--epochs 1` (no debug) | **SIGSEGV once**, then completed on a rerun with `V14DBG=1` (per-phase hipDeviceSynchronize + stderr prints): loss 3.33172 @ batch 25, snapshot 0 NaN, exit 0 |
| old prebuilt (ROCm 7.2-era binary) | 4 seqs / 48 toks | same small cmd | **SIGSEGV (139)** every time |
| g++ OpenMP CPU build | 4 seqs / 48 toks | same small cmd | **always clean**: val NLL 0.706357, temps 1.548, 0 NaN in all 125 snapshot tensors |
| fresh build (GPU), forward only | 2 val seqs | `--epochs 0` | **always clean**: val NLL = ln(2) = 0.693147 exactly, temps 0.8466 |
| fresh build (GPU) | 30 batches | with `V14DBG=1` syncs | clean (0 NaN / 125 tensors) |

### 3.2 NaN evidence map (corrupted small-batch run, epoch-2 snapshot, F32)

- Params NaN: **27 of 32** — w, __g__, __m__, __v__ ALL NaN for: both
  `head.layers.{0,1}.norm1/norm2`, `self_attn.in_proj/out_proj`,
  `linear1`, `scorer.0/1/3`, and `type_emb.weight` (partial: exactly 256/768
  elements = one of three qtype rows).
- Params NOT NaN: `head.layers.{0,1}.linear2.weight/bias` (all-zero — see
  BUG 2) and `__meta__`.
- Interpretation: clean gradients reach `linear2.dw/db` (computed first from
  saved forward activations), the poison enters at `linear2`'s **dx** output
  (`g1` grad) and flows upstream through gelu→linear1→LN2→attn→LN1→residual;
  `type_emb` gets NaN only in rows whose tokens' positions were processed by
  the corrupted region — i.e. the poison is POSITION-DEPENDENT within [0,T).
- AdamW propagates NaN from grads into m/v/w (NaN*0=NaN), which is why w/m/v
  all flip together.
- Validation NLL `-nan` and calibration temps pinned at 5.0 are downstream
  consequences (NaN scores → NaN NLL → degenerate grid search), not causes.

### 3.3 Additional observations / constraints on the bug

1. Host SIGSEGV (139), NOT an amdgpu VM page fault (nothing in the kernel
   log; the GPU FAULT report in the repo from a previous cycle was a device
   VM fault — this one is different).
2. The corrupted region must be in device buffers sized by **BT**
   (`cli.batch_tokens`, default 4096) while only T ≤ BT rows are written per
   batch: at T=48 the unwritten tail is 4048 rows; at T=3700 only 396 — and
   large-T runs are consistently clean while small-T runs are sometimes NaN.
3. All queue-mode kernels launch on the **default stream** (serialized), so a
   plain kernel→kernel race is unlikely; an OOB READ of garbage that is
   *sometimes* NaN-bit-patterned fits all observations (allocator reuse:
   the same buffers are re-written every batch, and the failing run is the
   run where the tail contains NaN patterns).
4. hipHostRegister failures are deliberately swallowed (see §6.3, `pin_host`)
   — pinning failing would only cost bandwidth, not NaNs, but is listed for
   completeness.
5. The queue head backward recycles buffers in place (e.g. `g1` as both dx
   output and gelu-bwd input/output, `s1v` in-place). In-place is fine on a
   serial stream; listed so you can check the in-place cases for
   read-after-partial-write within a SINGLE kernel launch (different threads,
   same buffer) — those WOULD be races inside one kernel.

## 4. BUG 2 — `linear2` weight/bias gradients never computed

In the backward layer loop (§6.8) the only `dw_db` launches per layer are:
`linear1`, `norm1`, `norm2`, `self_attn.out_proj`, `self_attn.in_proj`
(plus scorer.0/1/3 before the loop). There is NO
`kernel_dense_gemm_backward_dw_db_fdot2` for `linear2` — only its **dx**
(line 6341, first launch of the layer loop). Consequence: the second FFN
matmul of both head layers is frozen at its random init for the whole run.

Needed: the missing launch, correctly placed in the layer backward order —
note `linear2.dw` must be computed from the layer's OUTPUT gradient G and the
forward-saved `g1` (GELU output) BEFORE `g1` is overwritten by linear2's dx
(the current code already reuses `g1.data` as the dx output buffer, so
ordering matters: dw first, then dx, or use a scratch buffer).

## 5. Reproduction kit (all files under /tmp/qtest on the machine; regenerated by script)

---

### 5.1 `gen_inputs.py` — generates the tiny model + RTOK v2 files

```python
#!/usr/bin/env python3
"""Generate minimal queue-mode inputs: tiny ModernBERT desc + safetensors + RTOK v2 files."""
import struct, json, random, os

OUT = "/tmp/qtest"
os.makedirs(OUT, exist_ok=True)

D, D_KV, M, V, L = 256, 128, 512, 512, 2

# ---------------- tiny model description ----------------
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

# ---------------- safetensors (F32, 2-D shapes) ----------------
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

# ---------------- RTOK v2 files ----------------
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
        f.write(struct.pack(f"<{T}i", *([0] * T)))          # dummy targets (v2 ignores)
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
print("done:", sorted(os.listdir(OUT)))
```

### 5.2 `gen_big.py` — 30-sequence variant (large-T case)

```python
#!/usr/bin/env python3
"""Big train set: 30 seqs x 3500 toks -> ~30 batches at batch_tokens=4096."""
import struct, random

D_KV, V = 128, 512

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

r = random.Random(11)
seqs = []
for i in range(30):
    ln = 3400 + r.randrange(0, 400)
    k = 2 + (i % 4)                       # K = 2..5
    mp = sorted(r.sample(range(ln), k))
    seqs.append((ln, mp))
write_rtok_v2("/tmp/qtest/train_big.rtok", seqs, V,
              [i % 3 for i in range(30)],
              [i % 3 for i in range(30)], 5)
```

### 5.3 Commands and captured outputs

```bash
# inputs
python3 /tmp/qtest/gen_inputs.py
python3 /tmp/qtest/gen_big.py

# full gate suite (this PASSES - reference point)
hipcc -O3 -std=c++17 --offload-arch=gfx1030 -fopenmp -mavx2 -mf16c -mfma \
  -o /tmp/v15_gpu_fresh rocm_dp4a_and_fp16_dot2_gguf_lora_trainer_v1.5.cpp -lpthread
/tmp/v15_gpu_fresh served_model_runtime.model_desc        # exit 0, [Success]

# queue mode (BUG 1 reproducer, small batch)
cd /tmp/qtest
/tmp/v15_gpu_fresh --desc tiny.desc --weights tiny.safetensors \
  --rtok train.rtok --val-rtok val.rtok --out out --epochs 1 --lr 0.0005
# repeat ~3x: 2 runs end with finite "val NLL", 1 run prints "val NLL -nan"

# CPU control (always clean)
g++ -O3 -std=c++17 -fopenmp -mavx2 -mf16c -mfma \
  -o /tmp/v15_omp rocm_dp4a_and_fp16_dot2_gguf_lora_trainer_v1.5.cpp
/tmp/v15_omp --desc tiny.desc --weights tiny.safetensors \
  --rtok train.rtok --val-rtok val.rtok --out out_omp --epochs 1 --lr 0.0005
```

Captured queue-mode outputs:

```text
# GPU clean run:
[queue] modernbert_tiny L=2 D=256 lr=0.0005 epochs=1 batch_tokens=4096
[queue] real encoder loaded (15 tensors)
[queue] train 4 seqs 48 toks -> 1 batches; val 2 seqs
[queue] epoch 1/1 snapshot /tmp/qtest/out_r1/head-ep01.safetensors
[queue] val NLL 0.694159 acc 0 (0/2)          # finite, head moved slightly

# GPU corrupted run (same command):
[queue] val NLL -nan acc 0.5 (1/2)
[queue] temps: choice:2 5 | choice:3-5 5 | choice:6+ 5 | score:3-5 5 | noul:2 5
# -> snapshot head-ep01.safetensors: 27/32 params have w/__g__/__m__/__v__ all-NaN
# -> final export model.safetensors: fp32_to_fp16 turns those NaNs into 0xFC00 (-inf)

# CPU control (same inputs, always):
[queue] val NLL 0.706357 acc 0.5 (1/2)
[queue] temps: choice:2 1.54833 | choice:3-5 1.54833 | choice:6+ 1.54833 | score:3-5 1.54833 | noul:2 1.54833

# forward-only control (GPU, --epochs 0, head at random init):
[queue] val NLL 0.693147 acc 0.5 (1/2)        # exactly ln(2): forward is exact
[queue] temps: choice:2 0.846565 | ...

# large-T run (GPU, V14DBG=1 syncs on):
[queue] train 30 seqs 106971 toks -> 30 batches; val 0 seqs
[queue] e0 b24/30 step 25 loss 3.33172
[queue] DONE epochs=1 steps=30                # 0 NaN / 125 snapshot tensors
# without the debug syncs, the same command SIGSEGV'd once (nondeterministic)
```

### 5.4 Gate-suite reference (the parts that PASS - any fix must keep this green)

```text
--- [2] Gated DeltaNet (`GDN`), Top-k `MoE`, GRPO FD & Real-Scale Gate ---
  * GRPO Unclipped (PPO+KL) dL/dz  : -0.477409 | Finite-Diff: -0.477374
  * GRPO Clipped   (KL-only) dL/dz : 0.011253 | Finite-Diff: 0.011265
--- [3] Description-Driven (A1: modernbert | L=28, D=1024, lr=0.000600) Training ---
  Step  1 | pw50 BCE: 7.597944 | LM+MOPD: 5.868373 | GRPO: 0.293179
  Step 15 | pw50 BCE: 1.087313 | LM+MOPD: 5.511893 | GRPO: 0.200451
--- [5] Tokenizer Bridge & 100-Row Parity Gate (A2) ---
  * 100-Row Parity Final Loss (Native fdot2: 3.657746 vs PyTorch Ref: 3.657738)
--- [8] Laya MASK Option-Marker Head, Variable-K (2..5) CE & Calibration Gate ---
  * Option CE Training (20 steps)  : Loss 2.793333 -> 0.016020 | Argmax Acc: 100.000000%
  * Held-Out Calibration Metrics   : NLL 1.130588 -> 0.960557 | ECE 0.216967 -> 0.094168
[Success] All Gate-Checked Audit Items (PARTs 1-9 ...) Verified!
```

## 6. Relevant source — verbatim from `rocm_dp4a_and_fp16_dot2_gguf_lora_trainer_v1.5.cpp`

Line numbers are the ORIGINAL file's (use them as splice anchors in proposals).

### 6.1 Dual-compile context + `DeviceBuffer` (HIP vs CPU stubs), lines 81–170

The same source compiles as HIP (GPU) and as plain C++ (CPU). On CPU every
`hipXxx` is a host stub and `HIP_LAUNCH` just calls the function — kernels run
on the same host memory the code writes, which is why the CPU build cannot
observe uninitialized device memory.

```cpp
    81: #if defined(__HIPCC__)
    82: #include <hip/hip_runtime.h>
    83: #include <hip/hip_fp16.h>
    84: #define HIP_LAUNCH(kernel, grid, block, ...) \
    85:     hipLaunchKernelGGL(kernel, grid, block, 0, 0, __VA_ARGS__)
    86: #else
    87: #if defined(_OPENMP)
    88: #include <omp.h>
    89: #endif
    90: #define __device__
    91: #define __host__
    92: #define __global__
    93: #define __forceinline__ inline
    94: #define __shared__
    95: 
    96: struct dim3 {
    97:     uint32_t x, y, z;
    98:     dim3(uint32_t vx = 1, uint32_t vy = 1, uint32_t vz = 1) : x(vx), y(vy), z(vz) {}
    99: };
   100: 
   101: typedef int hipError_t;
   102: #define hipSuccess 0
   103: #define hipMemcpyHostToDevice 1
   104: #define hipMemcpyDeviceToHost 2
   105: #define HIP_LAUNCH(kernel, grid, block, ...) kernel(__VA_ARGS__)
   106: 
   107: inline hipError_t hipMallocManaged(void** ptr, size_t size) {
   108:     *ptr = std::aligned_alloc(64, (size + 63) & ~size_t(63));
   109:     return (*ptr != nullptr) ? hipSuccess : -1;
   110: }
   111: inline hipError_t hipFree(void* ptr) {
   112:     std::free(ptr);
   113:     return hipSuccess;
   114: }
   115: inline hipError_t hipMemcpy(void* dst, const void* src, size_t size, int) {
   116:     std::memcpy(dst, src, size);
   117:     return hipSuccess;
   118: }
   119: inline hipError_t hipMemset(void* dst, int val, size_t size) {
   120:     std::memset(dst, val, size);
   121:     return hipSuccess;
   122: }
   123: inline hipError_t hipDeviceSynchronize() { return hipSuccess; }
   124: #endif
   125: 
   126: inline uint32_t div_ceil(int total, int block_size = 64) {
   127:     return static_cast<uint32_t>((total + block_size - 1) / block_size);
   128: }
   129: 
   130: template <typename T>
   131: struct DeviceBuffer {
   132:     T* data = nullptr;
   133:     size_t count = 0;
   134: 
   135:     DeviceBuffer() = default;
   136:     explicit DeviceBuffer(size_t n) { allocate(n); }
   137:     ~DeviceBuffer() { release(); }
   138: 
   139:     DeviceBuffer(const DeviceBuffer&) = delete;
   140:     DeviceBuffer& operator=(const DeviceBuffer&) = delete;
   141:     DeviceBuffer(DeviceBuffer&& other) noexcept : data(other.data), count(other.count) {
   142:         other.data = nullptr;
   143:         other.count = 0;
   144:     }
   145:     DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
   146:         if (this != &other) {
   147:             release();
   148:             data = other.data;
   149:             count = other.count;
   150:             other.data = nullptr;
   151:             other.count = 0;
   152:         }
   153:         return *this;
   154:     }
   155: 
   156:     void allocate(size_t n) {
   157:         release();
   158:         count = n;
   159:         if (n > 0) {
   160:             hipMallocManaged(reinterpret_cast<void**>(&data), n * sizeof(T));
   161:             std::memset(data, 0, n * sizeof(T));
   162:         }
   163:     }
   164:     void release() {
   165:         if (data) {
   166:             hipFree(data);
   167:             data = nullptr;
   168:             count = 0;
   169:         }
   170:     }
```

### 6.2 The two GEMM-backward kernels used by every head dw/dx, lines 1377–1497

Suspect class: check every loop bound against the passed `T`/`M`/`rows`
arguments — an iteration over a BUFFER capacity instead of the valid row
count would exactly produce BUG 1's size dependence.

```cpp
  1377: __global__ void kernel_dense_gemm_backward_dx_fdot2(
  1378:     const float* __restrict__ grad_dy, // [B, N]
  1379:     const float* __restrict__ w,       // [N, K]
  1380:     float*       __restrict__ grad_dx, // [B, K]
  1381:     int B, int K, int N
  1382: ) {
  1383: #if defined(__HIP_DEVICE_COMPILE__)
  1384:     int k = blockIdx.x * blockDim.x + threadIdx.x;
  1385:     int b = blockIdx.y * blockDim.y + threadIdx.y;
  1386:     if (k < K && b < B) {
  1387:         float sum_dx = 0.0f;
  1388:         for (int n = 0; n + 1 < N; n += 2) {
  1389:             packed_half2 h_dy = {
  1390:                 fp32_to_fp16(grad_dy[b * N + n]),
  1391:                 fp32_to_fp16(grad_dy[b * N + n + 1])
  1392:             };
  1393:             packed_half2 h_w = {
  1394:                 fp32_to_fp16(w[n * K + k]),
  1395:                 fp32_to_fp16(w[(n + 1) * K + k])
  1396:             };
  1397:             sum_dx = rocm_fdot2(h_dy, h_w, sum_dx);
  1398:         }
  1399:         if (N & 1) {
  1400:             sum_dx += grad_dy[b * N + (N - 1)] * w[(N - 1) * K + k];
  1401:         }
  1402:         grad_dx[b * K + k] = sum_dx;
  1403:     }
  1404: #else
  1405:     #pragma omp parallel for collapse(2) schedule(static)
  1406:     for (int b = 0; b < B; ++b) {
  1407:         for (int k = 0; k < K; ++k) {
  1408:             float sum_dx = 0.0f;
  1409:             for (int n = 0; n + 1 < N; n += 2) {
  1410:                 packed_half2 h_dy = {
  1411:                     fp32_to_fp16(grad_dy[b * N + n]),
  1412:                     fp32_to_fp16(grad_dy[b * N + n + 1])
  1413:                 };
  1414:                 packed_half2 h_w = {
  1415:                     fp32_to_fp16(w[n * K + k]),
  1416:                     fp32_to_fp16(w[(n + 1) * K + k])
  1417:                 };
  1418:                 sum_dx = rocm_fdot2(h_dy, h_w, sum_dx);
  1419:             }
  1420:             if (N & 1) {
  1421:                 sum_dx += grad_dy[b * N + (N - 1)] * w[(N - 1) * K + k];
  1422:             }
  1423:             grad_dx[b * K + k] = sum_dx;
  1424:         }
  1425:     }
  1426: #endif
  1427: }
  1428: 
  1429: __global__ void kernel_dense_gemm_backward_dw_db_fdot2(
  1430:     const float* __restrict__ x,         // [B, K]
  1431:     const float* __restrict__ grad_dy,   // [B, N]
  1432:     float*       __restrict__ grad_w,    // [N, K]
  1433:     float*       __restrict__ grad_bias, // [N] (nullable)
  1434:     int B, int K, int N
  1435: ) {
  1436: #if defined(__HIP_DEVICE_COMPILE__)
  1437:     int idx = blockIdx.x * blockDim.x + threadIdx.x;
  1438:     if (idx < N * K) {
  1439:         int n = idx / K;
  1440:         int k = idx % K;
  1441:         float sum_w = 0.0f;
  1442:         for (int b = 0; b + 1 < B; b += 2) {
  1443:             packed_half2 h_dy = {
  1444:                 fp32_to_fp16(grad_dy[b * N + n]),
  1445:                 fp32_to_fp16(grad_dy[(b + 1) * N + n])
  1446:             };
  1447:             packed_half2 h_x = {
  1448:                 fp32_to_fp16(x[b * K + k]),
  1449:                 fp32_to_fp16(x[(b + 1) * K + k])
  1450:             };
  1451:             sum_w = rocm_fdot2(h_dy, h_x, sum_w);
  1452:         }
  1453:         if (B & 1) {
  1454:             sum_w += grad_dy[(B - 1) * N + n] * x[(B - 1) * K + k];
  1455:         }
  1456:         grad_w[idx] += sum_w;
  1457: 
  1458:         if (grad_bias != nullptr && k == 0) {
  1459:             float sum_b = 0.0f;
  1460:             for (int b = 0; b < B; ++b) sum_b += grad_dy[b * N + n];
  1461:             grad_bias[n] += sum_b;
  1462:         }
  1463:     }
  1464: #else
  1465:     #pragma omp parallel for schedule(static)
  1466:     for (int idx = 0; idx < N * K; ++idx) {
  1467:         int n = idx / K;
  1468:         int k = idx % K;
  1469:         float sum_w = 0.0f;
  1470:         for (int b = 0; b + 1 < B; b += 2) {
  1471:             packed_half2 h_dy = {
  1472:                 fp32_to_fp16(grad_dy[b * N + n]),
  1473:                 fp32_to_fp16(grad_dy[(b + 1) * N + n])
  1474:             };
  1475:             packed_half2 h_x = {
  1476:                 fp32_to_fp16(x[b * K + k]),
  1477:                 fp32_to_fp16(x[(b + 1) * K + k])
  1478:             };
  1479:             sum_w = rocm_fdot2(h_dy, h_x, sum_w);
  1480:         }
  1481:         if (B & 1) {
  1482:             sum_w += grad_dy[(B - 1) * N + n] * x[(B - 1) * K + k];
  1483:         }
  1484:         grad_w[idx] += sum_w;
  1485: 
  1486:         if (grad_bias != nullptr && k == 0) {
  1487:             float sum_b = 0.0f;
  1488:             for (int b = 0; b < B; ++b) sum_b += grad_dy[b * N + n];
  1489:             grad_bias[n] += sum_b;
  1490:         }
  1491:     }
  1492: #endif
  1493: }
  1494: 
  1495: // 4C. Numerically Stable Multi-Label `BCEWithLogitsLoss` with Per-Class `pos_weight` (`pw50`)
  1496: // Loss_i = (1 - y) * z + (1 + (pw - 1) * y) * (max(-z, 0) + log(1 + exp(-|z|)))
  1497: // dLoss/dz_i = ((1 + (pw - 1) * y) * sigmoid(z) - pw * y) / (B * C)
```

### 6.3 `kernel_vector_add`, stream zeroing, AdamW, lines 2551–2631

```cpp
  2551: __global__ void kernel_vector_add(
  2552:     float*       __restrict__ dst,
  2553:     const float* __restrict__ src_a,
  2554:     const float* __restrict__ src_b,
  2555:     int total_elements
  2556: ) {
  2557: #if defined(__HIP_DEVICE_COMPILE__)
  2558:     int i = blockIdx.x * blockDim.x + threadIdx.x;
  2559:     if (i < total_elements) dst[i] = src_a[i] + src_b[i];
  2560: #else
  2561:     #pragma omp parallel for schedule(static)
  2562:     for (int i = 0; i < total_elements; ++i) dst[i] = src_a[i] + src_b[i];
  2563: #endif
  2564: }
  2565: 
  2566: __global__ void kernel_vector_zero(
  2567:     float* __restrict__ dst,
  2568:     int total_elements
  2569: ) {
  2570: #if defined(__HIP_DEVICE_COMPILE__)
  2571:     int i = blockIdx.x * blockDim.x + threadIdx.x;
  2572:     if (i < total_elements) dst[i] = 0.0f;
  2573: #else
  2574:     #pragma omp parallel for schedule(static)
  2575:     for (int i = 0; i < total_elements; ++i) dst[i] = 0.0f;
  2576: #endif
  2577: }
  2578: 
  2579: inline void zero_device_buffer_in_stream(DeviceBuffer<float>& buf) {
  2580:     if (buf.data != nullptr && buf.count > 0) {
  2581:         HIP_LAUNCH(kernel_vector_zero, dim3(div_ceil(static_cast<int>(buf.count), 64)), dim3(64),
  2582:                    buf.data, static_cast<int>(buf.count));
  2583:     }
  2584: }
  2585: 
  2586: __global__ void kernel_adamw_step_fp32(
  2587:     float*       __restrict__ weights,
  2588:     const float* __restrict__ grads,
  2589:     float*       __restrict__ m,
  2590:     float*       __restrict__ v,
  2591:     int size, float lr, float beta1, float beta2, float eps, float weight_decay,
  2592:     float bias_corr1, float bias_corr2, float grad_clip_scale
  2593: ) {
  2594: #if defined(__HIP_DEVICE_COMPILE__)
  2595:     int i = blockIdx.x * blockDim.x + threadIdx.x;
  2596:     if (i < size) {
  2597:         float g = grads[i] * grad_clip_scale;
  2598:         float mi = beta1 * m[i] + (1.0f - beta1) * g;
  2599:         float vi = beta2 * v[i] + (1.0f - beta2) * (g * g);
  2600:         m[i] = mi;
  2601:         v[i] = vi;
  2602:         float m_hat = mi / bias_corr1;
  2603:         float v_hat = vi / bias_corr2;
  2604:         weights[i] -= lr * (m_hat / (sqrtf(v_hat) + eps) + weight_decay * weights[i]);
  2605:     }
  2606: #else
  2607:     #pragma omp parallel for schedule(static)
  2608:     for (int i = 0; i < size; ++i) {
  2609:         float g = grads[i] * grad_clip_scale;
  2610:         float mi = beta1 * m[i] + (1.0f - beta1) * g;
  2611:         float vi = beta2 * v[i] + (1.0f - beta2) * (g * g);
  2612:         m[i] = mi;
  2613:         v[i] = vi;
  2614:         float m_hat = mi / bias_corr1;
  2615:         float v_hat = vi / bias_corr2;
  2616:         weights[i] -= lr * (m_hat / (std::sqrt(v_hat) + eps) + weight_decay * weights[i]);
  2617:     }
  2618: #endif
  2619: }
  2620: 
  2621: inline void launch_adamw_step_fp32(
  2622:     float* weights, const float* grads, float* m, float* v,
  2623:     int size, float lr, float beta1, float beta2, float eps, float weight_decay,
  2624:     int step, float grad_clip_scale = 1.0f
  2625: ) {
  2626:     const float bias_corr1 = 1.0f - std::pow(beta1, static_cast<float>(step));
  2627:     const float bias_corr2 = 1.0f - std::pow(beta2, static_cast<float>(step));
  2628:     HIP_LAUNCH(kernel_adamw_step_fp32, dim3(div_ceil(size, 64)), dim3(64),
  2629:                weights, grads, m, v, size, lr, beta1, beta2, eps, weight_decay,
  2630:                bias_corr1, bias_corr2, grad_clip_scale);
  2631: }
```

### 6.4 `GPUWeightStreamStaging` (per-layer frozen-weight streaming), lines 3517–3576

```cpp
  3517: struct GPUWeightStreamStaging {
  3518:     DeviceFrozenGGUFMatrix d_w_q, d_w_k, d_w_v, d_w_o;
  3519:     DeviceFrozenGGUFMatrix d_w_gate, d_w_up, d_w_down;
  3520:     DeviceBuffer<uint16_t> d_ple_gathered_fp16;
  3521:     int currently_loaded_layer = -1;
  3522:     size_t total_streamed_bytes = 0;
  3523: 
  3524:     // A1 & A4: Description-driven staging allocation with per-tensor FrozenWeightDtype
  3525:     void allocate(const ServedModelDescription& desc, int T) {
  3526:         int D    = desc.d_model;
  3527:         int Dh   = D / desc.num_q_heads;
  3528:         int D_kv = desc.num_kv_heads * Dh;
  3529:         int M    = desc.ffn_hidden_dim;
  3530:         int nb_D = D / 32;
  3531:         int nb_M = M / 32;
  3532:         d_w_q.allocate(size_t(D)    * nb_D, desc.w_q_dtype);
  3533:         d_w_k.allocate(size_t(D_kv) * nb_D, desc.w_k_dtype);
  3534:         d_w_v.allocate(size_t(D_kv) * nb_D, desc.w_v_dtype);
  3535:         d_w_o.allocate(size_t(D)    * nb_D, desc.w_o_dtype);
  3536:         d_w_gate.allocate(size_t(M) * nb_D, desc.w_gate_dtype);
  3537:         d_w_up.allocate(size_t(M)   * nb_D, desc.w_up_dtype);
  3538:         d_w_down.allocate(size_t(D) * nb_M, desc.w_down_dtype);
  3539:         d_ple_gathered_fp16.allocate(size_t(T) * D);
  3540:     }
  3541: 
  3542:     void stream_layer_and_gather_ple_to_gpu(
  3543:         int layer_idx,
  3544:         const HostGGUFLayerWeights& host_w,
  3545:         const int* host_token_ids,
  3546:         int T, int D
  3547:     ) {
  3548:         if (currently_loaded_layer != layer_idx) {
  3549:             total_streamed_bytes += d_w_q.copy_from_host(host_w.w_q);
  3550:             total_streamed_bytes += d_w_k.copy_from_host(host_w.w_k);
  3551:             total_streamed_bytes += d_w_v.copy_from_host(host_w.w_v);
  3552:             total_streamed_bytes += d_w_o.copy_from_host(host_w.w_o);
  3553:             total_streamed_bytes += d_w_gate.copy_from_host(host_w.w_gate);
  3554:             total_streamed_bytes += d_w_up.copy_from_host(host_w.w_up);
  3555:             total_streamed_bytes += d_w_down.copy_from_host(host_w.w_down);
  3556:             currently_loaded_layer = layer_idx;
  3557:         }
  3558:         if (!host_w.host_ple_table_fp16.empty() && host_token_ids != nullptr) {
  3559:             for (int t = 0; t < T; ++t) {
  3560:                 int tok = host_token_ids[t];
  3561:                 std::memcpy(
  3562:                     d_ple_gathered_fp16.data + t * D,
  3563:                     host_w.host_ple_table_fp16.data() + tok * D,
  3564:                     D * sizeof(uint16_t)
  3565:                 );
  3566:             }
  3567:             total_streamed_bytes += T * D * sizeof(uint16_t);
  3568:         }
  3569:     }
  3570: };
  3571: 
  3572: inline void forward_single_transformer_layer(
  3573:     const float*                   x_in_ptr,
  3574:     float*                         x_out_ptr,
  3575:     SingleLayerWorkingTape&        t,
  3576:     const ResidentLoRALayerParams& p,
```

### 6.5 `TrainerCLIOptions` — queue CLI + defaults (note `batch_tokens = 4096`), lines 4909–4966

```cpp
  4909: struct TrainerCLIOptions {
  4910:     std::string desc_path     = "served_model_runtime.model_desc";
  4911:     std::string resume_path   = "";
  4912:     std::string rtok_path     = "";
  4913:     std::string val_rtok_path = "";
  4914:     std::string weights_path  = "";
  4915:     std::string out_dir       = "native_out";
  4916:     int         ckpt_every    = 4;
  4917:     int         keep_last     = 2;
  4918:     int         epochs        = 6;
  4919:     int         batch_tokens  = 4096;
  4920:     float       lr            = 6e-4f;
  4921: 
  4922:     // PART 9: low-rank predictor-head training
  4923:     bool        part9_mode      = false;
  4924:     std::string part9_warmstart = "";
  4925:     std::string part9_router    = "";
  4926:     std::string part9_moe       = "";
  4927:     int         part9_rank      = 64;
  4928:     int         part9_epochs    = 6;
  4929:     std::string part9_out       = "best-predictor-lowrank-f16.npz";
  4930: 
  4931:     void parse(int argc, char** argv) {
  4932:         for (int i = 1; i < argc; ++i) {
  4933:             std::string arg = argv[i];
  4934:             // PART 9: low-rank predictor-head training
  4935:             if (arg == "--predictor-train") { part9_mode = true; continue; }
  4936:             if (arg == "--warmstart" && i + 1 < argc) { part9_warmstart = argv[++i]; continue; }
  4937:             if (arg == "--router-trace" && i + 1 < argc) { part9_router = argv[++i]; continue; }
  4938:             if (arg == "--moe-trace" && i + 1 < argc) { part9_moe = argv[++i]; continue; }
  4939:             if (arg == "--rank9" && i + 1 < argc) { part9_rank = std::atoi(argv[++i]); continue; }
  4940:             if (arg == "--epochs9" && i + 1 < argc) { part9_epochs = std::atoi(argv[++i]); continue; }
  4941:             if (arg == "--out9" && i + 1 < argc) { part9_out = argv[++i]; continue; }
  4942: 
  4943:             if (arg == "--ckpt-every" && i + 1 < argc) {
  4944:                 ckpt_every = std::stoi(argv[++i]);
  4945:             } else if (arg == "--keep-last" && i + 1 < argc) {
  4946:                 keep_last = std::stoi(argv[++i]);
  4947:             } else if (arg == "--resume" && i + 1 < argc) {
  4948:                 resume_path = argv[++i];
  4949:             } else if (arg == "--desc" && i + 1 < argc) {
  4950:                 desc_path = argv[++i];
  4951:             } else if (arg == "--rtok" && i + 1 < argc) {
  4952:                 rtok_path = argv[++i];
  4953:             } else if (arg == "--val-rtok" && i + 1 < argc) {
  4954:                 val_rtok_path = argv[++i];
  4955:             } else if (arg == "--weights" && i + 1 < argc) {
  4956:                 weights_path = argv[++i];
  4957:             } else if (arg == "--out" && i + 1 < argc) {
  4958:                 out_dir = argv[++i];
  4959:             } else if (arg == "--epochs" && i + 1 < argc) {
  4960:                 epochs = std::stoi(argv[++i]);
  4961:             } else if (arg == "--batch-tokens" && i + 1 < argc) {
  4962:                 batch_tokens = std::stoi(argv[++i]);
  4963:             } else if (arg == "--lr" && i + 1 < argc) {
  4964:                 lr = std::stof(argv[++i]);
  4965:             } else if (!arg.empty() && arg[0] != '-') {
  4966:                 desc_path = arg;
```

### 6.6 safetensors reader + `TokenIdBridgeBatchV2` + RTOK v2 loader, lines 5007–5106

```cpp
  5007: struct StTensorInfo {
  5008:     std::string name;
  5009:     std::string dtype;
  5010:     size_t shape0 = 0, shape1 = 1;
  5011:     uint64_t off_begin = 0, off_end = 0;
  5012: };
  5013: 
  5014: inline bool parse_safetensors_header(const char* path, std::vector<StTensorInfo>& out, uint64_t& data_base) {
  5015:     std::ifstream f(path, std::ios::binary);
  5016:     if (!f) return false;
  5017:     uint64_t hlen = 0;
  5018:     f.read(reinterpret_cast<char*>(&hlen), 8);
  5019:     if (hlen == 0 || hlen > (100u << 20)) return false;
  5020:     std::string hdr(hlen, '\0');
  5021:     f.read(hdr.data(), static_cast<std::streamsize>(hlen));
  5022:     data_base = 8 + hlen;
  5023:     size_t i = 0;
  5024:     while (true) {
  5025:         size_t k0 = hdr.find('"', i);
  5026:         if (k0 == std::string::npos) break;
  5027:         size_t k1 = hdr.find('"', k0 + 1);
  5028:         std::string key = hdr.substr(k0 + 1, k1 - k0 - 1);
  5029:         i = k1 + 1;
  5030:         if (key == "__metadata__") { i = hdr.find('}', i) + 1; continue; }
  5031:         StTensorInfo t;
  5032:         t.name = key;
  5033:         size_t dp = hdr.find("\"dtype\"", i);
  5034:         size_t q0 = hdr.find('"', dp + 7);
  5035:         size_t q1 = hdr.find('"', q0 + 1);
  5036:         t.dtype = hdr.substr(q0 + 1, q1 - q0 - 1);
  5037:         size_t sp = hdr.find('[', hdr.find("\"shape\"", i));
  5038:         size_t cm = hdr.find(',', sp);
  5039:         t.shape0 = std::strtoull(hdr.substr(sp + 1, cm - sp - 1).c_str(), nullptr, 10);
  5040:         size_t sb = hdr.find(']', cm);
  5041:         std::string s1 = hdr.substr(cm + 1, sb - cm - 1);
  5042:         t.shape1 = s1.find_first_not_of(" \t\n") == std::string::npos ? 1 : std::strtoull(s1.c_str(), nullptr, 10);
  5043:         size_t op = hdr.find('[', hdr.find("\"data_offsets\"", i));
  5044:         size_t oc = hdr.find(',', op);
  5045:         size_t ob = hdr.find(']', oc);
  5046:         t.off_begin = std::strtoull(hdr.substr(op + 1, oc - op - 1).c_str(), nullptr, 10);
  5047:         t.off_end   = std::strtoull(hdr.substr(oc + 1, ob - oc - 1).c_str(), nullptr, 10);
  5048:         out.push_back(t);
  5049:         i = hdr.find('}', ob);
  5050:         if (i == std::string::npos) break;
  5051:     }
  5052:     return !out.empty();
  5053: }
  5054: 
  5055: inline bool read_st_tensor_fp32(std::ifstream& f, uint64_t data_base, const StTensorInfo& t, std::vector<float>& dst) {
  5056:     size_t n = t.shape0 * t.shape1;
  5057:     dst.resize(n);
  5058:     f.clear();
  5059:     f.seekg(static_cast<std::streamoff>(data_base + t.off_begin));
  5060:     if (t.dtype == "F32") {
  5061:         f.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(n * 4));
  5062:     } else if (t.dtype == "F16") {
  5063:         std::vector<uint16_t> h(n);
  5064:         f.read(reinterpret_cast<char*>(h.data()), static_cast<std::streamsize>(n * 2));
  5065:         for (size_t i = 0; i < n; ++i) dst[i] = host_fp16_to_fp32(h[i]);
  5066:     } else {
  5067:         return false;
  5068:     }
  5069:     return true;
  5070: }
  5071: 
  5072: // ---- 9.2 rtok v2 ------------------------------------------------------------
  5073: struct TokenIdBridgeBatchV2 {
  5074:     uint32_t num_sequences = 0, total_tokens = 0, vocab_size = 0;
  5075:     std::vector<int> cu_seqlens, input_token_ids;
  5076:     std::vector<int> n_markers, gold, qtype;   // per sequence
  5077:     std::vector<int> marker_pos;               // per-seq local token positions
  5078: };
  5079: 
  5080: inline bool load_token_id_bridge_file_v2(const char* path, TokenIdBridgeBatchV2& out) {
  5081:     FILE* fp = std::fopen(path, "rb");
  5082:     if (!fp) return false;
  5083:     RTokBinHeader hdr{};
  5084:     if (std::fread(&hdr, sizeof(RTokBinHeader), 1, fp) != 1 ||
  5085:         std::memcmp(hdr.magic, "RTOK", 4) != 0 || hdr.version != 2) {
  5086:         std::fclose(fp);
  5087:         return false;
  5088:     }
  5089:     out.num_sequences = hdr.num_sequences;
  5090:     out.total_tokens  = hdr.total_tokens;
  5091:     out.vocab_size    = hdr.vocab_size;
  5092:     out.cu_seqlens.resize(hdr.num_sequences + 1);
  5093:     out.input_token_ids.resize(hdr.total_tokens);
  5094:     out.n_markers.resize(hdr.num_sequences);
  5095:     out.gold.resize(hdr.num_sequences);
  5096:     out.qtype.resize(hdr.num_sequences);
  5097:     uint32_t m_tot = 0;
  5098:     bool ok = std::fread(out.cu_seqlens.data(), 4, hdr.num_sequences + 1, fp) == hdr.num_sequences + 1 &&
  5099:               std::fread(out.input_token_ids.data(), 4, hdr.total_tokens, fp) == hdr.total_tokens;
  5100:     std::vector<int> dummy_targets(hdr.total_tokens);
  5101:     ok = ok && std::fread(dummy_targets.data(), 4, hdr.total_tokens, fp) == hdr.total_tokens;
  5102:     ok = ok && std::fread(out.n_markers.data(), 4, hdr.num_sequences, fp) == hdr.num_sequences &&
  5103:                 std::fread(out.gold.data(), 4, hdr.num_sequences, fp) == hdr.num_sequences &&
  5104:                 std::fread(out.qtype.data(), 4, hdr.num_sequences, fp) == hdr.num_sequences;
  5105:     for (uint32_t s = 0; s < hdr.num_sequences; ++s) m_tot += static_cast<uint32_t>(out.n_markers[s]);
  5106:     out.marker_pos.resize(m_tot);
```

### 6.7 LayerNorm fwd/bwd + GELU + type_emb/gather/add_rows kernels, lines 5113–5223

`kernel_layernorm_bwd_wb` loops `t < T` correctly — compare that discipline
against every other reduction.

```cpp
  5113: __global__ void kernel_layernorm_fwd(const float* __restrict__ x, const float* __restrict__ w,
  5114:                                      const float* __restrict__ b, float* __restrict__ out,
  5115:                                      float* __restrict__ mean, float* __restrict__ rstd,
  5116:                                      int T, int D, float eps) {
  5117:     int t = blockIdx.x;
  5118:     __shared__ float red[64];
  5119:     float s1 = 0.f, s2 = 0.f;
  5120:     for (int d = threadIdx.x; d < D; d += 64) { float v = x[t * D + d]; s1 += v; s2 += v * v; }
  5121:     red[threadIdx.x] = s1; __syncthreads();
  5122:     for (int s = 32; s > 0; s >>= 1) { if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s]; __syncthreads(); }
  5123:     float m = red[0] / D; red[threadIdx.x] = s2; __syncthreads();
  5124:     for (int s = 32; s > 0; s >>= 1) { if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s]; __syncthreads(); }
  5125:     float var = red[0] / D - m * m;
  5126:     float rs = rsqrtf(var + eps);
  5127:     if (threadIdx.x == 0) { mean[t] = m; rstd[t] = rs; }
  5128:     for (int d = threadIdx.x; d < D; d += 64) {
  5129:         float nh = (x[t * D + d] - m) * rs;
  5130:         out[t * D + d] = nh * w[d] + (b != nullptr ? b[d] : 0.f);
  5131:     }
  5132: }
  5133: 
  5134: __global__ void kernel_layernorm_bwd_dx(const float* __restrict__ dy, const float* __restrict__ x,
  5135:                                         const float* __restrict__ w, const float* __restrict__ mean,
  5136:                                         const float* __restrict__ rstd, float* __restrict__ dx,
  5137:                                         int T, int D) {
  5138:     int t = blockIdx.x;
  5139:     __shared__ float red[64];
  5140:     float m = mean[t], rs = rstd[t];
  5141:     float a1 = 0.f, a2 = 0.f;
  5142:     for (int d = threadIdx.x; d < D; d += 64) {
  5143:         float dyw = dy[t * D + d] * w[d];
  5144:         a1 += dyw;
  5145:         a2 += dyw * (x[t * D + d] - m) * rs;
  5146:     }
  5147:     red[threadIdx.x] = a1; __syncthreads();
  5148:     for (int s = 32; s > 0; s >>= 1) { if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s]; __syncthreads(); }
  5149:     float s1 = red[0] / D; red[threadIdx.x] = a2; __syncthreads();
  5150:     for (int s = 32; s > 0; s >>= 1) { if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s]; __syncthreads(); }
  5151:     float s2 = red[0] / D;
  5152:     for (int d = threadIdx.x; d < D; d += 64) {
  5153:         float xhat = (x[t * D + d] - m) * rs;
  5154:         dx[t * D + d] = rs * (dy[t * D + d] * w[d] - s1 - xhat * s2);
  5155:     }
  5156: }
  5157: 
  5158: __global__ void kernel_layernorm_bwd_wb(const float* __restrict__ dy, const float* __restrict__ x,
  5159:                                         const float* __restrict__ mean, const float* __restrict__ rstd,
  5160:                                         float* __restrict__ dw, float* __restrict__ db, int T, int D) {
  5161:     int d = blockIdx.x * blockDim.x + threadIdx.x;
  5162:     if (d >= D) return;
  5163:     float a1 = 0.f, a2 = 0.f;
  5164:     for (int t = 0; t < T; ++t) {
  5165:         float dyv = dy[t * D + d];
  5166:         a1 += dyv;
  5167:         a2 += dyv * (x[t * D + d] - mean[t]) * rstd[t];
  5168:     }
  5169:     dw[d] = a2;
  5170:     db[d] = a1;
  5171: }
  5172: 
  5173: __global__ void kernel_gelu_fwd(const float* __restrict__ x, float* __restrict__ y, int n) {
  5174:     int i = blockIdx.x * blockDim.x + threadIdx.x;
  5175:     if (i < n) y[i] = 0.5f * x[i] * (1.f + erff(x[i] * 0.70710678118f));
  5176: }
  5177: 
  5178: __global__ void kernel_gelu_bwd(const float* __restrict__ dy, const float* __restrict__ x,
  5179:                                 float* __restrict__ dx, int n) {
  5180:     int i = blockIdx.x * blockDim.x + threadIdx.x;
  5181:     if (i < n) {
  5182:         float xv = x[i];
  5183:         float e = erff(xv * 0.70710678118f);
  5184:         float dval = 0.5f * (1.f + e) + xv * expf(-0.5f * xv * xv) * 0.39894228040f;
  5185:         dx[i] = dy[i] * dval;
  5186:     }
  5187: }
  5188: 
  5189: __global__ void kernel_add_qtype_emb(float* __restrict__ h, const float* __restrict__ temb,
  5190:                                      const int* __restrict__ tok_qt, int T, int D) {
  5191:     int idx = blockIdx.x * blockDim.x + threadIdx.x;
  5192:     if (idx < T * D) h[idx] += temb[tok_qt[idx / D] * D + (idx % D)];
  5193: }
  5194: 
  5195: __global__ void kernel_type_emb_bwd(const float* __restrict__ dh, const int* __restrict__ tok_qt,
  5196:                                     float* __restrict__ dtemb, int T, int D) {
  5197:     int d = blockIdx.x * blockDim.x + threadIdx.x;
  5198:     if (d >= D) return;
  5199:     for (int qt = 0; qt < 3; ++qt) {
  5200:         float a = 0.f;
  5201:         for (int t = 0; t < T; ++t) if (tok_qt[t] == qt) a += dh[t * D + d];
  5202:         dtemb[qt * D + d] = a;
  5203:     }
  5204: }
  5205: 
  5206: __global__ void kernel_gather_rows(const float* __restrict__ src, const int* __restrict__ pos,
  5207:                                    float* __restrict__ dst, int M, int D) {
  5208:     int idx = blockIdx.x * blockDim.x + threadIdx.x;
  5209:     if (idx < M * D) dst[idx] = src[static_cast<int64_t>(pos[idx / D]) * D + (idx % D)];
  5210: }
  5211: 
  5212: __global__ void kernel_add_rows(float* __restrict__ dst, const float* __restrict__ src,
  5213:                                 const int* __restrict__ pos, int M, int D) {
  5214:     int idx = blockIdx.x * blockDim.x + threadIdx.x;
  5215:     if (idx < M * D) dst[static_cast<int64_t>(pos[idx / D]) * D + (idx % D)] += src[idx];
  5216: }
  5217: 
  5218: // head MHA per sequence: x [L,1024] -> qkv already projected; P [H,L,L] fp16 cache
  5219: 
  5220: // v1.5: softmax-prob recompute — the 452 MB Pcache is gone. Row stats (M_t, S_t)
  5221: // are written once by the forward and reused by every backward kernel, which
  5222: // recompute p(t,s) = exp(s(t,s)-M_t)/S_t on the fly. 64 lanes/block.
  5223: 
```

### 6.8 Head MHA fwd + all four backward kernels, lines 5224–5383

Prime suspects for small-L behavior: block reduction over 64 lanes while
`L` can be as small as 2, `__shared__ float sc[3840]` capacity vs `L`, and
early `return` guards interacting with `__syncthreads()`.

```cpp
  5224: __global__ void kernel_head_mha_fwd(const float* __restrict__ qkv, float* __restrict__ attn_out,
  5225:                                     float* __restrict__ mrow, float* __restrict__ srow,
  5226:                                     int L, int H, int Dh) {
  5227:     const int t = blockIdx.x, h = blockIdx.y, e = threadIdx.x;
  5228:     if (t >= L || e >= Dh || Dh > 64) return;
  5229:     __shared__ float red[64];
  5230:     __shared__ float sc[3840];
  5231:     const float* q = qkv + (int64_t)t * 3 * H * Dh + h * Dh;
  5232:     const float inv8 = rsqrtf((float)Dh);
  5233:     for (int s = 0; s < L; ++s) {
  5234:         const float* k = qkv + (int64_t)s * 3 * H * Dh + H * Dh + h * Dh;
  5235:         red[e] = q[e] * k[e];
  5236:         __syncthreads();
  5237:         for (int o = 32; o > 0; o >>= 1) { if (e < o) red[e] += red[e + o]; __syncthreads(); }
  5238:         if (e == 0) sc[s] = red[0] * inv8;
  5239:         __syncthreads();
  5240:     }
  5241:     float mx = -3e30f;
  5242:     for (int s = e; s < L; s += 64) mx = fmaxf(mx, sc[s]);
  5243:     red[e] = mx;
  5244:     __syncthreads();
  5245:     for (int o = 32; o > 0; o >>= 1) { if (e < o) red[e] = fmaxf(red[e], red[e + o]); __syncthreads(); }
  5246:     const float M = red[0];
  5247:     __syncthreads();
  5248:     float su = 0.f;
  5249:     for (int s = e; s < L; s += 64) su += expf(sc[s] - M);
  5250:     red[e] = su;
  5251:     __syncthreads();
  5252:     for (int o = 32; o > 0; o >>= 1) { if (e < o) red[e] += red[e + o]; __syncthreads(); }
  5253:     const float S = red[0];
  5254:     if (e == 0) { mrow[(int64_t)t * H + h] = M; srow[(int64_t)t * H + h] = S; }
  5255:     const float invS = 1.f / S;
  5256:     float acc = 0.f;
  5257:     for (int s = 0; s < L; ++s) {
  5258:         const float p = expf(sc[s] - M) * invS;
  5259:         const float* v = qkv + (int64_t)s * 3 * H * Dh + 2 * H * Dh + h * Dh;
  5260:         acc += p * v[e];
  5261:     }
  5262:     attn_out[(int64_t)t * H * Dh + h * Dh + e] = acc;
  5263: }
  5264: 
  5265: __global__ void kernel_head_mha_bwd_D(const float* __restrict__ dout, const float* __restrict__ qkv,
  5266:                                       float* __restrict__ Drow, const float* __restrict__ mrow,
  5267:                                       const float* __restrict__ srow, int L, int H, int Dh) {
  5268:     const int t = blockIdx.x, h = blockIdx.y, e = threadIdx.x;
  5269:     if (t >= L || e >= Dh || Dh > 64) return;
  5270:     __shared__ float red[64];
  5271:     __shared__ float sc[3840];
  5272:     const float* q = qkv + (int64_t)t * 3 * H * Dh + h * Dh;
  5273:     const float inv8 = rsqrtf((float)Dh);
  5274:     for (int s = 0; s < L; ++s) {
  5275:         const float* k = qkv + (int64_t)s * 3 * H * Dh + H * Dh + h * Dh;
  5276:         red[e] = q[e] * k[e]; __syncthreads();
  5277:         for (int o = 32; o > 0; o >>= 1) { if (e < o) red[e] += red[e + o]; __syncthreads(); }
  5278:         if (e == 0) sc[s] = red[0] * inv8;
  5279:         __syncthreads();
  5280:     }
  5281:     const float M = mrow[(int64_t)t * H + h], S = srow[(int64_t)t * H + h];
  5282:     const float* dol = dout + (int64_t)t * H * Dh + h * Dh;
  5283:     float acc = 0.f;
  5284:     for (int s = 0; s < L; ++s) {
  5285:         const float p = expf(sc[s] - M) / S;
  5286:         const float* v = qkv + (int64_t)s * 3 * H * Dh + 2 * H * Dh + h * Dh;
  5287:         red[e] = dol[e] * v[e]; __syncthreads();
  5288:         for (int o = 32; o > 0; o >>= 1) { if (e < o) red[e] += red[e + o]; __syncthreads(); }
  5289:         if (e == 0) acc += p * red[0];
  5290:         __syncthreads();
  5291:     }
  5292:     if (e == 0) Drow[(int64_t)t * H + h] = acc;
  5293: }
  5294: 
  5295: __global__ void kernel_head_mha_bwd_dq(const float* __restrict__ dout, const float* __restrict__ qkv,
  5296:                                        const float* __restrict__ Drow, const float* __restrict__ mrow,
  5297:                                        const float* __restrict__ srow, float* __restrict__ dqkv,
  5298:                                        int L, int H, int Dh) {
  5299:     const int t = blockIdx.x, h = blockIdx.y, e = threadIdx.x;
  5300:     if (t >= L || e >= Dh || Dh > 64) return;
  5301:     __shared__ float red[64];
  5302:     __shared__ float sc[3840];
  5303:     const float* q = qkv + (int64_t)t * 3 * H * Dh + h * Dh;
  5304:     const float inv8 = rsqrtf((float)Dh);
  5305:     for (int s = 0; s < L; ++s) {
  5306:         const float* k = qkv + (int64_t)s * 3 * H * Dh + H * Dh + h * Dh;
  5307:         red[e] = q[e] * k[e]; __syncthreads();
  5308:         for (int o = 32; o > 0; o >>= 1) { if (e < o) red[e] += red[e + o]; __syncthreads(); }
  5309:         if (e == 0) sc[s] = red[0] * inv8;
  5310:         __syncthreads();
  5311:     }
  5312:     const float M = mrow[(int64_t)t * H + h], S = srow[(int64_t)t * H + h];
  5313:     const float Dt = Drow[(int64_t)t * H + h];
  5314:     const float* dol = dout + (int64_t)t * H * Dh + h * Dh;
  5315:     float acc = 0.f;
  5316:     for (int s = 0; s < L; ++s) {
  5317:         const float* v = qkv + (int64_t)s * 3 * H * Dh + 2 * H * Dh + h * Dh;
  5318:         red[e] = dol[e] * v[e]; __syncthreads();
  5319:         for (int o = 32; o > 0; o >>= 1) { if (e < o) red[e] += red[e + o]; __syncthreads(); }
  5320:         const float ds = expf(sc[s] - M) / S * (red[0] - Dt) * inv8;
  5321:         const float* k = qkv + (int64_t)s * 3 * H * Dh + H * Dh + h * Dh;
  5322:         acc += ds * k[e];
  5323:         __syncthreads();
  5324:     }
  5325:     dqkv[(int64_t)t * 3 * H * Dh + h * Dh + e] += acc;
  5326: }
  5327: 
  5328: __global__ void kernel_head_mha_bwd_dk(const float* __restrict__ dout, const float* __restrict__ qkv,
  5329:                                        const float* __restrict__ Drow, const float* __restrict__ mrow,
  5330:                                        const float* __restrict__ srow, float* __restrict__ dqkv,
  5331:                                        int L, int H, int Dh) {
  5332:     const int s = blockIdx.x, h = blockIdx.y, e = threadIdx.x;
  5333:     if (s >= L || e >= Dh || Dh > 64) return;
  5334:     __shared__ float red[64];
  5335:     const float* k = qkv + (int64_t)s * 3 * H * Dh + H * Dh + h * Dh;
  5336:     const float* v = qkv + (int64_t)s * 3 * H * Dh + 2 * H * Dh + h * Dh;
  5337:     const float inv8 = rsqrtf((float)Dh);
  5338:     float acc = 0.f;
  5339:     for (int t = 0; t < L; ++t) {
  5340:         const float* q = qkv + (int64_t)t * 3 * H * Dh + h * Dh;
  5341:         red[e] = q[e] * k[e]; __syncthreads();
  5342:         for (int o = 32; o > 0; o >>= 1) { if (e < o) red[e] += red[e + o]; __syncthreads(); }
  5343:         const float M = mrow[(int64_t)t * H + h], S = srow[(int64_t)t * H + h];
  5344:         const float p = expf(red[0] * inv8 - M) / S;
  5345:         const float* dol = dout + (int64_t)t * H * Dh + h * Dh;
  5346:         red[e] = dol[e] * v[e]; __syncthreads();
  5347:         for (int o = 32; o > 0; o >>= 1) { if (e < o) red[e] += red[e + o]; __syncthreads(); }
  5348:         const float Dl = Drow[(int64_t)t * H + h];
  5349:         const float ds = p * (red[0] - Dl) * inv8;
  5350:         acc += ds * q[e];
  5351:         __syncthreads();
  5352:     }
  5353:     dqkv[(int64_t)s * 3 * H * Dh + H * Dh + h * Dh + e] += acc;
  5354: }
  5355: 
  5356: __global__ void kernel_head_mha_bwd_dv(const float* __restrict__ dout, const float* __restrict__ qkv,
  5357:                                        const float* __restrict__ mrow, const float* __restrict__ srow,
  5358:                                        float* __restrict__ dqkv, int L, int H, int Dh) {
  5359:     const int s = blockIdx.x, h = blockIdx.y, e = threadIdx.x;
  5360:     if (s >= L || e >= Dh || Dh > 64) return;
  5361:     __shared__ float red[64];
  5362:     const float* k = qkv + (int64_t)s * 3 * H * Dh + H * Dh + h * Dh;
  5363:     const float inv8 = rsqrtf((float)Dh);
  5364:     float acc = 0.f;
  5365:     for (int t = 0; t < L; ++t) {
  5366:         const float* q = qkv + (int64_t)t * 3 * H * Dh + h * Dh;
  5367:         red[e] = q[e] * k[e]; __syncthreads();
  5368:         for (int o = 32; o > 0; o >>= 1) { if (e < o) red[e] += red[e + o]; __syncthreads(); }
  5369:         const float M = mrow[(int64_t)t * H + h], S = srow[(int64_t)t * H + h];
  5370:         const float p = expf(red[0] * inv8 - M) / S;
  5371:         acc += p * dout[(int64_t)t * H * Dh + h * Dh + e];
  5372:         __syncthreads();
  5373:     }
  5374:     dqkv[(int64_t)s * 3 * H * Dh + 2 * H * Dh + h * Dh + e] += acc;
  5375: }
  5376: 
  5377: int run_laya_queue_mode(TrainerCLIOptions& cli);
  5378: 
  5379: // ---- 9.4 queue mode ---------------------------------------------------------
  5380: namespace laya_queue {
  5381: 
  5382: // plain device-memory buffer (no managed paging — see v1.5 changelog)
  5383: template <typename T>
```

### 6.9 `GpuBuf`, `Arena` (bump allocator), `QueueHead`, `torch_init_head`, lines 5384–5505

```cpp
  5384: struct GpuBuf {
  5385:     T* data = nullptr;
  5386:     size_t n = 0;
  5387:     bool owned = false;
  5388:     explicit GpuBuf(size_t count = 0) { owned = count > 0; allocate(count); }
  5389:     GpuBuf(T* p, size_t count) : data(p), n(count), owned(false) {}  // non-owning view
  5390:     GpuBuf(GpuBuf&& o) : data(o.data), n(o.n), owned(o.owned) { o.data = nullptr; o.n = 0; o.owned = false; }
  5391:     GpuBuf& operator=(GpuBuf&& o) { if (data) hipFree(data); data = o.data; n = o.n; o.data = nullptr; o.n = 0; return *this; }
  5392:     void allocate(size_t count) {
  5393:         n = count;
  5394:         if (count && hipMalloc(&data, count * sizeof(T)) != hipSuccess) {
  5395:             std::cerr << "[v1.5] hipMalloc failed for " << (count * sizeof(T)) << " bytes\n";
  5396:             exit(3);
  5397:         }
  5398:     }
  5399:     size_t bytes() const { return n * sizeof(T); }
  5400:     ~GpuBuf() { if (data && owned) hipFree(data); }
  5401:     GpuBuf(const GpuBuf&) = delete;
  5402:     GpuBuf& operator=(const GpuBuf&) = delete;
  5403: };
  5404: 
  5405: // v1.5: bump arena — scratch slices share one device allocation and the
  5406: // encoder/head phases reuse each other's memory (lifetimes are disjoint)
  5407: struct Arena {
  5408:     GpuBuf<char> buf;
  5409:     size_t off = 0;
  5410:     explicit Arena(size_t bytes) : buf(bytes) {}
  5411:     template <typename T>
  5412:     T* slice(size_t count) {
  5413:         size_t al = (off + 127u) & ~size_t(127u);
  5414:         off = al + count * sizeof(T);
  5415:         return reinterpret_cast<T*>(buf.data + al);
  5416:     }
  5417:     void check(const char* tag) {
  5418:         if (off > buf.bytes()) {
  5419:             std::cerr << "[v1.5] arena overflow (" << tag << "): " << off << " > " << buf.bytes() << "\n";
  5420:             exit(3);
  5421:         }
  5422:     }
  5423: };
  5424: 
  5425: struct QParam {
  5426:     DeviceBuffer<float> w, g, m, v;
  5427:     std::string name;
  5428:     int rows = 0, cols = 0;
  5429: };
  5430: 
  5431: struct QueueHead {
  5432:     std::vector<QParam> params;
  5433:     QParam* add(const std::string& name, int rows, int cols) {
  5434:         QParam p;
  5435:         p.name = name; p.rows = rows; p.cols = cols;
  5436:         p.w.allocate(rows * cols); p.g.allocate(rows * cols);
  5437:         p.m.allocate(rows * cols); p.v.allocate(rows * cols);
  5438:         params.push_back(std::move(p));
  5439:         return &params.back();
  5440:     }
  5441:     QParam* get(const std::string& n) {
  5442:         for (auto& p : params) if (p.name == n) return &p;
  5443:         std::cerr << "[queue] missing param " << n << "\n";
  5444:         exit(2);
  5445:     }
  5446: };
  5447: 
  5448: inline float rnd_uniform(std::mt19937& rng, float bound) {
  5449:     std::uniform_real_distribution<float> d(-bound, bound);
  5450:     return d(rng);
  5451: }
  5452: 
  5453: inline void torch_init_head(QueueHead& head, unsigned seed) {
  5454:     std::mt19937 rng(seed);
  5455:     std::normal_distribution<float> nd(0.f, 1.f);
  5456:     for (auto& p : head.params) {
  5457:         std::vector<float> h(size_t(p.rows) * p.cols);
  5458:         bool is_norm = p.name.find("norm") != std::string::npos;
  5459:         bool is_bias = p.name.find(".bias") != std::string::npos;
  5460:         bool is_type = p.name == "type_emb.weight";
  5461:         bool is_xavier = p.name.find("self_attn.") != std::string::npos && !is_bias;
  5462:         bool is_kaiming = !is_norm && !is_bias && !is_type && !is_xavier;
  5463:         for (auto& v : h) {
  5464:             if (is_norm) v = is_bias ? 0.f : 1.f;
  5465:             else if (is_type) v = nd(rng);
  5466:             else if (is_xavier) v = rnd_uniform(rng, std::sqrt(6.f / float(p.rows + p.cols)));
  5467:             else if (is_kaiming) v = rnd_uniform(rng, 1.f / std::sqrt(float(p.cols)));
  5468:             else v = rnd_uniform(rng, 1.f / std::sqrt(float(p.cols)));
  5469:         }
  5470:         hipMemcpy(p.w.data, h.data(), h.size() * 4, hipMemcpyHostToDevice);
  5471:         std::vector<float> z(h.size(), 0.f);
  5472:         hipMemcpy(p.g.data, z.data(), 4 * z.size(), hipMemcpyHostToDevice);
  5473:         hipMemcpy(p.m.data, z.data(), 4 * z.size(), hipMemcpyHostToDevice);
  5474:         hipMemcpy(p.v.data, z.data(), 4 * z.size(), hipMemcpyHostToDevice);
  5475:     }
  5476: }
  5477: 
  5478: struct StWriterTensor { std::string name, dtype; size_t r, c; const void* data; };
  5479: 
  5480: inline bool write_safetensors_from(const std::string& path, const std::vector<StWriterTensor>& ts) {
  5481:     std::ofstream f(path, std::ios::binary);
  5482:     if (!f) return false;
  5483:     uint64_t off = 0;
  5484:     std::string hdr = "{";
  5485:     char buf[512];
  5486:     for (size_t i = 0; i < ts.size(); ++i) {
  5487:         uint64_t bytes = uint64_t(ts[i].r) * ts[i].c * (ts[i].dtype == "F16" ? 2 : 4);
  5488:         std::snprintf(buf, sizeof(buf), "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%zu,%zu],\"data_offsets\":[%llu,%llu]}",
  5489:                       i ? "," : "", ts[i].name.c_str(), ts[i].dtype.c_str(), ts[i].r, ts[i].c,
  5490:                       (unsigned long long)off, (unsigned long long)(off + bytes));
  5491:         hdr += buf;
  5492:         off += bytes;
  5493:     }
  5494:     hdr += "}";
  5495:     while (hdr.size() % 8 != 0) hdr += " ";
  5496:     uint64_t hlen = hdr.size();
  5497:     f.write(reinterpret_cast<const char*>(&hlen), 8);
  5498:     f.write(hdr.data(), std::streamsize(hdr.size()));
  5499:     for (auto& t : ts) {
  5500:         uint64_t bytes = uint64_t(t.r) * t.c * (t.dtype == "F16" ? 2 : 4);
  5501:         f.write(reinterpret_cast<const char*>(t.data), std::streamsize(bytes));
  5502:     }
  5503:     return bool(f);
  5504: }
  5505: 
```

### 6.10 Host option-CE producing `gsc` (the top of the backward chain), lines 5666–5723

Runs on the HOST from scores copied D2H; cannot itself read device garbage,
but its output multiplies whatever came down — NaN scores → NaN grads here.

```cpp
  5666: inline LayaStepMetrics compute_laya_variable_k_option_ce_and_backward(
  5667:     const float* opt_scores,
  5668:     const int*   opt_cu_seqlens,
  5669:     const int*   gold_option_idx,
  5670:     float*       out_opt_probs,
  5671:     float*       out_grad_scores,
  5672:     int B,
  5673:     const float* per_question_temp = nullptr
  5674: ) {
  5675:     LayaStepMetrics metrics{};
  5676:     metrics.total_questions = B;
  5677:     if (B <= 0) return metrics;
  5678: 
  5679:     for (int b = 0; b < B; ++b) {
  5680:         int m_start = opt_cu_seqlens[b];
  5681:         int m_end   = opt_cu_seqlens[b + 1];
  5682:         int K_b     = m_end - m_start;
  5683:         int y_b     = gold_option_idx[b];
  5684:         float T_b   = (per_question_temp != nullptr) ? std::clamp(per_question_temp[b], 0.5f, 5.0f) : 1.0f;
  5685:         float inv_T = 1.0f / T_b;
  5686: 
  5687:         int   best_k   = 0;
  5688:         float best_val = opt_scores[m_start];
  5689:         for (int k = 1; k < K_b; ++k) {
  5690:             float s = opt_scores[m_start + k];
  5691:             if (s > best_val) { best_val = s; best_k = k; }
  5692:         }
  5693:         if (best_k == y_b) metrics.correct_count++;
  5694: 
  5695:         float sum_exp = 0.0f;
  5696:         for (int k = 0; k < K_b; ++k) {
  5697:             float e = std::exp((opt_scores[m_start + k] - best_val) * inv_T);
  5698:             out_opt_probs[m_start + k] = e;
  5699:             sum_exp += e;
  5700:         }
  5701:         float inv_sum = 1.0f / (sum_exp + 1e-12f);
  5702: 
  5703:         float entropy = 0.0f, max_p = 0.0f;
  5704:         for (int k = 0; k < K_b; ++k) {
  5705:             float p = out_opt_probs[m_start + k] * inv_sum;
  5706:             out_opt_probs[m_start + k] = p;
  5707:             if (p > max_p) max_p = p;
  5708:             if (p > 1e-12f) entropy -= p * std::log(p);
  5709:             if (out_grad_scores != nullptr) {
  5710:                 float ind = (k == y_b) ? 1.0f : 0.0f;
  5711:                 out_grad_scores[m_start + k] = (p - ind) * inv_T / static_cast<float>(B);
  5712:             }
  5713:         }
  5714: 
  5715:         metrics.loss += -std::log(out_opt_probs[m_start + y_b] + 1e-12f) / static_cast<float>(B);
  5716:         metrics.mean_answer_conf += max_p / static_cast<float>(B);
  5717:         float max_ent = std::log(static_cast<float>(std::max(2, K_b)));
  5718:         metrics.mean_entropy_conf += (1.0f - (entropy / (max_ent + 1e-12f))) / static_cast<float>(B);
  5719:     }
  5720:     metrics.argmax_accuracy = static_cast<float>(metrics.correct_count) / static_cast<float>(B);
  5721:     return metrics;
  5722: }
  5723: 
```

### 6.11 Temperature calibration table (context for the degenerate temps=5), lines 5724–5852

```cpp
  5724: struct LayaTemperatureTable {
  5725:     float bucket_temps[LAYA_NUM_CALIB_BUCKETS] = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
  5726:     float global_temp                          = 1.0f;
  5727: 
  5728:     float get_temp(int qtype, int K_options, bool use_bucket = true) const {
  5729:         if (!use_bucket) return std::clamp(global_temp, 0.5f, 5.0f);
  5730:         int b = resolve_laya_calib_bucket(qtype, K_options);
  5731:         return std::clamp(bucket_temps[b], 0.5f, 5.0f);
  5732:     }
  5733: };
  5734: 
  5735: inline float compute_laya_expected_calibration_error(
  5736:     const float* opt_scores,
  5737:     const int*   opt_cu_seqlens,
  5738:     const int*   gold_option_idx,
  5739:     const int*   question_qtypes,
  5740:     int          B,
  5741:     const LayaTemperatureTable& temp_table,
  5742:     bool         use_bucket_temps = true,
  5743:     int          num_bins = 10,
  5744:     float*       out_nll  = nullptr
  5745: ) {
  5746:     if (B <= 0) return 0.0f;
  5747:     std::vector<int>   bin_count(num_bins, 0);
  5748:     std::vector<float> bin_conf_sum(num_bins, 0.0f);
  5749:     std::vector<float> bin_acc_sum(num_bins, 0.0f);
  5750:     float total_nll = 0.0f;
  5751: 
  5752:     for (int b = 0; b < B; ++b) {
  5753:         int m_start = opt_cu_seqlens[b];
  5754:         int m_end   = opt_cu_seqlens[b + 1];
  5755:         int K_b     = m_end - m_start;
  5756:         int y_b     = gold_option_idx[b];
  5757:         int qt      = (question_qtypes != nullptr) ? question_qtypes[b] : LAYA_QTYPE_CHOICE;
  5758:         float T     = temp_table.get_temp(qt, K_b, use_bucket_temps);
  5759:         float inv_T = 1.0f / T;
  5760: 
  5761:         int   best_k = 0;
  5762:         float max_s  = opt_scores[m_start];
  5763:         for (int k = 1; k < K_b; ++k) {
  5764:             float s = opt_scores[m_start + k];
  5765:             if (s > max_s) { max_s = s; best_k = k; }
  5766:         }
  5767:         float sum_exp = 0.0f;
  5768:         for (int k = 0; k < K_b; ++k) sum_exp += std::exp((opt_scores[m_start + k] - max_s) * inv_T);
  5769:         float max_p  = 1.0f / (sum_exp + 1e-12f);
  5770:         float gold_p = std::exp((opt_scores[m_start + y_b] - max_s) * inv_T) / (sum_exp + 1e-12f);
  5771:         total_nll   += -std::log(gold_p + 1e-12f) / static_cast<float>(B);
  5772: 
  5773:         int bin = std::clamp(static_cast<int>(max_p * num_bins), 0, num_bins - 1);
  5774:         bin_count[bin]++;
  5775:         bin_conf_sum[bin] += max_p;
  5776:         bin_acc_sum[bin]  += (best_k == y_b) ? 1.0f : 0.0f;
  5777:     }
  5778:     if (out_nll != nullptr) *out_nll = total_nll;
  5779: 
  5780:     float ece = 0.0f;
  5781:     for (int i = 0; i < num_bins; ++i) {
  5782:         if (bin_count[i] > 0) {
  5783:             float avg_conf = bin_conf_sum[i] / static_cast<float>(bin_count[i]);
  5784:             float avg_acc  = bin_acc_sum[i]  / static_cast<float>(bin_count[i]);
  5785:             ece += (static_cast<float>(bin_count[i]) / static_cast<float>(B)) * std::fabs(avg_acc - avg_conf);
  5786:         }
  5787:     }
  5788:     return ece;
  5789: }
  5790: 
  5791: inline void fit_laya_temperature_table(
  5792:     const float* opt_scores,
  5793:     const int*   opt_cu_seqlens,
  5794:     const int*   gold_option_idx,
  5795:     const int*   question_qtypes,
  5796:     int          B,
  5797:     LayaTemperatureTable& out_table
  5798: ) {
  5799:     constexpr float kPhi = 0.6180339887498949f;
  5800:     auto eval_subset_nll = [&](int target_bucket, float T_cand) -> float {
  5801:         float inv_T = 1.0f / std::clamp(T_cand, 0.5f, 5.0f);
  5802:         float nll = 0.0f;
  5803:         int count = 0;
  5804:         for (int b = 0; b < B; ++b) {
  5805:             int m_start = opt_cu_seqlens[b];
  5806:             int m_end   = opt_cu_seqlens[b + 1];
  5807:             int K_b     = m_end - m_start;
  5808:             int qt      = (question_qtypes != nullptr) ? question_qtypes[b] : LAYA_QTYPE_CHOICE;
  5809:             if (target_bucket >= 0 && resolve_laya_calib_bucket(qt, K_b) != target_bucket) continue;
  5810: 
  5811:             float max_s = opt_scores[m_start];
  5812:             for (int k = 1; k < K_b; ++k) max_s = std::max(max_s, opt_scores[m_start + k]);
  5813:             float sum_exp = 0.0f;
  5814:             for (int k = 0; k < K_b; ++k) sum_exp += std::exp((opt_scores[m_start + k] - max_s) * inv_T);
  5815:             float lse = max_s * inv_T + std::log(sum_exp + 1e-12f);
  5816:             nll += -(opt_scores[m_start + gold_option_idx[b]] * inv_T - lse);
  5817:             count++;
  5818:         }
  5819:         return (count > 0) ? (nll / static_cast<float>(count)) : 0.0f;
  5820:     };
  5821: 
  5822:     auto optimize_temp_1d = [&](int target_bucket) -> float {
  5823:         float a = 0.50f, b = 5.00f;
  5824:         float x1 = b - kPhi * (b - a);
  5825:         float x2 = a + kPhi * (b - a);
  5826:         float f1 = eval_subset_nll(target_bucket, x1);
  5827:         float f2 = eval_subset_nll(target_bucket, x2);
  5828:         for (int iter = 0; iter < 48; ++iter) {
  5829:             if (f1 < f2) {
  5830:                 b = x2; x2 = x1; f2 = f1;
  5831:                 x1 = b - kPhi * (b - a);
  5832:                 f1 = eval_subset_nll(target_bucket, x1);
  5833:             } else {
  5834:                 a = x1; x1 = x2; f1 = f2;
  5835:                 x2 = a + kPhi * (b - a);
  5836:                 f2 = eval_subset_nll(target_bucket, x2);
  5837:             }
  5838:         }
  5839:         return std::clamp(0.5f * (a + b), 0.5f, 5.0f);
  5840:     };
  5841: 
  5842:     out_table.global_temp = optimize_temp_1d(-1);
  5843:     for (int bkt = 0; bkt < LAYA_NUM_CALIB_BUCKETS; ++bkt) {
  5844:         int cnt = 0;
  5845:         for (int b = 0; b < B; ++b) {
  5846:             int K_b = opt_cu_seqlens[b + 1] - opt_cu_seqlens[b];
  5847:             int qt  = (question_qtypes != nullptr) ? question_qtypes[b] : LAYA_QTYPE_CHOICE;
  5848:             if (resolve_laya_calib_bucket(qt, K_b) == bkt) cnt++;
  5849:         }
  5850:         out_table.bucket_temps[bkt] = (cnt > 0) ? optimize_temp_1d(bkt) : out_table.global_temp;
  5851:     }
  5852: }
```

### 6.12 `run_laya_queue_mode` setup: weight load, pinned staging, arenas, buffers, `encode` lambda, head init — lines 5973–6192

Arena capacities are tuned for the production dims (D=1024, M_ffn=2624);
a smaller desc simply under-fills them. Note `pin_host` swallows
`hipHostRegister` failures, and the `encode` lambda syncs only at its end.

```cpp
  5973: inline int run_laya_queue_mode(TrainerCLIOptions& cli) {
  5974:     using namespace laya_queue;
  5975:     std::cout << "========================================================================\n";
  5976:     std::cout << " v1.4 LAYA JUDGE QUEUE MODE (real frozen encoder + trainable head)\n";
  5977:     std::cout << "========================================================================\n";
  5978:     if (cli.rtok_path.empty() || cli.weights_path.empty()) {
  5979:         std::cerr << "[queue] --rtok and --weights are required\n";
  5980:         return 2;
  5981:     }
  5982:     ServedModelDescription model_desc;
  5983:     if (!model_desc.load_from_file(cli.desc_path.c_str())) { std::cerr << "[queue] desc load failed\n"; return 2; }
  5984:     const int num_layers = model_desc.num_layers;
  5985:     const int D = model_desc.d_model, H_q = model_desc.num_q_heads, H_kv = model_desc.num_kv_heads;
  5986:     const int Dh = D / H_q, D_kv = H_kv * Dh, M_ffn = model_desc.ffn_hidden_dim;
  5987:     const int nb_D = D / 32, nb_M = M_ffn / 32;
  5988:     const int BT = cli.batch_tokens;
  5989:     std::vector<LayerScheduleType> layer_sched = model_desc.get_parsed_schedule();
  5990:     std::cout << "[queue] " << model_desc.model_name << " L=" << num_layers << " D=" << D
  5991:               << " lr=" << cli.lr << " epochs=" << cli.epochs << " batch_tokens=" << BT << "\n";
  5992: 
  5993:     // ---- real encoder weights --------------------------------------------------
  5994:     std::vector<StTensorInfo> tensors;
  5995:     uint64_t data_base = 0;
  5996:     std::ifstream wf(cli.weights_path, std::ios::binary);
  5997:     if (!wf || !parse_safetensors_header(cli.weights_path.c_str(), tensors, data_base)) {
  5998:         std::cerr << "[queue] weights unreadable: " << cli.weights_path << "\n";
  5999:         return 2;
  6000:     }
  6001:     auto find_tensor = [&](const std::string& n) -> const StTensorInfo* {
  6002:         for (auto& t : tensors) if (t.name == n) return &t;
  6003:         return nullptr;
  6004:     };
  6005:     std::vector<HostGGUFLayerWeights> host_layers(num_layers);
  6006:     std::vector<std::vector<float>> host_attn_norm(num_layers), host_ffn_norm(num_layers);
  6007:     std::vector<float> tmpf;
  6008:     auto load_fp32 = [&](const std::string& n, std::vector<float>& dst) {
  6009:         const StTensorInfo* t = find_tensor(n);
  6010:         if (!t || !read_st_tensor_fp32(wf, data_base, *t, dst)) {
  6011:             std::cerr << "[queue] missing tensor: " << n << "\n";
  6012:             exit(2);
  6013:         }
  6014:     };
  6015:     for (int l = 0; l < num_layers; ++l) {
  6016:         std::string pre = "encoder.layers." + std::to_string(l) + ".";
  6017:         std::vector<float> wqkv, wo, wi, womlp;
  6018:         load_fp32(pre + "attn.Wqkv.weight", wqkv);
  6019:         load_fp32(pre + "attn.Wo.weight", wo);
  6020:         load_fp32(pre + "mlp.Wi.weight", wi);
  6021:         load_fp32(pre + "mlp.Wo.weight", womlp);
  6022:         std::vector<float> wq(size_t(D) * D), wk(size_t(D_kv) * D), wv(size_t(D_kv) * D);
  6023:         std::vector<float> wg(size_t(M_ffn) * D), wu(size_t(M_ffn) * D);
  6024:         std::memcpy(wq.data(), wqkv.data(), wq.size() * 4);
  6025:         for (int r = 0; r < D_kv; ++r) for (int c = 0; c < D; ++c) {
  6026:             wk[size_t(r) * D + c] = wqkv[size_t(D + r) * D + c];
  6027:             wv[size_t(r) * D + c] = wqkv[size_t(2 * D + r) * D + c];
  6028:         }
  6029:         std::memcpy(wg.data(), wi.data(), wg.size() * 4);                    // act(input) part
  6030:         std::memcpy(wu.data(), wi.data() + size_t(M_ffn) * D, wu.size() * 4); // gate part
  6031:         host_layers[l].w_q.init_from_fp32(wq.data(), D, D, model_desc.w_q_dtype);
  6032:         host_layers[l].w_k.init_from_fp32(wk.data(), D_kv, D, model_desc.w_k_dtype);
  6033:         host_layers[l].w_v.init_from_fp32(wv.data(), D_kv, D, model_desc.w_v_dtype);
  6034:         host_layers[l].w_o.init_from_fp32(wo.data(), D, D, model_desc.w_o_dtype);
  6035:         host_layers[l].w_gate.init_from_fp32(wg.data(), M_ffn, D, model_desc.w_gate_dtype);
  6036:         host_layers[l].w_up.init_from_fp32(wu.data(), M_ffn, D, model_desc.w_up_dtype);
  6037:         host_layers[l].w_down.init_from_fp32(womlp.data(), D, M_ffn, model_desc.w_down_dtype);
  6038:         // layer 0 has no norms in the ModernBERT export (Identity) — skip LN there
  6039:         if (const StTensorInfo* t = find_tensor(pre + "attn_norm.weight"))
  6040:             read_st_tensor_fp32(wf, data_base, *t, host_attn_norm[l]);
  6041:         if (const StTensorInfo* t = find_tensor(pre + "mlp_norm.weight"))
  6042:             read_st_tensor_fp32(wf, data_base, *t, host_ffn_norm[l]);
  6043:     }
  6044:     std::vector<float> emb_host, emb_norm_w, final_norm_w, temperature_ref;
  6045:     load_fp32("encoder.embeddings.tok_embeddings.weight", emb_host);
  6046:     load_fp32("encoder.embeddings.norm.weight", emb_norm_w);
  6047:     load_fp32("encoder.final_norm.weight", final_norm_w);
  6048:     if (const StTensorInfo* t = find_tensor("temperature")) read_st_tensor_fp32(wf, data_base, *t, temperature_ref);
  6049:     std::cout << "[queue] real encoder loaded (" << tensors.size() << " tensors)\n";
  6050: 
  6051:     // v1.5: no resident embedding table — token rows are gathered on the host
  6052:     // (pinned stage) and only the batch's rows cross PCIe
  6053:     float* emb_stage = nullptr;
  6054:     if (hipHostMalloc(&emb_stage, size_t(BT) * D * 4, hipHostMallocDefault) != hipSuccess) {
  6055:         std::cerr << "[v1.5] pinned emb stage alloc failed\n";
  6056:         exit(3);
  6057:     }
  6058:     GpuBuf<float> d_emb_norm(D), d_final_norm(D);
  6059:     hipMemcpy(d_emb_norm.data, emb_norm_w.data(), 4 * D, hipMemcpyHostToDevice);
  6060:     hipMemcpy(d_final_norm.data, final_norm_w.data(), 4 * D, hipMemcpyHostToDevice);
  6061:     std::vector<GpuBuf<float>> d_anw(num_layers), d_fnw(num_layers);
  6062:     std::vector<char> has_anw(num_layers, 0), has_fnw(num_layers, 0);
  6063:     for (int l = 0; l < num_layers; ++l) {
  6064:         has_anw[l] = host_attn_norm[l].empty() ? 0 : 1;
  6065:         has_fnw[l] = host_ffn_norm[l].empty() ? 0 : 1;
  6066:         if (has_anw[l]) { d_anw[l].allocate(D); hipMemcpy(d_anw[l].data, host_attn_norm[l].data(), 4 * D, hipMemcpyHostToDevice); }
  6067:         if (has_fnw[l]) { d_fnw[l].allocate(D); hipMemcpy(d_fnw[l].data, host_ffn_norm[l].data(), 4 * D, hipMemcpyHostToDevice); }
  6068:     }
  6069: 
  6070:     // v1.5: pin host weight pages — per-layer H2D streams become stable DMA
  6071:     // (pageable bounce copies under display load were the v1.4 instability)
  6072:     auto pin_host = [](void* ptr, size_t bytes) {
  6073:         if (!ptr || bytes == 0) return;
  6074:         if (hipHostRegister(ptr, bytes, hipHostRegisterDefault) != hipSuccess) (void)hipGetLastError();
  6075:     };
  6076:     auto pin_matrix = [&](HostFrozenGGUFMatrix& m) {
  6077:         if (m.dtype == FROZEN_Q8_0) pin_host(m.q8.data(), m.q8.size() * sizeof(block_q8_0));
  6078:         else pin_host(m.q4.data(), m.q4.size() * sizeof(block_q4_0));
  6079:     };
  6080:     for (int l = 0; l < num_layers; ++l) {
  6081:         pin_matrix(host_layers[l].w_q); pin_matrix(host_layers[l].w_k); pin_matrix(host_layers[l].w_v);
  6082:         pin_matrix(host_layers[l].w_o); pin_matrix(host_layers[l].w_gate); pin_matrix(host_layers[l].w_up);
  6083:         pin_matrix(host_layers[l].w_down);
  6084:     }
  6085: 
  6086:     GPUWeightStreamStaging gpu_staging;
  6087:     gpu_staging.allocate(model_desc, BT);
  6088:     Arena enc_arena(size_t(BT) * 86016u + (1u << 20));
  6089:     GpuBuf<float> xa(enc_arena.slice<float>(BT * D), BT * D), xb(enc_arena.slice<float>(BT * D), BT * D), xn(enc_arena.slice<float>(BT * D), BT * D);
  6090:     GpuBuf<float> ql(enc_arena.slice<float>(BT * D), BT * D), kl(enc_arena.slice<float>(BT * D_kv), BT * D_kv), vl(enc_arena.slice<float>(BT * D_kv), BT * D_kv);
  6091:     GpuBuf<float> qr(enc_arena.slice<float>(BT * D), BT * D), kr(enc_arena.slice<float>(BT * D_kv), BT * D_kv), ao(enc_arena.slice<float>(BT * D), BT * D);
  6092:     GpuBuf<float> etmp(enc_arena.slice<float>(BT * D), BT * D);
  6093:     GpuBuf<float> fa(enc_arena.slice<float>(BT * M_ffn), BT * M_ffn), fb(enc_arena.slice<float>(BT * M_ffn), BT * M_ffn), fg(enc_arena.slice<float>(BT * M_ffn), BT * M_ffn);
  6094:     GpuBuf<float> emn(enc_arena.slice<float>(BT), BT), ers(enc_arena.slice<float>(BT), BT);
  6095:     GpuBuf<block_q8_1> q8D(enc_arena.slice<block_q8_1>(BT * nb_D), BT * nb_D), q8M(enc_arena.slice<block_q8_1>(BT * nb_M), BT * nb_M);
  6096:     GpuBuf<int> d_cu(enc_arena.slice<int>(BT + 2), BT + 2), d_ids(enc_arena.slice<int>(BT), BT);
  6097: 
  6098:     // encoder forward for a batch -> device ptr with final-normed hidden states
  6099:     auto encode = [&](const std::vector<int>& ids, const std::vector<int>& cu) {
  6100:         int T = int(ids.size()), B = int(cu.size()) - 1, S_len = 0;
  6101:         for (int i = 0; i < B; ++i) S_len = std::max(S_len, cu[i + 1] - cu[i]);
  6102:         hipMemcpy(d_ids.data, ids.data(), T * 4, hipMemcpyHostToDevice);
  6103:         hipMemcpy(d_cu.data, cu.data(), (B + 1) * 4, hipMemcpyHostToDevice);
  6104:         for (int t = 0; t < T; ++t)
  6105:             std::memcpy(emb_stage + size_t(t) * D, emb_host.data() + size_t(ids[t]) * D, size_t(D) * 4);
  6106:         hipMemcpy(xa.data, emb_stage, size_t(T) * D * 4, hipMemcpyHostToDevice);
  6107:         kernel_layernorm_fwd<<<T, 64>>>(xa.data, d_emb_norm.data, nullptr, xb.data, emn.data, ers.data, T, D, 1e-5f);
  6108:         hipDeviceSynchronize();
  6109:         float* xin = xb.data;
  6110:         float* xout = xa.data;
  6111:         for (int l = 0; l < num_layers; ++l) {
  6112:             if (getenv("V14DBG")) fprintf(stderr, "[dbg] layer %d stream...\n", l);
  6113:             gpu_staging.stream_layer_and_gather_ple_to_gpu(l, host_layers[l], nullptr, 0, D);
  6114:             if (getenv("V14DBG")) fprintf(stderr, "[dbg] layer %d streamed\n", l);
  6115:             bool loc = (layer_sched[l] == LAYER_ATTN_LOCAL);
  6116:             float theta = loc ? model_desc.local_rope_theta : model_desc.rope_theta;
  6117:             int win = loc ? model_desc.attention_window_size : 0;
  6118:             if (has_anw[l]) kernel_layernorm_fwd<<<T, 64>>>(xin, d_anw[l].data, nullptr, xn.data, emn.data, ers.data, T, D, 1e-5f);
  6119:             else HIP_LAUNCH(kernel_vector_copy, dim3(div_ceil(T * D, 64)), dim3(64), xn.data, xin, T * D);
  6120:             HIP_LAUNCH(kernel_quantize_fp32_to_q8_1, dim3(div_ceil(T * nb_D, 64)), dim3(64), xn.data, q8D.data, T * nb_D);
  6121:             HIP_LAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(D, 32), T), dim3(32, 1),
  6122:                        gpu_staging.d_w_q.ptr(), q8D.data, ql.data, T, D, nb_D, gpu_staging.d_w_q.is_q4_0());
  6123:             HIP_LAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(D_kv, 32), T), dim3(32, 1),
  6124:                        gpu_staging.d_w_k.ptr(), q8D.data, kl.data, T, D_kv, nb_D, gpu_staging.d_w_k.is_q4_0());
  6125:             HIP_LAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(D_kv, 32), T), dim3(32, 1),
  6126:                        gpu_staging.d_w_v.ptr(), q8D.data, vl.data, T, D_kv, nb_D, gpu_staging.d_w_v.is_q4_0());
  6127:             int qp = T * H_q * (Dh / 2), kp = T * H_kv * (Dh / 2);
  6128:             HIP_LAUNCH(kernel_rope_forward, dim3(div_ceil(qp, 64)), dim3(64), ql.data, qr.data, d_cu.data, T, B, S_len, H_q, Dh, theta);
  6129:             HIP_LAUNCH(kernel_rope_forward, dim3(div_ceil(kp, 64)), dim3(64), kl.data, kr.data, d_cu.data, T, B, S_len, H_kv, Dh, theta);
  6130:             HIP_LAUNCH(kernel_flash_attention_windowed_forward, dim3(div_ceil(T * H_q, 64)), dim3(64),
  6131:                        qr.data, kr.data, vl.data, d_cu.data, etmp.data, ao.data, T, B, S_len, H_q, H_kv, Dh, false, win);
  6132:             if (getenv("V14DBG")) { hipDeviceSynchronize(); fprintf(stderr, "[dbg] layer %d attn ok\n", l); }
  6133:             HIP_LAUNCH(kernel_quantize_fp32_to_q8_1, dim3(div_ceil(T * nb_D, 64)), dim3(64), ao.data, q8D.data, T * nb_D);
  6134:             HIP_LAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(D, 32), T), dim3(32, 1),
  6135:                        gpu_staging.d_w_o.ptr(), q8D.data, etmp.data, T, D, nb_D, gpu_staging.d_w_o.is_q4_0());
  6136:             HIP_LAUNCH(kernel_vector_add, dim3(div_ceil(T * D, 64)), dim3(64), xout, xin, etmp.data, T * D);
  6137:             if (has_fnw[l]) kernel_layernorm_fwd<<<T, 64>>>(xout, d_fnw[l].data, nullptr, xn.data, emn.data, ers.data, T, D, 1e-5f);
  6138:             else HIP_LAUNCH(kernel_vector_copy, dim3(div_ceil(T * D, 64)), dim3(64), xn.data, xout, T * D);
  6139:             HIP_LAUNCH(kernel_quantize_fp32_to_q8_1, dim3(div_ceil(T * nb_D, 64)), dim3(64), xn.data, q8D.data, T * nb_D);
  6140:             HIP_LAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(M_ffn, 32), T), dim3(32, 1),
  6141:                        gpu_staging.d_w_gate.ptr(), q8D.data, fa.data, T, M_ffn, nb_D, gpu_staging.d_w_gate.is_q4_0());
  6142:             HIP_LAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(M_ffn, 32), T), dim3(32, 1),
  6143:                        gpu_staging.d_w_up.ptr(), q8D.data, fb.data, T, M_ffn, nb_D, gpu_staging.d_w_up.is_q4_0());
  6144:             HIP_LAUNCH(kernel_geglu_forward, dim3(div_ceil(T * M_ffn, 64)), dim3(64), fa.data, fb.data, fg.data, T * M_ffn);
  6145:             HIP_LAUNCH(kernel_quantize_fp32_to_q8_1, dim3(div_ceil(T * nb_M, 64)), dim3(64), fg.data, q8M.data, T * nb_M);
  6146:             HIP_LAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(D, 32), T), dim3(32, 1),
  6147:                        gpu_staging.d_w_down.ptr(), q8M.data, etmp.data, T, D, nb_M, gpu_staging.d_w_down.is_q4_0());
  6148:             HIP_LAUNCH(kernel_vector_add, dim3(div_ceil(T * D, 64)), dim3(64), xout, xout, etmp.data, T * D);
  6149:             std::swap(xin, xout);
  6150:         }
  6151:         hipDeviceSynchronize();
  6152:         kernel_layernorm_fwd<<<T, 64>>>(xin, d_final_norm.data, nullptr, xn.data, emn.data, ers.data, T, D, 1e-5f);
  6153:         hipDeviceSynchronize();
  6154:         return xn.data;
  6155:     };
  6156: 
  6157:     // ---- head: exact DecisionModel port -----------------------------------------
  6158:     QueueHead head;
  6159:     for (int l = 0; l < 2; ++l) {
  6160:         std::string p = "head.layers." + std::to_string(l) + ".";
  6161:         head.add(p + "norm1.weight", D, 1); head.add(p + "norm1.bias", D, 1);
  6162:         head.add(p + "self_attn.in_proj.weight", 3 * D, D); head.add(p + "self_attn.in_proj.bias", 3 * D, 1);
  6163:         head.add(p + "self_attn.out_proj.weight", D, D);    head.add(p + "self_attn.out_proj.bias", D, 1);
  6164:         head.add(p + "norm2.weight", D, 1); head.add(p + "norm2.bias", D, 1);
  6165:         head.add(p + "linear1.weight", 4 * D, D); head.add(p + "linear1.bias", 4 * D, 1);
  6166:         head.add(p + "linear2.weight", D, 4 * D); head.add(p + "linear2.bias", D, 1);
  6167:     }
  6168:     head.add("type_emb.weight", 3, D);
  6169:     head.add("scorer.0.weight", D, 1); head.add("scorer.0.bias", D, 1);
  6170:     head.add("scorer.1.weight", D, D); head.add("scorer.1.bias", D, 1);
  6171:     head.add("scorer.3.weight", 1, D); head.add("scorer.3.bias", 1, 1);
  6172:     torch_init_head(head, 42);
  6173: 
  6174:     // activation scratch
  6175:     Arena head_arena(size_t(BT) * 153600u + (1u << 20));
  6176:     GpuBuf<float> r0(head_arena.slice<float>(BT * D), BT * D), h1(head_arena.slice<float>(BT * D), BT * D), h2(head_arena.slice<float>(BT * D), BT * D);
  6177:     GpuBuf<float> xn1(head_arena.slice<float>(BT * D), BT * D), xn2(head_arena.slice<float>(BT * D), BT * D);
  6178:     GpuBuf<float> qkv(head_arena.slice<float>(BT * 3 * D), BT * 3 * D), attn(head_arena.slice<float>(BT * D), BT * D), attnp(head_arena.slice<float>(BT * D), BT * D);
  6179:     GpuBuf<float> f1(head_arena.slice<float>(BT * 4 * D), BT * 4 * D), g1(head_arena.slice<float>(BT * 4 * D), BT * 4 * D), f2(head_arena.slice<float>(BT * D), BT * D);
  6180:     GpuBuf<float> m1a(head_arena.slice<float>(BT), BT), r1a(head_arena.slice<float>(BT), BT), m2a(head_arena.slice<float>(BT), BT), r2a(head_arena.slice<float>(BT), BT);
  6181:     GpuBuf<float> m1b(head_arena.slice<float>(BT), BT), r1b(head_arena.slice<float>(BT), BT), m2b(head_arena.slice<float>(BT), BT), r2b(head_arena.slice<float>(BT), BT);
  6182:     GpuBuf<float> G(head_arena.slice<float>(BT * D), BT * D), tmpA(head_arena.slice<float>(BT * D), BT * D), tmpB(head_arena.slice<float>(BT * D), BT * D);
  6183:     GpuBuf<float> dqkv(head_arena.slice<float>(BT * 3 * D), BT * 3 * D), dxn1(head_arena.slice<float>(BT * D), BT * D), dxn2(head_arena.slice<float>(BT * D), BT * D), dattn(head_arena.slice<float>(BT * D), BT * D);
  6184:     GpuBuf<float> mhid(head_arena.slice<float>(BT * D), BT * D), sn(head_arena.slice<float>(BT * D), BT * D), s1v(head_arena.slice<float>(BT * D), BT * D), s2v(head_arena.slice<float>(BT * D), BT * D), s3v(head_arena.slice<float>(BT), BT);
  6185:     GpuBuf<float> gsc(head_arena.slice<float>(BT), BT), mm(head_arena.slice<float>(BT), BT), rr(head_arena.slice<float>(BT), BT), dsc(head_arena.slice<float>(BT * D), BT * D);
  6186:     GpuBuf<float> Drow(head_arena.slice<float>(BT * H_q), BT * H_q), Mrow(head_arena.slice<float>(BT * H_q), BT * H_q), Srow(head_arena.slice<float>(BT * H_q), BT * H_q);
  6187:     GpuBuf<float> n2in_a(head_arena.slice<float>(BT * D), BT * D), n2in_b(head_arena.slice<float>(BT * D), BT * D); // norm2 inputs (saved before residual clobber)
  6188:     GpuBuf<int> d_mpos(head_arena.slice<int>(BT), BT), d_tqt(head_arena.slice<int>(BT), BT);
  6189:     enc_arena.check("encoder");
  6190:     head_arena.check("head");
  6191: 
  6192:     struct BatchSpan { int s0, s1, t0, t1; };
```

### 6.13 `make_batches` + RTOK load + `build_meta`, lines 6193–6236

```cpp
  6193:     auto make_batches = [&](const TokenIdBridgeBatchV2& ds) {
  6194:         std::vector<BatchSpan> out;
  6195:         int b = 0;
  6196:         while (b < int(ds.num_sequences)) {
  6197:             int e = b, tok = 0;
  6198:             while (e < int(ds.num_sequences) && tok + (ds.cu_seqlens[e + 1] - ds.cu_seqlens[e]) <= BT) {
  6199:                 tok += ds.cu_seqlens[e + 1] - ds.cu_seqlens[e];
  6200:                 ++e;
  6201:             }
  6202:             if (e == b) e = b + 1;
  6203:             out.push_back({b, e, ds.cu_seqlens[b], ds.cu_seqlens[e]});
  6204:             b = e;
  6205:         }
  6206:         return out;
  6207:     };
  6208: 
  6209:     TokenIdBridgeBatchV2 train, val;
  6210:     if (!load_token_id_bridge_file_v2(cli.rtok_path.c_str(), train)) { std::cerr << "[queue] rtok load failed\n"; return 2; }
  6211:     bool has_val = !cli.val_rtok_path.empty();
  6212:     if (has_val && !load_token_id_bridge_file_v2(cli.val_rtok_path.c_str(), val)) { std::cerr << "[queue] val rtok load failed\n"; return 2; }
  6213:     auto batches = make_batches(train);
  6214:     std::cout << "[queue] train " << train.num_sequences << " seqs " << train.total_tokens << " toks -> "
  6215:               << batches.size() << " batches; val " << (has_val ? int(val.num_sequences) : 0) << " seqs\n";
  6216: 
  6217:     auto build_meta = [&](const TokenIdBridgeBatchV2& ds, const BatchSpan& sp,
  6218:                           std::vector<int>& cu, std::vector<int>& tqt, std::vector<int>& gp_,
  6219:                           std::vector<int>& gv, std::vector<int>& qt, std::vector<int>& ocu) {
  6220:         cu = {0}; tqt.clear(); gp_.clear(); gv.clear(); qt.clear(); ocu = {0};
  6221:         int mi = 0;
  6222:         for (int s = 0; s < sp.s0; ++s) mi += ds.n_markers[s];
  6223:         for (int s = sp.s0; s < sp.s1; ++s) {
  6224:             int L = ds.cu_seqlens[s + 1] - ds.cu_seqlens[s];
  6225:             int b0 = cu.back();
  6226:             cu.push_back(b0 + L);
  6227:             tqt.insert(tqt.end(), L, ds.qtype[s]);
  6228:             for (int k = 0; k < ds.n_markers[s]; ++k) gp_.push_back(sp.t0 + b0 + ds.marker_pos[mi + k]);
  6229:             mi += ds.n_markers[s];
  6230:             gv.push_back(ds.gold[s]);
  6231:             qt.push_back(ds.qtype[s]);
  6232:             ocu.push_back(ocu.back() + ds.n_markers[s]);
  6233:         }
  6234:     };
  6235: 
  6236:     int global_step = 0;
```

### 6.14 `run_batch` — forward, host option-CE, the ENTIRE backward, AdamW — lines 6237–6405

This is the heart of BUG 1 and BUG 2. Points to scrutinize:
- per-kernel grid bounds vs the T actually in the batch (48 vs BT=4096);
- in-place buffer reuse (`g1`, `s1v`, `tmpA`, `G`) — valid across launches on
  one stream, but check INSIDE-kernel read/write overlap;
- `hipMemsetAsync` + kernel pairs (zeroing then accumulating) — check every
  accumulator is zeroed THIS step (e.g. `G.data`, `dqkv.data`, `dsc`?);
- the layer loop `for (int l = 1; l >= 0; --l)` order and which dw launches
  exist: `linear1` yes, **`linear2` MISSING** (BUG 2);
- every place a buffer is read with a length derived from BT instead of T,
  or a kernel reads `*.data` beyond the rows written by forward.

```cpp
  6237:     auto run_batch = [&](const TokenIdBridgeBatchV2& ds, const BatchSpan& sp, bool with_grad,
  6238:                          std::vector<float>* scores_out) {
  6239:         int T = sp.t1 - sp.t0, B = sp.s1 - sp.s0;
  6240:         std::vector<int> cu, tqt, gp_, gv, qt, ocu;
  6241:         build_meta(ds, sp, cu, tqt, gp_, gv, qt, ocu);
  6242:         int M = int(gp_.size()), Bq = int(gv.size());
  6243:         // v1.5: Pcache removed — probs recomputed in the backward kernels
  6244:         std::vector<int> ids(ds.input_token_ids.begin() + sp.t0, ds.input_token_ids.begin() + sp.t1);
  6245:         if (getenv("V14DBG")) fprintf(stderr, "[dbg] batch T=%d B=%d M=%d: encoding...\n", T, B, M);
  6246:         float* enc = encode(ids, cu);
  6247:         if (getenv("V14DBG")) fprintf(stderr, "[dbg] encode done\n");
  6248: 
  6249:         // forward: r0 = enc + type_emb
  6250:         kernel_vector_copy<<<div_ceil(T * D, 64), 64>>>(r0.data, enc, T * D);
  6251:         kernel_add_qtype_emb<<<div_ceil(T * D, 64), 64>>>(r0.data, head.get("type_emb.weight")->w.data, d_tqt.data, T, D);
  6252:         float* res = r0.data;
  6253:         float *h_a = h1.data, *h_b = h2.data;
  6254:         float *L1m = m1a.data, *L1r = r1a.data, *L2m = m2a.data, *L2r = r2a.data;
  6255:         float *L1mb = m1b.data, *L1rb = r1b.data, *L2mb = m2b.data, *L2rb = r2b.data;
  6256:         for (int l = 0; l < 2; ++l) {
  6257:             std::string p = "head.layers." + std::to_string(l) + ".";
  6258:             float* out_r = (l == 0) ? h_a : h_b;
  6259:             float* ln1m = (l == 0) ? L1m : L1mb, *ln1r = (l == 0) ? L1r : L1rb;
  6260:             float* ln2m = (l == 0) ? L2m : L2mb, *ln2r = (l == 0) ? L2r : L2rb;
  6261:             kernel_layernorm_fwd<<<T, 64>>>(res, head.get(p + "norm1.weight")->w.data, head.get(p + "norm1.bias")->w.data,
  6262:                                             xn1.data, ln1m, ln1r, T, D, 1e-5f);
  6263:             HIP_LAUNCH(kernel_dense_gemm_forward_fdot2, dim3(div_ceil(3 * D, 32), T), dim3(32, 1),
  6264:                        xn1.data, head.get(p + "self_attn.in_proj.weight")->w.data,
  6265:                        head.get(p + "self_attn.in_proj.bias")->w.data, qkv.data, T, D, 3 * D);
  6266:             hipDeviceSynchronize();
  6267:             for (int b = 0; b < B; ++b) {
  6268:                 int L = cu[b + 1] - cu[b];
  6269:                 if (L <= 1) continue;
  6270:                 kernel_head_mha_fwd<<<dim3(L, H_q), 64>>>(qkv.data + int64_t(cu[b]) * 3 * D,
  6271:                                                           attn.data + int64_t(cu[b]) * D,
  6272:                                                           Mrow.data, Srow.data, L, H_q, Dh);
  6273:             }
  6274:             HIP_LAUNCH(kernel_dense_gemm_forward_fdot2, dim3(div_ceil(D, 32), T), dim3(32, 1),
  6275:                        attn.data, head.get(p + "self_attn.out_proj.weight")->w.data,
  6276:                        head.get(p + "self_attn.out_proj.bias")->w.data, attnp.data, T, D, D);
  6277:             HIP_LAUNCH(kernel_vector_add, dim3(div_ceil(T * D, 64)), dim3(64), out_r, res, attnp.data, T * D);
  6278:             kernel_vector_copy<<<div_ceil(T * D, 64), 64>>>((l == 0) ? n2in_a.data : n2in_b.data, out_r, T * D);
  6279:             kernel_layernorm_fwd<<<T, 64>>>(out_r, head.get(p + "norm2.weight")->w.data, head.get(p + "norm2.bias")->w.data,
  6280:                                             xn2.data, ln2m, ln2r, T, D, 1e-5f);
  6281:             HIP_LAUNCH(kernel_dense_gemm_forward_fdot2, dim3(div_ceil(4 * D, 32), T), dim3(32, 1),
  6282:                        xn2.data, head.get(p + "linear1.weight")->w.data, head.get(p + "linear1.bias")->w.data, f1.data, T, D, 4 * D);
  6283:             HIP_LAUNCH(kernel_gelu_fwd, dim3(div_ceil(T * 4 * D, 64)), dim3(64), f1.data, g1.data, T * 4 * D);
  6284:             HIP_LAUNCH(kernel_dense_gemm_forward_fdot2, dim3(div_ceil(D, 32), T), dim3(32, 1),
  6285:                        g1.data, head.get(p + "linear2.weight")->w.data, head.get(p + "linear2.bias")->w.data, f2.data, T, 4 * D, D);
  6286:             HIP_LAUNCH(kernel_vector_add, dim3(div_ceil(T * D, 64)), dim3(64), out_r, out_r, f2.data, T * D);
  6287:             res = out_r;
  6288:         }
  6289:         kernel_gather_rows<<<div_ceil(M * D, 64), 64>>>(res, d_mpos.data, mhid.data, M, D);
  6290:         kernel_layernorm_fwd<<<M, 64>>>(mhid.data, head.get("scorer.0.weight")->w.data, head.get("scorer.0.bias")->w.data,
  6291:                                         sn.data, mm.data, rr.data, M, D, 1e-5f);
  6292:         HIP_LAUNCH(kernel_dense_gemm_forward_fdot2, dim3(div_ceil(D, 32), M), dim3(32, 1),
  6293:                    sn.data, head.get("scorer.1.weight")->w.data, head.get("scorer.1.bias")->w.data, s1v.data, M, D, D);
  6294:         HIP_LAUNCH(kernel_gelu_fwd, dim3(div_ceil(M * D, 64)), dim3(64), s1v.data, s2v.data, M * D);
  6295:         HIP_LAUNCH(kernel_dense_gemm_forward_fdot2, dim3(1, M), dim3(32, 1),
  6296:                    s2v.data, head.get("scorer.3.weight")->w.data, head.get("scorer.3.bias")->w.data, s3v.data, M, D, 1);
  6297:         hipDeviceSynchronize();
  6298:         if (getenv("V14DBG")) fprintf(stderr, "[dbg] head fwd done\n");
  6299:         // v1.5 FIX (the "Page not present" fault): this option-CE is HOST code.
  6300:         // It must never receive GPU-only pointers. Scores come down, probs and
  6301:         // grads are computed on the host, the grad goes back up for backward.
  6302:         std::vector<float> h_sc(M), h_pr(M), h_gr(M, 0.f);
  6303:         hipMemcpy(h_sc.data(), s3v.data, M * 4, hipMemcpyDeviceToHost);
  6304:         LayaStepMetrics met = compute_laya_variable_k_option_ce_and_backward(
  6305:             h_sc.data(), ocu.data(), gv.data(), h_pr.data(),
  6306:             with_grad ? h_gr.data() : nullptr, Bq, nullptr);
  6307:         if (with_grad) hipMemcpy(gsc.data, h_gr.data(), M * 4, hipMemcpyHostToDevice);
  6308:         hipDeviceSynchronize();
  6309:         if (scores_out) scores_out->swap(h_sc);
  6310:         if (!with_grad) return met.loss;
  6311: 
  6312:         // ---- backward: head only ------------------------------------------------
  6313:         for (auto& p : head.params) zero_device_buffer_in_stream(p.g);
  6314:         // scorer
  6315:         HIP_LAUNCH(kernel_dense_gemm_backward_dw_db_fdot2, dim3(div_ceil(D, 64)), dim3(64),
  6316:                    s2v.data, gsc.data, head.get("scorer.3.weight")->g.data, head.get("scorer.3.bias")->g.data, M, D, 1);
  6317:         HIP_LAUNCH(kernel_dense_gemm_backward_dx_fdot2, dim3(div_ceil(D, 32), M), dim3(32, 1),
  6318:                    gsc.data, head.get("scorer.3.weight")->w.data, s2v.data, M, D, 1);
  6319:         HIP_LAUNCH(kernel_gelu_bwd, dim3(div_ceil(M * D, 64)), dim3(64), s2v.data, s1v.data, s1v.data, M * D);
  6320:         HIP_LAUNCH(kernel_dense_gemm_backward_dw_db_fdot2, dim3(div_ceil(D * D, 64)), dim3(64),
  6321:                    sn.data, s1v.data, head.get("scorer.1.weight")->g.data, head.get("scorer.1.bias")->g.data, M, D, D);
  6322:         HIP_LAUNCH(kernel_dense_gemm_backward_dx_fdot2, dim3(div_ceil(D, 32), M), dim3(32, 1),
  6323:                    s1v.data, head.get("scorer.1.weight")->w.data, sn.data, M, D, D);
  6324:         HIP_LAUNCH(kernel_layernorm_bwd_dx, dim3(M, 1), dim3(64), sn.data, mhid.data, head.get("scorer.0.weight")->w.data,
  6325:                    mm.data, rr.data, dsc.data, M, D);
  6326:         HIP_LAUNCH(kernel_layernorm_bwd_wb, dim3(div_ceil(D, 64)), dim3(64),
  6327:                    sn.data, mhid.data, mm.data, rr.data, head.get("scorer.0.weight")->g.data, head.get("scorer.0.bias")->g.data, M, D);
  6328:         hipMemsetAsync(G.data, 0, G.bytes(), 0);
  6329:         kernel_add_rows<<<div_ceil(M * D, 64), 64>>>(G.data, dsc.data, d_mpos.data, M, D);
  6330:         // head layers in reverse; G = grad wrt layer output; result = grad wrt layer input
  6331:         for (int l = 1; l >= 0; --l) {
  6332:             std::string p = "head.layers." + std::to_string(l) + ".";
  6333:             float* res_in = (l == 0) ? r0.data : h1.data;
  6334:             float* attn_in = res_in;      // attention saw the same residual input
  6335:             float* m2 = (l == 0) ? m2a.data : m2b.data;
  6336:             float* r2 = (l == 0) ? r2a.data : r2b.data;
  6337:             float* lnm1 = (l == 0) ? m1a.data : m1b.data;
  6338:             float* lnrl = (l == 0) ? r1a.data : r1b.data;
  6339:             // MLP branch: dMLP = G + LN2_bwd(G)
  6340:             HIP_LAUNCH(kernel_dense_gemm_backward_dx_fdot2, dim3(div_ceil(4 * D, 32), T), dim3(32, 1),
  6341:                        G.data, head.get(p + "linear2.weight")->w.data, g1.data, T, 4 * D, D);
  6342:             HIP_LAUNCH(kernel_gelu_bwd, dim3(div_ceil(T * 4 * D, 64)), dim3(64), g1.data, f1.data, g1.data, T * 4 * D);
  6343:             HIP_LAUNCH(kernel_dense_gemm_backward_dw_db_fdot2, dim3(div_ceil(4 * D * D, 64)), dim3(64),
  6344:                        xn2.data, g1.data, head.get(p + "linear1.weight")->g.data, head.get(p + "linear1.bias")->g.data, T, D, 4 * D);
  6345:             HIP_LAUNCH(kernel_dense_gemm_backward_dx_fdot2, dim3(div_ceil(D, 32), T), dim3(32, 1),
  6346:                        g1.data, head.get(p + "linear1.weight")->w.data, dxn2.data, T, D, 4 * D);
  6347:             // norm2 backward reads the layer's norm2 INPUT, saved before the
  6348:             // in-place residual add clobbered out_r in forward
  6349:             HIP_LAUNCH(kernel_layernorm_bwd_dx, dim3(T, 1), dim3(64), dxn2.data,
  6350:                        (l == 0) ? n2in_a.data : n2in_b.data, head.get(p + "norm2.weight")->w.data,
  6351:                        m2, r2, tmpA.data, T, D);
  6352:             HIP_LAUNCH(kernel_layernorm_bwd_wb, dim3(div_ceil(D, 64)), dim3(64),
  6353:                        dxn2.data, (l == 0) ? n2in_a.data : n2in_b.data, m2, r2,
  6354:                        head.get(p + "norm2.weight")->g.data, head.get(p + "norm2.bias")->g.data, T, D);
  6355:             // tmpA = dL/d(layer output 1) = G + LN2_bwd_dx(G)
  6356:             HIP_LAUNCH(kernel_vector_add, dim3(div_ceil(T * D, 64)), dim3(64), tmpA.data, tmpA.data, G.data, T * D);
  6357:             // attention branch (attnp also fed out1 residually -> its upstream
  6358:             // grad is dL/dout1 = tmpA, NOT the layer-output grad G)
  6359:             HIP_LAUNCH(kernel_dense_gemm_backward_dw_db_fdot2, dim3(div_ceil(D * D, 64)), dim3(64),
  6360:                        attn.data, tmpA.data, head.get(p + "self_attn.out_proj.weight")->g.data,
  6361:                        head.get(p + "self_attn.out_proj.bias")->g.data, T, D, D);
  6362:             HIP_LAUNCH(kernel_dense_gemm_backward_dx_fdot2, dim3(div_ceil(D, 32), T), dim3(32, 1),
  6363:                        tmpA.data, head.get(p + "self_attn.out_proj.weight")->w.data, dattn.data, T, D, D);
  6364:             hipMemsetAsync(dqkv.data, 0, dqkv.bytes(), 0);
  6365:             hipDeviceSynchronize();
  6366:             for (int b = 0; b < B; ++b) {
  6367:                 int L = cu[b + 1] - cu[b];
  6368:                 if (L <= 1) continue;
  6369:                 const float* dout = dattn.data + int64_t(cu[b]) * D;
  6370:                 const float* qkvb = qkv.data + int64_t(cu[b]) * 3 * D;
  6371:                 float* dqkvb = dqkv.data + int64_t(cu[b]) * 3 * D;
  6372:                 dim3 g(L, H_q);
  6373:                 kernel_head_mha_bwd_D<<<g, 64>>>(dout, qkvb, Drow.data, Mrow.data, Srow.data, L, H_q, Dh);
  6374:                 kernel_head_mha_bwd_dq<<<g, 64>>>(dout, qkvb, Drow.data, Mrow.data, Srow.data, dqkvb, L, H_q, Dh);
  6375:                 kernel_head_mha_bwd_dk<<<g, 64>>>(dout, qkvb, Drow.data, Mrow.data, Srow.data, dqkvb, L, H_q, Dh);
  6376:                 kernel_head_mha_bwd_dv<<<g, 64>>>(dout, qkvb, Mrow.data, Srow.data, dqkvb, L, H_q, Dh);
  6377:             }
  6378:             hipDeviceSynchronize();
  6379:             HIP_LAUNCH(kernel_dense_gemm_backward_dw_db_fdot2, dim3(div_ceil(3 * D * D, 64)), dim3(64),
  6380:                        xn1.data, dqkv.data, head.get(p + "self_attn.in_proj.weight")->g.data,
  6381:                        head.get(p + "self_attn.in_proj.bias")->g.data, T, D, 3 * D);
  6382:             HIP_LAUNCH(kernel_dense_gemm_backward_dx_fdot2, dim3(div_ceil(3 * D, 32), T), dim3(32, 1),
  6383:                        dqkv.data, head.get(p + "self_attn.in_proj.weight")->w.data, dxn1.data, T, D, 3 * D);
  6384:             HIP_LAUNCH(kernel_layernorm_bwd_dx, dim3(T, 1), dim3(64), dxn1.data, attn_in,
  6385:                        head.get(p + "norm1.weight")->w.data, lnm1, lnrl, tmpB.data, T, D);
  6386:             HIP_LAUNCH(kernel_layernorm_bwd_wb, dim3(div_ceil(D, 64)), dim3(64),
  6387:                        dxn1.data, attn_in, lnm1, lnrl, head.get(p + "norm1.weight")->g.data, head.get(p + "norm1.bias")->g.data, T, D);
  6388:             // G(next input) = dL/dout1 (= tmpA, already includes the residual G)
  6389:             //                + dATTN-input path (tmpB); adding G again here
  6390:             //                double-counted the layer-output grad
  6391:             HIP_LAUNCH(kernel_vector_copy, dim3(div_ceil(T * D, 64)), dim3(64), G.data, tmpA.data, T * D);
  6392:             HIP_LAUNCH(kernel_vector_add, dim3(div_ceil(T * D, 64)), dim3(64), G.data, G.data, tmpB.data, T * D);
  6393:         }
  6394:         kernel_type_emb_bwd<<<div_ceil(D, 64), 64>>>(G.data, d_tqt.data, head.get("type_emb.weight")->g.data, T, D);
  6395:         hipDeviceSynchronize();
  6396:         if (getenv("V14DBG")) fprintf(stderr, "[dbg] backward done\n");
  6397:         for (auto& p : head.params)
  6398:             launch_adamw_step_fp32(p.w.data, p.g.data, p.m.data, p.v.data,
  6399:                                    p.rows * p.cols, cli.lr, 0.9f, 0.999f, 1e-8f, 0.01f, global_step, 1.0f);
  6400:         hipDeviceSynchronize();
  6401:         return met.loss;
  6402:     };
  6403: 
  6404:     // ---- training state + checkpointing -------------------------------------------
  6405:     int start_epoch = 0, start_batch = 0;
```

### 6.15 `save_head_ckpt` (writes w/__g__/__m__/__v__ = the NaN evidence), resume, rolling ckpts — lines 6407–6457

```cpp
  6407:     auto save_head_ckpt = [&](const std::string& path, int epoch, int batch_idx) {
  6408:         std::vector<StWriterTensor> wt;
  6409:         std::vector<std::vector<float>> keepalive;
  6410:         for (auto& p : head.params) {
  6411:             for (int which = 0; which < 4; ++which) {
  6412:                 DeviceBuffer<float>* buf = which == 0 ? &p.w : which == 1 ? &p.g : which == 2 ? &p.m : &p.v;
  6413:                 std::vector<float> h(size_t(p.rows) * p.cols);
  6414:                 hipMemcpy(h.data(), buf->data, h.size() * 4, hipMemcpyDeviceToHost);
  6415:                 std::string suffix = which == 0 ? "" : (which == 1 ? ".__g__" : which == 2 ? ".__m__" : ".__v__");
  6416:                 wt.push_back({p.name + suffix, "F32", size_t(p.rows), size_t(p.cols), h.data()});
  6417:                 keepalive.push_back(std::move(h));
  6418:             }
  6419:         }
  6420:         std::vector<float> meta = {float(epoch), float(batch_idx), float(global_step)};
  6421:         wt.push_back({"__meta__", "F32", 3, 1, meta.data()});
  6422:         keepalive.push_back(std::move(meta));
  6423:         if (!write_safetensors_from(path, wt)) std::cerr << "[queue] ckpt write FAILED: " << path << "\n";
  6424:     };
  6425:     if (!cli.resume_path.empty()) {
  6426:         std::vector<StTensorInfo> ts;
  6427:         uint64_t base;
  6428:         if (!parse_safetensors_header(cli.resume_path.c_str(), ts, base)) { std::cerr << "[queue] resume unreadable\n"; return 2; }
  6429:         std::ifstream rf(cli.resume_path, std::ios::binary);
  6430:         std::vector<float> h;
  6431:         for (auto& p : head.params) {
  6432:             auto rd = [&](const std::string& n, DeviceBuffer<float>& buf, int n_elem) {
  6433:                 for (auto& t : ts) if (t.name == n) {
  6434:                     read_st_tensor_fp32(rf, base, t, h);
  6435:                     hipMemcpy(buf.data, h.data(), 4 * n_elem, hipMemcpyHostToDevice);
  6436:                     return true;
  6437:                 }
  6438:                 return false;
  6439:             };
  6440:             if (!rd(p.name, p.w, p.rows * p.cols)) { std::cerr << "[queue] resume missing " << p.name << "\n"; return 2; }
  6441:             rd(p.name + ".__g__", p.g, p.rows * p.cols);
  6442:             rd(p.name + ".__m__", p.m, p.rows * p.cols);
  6443:             rd(p.name + ".__v__", p.v, p.rows * p.cols);
  6444:         }
  6445:         for (auto& t : ts) if (t.name == "__meta__") {
  6446:             read_st_tensor_fp32(rf, base, t, h);
  6447:             start_epoch = int(h[0]); start_batch = int(h[1]); global_step = int(h[2]);
  6448:         }
  6449:         std::cout << "[queue] resumed epoch=" << start_epoch << " batch=" << start_batch << " step=" << global_step << "\n";
  6450:     }
  6451:     std::vector<std::string> rolling;
  6452:     auto maybe_rolling = [&](int epoch, int batch_idx) {
  6453:         if (cli.ckpt_every <= 0 || global_step % cli.ckpt_every != 0) return;
  6454:         char buf[256];
  6455:         std::snprintf(buf, sizeof(buf), "%s/ckpt_e%03d_b%05d.safetensors", cli.out_dir.c_str(), epoch, batch_idx);
  6456:         save_head_ckpt(buf, epoch, batch_idx);
  6457:         rolling.push_back(buf);
```

### 6.16 Training loop + validation + temperature fit call, lines 6458–6525

```cpp
  6458:         while (int(rolling.size()) > std::max(1, cli.keep_last)) {
  6459:             std::remove(rolling.front().c_str());
  6460:             rolling.erase(rolling.begin());
  6461:         }
  6462:     };
  6463: 
  6464:     // ---- train -----------------------------------------------------------------------
  6465:     for (int epoch = start_epoch; epoch < cli.epochs; ++epoch) {
  6466:         int b0 = (epoch == start_epoch) ? start_batch : 0;
  6467:         float loss_acc = 0.f;
  6468:         int loss_n = 0;
  6469:         for (int bi = b0; bi < int(batches.size()); ++bi) {
  6470:             ++global_step;
  6471:             float loss = run_batch(train, batches[bi], true, nullptr);
  6472:             loss_acc += loss;
  6473:             ++loss_n;
  6474:             maybe_rolling(epoch, bi + 1);
  6475:             if (loss_n == 25) {
  6476:                 std::cout << "[queue] e" << epoch << " b" << bi << "/" << batches.size()
  6477:                           << " step " << global_step << " loss " << loss_acc / loss_n << std::endl;
  6478:                 loss_acc = 0.f;
  6479:                 loss_n = 0;
  6480:             }
  6481:         }
  6482:         char buf[256];
  6483:         std::snprintf(buf, sizeof(buf), "%s/head-ep%02d.safetensors", cli.out_dir.c_str(), epoch + 1);
  6484:         save_head_ckpt(buf, epoch + 1, 0);
  6485:         std::cout << "[queue] epoch " << (epoch + 1) << "/" << cli.epochs << " snapshot " << buf << std::endl;
  6486:     }
  6487: 
  6488:     // ---- validation + temperature fit --------------------------------------------------
  6489:     LayaTemperatureTable table;
  6490:     if (has_val) {
  6491:         std::vector<float> all_scores;
  6492:         std::vector<int> all_cu(1, 0), all_gold, all_qt;
  6493:         float nll = 0.f;
  6494:         int nq = 0, nok = 0;
  6495:         for (auto& sp : make_batches(val)) {
  6496:             std::vector<float> sc;
  6497:             run_batch(val, sp, false, &sc);
  6498:             std::vector<int> cu, tqt, gp_, gv, qt, ocu;
  6499:             build_meta(val, sp, cu, tqt, gp_, gv, qt, ocu);
  6500:             for (int i = 0; i < int(gv.size()); ++i) {
  6501:                 int m0 = ocu[i], m1 = ocu[i + 1];
  6502:                 float mx = -3e30f;
  6503:                 int am = m0;
  6504:                 for (int k = m0; k < m1; ++k) if (sc[k] > mx) { mx = sc[k]; am = k; }
  6505:                 nok += ((am - m0) == gv[i]);
  6506:                 float lse = 0.f;
  6507:                 for (int k = m0; k < m1; ++k) lse += std::exp(sc[k] - mx);
  6508:                 nll -= sc[m0 + gv[i]] - mx - std::log(lse + 1e-12f);
  6509:                 ++nq;
  6510:                 for (int k = m0; k < m1; ++k) {
  6511:                     all_scores.push_back(sc[k]);
  6512:                     all_cu.push_back(all_cu.back() + 1);
  6513:                 }
  6514:                 all_gold.push_back(gv[i]);
  6515:                 all_qt.push_back(qt[i]);
  6516:             }
  6517:         }
  6518:         if (nq > 0)
  6519:             fit_laya_temperature_table(all_scores.data(), all_cu.data(), all_gold.data(), all_qt.data(), nq, table);
  6520:         std::cout << "[queue] val NLL " << nll / std::max(1, nq) << " acc " << float(nok) / std::max(1, nq)
  6521:                   << " (" << nok << "/" << nq << ")\n";
  6522:         std::cout << "[queue] temps: choice:2 " << table.bucket_temps[0] << " | choice:3-5 " << table.bucket_temps[1]
  6523:                   << " | choice:6+ " << table.bucket_temps[2] << " | score:3-5 " << table.bucket_temps[3]
  6524:                   << " | noul:2 " << table.bucket_temps[4] << std::endl;
  6525:     }
```

### 6.17 Final export (explains the 0xFC00 "-inf" artifact for NaN halves) + DONE, lines 6527–6624

```cpp
  6527:     // ---- final export (RLAgent-compatible model dir) ------------------------------------
  6528:     {
  6529:         std::string out_st = cli.out_dir + "/model.safetensors";
  6530:         std::vector<StWriterTensor> wt;
  6531:         std::vector<std::vector<uint16_t>> keep;
  6532:         for (auto& p : head.params) {
  6533:             std::vector<float> h(size_t(p.rows) * p.cols);
  6534:             hipMemcpy(h.data(), p.w.data, h.size() * 4, hipMemcpyDeviceToHost);
  6535:             std::vector<uint16_t> h16(h.size());
  6536:             for (size_t i = 0; i < h.size(); ++i) h16[i] = fp32_to_fp16(h[i]);
  6537:             keep.push_back(std::move(h16));
  6538:             wt.push_back({p.name, "F16", size_t(p.rows), size_t(p.cols), keep.back().data()});
  6539:         }
  6540:         std::vector<float> bt_(table.bucket_temps, table.bucket_temps + LAYA_NUM_CALIB_BUCKETS);
  6541:         auto avg = [&](std::initializer_list<int> ix) { float s = 0; for (int i : ix) s += bt_[i]; return s / int(ix.size()); };
  6542:         float tq[3] = {avg({0, 1, 2}), bt_[3], bt_[4]};
  6543:         std::vector<uint16_t> t16(3);
  6544:         for (int i = 0; i < 3; ++i) t16[i] = fp32_to_fp16(tq[i]);
  6545:         keep.push_back(t16);
  6546:         wt.push_back({"temperature", "F16", 3, 1, keep.back().data()});
  6547: 
  6548:         // passthrough tensors (encoder.* + act_head.*) copied byte-identical
  6549:         std::vector<const StTensorInfo*> pass;
  6550:         for (auto& t : tensors)
  6551:             if (t.name.rfind("encoder.", 0) == 0 || t.name.rfind("act_head.", 0) == 0) pass.push_back(&t);
  6552:         uint64_t off = 0;
  6553:         std::string hdr = "{";
  6554:         char b[512];
  6555:         for (auto* t : pass) {
  6556:             uint64_t bytes = t->off_end - t->off_begin;
  6557:             std::snprintf(b, sizeof(b), "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%zu,%zu],\"data_offsets\":[%llu,%llu]}",
  6558:                           hdr.size() > 1 ? "," : "", t->name.c_str(), t->dtype.c_str(), t->shape0, t->shape1,
  6559:                           (unsigned long long)off, (unsigned long long)(off + bytes));
  6560:             hdr += b;
  6561:             off += bytes;
  6562:         }
  6563:         for (auto& w : wt) {
  6564:             uint64_t bytes = uint64_t(w.r) * w.c * 2;
  6565:             std::snprintf(b, sizeof(b), "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%zu,%zu],\"data_offsets\":[%llu,%llu]}",
  6566:                           hdr.size() > 1 ? "," : "", w.name.c_str(), w.dtype.c_str(), w.r, w.c,
  6567:                           (unsigned long long)off, (unsigned long long)(off + bytes));
  6568:             hdr += b;
  6569:             off += bytes;
  6570:         }
  6571:         hdr += "}";
  6572:         while (hdr.size() % 8 != 0) hdr += " ";
  6573:         uint64_t hlen = hdr.size();
  6574:         std::ofstream of(out_st, std::ios::binary);
  6575:         if (!of) { std::cerr << "[queue] cannot write " << out_st << "\n"; return 2; }
  6576:         of.write(reinterpret_cast<const char*>(&hlen), 8);
  6577:         of.write(hdr.data(), std::streamsize(hdr.size()));
  6578:         std::vector<char> raw;
  6579:         for (auto* t : pass) {
  6580:             uint64_t bytes = t->off_end - t->off_begin;
  6581:             raw.resize(bytes);
  6582:             wf.clear();
  6583:             wf.seekg(std::streamoff(data_base + t->off_begin));
  6584:             wf.read(raw.data(), std::streamsize(bytes));
  6585:             of.write(raw.data(), std::streamsize(bytes));
  6586:         }
  6587:         for (auto& w : wt) {
  6588:             uint64_t bytes = uint64_t(w.r) * w.c * 2;
  6589:             of.write(reinterpret_cast<const char*>(w.data), std::streamsize(bytes));
  6590:         }
  6591:         of.close();
  6592:         std::cout << "[queue] export " << out_st << "\n";
  6593:     }
  6594:     {
  6595:         std::filesystem::path wdir = std::filesystem::path(cli.weights_path).parent_path();
  6596:         std::error_code ec;
  6597:         std::filesystem::copy(wdir / "tokenizer", std::filesystem::path(cli.out_dir) / "tokenizer",
  6598:                               std::filesystem::copy_options::recursive, ec);
  6599:         std::ifstream cf(wdir / "rl_agent_config.json", std::ios::binary);
  6600:         std::string cfg((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
  6601:         auto pos = cfg.find("\"temperature_by_options\"");
  6602:         if (pos != std::string::npos) {
  6603:             auto ob = cfg.find('{', pos);
  6604:             auto cb = cfg.find('}', ob);
  6605:             std::string nw = "\"temperature_by_options\": {\"choice:2\": " + std::to_string(table.bucket_temps[0]) +
  6606:                              ", \"choice:3-5\": " + std::to_string(table.bucket_temps[1]) +
  6607:                              ", \"choice:6+\": " + std::to_string(table.bucket_temps[2]) +
  6608:                              ", \"score:3-5\": " + std::to_string(table.bucket_temps[3]) +
  6609:                              ", \"noul:2\": " + std::to_string(table.bucket_temps[4]) + "}";
  6610:             cfg = cfg.substr(0, pos) + nw + cfg.substr(cb + 1);
  6611:         }
  6612:         std::ofstream of(std::filesystem::path(cli.out_dir) / "rl_agent_config.json", std::ios::binary);
  6613:         of.write(cfg.data(), std::streamsize(cfg.size()));
  6614:         std::cout << "[queue] rl_agent_config.json + tokenizer exported\n";
  6615:     }
  6616:     std::cout << "[queue] DONE epochs=" << cli.epochs << " steps=" << global_step << "\n";
  6617:     return 0;
  6618: }
  6619: 
  6620: /* ============================================================================
  6621:  * SECTION 9.5 (PART 9): Low-Rank Predictor-Head Training (U/V/M/b per layer)
  6622:  *   - Trace Loaders: router-trace.bin (2560 f32) & moe-trace.bin (10 u32)
  6623:  *   - Sample Builder: horizon = 1, 3-slot multihot [1536], 80/20 time split
  6624:  *   - Kernels: 4-row register-blocked dot4_f16_f32 (AVX2+F16C / rocm_fdot2)
```

## 7. Constraints any fix must satisfy

1. **Single file, dual compile.** The same .cpp must keep compiling with both
   hipcc (GPU) and g++ `-fopenmp` (CPU). No new dependencies; plain HIP only.
2. **Keep the CPU path bit-identical in behavior** (it is the parity
   reference; suite PART 5 compares against host references).
3. **Keep the full suite green** (`served_model_runtime.model_desc`, exit 0,
   all PARTs 1-9). It is the regression harness. The repo also keeps a
   `MERGE-CHECKLIST.md` of standing regressions that historically revert on
   every edit — in short: GRPO grad sign `-d_neg_logpi * (` at two sites,
   IQ3 sign-parity quantizer, X3D/AVX2 block present, unconditional
   allocate in `DeviceFrozenGGUFMatrix::copy_from_host`, 80-step pw50 loop,
   desc-file-exists probe. Do not touch those.
4. **Minimal diff.** Queue mode was just stabilized in v1.5; prefer fixing
   the faulty access/bound over restructuring buffers. If a fix needs a new
   sync or memset, fine — the mode is throughput-sensitive but correctness
   comes first.
5. Hardware: single RX 6800 (gfx1030), ROCm 10.1, default stream everywhere
   in queue mode.

## 8. Requested answer format

1. **Root cause of BUG 1** — name the exact kernel + line and the faulty
   access (bound, index expression, race), and explain how it produces ALL
   of: NaN at small T, cleanliness at large T, nondeterminism, host SIGSEGV.
2. **Concrete patch for BUG 1** — as a splice: "replace lines X-Y with:"
   followed by exact code (original line numbers as anchors).
3. **Concrete patch for BUG 2** — the missing `linear2` dw/db launch with
   correct argument order (T rows of the layer's output grad G, forward-saved
   `g1`, into `linear2.weight->__g__` / `linear2.bias->__g__`), placed BEFORE
   `g1` is overwritten, or using a scratch buffer; state which you chose.
4. **Any other hazards** you spot in the quoted code (we suspect at least the
   in-place gelu/gemm chains and the `sc[3840]` capacity deserve a look).
5. **How to verify** — we will rebuild GPU+CPU, re-run the suite, and run the
   queue reproducer ~10x on GPU expecting: always-finite val NLL, always 0
   NaN in snapshots, no SIGSEGV, and `linear2.__g__` nonzero after training.

We (the implementing agent) will apply the patch verbatim, rebuild, and run
that verification. If your patch needs adaptation to compile, we will report
back with the exact compiler errors.
