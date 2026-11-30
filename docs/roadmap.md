# Roadmap

Planned work, in rough order. Nothing on this page is implemented unless it
explicitly says so.

## Near term

1. **A real-data command line for RL and distillation.** GRPO and MOPD have
   verified gradients and run end to end in the self-test, but they consume
   tensors that the test prepares. They need a data format for rollouts
   (advantages, old and reference log-probabilities), batching of prompt
   groups, and a production loop like queue mode's.
2. **One gradient normalization for both paths.** Always defer the division
   by the question count to the optimizer step, for single batches too, so
   the FP16 input-gradient kernels see full-scale values
   (README, known issues). This changes numerics relative to v1.5.4 and
   therefore goes through the full GPU checklist.
3. **Check HIP API return values.** About 250 call sites deliberately ignore
   the returned status and rely on the per-step synchronization and the
   fail-fast checks instead (a documented decision, suppressed with one
   compiler pragma). Auditing those sites and adding explicit error paths
   would be genuine hardening.
4. **Activation checkpointing.** The arenas hold full activations — about
   171 kB per token at ModernBERT-large dimensions. Saving FP16 layer
   inputs and recomputing inside the backward pass is what would let
   multi-gigabyte models keep a useful batch size
   ([memory-engine.md](memory-engine.md)).
5. **Formatting style.** Zero compiler warnings and neutral names are done;
   one clang-format style for the whole tree is still open. (The strict
   command line shipped with the split.)
6. **Dual-stream prefetch, done properly.** Copying layer *n+1* while
   layer *n* computes should hide most of the streaming transfer time. A
   first variant was removed: it crashed at startup on ROCm 10.1 and, on
   7.2, page-faulted silently while reporting success with an untrained
   model. A new attempt must audit buffer lifetimes under explicit streams,
   check every API return value on that path, and be accepted only by a GPU
   test that asserts a *trained* result
   ([stability-rocm.md](stability-rocm.md)).
7. **A real model of several billion parameters as a gate**, to exercise
   the memory engine beyond a few hundred megabytes of weights.

## Native NVFP4 and MXFP8 weights

**Status: design only.** The three bit identities below are exact on paper
and have *not* been run on hardware. Nothing in this section is in the
program.

### Why

New model releases increasingly ship weights that were quantization-aware
trained in NVFP4 (4-bit E2M1 values with FP8 E4M3 block scales) or MXFP8
(FP8 E4M3 values with power-of-two block scales). Requantizing them to
Q8_0 or Q4_K throws that training away.

RDNA2 has no FP8 or FP4 arithmetic. It does not need any for this: at
decode the GPU is memory-bound. At about 512 GB/s, 40–70 ALU cycles are
idle per loaded byte, so one or two single-cycle bit operations per weight
disappear behind memory latency. In tiled training GEMMs the weight tile is
unpacked once and reused across 32–64 tokens.

### F1 — FP8 E4M3 → FP16 scaled by 2⁻⁸, bit-exact

E4M3 is `sign | 4 exponent bits (bias 7) | 3 mantissa bits`; FP16 is
`sign | 5 exponent bits (bias 15) | 10 mantissa bits`. Keep the sign bit,
shift the other seven bits into place, and every E4M3 value — including
subnormals and zero — becomes the FP16 value times 2⁻⁸. The factor of 256
is folded into the block-scale decode at no cost.

```cpp
// 2 FP8 bytes -> __half2 * 2^-8:  v_perm_b32 (1 clk) + and/shr/and-or (3 clk)
__device__ __forceinline__ __half2 fp8_lo2_to_half2_scaled(uint32_t raw4) {
    const uint32_t u  = __builtin_amdgcn_perm(0u, raw4, 0x01040004u);
    const uint32_t h2 = (u & 0x80008000u) | ((u >> 1) & 0x3F803F80u);
    return *reinterpret_cast<const __half2 *>(&h2);
}
// upper bytes: selector 0x03040204u
// MXFP8 ue8m0 scale with *256 folded in (2 clk):
__device__ __forceinline__ float decode_mxfp8_scale_x256(uint8_t ue8m0) {
    return __uint_as_float(static_cast<uint32_t>(ue8m0 + 8u) << 23);
}
```

### F2 — NVFP4 (E2M1) → FP16 scaled by 2⁻¹⁴, bit-exact

The same exponent geometry with a 2-bit exponent (bias 1) and a 1-bit
mantissa: all 16 codes map exactly onto FP16 times 2⁻¹⁴. NVFP4 block
scales are themselves E4M3, so decoding them with F1 gives one constant
factor of 2⁻²² to fold into the per-tensor scale.

```cpp
__device__ __forceinline__ int32_t nvfp4_lo4_to_i8x4_x2(uint32_t raw) {
    const uint32_t mag =  raw       & 0x07070707u;
    const uint32_t sgn = (raw >> 3) & 0x01010101u;
    const uint32_t pos = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, mag); // {0,1,2,3}{4,6,8,12}
    const uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, mag); // {0,-1,-2,-3}{-4,-6,-8,-12}
    const uint32_t msk = __builtin_amdgcn_perm(0x00000000u, 0x0000FF00u, sgn);
    return static_cast<int32_t>((neg & msk) | (pos & ~msk)); // v_bfi_b32
}
// 16-block = 2x sdot4 (w_even/x_even, w_odd/x_odd), block scale folds the *0.5
```

### F3 — NVFP4 → int8 × 2 for dp4a, lookup in registers

Every E2M1 magnitude times 2 is an exact integer — 0, 1, 2, 3, 4, 6, 8, 12 —
so four nibbles become four signed bytes through a byte-permute
instruction used as an 8-byte lookup table. No memory lookup, no FP16
subnormals, and the full int8 dot-product rate. This does not carry over to
FP8: E4M3 spans about 230,000 : 1, an int8 only 127 : 1.

```cpp
// Wandelt 4 NVFP4-Nibbles (in den Low-Nibbles der 4 Bytes von raw) in 4x int8 -> direkt für sdot4!
// Kosten: 6 Ein-Takt-VALU-Ops für 4 Gewichte = 1,5 Takte/Gewicht, ZERO Memory-LUT!
__device__ __forceinline__ int32_t nvfp4_lo4_to_i8x4_x2(uint32_t raw) {
    const uint32_t mag =  raw       & 0x07070707u; // 4x Betrag 0..7
    const uint32_t sgn = (raw >> 3) & 0x01010101u; // 4x Vorzeichen 0 oder 1

    // Register-LUT via 1-Takt v_perm_b32:
    //   pos: { 0,  1,  2,  3} und { 4,  6,  8, 12}
    //   neg: { 0, -1, -2, -3} und {-4, -6, -8,-12}  (0x00 für -0.0 -> kein Carry-Bug!)
    const uint32_t pos = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, mag);
    const uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, mag);
    const uint32_t msk = __builtin_amdgcn_perm(0x00000000u, 0x0000FF00u, sgn); // 0->0x00, 1->0xFF

    // Kompiliert auf RDNA2 zu einem einzigen v_bfi_b32(msk, neg, pos):
    return static_cast<int32_t>((neg & msk) | (pos & ~msk));
}

// Verwendung im Inner-Loop (16er NVFP4-Block = 4x sdot4, danach * 0.5f in den Block-Scale falten):
// int32_t dot = __builtin_amdgcn_sdot4(nvfp4_lo4_to_i8x4_x2(raw), x_q8_0, 0, false);
// dot         = __builtin_amdgcn_sdot4(nvfp4_lo4_to_i8x4_x2(raw >> 4), x_q8_1, dot, false);
```

### Risks to clear first

- **Byte-selector convention.** The permute selectors above encode one
  particular reading of `__builtin_amdgcn_perm`'s arguments. The math is
  independent of it; the constants are not. The benchmark's exhaustive unit
  tests catch a wrong convention immediately.
- **FP16 subnormals must survive.** `0x0200` is NVFP4's ±0.5 and the seven
  smallest FP8 magnitudes are FP16-subnormal. These kernels must never be
  compiled with flush-to-zero flags.
- **F2 is untested by the benchmark** as written; its unit test needs
  extending before F2 is relied upon.

### Using them for training

| Mode | Feasibility | Why |
|---|---|---|
| QLoRA on a frozen NVFP4/MXFP8 base | The largest win; builds on everything above | Base stays in its 4/8-bit format; adapters and heads train as today |
| QAT-LoRA with a final "snap" | Preferred when the output must be NVFP4 again | Train normally for ~80 % of the steps, then forward through a fake-quantized merged weight with a straight-through estimator, so the export lands on the E2M1 grid without a second loss |
| Full-parameter training in FP4/FP8 | Out of scope | A gradient step (10⁻⁵–10⁻³) is far below one E2M1 step. Without FP32 master weights and AdamW moments the training starves — this holds on hardware with native FP4 too |

Three things differ from the decode kernels above:

1. **The backward input gradient reduces across scale blocks** (dX = dY·W
   reduces along the output dimension, not along K). Unpack a weight tile
   along K, where the scales live, and store it transposed in local memory
   with one-element padding; then run an ordinary FP16 tile GEMM. The
   unpack happens once per 32–64 tokens.
2. **The backward pass wants FP16 with FP32 accumulation** and loss
   scaling. Gradients span many orders of magnitude; int8 quantization of
   dY adds noise that stalls the loss.
3. **Keep the formats intact on load.** A loader that dequantizes to FP16
   doubles or quadruples the model for no benefit.

### Plan, each stage gated

0. Benchmark passes on the target GPU (below).
1. New weight formats and a loader that leaves the bytes as they are.
2. Forward kernels, attached through the layer-view table so no call site
   changes.
3. Backward kernels via transposed local-memory tiles.
4. The QAT snap.
5. New self-test parts: format round trips and finite-difference gates for
   the new backward kernels.

### Stage 0 — the benchmark (not yet run)

A standalone program with three checks: exhaustive unit tests of F1 and F3
on the GPU (16 FP4 codes, 254 finite FP8 codes including subnormals), an
end-to-end matrix-vector product against a CPU reference, and a bandwidth
benchmark that rotates through a pool of experts large enough to defeat the
128 MiB cache.

Build and run:

```bash
# RX 6800 / 6800 XT / 6900 XT / 6950 XT -> gfx1030
# RX 6700 XT / 6750 XT                  -> gfx1031
# RX 6600 / 6600 XT / 6650 XT           -> gfx1032
hipcc -O3 --offload-arch=gfx1030 -mwavefrontsize32 bench_rdna2_fp4_fp8.hip -o bench_rdna2_fp4_fp8
./bench_rdna2_fp4_fp8
```

On ROCm 7.2, `hipcc` rejects `-mwavefrontsize32`; gfx1030 has a 32-wide
wavefront by default, so the flag can simply be dropped there. With that,
the source below compiles cleanly — it has **not** been run.

It passes when all three unit tests report bit-exact results, no subnormal
was flushed to zero, and the cold-cache bandwidth lands in the expected
range (on an RX 6800: roughly 75–88 % of a raw read for a single token).
Treat any other outcome as a reason to stop and re-derive.

#### Source

```cpp
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#define HIP_CHECK(call)                                                                     \
    do {                                                                                    \
        hipError_t err__ = (call);                                                          \
        if (err__ != hipSuccess) {                                                          \
            std::fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__,               \
                         hipGetErrorString(err__));                                         \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

using f16x2 = _Float16 __attribute__((ext_vector_type(2)));

// Inkling 2 Mini MoE gate_up Dimensionen (128 Experts/Layer, 8 aktiv)
static constexpr int N_EXPERTS_POOL = 128;
static constexpr int ACTIVE_E       = 8;
static constexpr int N_ROWS         = 2304;
static constexpr int K_DIM          = 2304; // 9 * 256 (NVFP4) und 18 * 128 (MXFP8) exakt!

// ============================================================================
// FORMEL 1: FP8 (E4M3) -> bit-exaktes FP16 * 2^-8 (inkl. aller Subnormals)
// ============================================================================
__device__ __forceinline__ f16x2 u32_to_f16x2(uint32_t u) {
    union { uint32_t i; f16x2 v; } cvt;
    cvt.i = u;
    return cvt.v;
}

__device__ __forceinline__ float u16_to_f32_from_f16(uint16_t u) {
    union { uint16_t i; _Float16 h; } cvt;
    cvt.i = u;
    return static_cast<float>(cvt.h);
}

// 2 FP8-Bytes (b0, b1) -> f16x2 * 2^-8 in 4 Takten (v_perm_b32 + Bit-Ops)
__device__ __forceinline__ f16x2 fp8_lo2_to_f16x2_x2m8(uint32_t raw4) {
    const uint32_t u  = __builtin_amdgcn_perm(0u, raw4, 0x01040004u);
    const uint32_t h2 = (u & 0x80008000u) | ((u >> 1) & 0x3F803F80u);
    return u32_to_f16x2(h2);
}

// 2 FP8-Bytes (b2, b3) -> f16x2 * 2^-8 in 4 Takten
__device__ __forceinline__ f16x2 fp8_hi2_to_f16x2_x2m8(uint32_t raw4) {
    const uint32_t u  = __builtin_amdgcn_perm(0u, raw4, 0x03040204u);
    const uint32_t h2 = (u & 0x80008000u) | ((u >> 1) & 0x3F803F80u);
    return u32_to_f16x2(h2);
}

// Einzelner NVFP4 E4M3-Block-Scale -> FP32 * 2^-8 in 3 Takten
__device__ __forceinline__ float fp8_e4m3_to_f32_x2m8(uint8_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 8;
    const uint16_t h = static_cast<uint16_t>((u & 0x8000u) | ((u >> 1) & 0x3F80u));
    return u16_to_f32_from_f16(h);
}

// MXFP8 ue8m0-Scale (2^(e-127)) mit kostenlos eingefaltetem * 256 (fuer ue8m0 <= 246)
__device__ __forceinline__ float decode_mxfp8_scale_x256(uint8_t ue8m0) {
    return __uint_as_float(static_cast<uint32_t>(ue8m0 + 8u) << 23);
}

// ============================================================================
// FORMEL 3: NVFP4 (E2M1) -> bit-exaktes int8x4 * 2 rein in Registern (v_perm_b32)
// ============================================================================
__device__ __forceinline__ int32_t nvfp4_lo4_to_i8x4_x2(uint32_t raw) {
    const uint32_t mag =  raw       & 0x07070707u; // 4x Betrag 0..7
    const uint32_t sgn = (raw >> 3) & 0x01010101u; // 4x Vorzeichen 0/1

    // 1-Takt-Register-LUT via v_perm_b32 (0 LDS, 0 L0-Cache, -0.0 -> 0x00)
    const uint32_t pos = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, mag);
    const uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, mag);
    const uint32_t msk = __builtin_amdgcn_perm(0x00000000u, 0x0000FF00u, sgn);

    return static_cast<int32_t>((neg & msk) | (pos & ~msk)); // v_bfi_b32
}

// ============================================================================
// STAGE 1: Exhaustiver GPU-Unit-Test fuer Formel 1 & Formel 3
// ============================================================================
__global__ void verify_formulas_kernel(
    int8_t * out_e2m1_x2,   // [16]
    float  * out_e4m3_f32,  // [256] ueber fp8_e4m3_to_f32_x2m8
    float  * out_e4m3_h2)   // [256] ueber fp8_lo2/hi2_to_f16x2_x2m8
{
    const int tid = threadIdx.x;
    if (tid < 4) {
        const uint32_t b0 = static_cast<uint32_t>(tid * 4 + 0);
        const uint32_t b1 = static_cast<uint32_t>(tid * 4 + 1);
        const uint32_t b2 = static_cast<uint32_t>(tid * 4 + 2);
        const uint32_t b3 = static_cast<uint32_t>(tid * 4 + 3);
        const uint32_t raw = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        const int32_t  res = nvfp4_lo4_to_i8x4_x2(raw);
        out_e2m1_x2[tid * 4 + 0] = static_cast<int8_t>(res & 0xFF);
        out_e2m1_x2[tid * 4 + 1] = static_cast<int8_t>((res >> 8) & 0xFF);
        out_e2m1_x2[tid * 4 + 2] = static_cast<int8_t>((res >> 16) & 0xFF);
        out_e2m1_x2[tid * 4 + 3] = static_cast<int8_t>((res >> 24) & 0xFF);
    }
    if (tid < 256) {
        out_e4m3_f32[tid] = fp8_e4m3_to_f32_x2m8(static_cast<uint8_t>(tid));
    }
    if (tid < 64) {
        const uint32_t base = static_cast<uint32_t>(tid * 4);
        const uint32_t raw4 = (base + 0) | ((base + 1) << 8) | ((base + 2) << 16) | ((base + 3) << 24);
        const f16x2 lo = fp8_lo2_to_f16x2_x2m8(raw4);
        const f16x2 hi = fp8_hi2_to_f16x2_x2m8(raw4);
        out_e4m3_h2[base + 0] = static_cast<float>(lo[0]);
        out_e4m3_h2[base + 1] = static_cast<float>(lo[1]);
        out_e4m3_h2[base + 2] = static_cast<float>(hi[0]);
        out_e4m3_h2[base + 3] = static_cast<float>(hi[1]);
    }
}

// ============================================================================
// KERNEL A: NVFP4 (Formel 3 + dp4a) mit E4M3-Blockscale (Formel 1)
// Grid: ((N_ROWS + 7) / 8, ACTIVE_E), Block: 256 (8 Wave32s, 1 Wave32/Zeile)
// Standard-NVFP4-Gewichts-Layout (0 Repack!): Byte i = (w[2i+1] << 4) | w[2i]
// ============================================================================
template <int M>
__launch_bounds__(256, 2)
__global__ void nvfp4_dp4a_gemv_rdna2(
    const uint32_t * __restrict__ W_u32,         // [POOL, N_ROWS, K/8]  (288 u32/Zeile)
    const uint8_t  * __restrict__ S_e4m3,        // [POOL, N_ROWS, K/16] (144 u8/Zeile)
    const float    * __restrict__ G_scale_x128,  // [POOL] global_scale * 128.0f
    const int32_t  * __restrict__ X_even,        // [M, K/8] int8x4: [x0,x2,x4,x6]
    const int32_t  * __restrict__ X_odd,         // [M, K/8] int8x4: [x1,x3,x5,x7]
    const float    * __restrict__ X_d,           // [M, K/32] Q8_0 Block-Scales
    float          * __restrict__ Y_out,         // [ACTIVE_E, M, N_ROWS]
    const int                     expert_base)
{
    constexpr int K8  = K_DIM / 8;   // 288
    constexpr int K16 = K_DIM / 16;  // 144
    constexpr int K32 = K_DIM / 32;  // 72
    constexpr int STEPS = K8 / 32;   // 9 exakte Wave32-Schritte

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = blockIdx.x * 8 + wave_id;
    const int exp_slot = blockIdx.y;
    const int e       = (expert_base + exp_slot) % N_EXPERTS_POOL;

    // Aktivierung bankkonfliktfrei ins LDS (bei M=4 nur ~10,1 KiB)
    __shared__ int32_t s_xe[M * K8];
    __shared__ int32_t s_xo[M * K8];
    __shared__ float   s_xd[M * K32];

    for (int i = tid; i < M * K8; i += 256) {
        s_xe[i] = X_even[i];
        s_xo[i] = X_odd[i];
    }
    for (int i = tid; i < M * K32; i += 256) {
        s_xd[i] = X_d[i];
    }
    __syncthreads();

    if (row >= N_ROWS) return;

    const size_t row_idx = static_cast<size_t>(e) * N_ROWS + row;
    const uint32_t * __restrict__ w_row = W_u32  + row_idx * K8;
    const uint8_t  * __restrict__ s_row = S_e4m3 + row_idx * K16;
    const float g_scale = G_scale_x128[e];

    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    #pragma unroll 3
    for (int s = 0; s < STEPS; ++s) {
        const int grp8  = s * 32 + lane;    // 0..287 -> 128-Byte-coalesced Load!
        const int blk16 = grp8 >> 1;        // 0..143 (2 Nachbar-Lanes teilen 1 E4M3-Scale)
        const int blk32 = grp8 >> 2;        // 0..71  (4 Nachbar-Lanes teilen 1 Q8_0-Scale)

        const uint32_t raw8  = w_row[grp8];
        const float    s_blk = fp8_e4m3_to_f32_x2m8(s_row[blk16]);

        const int32_t w_even = nvfp4_lo4_to_i8x4_x2(raw8);
        const int32_t w_odd  = nvfp4_lo4_to_i8x4_x2(raw8 >> 4);

        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const int32_t xe = s_xe[m * K8  + grp8];
            const int32_t xo = s_xo[m * K8  + grp8];
            const float   xd = s_xd[m * K32 + blk32];

            int32_t dot = __builtin_amdgcn_sdot4(w_even, xe, 0,   false);
            dot         = __builtin_amdgcn_sdot4(w_odd,  xo, dot, false);
            acc[m]      = fmaf(static_cast<float>(dot), s_blk * xd, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor(v, off, 32);
        }
        if (lane == 0) {
            Y_out[(exp_slot * M + m) * N_ROWS + row] = v * g_scale;
        }
    }
}

// ============================================================================
// KERNEL B (Bonus Layer 20-23): MXFP8 E4M3 (Formel 1 + v_dot2_f32_f16)
// ============================================================================
template <int M>
__launch_bounds__(256, 2)
__global__ void mxfp8_fdot2_gemv_rdna2(
    const uint32_t * __restrict__ W_fp8_u32,  // [POOL, N_ROWS, K/4]  (576 u32/Zeile)
    const uint8_t  * __restrict__ S_ue8m0,    // [POOL, N_ROWS, K/32] (72 u8/Zeile)
    const f16x2    * __restrict__ X_lo,       // [M, K/4] {x[4i+0], x[4i+1]}
    const f16x2    * __restrict__ X_hi,       // [M, K/4] {x[4i+2], x[4i+3]}
    float          * __restrict__ Y_out,      // [ACTIVE_E, M, N_ROWS]
    const int                     expert_base)
{
    constexpr int K4    = K_DIM / 4;  // 576
    constexpr int K32   = K_DIM / 32; // 72
    constexpr int STEPS = K4 / 32;    // 18 exakte Wave32-Schritte

    const int tid      = threadIdx.x;
    const int wave_id  = tid >> 5;
    const int lane     = tid & 31;
    const int row      = blockIdx.x * 8 + wave_id;
    const int exp_slot = blockIdx.y;
    const int e        = (expert_base + exp_slot) % N_EXPERTS_POOL;

    __shared__ f16x2 s_xlo[M * K4];
    __shared__ f16x2 s_xhi[M * K4];

    for (int i = tid; i < M * K4; i += 256) {
        s_xlo[i] = X_lo[i];
        s_xhi[i] = X_hi[i];
    }
    __syncthreads();

    if (row >= N_ROWS) return;

    const size_t row_idx = static_cast<size_t>(e) * N_ROWS + row;
    const uint32_t * __restrict__ w_row = W_fp8_u32 + row_idx * K4;
    const uint8_t  * __restrict__ s_row = S_ue8m0   + row_idx * K32;

    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    #pragma unroll 6
    for (int s = 0; s < STEPS; ++s) {
        const int idx4  = s * 32 + lane; // 0..575 -> 128-Byte-coalesced Load!
        const int blk32 = idx4 >> 3;     // 0..71  (8 Nachbar-Lanes teilen 1 ue8m0-Scale)

        const uint32_t raw4  = w_row[idx4];
        const f16x2    w_lo  = fp8_lo2_to_f16x2_x2m8(raw4);
        const f16x2    w_hi  = fp8_hi2_to_f16x2_x2m8(raw4);
        const float    scale = decode_mxfp8_scale_x256(s_row[blk32]);

        #pragma unroll
        for (int m = 0; m < M; ++m) {
            float sub = __builtin_amdgcn_fdot2(w_lo, s_xlo[m * K4 + idx4], 0.0f, false);
            sub       = __builtin_amdgcn_fdot2(w_hi, s_xhi[m * K4 + idx4], sub,  false);
            acc[m]    = fmaf(sub, scale, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor(v, off, 32);
        }
        if (lane == 0) {
            Y_out[(exp_slot * M + m) * N_ROWS + row] = v;
        }
    }
}

// ============================================================================
// Rohe VRAM-Read-Baseline (256 MiB uint4 Stream) zum echten %Peak-Vergleich
// ============================================================================
__global__ void vram_read_baseline_kernel(
    const uint4 * __restrict__ buf,
    size_t n_u4,
    uint32_t * __restrict__ sink)
{
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_u4; i += stride) {
        const uint4 v = buf[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xDEADBEEFu) *sink = acc;
}

// ============================================================================
// CPU-Referenz-Decoder & Hilfsfunktionen
// ============================================================================
static float cpu_decode_e2m1(uint8_t nib) {
    static constexpr float LUT[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = LUT[nib & 7u];
    return (nib & 8u) ? -v : v;
}

static float cpu_decode_e4m3(uint8_t b) {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const int   exp  = (b >> 3) & 0x0F;
    const int   man  = b & 0x07;
    if (exp == 0) return sign * std::ldexp(static_cast<float>(man) / 8.0f, -6);
    if (exp == 15 && man == 7) return std::numeric_limits<float>::quiet_NaN();
    return sign * std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
}

static uint32_t pack_i8x4(int8_t a, int8_t b, int8_t c, int8_t d) {
    return  static_cast<uint32_t>(static_cast<uint8_t>(a))        |
           (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8)  |
           (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

template <typename Fn>
static float measure_avg_us(Fn && fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn(i);
    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t t0, t1;
    HIP_CHECK(hipEventCreate(&t0));
    HIP_CHECK(hipEventCreate(&t1));
    HIP_CHECK(hipEventRecord(t0, 0));
    for (int i = 0; i < iters; ++i) fn(i);
    HIP_CHECK(hipEventRecord(t1, 0));
    HIP_CHECK(hipEventSynchronize(t1));

    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, t0, t1));
    HIP_CHECK(hipEventDestroy(t0));
    HIP_CHECK(hipEventDestroy(t1));
    return (ms * 1000.0f) / static_cast<float>(iters);
}

int main() {
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("=== RDNA2 FP4/FP8 Zero-LUT Benchmark ===\n");
    std::printf("GPU: %s (%s), CUs: %d, WaveSize: %d, VRAM: %.1f GiB\n\n",
                prop.name, prop.gcnArchName, prop.multiProcessorCount,
                prop.warpSize, prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    // ------------------------------------------------------------------------
    // 1. Exhaustiver Formel-1 & Formel-3 Unit-Test auf der GPU
    // ------------------------------------------------------------------------
    int8_t *d_e2m1 = nullptr;
    float  *d_e4m3_f32 = nullptr, *d_e4m3_h2 = nullptr;
    HIP_CHECK(hipMalloc(&d_e2m1, 16));
    HIP_CHECK(hipMalloc(&d_e4m3_f32, 256 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_e4m3_h2,  256 * sizeof(float)));

    verify_formulas_kernel<<<1, 256>>>(d_e2m1, d_e4m3_f32, d_e4m3_h2);
    HIP_CHECK(hipDeviceSynchronize());

    int8_t h_e2m1[16];
    float  h_e4m3_f32[256], h_e4m3_h2[256];
    HIP_CHECK(hipMemcpy(h_e2m1,     d_e2m1,     16,                  hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_e4m3_f32, d_e4m3_f32, 256 * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_e4m3_h2,  d_e4m3_h2,  256 * sizeof(float), hipMemcpyDeviceToHost));

    int err_f3 = 0, err_f1_scalar = 0, err_f1_h2 = 0, err_denorm = 0;
    for (int i = 0; i < 16; ++i) {
        const int ref = static_cast<int>(std::lrintf(cpu_decode_e2m1(static_cast<uint8_t>(i)) * 2.0f));
        if (static_cast<int>(h_e2m1[i]) != ref) {
            err_f3++;
            std::printf("  [FEHLER F3] nib=%d got=%d ref=%d\n", i, (int)h_e2m1[i], ref);
        }
    }
    for (int i = 0; i < 256; ++i) {
        if (i == 0x7F || i == 0xFF) continue; // E4M3 NaN
        const float ref = cpu_decode_e4m3(static_cast<uint8_t>(i)) * (1.0f / 256.0f);
        if (h_e4m3_f32[i] != ref) {
            err_f1_scalar++;
            if ((i & 0x78) == 0 && (i & 0x07) != 0) err_denorm++;
        }
        if (h_e4m3_h2[i] != ref) {
            err_f1_h2++;
        }
    }
    std::printf("[Unit-Test 1] Formel 3 (alle 16 NVFP4 E2M1 -> int8*2):    %s (Fehler: %d)\n",
                err_f3 == 0 ? "PASS (bit-exakt)" : "FAIL", err_f3);
    std::printf("[Unit-Test 2] Formel 1 (alle 254 FP8 E4M3 -> f32*2^-8):  %s (Fehler: %d, Subnormals: %d)\n",
                err_f1_scalar == 0 ? "PASS (bit-exakt)" : "FAIL", err_f1_scalar, err_denorm);
    std::printf("[Unit-Test 3] Formel 1 (alle 254 FP8 E4M3 -> f16x2):     %s (Fehler: %d)\n",
                err_f1_h2 == 0 ? "PASS (bit-exakt)" : "FAIL", err_f1_h2);
    if (err_denorm > 0) {
        std::printf("  WARNUNG: FP16-Denormals wurden auf 0 geflusht! Compiler-/Driver-Flags pruefen!\n");
    }
    HIP_CHECK(hipFree(d_e2m1));
    HIP_CHECK(hipFree(d_e4m3_f32));
    HIP_CHECK(hipFree(d_e4m3_h2));

    // ------------------------------------------------------------------------
    // 2. Daten fuer 128 Experts (364 MiB NVFP4 + 675 MiB MXFP8 -> sprengt 128 MiB Infinity Cache)
    // ------------------------------------------------------------------------
    std::mt19937 rng(42);
    std::uniform_int_distribution<uint32_t> dist_u32(0, 0xFFFFFFFFu);
    std::uniform_real_distribution<float>   dist_x(-1.5f, 1.5f);

    const size_t nv_w_elems = static_cast<size_t>(N_EXPERTS_POOL) * N_ROWS * (K_DIM / 8);
    const size_t nv_s_elems = static_cast<size_t>(N_EXPERTS_POOL) * N_ROWS * (K_DIM / 16);
    std::vector<uint32_t> h_nv_w(nv_w_elems);
    std::vector<uint8_t>  h_nv_s(nv_s_elems);
    std::vector<float>    h_nv_g(N_EXPERTS_POOL);
    std::vector<float>    h_nv_g_x128(N_EXPERTS_POOL);

    // Nur den ersten Block zufaellig fuellen und fuer schnellen Startup replizieren
    for (size_t i = 0; i < static_cast<size_t>(ACTIVE_E) * N_ROWS * (K_DIM / 8); ++i) {
        h_nv_w[i] = dist_u32(rng);
    }
    for (size_t e = ACTIVE_E; e < N_EXPERTS_POOL; ++e) {
        std::memcpy(h_nv_w.data() + e * N_ROWS * (K_DIM / 8),
                    h_nv_w.data() + (e % ACTIVE_E) * N_ROWS * (K_DIM / 8),
                    N_ROWS * (K_DIM / 8) * sizeof(uint32_t));
    }
    // Positive, realistische E4M3 Block-Scales inkl. Subnormals (0x01..0x48)
    for (size_t i = 0; i < static_cast<size_t>(ACTIVE_E) * N_ROWS * (K_DIM / 16); ++i) {
        h_nv_s[i] = static_cast<uint8_t>(1 + (rng() % 0x48));
    }
    for (size_t e = ACTIVE_E; e < N_EXPERTS_POOL; ++e) {
        std::memcpy(h_nv_s.data() + e * N_ROWS * (K_DIM / 16),
                    h_nv_s.data() + (e % ACTIVE_E) * N_ROWS * (K_DIM / 16),
                    N_ROWS * (K_DIM / 16));
    }
    for (int e = 0; e < N_EXPERTS_POOL; ++e) {
        h_nv_g[e]      = 0.015f + 0.0001f * e;
        h_nv_g_x128[e] = h_nv_g[e] * 128.0f; // 2^7 einmalig beim Laden eingefaltet
    }

    // Aktivierung X fuer M=4 Tokens (FP32 -> Q8_0 even/odd + FP16 lo/hi)
    constexpr int M_MAX = 4;
    std::vector<float>   h_x_f32(M_MAX * K_DIM);
    std::vector<int32_t> h_x_even(M_MAX * (K_DIM / 8));
    std::vector<int32_t> h_x_odd(M_MAX * (K_DIM / 8));
    std::vector<float>   h_x_d(M_MAX * (K_DIM / 32));
    std::vector<f16x2>   h_x_lo(M_MAX * (K_DIM / 4));
    std::vector<f16x2>   h_x_hi(M_MAX * (K_DIM / 4));

    for (float & v : h_x_f32) v = dist_x(rng);
    for (int m = 0; m < M_MAX; ++m) {
        const float * xm = h_x_f32.data() + m * K_DIM;
        for (int b = 0; b < K_DIM / 32; ++b) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(xm[b * 32 + j]));
            const float d     = amax / 127.0f;
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            h_x_d[m * (K_DIM / 32) + b] = d;
            int8_t q[32];
            for (int j = 0; j < 32; ++j) {
                q[j] = static_cast<int8_t>(std::clamp<long>(std::lrintf(xm[b * 32 + j] * inv_d), -127, 127));
            }
            for (int g = 0; g < 4; ++g) {
                const int idx = m * (K_DIM / 8) + b * 4 + g;
                h_x_even[idx] = static_cast<int32_t>(pack_i8x4(q[g*8+0], q[g*8+2], q[g*8+4], q[g*8+6]));
                h_x_odd[idx]  = static_cast<int32_t>(pack_i8x4(q[g*8+1], q[g*8+3], q[g*8+5], q[g*8+7]));
            }
        }
        for (int i = 0; i < K_DIM / 4; ++i) {
            h_x_lo[m * (K_DIM / 4) + i] = f16x2{static_cast<_Float16>(xm[i*4+0]), static_cast<_Float16>(xm[i*4+1])};
            h_x_hi[m * (K_DIM / 4) + i] = f16x2{static_cast<_Float16>(xm[i*4+2]), static_cast<_Float16>(xm[i*4+3])};
        }
    }

    // GPU-Allokation NVFP4
    uint32_t *d_nv_w = nullptr;
    uint8_t  *d_nv_s = nullptr;
    float    *d_nv_g = nullptr, *d_x_d = nullptr, *d_y = nullptr;
    int32_t  *d_x_even = nullptr, *d_x_odd = nullptr;

    HIP_CHECK(hipMalloc(&d_nv_w,   nv_w_elems * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_nv_s,   nv_s_elems * sizeof(uint8_t)));
    HIP_CHECK(hipMalloc(&d_nv_g,   N_EXPERTS_POOL * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_x_even, h_x_even.size() * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_x_odd,  h_x_odd.size()  * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_x_d,    h_x_d.size()    * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_y,      ACTIVE_E * M_MAX * N_ROWS * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_nv_w,   h_nv_w.data(),      nv_w_elems * sizeof(uint32_t),     hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_nv_s,   h_nv_s.data(),      nv_s_elems * sizeof(uint8_t),      hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_nv_g,   h_nv_g_x128.data(), N_EXPERTS_POOL * sizeof(float),    hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_x_even, h_x_even.data(),    h_x_even.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_x_odd,  h_x_odd.data(),     h_x_odd.size()  * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_x_d,    h_x_d.data(),       h_x_d.size()    * sizeof(float),   hipMemcpyHostToDevice));

    // ------------------------------------------------------------------------
    // 3. End-to-End GEMV Genauigkeitspruefung (Expert 0, erste 64 Zeilen)
    // ------------------------------------------------------------------------
    const dim3 grid((N_ROWS + 7) / 8, ACTIVE_E);
    const dim3 block(256);
    nvfp4_dp4a_gemv_rdna2<1><<<grid, block>>>(d_nv_w, d_nv_s, d_nv_g, d_x_even, d_x_odd, d_x_d, d_y, 0);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> h_y_gpu(N_ROWS);
    HIP_CHECK(hipMemcpy(h_y_gpu.data(), d_y, N_ROWS * sizeof(float), hipMemcpyDeviceToHost));

    double max_abs_q8 = 0.0, l2_err_fp32 = 0.0, l2_ref_fp32 = 0.0;
    for (int r = 0; r < 64; ++r) {
        const uint8_t * wb = reinterpret_cast<const uint8_t *>(h_nv_w.data() + static_cast<size_t>(r) * (K_DIM / 8));
        const uint8_t * sb = h_nv_s.data() + static_cast<size_t>(r) * (K_DIM / 16);
        double ref_fp32 = 0.0, ref_q8 = 0.0;
        for (int k = 0; k < K_DIM; ++k) {
            const uint8_t nib = (k & 1) ? (wb[k >> 1] >> 4) : (wb[k >> 1] & 0x0F);
            const double  w   = static_cast<double>(cpu_decode_e2m1(nib)) *
                                static_cast<double>(cpu_decode_e4m3(sb[k >> 4])) * h_nv_g[0];
            ref_fp32 += w * h_x_f32[k];

            const int b32 = k >> 5;
            const double d = h_x_d[b32];
            const double xq = std::clamp<double>(std::rint(h_x_f32[k] / (d > 0.0 ? d : 1.0)), -127.0, 127.0) * d;
            ref_q8 += w * xq;
        }
        max_abs_q8  = std::max(max_abs_q8, std::fabs(static_cast<double>(h_y_gpu[r]) - ref_q8));
        const double diff = static_cast<double>(h_y_gpu[r]) - ref_fp32;
        l2_err_fp32 += diff * diff;
        l2_ref_fp32 += ref_fp32 * ref_fp32;
    }
    const double rel_l2_pct = 100.0 * std::sqrt(l2_err_fp32 / std::max(l2_ref_fp32, 1e-12));
    std::printf("[GEMV Check ] NVFP4*Q8_0 max_abs_err = %.2e (FP32-Rundung), vs FP32-X rel_L2 = %.3f%%\n\n",
                max_abs_q8, rel_l2_pct);

    // ------------------------------------------------------------------------
    // 4. Rohe VRAM-Read-Baseline (256 MiB)
    // ------------------------------------------------------------------------
    const size_t base_bytes = 256ull * 1024 * 1024;
    uint4 *d_base = nullptr;
    uint32_t *d_sink = nullptr;
    HIP_CHECK(hipMalloc(&d_base, base_bytes));
    HIP_CHECK(hipMalloc(&d_sink, sizeof(uint32_t)));
    HIP_CHECK(hipMemset(d_base, 0x5A, base_bytes));

    const float base_us = measure_avg_us([&](int) {
        vram_read_baseline_kernel<<<prop.multiProcessorCount * 8, 256>>>(d_base, base_bytes / sizeof(uint4), d_sink);
    }, 10, 60);
    const double peak_vram_gbs = (static_cast<double>(base_bytes) / 1e9) / (base_us * 1e-6);
    std::printf("=== VRAM-Read-Baseline (256 MiB uint4) ===\n");
    std::printf("  Real messbarer VRAM-Read-Peak: %6.1f GB/s (%.1f us)\n\n", peak_vram_gbs, base_us);
    HIP_CHECK(hipFree(d_base));
    HIP_CHECK(hipFree(d_sink));

    // ------------------------------------------------------------------------
    // 5. NVFP4 dp4a Benchmarks (8 aktive Experts = 23,89 MB Gewichte+Scales)
    // ------------------------------------------------------------------------
    const double nv_bytes = static_cast<double>(ACTIVE_E) * N_ROWS * (K_DIM / 2 + K_DIM / 16);

    auto run_nv_bench = [&](const char * label, auto launch_fn, int m_tokens) {
        const float us = measure_avg_us(launch_fn, 32, 256);
        const double gbs = (nv_bytes / 1e9) / (us * 1e-6);
        std::printf("  %-34s | %6.1f us | %6.1f GB/s | %5.1f%% VRAM-Peak | %.1f us/tok\n",
                    label, us, gbs, 100.0 * gbs / peak_vram_gbs, us / m_tokens);
    };

    std::printf("=== NVFP4 (Formel 3 v_perm_b32 + sdot4, Formel 1 E4M3-Scales) [8x 2304x2304 = %.2f MB] ===\n",
                nv_bytes / 1e6);
    run_nv_bench("NVFP4 M=1 Cold (VRAM, 128E Pool)", [&](int it) {
        nvfp4_dp4a_gemv_rdna2<1><<<grid, block>>>(d_nv_w, d_nv_s, d_nv_g, d_x_even, d_x_odd, d_x_d, d_y, (it * ACTIVE_E) % N_EXPERTS_POOL);
    }, 1);
    run_nv_bench("NVFP4 M=4 Cold (DSpark, 128E Pool)", [&](int it) {
        nvfp4_dp4a_gemv_rdna2<4><<<grid, block>>>(d_nv_w, d_nv_s, d_nv_g, d_x_even, d_x_odd, d_x_d, d_y, (it * ACTIVE_E) % N_EXPERTS_POOL);
    }, 4);
    run_nv_bench("NVFP4 M=1 Hot  (Infinity Cache)", [&](int) {
        nvfp4_dp4a_gemv_rdna2<1><<<grid, block>>>(d_nv_w, d_nv_s, d_nv_g, d_x_even, d_x_odd, d_x_d, d_y, 0);
    }, 1);
    run_nv_bench("NVFP4 M=4 Hot  (DSpark, InfCache)", [&](int) {
        nvfp4_dp4a_gemv_rdna2<4><<<grid, block>>>(d_nv_w, d_nv_s, d_nv_g, d_x_even, d_x_odd, d_x_d, d_y, 0);
    }, 4);

    HIP_CHECK(hipFree(d_nv_w));
    HIP_CHECK(hipFree(d_nv_s));
    HIP_CHECK(hipFree(d_nv_g));

    // ------------------------------------------------------------------------
    // 6. MXFP8 fdot2 Benchmarks (Layer 20-23, 8 aktive Experts = 43,79 MB)
    // ------------------------------------------------------------------------
    const size_t mx_w_elems = static_cast<size_t>(N_EXPERTS_POOL) * N_ROWS * (K_DIM / 4);
    const size_t mx_s_elems = static_cast<size_t>(N_EXPERTS_POOL) * N_ROWS * (K_DIM / 32);
    uint32_t *d_mx_w = nullptr;
    uint8_t  *d_mx_s = nullptr;
    f16x2    *d_x_lo = nullptr, *d_x_hi = nullptr;
    HIP_CHECK(hipMalloc(&d_mx_w, mx_w_elems * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_mx_s, mx_s_elems * sizeof(uint8_t)));
    HIP_CHECK(hipMalloc(&d_x_lo, h_x_lo.size() * sizeof(f16x2)));
    HIP_CHECK(hipMalloc(&d_x_hi, h_x_hi.size() * sizeof(f16x2)));
    HIP_CHECK(hipMemset(d_mx_w, 0x38, mx_w_elems * sizeof(uint32_t))); // E4M3 1.0
    HIP_CHECK(hipMemset(d_mx_s, 127,  mx_s_elems * sizeof(uint8_t)));  // ue8m0 2^0 = 1.0
    HIP_CHECK(hipMemcpy(d_x_lo, h_x_lo.data(), h_x_lo.size() * sizeof(f16x2), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_x_hi, h_x_hi.data(), h_x_hi.size() * sizeof(f16x2), hipMemcpyHostToDevice));

    const double mx_bytes = static_cast<double>(ACTIVE_E) * N_ROWS * (K_DIM + K_DIM / 32);
    auto run_mx_bench = [&](const char * label, auto launch_fn, int m_tokens) {
        const float us = measure_avg_us(launch_fn, 32, 256);
        const double gbs = (mx_bytes / 1e9) / (us * 1e-6);
        std::printf("  %-34s | %6.1f us | %6.1f GB/s | %5.1f%% VRAM-Peak | %.1f us/tok\n",
                    label, us, gbs, 100.0 * gbs / peak_vram_gbs, us / m_tokens);
    };

    std::printf("\n=== MXFP8 (Formel 1 v_perm_b32 + v_dot2_f32_f16) [8x 2304x2304 = %.2f MB] ===\n",
                mx_bytes / 1e6);
    run_mx_bench("MXFP8 M=1 Cold (VRAM, 128E Pool)", [&](int it) {
        mxfp8_fdot2_gemv_rdna2<1><<<grid, block>>>(d_mx_w, d_mx_s, d_x_lo, d_x_hi, d_y, (it * ACTIVE_E) % N_EXPERTS_POOL);
    }, 1);
    run_mx_bench("MXFP8 M=4 Cold (DSpark, 128E Pool)", [&](int it) {
        mxfp8_fdot2_gemv_rdna2<4><<<grid, block>>>(d_mx_w, d_mx_s, d_x_lo, d_x_hi, d_y, (it * ACTIVE_E) % N_EXPERTS_POOL);
    }, 4);
    run_mx_bench("MXFP8 M=1 Hot  (Infinity Cache)", [&](int) {
        mxfp8_fdot2_gemv_rdna2<1><<<grid, block>>>(d_mx_w, d_mx_s, d_x_lo, d_x_hi, d_y, 0);
    }, 1);

    HIP_CHECK(hipFree(d_mx_w));
    HIP_CHECK(hipFree(d_mx_s));
    HIP_CHECK(hipFree(d_x_lo));
    HIP_CHECK(hipFree(d_x_hi));
    HIP_CHECK(hipFree(d_x_even));
    HIP_CHECK(hipFree(d_x_odd));
    HIP_CHECK(hipFree(d_x_d));
    HIP_CHECK(hipFree(d_y));
    return 0;
}
```
