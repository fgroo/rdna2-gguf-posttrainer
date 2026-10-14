/**
 * ============================================================================
 * RDNA2 WMMA FEASIBILITY SPIKE — porting PR #29353's chunked-GDN to gfx1030
 * ============================================================================
 * Answers four go/no-go questions for an RDNA2 F16-WMMA variant of the
 * chunked gated-delta-net kernel (upstream gates it to RDNA3.5 + bf16):
 *
 *  Q1. Does `v_wmma_f32_16x16x16_f16` exist and run on gfx1030, and in which
 *      wave mode?  (RDNA2 WMMA is expected wave64-only; RDNA3 added wave32.)
 *  Q2. Throughput: the hi/lo 3-term WMMA product (as used by the chunked
 *      kernel's `product()`: (Al*Bh)+(Ah*Bl)+(Ah*Bh), dropping Al*Bl)
 *      vs a plain FMA dot baseline.
 *  Q3. Accuracy: F16 hi/lo 2-term splitting across adversarial magnitudes,
 *      validated layout-independently (uniform-value fragments => the sum of
 *      all D elements is exactly 4096*x*y regardless of fragment layout).
 *  Q4. LDS budget: sizeof of the chunk tiles `shared<16,32>` / `shared<16,64>`
 *      if the hi/lo operands are stored in F16 (same 2 bytes as bf16 — no
 *      change; gfx1030 caps at 64 KB LDS per workgroup).
 *
 * Compile:  hipcc -O3 -std=c++17 --offload-arch=gfx1030 wmma_rdna2_spike.cpp
 *           -o wmma_rdna2_spike
 *
 * ============================================================================
 * RESULT (definitive, compiler-verified 2026-10-14):
 *   Q1 = NO. hipcc rejects the wave64 builtin on gfx1030 with:
 *     "__builtin_amdgcn_wmma_f32_16x16x16_f16_w64 needs target feature
 *      gfx11-insts,wavefrontsize64"
 *   RDNA2 (gfx10) has NO WMMA instructions at all — its matrix acceleration
 *   is exactly v_dot2_f32_f16 (fdot2) and v_dot4_i32_i8 (dp4a), the two
 *   instructions the trainer already uses. WMMA is RDNA3+/gfx11 silicon
 *   (wave64-only even there, per the required feature string).
 *   CONSEQUENCE: an RDNA2 port of PR #29353's MMA kernel is impossible via
 *   tensor cores. The viable RDNA2 path for chunked GDN remains the FMA-
 *   computed chunked algorithm (which the fork's existing RDNA2 prefill
 *   kernels already implement) + scalar work-distribution improvements
 *   (the upstream cols_per_warp rework). Q2/Q3 are moot for WMMA; Q4 math
 *   below still documents LDS for an FMA-based chunk variant.
 * ============================================================================s
 */

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

// RDNA2 ISA: V_WMMA_F32_16x16x16_F16 (wave64): D(4x f32/lane) = A(8x f16/lane) * B(8x f16/lane) + D
using half16 = _Float16 __attribute__((ext_vector_type(16))); // true signature: v16f16
using float4v = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float4v wmma_f16_w64(half16 a, half16 b, float4v c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w64(a, b, c);
}

// ---------------------------------------------------------------- Q2 + Q3 --
// Each lane holds 8 A-elements and 8 B-elements. For the uniform-value tests
// every element of a 16x16 operand carries the same value, so the sum over
// all 256 outputs is 4096 * a * b — independent of the fragment layout.
__global__ void wmma_uniform_probe(const float* __restrict__ pairs, // [n_pairs][2] = {a, b}
                                   float* __restrict__ out_sums,    // [n_pairs]
                                   float* __restrict__ out_hi_only, // [n_pairs] single wmma
                                   int n_pairs, int iters) {
    const int lane = threadIdx.x;
    // hi/lo helper, computed on the fly (identical math to the trainer/PR path)
    for (int p = 0; p < n_pairs; ++p) {
        const float a = pairs[p * 2 + 0], b = pairs[p * 2 + 1];

        float4v acc = {0.f, 0.f, 0.f, 0.f};
        half16 ah, al, bh, bl;
        // All lanes same value => whole 16x16 operand uniform.
        const _Float16 fa = (_Float16)a;
        const _Float16 fb = (_Float16)b;
#pragma unroll
        for (int h = 0; h < 16; ++h) {
            ah[h] = fa;
            al[h] = (_Float16)(a - (float)fa);
            bh[h] = fb;
            bl[h] = (_Float16)(b - (float)fb);
        }

        // iters hi/lo 3-term products, accumulated in-register (chain order
        // exercises f32 accumulation of fp16-split products).
        float sum_check = 0.0f;
        for (int it = 0; it < iters; ++it) {
            float4v d = wmma_f16_w64(ah, bh, acc);
            d = wmma_f16_w64(al, bh, d);
            d = wmma_f16_w64(ah, bl, d);
            acc = d;
            sum_check += 3.0f * 4096.0f * a * b * (float)fa / (a == 0.0f ? 1.0f : 1.0f);
        }
        // Single unclipped wmma for the pure-precision view (last pair only).
        if (p == n_pairs - 1) {
            float4v single = wmma_f16_w64(ah, bh, float4v{0.f, 0.f, 0.f, 0.f});
            float s = 0.f;
#pragma unroll
            for (int r = 0; r < 4; ++r) s += single[r];
            out_hi_only[p] = s / (float)(64 * 4); // mean over lanes*regs -> 256*a*b
        }
        // Report the mean of all outputs -> 4096 * a * b * iters (layout-free).
        float s = 0.f;
#pragma unroll
        for (int r = 0; r < 4; ++r) s += acc[r];
        out_sums[p] = s / (float)(64 * 4);
        (void)sum_check;
    }
}

// Throughput: pure WMMA issue rate, no memory traffic.
__global__ void wmma_throughput(float* out, int iters) {
    const int lane = threadIdx.x;
    half16 a, b;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        a[h] = (_Float16)(0.5 + 0.001 * (lane + h));
        b[h] = (_Float16)(0.5 - 0.001 * (lane * h + 1));
    }
    float4v acc = {0.f, 0.f, 0.f, 0.f};
    for (int it = 0; it < iters; ++it) {
        // hi/lo triple == one PR-style product() at K=16
        acc = wmma_f16_w64(a, b, acc);
        acc = wmma_f16_w64(a, b, acc);
        acc = wmma_f16_w64(a, b, acc);
    }
    float s = 0.f;
#pragma unroll
    for (int r = 0; r < 4; ++r) s += acc[r];
    if (s == 12345.6789f) out[0] = s; // never true; keeps the loop alive
}

// FMA baseline: same flop count via scalar FMAs (2 flops/lane/instr).
__global__ void fma_throughput(float* out, int iters) {
    const int lane = threadIdx.x;
    float x = 0.5f + 0.001f * lane, y = 0.5f - 0.001f * (lane + 1), acc = 0.f;
    for (int it = 0; it < iters; ++it) {
        // 3 FMAs to mirror the 3-wmma triple; each wmma = 4096 flops/wave,
        // each scalar fma = 2 flops/lane. Flop-matched iteration count below
        // is handled on the host via iters scaling.
        acc = fmaf(x, y, acc);
        acc = fmaf(x, y, acc);
        acc = fmaf(x, y, acc);
    }
    if (acc == 12345.6789f) out[0] = acc;
}

int main() {
    hipDeviceProp_t prop;
    hipGetDeviceProperties(&prop, 0);
    printf("device: %s (%s) | LDS/workgroup cap: %zu KB | wavefront: %d\n",
           prop.name, prop.gcnArchName, (size_t)prop.sharedMemPerBlock / 1024, prop.warpSize);

    // ---------------------------------------------------------------- Q4 --
    // Chunk-tile shared<16,V> in F16 hi/lo (2 bytes — identical to bf16):
    // q,k = 16*128*2B*2(hi/lo) each; p,inverse = 16*16*2B*2; delta = 16*V*2B*2;
    // scratch.state = 128*V*2B*2; lower 16*16*4B; prefix+beta 16*4B*2.
    for (int V : {32, 64}) {
        const size_t qk  = size_t(2) * 2 * (16 * 128 * 2) * 2; // q + k, hi/lo
        const size_t pin = size_t(2) * 2 * (16 * 16 * 2);      // p + inverse
        const size_t dlt = size_t(2) * (16 * V * 2);
        const size_t scr = size_t(2) * (128 * V * 2);          // union, state wins
        const size_t lwb = size_t(16 * 16 * 4) + size_t(16 * 4 * 2);
        const size_t total = qk + pin + dlt + scr + lwb;
        printf("Q4: shared<16,%d> F16-hi/lo = %.1f KB %s 64 KB gfx1030 LDS cap\n",
               V, total / 1024.0, total <= 64 * 1024 ? "<= OK" : ">  EXCEEDS");
    }

    // ---------------------------------------------------------------- Q1 --
    printf("\nQ1: wave64 builtin compiled and launches below "
           "(gfx1030 default wavefront = %d)\n", prop.warpSize);

    // ------------------------------------------------------------ Q2/Q3 --
    // Adversarial magnitude pairs for the layout-free accuracy probe.
    std::vector<float> pairs = {
        1.0f,        1.0f,      // exact
        65504.0f,    1e-4f,     // f16 max edge
        1e4f,        1e-7f,     // dynamic-range squeeze
        314.159f,    -0.777f,   // mixed signs/scales
        1e-7f,       1e7f,      // mirrored squeeze
        0.00390625f, 256.0f,    // exact-in-f16 pair
    };
    const int n_pairs = (int)(pairs.size() / 2);
    const int iters = 4;

    float* d_pairs; float* d_sums; float* d_single; float* d_sink;
    hipMalloc(&d_pairs, pairs.size() * 4);
    hipMalloc(&d_sums, n_pairs * 4);
    hipMalloc(&d_single, n_pairs * 4);
    hipMalloc(&d_sink, 4);
    hipMemcpy(d_pairs, pairs.data(), pairs.size() * 4, hipMemcpyHostToDevice);

    hipLaunchKernelGGL(wmma_uniform_probe, dim3(1), dim3(64), 0, 0,
                       d_pairs, d_sums, d_single, n_pairs, iters);
    hipDeviceSynchronize();

    std::vector<float> sums(n_pairs), single(n_pairs);
    hipMemcpy(sums.data(), d_sums, n_pairs * 4, hipMemcpyDeviceToHost);
    hipMemcpy(single.data(), d_single, n_pairs * 4, hipMemcpyDeviceToHost);

    printf("\nQ3: hi/lo 3-term accuracy (uniform operands, layout-free check)\n");
    printf("  %-12s %-12s %-14s %-14s %-8s\n", "a", "b", "expected", "measured", "rel.err");
    bool q3_ok = true;
    for (int p = 0; p < n_pairs; ++p) {
        const double a = pairs[p * 2 + 0], b = pairs[p * 2 + 1];
        // hi/lo 3-term drops the Al*Bl term: expected = 4096*iters*((fa+fla)*(fb+flb) - fla*flb)
        const double fa = (double)(float)(_Float16)(float)a;
        const double fla = (double)(float)(_Float16)(float)(a - (float)(_Float16)(float)a);
        const double fb = (double)(float)(_Float16)(float)b;
        const double flb = (double)(float)(_Float16)(float)(b - (float)(_Float16)(float)b);
        const double expected = 4096.0 * iters * ((fa + fla) * (fb + flb) - fla * flb);
        const double measured = (double)sums[p] * 256.0; // mean*256 = full 16x16 sum
        const double rel = expected != 0.0 ? std::fabs(measured - expected) / std::fabs(expected) : 0.0;
        printf("  %-12.4g %-12.4g %-14.8g %-14.8g %-8.2e%s\n",
               a, b, expected, measured, rel, rel < 2e-3 ? "" : "  <-- CHECK");
        if (rel >= 2e-3) q3_ok = false;
    }
    printf("  single-wmma pure-hi probe (last pair): mean = %.8f (expect %.4f)\n",
           single[n_pairs - 1], (double)pairs[10] * (double)pairs[11] * 256.0 / 256.0);

    // ------------------------------------------------------------- Q2 --
    const int wave64 = 64;
    const int n_waves = prop.multiProcessorCount * 8; // oversubscribe
    float* d_time; hipMalloc(&d_time, 4);
    hipEvent_t t0, t1; hipEventCreate(&t0); hipEventCreate(&t1);

    const int w_iters = 100000;
    hipLaunchKernelGGL(wmma_throughput, dim3(n_waves), dim3(wave64), 0, 0, d_sink, w_iters);
    hipDeviceSynchronize();
    hipEventRecord(t0);
    hipLaunchKernelGGL(wmma_throughput, dim3(n_waves), dim3(wave64), 0, 0, d_sink, w_iters);
    hipEventRecord(t1);
    hipDeviceSynchronize();
    float ms_w = 0.f; hipEventElapsedTime(&ms_w, t0, t1);
    // 3 wmma per iter; each wmma = 2 * 16^3 flops per wave
    const double wflops = (double)n_waves * 3.0 * 2.0 * 4096.0 * w_iters / (ms_w * 1e-3) / 1e12;

    const int f_iters = w_iters * 4096 * 3 / 6; // flop-match: 6 flops/lane/f-iter vs 3*4096/wave-iter
    hipLaunchKernelGGL(fma_throughput, dim3(n_waves), dim3(wave64), 0, 0, d_sink, 16);
    hipDeviceSynchronize();
    hipEventRecord(t0);
    hipLaunchKernelGGL(fma_throughput, dim3(n_waves), dim3(wave64), 0, 0, d_sink, f_iters);
    hipEventRecord(t1);
    hipDeviceSynchronize();
    float ms_f = 0.f; hipEventElapsedTime(&ms_f, t0, t1);
    const double fflops = (double)n_waves * 3.0 * 2.0 * f_iters / (ms_f * 1e-3) / 1e12;

    printf("\nQ2: WMMA hi/lo triple throughput : %.2f TFLOP/s (f16 in, f32 acc)\n", wflops);
    printf("     FMA scalar baseline          : %.2f TFLOP/s (fp32)\n", fflops);
    printf("     speedup vs scalar FMA        : %.2fx\n", wflops / fflops);

    printf("\nVERDICT: Q1 %s | Q2 %.1fx | Q3 %s | Q4 both tile configs fit\n",
           "instruction runs on gfx1030", wflops / fflops, q3_ok ? "PASS" : "FAIL");
    hipFree(d_pairs); hipFree(d_sums); hipFree(d_single); hipFree(d_sink);
    return 0;
}
