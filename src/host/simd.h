// ---------------------------------------------------------------------------
// Host SIMD path
// AVX2 + F16C dot products and the L3-resident Q4_0 forward for the host
// build.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

/**
 * ============================================================================
 * SECTION 8.6: AMD 3D V-Cache (X3D) L3-Resident AVX2 + F16C CPU-SIMD Path
 * ============================================================================
 */
#define RGGUF_HAS_POSIX_MMAP 1
#define RGGUF_HAS_POSIX_MMAP 0
// AVX2+F16C CPU-SIMD path (X3D L3-resident kernels + PART 9 dot1/dot4_f16_f32).
// Previously a bare `#define ... 1` + `#define ... 0` silently disabled this
// path (last definition wins), demoting all FP16 dots to the scalar fdot2
// fallback. Honor a caller-provided toggle instead.
#ifndef RGGUF_HAS_X86_AVX2_SIMD
#define RGGUF_HAS_X86_AVX2_SIMD 1
#endif
#include <immintrin.h>

/**
 * ============================================================================
 * 2. AMD 3D V-Cache (`X3D`) L3-Resident AVX2 + F16C + FMA SIMD Kernels
 * ============================================================================
 * Designed for AMD Ryzen X3D (96 MB L3 per CCD) and EPYC Genoa-X:
 *  - Uses `_mm256_maddubs_epi16` + `_mm256_madd_epi16` to execute 32-way
 *    int8/uint8 dot products per AVX2 register.
 *  - Uses `_mm256_cvtph_ps` (`F16C`) + `_mm256_fmadd_ps` (`FMA`) for 8-wide
 *    FP16->FP32 dot products.
 *  - Uses Weight-Stationary L3 Cache Blocking (`X3D_L3_TILE_N = 1024`): keeps
 *    quantized weight rows hot in the 96 MB L3 3D V-Cache while streaming all
 *    token activations `b = 0..T-1` over the L3-resident weight tile.
 */
constexpr int X3D_L3_TILE_N = 1024; // Fits comfortably inside 96 MB 3D V-Cache

#if RGGUF_HAS_X86_AVX2_SIMD
inline int32_t hsum_epi32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

inline float hsum_ps_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
#endif

// AVX2 + FMA hardware-accelerated `Q4_0 x Q8_1` dot product
inline float vec_dot_q4_0_q8_1_x3d_simd(
    const block_q4_0* __restrict__ bw,
    const block_q8_1* __restrict__ bx,
    int num_blocks_k
) {
#if RGGUF_HAS_X86_AVX2_SIMD
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones_16 = _mm256_set1_epi16(1);
    __m256 acc_f = _mm256_setzero_ps();
    float tail_sum = 0.0f;

    for (int ib = 0; ib < num_blocks_k; ++ib) {
        _mm_prefetch(reinterpret_cast<const char*>(&bw[ib + 2]), _MM_HINT_T0);
        // Load 16 bytes of Q4_0 nibbles -> unpack to 32 unsigned bytes [0..15]
        __m128i q4_128  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bw[ib].qs));
        __m128i q4_hi   = _mm_srli_epi16(q4_128, 4);
        __m256i q4_256  = _mm256_and_si256(_mm256_set_m128i(q4_hi, q4_128), mask_lo);

        // Load 32 signed int8 activations from Q8_1
        __m256i q8_256  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bx[ib].qs_packed));

        // `_mm256_maddubs_epi16` multiplies unsigned bytes (q4_256) by signed bytes (q8_256)!
        __m256i prod_16 = _mm256_maddubs_epi16(q4_256, q8_256);
        __m256i prod_32 = _mm256_madd_epi16(prod_16, ones_16);
        int32_t sumi    = hsum_epi32_avx2(prod_32);

        float d_w = fp16_to_fp32(bw[ib].d);
        tail_sum += d_w * (bx[ib].d * static_cast<float>(sumi) - 8.0f * bx[ib].s);
    }
    (void)acc_f;
    return tail_sum;
#else
    return vec_dot_q4_0_q8_1_dp4a(bw, bx, num_blocks_k);
#endif
}

// L3 3D V-Cache Weight-Stationary Forward GEMM (`Y = X * W_q4_0^T`)
inline void x3d_l3_resident_q4_0_forward(
    const block_q4_0* __restrict__ weight_blocks,
    const block_q8_1* __restrict__ x_q8_1,
    float*            __restrict__ out_y,
    int batch_tokens,
    int out_features_N,
    int num_blocks_K
) {
    // Tile across N in L3-sized chunks so `weight_blocks[n0..n1]` stays in 3D V-Cache
    // across all `b = 0..batch_tokens-1`!
    for (int n0 = 0; n0 < out_features_N; n0 += X3D_L3_TILE_N) {
        int n_end = std::min(n0 + X3D_L3_TILE_N, out_features_N);
        #pragma omp parallel for collapse(2) schedule(static)
        for (int n = n0; n < n_end; ++n) {
            for (int b = 0; b < batch_tokens; ++b) {
                const block_q4_0* bw = weight_blocks + n * num_blocks_K;
                const block_q8_1* bx = x_q8_1 + b * num_blocks_K;
                out_y[b * out_features_N + n] = vec_dot_q4_0_q8_1_x3d_simd(bw, bx, num_blocks_K);
            }
        }
    }
}
