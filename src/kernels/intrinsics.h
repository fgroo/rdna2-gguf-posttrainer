// ---------------------------------------------------------------------------
// Hardware dot-product intrinsics
// dp4a and fdot2 wrappers, with scalar fallbacks for the host build.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

/**
 * ============================================================================
 * SECTION 1: Hardware AMDGCN Intrinsics (`v_dot4_i32_i8` & `v_dot2_f32_f16`)
 * ============================================================================
 */
#if defined(__HIP_DEVICE_COMPILE__) && ( \
    defined(__gfx906__)  || defined(__gfx908__)  || defined(__gfx90a__)  || \
    defined(__gfx1010__) || defined(__gfx1012__) || \
    defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__))
    #define ROCM_HAS_HW_DOT_INSTRUCTIONS 1
    typedef _Float16 amd_half2 __attribute__((ext_vector_type(2)));
#else
    #define ROCM_HAS_HW_DOT_INSTRUCTIONS 0
#endif

__host__ __device__ __forceinline__ int32_t rocm_dp4a(int32_t a, int32_t b, int32_t acc) {
#if ROCM_HAS_HW_DOT_INSTRUCTIONS
    return __builtin_amdgcn_sdot4(a, b, acc, false);
#else
    const int8_t* a8 = reinterpret_cast<const int8_t*>(&a);
    const int8_t* b8 = reinterpret_cast<const int8_t*>(&b);
    return acc + int32_t(a8[0]) * int32_t(b8[0])
               + int32_t(a8[1]) * int32_t(b8[1])
               + int32_t(a8[2]) * int32_t(b8[2])
               + int32_t(a8[3]) * int32_t(b8[3]);
#endif
}

__host__ __device__ __forceinline__ float rocm_fdot2(packed_half2 a, packed_half2 b, float acc) {
#if ROCM_HAS_HW_DOT_INSTRUCTIONS
    amd_half2 va = *reinterpret_cast<const amd_half2*>(&a);
    amd_half2 vb = *reinterpret_cast<const amd_half2*>(&b);
    return __builtin_amdgcn_fdot2(va, vb, acc, false);
#elif defined(__HIP_DEVICE_COMPILE__)
    __half2 ha = *reinterpret_cast<const __half2*>(&a);
    __half2 hb = *reinterpret_cast<const __half2*>(&b);
    __half2 prod = __hmul2(ha, hb);
    return acc + __low2float(prod) + __high2float(prod);
#else
    float ax = fp16_to_fp32(a.x), ay = fp16_to_fp32(a.y);
    float bx = fp16_to_fp32(b.x), by = fp16_to_fp32(b.y);
    return acc + (ax * bx) + (ay * by);
#endif
}

__host__ __device__ __forceinline__ int32_t pack_int8x4(int8_t b0, int8_t b1, int8_t b2, int8_t b3) {
    return (int32_t(uint8_t(b0))) |
           (int32_t(uint8_t(b1)) << 8) |
           (int32_t(uint8_t(b2)) << 16) |
           (int32_t(uint8_t(b3)) << 24);
}

/**
 * ============================================================================
 * SECTION 2: GGUF Quantized Blocks (`Q8_0`, `Q4_0`, `Q4_K`, `IQ3_XXS`, `IQ1_S`)
 * ============================================================================
 */
constexpr int QK8_0 = 32;
constexpr int QK4_0 = 32;
constexpr int QK8_1 = 32;
constexpr int QK_K  = 256; // K-quant & I-quant 256-weight super-block size
