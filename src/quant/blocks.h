// ---------------------------------------------------------------------------
// GGUF quantized blocks
// Block layouts for Q8_0, Q4_0, Q4_K, IQ3_XXS, IQ1_S and the Q8_1
// activations, their decode helpers and the activation quantizer.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

#pragma pack(push, 1)
struct block_q8_0 {
    uint16_t d;
    int8_t   qs[QK8_0];
};

struct block_q4_0 {
    uint16_t d;
    uint8_t  qs[QK4_0 / 2];
};

// GGUF Q4_K (`Q4_K_M`) 256-weight super-block (144 bytes = 4.5 bits/weight)
struct block_q4_K {
    uint16_t d;                // Super-block FP16 scale for 6-bit sub-block scales
    uint16_t dmin;             // Super-block FP16 scale for 6-bit sub-block mins
    uint8_t  scales[12];       // Bit-packed 6-bit scales (8) and 6-bit mins (8)
    uint8_t  qs[QK_K / 2];     // 128 bytes of 4-bit unsigned nibbles (256 weights)
};

// GGUF IQ3_XXS 256-weight super-block (98 bytes = 3.0625 bits/weight)
// Uses a 256-entry non-linear codebook + 7-bit signs + 4-bit sub-block scales.
// Lookups output `packed_half2` (FP16x2) directly into hardware `v_dot2_f32_f16`!
struct block_iq3_xxs {
    uint16_t d;                   // Super-block FP16 scale (2 bytes)
    uint8_t  qs[QK_K / 4];        // 64 bytes: 64 8-bit codebook indices (4 weights each)
    uint8_t  scales_and_signs[QK_K / 8]; // 32 bytes: 8 x uint32_t (28-bit signs + 4-bit scale)
};

// GGUF IQ1_S 256-weight ternary super-block (50 bytes = 1.5625 bits/weight)
// Ternary values {-1, 0, +1} fit directly into signed `int8_t` for `rocm_dp4a`!
struct block_iq1_s {
    uint16_t d;                   // Super-block FP16 scale
    uint8_t  qs[QK_K / 8];        // 32 bytes: ternary base-3 grid indices
    uint16_t qh[QK_K / 32];       // 16 bytes: sub-block scales & high bits
};

struct block_q8_1 {
    float   d;
    float   s;
    int32_t qs_packed[8];
};
#pragma pack(pop)

__host__ __device__ __forceinline__ void unpack_q4_0_bytes_for_dp4a(
    uint32_t packed_4bytes,
    int32_t& out_low_4x8,
    int32_t& out_high_4x8
) {
    out_low_4x8  = int32_t(packed_4bytes & 0x0F0F0F0Fu);
    out_high_4x8 = int32_t((packed_4bytes >> 4) & 0x0F0F0F0Fu);
}

// Decode 6-bit sub-block scale `sc` and min `m` for sub-block `is` in [0..7] from Q4_K
__host__ __device__ __forceinline__ void decode_q4_K_scale_min(
    int is, const uint8_t* __restrict__ q, uint8_t& d_sc, uint8_t& d_m
) {
    if (is < 4) {
        d_sc = q[is] & 63;
        d_m  = q[is + 4] & 63;
    } else {
        d_sc = (q[is + 4] & 0x0F) | ((q[is - 4] >> 6) << 4);
        d_m  = (q[is + 4] >>   4) | ((q[is - 0] >> 6) << 4);
    }
}

// Encode 8 sub-block 6-bit scales `sc[8]` and mins `m[8]` into Q4_K `scales[12]`
__host__ __device__ __forceinline__ void encode_q4_K_scales_mins(
    const uint8_t sc[8], const uint8_t m[8], uint8_t out_scales[12]
) {
    for (int j = 0; j < 4; ++j) {
        out_scales[j]     = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6);
        out_scales[j + 4] = (m[j]  & 63) | ((m[j + 4]  >> 4) << 6);
        out_scales[j + 8] = (sc[j + 4] & 0x0F) | ((m[j + 4] & 0x0F) << 4);
    }
}

// IQ3_XXS Non-Linear Codebook -> Outputs two `packed_half2` (FP16x2) registers!
// Instead of expanding to 4x FP32 floats (16 bytes), this outputs 2x `packed_half2`
// (8 bytes) scaled by `sub_scale` & sign bits, ready for hardware `v_dot2_f32_f16`!
__host__ __device__ __forceinline__ uint8_t iq3_xxs_extract_sign4_parity(
    uint32_t aux32,
    int g
) {
    const int oct = g >> 1;
    const uint8_t s7 = uint8_t((aux32 >> (oct * 7)) & 0x7Fu);
    // Compute XOR parity of the 7 lower bits so bit 7 makes total parity even
    uint8_t p = s7 ^ (s7 >> 4);
    p ^= (p >> 2);
    p ^= (p >> 1);
    const uint8_t s8 = s7 | uint8_t((p & 1u) << 7);
    return (g & 1) ? uint8_t((s8 >> 4) & 0x0Fu) : uint8_t(s8 & 0x0Fu);
}
__host__ __device__ __forceinline__ void iq3_xxs_lookup_half2(
    uint8_t grid_idx,
    uint8_t sign_bits_4,
    float   sub_scale,
    packed_half2& out_lo_h2,
    packed_half2& out_hi_h2
) {
    // 4-level non-linear codebook {0.5, 2.5, 5.5, 10.5} (near-zero bottom level
    // minimizes parity sign-flip error on the smallest weight in an octet)
    constexpr float kLevels[4] = { 0.5f, 2.5f, 5.5f, 10.5f };
    float v0 = kLevels[(grid_idx >> 0) & 3] * ((sign_bits_4 & 1) ? -sub_scale : sub_scale);
    float v1 = kLevels[(grid_idx >> 2) & 3] * ((sign_bits_4 & 2) ? -sub_scale : sub_scale);
    float v2 = kLevels[(grid_idx >> 4) & 3] * ((sign_bits_4 & 4) ? -sub_scale : sub_scale);
    float v3 = kLevels[(grid_idx >> 6) & 3] * ((sign_bits_4 & 8) ? -sub_scale : sub_scale);

    out_lo_h2 = { fp32_to_fp16(v0), fp32_to_fp16(v1) };
    out_hi_h2 = { fp32_to_fp16(v2), fp32_to_fp16(v3) };
}


__host__ __device__ void quantize_row_fp32_to_q8_1_block(
    const float* __restrict__ src_32,
    block_q8_1*  __restrict__ dst_block
) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float av = fabsf(src_32[i]);
        if (av > amax) amax = av;
    }

    const float d  = amax / 127.0f;
    const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;

    uint32_t packed[8] = {0};
    int32_t sum_q = 0;
    for (int i = 0; i < 32; ++i) {
        int32_t q = static_cast<int32_t>(roundf(src_32[i] * id));
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        sum_q += q;
        packed[i >> 2] |= (uint32_t(uint8_t(int8_t(q))) << ((i & 3) * 8));
    }

    dst_block->d = d;
    dst_block->s = d * static_cast<float>(sum_q);
    for (int j = 0; j < 8; ++j) {
        dst_block->qs_packed[j] = static_cast<int32_t>(packed[j]);
    }
}

__global__ void kernel_quantize_fp32_to_q8_1(
    const float* __restrict__ input,
    block_q8_1*  __restrict__ output,
    int total_blocks
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_blocks) {
        quantize_row_fp32_to_q8_1_block(input + idx * 32, &output[idx]);
    }
#else
    #pragma omp parallel for schedule(static)
    for (int idx = 0; idx < total_blocks; ++idx) {
        quantize_row_fp32_to_q8_1_block(input + idx * 32, &output[idx]);
    }
#endif
}
