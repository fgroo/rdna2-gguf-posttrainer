// ---------------------------------------------------------------------------
// Quantized GEMM kernels
// Forward and transposed-backward matrix products on quantized blocks.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

/**
 * ============================================================================
 * SECTION 3: Frozen GGUF Kernels (`Q8_0`, `Q4_0`, `Q4_K` DP4A, `IQ3_XXS` FDOT2)
 * ============================================================================
 */
__host__ __device__ __forceinline__ float vec_dot_q8_0_q8_1_dp4a(
    const block_q8_0* __restrict__ bw,
    const block_q8_1* __restrict__ bx,
    int num_blocks_k
) {
    float sumf = 0.0f;
    for (int ib = 0; ib < num_blocks_k; ++ib) {
        int32_t sumi = 0;
        const int32_t* w_packed = reinterpret_cast<const int32_t*>(bw[ib].qs);
        const int32_t* x_packed = bx[ib].qs_packed;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sumi = rocm_dp4a(w_packed[j], x_packed[j], sumi);
        }
        const float d_w = fp16_to_fp32(bw[ib].d);
        sumf += (d_w * bx[ib].d) * static_cast<float>(sumi);
    }
    return sumf;
}

__host__ __device__ __forceinline__ float vec_dot_q4_0_q8_1_dp4a(
    const block_q4_0* __restrict__ bw,
    const block_q8_1* __restrict__ bx,
    int num_blocks_k
) {
    float sumf = 0.0f;
    for (int ib = 0; ib < num_blocks_k; ++ib) {
        int32_t sumi = 0;
        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(bw[ib].qs);
        const int32_t*  x_packed = bx[ib].qs_packed;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int32_t w_lo, w_hi;
            unpack_q4_0_bytes_for_dp4a(w_u32[j], w_lo, w_hi);
            sumi = rocm_dp4a(w_lo, x_packed[j],     sumi);
            sumi = rocm_dp4a(w_hi, x_packed[j + 4], sumi);
        }
        const float d_w = fp16_to_fp32(bw[ib].d);
        sumf += d_w * (bx[ib].d * static_cast<float>(sumi) - 8.0f * bx[ib].s);
    }
    return sumf;
}

// Hardware DP4A dot product for GGUF Q4_K (`Q4_K_M`) 256-weight super-blocks
__host__ __device__ __forceinline__ float vec_dot_q4_K_q8_1_dp4a(
    const block_q4_K* __restrict__ bw_super,
    const block_q8_1* __restrict__ bx,
    int num_super_blocks_k
) {
    float sumf = 0.0f;
    for (int sb = 0; sb < num_super_blocks_k; ++sb) {
        const float d_super    = fp16_to_fp32(bw_super[sb].d);
        const float dmin_super = fp16_to_fp32(bw_super[sb].dmin);
        const uint32_t* q4_u32 = reinterpret_cast<const uint32_t*>(bw_super[sb].qs);

        for (int pair = 0; pair < 4; ++pair) {
            uint8_t sc_lo, m_lo, sc_hi, m_hi;
            decode_q4_K_scale_min(2 * pair,     bw_super[sb].scales, sc_lo, m_lo);
            decode_q4_K_scale_min(2 * pair + 1, bw_super[sb].scales, sc_hi, m_hi);

            const block_q8_1& bx_lo = bx[sb * 8 + 2 * pair];
            const block_q8_1& bx_hi = bx[sb * 8 + 2 * pair + 1];
            int32_t sumi_lo = 0;
            int32_t sumi_hi = 0;

            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int32_t w_lo, w_hi;
                unpack_q4_0_bytes_for_dp4a(q4_u32[pair * 8 + j], w_lo, w_hi);
                sumi_lo = rocm_dp4a(w_lo, bx_lo.qs_packed[j], sumi_lo);
                sumi_hi = rocm_dp4a(w_hi, bx_hi.qs_packed[j], sumi_hi);
            }

            sumf += (d_super * float(sc_lo)) * bx_lo.d * float(sumi_lo) - (dmin_super * float(m_lo)) * bx_lo.s;
            sumf += (d_super * float(sc_hi)) * bx_hi.d * float(sumi_hi) - (dmin_super * float(m_hi)) * bx_hi.s;
        }
    }
    return sumf;
}

// Hardware FDOT2 (`v_dot2_f32_f16`) dot product for GGUF `IQ3_XXS` super-blocks
// Lookups emit `packed_half2` (FP16x2) directly into `rocm_fdot2`!
__host__ __device__ __forceinline__ float vec_dot_iq3_xxs_fdot2(
    const block_iq3_xxs* __restrict__ bw_super,
    const float*         __restrict__ x_row,
    int num_super_blocks_k
) {
    float sumf = 0.0f;
    for (int sb = 0; sb < num_super_blocks_k; ++sb) {
        const float d_super = fp16_to_fp32(bw_super[sb].d);
        const uint32_t* sc_signs_u32 = reinterpret_cast<const uint32_t*>(bw_super[sb].scales_and_signs);

        for (int sub = 0; sub < 8; ++sub) {
            uint32_t aux32 = sc_signs_u32[sub];
            uint32_t ls    = aux32 >> 28;
            float sub_scale = d_super * (0.5f + float(ls)) * 0.5f;

            for (int g = 0; g < 8; ++g) {
                uint8_t grid_idx = bw_super[sb].qs[sub * 8 + g];
                uint8_t sign4    = iq3_xxs_extract_sign4_parity(aux32, g);
                packed_half2 w_lo, w_hi;
                iq3_xxs_lookup_half2(grid_idx, sign4, sub_scale, w_lo, w_hi);

                const float* xp = x_row + sb * 256 + sub * 32 + g * 4;
                packed_half2 x_lo = { fp32_to_fp16(xp[0]), fp32_to_fp16(xp[1]) };
                packed_half2 x_hi = { fp32_to_fp16(xp[2]), fp32_to_fp16(xp[3]) };
                sumf = rocm_fdot2(w_lo, x_lo, sumf);
                sumf = rocm_fdot2(w_hi, x_hi, sumf);
            }
        }
    }
    return sumf;
}


// Hardware DP4A dot product for GGUF `IQ1_S` ternary {-1, 0, +1} super-blocks
__host__ __device__ __forceinline__ float vec_dot_iq1_s_q8_1_dp4a(
    const block_iq1_s* __restrict__ bw_super,
    const block_q8_1*  __restrict__ bx,
    int num_super_blocks_k
) {
    float sumf = 0.0f;
    for (int sb = 0; sb < num_super_blocks_k; ++sb) {
        const float d_super = fp16_to_fp32(bw_super[sb].d);
        for (int sub = 0; sub < 8; ++sub) {
            float sub_scale = d_super * float((bw_super[sb].qh[sub] & 0x0F) + 1);
            int32_t sumi = 0;
            for (int j = 0; j < 8; ++j) {
                uint8_t code = bw_super[sb].qs[sub * 4 + (j >> 1)];
                int shift = (j & 1) * 4;
                int8_t t0 = int8_t(((code >> (shift + 0)) & 1) ? 1 : -1);
                int8_t t1 = int8_t(((code >> (shift + 1)) & 1) ? 1 : -1);
                int8_t t2 = int8_t(((code >> (shift + 2)) & 1) ? 1 : -1);
                int8_t t3 = int8_t(((code >> (shift + 3)) & 1) ? 1 : -1);
                int32_t packed_tern = pack_int8x4(t0, t1, t2, t3);
                sumi = rocm_dp4a(packed_tern, bx[sb * 8 + sub].qs_packed[j], sumi);
            }
            sumf += sub_scale * bx[sb * 8 + sub].d * float(sumi);
        }
    }
    return sumf;
}

__global__ void kernel_gguf_forward_dp4a(
    const void*       __restrict__ weight_blocks,
    const block_q8_1* __restrict__ x_q8_1,
    float*            __restrict__ out_y,
    int batch_tokens,
    int out_features_N,
    int num_blocks_K,
    int is_q4_0_flag
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    if (n < out_features_N && b < batch_tokens) {
        const block_q8_1* bx = x_q8_1 + b * num_blocks_K;
        if (is_q4_0_flag) {
            const block_q4_0* bw = static_cast<const block_q4_0*>(weight_blocks) + n * num_blocks_K;
            out_y[b * out_features_N + n] = vec_dot_q4_0_q8_1_dp4a(bw, bx, num_blocks_K);
        } else {
            const block_q8_0* bw = static_cast<const block_q8_0*>(weight_blocks) + n * num_blocks_K;
            out_y[b * out_features_N + n] = vec_dot_q8_0_q8_1_dp4a(bw, bx, num_blocks_K);
        }
    }
#else
    #pragma omp parallel for collapse(2) schedule(static)
    for (int b = 0; b < batch_tokens; ++b) {
        for (int n = 0; n < out_features_N; ++n) {
            const block_q8_1* bx = x_q8_1 + b * num_blocks_K;
            if (is_q4_0_flag) {
                const block_q4_0* bw = static_cast<const block_q4_0*>(weight_blocks) + n * num_blocks_K;
                out_y[b * out_features_N + n] = vec_dot_q4_0_q8_1_dp4a(bw, bx, num_blocks_K);
            } else {
                const block_q8_0* bw = static_cast<const block_q8_0*>(weight_blocks) + n * num_blocks_K;
                out_y[b * out_features_N + n] = vec_dot_q8_0_q8_1_dp4a(bw, bx, num_blocks_K);
            }
        }
    }
#endif
}

__global__ void kernel_gguf_q4_K_forward_dp4a(
    const block_q4_K* __restrict__ weight_super_blocks,
    const block_q8_1* __restrict__ x_q8_1,
    float*            __restrict__ out_y,
    int batch_tokens,
    int out_features_N,
    int num_super_blocks_K
) {
    const int num_q8_blocks_K = num_super_blocks_K * 8;
#if defined(__HIP_DEVICE_COMPILE__)
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    if (n < out_features_N && b < batch_tokens) {
        const block_q8_1* bx = x_q8_1 + b * num_q8_blocks_K;
        const block_q4_K* bw = weight_super_blocks + n * num_super_blocks_K;
        out_y[b * out_features_N + n] = vec_dot_q4_K_q8_1_dp4a(bw, bx, num_super_blocks_K);
    }
#else
    #pragma omp parallel for collapse(2) schedule(static)
    for (int b = 0; b < batch_tokens; ++b) {
        for (int n = 0; n < out_features_N; ++n) {
            const block_q8_1* bx = x_q8_1 + b * num_q8_blocks_K;
            const block_q4_K* bw = weight_super_blocks + n * num_super_blocks_K;
            out_y[b * out_features_N + n] = vec_dot_q4_K_q8_1_dp4a(bw, bx, num_super_blocks_K);
        }
    }
#endif
}

__global__ void kernel_gguf_iq3_xxs_forward_fdot2(
    const block_iq3_xxs* __restrict__ weight_super_blocks,
    const float*         __restrict__ x_fp32,
    float*               __restrict__ out_y,
    int batch_tokens,
    int out_features_N,
    int num_super_blocks_K
) {
    const int K = num_super_blocks_K * 256;
#if defined(__HIP_DEVICE_COMPILE__)
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    if (n < out_features_N && b < batch_tokens) {
        const float* x_row = x_fp32 + b * K;
        const block_iq3_xxs* bw = weight_super_blocks + n * num_super_blocks_K;
        out_y[b * out_features_N + n] = vec_dot_iq3_xxs_fdot2(bw, x_row, num_super_blocks_K);
    }
#else
    #pragma omp parallel for collapse(2) schedule(static)
    for (int b = 0; b < batch_tokens; ++b) {
        for (int n = 0; n < out_features_N; ++n) {
            const float* x_row = x_fp32 + b * K;
            const block_iq3_xxs* bw = weight_super_blocks + n * num_super_blocks_K;
            out_y[b * out_features_N + n] = vec_dot_iq3_xxs_fdot2(bw, x_row, num_super_blocks_K);
        }
    }
#endif
}

__host__ __device__ void backward_gguf_dx_dp4a_tile(
    const void*  __restrict__ weight_blocks,
    const float* __restrict__ grad_dy,
    float*       __restrict__ grad_dx,
    int b,
    int kb,
    int out_features_N,
    int num_blocks_K,
    bool is_q4_0
) {
    const int K = num_blocks_K * 32;
    float acc_dx[32] = {0.0f};

    for (int n0 = 0; n0 < out_features_N; n0 += 4) {
        float dy_scaled[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int8_t w_tile[4][32];
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 32; ++c) w_tile[r][c] = 0;
        }

        float max_dy = 0.0f;
        for (int dn = 0; dn < 4 && (n0 + dn) < out_features_N; ++dn) {
            int n = n0 + dn;
            float dy_val = grad_dy[b * out_features_N + n];
            float d_w = 0.0f;

            if (is_q4_0) {
                const block_q4_0& blk = static_cast<const block_q4_0*>(weight_blocks)[n * num_blocks_K + kb];
                d_w = fp16_to_fp32(blk.d);
                for (int j = 0; j < 16; ++j) {
                    w_tile[dn][j]      = int8_t(blk.qs[j] & 0x0F) - 8;
                    w_tile[dn][j + 16] = int8_t(blk.qs[j] >> 4)  - 8;
                }
            } else {
                const block_q8_0& blk = static_cast<const block_q8_0*>(weight_blocks)[n * num_blocks_K + kb];
                d_w = fp16_to_fp32(blk.d);
                for (int j = 0; j < 32; ++j) {
                    w_tile[dn][j] = blk.qs[j];
                }
            }

            dy_scaled[dn] = dy_val * d_w;
            float av = fabsf(dy_scaled[dn]);
            if (av > max_dy) max_dy = av;
        }

        if (max_dy == 0.0f) continue;

        const float d_dy  = max_dy / 127.0f;
        const float id_dy = 127.0f / max_dy;
        int8_t q_dy[4];
        for (int dn = 0; dn < 4; ++dn) {
            int32_t q = static_cast<int32_t>(roundf(dy_scaled[dn] * id_dy));
            q_dy[dn] = static_cast<int8_t>((q < -127) ? -127 : ((q > 127) ? 127 : q));
        }
        const int32_t packed_dy = pack_int8x4(q_dy[0], q_dy[1], q_dy[2], q_dy[3]);

        #pragma unroll 8
        for (int j = 0; j < 32; ++j) {
            const int32_t packed_w_col = pack_int8x4(
                w_tile[0][j], w_tile[1][j], w_tile[2][j], w_tile[3][j]
            );
            int32_t dot4 = rocm_dp4a(packed_dy, packed_w_col, 0);
            acc_dx[j] += d_dy * static_cast<float>(dot4);
        }
    }

    for (int j = 0; j < 32; ++j) {
        grad_dx[b * K + kb * 32 + j] = acc_dx[j];
    }
}

// Transposed Backward Pass (`dX = dY * W_q4_K`) for Asymmetric Q4_K Super-Blocks via DP4A
// Handles both the 4-row `dp4a` term `(d * sc_b) * q4` and the scalar sub-block offset `-(dmin * m_b)`!
__host__ __device__ void backward_gguf_q4_K_dx_dp4a_tile(
    const block_q4_K* __restrict__ weight_super_blocks,
    const float*      __restrict__ grad_dy,
    float*            __restrict__ grad_dx,
    int b,
    int kb_sub, // 32-weight sub-block index in [0, num_super_blocks_K * 8)
    int out_features_N,
    int num_super_blocks_K
) {
    const int K        = num_super_blocks_K * 256;
    const int sb       = kb_sub >> 3;
    const int sub      = kb_sub & 7;
    const int pair     = sub >> 1;
    const bool is_high = (sub & 1) != 0;

    float acc_dx[32] = {0.0f};
    float subblock_min_offset = 0.0f;

    for (int n0 = 0; n0 < out_features_N; n0 += 4) {
        float dy_scaled[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int8_t w_tile[4][32];
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 32; ++c) w_tile[r][c] = 0;
        }

        float max_dy = 0.0f;
        for (int dn = 0; dn < 4 && (n0 + dn) < out_features_N; ++dn) {
            int n = n0 + dn;
            float dy_val = grad_dy[b * out_features_N + n];
            const block_q4_K& blk = weight_super_blocks[n * num_super_blocks_K + sb];

            uint8_t sc_sub, m_sub;
            decode_q4_K_scale_min(sub, blk.scales, sc_sub, m_sub);

            float d_eff    = fp16_to_fp32(blk.d)    * float(sc_sub);
            float dmin_eff = fp16_to_fp32(blk.dmin) * float(m_sub);
            subblock_min_offset += dy_val * dmin_eff;

            const uint8_t* qs_pair = blk.qs + pair * 32;
            for (int j = 0; j < 32; ++j) {
                uint8_t nib = is_high ? (qs_pair[j] >> 4) : (qs_pair[j] & 0x0F);
                w_tile[dn][j] = static_cast<int8_t>(nib); // [0..15] fits directly in signed int8!
            }

            dy_scaled[dn] = dy_val * d_eff;
            float av = fabsf(dy_scaled[dn]);
            if (av > max_dy) max_dy = av;
        }

        if (max_dy == 0.0f) continue;

        const float d_dy  = max_dy / 127.0f;
        const float id_dy = 127.0f / max_dy;
        int8_t q_dy[4];
        for (int dn = 0; dn < 4; ++dn) {
            int32_t q = static_cast<int32_t>(roundf(dy_scaled[dn] * id_dy));
            q_dy[dn] = static_cast<int8_t>((q < -127) ? -127 : ((q > 127) ? 127 : q));
        }
        const int32_t packed_dy = pack_int8x4(q_dy[0], q_dy[1], q_dy[2], q_dy[3]);

        #pragma unroll 8
        for (int j = 0; j < 32; ++j) {
            const int32_t packed_w_col = pack_int8x4(
                w_tile[0][j], w_tile[1][j], w_tile[2][j], w_tile[3][j]
            );
            int32_t dot4 = rocm_dp4a(packed_dy, packed_w_col, 0);
            acc_dx[j] += d_dy * static_cast<float>(dot4);
        }
    }

    for (int j = 0; j < 32; ++j) {
        grad_dx[b * K + kb_sub * 32 + j] = acc_dx[j] - subblock_min_offset;
    }
}

// Transposed Backward Pass (`dX = dY * W_iq3_xxs`) using `packed_half2` LUT -> `rocm_fdot2`
__host__ __device__ void backward_iq3_xxs_dx_fdot2_tile(
    const block_iq3_xxs* __restrict__ weight_super_blocks,
    const float*         __restrict__ grad_dy,
    float*               __restrict__ grad_dx,
    int b,
    int kb_sub,
    int out_features_N,
    int num_super_blocks_K
) {
    const int K   = num_super_blocks_K * 256;
    const int sb  = kb_sub >> 3;
    const int sub = kb_sub & 7;
    float acc_dx[32] = {0.0f};

    for (int n0 = 0; n0 < out_features_N; n0 += 2) {
        float dy0 = grad_dy[b * out_features_N + n0];
        float dy1 = (n0 + 1 < out_features_N) ? grad_dy[b * out_features_N + (n0 + 1)] : 0.0f;
        packed_half2 h2_dy = { fp32_to_fp16(dy0), fp32_to_fp16(dy1) };

        const block_iq3_xxs& blk0 = weight_super_blocks[n0 * num_super_blocks_K + sb];
        const block_iq3_xxs& blk1 = weight_super_blocks[std::min(n0 + 1, out_features_N - 1) * num_super_blocks_K + sb];

        uint32_t aux0 = reinterpret_cast<const uint32_t*>(blk0.scales_and_signs)[sub];
        uint32_t aux1 = reinterpret_cast<const uint32_t*>(blk1.scales_and_signs)[sub];
        float sc0 = fp16_to_fp32(blk0.d) * (0.5f + float(aux0 >> 28)) * 0.5f;
        float sc1 = (n0 + 1 < out_features_N)
                    ? (fp16_to_fp32(blk1.d) * (0.5f + float(aux1 >> 28)) * 0.5f)
                    : 0.0f;

        for (int g = 0; g < 8; ++g) {
            packed_half2 w0_lo, w0_hi, w1_lo, w1_hi;
            iq3_xxs_lookup_half2(blk0.qs[sub * 8 + g], iq3_xxs_extract_sign4_parity(aux0, g), sc0, w0_lo, w0_hi);
            iq3_xxs_lookup_half2(blk1.qs[sub * 8 + g], iq3_xxs_extract_sign4_parity(aux1, g), sc1, w1_lo, w1_hi);

            packed_half2 col0 = { w0_lo.x, w1_lo.x };
            packed_half2 col1 = { w0_lo.y, w1_lo.y };
            packed_half2 col2 = { w0_hi.x, w1_hi.x };
            packed_half2 col3 = { w0_hi.y, w1_hi.y };

            acc_dx[g * 4 + 0] = rocm_fdot2(h2_dy, col0, acc_dx[g * 4 + 0]);
            acc_dx[g * 4 + 1] = rocm_fdot2(h2_dy, col1, acc_dx[g * 4 + 1]);
            acc_dx[g * 4 + 2] = rocm_fdot2(h2_dy, col2, acc_dx[g * 4 + 2]);
            acc_dx[g * 4 + 3] = rocm_fdot2(h2_dy, col3, acc_dx[g * 4 + 3]);
        }
    }

    for (int j = 0; j < 32; ++j) {
        grad_dx[b * K + kb_sub * 32 + j] = acc_dx[j];
    }
}


__host__ __device__ void backward_gguf_dx_fdot2_tile(
    const void*  __restrict__ weight_blocks,
    const float* __restrict__ grad_dy,
    float*       __restrict__ grad_dx,
    int b,
    int kb,
    int out_features_N,
    int num_blocks_K,
    bool is_q4_0
) {
    const int K = num_blocks_K * 32;
    float acc_dx[32] = {0.0f};

    for (int n0 = 0; n0 < out_features_N; n0 += 2) {
        float dy_s0 = 0.0f, dy_s1 = 0.0f;
        int8_t w0[32] = {0}, w1[32] = {0};

        for (int dn = 0; dn < 2 && (n0 + dn) < out_features_N; ++dn) {
            int n = n0 + dn;
            float dy_val = grad_dy[b * out_features_N + n];
            int8_t* dst_w = (dn == 0) ? w0 : w1;
            float d_w = 0.0f;

            if (is_q4_0) {
                const block_q4_0& blk = static_cast<const block_q4_0*>(weight_blocks)[n * num_blocks_K + kb];
                d_w = fp16_to_fp32(blk.d);
                for (int j = 0; j < 16; ++j) {
                    dst_w[j]      = int8_t(blk.qs[j] & 0x0F) - 8;
                    dst_w[j + 16] = int8_t(blk.qs[j] >> 4)  - 8;
                }
            } else {
                const block_q8_0& blk = static_cast<const block_q8_0*>(weight_blocks)[n * num_blocks_K + kb];
                d_w = fp16_to_fp32(blk.d);
                for (int j = 0; j < 32; ++j) dst_w[j] = blk.qs[j];
            }
            if (dn == 0) dy_s0 = dy_val * d_w;
            else         dy_s1 = dy_val * d_w;
        }

        packed_half2 h2_dy = { fp32_to_fp16(dy_s0), fp32_to_fp16(dy_s1) };

        #pragma unroll 8
        for (int j = 0; j < 32; ++j) {
            packed_half2 h2_w = {
                fp32_to_fp16(static_cast<float>(w0[j])),
                fp32_to_fp16(static_cast<float>(w1[j]))
            };
            acc_dx[j] = rocm_fdot2(h2_dy, h2_w, acc_dx[j]);
        }
    }

    for (int j = 0; j < 32; ++j) {
        grad_dx[b * K + kb * 32 + j] = acc_dx[j];
    }
}

__global__ void kernel_gguf_backward_dx(
    const void*  __restrict__ weight_blocks,
    const float* __restrict__ grad_dy,
    float*       __restrict__ grad_dx,
    int batch_tokens,
    int out_features_N,
    int num_blocks_K,
    bool is_q4_0,
    bool use_fdot2_backend
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int kb = blockIdx.x * blockDim.x + threadIdx.x;
    int b  = blockIdx.y * blockDim.y + threadIdx.y;
    if (kb < num_blocks_K && b < batch_tokens) {
        if (use_fdot2_backend) {
            backward_gguf_dx_fdot2_tile(weight_blocks, grad_dy, grad_dx, b, kb, out_features_N, num_blocks_K, is_q4_0);
        } else {
            backward_gguf_dx_dp4a_tile(weight_blocks, grad_dy, grad_dx, b, kb, out_features_N, num_blocks_K, is_q4_0);
        }
    }
#else
    #pragma omp parallel for collapse(2) schedule(static)
    for (int b = 0; b < batch_tokens; ++b) {
        for (int kb = 0; kb < num_blocks_K; ++kb) {
            if (use_fdot2_backend) {
                backward_gguf_dx_fdot2_tile(weight_blocks, grad_dy, grad_dx, b, kb, out_features_N, num_blocks_K, is_q4_0);
            } else {
                backward_gguf_dx_dp4a_tile(weight_blocks, grad_dy, grad_dx, b, kb, out_features_N, num_blocks_K, is_q4_0);
            }
        }
    }
#endif
}

__global__ void kernel_gguf_q4_K_backward_dx_dp4a(
    const block_q4_K* __restrict__ weight_super_blocks,
    const float*      __restrict__ grad_dy,
    float*            __restrict__ grad_dx,
    int batch_tokens,
    int out_features_N,
    int num_super_blocks_K
) {
    const int num_sub_blocks_K = num_super_blocks_K * 8;
#if defined(__HIP_DEVICE_COMPILE__)
    int kb_sub = blockIdx.x * blockDim.x + threadIdx.x;
    int b      = blockIdx.y * blockDim.y + threadIdx.y;
    if (kb_sub < num_sub_blocks_K && b < batch_tokens) {
        backward_gguf_q4_K_dx_dp4a_tile(weight_super_blocks, grad_dy, grad_dx, b, kb_sub, out_features_N, num_super_blocks_K);
    }
#else
    #pragma omp parallel for collapse(2) schedule(static)
    for (int b = 0; b < batch_tokens; ++b) {
        for (int kb_sub = 0; kb_sub < num_sub_blocks_K; ++kb_sub) {
            backward_gguf_q4_K_dx_dp4a_tile(weight_super_blocks, grad_dy, grad_dx, b, kb_sub, out_features_N, num_super_blocks_K);
        }
    }
#endif
}

__global__ void kernel_gguf_iq3_xxs_backward_dx_fdot2(
    const block_iq3_xxs* __restrict__ weight_super_blocks,
    const float*         __restrict__ grad_dy,
    float*               __restrict__ grad_dx,
    int batch_tokens,
    int out_features_N,
    int num_super_blocks_K
) {
    const int num_sub_blocks_K = num_super_blocks_K * 8;
#if defined(__HIP_DEVICE_COMPILE__)
    int kb_sub = blockIdx.x * blockDim.x + threadIdx.x;
    int b      = blockIdx.y * blockDim.y + threadIdx.y;
    if (kb_sub < num_sub_blocks_K && b < batch_tokens) {
        backward_iq3_xxs_dx_fdot2_tile(weight_super_blocks, grad_dy, grad_dx, b, kb_sub, out_features_N, num_super_blocks_K);
    }
#else
    #pragma omp parallel for collapse(2) schedule(static)
    for (int b = 0; b < batch_tokens; ++b) {
        for (int kb_sub = 0; kb_sub < num_sub_blocks_K; ++kb_sub) {
            backward_iq3_xxs_dx_fdot2_tile(weight_super_blocks, grad_dy, grad_dx, b, kb_sub, out_features_N, num_super_blocks_K);
        }
    }
#endif
}
