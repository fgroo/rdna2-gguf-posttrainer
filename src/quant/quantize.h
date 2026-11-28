// ---------------------------------------------------------------------------
// Host quantizers
// FP32-to-GGUF quantization for every format, plus the IQ1_S GPU kernels.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

#include <string>
#include <fstream>
#include <random>
#include <filesystem>
#include <sstream>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#define RGGUF_HAS_POSIX_MMAP 1
#else
#define RGGUF_HAS_POSIX_MMAP 0
#endif

/**
 * ============================================================================
 * SECTION 6: Host Quantizers (`Q8_0`, `Q4_0`, `Q4_K`, `IQ3_XXS`, `IQ1_S`),
 *            Model Description Parser (A1), Per-Tensor Frozen Dtype Knob (A4)
 *            & O(1) Working Tape
 * ============================================================================
 */
// A4: Native INT8 GGUF `Q8_0` Host Weight Quantizer (32 weights per 34-byte block)
void quantize_fp32_to_gguf_q8_0(const float* src, block_q8_0* dst, int N, int K) {
    const int num_blocks_k = K / 32;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int n = 0; n < N; ++n) {
        for (int kb = 0; kb < num_blocks_k; ++kb) {
            const float* block_ptr = src + n * K + kb * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(block_ptr[j]));
            float d = amax / 127.0f;
            dst[n * num_blocks_k + kb].d = fp32_to_fp16(d);
            float d_rt = fp16_to_fp32(dst[n * num_blocks_k + kb].d);
            float id = (d_rt != 0.0f) ? (1.0f / d_rt) : 0.0f;
            for (int j = 0; j < 32; ++j) {
                int q = std::clamp(int(std::round(block_ptr[j] * id)), -127, 127);
                dst[n * num_blocks_k + kb].qs[j] = static_cast<int8_t>(q);
            }
        }
    }
}

void quantize_fp32_to_gguf_q4_0(const float* src, block_q4_0* dst, int N, int K) {
    const int num_blocks_k = K / 32;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int n = 0; n < N; ++n) {
        for (int kb = 0; kb < num_blocks_k; ++kb) {
            const float* block_ptr = src + n * K + kb * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(block_ptr[j]));
            float d = amax / 7.0f;
            float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            dst[n * num_blocks_k + kb].d = fp32_to_fp16(d);
            for (int j = 0; j < 16; ++j) {
                int q0 = std::clamp(int(std::round(block_ptr[j] * id)) + 8, 0, 15);
                int q1 = std::clamp(int(std::round(block_ptr[j + 16] * id)) + 8, 0, 15);
                dst[n * num_blocks_k + kb].qs[j] = uint8_t(q0 | (q1 << 4));
            }
        }
    }
}

// Asymmetric 256-weight Super-Block Quantizer for GGUF `Q4_K` (`Q4_K_M`)
// Encodes 6-bit sub-block scales `sc[8]` and 6-bit sub-block mins `m[8]`
void quantize_fp32_to_gguf_q4_K(const float* src, block_q4_K* dst, int N, int K) {
    const int num_sb = K / 256;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int n = 0; n < N; ++n) {
        for (int sb = 0; sb < num_sb; ++sb) {
            const float* sb_ptr = src + n * K + sb * 256;
            block_q4_K& blk = dst[n * num_sb + sb];

            float sub_scale_f[8], sub_min_f[8];
            float max_scale = 0.0f, max_min = 0.0f;
            for (int sub = 0; sub < 8; ++sub) {
                const float* sp = sb_ptr + sub * 32;
                float vmin = sp[0], vmax = sp[0];
                for (int j = 1; j < 32; ++j) {
                    vmin = std::min(vmin, sp[j]);
                    vmax = std::max(vmax, sp[j]);
                }
                float m_pos = std::max(0.0f, -vmin);
                float sc_pos = (vmax + m_pos) / 15.0f;
                sub_min_f[sub]   = m_pos;
                sub_scale_f[sub] = sc_pos;
                max_scale = std::max(max_scale, sc_pos);
                max_min   = std::max(max_min,   m_pos);
            }

            float d_super    = (max_scale > 0.0f) ? (max_scale / 63.0f) : 0.0f;
            float dmin_super = (max_min   > 0.0f) ? (max_min   / 63.0f) : 0.0f;
            blk.d    = fp32_to_fp16(d_super);
            blk.dmin = fp32_to_fp16(dmin_super);
            float d_sup_rt    = fp16_to_fp32(blk.d);
            float dmin_sup_rt = fp16_to_fp32(blk.dmin);

            uint8_t sc_u6[8], m_u6[8];
            for (int sub = 0; sub < 8; ++sub) {
                sc_u6[sub] = (d_sup_rt > 0.0f)
                    ? uint8_t(std::clamp(int(std::round(sub_scale_f[sub] / d_sup_rt)), 0, 63)) : 0;
                m_u6[sub]  = (dmin_sup_rt > 0.0f)
                    ? uint8_t(std::clamp(int(std::round(sub_min_f[sub] / dmin_sup_rt)), 0, 63)) : 0;
            }
            encode_q4_K_scales_mins(sc_u6, m_u6, blk.scales);

            for (int pair = 0; pair < 4; ++pair) {
                const float* sp_lo = sb_ptr + (2 * pair) * 32;
                const float* sp_hi = sb_ptr + (2 * pair + 1) * 32;
                float d_lo   = d_sup_rt    * float(sc_u6[2 * pair]);
                float m_lo   = dmin_sup_rt * float(m_u6[2 * pair]);
                float d_hi   = d_sup_rt    * float(sc_u6[2 * pair + 1]);
                float m_hi   = dmin_sup_rt * float(m_u6[2 * pair + 1]);
                float id_lo  = (d_lo > 0.0f) ? (1.0f / d_lo) : 0.0f;
                float id_hi  = (d_hi > 0.0f) ? (1.0f / d_hi) : 0.0f;

                for (int j = 0; j < 32; ++j) {
                    int q_lo = std::clamp(int(std::round((sp_lo[j] + m_lo) * id_lo)), 0, 15);
                    int q_hi = std::clamp(int(std::round((sp_hi[j] + m_hi) * id_hi)), 0, 15);
                    blk.qs[pair * 32 + j] = uint8_t(q_lo | (q_hi << 4));
                }
            }
        }
    }
}

// Non-Linear 256-weight Super-Block Quantizer for GGUF `IQ3_XXS`
// Fixes the `sign4 & 0x07` bug where bit 3 of group `g` overlapped bit 0 of `g+1`:
// We pack all 24 overlapping sign bits (`g = 0..7`) + bit 24 (`g = 7, lane = 3`)
// coherently so `uint8_t((aux32 >> (g * 3)) & 0x0F)` in Part 1 never drops bit 24
// and selects the optimal codebook magnitude under shared boundary sign bits.
void quantize_fp32_to_gguf_iq3_xxs(const float* src, block_iq3_xxs* dst, int N, int K) {
    constexpr float kLevels[4] = { 0.5f, 2.5f, 5.5f, 10.5f };
    const int num_sb = K / 256;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int n = 0; n < N; ++n) {
        for (int sb = 0; sb < num_sb; ++sb) {
            const float* sb_ptr = src + n * K + sb * 256;
            block_iq3_xxs& blk = dst[n * num_sb + sb];

            float max_abs = 0.0f;
            for (int i = 0; i < 256; ++i) max_abs = std::max(max_abs, std::fabs(sb_ptr[i]));
            float d_super = (max_abs > 0.0f) ? (max_abs / (10.5f * 7.75f)) : 1e-6f;
            blk.d = fp32_to_fp16(d_super);
            float d_rt = fp16_to_fp32(blk.d);

            uint32_t* sc_signs_u32 = reinterpret_cast<uint32_t*>(blk.scales_and_signs);
            for (int sub = 0; sub < 8; ++sub) {
                const float* sub_p = sb_ptr + sub * 32;
                float sub_max = 0.0f;
                for (int i = 0; i < 32; ++i) sub_max = std::max(sub_max, std::fabs(sub_p[i]));
                int ls = std::clamp(int(std::round((sub_max / (10.5f * d_rt)) * 2.0f - 0.5f)), 0, 15);
                float sub_scale = d_rt * (0.5f + float(ls)) * 0.5f;

                uint32_t aux32 = (uint32_t(ls) << 28);
                // Pack 4 octets of 8 weights each (7 explicit sign bits + even parity on 8th)
                for (int oct = 0; oct < 4; ++oct) {
                    const float* oct_p = sub_p + oct * 8;
                    uint8_t s8 = 0;
                    uint8_t parity = 0;
                    int min_m = 0;
                    float min_abs = std::fabs(oct_p[0]);

                    for (int m = 0; m < 8; ++m) {
                        float v = oct_p[m];
                        float av = std::fabs(v);
                        if (av < min_abs) { min_abs = av; min_m = m; }
                        if (v < 0.0f) {
                            s8 |= uint8_t(1u << m);
                            parity ^= 1u;
                        }
                    }
                    // Enforce even sign parity across the 8 weights in the octet
                    if (parity != 0) {
                        s8 ^= uint8_t(1u << min_m);
                    }
                    aux32 |= (uint32_t(s8 & 0x7Fu) << (oct * 7));

                    // Encode the two 4-weight codebook indices for this octet
                    for (int half = 0; half < 2; ++half) {
                        int g = oct * 2 + half;
                        uint8_t grid_idx = 0;
                        for (int lane = 0; lane < 4; ++lane) {
                            float av = std::fabs(oct_p[half * 4 + lane]) / (sub_scale + 1e-12f);
                            int best_c = 0;
                            float best_err = std::fabs(av - kLevels[0]);
                            for (int c = 1; c < 4; ++c) {
                                float err = std::fabs(av - kLevels[c]);
                                if (err < best_err) { best_err = err; best_c = c; }
                            }
                            grid_idx |= uint8_t(best_c << (lane * 2));
                        }
                        blk.qs[sub * 8 + g] = grid_idx;
                    }
                }
                sc_signs_u32[sub] = aux32;
            }
        }
    }
}

// 1.56-bit Ternary Super-Block Quantizer & Kernels for GGUF `IQ1_S`
void quantize_fp32_to_gguf_iq1_s(const float* src, block_iq1_s* dst, int N, int K) {
    const int num_sb = K / 256;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int n = 0; n < N; ++n) {
        for (int sb = 0; sb < num_sb; ++sb) {
            const float* sb_ptr = src + n * K + sb * 256;
            block_iq1_s& blk = dst[n * num_sb + sb];

            float max_sub_mean = 0.0f;
            float sub_means[8] = {0.0f};
            for (int sub = 0; sub < 8; ++sub) {
                float s = 0.0f;
                for (int i = 0; i < 32; ++i) s += std::fabs(sb_ptr[sub * 32 + i]);
                sub_means[sub] = s / 32.0f;
                max_sub_mean = std::max(max_sub_mean, sub_means[sub]);
            }

            float d_super = (max_sub_mean > 0.0f) ? (max_sub_mean / 16.0f) : 1e-6f;
            blk.d = fp32_to_fp16(d_super);
            float d_rt = fp16_to_fp32(blk.d);

            for (int sub = 0; sub < 8; ++sub) {
                int ls = (d_rt > 0.0f)
                         ? std::clamp(int(std::round(sub_means[sub] / d_rt)) - 1, 0, 15)
                         : 0;
                blk.qh[sub] = static_cast<uint16_t>(ls & 0x0F);

                const float* sp = sb_ptr + sub * 32;
                for (int b_idx = 0; b_idx < 4; ++b_idx) {
                    uint8_t code = 0;
                    for (int bit = 0; bit < 8; ++bit) {
                        if (sp[b_idx * 8 + bit] >= 0.0f) {
                            code |= uint8_t(1u << bit);
                        }
                    }
                    blk.qs[sub * 4 + b_idx] = code;
                }
            }
        }
    }
}

__global__ void kernel_gguf_iq1_s_forward_dp4a(
    const block_iq1_s* __restrict__ weight_super_blocks,
    const block_q8_1*  __restrict__ x_q8_1,
    float*             __restrict__ out_y,
    int batch_tokens,
    int out_features_N,
    int num_super_blocks_K
) {
    const int num_q8_blocks_K = num_super_blocks_K * 8;
#if defined(__HIP_DEVICE_COMPILE__)
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    if (n < out_features_N && b < batch_tokens) {
        const block_q8_1*  bx = x_q8_1 + b * num_q8_blocks_K;
        const block_iq1_s* bw = weight_super_blocks + n * num_super_blocks_K;
        out_y[b * out_features_N + n] = vec_dot_iq1_s_q8_1_dp4a(bw, bx, num_super_blocks_K);
    }
#else
    #pragma omp parallel for collapse(2) schedule(static)
    for (int b = 0; b < batch_tokens; ++b) {
        for (int n = 0; n < out_features_N; ++n) {
            const block_q8_1*  bx = x_q8_1 + b * num_q8_blocks_K;
            const block_iq1_s* bw = weight_super_blocks + n * num_super_blocks_K;
            out_y[b * out_features_N + n] = vec_dot_iq1_s_q8_1_dp4a(bw, bx, num_super_blocks_K);
        }
    }
#endif
}

__host__ __device__ void backward_iq1_s_dx_dp4a_tile(
    const block_iq1_s* __restrict__ weight_super_blocks,
    const float*       __restrict__ grad_dy,
    float*             __restrict__ grad_dx,
    int b,
    int kb_sub,
    int out_features_N,
    int num_super_blocks_K
) {
    const int K   = num_super_blocks_K * 256;
    const int sb  = kb_sub >> 3;
    const int sub = kb_sub & 7;
    float acc_dx[32] = {0.0f};

    for (int n0 = 0; n0 < out_features_N; n0 += 4) {
        float dy_scaled[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int8_t w_tile[4][32];
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 32; ++c) w_tile[r][c] = 0;

        float max_dy = 0.0f;
        for (int dn = 0; dn < 4 && (n0 + dn) < out_features_N; ++dn) {
            int n = n0 + dn;
            float dy_val = grad_dy[b * out_features_N + n];
            const block_iq1_s& blk = weight_super_blocks[n * num_super_blocks_K + sb];
            float sub_scale = fp16_to_fp32(blk.d) * float((blk.qh[sub] & 0x0F) + 1);

            for (int b_idx = 0; b_idx < 4; ++b_idx) {
                uint8_t code = blk.qs[sub * 4 + b_idx];
                for (int bit = 0; bit < 8; ++bit) {
                    w_tile[dn][b_idx * 8 + bit] = ((code >> bit) & 1u) ? int8_t(1) : int8_t(-1);
                }
            }
            dy_scaled[dn] = dy_val * sub_scale;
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

        for (int j = 0; j < 32; ++j) {
            const int32_t packed_w_col = pack_int8x4(
                w_tile[0][j], w_tile[1][j], w_tile[2][j], w_tile[3][j]
            );
            acc_dx[j] += d_dy * static_cast<float>(rocm_dp4a(packed_dy, packed_w_col, 0));
        }
    }

    for (int j = 0; j < 32; ++j) {
        grad_dx[b * K + kb_sub * 32 + j] = acc_dx[j];
    }
}

__global__ void kernel_gguf_iq1_s_backward_dx_dp4a(
    const block_iq1_s* __restrict__ weight_super_blocks,
    const float*       __restrict__ grad_dy,
    float*             __restrict__ grad_dx,
    int batch_tokens,
    int out_features_N,
    int num_super_blocks_K
) {
    const int num_sub_blocks_K = num_super_blocks_K * 8;
#if defined(__HIP_DEVICE_COMPILE__)
    int kb_sub = blockIdx.x * blockDim.x + threadIdx.x;
    int b      = blockIdx.y * blockDim.y + threadIdx.y;
    if (kb_sub < num_sub_blocks_K && b < batch_tokens) {
        backward_iq1_s_dx_dp4a_tile(weight_super_blocks, grad_dy, grad_dx, b, kb_sub, out_features_N, num_super_blocks_K);
    }
#else
    #pragma omp parallel for collapse(2) schedule(static)
    for (int b = 0; b < batch_tokens; ++b) {
        for (int kb_sub = 0; kb_sub < num_sub_blocks_K; ++kb_sub) {
            backward_iq1_s_dx_dp4a_tile(weight_super_blocks, grad_dy, grad_dx, b, kb_sub, out_features_N, num_super_blocks_K);
        }
    }
#endif
}
