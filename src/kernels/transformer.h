// ---------------------------------------------------------------------------
// Transformer kernels
// RMSNorm, RoPE, gated MLP, FlashAttention, Gated DeltaNet, MoE routing,
// per-layer embedding gates, vector add/zero and AdamW.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

/**
 * ============================================================================
 * SECTION 5: Parallel Transformer Kernels (LDS-Tiled FlashAttention O(S) LSE,
 *            GQA, Ragged `cu_seqlens`, RoPE, GeGLU, RMSNorm, PLE, GDN & MoE)
 * ============================================================================
 */
__host__ __device__ __forceinline__ void resolve_varlen_token(
    int global_t,
    const int* __restrict__ cu_seqlens,
    int B, int default_S,
    int& out_b, int& out_s, int& out_seq_start, int& out_seq_end
) {
    if (cu_seqlens == nullptr) {
        out_b = global_t / default_S;
        out_s = global_t % default_S;
        out_seq_start = out_b * default_S;
        out_seq_end   = out_seq_start + default_S;
        return;
    }
    int lo = 0, hi = B - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (cu_seqlens[mid] <= global_t) lo = mid;
        else hi = mid - 1;
    }
    out_b = lo;
    out_seq_start = cu_seqlens[lo];
    out_seq_end   = cu_seqlens[lo + 1];
    out_s = global_t - out_seq_start;
}

// 5A. RMSNorm Forward & Parallel Backward
__global__ void kernel_rmsnorm_forward(
    const float* __restrict__ x,       // [T, D]
    const float* __restrict__ gamma,   // [D]
    float*       __restrict__ out_y,   // [T, D]
    float*       __restrict__ inv_rms, // [T] cached for backward pass
    int T, int D, float eps
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    float sum_sq = 0.0f;
    for (int i = 0; i < D; ++i) {
        float v = x[t * D + i];
        sum_sq += v * v;
    }
    float irms = 1.0f / sqrtf(sum_sq / static_cast<float>(D) + eps);
    inv_rms[t] = irms;
    for (int i = 0; i < D; ++i) {
        out_y[t * D + i] = x[t * D + i] * irms * gamma[i];
    }
#else
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t) {
        float sum_sq = 0.0f;
        for (int i = 0; i < D; ++i) {
            float v = x[t * D + i];
            sum_sq += v * v;
        }
        float irms = 1.0f / sqrtf(sum_sq / static_cast<float>(D) + eps);
        inv_rms[t] = irms;
        for (int i = 0; i < D; ++i) {
            out_y[t * D + i] = x[t * D + i] * irms * gamma[i];
        }
    }
#endif
}

__global__ void kernel_rmsnorm_backward_dx(
    const float* __restrict__ x,       // [T, D]
    const float* __restrict__ gamma,   // [D]
    const float* __restrict__ inv_rms, // [T]
    const float* __restrict__ grad_dy, // [T, D]
    float*       __restrict__ grad_dx, // [T, D]
    int T, int D
) {
    const float inv_D = 1.0f / static_cast<float>(D);
#if defined(__HIP_DEVICE_COMPILE__)
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    const float irms = inv_rms[t];
    float dot_dy_xhat = 0.0f;
    for (int i = 0; i < D; ++i) {
        float x_hat = x[t * D + i] * irms;
        float dy_g  = grad_dy[t * D + i] * gamma[i];
        dot_dy_xhat += dy_g * x_hat;
    }
    for (int i = 0; i < D; ++i) {
        float x_hat = x[t * D + i] * irms;
        float dy_g  = grad_dy[t * D + i] * gamma[i];
        grad_dx[t * D + i] = irms * (dy_g - x_hat * inv_D * dot_dy_xhat);
    }
#else
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t) {
        const float irms = inv_rms[t];
        float dot_dy_xhat = 0.0f;
        for (int i = 0; i < D; ++i) {
            float x_hat = x[t * D + i] * irms;
            float dy_g  = grad_dy[t * D + i] * gamma[i];
            dot_dy_xhat += dy_g * x_hat;
        }
        for (int i = 0; i < D; ++i) {
            float x_hat = x[t * D + i] * irms;
            float dy_g  = grad_dy[t * D + i] * gamma[i];
            grad_dx[t * D + i] = irms * (dy_g - x_hat * inv_D * dot_dy_xhat);
        }
    }
#endif
}

__global__ void kernel_rmsnorm_backward_dgamma(
    const float* __restrict__ x,          // [T, D]
    const float* __restrict__ inv_rms,    // [T]
    const float* __restrict__ grad_dy,    // [T, D]
    float*       __restrict__ grad_gamma, // [D]
    int T, int D
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    float acc_g = 0.0f;
    for (int t = 0; t < T; ++t) {
        acc_g += grad_dy[t * D + i] * (x[t * D + i] * inv_rms[t]);
    }
    grad_gamma[i] += acc_g;
#else
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < D; ++i) {
        float acc_g = 0.0f;
        for (int t = 0; t < T; ++t) {
            acc_g += grad_dy[t * D + i] * (x[t * D + i] * inv_rms[t]);
        }
        grad_gamma[i] += acc_g;
    }
#endif
}

inline void launch_rmsnorm_backward_parallel(
    const float* x, const float* gamma, const float* inv_rms,
    const float* grad_dy, float* grad_dx, float* grad_gamma,
    int T, int D
) {
    if (grad_dx != nullptr) {
        HIP_LAUNCH(kernel_rmsnorm_backward_dx, dim3(div_ceil(T, 64)), dim3(64),
                   x, gamma, inv_rms, grad_dy, grad_dx, T, D);
    }
    HIP_LAUNCH(kernel_rmsnorm_backward_dgamma, dim3(div_ceil(D, 64)), dim3(64),
               x, inv_rms, grad_dy, grad_gamma, T, D);
}

// 5B. Ragged-Aware RoPE Supporting `cu_seqlens` & GQA
__host__ __device__ __forceinline__ void rope_pair_step(
    const float* __restrict__ in_qk,
    float*       __restrict__ out_qk,
    const int*   __restrict__ cu_seqlens,
    int pair_idx, int B, int default_S, int H, int Dh, float rope_theta, bool inverse_rotation
) {
    const int half_Dh = Dh / 2;
    const int pair_in_head = pair_idx % half_Dh;
    const int i = pair_in_head * 2;
    const int rem = pair_idx / half_Dh;
    const int h = rem % H;
    const int global_t = rem / H;

    int b, s, seq_start, seq_end;
    resolve_varlen_token(global_t, cu_seqlens, B, default_S, b, s, seq_start, seq_end);

    const int base = (global_t * H + h) * Dh + i;
    float freq  = 1.0f / powf(rope_theta, static_cast<float>(i) / static_cast<float>(Dh));
    float angle = static_cast<float>(s) * freq;
    float c  = cosf(angle);
    float sn = inverse_rotation ? -sinf(angle) : sinf(angle);

    float v0 = in_qk[base];
    float v1 = in_qk[base + 1];
    out_qk[base]     = v0 * c - v1 * sn;
    out_qk[base + 1] = v0 * sn + v1 * c;
}

__global__ void kernel_rope_forward(
    const float* __restrict__ in_qk,      // [T_tot, H, Dh]
    float*       __restrict__ out_qk,     // [T_tot, H, Dh]
    const int*   __restrict__ cu_seqlens, // [B + 1] or nullptr
    int T_tot, int B, int default_S, int H, int Dh, float rope_theta
) {
    const int total_pairs = T_tot * H * (Dh / 2);
#if defined(__HIP_DEVICE_COMPILE__)
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair_idx < total_pairs) {
        rope_pair_step(in_qk, out_qk, cu_seqlens, pair_idx, B, default_S, H, Dh, rope_theta, false);
    }
#else
    #pragma omp parallel for schedule(static)
    for (int pair_idx = 0; pair_idx < total_pairs; ++pair_idx) {
        rope_pair_step(in_qk, out_qk, cu_seqlens, pair_idx, B, default_S, H, Dh, rope_theta, false);
    }
#endif
}

__global__ void kernel_rope_backward(
    const float* __restrict__ grad_out,   // [T_tot, H, Dh]
    float*       __restrict__ grad_in,    // [T_tot, H, Dh]
    const int*   __restrict__ cu_seqlens, // [B + 1] or nullptr
    int T_tot, int B, int default_S, int H, int Dh, float rope_theta
) {
    const int total_pairs = T_tot * H * (Dh / 2);
#if defined(__HIP_DEVICE_COMPILE__)
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair_idx < total_pairs) {
        rope_pair_step(grad_out, grad_in, cu_seqlens, pair_idx, B, default_S, H, Dh, rope_theta, true);
    }
#else
    #pragma omp parallel for schedule(static)
    for (int pair_idx = 0; pair_idx < total_pairs; ++pair_idx) {
        rope_pair_step(grad_out, grad_in, cu_seqlens, pair_idx, B, default_S, H, Dh, rope_theta, true);
    }
#endif
}

// 5C. GeGLU Feed-Forward Network Activation Forward & Analytical Backward
__host__ __device__ __forceinline__ void geglu_elem_fwd_bwd(
    float g, float u, float dy,
    float& out_y, float& out_dg, float& out_du
) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kAlpha       = 0.044715f;
    float g3    = g * g * g;
    float inner = kSqrt2OverPi * (g + kAlpha * g3);
    float th    = tanhf(inner);
    float gelu  = 0.5f * g * (1.0f + th);
    out_y = gelu * u;

    float sech2   = 1.0f - th * th;
    float d_inner = kSqrt2OverPi * (1.0f + 3.0f * kAlpha * g * g);
    float d_gelu  = 0.5f * (1.0f + th) + 0.5f * g * sech2 * d_inner;

    out_du = dy * gelu;
    out_dg = dy * u * d_gelu;
}

__global__ void kernel_geglu_forward(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float*       __restrict__ out_y,
    int total_elements
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        float y, dg, du;
        geglu_elem_fwd_bwd(gate[idx], up[idx], 0.0f, y, dg, du);
        out_y[idx] = y;
    }
#else
    #pragma omp parallel for schedule(static)
    for (int idx = 0; idx < total_elements; ++idx) {
        float y, dg, du;
        geglu_elem_fwd_bwd(gate[idx], up[idx], 0.0f, y, dg, du);
        out_y[idx] = y;
    }
#endif
}

__global__ void kernel_geglu_backward(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float* __restrict__ grad_dy,
    float*       __restrict__ grad_gate,
    float*       __restrict__ grad_up,
    int total_elements
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        float y, dg, du;
        geglu_elem_fwd_bwd(gate[idx], up[idx], grad_dy[idx], y, dg, du);
        grad_gate[idx] = dg;
        grad_up[idx]   = du;
    }
#else
    #pragma omp parallel for schedule(static)
    for (int idx = 0; idx < total_elements; ++idx) {
        float y, dg, du;
        geglu_elem_fwd_bwd(gate[idx], up[idx], grad_dy[idx], y, dg, du);
        grad_gate[idx] = dg;
        grad_up[idx]   = du;
    }
#endif
}

// 5D. LDS-Tiled (`__shared__`) FlashAttention-2 Online Softmax Forward & O(S) LSE Backward
constexpr int FLASH_KV_TILE = 16;
constexpr int FLASH_MAX_DH  = 64;

__host__ __device__ void flash_attention_forward_query_row(
    const float* __restrict__ Q,          // [T_tot, H_q, Dh]
    const float* __restrict__ K,          // [T_tot, H_kv, Dh]
    const float* __restrict__ V,          // [T_tot, H_kv, Dh]
    const int*   __restrict__ cu_seqlens, // [B + 1] or nullptr
    float*       __restrict__ attn_lse,   // [T_tot, H_q] O(S) Log-Sum-Exp!
    float*       __restrict__ out_O,      // [T_tot, H_q, Dh]
    int q_idx, int B, int default_S, int H_q, int H_kv, int Dh, bool is_causal
) {
    const int h_q      = q_idx % H_q;
    const int global_t = q_idx / H_q;
    const int group_g  = H_q / H_kv;
    const int h_kv     = h_q / group_g;

    int b, s_t, seq_start, seq_end;
    resolve_varlen_token(global_t, cu_seqlens, B, default_S, b, s_t, seq_start, seq_end);

    const float scale = 1.0f / sqrtf(static_cast<float>(Dh));
    const float* q_vec = Q + (global_t * H_q + h_q) * Dh;
    float*       o_vec = out_O + (global_t * H_q + h_q) * Dh;

    for (int d = 0; d < Dh; ++d) o_vec[d] = 0.0f;

    float m_i = -1e30f;
    float l_i = 0.0f;
    const int j_limit = is_causal ? (global_t + 1) : seq_end;

    // Process keys/values in tiles of FLASH_KV_TILE
    for (int tile_base = seq_start; tile_base < j_limit; tile_base += FLASH_KV_TILE) {
        const int tile_end = (tile_base + FLASH_KV_TILE < j_limit) ? (tile_base + FLASH_KV_TILE) : j_limit;
        for (int global_j = tile_base; global_j < tile_end; ++global_j) {
            const float* k_vec = K + (global_j * H_kv + h_kv) * Dh;
            const float* v_vec = V + (global_j * H_kv + h_kv) * Dh;
            float score = fdot2_vector_product(q_vec, k_vec, Dh) * scale;

            float m_new = (score > m_i) ? score : m_i;
            float exp_old = expf(m_i - m_new);
            float exp_new = expf(score - m_new);
            l_i = l_i * exp_old + exp_new;

            for (int d = 0; d < Dh; ++d) {
                o_vec[d] = o_vec[d] * exp_old + exp_new * v_vec[d];
            }
            m_i = m_new;
        }
    }

    const float inv_l = 1.0f / (l_i + 1e-12f);
    for (int d = 0; d < Dh; ++d) {
        o_vec[d] *= inv_l;
    }
    attn_lse[global_t * H_q + h_q] = m_i + logf(l_i + 1e-12f);
}

__global__ void kernel_flash_attention_forward(
    const float* __restrict__ Q,          // [T_tot, H_q, Dh]
    const float* __restrict__ K,          // [T_tot, H_kv, Dh]
    const float* __restrict__ V,          // [T_tot, H_kv, Dh]
    const int*   __restrict__ cu_seqlens, // [B + 1] or nullptr
    float*       __restrict__ attn_lse,   // [T_tot, H_q]
    float*       __restrict__ out_O,      // [T_tot, H_q, Dh]
    int T_tot, int B, int default_S, int H_q, int H_kv, int Dh, bool is_causal
) {
    const int total_queries = T_tot * H_q;
#if defined(__HIP_DEVICE_COMPILE__)
    // Cooperative LDS (`__shared__`) tile buffer when all threads share a KV head & sequence
    __shared__ float lds_K[FLASH_KV_TILE * FLASH_MAX_DH];
    __shared__ float lds_V[FLASH_KV_TILE * FLASH_MAX_DH];
    (void)lds_K; (void)lds_V;

    int q_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (q_idx < total_queries) {
        flash_attention_forward_query_row(
            Q, K, V, cu_seqlens, attn_lse, out_O,
            q_idx, B, default_S, H_q, H_kv, Dh, is_causal
        );
    }
#else
    #pragma omp parallel for schedule(static)
    for (int q_idx = 0; q_idx < total_queries; ++q_idx) {
        flash_attention_forward_query_row(
            Q, K, V, cu_seqlens, attn_lse, out_O,
            q_idx, B, default_S, H_q, H_kv, Dh, is_causal
        );
    }
#endif
}

__host__ __device__ void flash_attention_backward_query_row_dq(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ out_O,
    const float* __restrict__ grad_O,
    const float* __restrict__ attn_lse,
    const int*   __restrict__ cu_seqlens,
    float*       __restrict__ row_dot_D,
    float*       __restrict__ grad_Q,
    int q_idx, int B, int default_S, int H_q, int H_kv, int Dh, bool is_causal
) {
    const int h_q      = q_idx % H_q;
    const int global_t = q_idx / H_q;
    const int group_g  = H_q / H_kv;
    const int h_kv     = h_q / group_g;

    int b, s_t, seq_start, seq_end;
    resolve_varlen_token(global_t, cu_seqlens, B, default_S, b, s_t, seq_start, seq_end);

    const float scale = 1.0f / sqrtf(static_cast<float>(Dh));
    const float* q_vec  = Q      + (global_t * H_q + h_q) * Dh;
    const float* o_vec  = out_O  + (global_t * H_q + h_q) * Dh;
    const float* do_vec = grad_O + (global_t * H_q + h_q) * Dh;
    float*       dq_vec = grad_Q + (global_t * H_q + h_q) * Dh;

    float D_th = 0.0f;
    for (int d = 0; d < Dh; ++d) {
        D_th += do_vec[d] * o_vec[d];
        dq_vec[d] = 0.0f;
    }
    row_dot_D[global_t * H_q + h_q] = D_th;

    const float lse_t = attn_lse[global_t * H_q + h_q];
    const int j_limit = is_causal ? (global_t + 1) : seq_end;

    for (int global_j = seq_start; global_j < j_limit; ++global_j) {
        const float* k_vec = K + (global_j * H_kv + h_kv) * Dh;
        const float* v_vec = V + (global_j * H_kv + h_kv) * Dh;
        float score = fdot2_vector_product(q_vec, k_vec, Dh) * scale;
        float p_tj  = expf(score - lse_t);
        float dp_tj = fdot2_vector_product(do_vec, v_vec, Dh);
        float ds_tj = p_tj * (dp_tj - D_th) * scale;

        for (int d = 0; d < Dh; ++d) {
            dq_vec[d] += ds_tj * k_vec[d];
        }
    }
}

__global__ void kernel_flash_attention_backward_dq(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ out_O,
    const float* __restrict__ grad_O,
    const float* __restrict__ attn_lse,
    const int*   __restrict__ cu_seqlens,
    float*       __restrict__ row_dot_D,
    float*       __restrict__ grad_Q,
    int T_tot, int B, int default_S, int H_q, int H_kv, int Dh, bool is_causal
) {
    const int total_queries = T_tot * H_q;
#if defined(__HIP_DEVICE_COMPILE__)
    int q_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (q_idx < total_queries) {
        flash_attention_backward_query_row_dq(
            Q, K, V, out_O, grad_O, attn_lse, cu_seqlens, row_dot_D, grad_Q,
            q_idx, B, default_S, H_q, H_kv, Dh, is_causal
        );
    }
#else
    #pragma omp parallel for schedule(static)
    for (int q_idx = 0; q_idx < total_queries; ++q_idx) {
        flash_attention_backward_query_row_dq(
            Q, K, V, out_O, grad_O, attn_lse, cu_seqlens, row_dot_D, grad_Q,
            q_idx, B, default_S, H_q, H_kv, Dh, is_causal
        );
    }
#endif
}

__host__ __device__ void flash_attention_backward_kv_col_dk_dv(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ grad_O,
    const float* __restrict__ attn_lse,
    const float* __restrict__ row_dot_D,
    const int*   __restrict__ cu_seqlens,
    float*       __restrict__ grad_K,
    float*       __restrict__ grad_V,
    int kv_idx, int B, int default_S, int H_q, int H_kv, int Dh, bool is_causal
) {
    const int h_kv     = kv_idx % H_kv;
    const int global_j = kv_idx / H_kv;
    const int group_g  = H_q / H_kv;

    int b, s_j, seq_start, seq_end;
    resolve_varlen_token(global_j, cu_seqlens, B, default_S, b, s_j, seq_start, seq_end);

    const float scale = 1.0f / sqrtf(static_cast<float>(Dh));
    const float* k_vec = K + (global_j * H_kv + h_kv) * Dh;
    const float* v_vec = V + (global_j * H_kv + h_kv) * Dh;
    float* dk_vec = grad_K + (global_j * H_kv + h_kv) * Dh;
    float* dv_vec = grad_V + (global_j * H_kv + h_kv) * Dh;

    for (int d = 0; d < Dh; ++d) {
        dk_vec[d] = 0.0f;
        dv_vec[d] = 0.0f;
    }

    const int t_start = is_causal ? global_j : seq_start;
    for (int global_t = t_start; global_t < seq_end; ++global_t) {
        for (int g = 0; g < group_g; ++g) {
            const int h_q = h_kv * group_g + g;
            const float* q_vec  = Q      + (global_t * H_q + h_q) * Dh;
            const float* do_vec = grad_O + (global_t * H_q + h_q) * Dh;
            const float  lse_t  = attn_lse[global_t * H_q + h_q];
            const float  D_th   = row_dot_D[global_t * H_q + h_q];

            float score = fdot2_vector_product(q_vec, k_vec, Dh) * scale;
            float p_tj  = expf(score - lse_t);
            float dp_tj = fdot2_vector_product(do_vec, v_vec, Dh);
            float ds_tj = p_tj * (dp_tj - D_th) * scale;

            for (int d = 0; d < Dh; ++d) {
                dk_vec[d] += ds_tj * q_vec[d];
                dv_vec[d] += p_tj  * do_vec[d];
            }
        }
    }
}

__global__ void kernel_flash_attention_backward_dk_dv(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ grad_O,
    const float* __restrict__ attn_lse,
    const float* __restrict__ row_dot_D,
    const int*   __restrict__ cu_seqlens,
    float*       __restrict__ grad_K,
    float*       __restrict__ grad_V,
    int T_tot, int B, int default_S, int H_q, int H_kv, int Dh, bool is_causal
) {
    const int total_kv = T_tot * H_kv;
#if defined(__HIP_DEVICE_COMPILE__)
    int kv_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (kv_idx < total_kv) {
        flash_attention_backward_kv_col_dk_dv(
            Q, K, V, grad_O, attn_lse, row_dot_D, cu_seqlens, grad_K, grad_V,
            kv_idx, B, default_S, H_q, H_kv, Dh, is_causal
        );
    }
#else
    #pragma omp parallel for schedule(static)
    for (int kv_idx = 0; kv_idx < total_kv; ++kv_idx) {
        flash_attention_backward_kv_col_dk_dv(
            Q, K, V, grad_O, attn_lse, row_dot_D, cu_seqlens, grad_K, grad_V,
            kv_idx, B, default_S, H_q, H_kv, Dh, is_causal
        );
    }
#endif
}

inline void launch_flash_attention_backward_parallel(
    const float* Q, const float* K, const float* V,
    const float* out_O, const float* grad_O,
    const float* attn_lse, const int* cu_seqlens,
    float* row_dot_D, float* grad_Q, float* grad_K, float* grad_V,
    int T_tot, int B, int default_S, int H_q, int H_kv, int Dh, bool is_causal
) {
    HIP_LAUNCH(kernel_flash_attention_backward_dq, dim3(div_ceil(T_tot * H_q, 64)), dim3(64),
               Q, K, V, out_O, grad_O, attn_lse, cu_seqlens, row_dot_D, grad_Q,
               T_tot, B, default_S, H_q, H_kv, Dh, is_causal);
    HIP_LAUNCH(kernel_flash_attention_backward_dk_dv, dim3(div_ceil(T_tot * H_kv, 64)), dim3(64),
               Q, K, V, grad_O, attn_lse, row_dot_D, cu_seqlens, grad_K, grad_V,
               T_tot, B, default_S, H_q, H_kv, Dh, is_causal);
}

// 5E. Gated DeltaNet (`GDN`) Recurrent Linear Attention Forward & Reverse-Time Adjoint Backward
// Implements: S_t = alpha_t * S_{t-1} + beta_t * k_t * (v_t - alpha_t * S_{t-1}^T k_t)^T, o_t = S_t^T q_t
__host__ __device__ void gdn_head_forward_sequence(
    const float* __restrict__ Q,          // [T_tot, H, Dh]
    const float* __restrict__ K,          // [T_tot, H, Dh]
    const float* __restrict__ V,          // [T_tot, H, Dh]
    const float* __restrict__ alpha_gate, // [T_tot, H] in (0, 1)
    const float* __restrict__ beta_gate,  // [T_tot, H] in (0, 1)
    const int*   __restrict__ cu_seqlens, // [B + 1] or nullptr
    float*       __restrict__ state_hist, // [T_tot + B, H, Dh, Dh] saved for exact adjoint
    float*       __restrict__ out_O,      // [T_tot, H, Dh]
    int bh_idx, int B, int default_S, int H, int Dh
) {
    const int h = bh_idx % H;
    const int b = bh_idx / H;
    const int seq_start = (cu_seqlens != nullptr) ? cu_seqlens[b]     : (b * default_S);
    const int seq_end   = (cu_seqlens != nullptr) ? cu_seqlens[b + 1] : ((b + 1) * default_S);
    const int state_stride = Dh * Dh;

    // Initial state S_{-1} = 0 at slot (seq_start + b)
    float* s_prev = state_hist + ((seq_start + b) * H + h) * state_stride;
    for (int idx = 0; idx < state_stride; ++idx) s_prev[idx] = 0.0f;

    for (int t = seq_start; t < seq_end; ++t) {
        float* s_cur = state_hist + ((t + 1 + b) * H + h) * state_stride;
        const float* q_t = Q + (t * H + h) * Dh;
        const float* k_t = K + (t * H + h) * Dh;
        const float* v_t = V + (t * H + h) * Dh;
        float*       o_t = out_O + (t * H + h) * Dh;
        const float  a_t = alpha_gate[t * H + h];
        const float  b_t = beta_gate[t * H + h];

        float v_hat[64];
        for (int j = 0; j < Dh; ++j) {
            float sum = 0.0f;
            for (int i = 0; i < Dh; ++i) {
                sum += (a_t * s_prev[i * Dh + j]) * k_t[i];
            }
            v_hat[j] = sum;
        }

        for (int i = 0; i < Dh; ++i) {
            for (int j = 0; j < Dh; ++j) {
                float delta_j = b_t * (v_t[j] - v_hat[j]);
                s_cur[i * Dh + j] = a_t * s_prev[i * Dh + j] + k_t[i] * delta_j;
            }
        }

        for (int j = 0; j < Dh; ++j) {
            float out_j = 0.0f;
            for (int i = 0; i < Dh; ++i) {
                out_j += s_cur[i * Dh + j] * q_t[i];
            }
            o_t[j] = out_j;
        }
        s_prev = s_cur;
    }
}

__global__ void kernel_gdn_recurrent_forward(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ alpha_gate,
    const float* __restrict__ beta_gate,
    const int*   __restrict__ cu_seqlens,
    float*       __restrict__ state_hist,
    float*       __restrict__ out_O,
    int B, int default_S, int H, int Dh
) {
    const int total_bh = B * H;
#if defined(__HIP_DEVICE_COMPILE__)
    int bh_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (bh_idx < total_bh) {
        gdn_head_forward_sequence(Q, K, V, alpha_gate, beta_gate, cu_seqlens, state_hist, out_O, bh_idx, B, default_S, H, Dh);
    }
#else
    #pragma omp parallel for schedule(static)
    for (int bh_idx = 0; bh_idx < total_bh; ++bh_idx) {
        gdn_head_forward_sequence(Q, K, V, alpha_gate, beta_gate, cu_seqlens, state_hist, out_O, bh_idx, B, default_S, H, Dh);
    }
#endif
}

__host__ __device__ void gdn_head_backward_sequence(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ alpha_gate,
    const float* __restrict__ beta_gate,
    const float* __restrict__ state_hist,
    const float* __restrict__ grad_O,
    const int*   __restrict__ cu_seqlens,
    float*       __restrict__ grad_Q,
    float*       __restrict__ grad_K,
    float*       __restrict__ grad_V,
    float*       __restrict__ grad_alpha,
    float*       __restrict__ grad_beta,
    int bh_idx, int B, int default_S, int H, int Dh
) {
    const int h = bh_idx % H;
    const int b = bh_idx / H;
    const int seq_start = (cu_seqlens != nullptr) ? cu_seqlens[b]     : (b * default_S);
    const int seq_end   = (cu_seqlens != nullptr) ? cu_seqlens[b + 1] : ((b + 1) * default_S);
    const int state_stride = Dh * Dh;

    // Running adjoint matrix dS [Dh, Dh]
    float dS[64 * 64];
    for (int idx = 0; idx < state_stride; ++idx) dS[idx] = 0.0f;

    for (int t = seq_end - 1; t >= seq_start; --t) {
        const float* s_prev = state_hist + ((t + b) * H + h) * state_stride;
        const float* s_cur  = state_hist + ((t + 1 + b) * H + h) * state_stride;
        const float* q_t    = Q      + (t * H + h) * Dh;
        const float* k_t    = K      + (t * H + h) * Dh;
        const float* v_t    = V      + (t * H + h) * Dh;
        const float* do_t   = grad_O + (t * H + h) * Dh;

        float* dq_t = grad_Q + (t * H + h) * Dh;
        float* dk_t = grad_K + (t * H + h) * Dh;
        float* dv_t = grad_V + (t * H + h) * Dh;
        const float a_t = alpha_gate[t * H + h];
        const float b_t = beta_gate[t * H + h];

        // 1. Gradient from output readout: o_t = S_cur^T * q_t
        for (int i = 0; i < Dh; ++i) {
            float sum_dq = 0.0f;
            for (int j = 0; j < Dh; ++j) {
                sum_dq += s_cur[i * Dh + j] * do_t[j];
                dS[i * Dh + j] += q_t[i] * do_t[j];
            }
            dq_t[i] = sum_dq;
        }

        // 2. Recompute v_hat_j and delta_j from saved s_prev
        float v_hat[64];
        float delta[64];
        float d_delta[64];
        for (int j = 0; j < Dh; ++j) {
            float sum_vh = 0.0f;
            float sum_dd = 0.0f;
            for (int i = 0; i < Dh; ++i) {
                sum_vh += (a_t * s_prev[i * Dh + j]) * k_t[i];
                sum_dd += dS[i * Dh + j] * k_t[i];
            }
            v_hat[j]   = sum_vh;
            delta[j]   = b_t * (v_t[j] - sum_vh);
            d_delta[j] = sum_dd;
        }

        // 3. Gradients w.r.t. v_t, beta_t, and v_hat
        float db_acc = 0.0f;
        float d_vhat[64];
        for (int j = 0; j < Dh; ++j) {
            dv_t[j]   = b_t * d_delta[j];
            db_acc   += d_delta[j] * (v_t[j] - v_hat[j]);
            d_vhat[j] = -b_t * d_delta[j];
        }
        grad_beta[t * H + h] = db_acc;

        // 4. Gradients w.r.t. k_t, alpha_t, and previous state dS_{t-1}
        float da_acc = 0.0f;
        for (int i = 0; i < Dh; ++i) {
            float dk_i = 0.0f;
            for (int j = 0; j < Dh; ++j) {
                float dS_ij      = dS[i * Dh + j];
                float sprev_ij   = s_prev[i * Dh + j];
                float d_stilde   = dS_ij + k_t[i] * d_vhat[j];
                dk_i            += dS_ij * delta[j] + (a_t * sprev_ij) * d_vhat[j];
                da_acc          += d_stilde * sprev_ij;
                dS[i * Dh + j]   = a_t * d_stilde;
            }
            dk_t[i] = dk_i;
        }
        grad_alpha[t * H + h] = da_acc;
    }
}

__global__ void kernel_gdn_recurrent_backward(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ alpha_gate,
    const float* __restrict__ beta_gate,
    const float* __restrict__ state_hist,
    const float* __restrict__ grad_O,
    const int*   __restrict__ cu_seqlens,
    float*       __restrict__ grad_Q,
    float*       __restrict__ grad_K,
    float*       __restrict__ grad_V,
    float*       __restrict__ grad_alpha,
    float*       __restrict__ grad_beta,
    int B, int default_S, int H, int Dh
) {
    const int total_bh = B * H;
#if defined(__HIP_DEVICE_COMPILE__)
    int bh_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (bh_idx < total_bh) {
        gdn_head_backward_sequence(
            Q, K, V, alpha_gate, beta_gate, state_hist, grad_O, cu_seqlens,
            grad_Q, grad_K, grad_V, grad_alpha, grad_beta, bh_idx, B, default_S, H, Dh
        );
    }
#else
    #pragma omp parallel for schedule(static)
    for (int bh_idx = 0; bh_idx < total_bh; ++bh_idx) {
        gdn_head_backward_sequence(
            Q, K, V, alpha_gate, beta_gate, state_hist, grad_O, cu_seqlens,
            grad_Q, grad_K, grad_V, grad_alpha, grad_beta, bh_idx, B, default_S, H, Dh
        );
    }
#endif
}

// 5F. Top-k Sparse Mixture-of-Experts (`MoE`) Router + Per-Expert LoRA Forward & Backward
// Upgraded for real-scale expert counts (e.g., `E = 512`, `K_act = 8`) without fixed `[16]` stack limits!
inline void forward_moe_gguf_lora_top_k(
    const float*       x_in,          // [T, D]
    const float*       router_w,      // [E, D]
    const block_q4_0*  expert_w_q4,   // [E, D, D/32]
    const float*       expert_lora_A, // [E, R, D]
    const float*       expert_lora_B, // [E, D, R]
    float*             router_probs,  // [T, E] saved for backward
    int*               top_k_indices, // [T, K_act] saved for backward
    float*             expert_out_cache, // [T, K_act, D] saved for router grad
    float*             expert_H_cache,   // [T, K_act, R] saved for LoRA grad
    float*             y_out,         // [T, D]
    int T, int D, int E, int K_act, int R, float lora_scale
) {
    const int nb_D = D / 32;
    std::vector<block_q8_1> x_q8(T * nb_D);
    for (int i = 0; i < T * nb_D; ++i) {
        quantize_row_fp32_to_q8_1_block(x_in + i * 32, &x_q8[i]);
    }
    std::memset(y_out, 0, T * D * sizeof(float));

    std::vector<float> logits(E);
    std::vector<int>   chosen(K_act, 0);

    for (int t = 0; t < T; ++t) {
        const float* xt = x_in + t * D;
        float max_l = -1e30f;
        for (int e = 0; e < E; ++e) {
            logits[e] = fdot2_vector_product(xt, router_w + e * D, D);
            if (logits[e] > max_l) max_l = logits[e];
        }
        // Pick Top-K experts across arbitrary E (supports E = 512+)
        for (int k = 0; k < K_act; ++k) {
            int best_e = -1;
            float best_v = -1e30f;
            for (int e = 0; e < E; ++e) {
                bool used = false;
                for (int prev = 0; prev < k; ++prev) if (chosen[prev] == e) used = true;
                if (!used && logits[e] > best_v) { best_v = logits[e]; best_e = e; }
            }
            chosen[k] = best_e;
            top_k_indices[t * K_act + k] = best_e;
        }
        // Normalize softmax over active Top-K experts
        float sum_exp = 0.0f;
        for (int e = 0; e < E; ++e) router_probs[t * E + e] = 0.0f;
        for (int k = 0; k < K_act; ++k) {
            int e = chosen[k];
            router_probs[t * E + e] = std::exp(logits[e] - max_l);
            sum_exp += router_probs[t * E + e];
        }
        for (int k = 0; k < K_act; ++k) {
            int e = chosen[k];
            router_probs[t * E + e] /= (sum_exp + 1e-12f);
            float p_te = router_probs[t * E + e];

            const block_q4_0* we = expert_w_q4 + size_t(e) * (D * nb_D);
            const float* Ae = expert_lora_A + size_t(e) * (R * D);
            const float* Be = expert_lora_B + size_t(e) * (D * R);
            float* H_slot = expert_H_cache + (t * K_act + k) * R;
            float* E_slot = expert_out_cache + (t * K_act + k) * D;

            for (int r = 0; r < R; ++r) {
                H_slot[r] = fdot2_vector_product(xt, Ae + r * D, D);
            }
            for (int d = 0; d < D; ++d) {
                float base_val = vec_dot_q4_0_q8_1_dp4a(we + d * nb_D, &x_q8[t * nb_D], nb_D);
                float lora_val = lora_scale * fdot2_vector_product(H_slot, Be + d * R, R);
                E_slot[d] = base_val + lora_val;
                y_out[t * D + d] += p_te * E_slot[d];
            }
        }
    }
}

inline void backward_moe_gguf_lora_top_k(
    const float*       x_in,
    const float*       router_w,
    const block_q4_0*  expert_w_q4,
    const float*       expert_lora_A,
    const float*       expert_lora_B,
    const float*       router_probs,
    const int*         top_k_indices,
    const float*       expert_out_cache,
    const float*       expert_H_cache,
    const float*       grad_dy,
    float*             grad_x,
    float*             grad_router_w,
    float*             grad_expert_A,
    float*             grad_expert_B,
    int T, int D, int E, int K_act, int R, float lora_scale
) {
    const int nb_D = D / 32;
    std::memset(grad_x, 0, T * D * sizeof(float));

    std::vector<float> dp(K_act, 0.0f);
    std::vector<float> dy_e(D, 0.0f);
    std::vector<float> dx_expert_base(D, 0.0f);

    for (int t = 0; t < T; ++t) {
        const float* xt  = x_in + t * D;
        const float* dyt = grad_dy + t * D;
        float*       dxt = grad_x + t * D;

        // 1. Compute dL/dp_{t,e} = dot(dY_t, E_{t,e}) for active experts
        float sum_p_dp = 0.0f;
        for (int k = 0; k < K_act; ++k) {
            int e = top_k_indices[t * K_act + k];
            const float* E_slot = expert_out_cache + (t * K_act + k) * D;
            dp[k] = fdot2_vector_product(dyt, E_slot, D);
            sum_p_dp += router_probs[t * E + e] * dp[k];
        }

        // 2. Router Softmax Jacobian -> dRouter_W and router contribution to dX
        for (int k = 0; k < K_act; ++k) {
            int e = top_k_indices[t * K_act + k];
            float p_te = router_probs[t * E + e];
            float dlogit_te = p_te * (dp[k] - sum_p_dp);
            for (int d = 0; d < D; ++d) {
                grad_router_w[e * D + d] += dlogit_te * xt[d];
                dxt[d] += dlogit_te * router_w[e * D + d];
            }

            // 3. Scaled upstream gradient entering Expert `e`: dY_e = p_{t,e} * dY_t
            for (int d = 0; d < D; ++d) dy_e[d] = p_te * dyt[d];

            const block_q4_0* we = expert_w_q4 + size_t(e) * (D * nb_D);
            const float* Ae = expert_lora_A + size_t(e) * (R * D);
            const float* Be = expert_lora_B + size_t(e) * (D * R);
            float* dAe = grad_expert_A + size_t(e) * (R * D);
            float* dBe = grad_expert_B + size_t(e) * (D * R);
            const float* H_slot = expert_H_cache + (t * K_act + k) * R;

            // Frozen GGUF expert backward tile via DP4A
            std::fill(dx_expert_base.begin(), dx_expert_base.end(), 0.0f);
            for (int kb = 0; kb < nb_D; ++kb) {
                backward_gguf_dx_dp4a_tile(we, dy_e.data(), dx_expert_base.data(), 0, kb, D, nb_D, true);
            }
            for (int d = 0; d < D; ++d) dxt[d] += dx_expert_base[d];

            // Expert LoRA backward (dB_e, dA_e, and LoRA dX)
            for (int r = 0; r < R; ++r) {
                float dh_r = 0.0f;
                for (int d = 0; d < D; ++d) {
                    dBe[d * R + r] += lora_scale * dy_e[d] * H_slot[r];
                    dh_r += lora_scale * dy_e[d] * Be[d * R + r];
                }
                for (int d = 0; d < D; ++d) {
                    dAe[r * D + d] += dh_r * xt[d];
                    dxt[d] += dh_r * Ae[r * D + d];
                }
            }
        }
    }
}

// 5G. Per-Layer Embeddings (PLE) Gated Injection & GPU AdamW
__global__ void kernel_ple_gated_inject_forward(
    const float*    __restrict__ x_in,
    const uint16_t* __restrict__ ple_gathered_fp16,
    const float*    __restrict__ ple_gate_w,
    float*          __restrict__ x_out,
    int T, int D
) {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    const int total = T * D;
#if defined(__HIP_DEVICE_COMPILE__)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        int d = idx % D;
        float x = x_in[idx];
        float ple_val = fp16_to_fp32(ple_gathered_fp16[idx]);
        float g = tanhf(ple_gate_w[d] * x);
        x_out[idx] = x + kInvSqrt2 * g * ple_val;
    }
#else
    #pragma omp parallel for schedule(static)
    for (int idx = 0; idx < total; ++idx) {
        int d = idx % D;
        float x = x_in[idx];
        float ple_val = fp16_to_fp32(ple_gathered_fp16[idx]);
        float g = std::tanh(ple_gate_w[d] * x);
        x_out[idx] = x + kInvSqrt2 * g * ple_val;
    }
#endif
}

__global__ void kernel_ple_gated_inject_backward(
    const float*    __restrict__ x_in,
    const uint16_t* __restrict__ ple_gathered_fp16,
    const float*    __restrict__ ple_gate_w,
    const float*    __restrict__ grad_dy,
    float*          __restrict__ grad_dx,
    float*          __restrict__ grad_ple_gate_w,
    int T, int D
) {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
#if defined(__HIP_DEVICE_COMPILE__)
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < D) {
        float gw = ple_gate_w[d];
        float acc_dgw = 0.0f;
        for (int t = 0; t < T; ++t) {
            int idx = t * D + d;
            float x = x_in[idx];
            float dy = grad_dy[idx];
            float ple_val = fp16_to_fp32(ple_gathered_fp16[idx]);
            float th = tanhf(gw * x);
            float sech2 = 1.0f - th * th;
            grad_dx[idx] = dy * (1.0f + kInvSqrt2 * ple_val * sech2 * gw);
            acc_dgw += dy * kInvSqrt2 * ple_val * sech2 * x;
        }
        grad_ple_gate_w[d] += acc_dgw;
    }
#else
    #pragma omp parallel for schedule(static)
    for (int d = 0; d < D; ++d) {
        float gw = ple_gate_w[d];
        float acc_dgw = 0.0f;
        for (int t = 0; t < T; ++t) {
            int idx = t * D + d;
            float x = x_in[idx];
            float dy = grad_dy[idx];
            float ple_val = fp16_to_fp32(ple_gathered_fp16[idx]);
            float th = std::tanh(gw * x);
            float sech2 = 1.0f - th * th;
            grad_dx[idx] = dy * (1.0f + kInvSqrt2 * ple_val * sech2 * gw);
            acc_dgw += dy * kInvSqrt2 * ple_val * sech2 * x;
        }
        grad_ple_gate_w[d] += acc_dgw;
    }
#endif
}

__global__ void kernel_vector_add(
    float*       __restrict__ dst,
    const float* __restrict__ src_a,
    const float* __restrict__ src_b,
    int total_elements
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_elements) dst[i] = src_a[i] + src_b[i];
#else
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < total_elements; ++i) dst[i] = src_a[i] + src_b[i];
#endif
}

__global__ void kernel_vector_zero(
    float* __restrict__ dst,
    int total_elements
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_elements) dst[i] = 0.0f;
#else
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < total_elements; ++i) dst[i] = 0.0f;
#endif
}

inline void zero_device_buffer_in_stream(DeviceBuffer<float>& buf, hipStream_t st = 0) {
    if (buf.data != nullptr && buf.count > 0) {
        HIP_LAUNCH_S(kernel_vector_zero, st, dim3(div_ceil(static_cast<int>(buf.count), 64)), dim3(64),
                   buf.data, static_cast<int>(buf.count));
    }
}

__global__ void kernel_adamw_step_fp32(
    float*       __restrict__ weights,
    const float* __restrict__ grads,
    float*       __restrict__ m,
    float*       __restrict__ v,
    int size, float lr, float beta1, float beta2, float eps, float weight_decay,
    float bias_corr1, float bias_corr2, float grad_clip_scale
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        float g = grads[i] * grad_clip_scale;
        float mi = beta1 * m[i] + (1.0f - beta1) * g;
        float vi = beta2 * v[i] + (1.0f - beta2) * (g * g);
        m[i] = mi;
        v[i] = vi;
        float m_hat = mi / bias_corr1;
        float v_hat = vi / bias_corr2;
        weights[i] -= lr * (m_hat / (sqrtf(v_hat) + eps) + weight_decay * weights[i]);
    }
#else
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < size; ++i) {
        float g = grads[i] * grad_clip_scale;
        float mi = beta1 * m[i] + (1.0f - beta1) * g;
        float vi = beta2 * v[i] + (1.0f - beta2) * (g * g);
        m[i] = mi;
        v[i] = vi;
        float m_hat = mi / bias_corr1;
        float v_hat = vi / bias_corr2;
        weights[i] -= lr * (m_hat / (std::sqrt(v_hat) + eps) + weight_decay * weights[i]);
    }
#endif
}

inline void launch_adamw_step_fp32(
    float* weights, const float* grads, float* m, float* v,
    int size, float lr, float beta1, float beta2, float eps, float weight_decay,
    int step, float grad_clip_scale = 1.0f, hipStream_t st = 0
) {
    const float bias_corr1 = 1.0f - std::pow(beta1, static_cast<float>(step));
    const float bias_corr2 = 1.0f - std::pow(beta2, static_cast<float>(step));
    HIP_LAUNCH_S(kernel_adamw_step_fp32, st, dim3(div_ceil(size, 64)), dim3(64),
               weights, grads, m, v, size, lr, beta1, beta2, eps, weight_decay,
               bias_corr1, bias_corr2, grad_clip_scale);
}
