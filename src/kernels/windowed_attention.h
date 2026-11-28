// ---------------------------------------------------------------------------
// Sliding-window attention kernels
// Forward and backward attention bounded by the local window.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

// Windowed FlashAttention helpers (enforces ATTN_LOCAL sliding window vs ATTN_GLOBAL full attention)
__host__ __device__ __forceinline__ void compute_attn_window_bounds(
    int global_t, int seq_start, int seq_end, int window_size, bool is_causal,
    int& out_j_start, int& out_j_end
) {
    if (window_size <= 0) {
        out_j_start = seq_start;
        out_j_end   = is_causal ? (global_t + 1) : seq_end;
    } else if (is_causal) {
        out_j_start = (global_t - window_size + 1 > seq_start) ? (global_t - window_size + 1) : seq_start;
        out_j_end   = global_t + 1;
    } else {
        int half_w  = window_size >> 1;
        out_j_start = (global_t - half_w > seq_start) ? (global_t - half_w) : seq_start;
        out_j_end   = (global_t + half_w + 1 < seq_end) ? (global_t + half_w + 1) : seq_end;
    }
}

__global__ void kernel_flash_attention_windowed_forward(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const int*   __restrict__ cu_seqlens,
    float*       __restrict__ attn_lse,
    float*       __restrict__ out_O,
    int T_tot, int B, int default_S, int H_q, int H_kv, int Dh, bool is_causal, int window_size
) {
    const int total_queries = T_tot * H_q;
#if defined(__HIP_DEVICE_COMPILE__)
    int q_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (q_idx < total_queries) {
        const int h_q      = q_idx % H_q;
        const int global_t = q_idx / H_q;
        const int h_kv     = h_q / (H_q / H_kv);
        int b, s_t, seq_start, seq_end;
        resolve_varlen_token(global_t, cu_seqlens, B, default_S, b, s_t, seq_start, seq_end);
        int j_start, j_end;
        compute_attn_window_bounds(global_t, seq_start, seq_end, window_size, is_causal, j_start, j_end);

        const float scale  = 1.0f / sqrtf(static_cast<float>(Dh));
        const float* q_vec = Q + (global_t * H_q + h_q) * Dh;
        float*       o_vec = out_O + (global_t * H_q + h_q) * Dh;
        for (int d = 0; d < Dh; ++d) o_vec[d] = 0.0f;

        float m_i = -1e30f, l_i = 0.0f;
        for (int global_j = j_start; global_j < j_end; ++global_j) {
            const float* k_vec = K + (global_j * H_kv + h_kv) * Dh;
            const float* v_vec = V + (global_j * H_kv + h_kv) * Dh;
            float score   = fdot2_vector_product(q_vec, k_vec, Dh) * scale;
            float m_new   = (score > m_i) ? score : m_i;
            float exp_old = expf(m_i - m_new);
            float exp_new = expf(score - m_new);
            l_i = l_i * exp_old + exp_new;
            for (int d = 0; d < Dh; ++d) o_vec[d] = o_vec[d] * exp_old + exp_new * v_vec[d];
            m_i = m_new;
        }
        float inv_l = 1.0f / (l_i + 1e-12f);
        for (int d = 0; d < Dh; ++d) o_vec[d] *= inv_l;
        attn_lse[global_t * H_q + h_q] = m_i + logf(l_i + 1e-12f);
    }
#else
    #pragma omp parallel for schedule(static)
    for (int q_idx = 0; q_idx < total_queries; ++q_idx) {
        const int h_q      = q_idx % H_q;
        const int global_t = q_idx / H_q;
        const int h_kv     = h_q / (H_q / H_kv);
        int b, s_t, seq_start, seq_end;
        resolve_varlen_token(global_t, cu_seqlens, B, default_S, b, s_t, seq_start, seq_end);
        int j_start, j_end;
        compute_attn_window_bounds(global_t, seq_start, seq_end, window_size, is_causal, j_start, j_end);

        const float scale  = 1.0f / std::sqrt(static_cast<float>(Dh));
        const float* q_vec = Q + (global_t * H_q + h_q) * Dh;
        float*       o_vec = out_O + (global_t * H_q + h_q) * Dh;
        for (int d = 0; d < Dh; ++d) o_vec[d] = 0.0f;

        float m_i = -1e30f, l_i = 0.0f;
        for (int global_j = j_start; global_j < j_end; ++global_j) {
            const float* k_vec = K + (global_j * H_kv + h_kv) * Dh;
            const float* v_vec = V + (global_j * H_kv + h_kv) * Dh;
            float score   = fdot2_vector_product(q_vec, k_vec, Dh) * scale;
            float m_new   = (score > m_i) ? score : m_i;
            float exp_old = std::exp(m_i - m_new);
            float exp_new = std::exp(score - m_new);
            l_i = l_i * exp_old + exp_new;
            for (int d = 0; d < Dh; ++d) o_vec[d] = o_vec[d] * exp_old + exp_new * v_vec[d];
            m_i = m_new;
        }
        float inv_l = 1.0f / (l_i + 1e-12f);
        for (int d = 0; d < Dh; ++d) o_vec[d] *= inv_l;
        attn_lse[global_t * H_q + h_q] = m_i + std::log(l_i + 1e-12f);
    }
#endif
}

__global__ void kernel_flash_attention_windowed_backward_dq(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ out_O,
    const float* __restrict__ grad_O,
    const float* __restrict__ attn_lse,
    const int*   __restrict__ cu_seqlens,
    float*       __restrict__ row_dot_D,
    float*       __restrict__ grad_Q,
    int T_tot, int B, int default_S, int H_q, int H_kv, int Dh, bool is_causal, int window_size
) {
    const int total_queries = T_tot * H_q;
#if defined(__HIP_DEVICE_COMPILE__)
    int q_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (q_idx < total_queries) {
#else
    #pragma omp parallel for schedule(static)
    for (int q_idx = 0; q_idx < total_queries; ++q_idx) {
#endif
        const int h_q      = q_idx % H_q;
        const int global_t = q_idx / H_q;
        const int h_kv     = h_q / (H_q / H_kv);
        int b, s_t, seq_start, seq_end;
        resolve_varlen_token(global_t, cu_seqlens, B, default_S, b, s_t, seq_start, seq_end);
        int j_start, j_end;
        compute_attn_window_bounds(global_t, seq_start, seq_end, window_size, is_causal, j_start, j_end);

        const float scale   = 1.0f / sqrtf(static_cast<float>(Dh));
        const float* q_vec  = Q      + (global_t * H_q + h_q) * Dh;
        const float* o_vec  = out_O  + (global_t * H_q + h_q) * Dh;
        const float* do_vec = grad_O + (global_t * H_q + h_q) * Dh;
        float*       dq_vec = grad_Q + (global_t * H_q + h_q) * Dh;

        float D_th = 0.0f;
        for (int d = 0; d < Dh; ++d) { D_th += do_vec[d] * o_vec[d]; dq_vec[d] = 0.0f; }
        row_dot_D[global_t * H_q + h_q] = D_th;
        const float lse_t = attn_lse[global_t * H_q + h_q];

        for (int global_j = j_start; global_j < j_end; ++global_j) {
            const float* k_vec = K + (global_j * H_kv + h_kv) * Dh;
            const float* v_vec = V + (global_j * H_kv + h_kv) * Dh;
            float score = fdot2_vector_product(q_vec, k_vec, Dh) * scale;
            float p_tj  = expf(score - lse_t);
            float dp_tj = fdot2_vector_product(do_vec, v_vec, Dh);
            float ds_tj = p_tj * (dp_tj - D_th) * scale;
            for (int d = 0; d < Dh; ++d) dq_vec[d] += ds_tj * k_vec[d];
        }
    }
}

__global__ void kernel_flash_attention_windowed_backward_dk_dv(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ grad_O,
    const float* __restrict__ attn_lse,
    const float* __restrict__ row_dot_D,
    const int*   __restrict__ cu_seqlens,
    float*       __restrict__ grad_K,
    float*       __restrict__ grad_V,
    int T_tot, int B, int default_S, int H_q, int H_kv, int Dh, bool is_causal, int window_size
) {
    const int total_kv = T_tot * H_kv;
#if defined(__HIP_DEVICE_COMPILE__)
    int kv_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (kv_idx < total_kv) {
#else
    #pragma omp parallel for schedule(static)
    for (int kv_idx = 0; kv_idx < total_kv; ++kv_idx) {
#endif
        const int h_kv     = kv_idx % H_kv;
        const int global_j = kv_idx / H_kv;
        const int group_g  = H_q / H_kv;
        int b, s_j, seq_start, seq_end;
        resolve_varlen_token(global_j, cu_seqlens, B, default_S, b, s_j, seq_start, seq_end);

        const float scale  = 1.0f / sqrtf(static_cast<float>(Dh));
        const float* k_vec = K + (global_j * H_kv + h_kv) * Dh;
        const float* v_vec = V + (global_j * H_kv + h_kv) * Dh;
        float* dk_vec = grad_K + (global_j * H_kv + h_kv) * Dh;
        float* dv_vec = grad_V + (global_j * H_kv + h_kv) * Dh;
        for (int d = 0; d < Dh; ++d) { dk_vec[d] = 0.0f; dv_vec[d] = 0.0f; }

        for (int global_t = seq_start; global_t < seq_end; ++global_t) {
            int j_start, j_end;
            compute_attn_window_bounds(global_t, seq_start, seq_end, window_size, is_causal, j_start, j_end);
            if (global_j < j_start || global_j >= j_end) continue;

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
}
