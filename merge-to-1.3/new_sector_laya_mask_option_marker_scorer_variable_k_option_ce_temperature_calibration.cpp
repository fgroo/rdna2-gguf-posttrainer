/**
 * ============================================================================
 * NEW SECTOR: Laya (`convaiinnovations/laya`) `[MASK]` Option-Marker Scorer,
 *             Variable-K Option Cross-Entropy, Argmax Accuracy & Post-Training
 *             Per-(Question-Type, Option-Count) Temperature Calibration
 * ============================================================================
 * Architecture (matching Laya on ModernBERT-large):
 *  1. Marker Discovery (`scan_token_ids_for_laya_markers`):
 *     Scans existing `input_token_ids[T_tot]` within `cu_seqlens[B + 1]` for
 *     `mask_token_id` (e.g., 50284 in ModernBERT). Extracts:
 *       - `marker_token_pos[M_tot]` : global token index t_m of each `[MASK]`
 *       - `opt_cu_seqlens[B + 1]`   : ragged option boundaries per record
 *                                     (K_b = opt_cu_seqlens[b+1] - opt_cu_seqlens[b])
 *  2. Gather & Score (`LayaOptionMarkerHead`):
 *     Gathers `x_final_norm[t_m, :]` -> `H_markers[M_tot, D]` (plus optional
 *     learned question-type embedding `qtype_emb[qtype_b, :]` for `choice=0`,
 *     `score=1`, `noul=2`), then scores each marker via a 2-layer GeGLU MLP
 *     or linear scorer using hardware `rocm_fdot2` (`v_dot2_f32_f16`):
 *       s_m = w_out^T GeGLU(W_gate h_m, W_up h_m) + w_lin^T h_m + b_opt
 *  3. Ragged Variable-K Option Cross-Entropy + Argmax Decision Check:
 *     For each question b with K_b options (e.g. K_b in 2..5+):
 *       p_{b,k} = Softmax_{k in 0..K_b-1}(s_{b,k} / T)
 *       Loss_b  = -log(p_{b, y_b})
 *       ds_{b,k}= (p_{b,k} - 1(k == y_b)) / (B * T)
 *     Checks whether `argmax_{k} s_{b,k} == y_b`, and scatters `dH_markers`
 *     back into `grad_x_norm[t_m, :]` at the exact `[MASK]` positions!
 *  4. End-of-Training Temperature Calibration (`fit_laya_temperature_table`):
 *     Fits per-(question_type, K_bucket) temperatures clamped to [0.5, 5.0]
 *     on held-out logits and measures Expected Calibration Error (ECE) drop.
 * ============================================================================
 */

#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <iostream>
#include <iomanip>

enum LayaQuestionType : int {
    LAYA_QTYPE_CHOICE = 0, // Categorical routing / intent selection (K >= 2)
    LAYA_QTYPE_SCORE  = 1, // Ordinal rubric scale (0..K-1)
    LAYA_QTYPE_NOUL   = 2  // Boolean false/true (K = 2)
};

enum LayaCalibBucket : int {
    LAYA_BUCKET_CHOICE_2    = 0, // choice with K == 2
    LAYA_BUCKET_CHOICE_3_5  = 1, // choice with K in [3..5]
    LAYA_BUCKET_CHOICE_6P   = 2, // choice with K >= 6
    LAYA_BUCKET_SCORE_3_5   = 3, // ordinal score with K in [2..5+]
    LAYA_BUCKET_NOUL_2      = 4, // boolean noul (K == 2)
    LAYA_NUM_CALIB_BUCKETS  = 5
};

inline int resolve_laya_calib_bucket(int qtype, int K_options) {
    if (qtype == LAYA_QTYPE_NOUL)  return LAYA_BUCKET_NOUL_2;
    if (qtype == LAYA_QTYPE_SCORE) return LAYA_BUCKET_SCORE_3_5;
    if (K_options <= 2)            return LAYA_BUCKET_CHOICE_2;
    if (K_options <= 5)            return LAYA_BUCKET_CHOICE_3_5;
    return LAYA_BUCKET_CHOICE_6P;
}

inline const char* laya_calib_bucket_name(int bucket) {
    switch (bucket) {
        case LAYA_BUCKET_CHOICE_2:   return "choice:2";
        case LAYA_BUCKET_CHOICE_3_5: return "choice:3-5";
        case LAYA_BUCKET_CHOICE_6P:  return "choice:6+";
        case LAYA_BUCKET_SCORE_3_5:  return "score:3-5";
        case LAYA_BUCKET_NOUL_2:     return "noul:2";
        default:                     return "unknown";
    }
}

struct LayaMarkerBatchIndex {
    int              num_questions = 0; // B
    int              total_markers = 0; // M_tot = sum_{b=0}^{B-1} K_b
    std::vector<int> opt_cu_seqlens;    // [B + 1] ragged option offsets per question
    std::vector<int> marker_token_pos;  // [M_tot] global token index t_m in [0, T_tot)
    std::vector<int> marker_qtype;      // [M_tot] question type per marker
    std::vector<int> question_qtypes;   // [B] question type per record
    std::vector<int> gold_option_idx;   // [B] correct option index y_b in [0, K_b)
};

// 1. Scan token IDs for `mask_token_id` — marker positions and variable K_b fall out directly!
inline bool scan_token_ids_for_laya_markers(
    const int* input_token_ids, // [T_tot]
    const int* cu_seqlens,      // [B + 1]
    const int* gold_options,    // [B] correct option k in [0, K_b) per question
    const int* qtypes,          // [B] optional LayaQuestionType per question (or nullptr)
    int B,
    int mask_token_id,
    LayaMarkerBatchIndex& out_idx
) {
    out_idx.num_questions = B;
    out_idx.opt_cu_seqlens.assign(B + 1, 0);
    out_idx.marker_token_pos.clear();
    out_idx.marker_qtype.clear();
    out_idx.question_qtypes.assign(B, LAYA_QTYPE_CHOICE);
    out_idx.gold_option_idx.assign(B, 0);

    for (int b = 0; b < B; ++b) {
        int seq_start = cu_seqlens[b];
        int seq_end   = cu_seqlens[b + 1];
        int qt        = (qtypes != nullptr) ? qtypes[b] : LAYA_QTYPE_CHOICE;
        out_idx.question_qtypes[b] = qt;
        out_idx.gold_option_idx[b] = (gold_options != nullptr) ? gold_options[b] : 0;

        for (int t = seq_start; t < seq_end; ++t) {
            if (input_token_ids[t] == mask_token_id) {
                out_idx.marker_token_pos.push_back(t);
                out_idx.marker_qtype.push_back(qt);
            }
        }
        out_idx.opt_cu_seqlens[b + 1] = static_cast<int>(out_idx.marker_token_pos.size());
        int K_b = out_idx.opt_cu_seqlens[b + 1] - out_idx.opt_cu_seqlens[b];
        if (K_b < 2 || out_idx.gold_option_idx[b] < 0 || out_idx.gold_option_idx[b] >= K_b) {
            return false; // Every Laya decision record must have at least K >= 2 options
        }
    }
    out_idx.total_markers = static_cast<int>(out_idx.marker_token_pos.size());
    return out_idx.total_markers >= 2 * B;
}

// 2A. Gather hidden state at each `[MASK]` marker position (+ question-type embedding)
__global__ void kernel_laya_gather_marker_hidden(
    const float* __restrict__ x_final_norm,     // [T_tot, D]
    const int*   __restrict__ marker_token_pos, // [M_tot]
    const int*   __restrict__ marker_qtype,     // [M_tot]
    const float* __restrict__ qtype_emb_table,  // [3, D] (nullable)
    float*       __restrict__ out_H_markers,    // [M_tot, D]
    int M_tot, int D
) {
    const int total = M_tot * D;
#if defined(__HIP_DEVICE_COMPILE__)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        int m   = idx / D;
        int d   = idx % D;
        int t_m = marker_token_pos[m];
        float v = x_final_norm[t_m * D + d];
        if (qtype_emb_table != nullptr && marker_qtype != nullptr) {
            v += qtype_emb_table[marker_qtype[m] * D + d];
        }
        out_H_markers[idx] = v;
    }
#else
    #pragma omp parallel for schedule(static)
    for (int idx = 0; idx < total; ++idx) {
        int m   = idx / D;
        int d   = idx % D;
        int t_m = marker_token_pos[m];
        float v = x_final_norm[t_m * D + d];
        if (qtype_emb_table != nullptr && marker_qtype != nullptr) {
            v += qtype_emb_table[marker_qtype[m] * D + d];
        }
        out_H_markers[idx] = v;
    }
#endif
}

// 2B. Scatter option-marker gradients back to their exact `[MASK]` positions in `grad_x_norm`
//     and accumulate question-type embedding gradients `grad_qtype_emb[3, D]`
__global__ void kernel_laya_scatter_marker_gradients(
    const float* __restrict__ grad_H_markers,   // [M_tot, D]
    const int*   __restrict__ marker_token_pos, // [M_tot]
    const int*   __restrict__ marker_qtype,     // [M_tot]
    float*       __restrict__ grad_x_norm,      // [T_tot, D]
    float*       __restrict__ grad_qtype_emb,   // [3, D] (nullable)
    int M_tot, int D
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < D) {
        for (int m = 0; m < M_tot; ++m) {
            int t_m  = marker_token_pos[m];
            float gh = grad_H_markers[m * D + d];
            grad_x_norm[t_m * D + d] += gh;
            if (grad_qtype_emb != nullptr && marker_qtype != nullptr) {
                grad_qtype_emb[marker_qtype[m] * D + d] += gh;
            }
        }
    }
#else
    #pragma omp parallel for schedule(static)
    for (int d = 0; d < D; ++d) {
        for (int m = 0; m < M_tot; ++m) {
            int t_m  = marker_token_pos[m];
            float gh = grad_H_markers[m * D + d];
            grad_x_norm[t_m * D + d] += gh;
            if (grad_qtype_emb != nullptr && marker_qtype != nullptr) {
                grad_qtype_emb[marker_qtype[m] * D + d] += gh;
            }
        }
    }
#endif
}

// 3 & 4. Ragged Variable-K Option Cross-Entropy + Argmax Accuracy + Confidence Metrics
struct LayaStepMetrics {
    float loss                  = 0.0f; // Mean Option Cross-Entropy across B questions
    float argmax_accuracy       = 0.0f; // Fraction of questions where argmax_k s_{b,k} == y_b
    float mean_answer_conf      = 0.0f; // Mean max_k p_{b,k}
    float mean_entropy_conf     = 0.0f; // Mean (1 - H(p_b) / log(K_b))
    int   correct_count         = 0;
    int   total_questions       = 0;
};

inline LayaStepMetrics compute_laya_variable_k_option_ce_and_backward(
    const float* opt_scores,       // [M_tot] scalar score per `[MASK]` marker
    const int*   opt_cu_seqlens,   // [B + 1] ragged option bounds (K_b = opt_cu[b+1] - opt_cu[b])
    const int*   gold_option_idx,  // [B] correct option index y_b in [0, K_b)
    float*       out_opt_probs,    // [M_tot] softmax probabilities over each question's K_b options
    float*       out_grad_scores,  // [M_tot] dLoss / ds_m
    int B,
    const float* per_question_temp = nullptr // [B] optional temperature T_b (defaults to 1.0f)
) {
    LayaStepMetrics metrics{};
    metrics.total_questions = B;
    if (B <= 0) return metrics;

    for (int b = 0; b < B; ++b) {
        int m_start = opt_cu_seqlens[b];
        int m_end   = opt_cu_seqlens[b + 1];
        int K_b     = m_end - m_start;
        int y_b     = gold_option_idx[b];
        float T_b   = (per_question_temp != nullptr) ? std::clamp(per_question_temp[b], 0.5f, 5.0f) : 1.0f;
        float inv_T = 1.0f / T_b;

        // 1. Check whether the correct option has the highest score (argmax_k s_{b,k} == y_b)
        int   best_k   = 0;
        float best_val = opt_scores[m_start];
        for (int k = 1; k < K_b; ++k) {
            float s = opt_scores[m_start + k];
            if (s > best_val) {
                best_val = s;
                best_k   = k;
            }
        }
        if (best_k == y_b) {
            metrics.correct_count++;
        }

        // 2. Numerically stable Softmax over the K_b option scores for question b
        float sum_exp = 0.0f;
        for (int k = 0; k < K_b; ++k) {
            float e = std::exp((opt_scores[m_start + k] - best_val) * inv_T);
            out_opt_probs[m_start + k] = e;
            sum_exp += e;
        }
        float inv_sum = 1.0f / (sum_exp + 1e-12f);

        float entropy = 0.0f;
        float max_p   = 0.0f;
        for (int k = 0; k < K_b; ++k) {
            float p = out_opt_probs[m_start + k] * inv_sum;
            out_opt_probs[m_start + k] = p;
            if (p > max_p) max_p = p;
            if (p > 1e-12f) entropy -= p * std::log(p);

            // 3. Exact gradient w.r.t. marker score s_{b,k}:
            //    dL / ds_{b,k} = (p_{b,k} - 1(k == y_b)) / (B * T_b)
            if (out_grad_scores != nullptr) {
                float ind = (k == y_b) ? 1.0f : 0.0f;
                out_grad_scores[m_start + k] = (p - ind) * inv_T / static_cast<float>(B);
            }
        }

        float gold_p = out_opt_probs[m_start + y_b];
        metrics.loss += -std::log(gold_p + 1e-12f) / static_cast<float>(B);
        metrics.mean_answer_conf += max_p / static_cast<float>(B);
        float max_ent = std::log(static_cast<float>(std::max(2, K_b)));
        metrics.mean_entropy_conf += (1.0f - (entropy / (max_ent + 1e-12f))) / static_cast<float>(B);
    }

    metrics.argmax_accuracy = static_cast<float>(metrics.correct_count) / static_cast<float>(B);
    return metrics;
}

// Trainable Laya Option-Marker Scorer Head (Question-Type Embedding + 2-Layer GeGLU MLP + Linear Scorer)
struct LayaOptionMarkerScorerHead {
    int D_mod = 32;
    int D_hid = 32;

    // Learned question-type embeddings [3, D_mod] for {choice, score, noul}
    DeviceBuffer<float> qtype_emb, grad_qtype_emb, m_qtype, v_qtype;
    // 2-Layer MLP Scorer: GeGLU(H * W_gate^T, H * W_up^T) * w_mlp_out^T + H * w_lin^T + b_opt
    DeviceBuffer<float> w_gate, grad_w_gate, m_w_gate, v_w_gate; // [D_hid, D_mod]
    DeviceBuffer<float> w_up,   grad_w_up,   m_w_up,   v_w_up;   // [D_hid, D_mod]
    DeviceBuffer<float> w_out,  grad_w_out,  m_w_out,  v_w_out;  // [1, D_hid]
    DeviceBuffer<float> w_lin,  grad_w_lin,  m_w_lin,  v_w_lin;  // [1, D_mod] direct residual scorer
    DeviceBuffer<float> b_opt,  grad_b_opt,  m_b_opt,  v_b_opt;  // [1]

    // Working buffers for M_tot markers in current batch
    DeviceBuffer<float> H_markers;      // [M_tot, D_mod]
    DeviceBuffer<float> mlp_gate;       // [M_tot, D_hid]
    DeviceBuffer<float> mlp_up;         // [M_tot, D_hid]
    DeviceBuffer<float> mlp_geglu;      // [M_tot, D_hid]
    DeviceBuffer<float> opt_scores;     // [M_tot]
    DeviceBuffer<float> opt_scores_mlp; // [M_tot]
    DeviceBuffer<float> opt_probs;      // [M_tot]
    DeviceBuffer<float> grad_scores;    // [M_tot]
    DeviceBuffer<float> grad_H_markers; // [M_tot, D_mod]
    DeviceBuffer<float> grad_H_mlp;     // [M_tot, D_mod]
    DeviceBuffer<float> grad_geglu;     // [M_tot, D_hid]
    DeviceBuffer<float> grad_gate;      // [M_tot, D_hid]
    DeviceBuffer<float> grad_up;        // [M_tot, D_hid]

    void allocate_weights(int d_model, int d_hidden) {
        D_mod = d_model;
        D_hid = d_hidden;
        qtype_emb.allocate(3 * D_mod); grad_qtype_emb.allocate(3 * D_mod);
        m_qtype.allocate(3 * D_mod);   v_qtype.allocate(3 * D_mod);

        w_gate.allocate(D_hid * D_mod); grad_w_gate.allocate(D_hid * D_mod);
        m_w_gate.allocate(D_hid * D_mod); v_w_gate.allocate(D_hid * D_mod);

        w_up.allocate(D_hid * D_mod);   grad_w_up.allocate(D_hid * D_mod);
        m_w_up.allocate(D_hid * D_mod); v_w_up.allocate(D_hid * D_mod);

        w_out.allocate(D_hid); grad_w_out.allocate(D_hid);
        m_w_out.allocate(D_hid); v_w_out.allocate(D_hid);

        w_lin.allocate(D_mod); grad_w_lin.allocate(D_mod);
        m_w_lin.allocate(D_mod); v_w_lin.allocate(D_mod);

        b_opt.allocate(1); grad_b_opt.allocate(1);
        m_b_opt.allocate(1); v_b_opt.allocate(1);

        float sc_d = 1.0f / std::sqrt(static_cast<float>(std::max(16, D_mod)));
        float sc_h = 1.0f / std::sqrt(static_cast<float>(std::max(16, D_hid)));
        for (int i = 0; i < 3 * D_mod; ++i)     qtype_emb[i] = 0.02f * std::sin(0.19f * float(i + 1));
        for (int i = 0; i < D_hid * D_mod; ++i) {
            w_gate[i] = sc_d * std::sin(0.23f * float(i + 1));
            w_up[i]   = sc_d * std::cos(0.29f * float(i + 1));
        }
        for (int i = 0; i < D_hid; ++i) w_out[i] = sc_h * std::sin(0.31f * float(i + 1));
        for (int i = 0; i < D_mod; ++i) w_lin[i] = sc_d * std::cos(0.37f * float(i + 1));
        b_opt[0] = 0.0f;
    }

    void ensure_marker_scratch(int M_tot) {
        if (static_cast<int>(opt_scores.count) < M_tot) {
            H_markers.allocate(M_tot * D_mod);
            mlp_gate.allocate(M_tot * D_hid);
            mlp_up.allocate(M_tot * D_hid);
            mlp_geglu.allocate(M_tot * D_hid);
            opt_scores.allocate(M_tot);
            opt_scores_mlp.allocate(M_tot);
            opt_probs.allocate(M_tot);
            grad_scores.allocate(M_tot);
            grad_H_markers.allocate(M_tot * D_mod);
            grad_H_mlp.allocate(M_tot * D_mod);
            grad_geglu.allocate(M_tot * D_hid);
            grad_gate.allocate(M_tot * D_hid);
            grad_up.allocate(M_tot * D_hid);
        }
    }

    void zero_grads_in_stream() {
        zero_device_buffer_in_stream(grad_qtype_emb);
        zero_device_buffer_in_stream(grad_w_gate);
        zero_device_buffer_in_stream(grad_w_up);
        zero_device_buffer_in_stream(grad_w_out);
        zero_device_buffer_in_stream(grad_w_lin);
        zero_device_buffer_in_stream(grad_b_opt);
    }

    // Forward pass: Gathers `[MASK]` hidden states -> computes K_b option scores per question
    void forward_scores(
        const float* x_final_norm,      // [T_tot, D_mod]
        const int*   d_marker_pos,      // [M_tot]
        const int*   d_marker_qtype,    // [M_tot]
        int M_tot
    ) {
        ensure_marker_scratch(M_tot);

        // 1. Gather h_final[t_m, :] + qtype_emb[qt_m, :] -> H_markers[M_tot, D_mod]
        HIP_LAUNCH(kernel_laya_gather_marker_hidden, dim3(div_ceil(M_tot * D_mod, 64)), dim3(64),
                   x_final_norm, d_marker_pos, d_marker_qtype, qtype_emb.data,
                   H_markers.data, M_tot, D_mod);

        // 2. Direct linear score + 2-layer GeGLU MLP option scorer (via S4 fdot2 GEMM)
        HIP_LAUNCH(kernel_dense_gemm_forward_fdot2, dim3(1, M_tot), dim3(32, 1),
                   H_markers.data, w_lin.data, b_opt.data, opt_scores.data, M_tot, D_mod, 1);

        HIP_LAUNCH(kernel_dense_gemm_forward_fdot2, dim3(div_ceil(D_hid, 32), M_tot), dim3(32, 1),
                   H_markers.data, w_gate.data, nullptr, mlp_gate.data, M_tot, D_mod, D_hid);
        HIP_LAUNCH(kernel_dense_gemm_forward_fdot2, dim3(div_ceil(D_hid, 32), M_tot), dim3(32, 1),
                   H_markers.data, w_up.data, nullptr, mlp_up.data, M_tot, D_mod, D_hid);
        HIP_LAUNCH(kernel_geglu_forward, dim3(div_ceil(M_tot * D_hid, 64)), dim3(64),
                   mlp_gate.data, mlp_up.data, mlp_geglu.data, M_tot * D_hid);
        HIP_LAUNCH(kernel_dense_gemm_forward_fdot2, dim3(1, M_tot), dim3(32, 1),
                   mlp_geglu.data, w_out.data, nullptr, opt_scores_mlp.data, M_tot, D_hid, 1);

        HIP_LAUNCH(kernel_vector_add, dim3(div_ceil(M_tot, 64)), dim3(64),
                   opt_scores.data, opt_scores.data, opt_scores_mlp.data, M_tot);
        hipDeviceSynchronize();
    }

    // Backward pass: Option Cross-Entropy -> Option Scorer backward -> Scatter into `[MASK]` slots
    LayaStepMetrics loss_and_backward(
        const LayaMarkerBatchIndex& idx,
        const int*                  d_marker_pos,
        const int*                  d_marker_qtype,
        float*                      grad_x_norm, // [T_tot, D_mod]
        int                         T_tot
    ) {
        const int B     = idx.num_questions;
        const int M_tot = idx.total_markers;

        LayaStepMetrics metrics = compute_laya_variable_k_option_ce_and_backward(
            opt_scores.data,
            idx.opt_cu_seqlens.data(),
            idx.gold_option_idx.data(),
            opt_probs.data,
            grad_scores.data,
            B,
            nullptr
        );

        // 1. Backprop through Linear + 2-Layer GeGLU Option Scorer
        HIP_LAUNCH(kernel_dense_gemm_backward_dx_fdot2, dim3(div_ceil(D_mod, 32), M_tot), dim3(32, 1),
                   grad_scores.data, w_lin.data, grad_H_markers.data, M_tot, D_mod, 1);
        HIP_LAUNCH(kernel_dense_gemm_backward_dw_db_fdot2, dim3(div_ceil(D_mod, 64)), dim3(64),
                   H_markers.data, grad_scores.data, grad_w_lin.data, grad_b_opt.data, M_tot, D_mod, 1);

        HIP_LAUNCH(kernel_dense_gemm_backward_dx_fdot2, dim3(div_ceil(D_hid, 32), M_tot), dim3(32, 1),
                   grad_scores.data, w_out.data, grad_geglu.data, M_tot, D_hid, 1);
        HIP_LAUNCH(kernel_dense_gemm_backward_dw_db_fdot2, dim3(div_ceil(D_hid, 64)), dim3(64),
                   mlp_geglu.data, grad_scores.data, grad_w_out.data, nullptr, M_tot, D_hid, 1);

        HIP_LAUNCH(kernel_geglu_backward, dim3(div_ceil(M_tot * D_hid, 64)), dim3(64),
                   mlp_gate.data, mlp_up.data, grad_geglu.data, grad_gate.data, grad_up.data, M_tot * D_hid);

        HIP_LAUNCH(kernel_dense_gemm_backward_dx_fdot2, dim3(div_ceil(D_mod, 32), M_tot), dim3(32, 1),
                   grad_gate.data, w_gate.data, grad_H_mlp.data, M_tot, D_mod, D_hid);
        HIP_LAUNCH(kernel_dense_gemm_backward_dw_db_fdot2, dim3(div_ceil(D_hid * D_mod, 64)), dim3(64),
                   H_markers.data, grad_gate.data, grad_w_gate.data, nullptr, M_tot, D_mod, D_hid);
        HIP_LAUNCH(kernel_vector_add, dim3(div_ceil(M_tot * D_mod, 64)), dim3(64),
                   grad_H_markers.data, grad_H_markers.data, grad_H_mlp.data, M_tot * D_mod);

        HIP_LAUNCH(kernel_dense_gemm_backward_dx_fdot2, dim3(div_ceil(D_mod, 32), M_tot), dim3(32, 1),
                   grad_up.data, w_up.data, grad_H_mlp.data, M_tot, D_mod, D_hid);
        HIP_LAUNCH(kernel_dense_gemm_backward_dw_db_fdot2, dim3(div_ceil(D_hid * D_mod, 64)), dim3(64),
                   H_markers.data, grad_up.data, grad_w_up.data, nullptr, M_tot, D_mod, D_hid);
        HIP_LAUNCH(kernel_vector_add, dim3(div_ceil(M_tot * D_mod, 64)), dim3(64),
                   grad_H_markers.data, grad_H_markers.data, grad_H_mlp.data, M_tot * D_mod);

        // 2. Scatter marker gradients into `grad_x_norm[t_m, :]` at the `[MASK]` token positions
        if (grad_x_norm != nullptr) {
            HIP_LAUNCH(kernel_vector_zero, dim3(div_ceil(T_tot * D_mod, 64)), dim3(64),
                       grad_x_norm, T_tot * D_mod);
            HIP_LAUNCH(kernel_laya_scatter_marker_gradients, dim3(div_ceil(D_mod, 64)), dim3(64),
                       grad_H_markers.data, d_marker_pos, d_marker_qtype,
                       grad_x_norm, grad_qtype_emb.data, M_tot, D_mod);
        }
        hipDeviceSynchronize();
        return metrics;
    }

    void adamw_step(float lr, int step, float clip_scale = 1.0f) {
        launch_adamw_step_fp32(qtype_emb.data, grad_qtype_emb.data, m_qtype.data, v_qtype.data,
                               3 * D_mod, lr, 0.9f, 0.999f, 1e-8f, 0.0f, step, clip_scale);
        launch_adamw_step_fp32(w_gate.data, grad_w_gate.data, m_w_gate.data, v_w_gate.data,
                               D_hid * D_mod, lr, 0.9f, 0.999f, 1e-8f, 0.01f, step, clip_scale);
        launch_adamw_step_fp32(w_up.data, grad_w_up.data, m_w_up.data, v_w_up.data,
                               D_hid * D_mod, lr, 0.9f, 0.999f, 1e-8f, 0.01f, step, clip_scale);
        launch_adamw_step_fp32(w_out.data, grad_w_out.data, m_w_out.data, v_w_out.data,
                               D_hid, lr, 0.9f, 0.999f, 1e-8f, 0.01f, step, clip_scale);
        launch_adamw_step_fp32(w_lin.data, grad_w_lin.data, m_w_lin.data, v_w_lin.data,
                               D_mod, lr, 0.9f, 0.999f, 1e-8f, 0.01f, step, clip_scale);
        launch_adamw_step_fp32(b_opt.data, grad_b_opt.data, m_b_opt.data, v_b_opt.data,
                               1, lr, 0.9f, 0.999f, 1e-8f, 0.0f, step, clip_scale);
    }
};

/**
 * ============================================================================
 * 5. End-of-Training Temperature Calibration Table & Expected Calibration Error
 * ============================================================================
 * Matches Laya v0.3.5+ / v0.4.7 specification:
 *  - Fits one temperature T in [0.50, 5.00] per `(question_type, option_count)`
 *    bucket (or a single global temperature) on held-out calibration records by
 *    minimizing Negative Log-Likelihood (NLL) via 64-step Golden-Section Search
 *    (convex in 1/T!).
 *  - Evaluates Expected Calibration Error (ECE, 10 equal-width confidence bins)
 *    before (`T = 1.0`) and after temperature calibration.
 */
struct LayaTemperatureTable {
    float bucket_temps[LAYA_NUM_CALIB_BUCKETS] = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
    float global_temp                          = 1.0f;

    float get_temp(int qtype, int K_options, bool use_bucket = true) const {
        if (!use_bucket) return std::clamp(global_temp, 0.5f, 5.0f);
        int b = resolve_laya_calib_bucket(qtype, K_options);
        return std::clamp(bucket_temps[b], 0.5f, 5.0f);
    }
};

inline float compute_laya_expected_calibration_error(
    const float* opt_scores,
    const int*   opt_cu_seqlens,
    const int*   gold_option_idx,
    const int*   question_qtypes,
    int          B,
    const LayaTemperatureTable& temp_table,
    bool         use_bucket_temps = true,
    int          num_bins = 10,
    float*       out_nll  = nullptr
) {
    if (B <= 0) return 0.0f;
    std::vector<int>   bin_count(num_bins, 0);
    std::vector<float> bin_conf_sum(num_bins, 0.0f);
    std::vector<float> bin_acc_sum(num_bins, 0.0f);
    float total_nll = 0.0f;

    for (int b = 0; b < B; ++b) {
        int m_start = opt_cu_seqlens[b];
        int m_end   = opt_cu_seqlens[b + 1];
        int K_b     = m_end - m_start;
        int y_b     = gold_option_idx[b];
        int qt      = (question_qtypes != nullptr) ? question_qtypes[b] : LAYA_QTYPE_CHOICE;
        float T     = temp_table.get_temp(qt, K_b, use_bucket_temps);
        float inv_T = 1.0f / T;

        int   best_k = 0;
        float max_s  = opt_scores[m_start];
        for (int k = 1; k < K_b; ++k) {
            float s = opt_scores[m_start + k];
            if (s > max_s) { max_s = s; best_k = k; }
        }
        float sum_exp = 0.0f;
        for (int k = 0; k < K_b; ++k) {
            sum_exp += std::exp((opt_scores[m_start + k] - max_s) * inv_T);
        }
        float max_p  = 1.0f / (sum_exp + 1e-12f); // exp(0) / sum_exp
        float gold_p = std::exp((opt_scores[m_start + y_b] - max_s) * inv_T) / (sum_exp + 1e-12f);
        total_nll   += -std::log(gold_p + 1e-12f) / static_cast<float>(B);

        int bin = std::clamp(static_cast<int>(max_p * num_bins), 0, num_bins - 1);
        bin_count[bin]++;
        bin_conf_sum[bin] += max_p;
        bin_acc_sum[bin]  += (best_k == y_b) ? 1.0f : 0.0f;
    }

    if (out_nll != nullptr) *out_nll = total_nll;

    float ece = 0.0f;
    for (int i = 0; i < num_bins; ++i) {
        if (bin_count[i] > 0) {
            float avg_conf = bin_conf_sum[i] / static_cast<float>(bin_count[i]);
            float avg_acc  = bin_acc_sum[i]  / static_cast<float>(bin_count[i]);
            ece += (static_cast<float>(bin_count[i]) / static_cast<float>(B)) * std::fabs(avg_acc - avg_conf);
        }
    }
    return ece;
}

// Golden-section search minimizing held-out NLL over T in [0.50, 5.00]
inline void fit_laya_temperature_table(
    const float* opt_scores,
    const int*   opt_cu_seqlens,
    const int*   gold_option_idx,
    const int*   question_qtypes,
    int          B,
    LayaTemperatureTable& out_table
) {
    constexpr float kPhi = 0.6180339887498949f;

    auto eval_subset_nll = [&](int target_bucket, float T_cand) -> float {
        float inv_T = 1.0f / std::clamp(T_cand, 0.5f, 5.0f);
        float nll = 0.0f;
        int count = 0;
        for (int b = 0; b < B; ++b) {
            int m_start = opt_cu_seqlens[b];
            int m_end   = opt_cu_seqlens[b + 1];
            int K_b     = m_end - m_start;
            int qt      = (question_qtypes != nullptr) ? question_qtypes[b] : LAYA_QTYPE_CHOICE;
            if (target_bucket >= 0 && resolve_laya_calib_bucket(qt, K_b) != target_bucket) continue;

            float max_s = opt_scores[m_start];
            for (int k = 1; k < K_b; ++k) max_s = std::max(max_s, opt_scores[m_start + k]);
            float sum_exp = 0.0f;
            for (int k = 0; k < K_b; ++k) sum_exp += std::exp((opt_scores[m_start + k] - max_s) * inv_T);
            float lse = max_s * inv_T + std::log(sum_exp + 1e-12f);
            nll += -(opt_scores[m_start + gold_option_idx[b]] * inv_T - lse);
            count++;
        }
        return (count > 0) ? (nll / static_cast<float>(count)) : 0.0f;
    };

    auto optimize_temp_1d = [&](int target_bucket) -> float {
        float a = 0.50f, b = 5.00f;
        float x1 = b - kPhi * (b - a);
        float x2 = a + kPhi * (b - a);
        float f1 = eval_subset_nll(target_bucket, x1);
        float f2 = eval_subset_nll(target_bucket, x2);
        for (int iter = 0; iter < 48; ++iter) {
            if (f1 < f2) {
                b = x2; x2 = x1; f2 = f1;
                x1 = b - kPhi * (b - a);
                f1 = eval_subset_nll(target_bucket, x1);
            } else {
                a = x1; x1 = x2; f1 = f2;
                x2 = a + kPhi * (b - a);
                f2 = eval_subset_nll(target_bucket, x2);
            }
        }
        return std::clamp(0.5f * (a + b), 0.5f, 5.0f);
    };

    out_table.global_temp = optimize_temp_1d(-1);
    for (int bkt = 0; bkt < LAYA_NUM_CALIB_BUCKETS; ++bkt) {
        // Check if bucket has any calibration samples; otherwise inherit global_temp
        int cnt = 0;
        for (int b = 0; b < B; ++b) {
            int K_b = opt_cu_seqlens[b + 1] - opt_cu_seqlens[b];
            int qt  = (question_qtypes != nullptr) ? question_qtypes[b] : LAYA_QTYPE_CHOICE;
            if (resolve_laya_calib_bucket(qt, K_b) == bkt) cnt++;
        }
        out_table.bucket_temps[bkt] = (cnt > 0) ? optimize_temp_1d(bkt) : out_table.global_temp;
    }
}