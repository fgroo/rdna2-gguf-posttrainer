// ---------------------------------------------------------------------------
// Option-marker objective
// Marker scanning and scatter/gather, variable-option cross-entropy and
// temperature calibration.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once


/**
 * ============================================================================
 * SECTION 8.7: Laya (`convaiinnovations/laya`) `[MASK]` Option-Marker Scorer,
 *              Variable-K Option Cross-Entropy, Argmax Check & Calibration
 * ============================================================================
 */
enum LayaQuestionType : int {
    LAYA_QTYPE_CHOICE = 0,
    LAYA_QTYPE_SCORE  = 1,
    LAYA_QTYPE_NOUL   = 2
};

enum LayaCalibBucket : int {
    LAYA_BUCKET_CHOICE_2    = 0,
    LAYA_BUCKET_CHOICE_3_5  = 1,
    LAYA_BUCKET_CHOICE_6P   = 2,
    LAYA_BUCKET_SCORE_3_5   = 3,
    LAYA_BUCKET_NOUL_2      = 4,
    LAYA_NUM_CALIB_BUCKETS  = 5
};

inline int resolve_laya_calib_bucket(int qtype, int K_options) {
    if (qtype == LAYA_QTYPE_NOUL)  return LAYA_BUCKET_NOUL_2;
    if (qtype == LAYA_QTYPE_SCORE) return LAYA_BUCKET_SCORE_3_5;
    if (K_options <= 2)            return LAYA_BUCKET_CHOICE_2;
    if (K_options <= 5)            return LAYA_BUCKET_CHOICE_3_5;
    return LAYA_BUCKET_CHOICE_6P;
}

struct LayaMarkerBatchIndex {
    int              num_questions = 0;
    int              total_markers = 0;
    std::vector<int> opt_cu_seqlens;
    std::vector<int> marker_token_pos;
    std::vector<int> marker_qtype;
    std::vector<int> question_qtypes;
    std::vector<int> gold_option_idx;
};

inline bool scan_token_ids_for_laya_markers(
    const int* input_token_ids,
    const int* cu_seqlens,
    const int* gold_options,
    const int* qtypes,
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
            return false;
        }
    }
    out_idx.total_markers = static_cast<int>(out_idx.marker_token_pos.size());
    return out_idx.total_markers >= 2 * B;
}

__global__ void kernel_laya_gather_marker_hidden(
    const float* __restrict__ x_final_norm,
    const int*   __restrict__ marker_token_pos,
    const int*   __restrict__ marker_qtype,
    const float* __restrict__ qtype_emb_table,
    float*       __restrict__ out_H_markers,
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

__global__ void kernel_laya_scatter_marker_gradients(
    const float* __restrict__ grad_H_markers,
    const int*   __restrict__ marker_token_pos,
    const int*   __restrict__ marker_qtype,
    float*       __restrict__ grad_x_norm,
    float*       __restrict__ grad_qtype_emb,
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

struct LayaStepMetrics {
    float loss              = 0.0f;
    float argmax_accuracy   = 0.0f;
    float mean_answer_conf  = 0.0f;
    float mean_entropy_conf = 0.0f;
    int   correct_count     = 0;
    int   total_questions   = 0;
};

inline LayaStepMetrics compute_laya_variable_k_option_ce_and_backward(
    const float* opt_scores,
    const int*   opt_cu_seqlens,
    const int*   gold_option_idx,
    float*       out_opt_probs,
    float*       out_grad_scores,
    int B,
    const float* per_question_temp = nullptr,
    float grad_denom = 0.0f  // v1.5.3 (Q4): >0 overrides the default 1/B mean;
                             // grad-accum passes 1 to get UNNORMALIZED sums
) {
    LayaStepMetrics metrics{};
    metrics.total_questions = B;
    if (B <= 0) return metrics;
    const float denom = (grad_denom > 0.0f) ? grad_denom : static_cast<float>(B);

    for (int b = 0; b < B; ++b) {
        int m_start = opt_cu_seqlens[b];
        int m_end   = opt_cu_seqlens[b + 1];
        int K_b     = m_end - m_start;
        int y_b     = gold_option_idx[b];
        float T_b   = (per_question_temp != nullptr) ? std::clamp(per_question_temp[b], 0.5f, 5.0f) : 1.0f;
        float inv_T = 1.0f / T_b;

        int   best_k   = 0;
        float best_val = opt_scores[m_start];
        for (int k = 1; k < K_b; ++k) {
            float s = opt_scores[m_start + k];
            if (s > best_val) { best_val = s; best_k = k; }
        }
        if (best_k == y_b) metrics.correct_count++;

        float sum_exp = 0.0f;
        for (int k = 0; k < K_b; ++k) {
            float e = std::exp((opt_scores[m_start + k] - best_val) * inv_T);
            out_opt_probs[m_start + k] = e;
            sum_exp += e;
        }
        float inv_sum = 1.0f / (sum_exp + 1e-12f);

        float entropy = 0.0f, max_p = 0.0f;
        for (int k = 0; k < K_b; ++k) {
            float p = out_opt_probs[m_start + k] * inv_sum;
            out_opt_probs[m_start + k] = p;
            if (p > max_p) max_p = p;
            if (p > 1e-12f) entropy -= p * std::log(p);
            if (out_grad_scores != nullptr) {
                float ind = (k == y_b) ? 1.0f : 0.0f;
                out_grad_scores[m_start + k] = (p - ind) * inv_T / denom;
            }
        }

        metrics.loss += -std::log(out_opt_probs[m_start + y_b] + 1e-12f) / denom;
        metrics.mean_answer_conf += max_p / static_cast<float>(B);
        float max_ent = std::log(static_cast<float>(std::max(2, K_b)));
        metrics.mean_entropy_conf += (1.0f - (entropy / (max_ent + 1e-12f))) / static_cast<float>(B);
    }
    metrics.argmax_accuracy = static_cast<float>(metrics.correct_count) / static_cast<float>(B);
    return metrics;
}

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
        for (int k = 0; k < K_b; ++k) sum_exp += std::exp((opt_scores[m_start + k] - max_s) * inv_T);
        float max_p  = 1.0f / (sum_exp + 1e-12f);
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
        int cnt = 0;
        for (int b = 0; b < B; ++b) {
            int K_b = opt_cu_seqlens[b + 1] - opt_cu_seqlens[b];
            int qt  = (question_qtypes != nullptr) ? question_qtypes[b] : LAYA_QTYPE_CHOICE;
            if (resolve_laya_calib_bucket(qt, K_b) == bkt) cnt++;
        }
        out_table.bucket_temps[bkt] = (cnt > 0) ? optimize_temp_1d(bkt) : out_table.global_temp;
    }
}

