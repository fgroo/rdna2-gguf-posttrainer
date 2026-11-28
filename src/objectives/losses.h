// ---------------------------------------------------------------------------
// Objectives
// Chunked vocabulary token cross-entropy with the distillation term, the
// GRPO loss with group advantages and its finite-difference gate.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

/**
 * ============================================================================
 * SECTION 7: Fused Chunked Vocab Token-CE & MOPD Offloaded Teacher Scoring
 *            (Supports both `Q8_0` and `Q4_0` Frozen `lm_head` via `is_q4_0`)
 * ============================================================================
 */
float compute_chunked_lm_head_token_ce_and_mopd(
    const float* h_final_norm,
    const void*  w_vocab_blocks,
    const int*   target_tokens,
    const float* cached_teacher_lp,
    float        mopd_kl_weight,
    float*       grad_h_final,
    int T, int D, int Vocab, int chunk_tokens = 2, bool is_q4_0 = true
) {
    const int nb_D = D / 32;
    DeviceBuffer<block_q8_1> q8_chunk(chunk_tokens * nb_D);
    DeviceBuffer<float>      logits_chunk(chunk_tokens * Vocab);
    float total_loss = 0.0f;

    for (int t0 = 0; t0 < T; t0 += chunk_tokens) {
        int cur_T = std::min(chunk_tokens, T - t0);
        const float* h_ptr = h_final_norm + t0 * D;
        float*      dh_ptr = grad_h_final + t0 * D;

        HIP_LAUNCH(kernel_quantize_fp32_to_q8_1, dim3(div_ceil(cur_T * nb_D, 64)), dim3(64),
                   h_ptr, q8_chunk.data, cur_T * nb_D);
        HIP_LAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(Vocab, 32), cur_T), dim3(32, 1),
                   w_vocab_blocks, q8_chunk.data, logits_chunk.data, cur_T, Vocab, nb_D, is_q4_0);
        hipDeviceSynchronize();

        for (int ct = 0; ct < cur_T; ++ct) {
            int global_t = t0 + ct;
            float* l_row = logits_chunk.data + ct * Vocab;
            float max_l = -1e30f;
            for (int v = 0; v < Vocab; ++v) if (l_row[v] > max_l) max_l = l_row[v];
            float sum_exp = 0.0f;
            for (int v = 0; v < Vocab; ++v) {
                l_row[v] = std::exp(l_row[v] - max_l);
                sum_exp += l_row[v];
            }
            for (int v = 0; v < Vocab; ++v) l_row[v] /= (sum_exp + 1e-12f);

            int y_tok = target_tokens[global_t];
            float student_logprob = std::log(l_row[y_tok] + 1e-12f);
            total_loss += -student_logprob / float(T);

            float advantage_scale = 1.0f;
            if (cached_teacher_lp != nullptr && mopd_kl_weight > 0.0f) {
                float mopd_adv = cached_teacher_lp[global_t] - student_logprob;
                advantage_scale += mopd_kl_weight * std::clamp(mopd_adv, -2.0f, 2.0f);
            }

            for (int v = 0; v < Vocab; ++v) {
                float ind = (v == y_tok) ? 1.0f : 0.0f;
                l_row[v] = advantage_scale * (l_row[v] - ind) / float(T);
            }
        }

        HIP_LAUNCH(kernel_gguf_backward_dx, dim3(div_ceil(nb_D, 32), cur_T), dim3(32, 1),
                   w_vocab_blocks, logits_chunk.data, dh_ptr, cur_T, Vocab, nb_D, is_q4_0, false);
        hipDeviceSynchronize();
    }
    return total_loss;
}

inline void compute_grpo_group_advantages(
    const float* group_rewards,
    float*       out_advantages,
    int num_groups,
    int G_group_size,
    float eps = 1e-5f
) {
    for (int grp = 0; grp < num_groups; ++grp) {
        const float* r = group_rewards + grp * G_group_size;
        float*       a = out_advantages + grp * G_group_size;
        float mean = 0.0f;
        for (int g = 0; g < G_group_size; ++g) mean += r[g];
        mean /= static_cast<float>(G_group_size);

        float var = 0.0f;
        for (int g = 0; g < G_group_size; ++g) {
            float diff = r[g] - mean;
            var += diff * diff;
        }
        float inv_std = 1.0f / std::sqrt(var / static_cast<float>(G_group_size) + eps);
        for (int g = 0; g < G_group_size; ++g) a[g] = (r[g] - mean) * inv_std;
    }
}

inline float compute_chunked_grpo_loss_and_backward(
    const float* h_final_norm,
    const void*  w_vocab_blocks,
    const int*   action_tokens,
    const int*   token_rollout_idx,
    const float* group_advantages,
    const float* old_logprobs,
    const float* ref_logprobs,
    float        eps_clip,
    float        beta_kl,
    float*       grad_h_final,
    int T, int D, int Vocab, int chunk_tokens = 4, bool is_q4_0 = true
) {
    const int nb_D = D / 32;
    DeviceBuffer<block_q8_1> q8_chunk(chunk_tokens * nb_D);
    DeviceBuffer<float>      logits_chunk(chunk_tokens * Vocab);
    float total_grpo_loss = 0.0f;

    for (int t0 = 0; t0 < T; t0 += chunk_tokens) {
        int cur_T = std::min(chunk_tokens, T - t0);
        const float* h_ptr = h_final_norm + t0 * D;
        float*      dh_ptr = grad_h_final + t0 * D;

        HIP_LAUNCH(kernel_quantize_fp32_to_q8_1, dim3(div_ceil(cur_T * nb_D, 64)), dim3(64),
                   h_ptr, q8_chunk.data, cur_T * nb_D);
        HIP_LAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(Vocab, 32), cur_T), dim3(32, 1),
                   w_vocab_blocks, q8_chunk.data, logits_chunk.data, cur_T, Vocab, nb_D, is_q4_0);
        hipDeviceSynchronize();

        for (int ct = 0; ct < cur_T; ++ct) {
            int global_t = t0 + ct;
            float* l_row = logits_chunk.data + ct * Vocab;
            float max_l = -1e30f;
            for (int v = 0; v < Vocab; ++v) if (l_row[v] > max_l) max_l = l_row[v];
            float sum_exp = 0.0f;
            for (int v = 0; v < Vocab; ++v) {
                l_row[v] = std::exp(l_row[v] - max_l);
                sum_exp += l_row[v];
            }
            for (int v = 0; v < Vocab; ++v) l_row[v] /= (sum_exp + 1e-12f);

            int   y_tok      = action_tokens[global_t];
            int   g_idx      = token_rollout_idx[global_t];
            float A_hat      = group_advantages[g_idx];
            float log_pi     = std::log(l_row[y_tok] + 1e-12f);
            float log_pi_old = old_logprobs[global_t];
            float log_pi_ref = ref_logprobs[global_t];

            float ratio      = std::exp(std::clamp(log_pi - log_pi_old, -10.0f, 10.0f));
            float clip_ratio = std::clamp(ratio, 1.0f - eps_clip, 1.0f + eps_clip);
            float surr1      = ratio * A_hat;
            float surr2      = clip_ratio * A_hat;
            bool  is_clipped = (surr2 < surr1);
            float pg_loss    = -std::min(surr1, surr2);

            float log_diff   = std::clamp(log_pi_ref - log_pi, -10.0f, 10.0f);
            float exp_diff   = std::exp(log_diff);
            float kl_loss    = exp_diff - log_diff - 1.0f;

            total_grpo_loss += (pg_loss + beta_kl * kl_loss) / static_cast<float>(T);

            float d_neg_logpi = ((is_clipped ? 0.0f : (-ratio * A_hat)) + beta_kl * (1.0f - exp_diff))
                                / static_cast<float>(T);
            for (int v = 0; v < Vocab; ++v) {
                float ind = (v == y_tok) ? 1.0f : 0.0f;
                l_row[v] = -d_neg_logpi * (l_row[v] - ind);
            }
        }

        HIP_LAUNCH(kernel_gguf_backward_dx, dim3(div_ceil(nb_D, 32), cur_T), dim3(32, 1),
                   w_vocab_blocks, logits_chunk.data, dh_ptr, cur_T, Vocab, nb_D, is_q4_0, false);
        hipDeviceSynchronize();
    }
    return total_grpo_loss;
}

inline bool verify_grpo_surrogate_and_kl_fd_gate(
    float& out_analytic_unclipped,
    float& out_fd_unclipped,
    float& out_analytic_clipped,
    float& out_fd_clipped
) {
    constexpr int T = 2, Vocab = 8;
    const int   action_tokens[T]     = { 2, 5 };
    const int   token_rollout_idx[T] = { 0, 1 };
    const float group_advantages[2]  = { 1.25f, -0.85f };
    const float old_logprobs[T]      = { -1.90f, -2.10f };
    const float ref_logprobs[T]      = { -2.05f, -1.95f };
    const float eps_clip             = 0.20f;
    const float beta_kl              = 0.08f;

    auto eval_grpo_loss_and_dlogits = [&](const std::vector<float>& logits_in, std::vector<float>& dlogits_out) -> float {
        float total_loss = 0.0f;
        dlogits_out.assign(T * Vocab, 0.0f);
        for (int t = 0; t < T; ++t) {
            const float* z_row = logits_in.data() + t * Vocab;
            float*       g_row = dlogits_out.data() + t * Vocab;
            float max_l = -1e30f;
            for (int v = 0; v < Vocab; ++v) if (z_row[v] > max_l) max_l = z_row[v];
            float sum_exp = 0.0f;
            float probs[Vocab];
            for (int v = 0; v < Vocab; ++v) {
                probs[v] = std::exp(z_row[v] - max_l);
                sum_exp += probs[v];
            }
            for (int v = 0; v < Vocab; ++v) probs[v] /= (sum_exp + 1e-12f);

            int   y_tok      = action_tokens[t];
            int   g_idx      = token_rollout_idx[t];
            float A_hat      = group_advantages[g_idx];
            float log_pi     = std::log(probs[y_tok] + 1e-12f);
            float log_pi_old = old_logprobs[t];
            float log_pi_ref = ref_logprobs[t];

            float ratio      = std::exp(std::clamp(log_pi - log_pi_old, -10.0f, 10.0f));
            float clip_ratio = std::clamp(ratio, 1.0f - eps_clip, 1.0f + eps_clip);
            float surr1      = ratio * A_hat;
            float surr2      = clip_ratio * A_hat;
            bool  is_clipped = (surr2 < surr1);
            float pg_loss    = -std::min(surr1, surr2);

            float log_diff   = std::clamp(log_pi_ref - log_pi, -10.0f, 10.0f);
            float exp_diff   = std::exp(log_diff);
            float kl_loss    = exp_diff - log_diff - 1.0f;

            total_loss += (pg_loss + beta_kl * kl_loss) / static_cast<float>(T);

            float d_neg_logpi = ((is_clipped ? 0.0f : (-ratio * A_hat)) + beta_kl * (1.0f - exp_diff))
                                / static_cast<float>(T);
            for (int v = 0; v < Vocab; ++v) {
                float ind = (v == y_tok) ? 1.0f : 0.0f;
                g_row[v] = -d_neg_logpi * (probs[v] - ind);
            }
        }
        return total_loss;
    };

    std::vector<float> logits(T * Vocab);
    for (int i = 0; i < T * Vocab; ++i) logits[i] = 0.25f * std::sin(0.37f * float(i + 1));

    std::vector<float> dlogits;
    eval_grpo_loss_and_dlogits(logits, dlogits);
    out_analytic_unclipped = dlogits[2];

    const float eps_fd = 5e-4f;
    float orig_z2 = logits[2];
    logits[2] = orig_z2 + eps_fd;
    float lp_unclip = eval_grpo_loss_and_dlogits(logits, dlogits);
    logits[2] = orig_z2 - eps_fd;
    float lm_unclip = eval_grpo_loss_and_dlogits(logits, dlogits);
    logits[2] = orig_z2;
    out_fd_unclipped = (lp_unclip - lm_unclip) / (2.0f * eps_fd);

    logits[2] = orig_z2 + 2.5f;
    eval_grpo_loss_and_dlogits(logits, dlogits);
    out_analytic_clipped = dlogits[2];

    float boosted_z2 = logits[2];
    logits[2] = boosted_z2 + eps_fd;
    float lp_clip = eval_grpo_loss_and_dlogits(logits, dlogits);
    logits[2] = boosted_z2 - eps_fd;
    float lm_clip = eval_grpo_loss_and_dlogits(logits, dlogits);
    logits[2] = orig_z2;
    out_fd_clipped = (lp_clip - lm_clip) / (2.0f * eps_fd);

    return (std::fabs(out_analytic_unclipped - out_fd_unclipped) < 1e-4f) &&
           (std::fabs(out_analytic_clipped   - out_fd_clipped)   < 1e-4f);
}
