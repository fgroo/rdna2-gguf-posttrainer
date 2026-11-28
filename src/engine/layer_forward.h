// ---------------------------------------------------------------------------
// Single transformer layer
// Forward pass of one encoder layer over the working tape.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

inline void forward_single_transformer_layer(
    const float*                   x_in_ptr,
    float*                         x_out_ptr,
    SingleLayerWorkingTape&        t,
    const ResidentLoRALayerParams& p,
    const GPUWeightStreamStaging&  gpu_staging,
    const int*                     cu_seqlens,
    DeviceBuffer<block_q8_1>&      q8_act_D,
    DeviceBuffer<block_q8_1>&      q8_act_M,
    DeviceBuffer<float>&           tmp_proj,
    int B_seq, int S_len, int T_tot, int D_mod, int H_q, int H_kv, int M_ffn, int R_lora,
    float alpha_scale, bool is_causal, float rope_theta = 10000.0f, int attn_window_size = 0
) {
    const int Dh   = D_mod / H_q;
    const int D_kv = H_kv * Dh;
    const int nb_D = D_mod / 32;
    const int nb_M = M_ffn / 32;
    const int total_q_rope_pairs  = T_tot * H_q  * (Dh / 2);
    const int total_kv_rope_pairs = T_tot * H_kv * (Dh / 2);

    if (t.x_in_raw.data != x_in_ptr) {
        HIP_LAUNCH(kernel_vector_copy, dim3(div_ceil(T_tot * D_mod, 64)), dim3(64),
                   t.x_in_raw.data, x_in_ptr, T_tot * D_mod);
    }

    HIP_LAUNCH(kernel_ple_gated_inject_forward, dim3(div_ceil(T_tot * D_mod, 64)), dim3(64),
               t.x_in_raw.data, gpu_staging.d_ple_gathered_fp16.data, p.ple_gate_w.data,
               t.x_in.data, T_tot, D_mod);

    HIP_LAUNCH(kernel_rmsnorm_forward, dim3(div_ceil(T_tot, 64)), dim3(64),
               t.x_in.data, p.rms_attn_gamma.data, t.x_norm_attn.data, t.inv_rms_attn.data,
               T_tot, D_mod, 1e-5f);

    HIP_LAUNCH(kernel_quantize_fp32_to_q8_1, dim3(div_ceil(T_tot * nb_D, 64)), dim3(64),
               t.x_norm_attn.data, q8_act_D.data, T_tot * nb_D);

    HIP_LAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(D_mod, 32), T_tot), dim3(32, 1),
               gpu_staging.d_w_q.ptr(), q8_act_D.data, t.q_lin.data, T_tot, D_mod, nb_D, gpu_staging.d_w_q.is_q4_0());
    if (alpha_scale != 0.0f) {
        HIP_LAUNCH(kernel_lora_forward_fdot2, dim3(1, T_tot), dim3(64, 1),
                   t.x_norm_attn.data, p.q_A.data, p.q_B.data, t.q_lora_H.data, t.q_lin.data,
                   T_tot, D_mod, D_mod, R_lora, alpha_scale);
    }

    HIP_LAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(D_kv, 32), T_tot), dim3(32, 1),
               gpu_staging.d_w_k.ptr(), q8_act_D.data, t.k_lin.data, T_tot, D_kv, nb_D, gpu_staging.d_w_k.is_q4_0());

    HIP_LAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(D_kv, 32), T_tot), dim3(32, 1),
               gpu_staging.d_w_v.ptr(), q8_act_D.data, t.v_lin.data, T_tot, D_kv, nb_D, gpu_staging.d_w_v.is_q4_0());
    if (alpha_scale != 0.0f) {
        HIP_LAUNCH(kernel_lora_forward_fdot2, dim3(1, T_tot), dim3(64, 1),
                   t.x_norm_attn.data, p.v_A.data, p.v_B.data, t.v_lora_H.data, t.v_lin.data,
                   T_tot, D_mod, D_kv, R_lora, alpha_scale);
    }

    HIP_LAUNCH(kernel_rope_forward, dim3(div_ceil(total_q_rope_pairs, 64)), dim3(64),
               t.q_lin.data, t.q_rope.data, cu_seqlens, T_tot, B_seq, S_len, H_q, Dh, rope_theta);
    HIP_LAUNCH(kernel_rope_forward, dim3(div_ceil(total_kv_rope_pairs, 64)), dim3(64),
               t.k_lin.data, t.k_rope.data, cu_seqlens, T_tot, B_seq, S_len, H_kv, Dh, rope_theta);

    // Enforces ATTN_LOCAL windowing when attn_window_size > 0
    HIP_LAUNCH(kernel_flash_attention_windowed_forward, dim3(div_ceil(T_tot * H_q, 64)), dim3(64),
               t.q_rope.data, t.k_rope.data, t.v_lin.data, cu_seqlens,
               t.attn_lse.data, t.attn_out.data,
               T_tot, B_seq, S_len, H_q, H_kv, Dh, is_causal, attn_window_size);

    HIP_LAUNCH(kernel_quantize_fp32_to_q8_1, dim3(div_ceil(T_tot * nb_D, 64)), dim3(64),
               t.attn_out.data, q8_act_D.data, T_tot * nb_D);
    HIP_LAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(D_mod, 32), T_tot), dim3(32, 1),
               gpu_staging.d_w_o.ptr(), q8_act_D.data, tmp_proj.data, T_tot, D_mod, nb_D, gpu_staging.d_w_o.is_q4_0());
    HIP_LAUNCH(kernel_vector_add, dim3(div_ceil(T_tot * D_mod, 64)), dim3(64),
               t.x_mid.data, t.x_in.data, tmp_proj.data, T_tot * D_mod);

    HIP_LAUNCH(kernel_rmsnorm_forward, dim3(div_ceil(T_tot, 64)), dim3(64),
               t.x_mid.data, p.rms_ffn_gamma.data, t.x_norm_ffn.data, t.inv_rms_ffn.data,
               T_tot, D_mod, 1e-5f);

    HIP_LAUNCH(kernel_quantize_fp32_to_q8_1, dim3(div_ceil(T_tot * nb_D, 64)), dim3(64),
               t.x_norm_ffn.data, q8_act_D.data, T_tot * nb_D);
    HIP_LAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(M_ffn, 32), T_tot), dim3(32, 1),
               gpu_staging.d_w_gate.ptr(), q8_act_D.data, t.ffn_gate.data, T_tot, M_ffn, nb_D, gpu_staging.d_w_gate.is_q4_0());
    HIP_LAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(M_ffn, 32), T_tot), dim3(32, 1),
               gpu_staging.d_w_up.ptr(), q8_act_D.data, t.ffn_up.data, T_tot, M_ffn, nb_D, gpu_staging.d_w_up.is_q4_0());

    HIP_LAUNCH(kernel_geglu_forward, dim3(div_ceil(T_tot * M_ffn, 64)), dim3(64),
               t.ffn_gate.data, t.ffn_up.data, t.ffn_geglu.data, T_tot * M_ffn);

    HIP_LAUNCH(kernel_quantize_fp32_to_q8_1, dim3(div_ceil(T_tot * nb_M, 64)), dim3(64),
               t.ffn_geglu.data, q8_act_M.data, T_tot * nb_M);
    HIP_LAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(D_mod, 32), T_tot), dim3(32, 1),
               gpu_staging.d_w_down.ptr(), q8_act_M.data, tmp_proj.data, T_tot, D_mod, nb_M, gpu_staging.d_w_down.is_q4_0());
    if (alpha_scale != 0.0f) {
        HIP_LAUNCH(kernel_lora_forward_fdot2, dim3(1, T_tot), dim3(64, 1),
                   t.ffn_geglu.data, p.down_A.data, p.down_B.data, t.down_lora_H.data, tmp_proj.data,
                   T_tot, M_ffn, D_mod, R_lora, alpha_scale);
    }
    HIP_LAUNCH(kernel_vector_add, dim3(div_ceil(T_tot * D_mod, 64)), dim3(64),
               x_out_ptr, t.x_mid.data, tmp_proj.data, T_tot * D_mod);
}
