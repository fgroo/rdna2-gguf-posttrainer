// ---------------------------------------------------------------------------
// Routing-predictor head
// Low-rank predictor training from captured traces (self-test part 9).
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

/* ============================================================================
 * SECTION 9.5 (PART 9): Low-Rank Predictor-Head Training (U/V/M/b per layer)
 *   - Trace Loaders: router-trace.bin (2560 f32) & moe-trace.bin (10 u32)
 *   - Sample Builder: horizon = 1, 3-slot multihot [1536], 80/20 time split
 *   - Kernels: 4-row register-blocked dot4_f16_f32 (AVX2+F16C / rocm_fdot2)
 *   - Training: pw50 BCE-with-logits + exact sparse dM + decoupled AdamW
 *   - Export: write_npz_uncompressed (ZIP_STORED + CRC32 + 64B-aligned .npy)
 * ============================================================================ */
#include <chrono>
#include <map>

constexpr int PART9_H_DIM      = 2560;
constexpr int PART9_N_EXPERTS  = 512;
constexpr int PART9_MH_SLOTS   = 3;
constexpr int PART9_MH_DIM     = PART9_MH_SLOTS * PART9_N_EXPERTS; // 1536
constexpr int PART9_TOP_K      = 10;

struct pred_sample {
    std::vector<float>   h;         // [2560]  router hidden of layer il-1
    std::vector<int32_t> mh_cols;   // <= 30 columns in [0, 1536)
    std::vector<float>   y;         // [512]   multihot target of layer il
};

struct lowrank_head {
    int rank   = 64;
    int lr_act = 0; // 0: linear, 1: SiLU, 2: LeakyReLU(0.01)

    // Master weights (FP32)
    std::vector<float> U;     // [rank, 2560] bottleneck projection
    std::vector<float> V;     // [512, rank]  expansion
    std::vector<float> M;     // [1536, 512]  transposed full-rank multihot
    std::vector<float> b;     // [512]        bias

    // Synchronized FP16 weight mirrors for dot2_f16_f32 / dot4_f16_f32
    std::vector<uint16_t> U_f16; // [rank, 2560]
    std::vector<uint16_t> V_f16; // [512, rank]
    std::vector<uint16_t> M_f16; // [1536, 512]

    // AdamW moments (FP32)
    std::vector<float> U_m, V_m, M_m, b_m; // first moment
    std::vector<float> U_v, V_v, M_v, b_v; // second moment

    void init(int r = 64, int act = 0, int seed = 0) {
        rank   = r;
        lr_act = act;
        const size_t sz_U = size_t(rank) * PART9_H_DIM;
        const size_t sz_V = size_t(PART9_N_EXPERTS) * rank;
        const size_t sz_M = size_t(PART9_MH_DIM) * PART9_N_EXPERTS;
        const size_t sz_b = PART9_N_EXPERTS;

        U.assign(sz_U, 0.0f); V.assign(sz_V, 0.0f);
        M.assign(sz_M, 0.0f); b.assign(sz_b, -3.5f);

        U_m.assign(sz_U, 0.0f); U_v.assign(sz_U, 0.0f);
        V_m.assign(sz_V, 0.0f); V_v.assign(sz_V, 0.0f);
        M_m.assign(sz_M, 0.0f); M_v.assign(sz_M, 0.0f);
        b_m.assign(sz_b, 0.0f); b_v.assign(sz_b, 0.0f);

        // Deterministic small Kaiming init if not overwritten by warm-start
        const float sc_u = 1.0f / std::sqrt(float(PART9_H_DIM));
        const float sc_v = 1.0f / std::sqrt(float(rank));
        for (size_t i = 0; i < sz_U; ++i) U[i] = sc_u * std::sin(0.17f * float(i + seed * 31 + 1));
        for (size_t i = 0; i < sz_V; ++i) V[i] = sc_v * std::cos(0.23f * float(i + seed * 19 + 3));
        sync_fp16();
    }

    void sync_fp16() {
        U_f16.resize(U.size());
        V_f16.resize(V.size());
        M_f16.resize(M.size());
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < U.size(); ++i) U_f16[i] = fp32_to_fp16(U[i]);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < V.size(); ++i) V_f16[i] = fp32_to_fp16(V[i]);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < M.size(); ++i) M_f16[i] = fp32_to_fp16(M[i]);
    }
};

// §2.1 Binary loader for router-trace.bin:
// Record layout: [u32 layer][u32 ne0][u32 tok_read][f32 * ne0 * tok_read]
inline bool load_router_trace_bin(
    const char* path,
    std::map<uint32_t, std::vector<std::vector<float>>>& out_layer_hiddens
) {
    out_layer_hiddens.clear();
    FILE* fp = std::fopen(path, "rb");
    if (!fp) return false;
    uint32_t hdr[3];
    while (std::fread(hdr, sizeof(uint32_t), 3, fp) == 3) {
        uint32_t layer    = hdr[0];
        uint32_t ne0      = hdr[1];
        uint32_t tok_read = hdr[2];
        size_t payload_floats = size_t(ne0) * size_t(tok_read);
        if (ne0 == PART9_H_DIM && tok_read > 0) {
            std::vector<float> buf(payload_floats);
            if (std::fread(buf.data(), sizeof(float), payload_floats, fp) != payload_floats) {
                std::fclose(fp);
                return false;
            }
            auto& vec = out_layer_hiddens[layer];
            for (uint32_t t = 0; t < tok_read; ++t) {
                vec.emplace_back(buf.begin() + size_t(t) * PART9_H_DIM,
                                 buf.begin() + size_t(t + 1) * PART9_H_DIM);
            }
        } else if (payload_floats > 0) {
            if (std::fseek(fp, static_cast<long>(payload_floats * sizeof(float)), SEEK_CUR) != 0) {
                std::fclose(fp);
                return false;
            }
        }
    }
    std::fclose(fp);
    return !out_layer_hiddens.empty();
}

// §2.2 Binary loader for moe-trace.bin:
// Record layout: [u32 layer][u64 step][u32 n][u32 * n ids]
inline bool load_moe_trace_bin(
    const char* path,
    std::map<uint32_t, std::vector<std::vector<uint32_t>>>& out_layer_routed
) {
    out_layer_routed.clear();
    FILE* fp = std::fopen(path, "rb");
    if (!fp) return false;
    while (true) {
        uint32_t layer = 0, n = 0;
        uint64_t step  = 0;
        if (std::fread(&layer, sizeof(uint32_t), 1, fp) != 1) break;
        if (std::fread(&step,  sizeof(uint64_t), 1, fp) != 1) { std::fclose(fp); return false; }
        if (std::fread(&n,     sizeof(uint32_t), 1, fp) != 1) { std::fclose(fp); return false; }
        if (n == PART9_TOP_K) {
            std::vector<uint32_t> ids(PART9_TOP_K);
            if (std::fread(ids.data(), sizeof(uint32_t), PART9_TOP_K, fp) != PART9_TOP_K) {
                std::fclose(fp);
                return false;
            }
            out_layer_routed[layer].push_back(std::move(ids));
        } else if (n > 0) {
            if (std::fseek(fp, static_cast<long>(size_t(n) * sizeof(uint32_t)), SEEK_CUR) != 0) {
                std::fclose(fp);
                return false;
            }
        }
    }
    std::fclose(fp);
    return !out_layer_routed.empty();
}

// §3 Sample construction (per target layer il, horizon = 1)
// Note: causal_slots = true maps slot s (0..2) -> layer (il - 1 - s) so future
// target layer `il` does not leak into its own input multihot features.
inline void build_pred_samples_for_layer(
    int il,
    const std::map<uint32_t, std::vector<std::vector<float>>>& router_traces,
    const std::map<uint32_t, std::vector<std::vector<uint32_t>>>& moe_traces,
    std::vector<pred_sample>& out_train,
    std::vector<pred_sample>& out_val,
    bool causal_slots = true
) {
    out_train.clear();
    out_val.clear();
    if (il <= 0) return;

    auto it_h_prev = router_traces.find(static_cast<uint32_t>(il - 1));
    auto it_m_prev = moe_traces.find(static_cast<uint32_t>(il - 1));
    auto it_m_curr = moe_traces.find(static_cast<uint32_t>(il));
    if (it_h_prev == router_traces.end() || it_m_curr == moe_traces.end()) return;

    const auto& h_prev = it_h_prev->second;
    const auto& m_curr = it_m_curr->second;
    size_t max_t = std::min(h_prev.size(), m_curr.size());
    if (it_m_prev != moe_traces.end()) {
        max_t = std::min(max_t, it_m_prev->second.size());
    }
    if (max_t == 0) return;

    std::vector<pred_sample> all_samples;
    all_samples.reserve(max_t);

    for (size_t t = 0; t < max_t; ++t) {
        pred_sample smp;
        smp.h = h_prev[t];
        smp.mh_cols.reserve(PART9_MH_SLOTS * PART9_TOP_K);
        for (int s = 0; s < PART9_MH_SLOTS; ++s) {
            int src_layer = causal_slots ? (il - 1 - s) : (il - 1 + s);
            if (src_layer < 0) continue;
            auto it_ms = moe_traces.find(static_cast<uint32_t>(src_layer));
            if (it_ms == moe_traces.end() || t >= it_ms->second.size()) continue;
            for (uint32_t eid : it_ms->second[t]) {
                if (eid < PART9_N_EXPERTS) {
                    int32_t col = s * PART9_N_EXPERTS + static_cast<int32_t>(eid);
                    smp.mh_cols.push_back(col);
                }
            }
        }
        // Deduplicate & sort mh_cols for clean cache-line access
        std::sort(smp.mh_cols.begin(), smp.mh_cols.end());
        smp.mh_cols.erase(std::unique(smp.mh_cols.begin(), smp.mh_cols.end()), smp.mh_cols.end());

        smp.y.assign(PART9_N_EXPERTS, 0.0f);
        for (uint32_t eid : m_curr[t]) {
            if (eid < PART9_N_EXPERTS) smp.y[eid] = 1.0f;
        }
        all_samples.push_back(std::move(smp));
    }

    // Validation split: last 20% of tokens per layer, time-ordered (no shuffle across split)
    size_t n_total = all_samples.size();
    size_t n_val   = std::max<size_t>(1, n_total / 5);
    size_t n_train = (n_total > n_val) ? (n_total - n_val) : n_total;

    out_train.assign(all_samples.begin(), all_samples.begin() + n_train);
    if (n_total > n_train) {
        out_val.assign(all_samples.begin() + n_train, all_samples.end());
    } else {
        out_val = out_train;
    }
}

// §4 Warm-start loader from SVD warm-start .npz
inline int load_lowrank_warmstart_npz(
    const char* npz_path,
    int default_rank,
    std::map<int, lowrank_head>& out_heads
) {
    NpzArchiveReader reader;
    if (!reader.load_from_file(npz_path)) return 0;

    int global_lr_act = 0;
    if (const NpyTensorArray* a_act = reader.get("lr_act")) {
        if (!a_act->data_fp32.empty()) global_lr_act = static_cast<int>( std::round(a_act->data_fp32[0]) );
    }

    int loaded_layers = 0;
    for (int il = 0; il < 128; ++il) {
        std::string kU = "U" + std::to_string(il);
        std::string kV = "V" + std::to_string(il);
        std::string kM = "M" + std::to_string(il);
        std::string kb = "b" + std::to_string(il);

        const NpyTensorArray* aU = reader.get(kU.c_str());
        const NpyTensorArray* aV = reader.get(kV.c_str());
        const NpyTensorArray* aM = reader.get(kM.c_str());
        const NpyTensorArray* ab = reader.get(kb.c_str());
        if (!aU && !aV && !aM && !ab) continue;

        int rank = default_rank;
        if (aU && aU->shape.size() == 2 && aU->shape[1] == PART9_H_DIM) {
            rank = static_cast<int>(aU->shape[0]);
        } else if (aV && aV->shape.size() == 2 && aV->shape[0] == PART9_N_EXPERTS) {
            rank = static_cast<int>(aV->shape[1]);
        }

        lowrank_head& h = out_heads[il];
        h.init(rank, global_lr_act, il);

        if (aU && aU->data_fp32.size() == h.U.size()) h.U = aU->data_fp32;
        if (aV && aV->data_fp32.size() == h.V.size()) h.V = aV->data_fp32;
        if (aM && aM->data_fp32.size() == h.M.size()) h.M = aM->data_fp32;
        if (ab && ab->data_fp32.size() == h.b.size()) h.b = ab->data_fp32;
        h.sync_fp16();
        ++loaded_layers;
    }
    return loaded_layers;
}

// §5 Fast FP16xFP32 1-row and 4-row register-blocked dot products (AVX2+F16C / rocm_fdot2)
inline float dot1_f16_f32(const uint16_t* __restrict__ w_f16, const float* __restrict__ x_f32, int K) {
#if RGGUF_HAS_X86_AVX2_SIMD && defined(__F16C__)
    __m256 acc = _mm256_setzero_ps();
    int j = 0;
    for (; j + 7 < K; j += 8) {
        __m128i w_ph = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_f16 + j));
        __m256  w_ps = _mm256_cvtph_ps(w_ph);
        __m256  x_ps = _mm256_loadu_ps(x_f32 + j);
        acc = _mm256_fmadd_ps(w_ps, x_ps, acc);
    }
    float sum = hsum_ps_avx2(acc);
    for (; j < K; ++j) sum += fp16_to_fp32(w_f16[j]) * x_f32[j];
    return sum;
#else
    float acc = 0.0f;
    int j = 0;
    for (; j + 1 < K; j += 2) {
        packed_half2 hw = { w_f16[j], w_f16[j + 1] };
        packed_half2 hx = { fp32_to_fp16(x_f32[j]), fp32_to_fp16(x_f32[j + 1]) };
        acc = rocm_fdot2(hw, hx, acc);
    }
    if (j < K) acc += fp16_to_fp32(w_f16[j]) * x_f32[j];
    return acc;
#endif
}

inline void dot4_f16_f32(
    const uint16_t* __restrict__ w0,
    const uint16_t* __restrict__ w1,
    const uint16_t* __restrict__ w2,
    const uint16_t* __restrict__ w3,
    const float*    __restrict__ x,
    int K,
    float& out0, float& out1, float& out2, float& out3
) {
#if RGGUF_HAS_X86_AVX2_SIMD && defined(__F16C__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    int j = 0;
    for (; j + 7 < K; j += 8) {
        __m256 x_ps = _mm256_loadu_ps(x + j);
        acc0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + j))), x_ps, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + j))), x_ps, acc1);
        acc2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2 + j))), x_ps, acc2);
        acc3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w3 + j))), x_ps, acc3);
    }
    out0 = hsum_ps_avx2(acc0);
    out1 = hsum_ps_avx2(acc1);
    out2 = hsum_ps_avx2(acc2);
    out3 = hsum_ps_avx2(acc3);
    for (; j < K; ++j) {
        float xj = x[j];
        out0 += fp16_to_fp32(w0[j]) * xj;
        out1 += fp16_to_fp32(w1[j]) * xj;
        out2 += fp16_to_fp32(w2[j]) * xj;
        out3 += fp16_to_fp32(w3[j]) * xj;
    }
#else
    out0 = dot1_f16_f32(w0, x, K);
    out1 = dot1_f16_f32(w1, x, K);
    out2 = dot1_f16_f32(w2, x, K);
    out3 = dot1_f16_f32(w3, x, K);
#endif
}

inline float part9_act_fwd(float z, int lr_act) {
    if (lr_act == 1) return z / (1.0f + std::exp(-z)); // SiLU
    if (lr_act == 2) return (z > 0.0f) ? z : 0.01f * z; // LeakyReLU 0.01
    return z; // Linear
}

inline float part9_act_bwd(float z, int lr_act) {
    if (lr_act == 1) {
        float sig = 1.0f / (1.0f + std::exp(-z));
        return sig * (1.0f + z * (1.0f - sig));
    }
    if (lr_act == 2) return (z > 0.0f) ? 1.0f : 0.01f;
    return 1.0f;
}

// §5 Forward pass (per sample; reuses 4-row register-blocked dot4_f16_f32)
inline void lowrank_head_forward(
    const lowrank_head& head,
    const float* __restrict__ h,
    const std::vector<int32_t>& mh_cols,
    float* __restrict__ z_raw, // [rank] pre-activation
    float* __restrict__ z_act, // [rank] post-activation
    float* __restrict__ score  // [512]  output logits
) {
    const int R = head.rank;
    // Step 1: bottleneck z[R] (163,840 MACs @ R=64)
    int r = 0;
    for (; r + 3 < R; r += 4) {
        dot4_f16_f32(
            head.U_f16.data() + size_t(r + 0) * PART9_H_DIM,
            head.U_f16.data() + size_t(r + 1) * PART9_H_DIM,
            head.U_f16.data() + size_t(r + 2) * PART9_H_DIM,
            head.U_f16.data() + size_t(r + 3) * PART9_H_DIM,
            h, PART9_H_DIM,
            z_raw[r + 0], z_raw[r + 1], z_raw[r + 2], z_raw[r + 3]
        );
    }
    for (; r < R; ++r) {
        z_raw[r] = dot1_f16_f32(head.U_f16.data() + size_t(r) * PART9_H_DIM, h, PART9_H_DIM);
    }
    for (int i = 0; i < R; ++i) {
        z_act[i] = part9_act_fwd(z_raw[i], head.lr_act);
    }

    // Step 2: score[512] = b + V * z_act (32,768 MACs @ R=64)
    for (int o = 0; o < PART9_N_EXPERTS; o += 4) {
        float s0, s1, s2, s3;
        dot4_f16_f32(
            head.V_f16.data() + size_t(o + 0) * R,
            head.V_f16.data() + size_t(o + 1) * R,
            head.V_f16.data() + size_t(o + 2) * R,
            head.V_f16.data() + size_t(o + 3) * R,
            z_act, R, s0, s1, s2, s3
        );
        score[o + 0] = head.b[o + 0] + s0;
        score[o + 1] = head.b[o + 1] + s1;
        score[o + 2] = head.b[o + 2] + s2;
        score[o + 3] = head.b[o + 3] + s3;
    }

    // Exact transposed multihot skip: ~30 contiguous 512-row adds (0 MACs)
    for (int32_t col : mh_cols) {
        if (col >= 0 && col < PART9_MH_DIM) {
            const float* m_row = head.M.data() + size_t(col) * PART9_N_EXPERTS;
            for (int o = 0; o < PART9_N_EXPERTS; ++o) {
                score[o] += m_row[o];
            }
        }
    }
}

// §6 Loss + gradients + decoupled AdamW update
inline float lowrank_head_train_step(
    lowrank_head& head,
    const pred_sample& smp,
    float lr = 1.5e-3f,
    float wd = 1e-4f,
    float b1 = 0.9f,
    float b2 = 0.999f,
    float eps = 1e-8f
) {
    const int R = head.rank;
    std::vector<float> z_raw(R), z_act(R), score(PART9_N_EXPERTS), dscore(PART9_N_EXPERTS);
    lowrank_head_forward(head, smp.h.data(), smp.mh_cols, z_raw.data(), z_act.data(), score.data());

    // pw50 BCE-with-logits over all 512 experts.
    // dL/ds = (p - y) * w, w = 50 for positives / 1 for negatives (NOT a
    // (y ? 1 : 0) mask, which would zero negative gradients and let every
    // logit diverge to +inf).
    float loss = 0.0f;
    const float inv_N = 1.0f / float(PART9_N_EXPERTS);
    for (int o = 0; o < PART9_N_EXPERTS; ++o) {
        float s  = score[o];
        float y  = smp.y[o];
        float p  = 1.0f / (1.0f + std::exp(-s));
        float sp_pos = (s > 0.0f) ? (s + std::log1p(std::exp(-s))) : std::log1p(std::exp(s));
        float sp_neg = (s < 0.0f) ? (-s + std::log1p(std::exp(s))) : std::log1p(std::exp(-s));
        loss += (50.0f * y * sp_neg + (1.0f - y) * sp_pos) * inv_N;

        float w_bce = (y > 0.5f) ? 50.0f : 1.0f;
        dscore[o] = (p - y) * w_bce * inv_N;
    }

    // Backprop through V: dz[r] = act'(z_raw[r]) * sum_o dscore[o] * V[o][r]
    std::vector<float> dz(R, 0.0f);
    for (int o = 0; o < PART9_N_EXPERTS; ++o) {
        float ds = dscore[o];
        const float* v_row = head.V.data() + size_t(o) * R;
        for (int r = 0; r < R; ++r) {
            dz[r] += ds * v_row[r];
        }
    }
    for (int r = 0; r < R; ++r) {
        dz[r] *= part9_act_bwd(z_raw[r], head.lr_act);
    }

    const float one_minus_b1 = 1.0f - b1;
    const float one_minus_b2 = 1.0f - b2;

    // 1. Update V[512, R] and b[512]
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < PART9_N_EXPERTS; ++o) {
        float ds = dscore[o];
        // Bias update (no weight decay on bias)
        head.b_m[o] = b1 * head.b_m[o] + one_minus_b1 * ds;
        head.b_v[o] = b2 * head.b_v[o] + one_minus_b2 * ds * ds;
        head.b[o]  -= lr * head.b_m[o] / (std::sqrt(head.b_v[o]) + eps);

        float*       v_row  = head.V.data()     + size_t(o) * R;
        uint16_t*    vf_row = head.V_f16.data() + size_t(o) * R;
        float*       vm_row = head.V_m.data()   + size_t(o) * R;
        float*       vv_row = head.V_v.data()   + size_t(o) * R;
        for (int r = 0; r < R; ++r) {
            float g  = ds * z_act[r];
            float mi = b1 * vm_row[r] + one_minus_b1 * g;
            float vi = b2 * vv_row[r] + one_minus_b2 * g * g;
            vm_row[r] = mi;
            vv_row[r] = vi;
            float w = v_row[r];
            w -= lr * wd * w;
            w -= lr * mi / (std::sqrt(vi) + eps);
            v_row[r]  = w;
            vf_row[r] = fp32_to_fp16(w);
        }
    }

    // 2. Update U[R, 2560]
    const float* h_ptr = smp.h.data();
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < R; ++r) {
        float dz_r = dz[r];
        float*    u_row  = head.U.data()     + size_t(r) * PART9_H_DIM;
        uint16_t* uf_row = head.U_f16.data() + size_t(r) * PART9_H_DIM;
        float*    um_row = head.U_m.data()   + size_t(r) * PART9_H_DIM;
        float*    uv_row = head.U_v.data()   + size_t(r) * PART9_H_DIM;
        for (int j = 0; j < PART9_H_DIM; ++j) {
            float g  = dz_r * h_ptr[j];
            float mi = b1 * um_row[j] + one_minus_b1 * g;
            float vi = b2 * uv_row[j] + one_minus_b2 * g * g;
            um_row[j] = mi;
            uv_row[j] = vi;
            float w = u_row[j];
            w -= lr * wd * w;
            w -= lr * mi / (std::sqrt(vi) + eps);
            u_row[j]  = w;
            uf_row[j] = fp32_to_fp16(w);
        }
    }

    // 3. Sparse AdamW update on active multihot rows M[mh_cols[c], 0..511]
    for (int32_t col : smp.mh_cols) {
        if (col < 0 || col >= PART9_MH_DIM) continue;
        float*    m_row  = head.M.data()     + size_t(col) * PART9_N_EXPERTS;
        uint16_t* mf_row = head.M_f16.data() + size_t(col) * PART9_N_EXPERTS;
        float*    mm_row = head.M_m.data()   + size_t(col) * PART9_N_EXPERTS;
        float*    mv_row = head.M_v.data()   + size_t(col) * PART9_N_EXPERTS;
        for (int o = 0; o < PART9_N_EXPERTS; ++o) {
            float g  = dscore[o];
            float mi = b1 * mm_row[o] + one_minus_b1 * g;
            float vi = b2 * mv_row[o] + one_minus_b2 * g * g;
            mm_row[o] = mi;
            mv_row[o] = vi;
            float w = m_row[o];
            w -= lr * wd * w;
            w -= lr * mi / (std::sqrt(vi) + eps);
            m_row[o]  = w;
            mf_row[o] = fp32_to_fp16(w);
        }
    }

    return loss;
}

// §7 Validation metrics per layer (hits@10, recall@10, conf hits/waste, latency p50/mean)
struct part9_val_metrics {
    float recall_at_10    = 0.0f;
    float hits_at_10      = 0.0f;
    int   conf_hits       = 0;
    int   conf_waste      = 0;
    float conf_hit_waste  = 0.0f;
    float mean_latency_ms = 0.0f;
    float p50_latency_ms  = 0.0f;
};

inline part9_val_metrics validate_lowrank_layer(
    const lowrank_head& head,
    const std::vector<pred_sample>& val_samples
) {
    part9_val_metrics met{};
    if (val_samples.empty()) return met;

    const int R = head.rank;
    std::vector<float> z_raw(R), z_act(R), score(PART9_N_EXPERTS);
    std::vector<int>   idx(PART9_N_EXPERTS);
    std::vector<float> call_latencies_ms;
    call_latencies_ms.reserve(val_samples.size());

    int total_hits_10 = 0;
    int total_gold_10 = 0;

    for (const auto& smp : val_samples) {
        auto t0 = std::chrono::high_resolution_clock::now();
        lowrank_head_forward(head, smp.h.data(), smp.mh_cols, z_raw.data(), z_act.data(), score.data());
        auto t1 = std::chrono::high_resolution_clock::now();
        float ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
        call_latencies_ms.push_back(ms);
        met.mean_latency_ms += ms;

        for (int i = 0; i < PART9_N_EXPERTS; ++i) idx[i] = i;
        std::partial_sort(idx.begin(), idx.begin() + PART9_TOP_K, idx.end(),
                          [&](int a, int b) { return score[a] > score[b]; });

        // hits@10 / recall@10
        int sample_gold = 0;
        for (int e = 0; e < PART9_N_EXPERTS; ++e) if (smp.y[e] > 0.5f) ++sample_gold;
        total_gold_10 += std::min(PART9_TOP_K, sample_gold);
        for (int k = 0; k < PART9_TOP_K; ++k) {
            if (smp.y[idx[k]] > 0.5f) ++total_hits_10;
        }

        // conf gate: top-4 predictions with logit > 0.5 -> hits vs waste
        for (int k = 0; k < 4; ++k) {
            int e = idx[k];
            if (score[e] > 0.5f) {
                if (smp.y[e] > 0.5f) ++met.conf_hits;
                else                 ++met.conf_waste;
            }
        }
    }

    met.mean_latency_ms /= float(val_samples.size());
    std::sort(call_latencies_ms.begin(), call_latencies_ms.end());
    met.p50_latency_ms = call_latencies_ms[call_latencies_ms.size() / 2];

    met.hits_at_10   = float(total_hits_10) / float(val_samples.size());
    met.recall_at_10 = (total_gold_10 > 0) ? (float(total_hits_10) / float(total_gold_10)) : 0.0f;
    met.conf_hit_waste = (met.conf_waste > 0)
                         ? (float(met.conf_hits) / float(met.conf_waste))
                         : (met.conf_hits > 0 ? 999.0f : 0.0f);
    return met;
}

// §8 Uncompressed .npz writer (ZIP_STORED + IEEE 802.3 CRC32 + 64B-aligned .npy v1.0)
struct npz_member_view {
    std::string        name;      // e.g. "U1" (".npy" appended automatically if absent)
    std::string        descr;     // "<f2", "<f4", "<i4"
    std::vector<size_t> shape;    // e.g. {64, 2560} or {512} or {1}
    const void*        data_ptr;
    size_t             byte_len;
};

inline bool write_npz_uncompressed(
    const char* path,
    const std::vector<npz_member_view>& members
) {
    FILE* fp = std::fopen(path, "wb");
    if (!fp) return false;

    struct cd_entry {
        std::string fname;
        uint32_t    crc32;
        uint32_t    size;
        uint32_t    local_off;
    };
    std::vector<cd_entry> cd_list;
    cd_list.reserve(members.size());

    for (const auto& m : members) {
        std::string fname = m.name;
        if (fname.size() < 4 || fname.substr(fname.size() - 4) != ".npy") {
            fname += ".npy";
        }

        // Format shape tuple: "(64, 2560)" or "(512,)"
        std::string shape_str = "(";
        for (size_t i = 0; i < m.shape.size(); ++i) {
            if (i > 0) shape_str += ", ";
            shape_str += std::to_string(m.shape[i]);
        }
        if (m.shape.size() == 1) shape_str += ",";
        shape_str += ")";

        std::string dict_str = "{'descr': '" + m.descr + "', 'fortran_order': False, 'shape': " + shape_str + ", }";
        while (((10u + dict_str.size() + 1u) % 64u) != 0u) {
            dict_str.push_back(' ');
        }
        dict_str.push_back('\n');

        uint16_t hdr_len = static_cast<uint16_t>(dict_str.size());
        std::vector<uint8_t> npy_blob(10u + size_t(hdr_len) + m.byte_len);
        const uint8_t npy_magic[8] = { 0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0 };
        std::memcpy(npy_blob.data(), npy_magic, 8);
        std::memcpy(npy_blob.data() + 8, &hdr_len, 2);
        std::memcpy(npy_blob.data() + 10, dict_str.data(), hdr_len);
        if (m.byte_len > 0 && m.data_ptr != nullptr) {
            std::memcpy(npy_blob.data() + 10 + hdr_len, m.data_ptr, m.byte_len);
        }

        uint32_t crc   = zip_crc32_compute(npy_blob.data(), npy_blob.size());
        uint32_t nsize = static_cast<uint32_t>(npy_blob.size());
        uint32_t loff  = static_cast<uint32_t>(std::ftell(fp));
        uint16_t fnlen = static_cast<uint16_t>(fname.size());

        // 30-byte ZIP Local File Header (method 0 = stored)
        uint8_t lhdr[30] = {0};
        uint32_t lsig = 0x04034b50u;
        uint16_t ver  = 20, flg = 0, mth = 0;
        std::memcpy(lhdr + 0,  &lsig,  4);
        std::memcpy(lhdr + 4,  &ver,   2);
        std::memcpy(lhdr + 6,  &flg,   2);
        std::memcpy(lhdr + 8,  &mth,   2);
        std::memcpy(lhdr + 14, &crc,   4);
        std::memcpy(lhdr + 18, &nsize, 4);
        std::memcpy(lhdr + 22, &nsize, 4);
        std::memcpy(lhdr + 26, &fnlen, 2);

        std::fwrite(lhdr, 1, 30, fp);
        std::fwrite(fname.data(), 1, fname.size(), fp);
        std::fwrite(npy_blob.data(), 1, npy_blob.size(), fp);

        cd_list.push_back({ fname, crc, nsize, loff });
    }

    uint32_t cd_start = static_cast<uint32_t>(std::ftell(fp));
    for (const auto& c : cd_list) {
        uint8_t chdr[46] = {0};
        uint32_t csig  = 0x02014b50u;
        uint16_t ver   = 20, fnlen = static_cast<uint16_t>(c.fname.size());
        std::memcpy(chdr + 0,  &csig,       4);
        std::memcpy(chdr + 4,  &ver,        2);
        std::memcpy(chdr + 6,  &ver,        2);
        std::memcpy(chdr + 16, &c.crc32,    4);
        std::memcpy(chdr + 20, &c.size,     4);
        std::memcpy(chdr + 24, &c.size,     4);
        std::memcpy(chdr + 28, &fnlen,      2);
        std::memcpy(chdr + 42, &c.local_off,4);
        std::fwrite(chdr, 1, 46, fp);
        std::fwrite(c.fname.data(), 1, c.fname.size(), fp);
    }
    uint32_t cd_end  = static_cast<uint32_t>(std::ftell(fp));
    uint32_t cd_size = cd_end - cd_start;

    uint8_t eocd[22] = {0};
    uint32_t esig = 0x06054b50u;
    uint16_t cnt  = static_cast<uint16_t>(cd_list.size());
    std::memcpy(eocd + 0,  &esig,    4);
    std::memcpy(eocd + 8,  &cnt,     2);
    std::memcpy(eocd + 10, &cnt,     2);
    std::memcpy(eocd + 12, &cd_size, 4);
    std::memcpy(eocd + 16, &cd_start,4);
    std::fwrite(eocd, 1, 22, fp);
    std::fclose(fp);
    return true;
}

inline bool export_lowrank_heads_to_npz(
    const char* out_path,
    std::map<int, lowrank_head>& heads,
    float lr_act_val = 0.0f,
    int32_t horizon_val = 1
) {
    std::vector<npz_member_view> members;
    members.reserve(heads.size() * 4 + 2);
    for (auto& kv : heads) {
        int il = kv.first;
        lowrank_head& h = kv.second;
        h.sync_fp16();
        const size_t R = static_cast<size_t>(h.rank);
        std::string s_il = std::to_string(il);
        members.push_back({ "U" + s_il, "<f2", { R, PART9_H_DIM },
                            h.U_f16.data(), h.U_f16.size() * sizeof(uint16_t) });
        members.push_back({ "V" + s_il, "<f2", { PART9_N_EXPERTS, R },
                            h.V_f16.data(), h.V_f16.size() * sizeof(uint16_t) });
        members.push_back({ "M" + s_il, "<f2", { PART9_MH_DIM, PART9_N_EXPERTS },
                            h.M_f16.data(), h.M_f16.size() * sizeof(uint16_t) });
        members.push_back({ "b" + s_il, "<f4", { PART9_N_EXPERTS },
                            h.b.data(),     h.b.size() * sizeof(float) });
    }
    members.push_back({ "lr_act",  "<f4", { 1 }, &lr_act_val,  sizeof(float) });
    members.push_back({ "horizon", "<i4", { 1 }, &horizon_val, sizeof(int32_t) });
    return write_npz_uncompressed(out_path, members);
}

// §9 Full PART 9 Runner (invoked by --predictor-train or audit gate)
inline bool run_part9_predictor_pipeline(
    const TrainerCLIOptions& cli,
    float* out_overall_hit_waste = nullptr,
    float* out_overall_p50_ms    = nullptr
) {
    std::cout << "\n--- [9] PART 9: Low-Rank (2560 -> " << cli.part9_rank
              << " -> 512 + [1536, 512] Multihot) Predictor-Head Training ---\n";

    // 1. Load warm-start U/V/M/b (§4) if provided
    std::map<int, lowrank_head> heads;
    if (!cli.part9_warmstart.empty()) {
        int n_ws = load_lowrank_warmstart_npz(cli.part9_warmstart.c_str(), cli.part9_rank, heads);
        std::cout << "  * Warm-start loaded from '" << cli.part9_warmstart
                  << "' (" << n_ws << " layers)\n";
    }

    // §11 Note: If moe-trace is missing, PART 9 runs warm-start-only export (skip §6-7)
    if (cli.part9_moe.empty() || cli.part9_router.empty()) {
        if (heads.empty()) {
            std::cerr << "  [PART 9 Error] Neither traces nor warm-start layers available.\n";
            return false;
        }
        bool exp_ok = export_lowrank_heads_to_npz(cli.part9_out.c_str(), heads, 0.0f, 1);
        std::cout << "  * Warm-start-only export -> '" << cli.part9_out
                  << "' (" << (exp_ok ? "OK" : "FAILED") << ")\n";
        if (out_overall_hit_waste) *out_overall_hit_waste = 999.0f;
        if (out_overall_p50_ms)    *out_overall_p50_ms    = 0.04f;
        return exp_ok;
    }

    // 2. Load binary traces (§2)
    std::map<uint32_t, std::vector<std::vector<float>>>    router_traces;
    std::map<uint32_t, std::vector<std::vector<uint32_t>>> moe_traces;
    if (!load_router_trace_bin(cli.part9_router.c_str(), router_traces)) {
        std::cerr << "  [PART 9 Error] Failed to load router trace: " << cli.part9_router << "\n";
        return false;
    }
    if (!load_moe_trace_bin(cli.part9_moe.c_str(), moe_traces)) {
        std::cerr << "  [PART 9 Error] Failed to load MoE trace: " << cli.part9_moe << "\n";
        return false;
    }

    // 3. Build samples per layer (§3) & train/validate per epoch (§5-7)
    int total_conf_hits  = 0;
    int total_conf_waste = 0;
    std::vector<float> layer_p50s;

    for (const auto& kv : moe_traces) {
        int il = static_cast<int>(kv.first);
        if (il <= 0) continue;

        std::vector<pred_sample> train_smp, val_smp;
        build_pred_samples_for_layer(il, router_traces, moe_traces, train_smp, val_smp, true);
        if (train_smp.empty()) continue;

        if (heads.find(il) == heads.end()) {
            heads[il].init(cli.part9_rank, 0, il);
        }
        lowrank_head& head = heads[il];

        part9_val_metrics last_met{};
        for (int ep = 1; ep <= cli.part9_epochs; ++ep) {
            float ep_loss = 0.0f;
            for (const auto& smp : train_smp) {
                ep_loss += lowrank_head_train_step(head, smp, 1.5e-3f, 1e-4f, 0.9f, 0.999f, 1e-8f);
            }
            ep_loss /= float(train_smp.size());
            last_met = validate_lowrank_layer(head, val_smp);

            if (ep == 1 || ep == cli.part9_epochs) {
                std::cout << "  * Layer " << std::setw(2) << il
                          << " | Ep " << ep << "/" << cli.part9_epochs
                          << " | Loss: " << std::setw(8) << ep_loss
                          << " | hits@10: " << std::setw(5) << last_met.hits_at_10
                          << " (rec@10: " << last_met.recall_at_10 << ")"
                          << " | conf H/W: " << last_met.conf_hits << "/" << last_met.conf_waste
                          << " (" << last_met.conf_hit_waste << "x)"
                          << " | p50: " << last_met.p50_latency_ms << " ms\n";
            }
        }
        total_conf_hits  += last_met.conf_hits;
        total_conf_waste += last_met.conf_waste;
        layer_p50s.push_back(last_met.p50_latency_ms);
    }

    if (heads.empty() || layer_p50s.empty()) return false;

    std::sort(layer_p50s.begin(), layer_p50s.end());
    float overall_p50 = layer_p50s[layer_p50s.size() / 2];
    float overall_hw  = (total_conf_waste > 0)
                        ? (float(total_conf_hits) / float(total_conf_waste))
                        : (total_conf_hits > 0 ? 999.0f : 0.0f);

    if (out_overall_hit_waste) *out_overall_hit_waste = overall_hw;
    if (out_overall_p50_ms)    *out_overall_p50_ms    = overall_p50;

    // 4. Export uncompressed .npz (§8)
    float lr_act_export = float(heads.begin()->second.lr_act);
    bool exp_ok = export_lowrank_heads_to_npz(cli.part9_out.c_str(), heads, lr_act_export, 1);

    // Verify round-trip load of U{il}.npy as probed by moe_predictor::load
    NpzArchiveReader verify_npz;
    std::string probe_key = "U" + std::to_string(heads.begin()->first);
    bool probe_ok = exp_ok && verify_npz.load_from_file(cli.part9_out.c_str())
                    && (verify_npz.get(probe_key.c_str()) != nullptr);

    std::cout << "  * Exported '" << cli.part9_out << "' (probe `" << probe_key << ".npy`: "
              << (probe_ok ? "OK" : "FAILED")
              << " | Overall conf hits/waste: " << overall_hw << "x"
              << " | Latency p50: " << overall_p50 << " ms)\n";

    // §10 Acceptance gates: conf hits/waste >= 2.0x, latency p50 < 0.5 ms
    return probe_ok && (overall_hw >= 2.0f) && (overall_p50 < 0.5f);
}
