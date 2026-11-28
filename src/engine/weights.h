// ---------------------------------------------------------------------------
// Frozen weight storage
// Host and device weight matrices, per-layer bundles, LoRA parameters,
// the working tape and the staging struct that serves resident or
// streamed weights through one interface.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

// A4: Dual-Dtype (`Q4_0` or `Q8_0`) Host & Device Frozen GGUF Matrix Containers
struct HostFrozenGGUFMatrix {
    FrozenWeightDtype       dtype = FROZEN_Q4_0;
    std::vector<block_q4_0> q4;
    std::vector<block_q8_0> q8;
    // ROCm 10.1: hipHostRegister on sub-page-aligned heap chunks (adjacent
    // std::vector allocations share pages) corrupts DMA — weight streams
    // arrive as garbage. Use dedicated hipHostMalloc staging instead: always
    // pinned, page-aligned, never overlapping. (hipHostRegister removed.)
    mutable block_q8_0* q8_pinned = nullptr;
    mutable block_q4_0* q4_pinned = nullptr;

    void init_from_fp32(const float* src, int N, int K, FrozenWeightDtype dt) {
        dtype = dt;
        int nb = K / 32;
        if (dtype == FROZEN_Q8_0) {
            q8.resize(size_t(N) * nb);
            q4.clear();
            quantize_fp32_to_gguf_q8_0(src, q8.data(), N, K);
        } else {
            q4.resize(size_t(N) * nb);
            q8.clear();
            quantize_fp32_to_gguf_q4_0(src, q4.data(), N, K);
        }
    }

    // One-time pinned staging copy; falls back to the plain vector on failure.
    const void* pinned_blocks(size_t* out_bytes) const {
        if (dtype == FROZEN_Q8_0) {
            *out_bytes = q8.size() * sizeof(block_q8_0);
            if (q8.empty()) return nullptr;
            if (q8_pinned == nullptr) {
                void* p = nullptr;
                if (hipHostMalloc(&p, *out_bytes, hipHostMallocDefault) == hipSuccess) {
                    std::memcpy(p, q8.data(), *out_bytes);
                    q8_pinned = static_cast<block_q8_0*>(p);
                }
            }
            return q8_pinned ? static_cast<const void*>(q8_pinned)
                             : static_cast<const void*>(q8.data());
        }
        *out_bytes = q4.size() * sizeof(block_q4_0);
        if (q4.empty()) return nullptr;
        if (q4_pinned == nullptr) {
            void* p = nullptr;
            if (hipHostMalloc(&p, *out_bytes, hipHostMallocDefault) == hipSuccess) {
                std::memcpy(p, q4.data(), *out_bytes);
                q4_pinned = static_cast<block_q4_0*>(p);
            }
        }
        return q4_pinned ? static_cast<const void*>(q4_pinned)
                         : static_cast<const void*>(q4.data());
    }
};

struct DeviceFrozenGGUFMatrix {
    FrozenWeightDtype        dtype = FROZEN_Q4_0;
    DeviceBuffer<block_q4_0> d_q4;
    DeviceBuffer<block_q8_0> d_q8;
    bool view_backed = false;  // v1.5.2 Phase A: view into the resident slab

    void bind_view(void* pool_ptr, size_t num_blocks, FrozenWeightDtype dt) {
        dtype = dt;
        view_backed = true;
        if (dtype == FROZEN_Q8_0) {
            d_q8.set_view(pool_ptr, num_blocks);
            d_q4.release();
        } else {
            d_q4.set_view(pool_ptr, num_blocks);
            d_q8.release();
        }
    }

    void allocate(size_t num_blocks, FrozenWeightDtype dt) {
        if (view_backed) return;  // v1.5.2: resident-slab view, never realloc
        dtype = dt;
        if (dtype == FROZEN_Q8_0) {
            if (d_q8.count == num_blocks) {
                d_q4.release();
                return;
            }
            d_q8.allocate(num_blocks);
            d_q4.release();
        } else {
            if (d_q4.count == num_blocks) {
                d_q8.release();
                return;
            }
            d_q4.allocate(num_blocks);
            d_q8.release();
        }
    }

    size_t copy_from_host(const HostFrozenGGUFMatrix& h) {
        if (!view_backed) {
            size_t nb = (h.dtype == FROZEN_Q8_0) ? h.q8.size() : h.q4.size();
            allocate(nb, h.dtype);  // P1-f: unconditional allocate (releases+reallocates)
        }
        size_t bytes = 0;
        const void* pinned = h.pinned_blocks(&bytes);
        if (dtype == FROZEN_Q8_0) {
            hipMemcpy(d_q8.data, pinned, bytes, hipMemcpyHostToDevice);
            return bytes;
        } else {
            hipMemcpy(d_q4.data, pinned, bytes, hipMemcpyHostToDevice);
            return bytes;
        }
    }

    const void* ptr() const {
        return (dtype == FROZEN_Q8_0)
               ? static_cast<const void*>(d_q8.data)
               : static_cast<const void*>(d_q4.data);
    }

    bool is_q4_0() const { return dtype == FROZEN_Q4_0; }
};

struct HostGGUFLayerWeights {
    HostFrozenGGUFMatrix  w_q, w_k, w_v, w_o;
    HostFrozenGGUFMatrix  w_gate, w_up, w_down;
    std::vector<uint16_t> host_ple_table_fp16;
};

struct ResidentLoRALayerParams {
    DeviceBuffer<float> ple_gate_w, grad_ple_gate_w, m_ple_gate, v_ple_gate;
    DeviceBuffer<float> rms_attn_gamma, grad_rms_attn_gamma, m_rms_attn, v_rms_attn;
    DeviceBuffer<float> rms_ffn_gamma,  grad_rms_ffn_gamma,  m_rms_ffn,  v_rms_ffn;

    DeviceBuffer<float> q_A, q_B, grad_q_A, grad_q_B, m_qA, v_qA, m_qB, v_qB;
    DeviceBuffer<float> v_A, v_B, grad_v_A, grad_v_B, m_vA, v_vA, m_vB, v_vB;
    DeviceBuffer<float> down_A, down_B, grad_down_A, grad_down_B, m_dA, v_dA, m_dB, v_dB;
};

struct FP16LayerBoundaryCheckpoint {
    DeviceBuffer<uint16_t> x_in_fp16;
};

struct SingleLayerWorkingTape {
    DeviceBuffer<float> x_in_raw;
    DeviceBuffer<float> x_in;
    DeviceBuffer<float> inv_rms_attn;
    DeviceBuffer<float> x_norm_attn;
    DeviceBuffer<float> q_lora_H;
    DeviceBuffer<float> v_lora_H;
    DeviceBuffer<float> q_lin;
    DeviceBuffer<float> k_lin, v_lin;
    DeviceBuffer<float> q_rope;
    DeviceBuffer<float> k_rope;
    DeviceBuffer<float> attn_lse;
    DeviceBuffer<float> attn_out;
    DeviceBuffer<float> x_mid;
    DeviceBuffer<float> inv_rms_ffn;
    DeviceBuffer<float> x_norm_ffn;
    DeviceBuffer<float> ffn_gate;
    DeviceBuffer<float> ffn_up;
    DeviceBuffer<float> ffn_geglu;
    DeviceBuffer<float> down_lora_H;

    void allocate(int T, int D, int H_q, int H_kv, int M, int R) {
        int Dh = D / H_q;
        int D_kv = H_kv * Dh;
        x_in_raw.allocate(T * D);
        x_in.allocate(T * D);
        inv_rms_attn.allocate(T);
        x_norm_attn.allocate(T * D);
        q_lora_H.allocate(T * R);
        v_lora_H.allocate(T * R);
        q_lin.allocate(T * D);
        k_lin.allocate(T * D_kv);
        v_lin.allocate(T * D_kv);
        q_rope.allocate(T * D);
        k_rope.allocate(T * D_kv);
        attn_lse.allocate(T * H_q);
        attn_out.allocate(T * D);
        x_mid.allocate(T * D);
        inv_rms_ffn.allocate(T);
        x_norm_ffn.allocate(T * D);
        ffn_gate.allocate(T * M);
        ffn_up.allocate(T * M);
        ffn_geglu.allocate(T * M);
        down_lora_H.allocate(T * R);
    }
};

struct GPUWeightStreamStaging {
    DeviceFrozenGGUFMatrix d_w_q, d_w_k, d_w_v, d_w_o;
    DeviceFrozenGGUFMatrix d_w_gate, d_w_up, d_w_down;
    DeviceBuffer<uint16_t> d_ple_gathered_fp16;
    bool resident_weights = false;  // v1.5.2 Phase A: weights live in the slab
    std::vector<DeviceFrozenGGUFMatrix> res_layers;  // [layer * 7 + k] views
    // v1.5.4 (Phase C/Q5): double-buffered streaming. stream_layers[l*7+k]
    // are views into the 2-slot stage slab (slot = l & 1) with the SAME
    // per-tensor a256 offsets as the resident slab, so the mat_for swap is
    // invisible to kernel call sites (Q1 clean boundary). Filled ONLY by the
    // queue path; the suite keeps the legacy per-tensor staging below.
    std::vector<DeviceFrozenGGUFMatrix> stream_layers;
    DeviceBuffer<char> stage_slab;      // 2 * layer_bytes, hipMalloc'd once
    char*    h_packed = nullptr;        // host slab mirroring the a256 layout
    bool     h_packed_pinned = false;
    char*    h_bounce = nullptr;        // 2-slot pinned ring (pageable fallback)
    size_t   layer_stride = 0;
    int currently_loaded_layer = -1;

    DeviceFrozenGGUFMatrix& mat_for(int layer_idx, int k) {
        if (resident_weights) return res_layers[(size_t)layer_idx * 7 + (size_t)k];
        if (!stream_layers.empty()) return stream_layers[(size_t)layer_idx * 7 + (size_t)k];
        switch (k) {
            case 0: return d_w_q; case 1: return d_w_k; case 2: return d_w_v;
            case 3: return d_w_o; case 4: return d_w_gate; case 5: return d_w_up;
            default: return d_w_down;
        }
    }

    // v1.5.4: bind stream_layers to the stage slab. Block counts + dtypes
    // mirror the resident path exactly; strides are the same align256 sums.
    void bind_stream_slab(void* slab, int num_layers, size_t layer_bytes,
                          const size_t nblocks[7], const FrozenWeightDtype dts[7]) {
        layer_stride = layer_bytes;
        stage_slab.set_view(slab, 2 * layer_bytes);
        stream_layers.resize(size_t(num_layers) * 7);
        for (int l = 0; l < num_layers; ++l) {
            char* base = static_cast<char*>(slab) + size_t(l & 1) * layer_bytes;
            size_t off = 0;
            for (int k = 0; k < 7; ++k) {
                stream_layers[size_t(l) * 7 + size_t(k)].bind_view(base + off, nblocks[k], dts[k]);
                size_t bytes = nblocks[k] * (dts[k] == FROZEN_Q8_0 ? sizeof(block_q8_0)
                                                                   : sizeof(block_q4_0));
                off += (bytes + size_t(255)) & ~size_t(255);
            }
        }
    }

    size_t total_streamed_bytes = 0;

    // A1 & A4: Description-driven staging allocation with per-tensor FrozenWeightDtype
    void allocate(const ServedModelDescription& desc, int T) {
        int D    = desc.d_model;
        int Dh   = D / desc.num_q_heads;
        int D_kv = desc.num_kv_heads * Dh;
        int M    = desc.ffn_hidden_dim;
        int nb_D = D / 32;
        int nb_M = M / 32;
        d_w_q.allocate(size_t(D)    * nb_D, desc.w_q_dtype);
        d_w_k.allocate(size_t(D_kv) * nb_D, desc.w_k_dtype);
        d_w_v.allocate(size_t(D_kv) * nb_D, desc.w_v_dtype);
        d_w_o.allocate(size_t(D)    * nb_D, desc.w_o_dtype);
        d_w_gate.allocate(size_t(M) * nb_D, desc.w_gate_dtype);
        d_w_up.allocate(size_t(M)   * nb_D, desc.w_up_dtype);
        d_w_down.allocate(size_t(D) * nb_M, desc.w_down_dtype);
        d_ple_gathered_fp16.allocate(size_t(T) * D);
    }

    void stream_layer_and_gather_ple_to_gpu(
        int layer_idx,
        const HostGGUFLayerWeights& host_w,
        const int* host_token_ids,
        int T, int D
    ) {
        if (!resident_weights && currently_loaded_layer != layer_idx) {
            total_streamed_bytes += d_w_q.copy_from_host(host_w.w_q);
            total_streamed_bytes += d_w_k.copy_from_host(host_w.w_k);
            total_streamed_bytes += d_w_v.copy_from_host(host_w.w_v);
            total_streamed_bytes += d_w_o.copy_from_host(host_w.w_o);
            total_streamed_bytes += d_w_gate.copy_from_host(host_w.w_gate);
            total_streamed_bytes += d_w_up.copy_from_host(host_w.w_up);
            total_streamed_bytes += d_w_down.copy_from_host(host_w.w_down);
            currently_loaded_layer = layer_idx;
        }
        if (!host_w.host_ple_table_fp16.empty() && host_token_ids != nullptr) {
            // v1.5.1: gather rows on the HOST, then one H2D memcpy — the
            // buffer is plain device memory now (no host writes allowed).
            std::vector<uint16_t> gathered(size_t(T) * D);
            for (int t = 0; t < T; ++t) {
                int tok = host_token_ids[t];
                std::memcpy(
                    gathered.data() + size_t(t) * D,
                    host_w.host_ple_table_fp16.data() + size_t(tok) * D,
                    D * sizeof(uint16_t)
                );
            }
            hipMemcpy(d_ple_gathered_fp16.data, gathered.data(), gathered.size() * sizeof(uint16_t), hipMemcpyHostToDevice);
            total_streamed_bytes += T * D * sizeof(uint16_t);
        }
    }
};
