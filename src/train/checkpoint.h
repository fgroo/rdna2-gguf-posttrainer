// ---------------------------------------------------------------------------
// Checkpoints
// Trainable-state checkpoint save/load and rolling snapshot retention.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

/**
 * ============================================================================
 * SECTION 8.6: Full Training State Checkpointing (`save_checkpoint` /
 *              `load_checkpoint`), Rolling 2-Snapshot Retention & CLI Flags
 * ============================================================================
 * Saves only the trainable parameters (LoRA A/B, PLE gates, RMSNorm gammas,
 * classifier head w/b) + AdamW (m, v) optimizer states + step counter +
 * dataset position (`data_pos`) into a compact 64B-aligned `.rlora` file.
 */
struct TrainerCheckpointMeta {
    int32_t step       = 0;
    int32_t data_pos   = 0;
    int32_t num_layers = 0;
    int32_t d_model    = 0;
    int32_t d_kv       = 0;
    int32_t m_ffn      = 0;
    int32_t r_lora     = 0;
    int32_t c_cls      = 0;
};

inline bool save_checkpoint(
    const char* path,
    int step,
    int data_pos,
    int D_mod, int D_kv, int M_ffn, int R_lora, int C_cls,
    const std::vector<ResidentLoRALayerParams>& lora_layers,
    const DeviceBuffer<float>& final_rms_gamma,
    const DeviceBuffer<float>& m_final_rms,
    const DeviceBuffer<float>& v_final_rms,
    const DeviceBuffer<float>& w_cls,
    const DeviceBuffer<float>& m_cls,
    const DeviceBuffer<float>& v_cls,
    const DeviceBuffer<float>& b_cls,
    const DeviceBuffer<float>& m_b_cls,
    const DeviceBuffer<float>& v_b_cls
) {
    hipDeviceSynchronize();
    const int num_layers = static_cast<int>(lora_layers.size());
    TrainerCheckpointMeta meta{ step, data_pos, num_layers, D_mod, D_kv, M_ffn, R_lora, C_cls };

    // Keep string storage alive until dump_trained_weights_to_mmap_file completes
    std::vector<std::string> dynamic_names;
    dynamic_names.reserve(1 + 9 + size_t(num_layers) * 27);
    std::vector<TensorExportSlice> slices;
    slices.reserve(1 + 9 + size_t(num_layers) * 27);

    auto add_slice = [&](const std::string& name, uint64_t r, uint64_t c, const void* ptr, uint64_t bytes) {
        dynamic_names.push_back(name);
        slices.push_back({ dynamic_names.back().c_str(), 0u, r, c, ptr, bytes });
    };

    // 1. Save step counter, data_pos, and dimension fingerprint
    add_slice("__ckpt_meta__", sizeof(TrainerCheckpointMeta) / sizeof(int32_t), 1, &meta, sizeof(TrainerCheckpointMeta));

    // 2. Save Classifier Head & Final RMSNorm + AdamW m/v states
    add_slice("w_cls",           C_cls, D_mod, w_cls.data,           w_cls.bytes());
    add_slice("m_cls",           C_cls, D_mod, m_cls.data,           m_cls.bytes());
    add_slice("v_cls",           C_cls, D_mod, v_cls.data,           v_cls.bytes());
    add_slice("b_cls",           C_cls, 1,     b_cls.data,           b_cls.bytes());
    add_slice("m_b_cls",         C_cls, 1,     m_b_cls.data,         m_b_cls.bytes());
    add_slice("v_b_cls",         C_cls, 1,     v_b_cls.data,         v_b_cls.bytes());
    add_slice("final_rms_gamma", D_mod, 1,     final_rms_gamma.data, final_rms_gamma.bytes());
    add_slice("m_final_rms",     D_mod, 1,     m_final_rms.data,     m_final_rms.bytes());
    add_slice("v_final_rms",     D_mod, 1,     v_final_rms.data,     v_final_rms.bytes());

    // 3. Save Per-Layer Trainable Tensors + AdamW m/v states
    for (int l = 0; l < num_layers; ++l) {
        const auto& p = lora_layers[l];
        std::string pre = "L" + std::to_string(l) + ".";
        add_slice(pre + "ple_gate",   D_mod,  1,      p.ple_gate_w.data,     p.ple_gate_w.bytes());
        add_slice(pre + "m_ple_gate", D_mod,  1,      p.m_ple_gate.data,     p.m_ple_gate.bytes());
        add_slice(pre + "v_ple_gate", D_mod,  1,      p.v_ple_gate.data,     p.v_ple_gate.bytes());

        add_slice(pre + "rms_attn",   D_mod,  1,      p.rms_attn_gamma.data, p.rms_attn_gamma.bytes());
        add_slice(pre + "m_rms_attn", D_mod,  1,      p.m_rms_attn.data,     p.m_rms_attn.bytes());
        add_slice(pre + "v_rms_attn", D_mod,  1,      p.v_rms_attn.data,     p.v_rms_attn.bytes());

        add_slice(pre + "rms_ffn",    D_mod,  1,      p.rms_ffn_gamma.data,  p.rms_ffn_gamma.bytes());
        add_slice(pre + "m_rms_ffn",  D_mod,  1,      p.m_rms_ffn.data,      p.m_rms_ffn.bytes());
        add_slice(pre + "v_rms_ffn",  D_mod,  1,      p.v_rms_ffn.data,      p.v_rms_ffn.bytes());

        add_slice(pre + "q_A",        R_lora, D_mod,  p.q_A.data,            p.q_A.bytes());
        add_slice(pre + "m_qA",       R_lora, D_mod,  p.m_qA.data,           p.m_qA.bytes());
        add_slice(pre + "v_qA",       R_lora, D_mod,  p.v_qA.data,           p.v_qA.bytes());
        add_slice(pre + "q_B",        D_mod,  R_lora, p.q_B.data,            p.q_B.bytes());
        add_slice(pre + "m_qB",       D_mod,  R_lora, p.m_qB.data,           p.m_qB.bytes());
        add_slice(pre + "v_qB",       D_mod,  R_lora, p.v_qB.data,           p.v_qB.bytes());

        add_slice(pre + "v_A",        R_lora, D_mod,  p.v_A.data,            p.v_A.bytes());
        add_slice(pre + "m_vA",       R_lora, D_mod,  p.m_vA.data,           p.m_vA.bytes());
        add_slice(pre + "v_vA",       R_lora, D_mod,  p.v_vA.data,           p.v_vA.bytes());
        add_slice(pre + "v_B",        D_kv,   R_lora, p.v_B.data,            p.v_B.bytes());
        add_slice(pre + "m_vB",       D_kv,   R_lora, p.m_vB.data,           p.m_vB.bytes());
        add_slice(pre + "v_vB",       D_kv,   R_lora, p.v_vB.data,           p.v_vB.bytes());

        add_slice(pre + "down_A",     R_lora, M_ffn,  p.down_A.data,         p.down_A.bytes());
        add_slice(pre + "m_dA",       R_lora, M_ffn,  p.m_dA.data,           p.m_dA.bytes());
        add_slice(pre + "v_dA",       R_lora, M_ffn,  p.v_dA.data,           p.v_dA.bytes());
        add_slice(pre + "down_B",     D_mod,  R_lora, p.down_B.data,         p.down_B.bytes());
        add_slice(pre + "m_dB",       D_mod,  R_lora, p.m_dB.data,           p.m_dB.bytes());
        add_slice(pre + "v_dB",       D_mod,  R_lora, p.v_dB.data,           p.v_dB.bytes());
    }

    return dump_trained_weights_to_mmap_file(path, slices);
}

inline bool load_checkpoint(
    const char* path,
    int& out_step,
    int& out_data_pos,
    int expected_D_mod, int expected_D_kv, int expected_M_ffn, int expected_R_lora, int expected_C_cls,
    std::vector<ResidentLoRALayerParams>& lora_layers,
    DeviceBuffer<float>& final_rms_gamma,
    DeviceBuffer<float>& m_final_rms,
    DeviceBuffer<float>& v_final_rms,
    DeviceBuffer<float>& w_cls,
    DeviceBuffer<float>& m_cls,
    DeviceBuffer<float>& v_cls,
    DeviceBuffer<float>& b_cls,
    DeviceBuffer<float>& m_b_cls,
    DeviceBuffer<float>& v_b_cls
) {
    MMapWeightReader reader;
    if (!reader.open(path)) return false;

    uint64_t meta_bytes = 0;
    const auto* meta_ptr = static_cast<const TrainerCheckpointMeta*>(
        reader.get_tensor_ptr("__ckpt_meta__", &meta_bytes)
    );
    if (!meta_ptr || meta_bytes != sizeof(TrainerCheckpointMeta)) return false;
    if (meta_ptr->num_layers != static_cast<int32_t>(lora_layers.size()) ||
        meta_ptr->d_model    != expected_D_mod ||
        meta_ptr->d_kv       != expected_D_kv  ||
        meta_ptr->m_ffn      != expected_M_ffn ||
        meta_ptr->r_lora     != expected_R_lora ||
        meta_ptr->c_cls      != expected_C_cls) {
        return false;
    }

    out_step     = meta_ptr->step;
    out_data_pos = meta_ptr->data_pos;

    hipDeviceSynchronize();
    auto load_buf = [&](const std::string& name, DeviceBuffer<float>& dst) -> bool {
        uint64_t nbytes = 0;
        const void* src = reader.get_tensor_ptr(name.c_str(), &nbytes);
        if (!src || nbytes != dst.bytes()) return false;
        std::memcpy(dst.data, src, nbytes);
        return true;
    };

    if (!load_buf("w_cls", w_cls) || !load_buf("m_cls", m_cls) || !load_buf("v_cls", v_cls) ||
        !load_buf("b_cls", b_cls) || !load_buf("m_b_cls", m_b_cls) || !load_buf("v_b_cls", v_b_cls) ||
        !load_buf("final_rms_gamma", final_rms_gamma) ||
        !load_buf("m_final_rms", m_final_rms) || !load_buf("v_final_rms", v_final_rms)) {
        return false;
    }

    for (size_t l = 0; l < lora_layers.size(); ++l) {
        auto& p = lora_layers[l];
        std::string pre = "L" + std::to_string(l) + ".";
        if (!load_buf(pre + "ple_gate",   p.ple_gate_w)     ||
            !load_buf(pre + "m_ple_gate", p.m_ple_gate)     ||
            !load_buf(pre + "v_ple_gate", p.v_ple_gate)     ||
            !load_buf(pre + "rms_attn",   p.rms_attn_gamma) ||
            !load_buf(pre + "m_rms_attn", p.m_rms_attn)     ||
            !load_buf(pre + "v_rms_attn", p.v_rms_attn)     ||
            !load_buf(pre + "rms_ffn",    p.rms_ffn_gamma)  ||
            !load_buf(pre + "m_rms_ffn",  p.m_rms_ffn)      ||
            !load_buf(pre + "v_rms_ffn",  p.v_rms_ffn)      ||
            !load_buf(pre + "q_A",        p.q_A)            ||
            !load_buf(pre + "m_qA",       p.m_qA)           ||
            !load_buf(pre + "v_qA",       p.v_qA)           ||
            !load_buf(pre + "q_B",        p.q_B)            ||
            !load_buf(pre + "m_qB",       p.m_qB)           ||
            !load_buf(pre + "v_qB",       p.v_qB)           ||
            !load_buf(pre + "v_A",        p.v_A)            ||
            !load_buf(pre + "m_vA",       p.m_vA)           ||
            !load_buf(pre + "v_vA",       p.v_vA)           ||
            !load_buf(pre + "v_B",        p.v_B)            ||
            !load_buf(pre + "m_vB",       p.m_vB)           ||
            !load_buf(pre + "v_vB",       p.v_vB)           ||
            !load_buf(pre + "down_A",     p.down_A)         ||
            !load_buf(pre + "m_dA",       p.m_dA)           ||
            !load_buf(pre + "v_dA",       p.v_dA)           ||
            !load_buf(pre + "down_B",     p.down_B)         ||
            !load_buf(pre + "m_dB",       p.m_dB)           ||
            !load_buf(pre + "v_dB",       p.v_dB)) {
            return false;
        }
    }
    return true;
}

struct RollingCheckpointManager {
    std::string              file_prefix = "trainer_ckpt_step";
    int                      ckpt_every  = 4;
    int                      keep_last   = 2;
    std::vector<std::string> active_snapshots;

    std::string format_path(int step) const {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "%s_%04d.rlora", file_prefix.c_str(), step);
        return std::string(buf);
    }

    bool maybe_save(
        int step, int data_pos,
        int D_mod, int D_kv, int M_ffn, int R_lora, int C_cls,
        const std::vector<ResidentLoRALayerParams>& lora_layers,
        const DeviceBuffer<float>& final_rms_gamma,
        const DeviceBuffer<float>& m_final_rms,
        const DeviceBuffer<float>& v_final_rms,
        const DeviceBuffer<float>& w_cls,
        const DeviceBuffer<float>& m_cls,
        const DeviceBuffer<float>& v_cls,
        const DeviceBuffer<float>& b_cls,
        const DeviceBuffer<float>& m_b_cls,
        const DeviceBuffer<float>& v_b_cls
    ) {
        if (ckpt_every <= 0 || (step % ckpt_every) != 0) return false;
        std::string path = format_path(step);
        if (!save_checkpoint(
                path.c_str(), step, data_pos, D_mod, D_kv, M_ffn, R_lora, C_cls,
                lora_layers, final_rms_gamma, m_final_rms, v_final_rms,
                w_cls, m_cls, v_cls, b_cls, m_b_cls, v_b_cls)) {
            return false;
        }
        // Avoid duplicate entry if overwriting same step
        if (std::find(active_snapshots.begin(), active_snapshots.end(), path) == active_snapshots.end()) {
            active_snapshots.push_back(path);
        }
        while (keep_last > 0 && static_cast<int>(active_snapshots.size()) > keep_last) {
            std::remove(active_snapshots.front().c_str());
            active_snapshots.erase(active_snapshots.begin());
        }
        return true;
    }

    static bool file_exists(const std::string& p) {
        FILE* fp = std::fopen(p.c_str(), "rb");
        if (!fp) return false;
        std::fclose(fp);
        return true;
    }
};
