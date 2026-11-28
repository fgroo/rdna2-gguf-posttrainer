// ---------------------------------------------------------------------------
// Model description
// The key/value model description: fields, aliases, parsing and the
// automatically extended layer schedule.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

// A1: Machine-Readable Served Model Description (parsed from `.model_desc` file)
struct ServedModelDescription {
    std::string model_name                = "qwen3_5_ling_swift_hybrid_moe_demo";
    std::string architecture_family       = "gdn_sparse_moe_hybrid";
    int         num_layers                = 2;
    int         d_model                   = 32;
    int         num_q_heads               = 4;
    int         num_kv_heads              = 2;
    int         head_dim                  = 8;
    int         ffn_hidden_dim            = 64;
    int         vocab_size                = 64;
    int         num_classes               = 3;
    int         full_attention_interval   = 4;
    int         attention_window_size     = 2048;
    std::string layer_type_schedule       = "GDN,GDN,GDN,ATTN_GQA";
    float       rope_theta                = 10000.0f;
    float       local_rope_theta          = 10000.0f;
    float       rope_partial_rotary_factor= 1.0f;
    int         moe_num_experts           = 512;
    int         moe_top_k                 = 8;
    int         lora_rank                 = 4;
    float       lora_alpha                = 8.0f;
    float       bce_pos_weight            = 50.0f;
    float       learning_rate             = 0.008f;
    float       max_grad_norm             = 1.0f;

    // A4: Per-tensor frozen precision knobs
    FrozenWeightDtype w_q_dtype           = FROZEN_Q8_0;
    FrozenWeightDtype w_k_dtype           = FROZEN_Q8_0;
    FrozenWeightDtype w_v_dtype           = FROZEN_Q8_0;
    FrozenWeightDtype w_o_dtype           = FROZEN_Q8_0;
    FrozenWeightDtype w_gate_dtype        = FROZEN_Q4_0;
    FrozenWeightDtype w_up_dtype          = FROZEN_Q4_0;
    FrozenWeightDtype w_down_dtype        = FROZEN_Q8_0;
    FrozenWeightDtype w_vocab_dtype       = FROZEN_Q8_0;
    FrozenWeightDtype w_expert_dtype      = FROZEN_Q4_0;

    static std::string trim_ws(const std::string& s) {
        size_t a = s.find_first_not_of(" \t\r\n\"'");
        if (a == std::string::npos) return "";
        size_t b = s.find_last_not_of(" \t\r\n\"'");
        return s.substr(a, b - a + 1);
    }

    std::vector<LayerScheduleType> get_parsed_schedule() const {
        std::vector<LayerScheduleType> out;
        std::stringstream ss(layer_type_schedule);
        std::string item;
        while (std::getline(ss, item, ',')) {
            std::string tok = trim_ws(item);
            if (tok == "ATTN_LOCAL" || tok == "local") out.push_back(LAYER_ATTN_LOCAL);
            else if (tok == "ATTN_GLOBAL" || tok == "global") out.push_back(LAYER_ATTN_GLOBAL);
            else if (tok == "GDN" || tok == "gdn") out.push_back(LAYER_GDN);
            else out.push_back(LAYER_ATTN_GQA);
        }
        while (int(out.size()) < num_layers) {
            int l = int(out.size());
            bool is_global = ((l + 1) % std::max(1, full_attention_interval)) == 0;
            if (architecture_family == "modernbert_encoder") {
                out.push_back(is_global ? LAYER_ATTN_GLOBAL : LAYER_ATTN_LOCAL);
            } else {
                out.push_back(is_global ? LAYER_ATTN_GQA : LAYER_GDN);
            }
        }
        return out;
    }

    bool parse_stream(std::istream& in) {
        std::string line;
        int parsed_keys = 0;
        bool explicit_lr = false;
        while (std::getline(in, line)) {
            size_t hash_pos = line.find('#');
            if (hash_pos != std::string::npos) line = line.substr(0, hash_pos);
            size_t eq_pos = line.find('=');
            if (eq_pos == std::string::npos) eq_pos = line.find(':');
            if (eq_pos == std::string::npos) continue;
            std::string k = trim_ws(line.substr(0, eq_pos));
            std::string v = trim_ws(line.substr(eq_pos + 1));
            if (k.empty() || v.empty()) continue;
            ++parsed_keys;

            if (k == "model_name" || k == "name" || k == "model_id" || k == "_name_or_path") model_name = v;
            else if (k == "architecture_family" || k == "model_type") architecture_family = v;
            else if (k == "num_layers" || k == "num_hidden_layers") num_layers = std::stoi(v);
            else if (k == "d_model" || k == "hidden_size") d_model = std::stoi(v);
            else if (k == "num_q_heads" || k == "num_attention_heads") num_q_heads = std::stoi(v);
            else if (k == "num_kv_heads" || k == "num_key_value_heads") num_kv_heads = std::stoi(v);
            else if (k == "head_dim") head_dim = std::stoi(v);
            else if (k == "ffn_hidden_dim" || k == "intermediate_size") ffn_hidden_dim = std::stoi(v);
            else if (k == "vocab_size") vocab_size = std::stoi(v);
            else if (k == "num_classes" || k == "num_labels") num_classes = std::stoi(v);
            else if (k == "full_attention_interval" || k == "global_attn_every_n_layers") full_attention_interval = std::stoi(v);
            else if (k == "attention_window_size" || k == "local_attention") attention_window_size = std::stoi(v);
            else if (k == "layer_type_schedule") layer_type_schedule = v;
            else if (k == "rope_theta") rope_theta = std::stof(v);
            else if (k == "local_rope_theta") local_rope_theta = std::stof(v);
            else if (k == "rope_partial_rotary_factor") rope_partial_rotary_factor = std::stof(v);
            else if (k == "moe_num_experts") moe_num_experts = std::stoi(v);
            else if (k == "moe_top_k") moe_top_k = std::stoi(v);
            else if (k == "lora_rank") lora_rank = std::stoi(v);
            else if (k == "lora_alpha") lora_alpha = std::stof(v);
            else if (k == "bce_pos_weight") bce_pos_weight = std::stof(v);
            else if (k == "learning_rate" || k == "base_lr") { learning_rate = std::stof(v); explicit_lr = true; }
            else if (k == "max_grad_norm") max_grad_norm = std::stof(v);
            else if (k == "w_q_dtype") w_q_dtype = parse_frozen_dtype_str(v);
            else if (k == "w_k_dtype") w_k_dtype = parse_frozen_dtype_str(v);
            else if (k == "w_v_dtype") w_v_dtype = parse_frozen_dtype_str(v);
            else if (k == "w_o_dtype") w_o_dtype = parse_frozen_dtype_str(v);
            else if (k == "w_gate_dtype") w_gate_dtype = parse_frozen_dtype_str(v);
            else if (k == "w_up_dtype") w_up_dtype = parse_frozen_dtype_str(v);
            else if (k == "w_down_dtype") w_down_dtype = parse_frozen_dtype_str(v);
            else if (k == "w_vocab_dtype") w_vocab_dtype = parse_frozen_dtype_str(v);
            else if (k == "w_expert_dtype") w_expert_dtype = parse_frozen_dtype_str(v);
        }
        // Automatic depth/width-calibrated learning rate if not explicitly specified in .model_desc
        if (!explicit_lr && (num_layers > 4 || d_model > 64)) {
            learning_rate = 0.008f * std::sqrt(32.0f / float(std::max(32, d_model)))
                                   * std::sqrt(2.0f / float(std::max(2, num_layers)));
        }
        return parsed_keys > 0;
    }

    bool load_from_file(const char* path) {
        std::ifstream f(path);
        if (!f.is_open()) return false;
        return parse_stream(f);
    }

    bool save_to_file(const char* path) const {
        FILE* fp = std::fopen(path, "w");
        if (!fp) return false;
        std::fprintf(fp, "# Auto-generated ServedModelDescription (A1)\n");
        std::fprintf(fp, "model_name = %s\n", model_name.c_str());
        std::fprintf(fp, "architecture_family = %s\n", architecture_family.c_str());
        std::fprintf(fp, "num_layers = %d\n", num_layers);
        std::fprintf(fp, "d_model = %d\n", d_model);
        std::fprintf(fp, "num_q_heads = %d\n", num_q_heads);
        std::fprintf(fp, "num_kv_heads = %d\n", num_kv_heads);
        std::fprintf(fp, "head_dim = %d\n", head_dim);
        std::fprintf(fp, "ffn_hidden_dim = %d\n", ffn_hidden_dim);
        std::fprintf(fp, "vocab_size = %d\n", vocab_size);
        std::fprintf(fp, "num_classes = %d\n", num_classes);
        std::fprintf(fp, "full_attention_interval = %d\n", full_attention_interval);
        std::fprintf(fp, "attention_window_size = %d\n", attention_window_size);
        std::fprintf(fp, "layer_type_schedule = %s\n", layer_type_schedule.c_str());
        std::fprintf(fp, "rope_theta = %.1f\n", rope_theta);
        std::fprintf(fp, "local_rope_theta = %.1f\n", local_rope_theta);
        std::fprintf(fp, "rope_partial_rotary_factor = %.2f\n", rope_partial_rotary_factor);
        std::fprintf(fp, "moe_num_experts = %d\n", moe_num_experts);
        std::fprintf(fp, "moe_top_k = %d\n", moe_top_k);
        std::fprintf(fp, "lora_rank = %d\n", lora_rank);
        std::fprintf(fp, "lora_alpha = %.2f\n", lora_alpha);
        std::fprintf(fp, "bce_pos_weight = %.2f\n", bce_pos_weight);
        std::fprintf(fp, "learning_rate = %.6f\n", learning_rate);
        std::fprintf(fp, "max_grad_norm = %.2f\n", max_grad_norm);
        std::fprintf(fp, "w_q_dtype = %s\n", frozen_dtype_name(w_q_dtype));
        std::fprintf(fp, "w_k_dtype = %s\n", frozen_dtype_name(w_k_dtype));
        std::fprintf(fp, "w_v_dtype = %s\n", frozen_dtype_name(w_v_dtype));
        std::fprintf(fp, "w_o_dtype = %s\n", frozen_dtype_name(w_o_dtype));
        std::fprintf(fp, "w_gate_dtype = %s\n", frozen_dtype_name(w_gate_dtype));
        std::fprintf(fp, "w_up_dtype = %s\n", frozen_dtype_name(w_up_dtype));
        std::fprintf(fp, "w_down_dtype = %s\n", frozen_dtype_name(w_down_dtype));
        std::fprintf(fp, "w_vocab_dtype = %s\n", frozen_dtype_name(w_vocab_dtype));
        std::fprintf(fp, "w_expert_dtype = %s\n", frozen_dtype_name(w_expert_dtype));
        std::fclose(fp);
        return true;
    }
};
