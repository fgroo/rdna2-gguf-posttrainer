// ---------------------------------------------------------------------------
// Token data, version 1
// Writer and reader of the legacy token-id dataset.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

struct TokenIdBridgeBatch {
    uint32_t           num_sequences = 0;
    uint32_t           total_tokens  = 0;
    uint32_t           vocab_size    = 0;
    std::vector<int>   cu_seqlens;
    std::vector<int>   input_token_ids;
    std::vector<int>   target_token_ids;
    std::vector<float> teacher_logprobs;
};

inline bool save_token_id_bridge_file(const char* path, const TokenIdBridgeBatch& batch) {
    FILE* fp = std::fopen(path, "wb");
    if (!fp) return false;
    RTokBinHeader hdr{};
    std::memcpy(hdr.magic, "RTOK", 4);
    hdr.version        = 1;
    hdr.num_sequences  = batch.num_sequences;
    hdr.total_tokens   = batch.total_tokens;
    hdr.vocab_size     = batch.vocab_size;
    hdr.has_teacher_lp = batch.teacher_logprobs.empty() ? 0u : 1u;

    std::fwrite(&hdr, sizeof(RTokBinHeader), 1, fp);
    std::fwrite(batch.cu_seqlens.data(), sizeof(int32_t), batch.num_sequences + 1, fp);
    std::fwrite(batch.input_token_ids.data(), sizeof(int32_t), batch.total_tokens, fp);
    std::fwrite(batch.target_token_ids.data(), sizeof(int32_t), batch.total_tokens, fp);
    if (hdr.has_teacher_lp) {
        std::fwrite(batch.teacher_logprobs.data(), sizeof(float), batch.total_tokens, fp);
    }
    std::fclose(fp);
    return true;
}

inline bool load_token_id_bridge_file(const char* path, TokenIdBridgeBatch& out) {
    FILE* fp = std::fopen(path, "rb");
    if (!fp) return false;
    RTokBinHeader hdr{};
    if (std::fread(&hdr, sizeof(RTokBinHeader), 1, fp) != 1 ||
        std::memcmp(hdr.magic, "RTOK", 4) != 0 || hdr.version != 1) {
        std::fclose(fp);
        return false;
    }
    out.num_sequences = hdr.num_sequences;
    out.total_tokens  = hdr.total_tokens;
    out.vocab_size    = hdr.vocab_size;
    out.cu_seqlens.resize(hdr.num_sequences + 1);
    out.input_token_ids.resize(hdr.total_tokens);
    out.target_token_ids.resize(hdr.total_tokens);
    if (std::fread(out.cu_seqlens.data(), sizeof(int32_t), hdr.num_sequences + 1, fp) != hdr.num_sequences + 1 ||
        std::fread(out.input_token_ids.data(), sizeof(int32_t), hdr.total_tokens, fp) != hdr.total_tokens ||
        std::fread(out.target_token_ids.data(), sizeof(int32_t), hdr.total_tokens, fp) != hdr.total_tokens) {
        std::fclose(fp);
        return false;
    }
    if (hdr.has_teacher_lp) {
        out.teacher_logprobs.resize(hdr.total_tokens);
        if (std::fread(out.teacher_logprobs.data(), sizeof(float), hdr.total_tokens, fp) != hdr.total_tokens) {
            std::fclose(fp);
            return false;
        }
    } else {
        out.teacher_logprobs.clear();
    }
    std::fclose(fp);
    return true;
}
