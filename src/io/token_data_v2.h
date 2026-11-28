// ---------------------------------------------------------------------------
// Token data, version 2
// The packed-sequence dataset reader used by queue mode.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

// ---- 9.2 rtok v2 ------------------------------------------------------------
struct TokenIdBridgeBatchV2 {
    uint32_t num_sequences = 0, total_tokens = 0, vocab_size = 0;
    std::vector<int> cu_seqlens, input_token_ids;
    std::vector<int> n_markers, gold, qtype;   // per sequence
    std::vector<int> marker_pos;               // per-seq local token positions
};

inline bool load_token_id_bridge_file_v2(const char* path, TokenIdBridgeBatchV2& out) {
    FILE* fp = std::fopen(path, "rb");
    if (!fp) return false;
    RTokBinHeader hdr{};
    if (std::fread(&hdr, sizeof(RTokBinHeader), 1, fp) != 1 ||
        std::memcmp(hdr.magic, "RTOK", 4) != 0 || hdr.version != 2) {
        std::fclose(fp);
        return false;
    }
    out.num_sequences = hdr.num_sequences;
    out.total_tokens  = hdr.total_tokens;
    out.vocab_size    = hdr.vocab_size;
    out.cu_seqlens.resize(hdr.num_sequences + 1);
    out.input_token_ids.resize(hdr.total_tokens);
    out.n_markers.resize(hdr.num_sequences);
    out.gold.resize(hdr.num_sequences);
    out.qtype.resize(hdr.num_sequences);
    uint32_t m_tot = 0;
    bool ok = std::fread(out.cu_seqlens.data(), 4, hdr.num_sequences + 1, fp) == hdr.num_sequences + 1 &&
              std::fread(out.input_token_ids.data(), 4, hdr.total_tokens, fp) == hdr.total_tokens;
    std::vector<int> dummy_targets(hdr.total_tokens);
    ok = ok && std::fread(dummy_targets.data(), 4, hdr.total_tokens, fp) == hdr.total_tokens;
    ok = ok && std::fread(out.n_markers.data(), 4, hdr.num_sequences, fp) == hdr.num_sequences &&
                std::fread(out.gold.data(), 4, hdr.num_sequences, fp) == hdr.num_sequences &&
                std::fread(out.qtype.data(), 4, hdr.num_sequences, fp) == hdr.num_sequences;
    for (uint32_t s = 0; s < hdr.num_sequences; ++s) m_tot += static_cast<uint32_t>(out.n_markers[s]);
    out.marker_pos.resize(m_tot);
    ok = ok && (m_tot == 0 || std::fread(out.marker_pos.data(), 4, m_tot, fp) == m_tot);
    std::fclose(fp);
    return ok;
}
