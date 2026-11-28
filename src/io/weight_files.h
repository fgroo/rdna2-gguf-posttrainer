// ---------------------------------------------------------------------------
// Weight file I/O
// The 64-byte-aligned .rlora container, the .safetensors export, and
// memory-mapped readers for both.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

/**
 * ============================================================================
 * SECTION 8.5: Zero-Copy `mmap` Weight I/O (`.rlora` & `.safetensors` Export)
 *              + Tokenizer ID-Array Bridge (`.rtok` Loader for S7)
 * ============================================================================
 */
#pragma pack(push, 1)
struct RLoraBinFileHeader {
    char     magic[4];          // "RLOR"
    uint32_t version;           // 1
    uint32_t num_tensors;
    uint32_t reserved0;
    uint64_t data_Start_offset; // 64-byte aligned
    uint64_t total_file_bytes;
    uint8_t  pad[32];
};

struct RLoraTensorEntry {
    char     name[32];
    uint32_t dtype;             // 0 = FP32, 1 = FP16
    uint32_t ndim;
    uint64_t shape[2];
    uint64_t byte_offset;
    uint64_t byte_length;
};

struct RTokBinHeader {
    char     magic[4];          // "RTOK"
    uint32_t version;           // 1
    uint32_t num_sequences;
    uint32_t total_tokens;
    uint32_t vocab_size;
    uint32_t has_teacher_lp;
    uint8_t  pad[40];
};
#pragma pack(pop)

inline uint64_t align_up_64(uint64_t v) {
    return (v + 63ull) & ~63ull;
}

struct TensorExportSlice {
    const char* name;
    uint32_t    dtype;
    uint64_t    rows;
    uint64_t    cols;
    const void* data_ptr;
    uint64_t    byte_length;
};

inline bool dump_trained_weights_to_mmap_file(
    const char* path,
    const std::vector<TensorExportSlice>& slices
) {
    FILE* fp = std::fopen(path, "wb");
    if (!fp) return false;
    const uint32_t n_tensors = static_cast<uint32_t>(slices.size());
    const uint64_t dir_end   = sizeof(RLoraBinFileHeader) + uint64_t(n_tensors) * sizeof(RLoraTensorEntry);
    uint64_t cur_offset      = align_up_64(dir_end);

    std::vector<RLoraTensorEntry> entries(n_tensors);
    for (uint32_t i = 0; i < n_tensors; ++i) {
        std::memset(&entries[i], 0, sizeof(RLoraTensorEntry));
        std::strncpy(entries[i].name, slices[i].name, 31);
        entries[i].dtype       = slices[i].dtype;
        entries[i].ndim        = (slices[i].cols > 1) ? 2u : 1u;
        entries[i].shape[0]    = slices[i].rows;
        entries[i].shape[1]    = slices[i].cols;
        entries[i].byte_offset = cur_offset;
        entries[i].byte_length = slices[i].byte_length;
        cur_offset = align_up_64(cur_offset + slices[i].byte_length);
    }

    RLoraBinFileHeader hdr{};
    std::memcpy(hdr.magic, "RLOR", 4);
    hdr.version           = 1;
    hdr.num_tensors       = n_tensors;
    hdr.data_Start_offset = align_up_64(dir_end);
    hdr.total_file_bytes  = cur_offset;

    std::fwrite(&hdr, sizeof(RLoraBinFileHeader), 1, fp);
    if (n_tensors > 0) std::fwrite(entries.data(), sizeof(RLoraTensorEntry), n_tensors, fp);

    std::vector<uint8_t> zero_pad(64, 0);
    for (uint32_t i = 0; i < n_tensors; ++i) {
        uint64_t pos = static_cast<uint64_t>(std::ftell(fp));
        if (entries[i].byte_offset > pos) std::fwrite(zero_pad.data(), 1, entries[i].byte_offset - pos, fp);
        std::fwrite(slices[i].data_ptr, 1, slices[i].byte_length, fp);
    }
    uint64_t final_pos = static_cast<uint64_t>(std::ftell(fp));
    if (cur_offset > final_pos) std::fwrite(zero_pad.data(), 1, cur_offset - final_pos, fp);
    std::fclose(fp);
    return true;
}

// A3: Native C++ `.safetensors` Writer for direct Serving Stack ingestion
inline bool dump_trained_weights_to_safetensors_file(
    const char* path,
    const std::vector<TensorExportSlice>& slices
) {
    std::string json = "{\"__metadata__\":{\"format\":\"pt\",\"producer\":\"rocm_gguf_lora_trainer\"}";
    uint64_t cur_data_offset = 0;
    for (size_t i = 0; i < slices.size(); ++i) {
        const auto& s = slices[i];
        const char* st_dtype = (s.dtype == 1) ? "F16" : "F32";
        uint64_t start_off = cur_data_offset;
        uint64_t end_off   = start_off + s.byte_length;
        cur_data_offset    = end_off;

        char entry_buf[256];
        if (s.cols > 1) {
            std::snprintf(
                entry_buf, sizeof(entry_buf),
                ",\"%s\":{\"dtype\":\"%s\",\"shape\":[%llu,%llu],\"data_offsets\":[%llu,%llu]}",
                s.name, st_dtype,
                static_cast<unsigned long long>(s.rows),
                static_cast<unsigned long long>(s.cols),
                static_cast<unsigned long long>(start_off),
                static_cast<unsigned long long>(end_off)
            );
        } else {
            std::snprintf(
                entry_buf, sizeof(entry_buf),
                ",\"%s\":{\"dtype\":\"%s\",\"shape\":[%llu],\"data_offsets\":[%llu,%llu]}",
                s.name, st_dtype,
                static_cast<unsigned long long>(s.rows),
                static_cast<unsigned long long>(start_off),
                static_cast<unsigned long long>(end_off)
            );
        }
        json += entry_buf;
    }
    json += "}";
    while (((8ull + json.size()) & 63ull) != 0ull) json.push_back(' ');

    FILE* fp = std::fopen(path, "wb");
    if (!fp) return false;
    uint64_t hdr_len = static_cast<uint64_t>(json.size());
    std::fwrite(&hdr_len, sizeof(uint64_t), 1, fp);
    std::fwrite(json.data(), 1, json.size(), fp);
    for (size_t i = 0; i < slices.size(); ++i) {
        std::fwrite(slices[i].data_ptr, 1, slices[i].byte_length, fp);
    }
    std::fclose(fp);
    return true;
}

struct MMapWeightReader {
    const uint8_t*            base_ptr = nullptr;
    size_t                    mapped_bytes = 0;
    int                       fd = -1;
    bool                      is_heap_fallback = false;
    const RLoraBinFileHeader* header = nullptr;
    const RLoraTensorEntry*   entries = nullptr;

    ~MMapWeightReader() { close(); }

    bool open(const char* path) {
        close();
#if RGGUF_HAS_POSIX_MMAP
        fd = ::open(path, O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < int64_t(sizeof(RLoraBinFileHeader))) {
            ::close(fd); fd = -1; return false;
        }
        mapped_bytes = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, mapped_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) { ::close(fd); fd = -1; return false; }
        base_ptr = static_cast<const uint8_t*>(p);
        is_heap_fallback = false;
#else
        FILE* fp = std::fopen(path, "rb");
        if (!fp) return false;
        std::fseek(fp, 0, SEEK_END);
        mapped_bytes = static_cast<size_t>(std::ftell(fp));
        std::fseek(fp, 0, SEEK_SET);
        uint8_t* buf = static_cast<uint8_t*>(std::aligned_alloc(64, align_up_64(mapped_bytes)));
        if (std::fread(buf, 1, mapped_bytes, fp) != mapped_bytes) {
            std::free(buf); std::fclose(fp); return false;
        }
        std::fclose(fp);
        base_ptr = buf;
        is_heap_fallback = true;
#endif
        header = reinterpret_cast<const RLoraBinFileHeader*>(base_ptr);
        if (std::memcmp(header->magic, "RLOR", 4) != 0 || header->version != 1) {
            close();
            return false;
        }
        entries = reinterpret_cast<const RLoraTensorEntry*>(base_ptr + sizeof(RLoraBinFileHeader));
        return true;
    }

    const void* get_tensor_ptr(const char* name, uint64_t* out_bytes = nullptr) const {
        if (!header || !entries) return nullptr;
        for (uint32_t i = 0; i < header->num_tensors; ++i) {
            if (std::strncmp(entries[i].name, name, 31) == 0) {
                if (out_bytes) *out_bytes = entries[i].byte_length;
                return base_ptr + entries[i].byte_offset;
            }
        }
        return nullptr;
    }

    void close() {
        if (base_ptr) {
#if RGGUF_HAS_POSIX_MMAP
            if (!is_heap_fallback) ::munmap(const_cast<uint8_t*>(base_ptr), mapped_bytes);
            else std::free(const_cast<uint8_t*>(base_ptr));
#else
            std::free(const_cast<uint8_t*>(base_ptr));
#endif
            base_ptr = nullptr;
        }
#if RGGUF_HAS_POSIX_MMAP
        if (fd >= 0) { ::close(fd); fd = -1; }
#endif
        mapped_bytes = 0;
        header = nullptr;
        entries = nullptr;
    }
};

struct MMapSafetensorsReader {
    const uint8_t* base_ptr = nullptr;
    size_t         mapped_bytes = 0;
    int            fd = -1;
    bool           is_heap_fallback = false;
    uint64_t       header_len = 0;
    std::string    header_json;
    const uint8_t* data_base = nullptr;

    ~MMapSafetensorsReader() { close(); }

    bool open(const char* path) {
        close();
#if RGGUF_HAS_POSIX_MMAP
        fd = ::open(path, O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 8) {
            ::close(fd); fd = -1; return false;
        }
        mapped_bytes = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, mapped_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) { ::close(fd); fd = -1; return false; }
        base_ptr = static_cast<const uint8_t*>(p);
        is_heap_fallback = false;
#else
        FILE* fp = std::fopen(path, "rb");
        if (!fp) return false;
        std::fseek(fp, 0, SEEK_END);
        mapped_bytes = static_cast<size_t>(std::ftell(fp));
        std::fseek(fp, 0, SEEK_SET);
        uint8_t* buf = static_cast<uint8_t*>(std::aligned_alloc(64, align_up_64(mapped_bytes)));
        if (std::fread(buf, 1, mapped_bytes, fp) != mapped_bytes) {
            std::free(buf); std::fclose(fp); return false;
        }
        std::fclose(fp);
        base_ptr = buf;
        is_heap_fallback = true;
#endif
        std::memcpy(&header_len, base_ptr, sizeof(uint64_t));
        if (8ull + header_len > mapped_bytes) { close(); return false; }
        header_json.assign(reinterpret_cast<const char*>(base_ptr + 8), header_len);
        data_base = base_ptr + 8 + header_len;
        return true;
    }

    const void* get_tensor_ptr(const char* name, uint64_t* out_bytes = nullptr) const {
        if (!data_base) return nullptr;
        std::string key = std::string("\"") + name + "\":{";
        size_t pos = header_json.find(key);
        if (pos == std::string::npos) return nullptr;
        size_t off_pos = header_json.find("\"data_offsets\":[", pos);
        if (off_pos == std::string::npos) return nullptr;
        off_pos += 16;
        unsigned long long start_off = 0, end_off = 0;
        if (std::sscanf(header_json.c_str() + off_pos, "%llu,%llu", &start_off, &end_off) != 2) {
            return nullptr;
        }
        if (out_bytes) *out_bytes = static_cast<uint64_t>(end_off - start_off);
        return data_base + start_off;
    }

    // B2: Reads FP32, FP16, or BF16 tensors from real HuggingFace/PEFT .safetensors checkpoints into FP32
    bool read_tensor_as_fp32(const char* name, std::vector<float>& out_fp32) const {
        if (!data_base) return false;
        std::string key = std::string("\"") + name + "\":{";
        size_t pos = header_json.find(key);
        if (pos == std::string::npos) return false;
        size_t dt_pos = header_json.find("\"dtype\":\"", pos);
        size_t off_pos = header_json.find("\"data_offsets\":[", pos);
        if (dt_pos == std::string::npos || off_pos == std::string::npos) return false;
        dt_pos += 9;
        std::string dtype_str = header_json.substr(dt_pos, header_json.find('"', dt_pos) - dt_pos);
        off_pos += 16;
        unsigned long long start_off = 0, end_off = 0;
        if (std::sscanf(header_json.c_str() + off_pos, "%llu,%llu", &start_off, &end_off) != 2) return false;
        size_t byte_len = static_cast<size_t>(end_off - start_off);
        const uint8_t* raw = data_base + start_off;

        if (dtype_str == "F32") {
            size_t count = byte_len / sizeof(float);
            out_fp32.resize(count);
            std::memcpy(out_fp32.data(), raw, byte_len);
            return true;
        } else if (dtype_str == "F16") {
            size_t count = byte_len / sizeof(uint16_t);
            out_fp32.resize(count);
            const uint16_t* p16 = reinterpret_cast<const uint16_t*>(raw);
            for (size_t i = 0; i < count; ++i) out_fp32[i] = fp16_to_fp32(p16[i]);
            return true;
        } else if (dtype_str == "BF16") {
            size_t count = byte_len / sizeof(uint16_t);
            out_fp32.resize(count);
            const uint16_t* bf16 = reinterpret_cast<const uint16_t*>(raw);
            for (size_t i = 0; i < count; ++i) {
                uint32_t bits = uint32_t(bf16[i]) << 16;
                float val = 0.0f;
                std::memcpy(&val, &bits, sizeof(float));
                out_fp32[i] = val;
            }
            return true;
        }
        return false;
    }

    void close() {
        if (base_ptr) {
#if RGGUF_HAS_POSIX_MMAP
            if (!is_heap_fallback) ::munmap(const_cast<uint8_t*>(base_ptr), mapped_bytes);
            else std::free(const_cast<uint8_t*>(base_ptr));
#else
            std::free(const_cast<uint8_t*>(base_ptr));
#endif
            base_ptr = nullptr;
        }
#if RGGUF_HAS_POSIX_MMAP
        if (fd >= 0) { ::close(fd); fd = -1; }
#endif
        mapped_bytes = 0;
        header_len = 0;
        header_json.clear();
        data_base = nullptr;
    }
};
