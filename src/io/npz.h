// ---------------------------------------------------------------------------
// NPZ I/O
// .npy parsing, .npz archive reading and writing with CRC-32.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

struct NpyTensorArray {
    std::vector<size_t> shape;
    std::vector<float>  data_fp32;

    size_t num_elements() const {
        if (shape.empty()) return 1; // 0-D scalar .npy array has 1 element
        size_t p = 1;
        for (size_t d : shape) p *= d;
        return p;
    }
};

inline bool parse_npy_buffer_to_fp32(const uint8_t* buf, size_t len, NpyTensorArray& out) {
    if (len < 10 || std::memcmp(buf, "\x93NUMPY", 6) != 0) return false;
    uint8_t major = buf[6];
    size_t hdr_len = 0, hdr_offset = 0;
    if (major == 1) {
        uint16_t hl16 = 0;
        std::memcpy(&hl16, buf + 8, sizeof(uint16_t));
        hdr_len = hl16;
        hdr_offset = 10;
    } else if (major >= 2) {
        uint32_t hl32 = 0;
        std::memcpy(&hl32, buf + 8, sizeof(uint32_t));
        hdr_len = hl32;
        hdr_offset = 12;
    } else {
        return false;
    }
    if (hdr_offset + hdr_len > len) return false;
    std::string hdr(reinterpret_cast<const char*>(buf + hdr_offset), hdr_len);

    // Parse descr
    std::string descr;
    size_t dpos = hdr.find("'descr'");
    if (dpos == std::string::npos) dpos = hdr.find("\"descr\"");
    if (dpos != std::string::npos) {
        size_t colon = hdr.find(':', dpos);
        size_t q1 = hdr.find_first_of("'\"", colon + 1);
        size_t q2 = hdr.find_first_of("'\"", q1 + 1);
        if (q1 != std::string::npos && q2 != std::string::npos) {
            descr = hdr.substr(q1 + 1, q2 - q1 - 1);
        }
    }

    // Parse shape tuple
    out.shape.clear();
    size_t spos = hdr.find("'shape'");
    if (spos == std::string::npos) spos = hdr.find("\"shape\"");
    if (spos != std::string::npos) {
        size_t lp = hdr.find('(', spos);
        size_t rp = hdr.find(')', lp);
        if (lp != std::string::npos && rp != std::string::npos) {
            std::stringstream ss(hdr.substr(lp + 1, rp - lp - 1));
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                std::string t = ServedModelDescription::trim_ws(tok);
                if (!t.empty()) out.shape.push_back(static_cast<size_t>(std::stoull(t)));
            }
        }
    }
    size_t count = out.num_elements();
    const uint8_t* payload = buf + hdr_offset + hdr_len;
    size_t avail = len - (hdr_offset + hdr_len);
    out.data_fp32.resize(count, 0.0f);

    if (descr.find("f4") != std::string::npos) {
        if (avail < count * 4) return false;
        std::memcpy(out.data_fp32.data(), payload, count * sizeof(float));
    } else if (descr.find("f2") != std::string::npos) {
        if (avail < count * 2) return false;
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(payload);
        for (size_t i = 0; i < count; ++i) out.data_fp32[i] = fp16_to_fp32(p16[i]);
    } else if (descr.find("i4") != std::string::npos) {
        if (avail < count * 4) return false;
        const int32_t* pi32 = reinterpret_cast<const int32_t*>(payload);
        for (size_t i = 0; i < count; ++i) out.data_fp32[i] = static_cast<float>(pi32[i]);
    } else if (descr.find("i8") != std::string::npos) {
        if (avail < count * 8) return false;
        const int64_t* pi64 = reinterpret_cast<const int64_t*>(payload);
        for (size_t i = 0; i < count; ++i) out.data_fp32[i] = static_cast<float>(pi64[i]);
    } else if (descr.find("u1") != std::string::npos || descr.find("b1") != std::string::npos) {
        if (avail < count) return false;
        for (size_t i = 0; i < count; ++i) out.data_fp32[i] = static_cast<float>(payload[i]);
    } else {
        return false;
    }
    return true;
}

// Native C++ .npz Archive Reader (Supports uncompressed ZIP local headers & Central Directory fallback)
struct NpzArchiveReader {
    std::vector<std::string>    names;
    std::vector<NpyTensorArray> arrays;

    bool load_from_file(const char* path) {
        names.clear();
        arrays.clear();
        FILE* fp = std::fopen(path, "rb");
        if (!fp) return false;
        std::fseek(fp, 0, SEEK_END);
        long fsize = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        if (fsize < 30) { std::fclose(fp); return false; }

        std::vector<uint8_t> buf(static_cast<size_t>(fsize));
        if (std::fread(buf.data(), 1, buf.size(), fp) != buf.size()) {
            std::fclose(fp);
            return false;
        }
        std::fclose(fp);

        // If the file itself is a single .npy file, load it under "default"
        if (std::memcmp(buf.data(), "\x93NUMPY", 6) == 0) {
            NpyTensorArray arr;
            if (parse_npy_buffer_to_fp32(buf.data(), buf.size(), arr)) {
                names.push_back("default");
                arrays.push_back(std::move(arr));
                return true;
            }
            return false;
        }

        // First scan Central Directory at the end of the ZIP file (handles np.savez bit-3 data descriptors!)
        size_t pos = 0;
        while (pos + 46 <= buf.size()) {
            uint32_t sig = 0;
            std::memcpy(&sig, buf.data() + pos, sizeof(uint32_t));
            if (sig == 0x02014b50u) { // Central Directory File Header
                uint16_t method = 0, name_len = 0, extra_len = 0, comment_len = 0;
                uint32_t comp_size = 0, uncomp_size = 0, local_hdr_off = 0;
                std::memcpy(&method,        buf.data() + pos + 10, 2);
                std::memcpy(&comp_size,     buf.data() + pos + 20, 4);
                std::memcpy(&uncomp_size,   buf.data() + pos + 24, 4);
                std::memcpy(&name_len,      buf.data() + pos + 28, 2);
                std::memcpy(&extra_len,     buf.data() + pos + 30, 2);
                std::memcpy(&comment_len,   buf.data() + pos + 32, 2);
                std::memcpy(&local_hdr_off, buf.data() + pos + 42, 4);

                if (method == 0 && pos + 46 + name_len <= buf.size() && local_hdr_off + 30 <= buf.size()) {
                    std::string fname(reinterpret_cast<const char*>(buf.data() + pos + 46), name_len);
                    if (fname.size() > 4 && fname.substr(fname.size() - 4) == ".npy") {
                        fname = fname.substr(0, fname.size() - 4);
                    }
                    uint16_t loc_name_len = 0, loc_extra_len = 0;
                    std::memcpy(&loc_name_len,  buf.data() + local_hdr_off + 26, 2);
                    std::memcpy(&loc_extra_len, buf.data() + local_hdr_off + 28, 2);
                    size_t data_off = size_t(local_hdr_off) + 30 + loc_name_len + loc_extra_len;
                    if (data_off + uncomp_size <= buf.size()) {
                        NpyTensorArray arr;
                        if (parse_npy_buffer_to_fp32(buf.data() + data_off, uncomp_size, arr)) {
                            names.push_back(fname);
                            arrays.push_back(std::move(arr));
                        }
                    }
                }
                pos += 46 + name_len + extra_len + comment_len;
            } else {
                ++pos;
            }
        }
        return !arrays.empty();
    }

    const NpyTensorArray* get(const char* key) const {
        for (size_t i = 0; i < names.size(); ++i) {
            if (names[i] == key) return &arrays[i];
        }
        return nullptr;
    }
};

// IEEE 802.3 CRC-32 (ZIP requirement). Python's zipfile/np.load rejects stored
// entries whose CRC field is 0 -> must be exact over each .npy member blob.
inline uint32_t zip_crc32_compute(const uint8_t* buf, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= buf[i];
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc >> 1) ^ (0xEDB88320u & (-(int32_t)(crc & 1u)));
        }
    }
    return ~crc;
}

// Writes uncompressed .npz archive (ZIP_STORED + CRC32 + .npy v1.0) for routing dataset & parity tests
inline bool dump_tensors_to_npz_file(
    const char* path,
    const std::vector<TensorExportSlice>& slices
) {
    FILE* fp = std::fopen(path, "wb");
    if (!fp) return false;

    struct ZipDirRecord {
        std::string fname;
        uint32_t    crc32;
        uint32_t    size;
        uint32_t    local_offset;
    };
    std::vector<ZipDirRecord> cd_records;

    for (const auto& s : slices) {
        std::string fname = std::string(s.name) + ".npy";
        char descr_shape[128];
        if (s.cols > 1) {
            std::snprintf(descr_shape, sizeof(descr_shape),
                          "{'descr': '<f4', 'fortran_order': False, 'shape': (%llu, %llu), }",
                          static_cast<unsigned long long>(s.rows),
                          static_cast<unsigned long long>(s.cols));
        } else {
            std::snprintf(descr_shape, sizeof(descr_shape),
                          "{'descr': '<f4', 'fortran_order': False, 'shape': (%llu,), }",
                          static_cast<unsigned long long>(s.rows));
        }
        std::string dict_str(descr_shape);
        while (((10 + dict_str.size() + 1) % 64) != 0) dict_str.push_back(' ');
        dict_str.push_back('\n');

        uint16_t hdr_len = static_cast<uint16_t>(dict_str.size());
        std::vector<uint8_t> npy_blob(10u + size_t(hdr_len) + s.byte_length);
        const uint8_t npy_magic[8] = { 0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0 };
        std::memcpy(npy_blob.data(), npy_magic, 8);
        std::memcpy(npy_blob.data() + 8, &hdr_len, 2);
        std::memcpy(npy_blob.data() + 10, dict_str.data(), hdr_len);
        if (s.byte_length > 0 && s.data_ptr != nullptr) {
            std::memcpy(npy_blob.data() + 10 + hdr_len, s.data_ptr, s.byte_length);
        }

        uint32_t crc      = zip_crc32_compute(npy_blob.data(), npy_blob.size());
        uint32_t npy_size = static_cast<uint32_t>(npy_blob.size());
        uint32_t local_off = static_cast<uint32_t>(std::ftell(fp));

        // Write 30-byte ZIP Local File Header
        uint8_t lhdr[30] = {0};
        uint32_t sig = 0x04034b50u;
        uint16_t ver = 20, flg = 0, mth = 0, fn_len = static_cast<uint16_t>(fname.size());
        std::memcpy(lhdr + 0,  &sig, 4);
        std::memcpy(lhdr + 4,  &ver, 2);
        std::memcpy(lhdr + 6,  &flg, 2);
        std::memcpy(lhdr + 8,  &mth, 2);
        std::memcpy(lhdr + 14, &crc, 4);
        std::memcpy(lhdr + 18, &npy_size, 4);
        std::memcpy(lhdr + 22, &npy_size, 4);
        std::memcpy(lhdr + 26, &fn_len, 2);
        std::fwrite(lhdr, 1, 30, fp);
        std::fwrite(fname.data(), 1, fname.size(), fp);
        std::fwrite(npy_blob.data(), 1, npy_blob.size(), fp);

        cd_records.push_back({ fname, crc, npy_size, local_off });
    }

    uint32_t cd_start = static_cast<uint32_t>(std::ftell(fp));
    for (const auto& rec : cd_records) {
        uint8_t chdr[46] = {0};
        uint32_t sig = 0x02014b50u;
        uint16_t ver = 20, fn_len = static_cast<uint16_t>(rec.fname.size());
        std::memcpy(chdr + 0,  &sig, 4);
        std::memcpy(chdr + 4,  &ver, 2);
        std::memcpy(chdr + 6,  &ver, 2);
        std::memcpy(chdr + 16, &rec.crc32, 4);
        std::memcpy(chdr + 20, &rec.size, 4);
        std::memcpy(chdr + 24, &rec.size, 4);
        std::memcpy(chdr + 28, &fn_len, 2);
        std::memcpy(chdr + 42, &rec.local_offset, 4);
        std::fwrite(chdr, 1, 46, fp);
        std::fwrite(rec.fname.data(), 1, rec.fname.size(), fp);
    }
    uint32_t cd_end = static_cast<uint32_t>(std::ftell(fp));
    uint32_t cd_size = cd_end - cd_start;
    uint8_t eocd[22] = {0};
    uint32_t esig = 0x06054b50u;
    uint16_t cnt  = static_cast<uint16_t>(cd_records.size());
    std::memcpy(eocd + 0,  &esig, 4);
    std::memcpy(eocd + 8,  &cnt, 2);
    std::memcpy(eocd + 10, &cnt, 2);
    std::memcpy(eocd + 12, &cd_size, 4);
    std::memcpy(eocd + 16, &cd_start, 4);
    std::fwrite(eocd, 1, 22, fp);
    std::fclose(fp);
    return true;
}
