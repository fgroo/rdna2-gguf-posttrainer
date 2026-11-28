// ---------------------------------------------------------------------------
// Safetensors reader
// Header parsing and tensor reads for frozen .safetensors weights.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

__host__ __device__ __forceinline__ float host_fp16_to_fp32(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp  = (h & 0x7C00u) >> 10;
    uint32_t man  = (h & 0x03FFu);
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) { bits = sign; }
        else { int e = -1; uint32_t m = man; do { m <<= 1; e++; } while (!(m & 0x400u));
               bits = sign | ((127u - 15u - (uint32_t)e - 1u + 1u) << 23) | ((m & 0x3FFu) << 13); }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15u + 127u) << 23) | (man << 13);
    }
#ifdef __HIP_DEVICE_COMPILE__
    return __uint_as_float(bits);
#else
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
#endif
}

// ---- 9.1 safetensors reader -------------------------------------------------
struct StTensorInfo {
    std::string name;
    std::string dtype;
    size_t shape0 = 0, shape1 = 1;
    uint64_t off_begin = 0, off_end = 0;
};

inline bool parse_safetensors_header(const char* path, std::vector<StTensorInfo>& out, uint64_t& data_base) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint64_t hlen = 0;
    f.read(reinterpret_cast<char*>(&hlen), 8);
    if (hlen == 0 || hlen > (100u << 20)) return false;
    std::string hdr(hlen, '\0');
    f.read(hdr.data(), static_cast<std::streamsize>(hlen));
    data_base = 8 + hlen;
    size_t i = 0;
    while (true) {
        size_t k0 = hdr.find('"', i);
        if (k0 == std::string::npos) break;
        size_t k1 = hdr.find('"', k0 + 1);
        std::string key = hdr.substr(k0 + 1, k1 - k0 - 1);
        i = k1 + 1;
        if (key == "__metadata__") { i = hdr.find('}', i) + 1; continue; }
        StTensorInfo t;
        t.name = key;
        size_t dp = hdr.find("\"dtype\"", i);
        size_t q0 = hdr.find('"', dp + 7);
        size_t q1 = hdr.find('"', q0 + 1);
        t.dtype = hdr.substr(q0 + 1, q1 - q0 - 1);
        size_t sp = hdr.find('[', hdr.find("\"shape\"", i));
        size_t cm = hdr.find(',', sp);
        t.shape0 = std::strtoull(hdr.substr(sp + 1, cm - sp - 1).c_str(), nullptr, 10);
        size_t sb = hdr.find(']', cm);
        std::string s1 = hdr.substr(cm + 1, sb - cm - 1);
        t.shape1 = s1.find_first_not_of(" \t\n") == std::string::npos ? 1 : std::strtoull(s1.c_str(), nullptr, 10);
        size_t op = hdr.find('[', hdr.find("\"data_offsets\"", i));
        size_t oc = hdr.find(',', op);
        size_t ob = hdr.find(']', oc);
        t.off_begin = std::strtoull(hdr.substr(op + 1, oc - op - 1).c_str(), nullptr, 10);
        t.off_end   = std::strtoull(hdr.substr(oc + 1, ob - oc - 1).c_str(), nullptr, 10);
        out.push_back(t);
        i = hdr.find('}', ob);
        if (i == std::string::npos) break;
    }
    return !out.empty();
}

inline bool read_st_tensor_fp32(std::ifstream& f, uint64_t data_base, const StTensorInfo& t, std::vector<float>& dst) {
    size_t n = t.shape0 * t.shape1;
    dst.resize(n);
    f.clear();
    f.seekg(static_cast<std::streamoff>(data_base + t.off_begin));
    if (t.dtype == "F32") {
        f.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(n * 4));
    } else if (t.dtype == "F16") {
        std::vector<uint16_t> h(n);
        f.read(reinterpret_cast<char*>(h.data()), static_cast<std::streamsize>(n * 2));
        for (size_t i = 0; i < n; ++i) dst[i] = host_fp16_to_fp32(h[i]);
    } else {
        return false;
    }
    return true;
}
