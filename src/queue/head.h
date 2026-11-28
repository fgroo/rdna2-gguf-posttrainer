// ---------------------------------------------------------------------------
// Decision head
// Buffers, bump arena, parameter and head types of the option-marker
// decision head, its initialization and the safetensors writer.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

int run_laya_queue_mode(TrainerCLIOptions& cli);

// ---- 9.4 queue mode ---------------------------------------------------------
namespace laya_queue {

// plain device-memory buffer (no managed paging — see v1.5 changelog)
template <typename T>
struct GpuBuf {
    T* data = nullptr;
    size_t n = 0;
    bool owned = false;
    explicit GpuBuf(size_t count = 0) { owned = count > 0; allocate(count); }
    GpuBuf(T* p, size_t count) : data(p), n(count), owned(false) {}  // non-owning view
    GpuBuf(GpuBuf&& o) : data(o.data), n(o.n), owned(o.owned) { o.data = nullptr; o.n = 0; o.owned = false; }
    GpuBuf& operator=(GpuBuf&& o) { if (data) hipFree(data); data = o.data; n = o.n; o.data = nullptr; o.n = 0; return *this; }
    void allocate(size_t count) {
        n = count;
        if (count && hipMalloc(&data, count * sizeof(T)) != hipSuccess) {
            std::cerr << "[v1.5] hipMalloc failed for " << (count * sizeof(T)) << " bytes\n";
            exit(3);
        }
    }
    size_t bytes() const { return n * sizeof(T); }
    ~GpuBuf() { if (data && owned) hipFree(data); }
    GpuBuf(const GpuBuf&) = delete;
    GpuBuf& operator=(const GpuBuf&) = delete;
};

// v1.5: bump arena — scratch slices share one device allocation and the
// encoder/head phases reuse each other's memory (lifetimes are disjoint)
struct Arena {
    GpuBuf<char> buf;
    size_t off = 0;
    explicit Arena(size_t bytes) : buf(bytes) {}
    template <typename T>
    T* slice(size_t count) {
        size_t al = (off + 127u) & ~size_t(127u);
        off = al + count * sizeof(T);
        return reinterpret_cast<T*>(buf.data + al);
    }
    void check(const char* tag) {
        if (off > buf.bytes()) {
            std::cerr << "[v1.5] arena overflow (" << tag << "): " << off << " > " << buf.bytes() << "\n";
            exit(3);
        }
    }
};

struct QParam {
    DeviceBuffer<float> w, g, m, v;
    std::string name;
    int rows = 0, cols = 0;
};

struct QueueHead {
    std::vector<QParam> params;
    QParam* add(const std::string& name, int rows, int cols) {
        QParam p;
        p.name = name; p.rows = rows; p.cols = cols;
        p.w.allocate(rows * cols); p.g.allocate(rows * cols);
        p.m.allocate(rows * cols); p.v.allocate(rows * cols);
        params.push_back(std::move(p));
        return &params.back();
    }
    QParam* get(const std::string& n) {
        for (auto& p : params) if (p.name == n) return &p;
        std::cerr << "[queue] missing param " << n << "\n";
        exit(2);
    }
};

inline float rnd_uniform(std::mt19937& rng, float bound) {
    std::uniform_real_distribution<float> d(-bound, bound);
    return d(rng);
}

inline void torch_init_head(QueueHead& head, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& p : head.params) {
        std::vector<float> h(size_t(p.rows) * p.cols);
        bool is_norm = p.name.find("norm") != std::string::npos;
        bool is_bias = p.name.find(".bias") != std::string::npos;
        bool is_type = p.name == "type_emb.weight";
        bool is_xavier = p.name.find("self_attn.") != std::string::npos && !is_bias;
        bool is_kaiming = !is_norm && !is_bias && !is_type && !is_xavier;
        for (auto& v : h) {
            if (is_norm) v = is_bias ? 0.f : 1.f;
            else if (is_type) v = nd(rng);
            else if (is_xavier) v = rnd_uniform(rng, std::sqrt(6.f / float(p.rows + p.cols)));
            else if (is_kaiming) v = rnd_uniform(rng, 1.f / std::sqrt(float(p.cols)));
            else v = rnd_uniform(rng, 1.f / std::sqrt(float(p.cols)));
        }
        hipMemcpy(p.w.data, h.data(), h.size() * 4, hipMemcpyHostToDevice);
        std::vector<float> z(h.size(), 0.f);
        hipMemcpy(p.g.data, z.data(), 4 * z.size(), hipMemcpyHostToDevice);
        hipMemcpy(p.m.data, z.data(), 4 * z.size(), hipMemcpyHostToDevice);
        hipMemcpy(p.v.data, z.data(), 4 * z.size(), hipMemcpyHostToDevice);
    }
}

struct StWriterTensor { std::string name, dtype; size_t r, c; const void* data; };

inline bool write_safetensors_from(const std::string& path, const std::vector<StWriterTensor>& ts) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    uint64_t off = 0;
    std::string hdr = "{";
    char buf[512];
    for (size_t i = 0; i < ts.size(); ++i) {
        uint64_t bytes = uint64_t(ts[i].r) * ts[i].c * (ts[i].dtype == "F16" ? 2 : 4);
        std::snprintf(buf, sizeof(buf), "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%zu,%zu],\"data_offsets\":[%llu,%llu]}",
                      i ? "," : "", ts[i].name.c_str(), ts[i].dtype.c_str(), ts[i].r, ts[i].c,
                      (unsigned long long)off, (unsigned long long)(off + bytes));
        hdr += buf;
        off += bytes;
    }
    hdr += "}";
    while (hdr.size() % 8 != 0) hdr += " ";
    uint64_t hlen = hdr.size();
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), std::streamsize(hdr.size()));
    for (auto& t : ts) {
        uint64_t bytes = uint64_t(t.r) * t.c * (t.dtype == "F16" ? 2 : 4);
        f.write(reinterpret_cast<const char*>(t.data), std::streamsize(bytes));
    }
    return bool(f);
}

} // namespace laya_queue
