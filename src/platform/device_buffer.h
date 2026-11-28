// ---------------------------------------------------------------------------
// Device buffer
// RAII buffer that owns plain device memory in the training path and
// host-writable memory in the self-test.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

template <typename T>
struct DeviceBuffer {
    T* data = nullptr;
    size_t count = 0;
    bool owned = true;

    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t n) { allocate(n); }
    ~DeviceBuffer() { release(); }

    void set_view(void* p, size_t n) {
        release();
        data = static_cast<T*>(p);
        count = n;
        owned = false;
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept : data(other.data), count(other.count), owned(other.owned) {
        other.data = nullptr;
        other.count = 0;
        other.owned = false;
    }
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            release();
            data = other.data;
            count = other.count;
            owned = other.owned;
            other.data = nullptr;
            other.count = 0;
            other.owned = false;
        }
        return *this;
    }

    void allocate(size_t n) {
        release();
        count = n;
        if (n > 0) {
            // v1.5.2 (Phase D): dual-mode. Training/queue path (DeviceVRAM)
            // uses plain hipMalloc + stream-ordered async zeroing —
            // hipMallocManaged host-write coherency is flaky under ROCm
            // 10.1 under churn. The gate suite (SuiteManaged) keeps managed
            // buffers: it host-writes quantized weights directly into .data
            // and kernels read them back (unified memory contract).
            if (g_train_alloc_vram) {
                if (hipMalloc(reinterpret_cast<void**>(&data), n * sizeof(T)) != hipSuccess) {
                    std::cerr << "[v1.5.1] hipMalloc failed for " << (n * sizeof(T)) << " bytes\n";
                    exit(3);
                }
                hipMemsetAsync(data, 0, n * sizeof(T), 0);
            } else {
                hipMallocManaged(reinterpret_cast<void**>(&data), n * sizeof(T));
                std::memset(data, 0, n * sizeof(T));
            }
        }
    }
    void release() {
        if (data && owned) {
            hipFree(data);
        }
        data = nullptr;
        count = 0;
    }
    void zero() {
        if (data && count > 0) {
            std::memset(data, 0, count * sizeof(T));
        }
    }
    size_t bytes() const { return count * sizeof(T); }
    T& operator[](size_t i) { return data[i]; }
    const T& operator[](size_t i) const { return data[i]; }
};
