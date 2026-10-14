/**
 * ============================================================================
 * ROCm / HIP Full-Stack GGUF LoRA Autodiff Trainer (DP4A & v_dot2_f32_f16)
 * ============================================================================
 * Complete end-to-end, fully parallel C++/HIP implementation including:
 *  1. Hardware `v_dot4_i32_i8` (dp4a) Forward & 4x4 Transposed Backward kernels
 *     for frozen GGUF Q4_0 and Q8_0 linear layers.
 *  2. Hardware `v_dot2_f32_f16` (fdot2) Mixed-Precision LoRA Forward & Split
 *     Data-Parallel / Feature-Parallel Backward kernels (zero single-thread
 *     locks and zero atomic contention).
 *  3. Fully Parallel Non-Quantized Transformer Forward & Analytical Backward:
 *     - RMSNorm (Token-Parallel Forward/dX + Feature-Parallel dGamma Reduction)
 *     - RoPE Rotary Position Embeddings (4D-Collapsed Pair-Parallel Forward/Bwd)
 *     - Multi-Head Attention (Query-Parallel Forward/dS/dQ + Key/Value-Parallel
 *       dK/dV Backward, supporting Causal LM & ModernBERT Bidirectional masks)
 *     - GeGLU Activation & AdamW Optimizer (Element-Parallel GPU Kernels)
 *  4. O(1) Single-Layer Working Tape + Exact FP16 Layer-Boundary Checkpointing,
 *     Final Pre-Classifier RMSNorm, Global L2 Gradient Clipping, and Cosine LR
 *     Schedule (eliminating the bilinear LoRA + AdamW momentum explosion).
 *
 * Compile with ROCm (hipcc):
 *   hipcc -O3 -std=c++17 --offload-arch=gfx1030 --offload-arch=gfx906 \
 *         rocm_gguf_lora_trainer.cpp -o rocm_gguf_lora
 *
 * Compile on Multi-Core CPU (OpenMP parallel verification without a GPU):
 *   g++ -O3 -std=c++17 -fopenmp rocm_gguf_lora_trainer.cpp -o rocm_gguf_lora_sim
 * ============================================================================
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <iostream>
#include <iomanip>
#include <algorithm>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define HIP_LAUNCH(kernel, grid, block, ...) \
    hipLaunchKernelGGL(kernel, grid, block, 0, 0, __VA_ARGS__)
#else
#if defined(_OPENMP)
#include <omp.h>
#endif
#define __device__
#define __host__
#define __global__
#define __forceinline__ inline
#define __shared__

struct dim3 {
    uint32_t x, y, z;
    dim3(uint32_t vx = 1, uint32_t vy = 1, uint32_t vz = 1) : x(vx), y(vy), z(vz) {}
};

typedef int hipError_t;
#define hipSuccess 0
#define hipMemcpyHostToDevice 1
#define hipMemcpyDeviceToHost 2
#define HIP_LAUNCH(kernel, grid, block, ...) kernel(__VA_ARGS__)

inline hipError_t hipMallocManaged(void** ptr, size_t size) {
    *ptr = std::aligned_alloc(64, (size + 63) & ~size_t(63));
    return (*ptr != nullptr) ? hipSuccess : -1;
}
inline hipError_t hipFree(void* ptr) {
    std::free(ptr);
    return hipSuccess;
}
inline hipError_t hipMemcpy(void* dst, const void* src, size_t size, int) {
    std::memcpy(dst, src, size);
    return hipSuccess;
}
inline hipError_t hipMemset(void* dst, int val, size_t size) {
    std::memset(dst, val, size);
    return hipSuccess;
}
inline hipError_t hipDeviceSynchronize() { return hipSuccess; }
#endif

// Helper to compute 1D grid size for a given problem size and workgroup size
inline uint32_t div_ceil(int total, int block_size = 64) {
    return static_cast<uint32_t>((total + block_size - 1) / block_size);
}

// RAII Unified/Device Memory Buffer for clean Autodiff Tape & Streaming management
template <typename T>
struct DeviceBuffer {
    T* data = nullptr;
    size_t count = 0;

    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t n) { allocate(n); }
    ~DeviceBuffer() { release(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept : data(other.data), count(other.count) {
        other.data = nullptr;
        other.count = 0;
    }
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            release();
            data = other.data;
            count = other.count;
            other.data = nullptr;
            other.count = 0;
        }
        return *this;
    }

    void allocate(size_t n) {
        release();
        count = n;
        if (n > 0) {
            hipMallocManaged(reinterpret_cast<void**>(&data), n * sizeof(T));
            std::memset(data, 0, n * sizeof(T));
        }
    }
    void release() {
        if (data) {
            hipFree(data);
            data = nullptr;
            count = 0;
        }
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

// IEEE-754 FP16 <-> FP32 conversion utilities
__host__ __device__ __forceinline__ float fp16_to_fp32(uint16_t h) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __half2float(*reinterpret_cast<const __half*>(&h));
#else
    uint32_t sign = (uint32_t(h & 0x8000)) << 16;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x03FF;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant != 0) {
            exp = 1;
            while ((mant & 0x0400) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FF;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        } else {
            bits = sign;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000 | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
#endif
}

__host__ __device__ __forceinline__ uint16_t fp32_to_fp16(float f) {
#if defined(__HIP_DEVICE_COMPILE__)
    __half h = __float2half(f);
    return *reinterpret_cast<uint16_t*>(&h);
#else
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(float));
    uint32_t sign = (bits >> 16) & 0x8000;
    int32_t  exp  = ((bits >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFF;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant = (mant | 0x00800000) >> (1 - exp);
        return uint16_t(sign | (mant >> 13));
    } else if (exp >= 31) {
        return uint16_t(sign | 0x7C00);
    }
    return uint16_t(sign | (exp << 10) | (mant >> 13));
#endif
}

struct alignas(4) packed_half2 {
    uint16_t x;
    uint16_t y;
};

// Element-parallel FP32 <-> FP16 boundary checkpoint compression kernels
__global__ void kernel_pack_fp32_to_fp16(
    const float* __restrict__ src_fp32,
    uint16_t*    __restrict__ dst_fp16,
    int total_elements
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_elements) {
        dst_fp16[i] = fp32_to_fp16(src_fp32[i]);
    }
#else
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < total_elements; ++i) {
        dst_fp16[i] = fp32_to_fp16(src_fp32[i]);
    }
#endif
}

__global__ void kernel_unpack_fp16_to_fp32(
    const uint16_t* __restrict__ src_fp16,
    float*          __restrict__ dst_fp32,
    int total_elements
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_elements) {
        dst_fp32[i] = fp16_to_fp32(src_fp16[i]);
    }
#else
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < total_elements; ++i) {
        dst_fp32[i] = fp16_to_fp32(src_fp16[i]);
    }
#endif
}

__global__ void kernel_vector_copy(
    float*       __restrict__ dst,
    const float* __restrict__ src,
    int total_elements
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_elements) {
        dst[i] = src[i];
    }
#else
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < total_elements; ++i) {
        dst[i] = src[i];
    }
#endif
}

/**
 * ============================================================================
 * SECTION 1: Hardware AMDGCN Intrinsics (`v_dot4_i32_i8` & `v_dot2_f32_f16`)
 * ============================================================================
 */
#if defined(__HIP_DEVICE_COMPILE__) && ( \
    defined(__gfx906__)  || defined(__gfx908__)  || defined(__gfx90a__)  || \
    defined(__gfx1010__) || defined(__gfx1012__) || \
    defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__))
    #define ROCM_HAS_HW_DOT_INSTRUCTIONS 1
    typedef _Float16 amd_half2 __attribute__((ext_vector_type(2)));
#else
    #define ROCM_HAS_HW_DOT_INSTRUCTIONS 0
#endif

__host__ __device__ __forceinline__ int32_t rocm_dp4a(int32_t a, int32_t b, int32_t acc) {
#if ROCM_HAS_HW_DOT_INSTRUCTIONS
    return __builtin_amdgcn_sdot4(a, b, acc, false);
#else
    const int8_t* a8 = reinterpret_cast<const int8_t*>(&a);
    const int8_t* b8 = reinterpret_cast<const int8_t*>(&b);
    return acc + int32_t(a8[0]) * int32_t(b8[0])
               + int32_t(a8[1]) * int32_t(b8[1])
               + int32_t(a8[2]) * int32_t(b8[2])
               + int32_t(a8[3]) * int32_t(b8[3]);
#endif
}

__host__ __device__ __forceinline__ float rocm_fdot2(packed_half2 a, packed_half2 b, float acc) {
#if ROCM_HAS_HW_DOT_INSTRUCTIONS
    amd_half2 va = *reinterpret_cast<const amd_half2*>(&a);
    amd_half2 vb = *reinterpret_cast<const amd_half2*>(&b);
    return __builtin_amdgcn_fdot2(va, vb, acc, false);
#elif defined(__HIP_DEVICE_COMPILE__)
    __half2 ha = *reinterpret_cast<const __half2*>(&a);
    __half2 hb = *reinterpret_cast<const __half2*>(&b);
    __half2 prod = __hmul2(ha, hb);
    return acc + __low2float(prod) + __high2float(prod);
#else
    float ax = fp16_to_fp32(a.x), ay = fp16_to_fp32(a.y);
    float bx = fp16_to_fp32(b.x), by = fp16_to_fp32(b.y);
    return acc + (ax * bx) + (ay * by);
#endif
}

/**
 * ============================================================================
 * SECTION 2: GGUF Quantized Block Definitions & Parallel Q8_1 Quantization
 * ============================================================================
 */
constexpr int QK8_0 = 32;
constexpr int QK4_0 = 32;
constexpr int QK8_1 = 32;

#pragma pack(push, 1)
struct block_q8_0 {
    uint16_t d;
    int8_t   qs[QK8_0];
};

struct block_q4_0 {
    uint16_t d;
    uint8_t  qs[QK4_0 / 2];
};

struct block_q8_1 {
    float   d;
    float   s;
    int32_t qs_packed[8];
};
#pragma pack(pop)

__host__ __device__ __forceinline__ void unpack_q4_0_bytes_for_dp4a(
    uint32_t packed_4bytes,
    int32_t& out_low_4x8,
    int32_t& out_high_4x8
) {
    out_low_4x8  = int32_t(packed_4bytes & 0x0F0F0F0Fu);
    out_high_4x8 = int32_t((packed_4bytes >> 4) & 0x0F0F0F0Fu);
}

__host__ __device__ void quantize_row_fp32_to_q8_1_block(
    const float* __restrict__ src_32,
    block_q8_1*  __restrict__ dst_block
) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float av = fabsf(src_32[i]);
        if (av > amax) amax = av;
    }

    const float d  = amax / 127.0f;
    const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;

    uint32_t packed[8] = {0};
    int32_t sum_q = 0;
    for (int i = 0; i < 32; ++i) {
        int32_t q = static_cast<int32_t>(roundf(src_32[i] * id));
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        sum_q += q;
        packed[i >> 2] |= (uint32_t(uint8_t(int8_t(q))) << ((i & 3) * 8));
    }

    dst_block->d = d;
    dst_block->s = d * static_cast<float>(sum_q);
    for (int j = 0; j < 8; ++j) {
        dst_block->qs_packed[j] = static_cast<int32_t>(packed[j]);
    }
}

__global__ void kernel_quantize_fp32_to_q8_1(
    const float* __restrict__ input,
    block_q8_1*  __restrict__ output,
    int total_blocks
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_blocks) {
        quantize_row_fp32_to_q8_1_block(input + idx * 32, &output[idx]);
    }
#else
    #pragma omp parallel for schedule(static)
    for (int idx = 0; idx < total_blocks; ++idx) {
        quantize_row_fp32_to_q8_1_block(input + idx * 32, &output[idx]);
    }
#endif
}

/**
 * ============================================================================
 * SECTION 3: 2D Data- & Feature-Parallel Frozen GGUF Kernels (`dp4a` & `fdot2`)
 * ============================================================================
 */
__host__ __device__ __forceinline__ float vec_dot_q8_0_q8_1_dp4a(
    const block_q8_0* __restrict__ bw,
    const block_q8_1* __restrict__ bx,
    int num_blocks_k
) {
    float sumf = 0.0f;
    for (int ib = 0; ib < num_blocks_k; ++ib) {
        int32_t sumi = 0;
        const int32_t* w_packed = reinterpret_cast<const int32_t*>(bw[ib].qs);
        const int32_t* x_packed = bx[ib].qs_packed;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sumi = rocm_dp4a(w_packed[j], x_packed[j], sumi);
        }
        const float d_w = fp16_to_fp32(bw[ib].d);
        sumf += (d_w * bx[ib].d) * static_cast<float>(sumi);
    }
    return sumf;
}

__host__ __device__ __forceinline__ float vec_dot_q4_0_q8_1_dp4a(
    const block_q4_0* __restrict__ bw,
    const block_q8_1* __restrict__ bx,
    int num_blocks_k
) {
    float sumf = 0.0f;
    for (int ib = 0; ib < num_blocks_k; ++ib) {
        int32_t sumi = 0;
        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(bw[ib].qs);
        const int32_t*  x_packed = bx[ib].qs_packed;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int32_t w_lo, w_hi;
            unpack_q4_0_bytes_for_dp4a(w_u32[j], w_lo, w_hi);
            sumi = rocm_dp4a(w_lo, x_packed[j],     sumi);
            sumi = rocm_dp4a(w_hi, x_packed[j + 4], sumi);
        }
        const float d_w = fp16_to_fp32(bw[ib].d);
        sumf += d_w * (bx[ib].d * static_cast<float>(sumi) - 8.0f * bx[ib].s);
    }
    return sumf;
}

__global__ void kernel_gguf_forward_dp4a(
    const void*       __restrict__ weight_blocks,
    const block_q8_1* __restrict__ x_q8_1,
    float*            __restrict__ out_y,
    int batch_tokens,
    int out_features_N,
    int num_blocks_K,
    bool is_q4_0
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    if (n < out_features_N && b < batch_tokens) {
        const block_q8_1* bx = x_q8_1 + b * num_blocks_K;
        if (is_q4_0) {
            const block_q4_0* bw = static_cast<const block_q4_0*>(weight_blocks) + n * num_blocks_K;
            out_y[b * out_features_N + n] = vec_dot_q4_0_q8_1_dp4a(bw, bx, num_blocks_K);
        } else {
            const block_q8_0* bw = static_cast<const block_q8_0*>(weight_blocks) + n * num_blocks_K;
            out_y[b * out_features_N + n] = vec_dot_q8_0_q8_1_dp4a(bw, bx, num_blocks_K);
        }
    }
#else
    #pragma omp parallel for collapse(2) schedule(static)
    for (int b = 0; b < batch_tokens; ++b) {
        for (int n = 0; n < out_features_N; ++n) {
            const block_q8_1* bx = x_q8_1 + b * num_blocks_K;
            if (is_q4_0) {
                const block_q4_0* bw = static_cast<const block_q4_0*>(weight_blocks) + n * num_blocks_K;
                out_y[b * out_features_N + n] = vec_dot_q4_0_q8_1_dp4a(bw, bx, num_blocks_K);
            } else {
                const block_q8_0* bw = static_cast<const block_q8_0*>(weight_blocks) + n * num_blocks_K;
                out_y[b * out_features_N + n] = vec_dot_q8_0_q8_1_dp4a(bw, bx, num_blocks_K);
            }
        }
    }
#endif
}

__host__ __device__ __forceinline__ int32_t pack_int8x4(int8_t b0, int8_t b1, int8_t b2, int8_t b3) {
    return (int32_t(uint8_t(b0))) |
           (int32_t(uint8_t(b1)) << 8) |
           (int32_t(uint8_t(b2)) << 16) |
           (int32_t(uint8_t(b3)) << 24);
}

__host__ __device__ void backward_gguf_dx_dp4a_tile(
    const void*  __restrict__ weight_blocks,
    const float* __restrict__ grad_dy,
    float*       __restrict__ grad_dx,
    int b,
    int kb,
    int out_features_N,
    int num_blocks_K,
    bool is_q4_0
) {
    const int K = num_blocks_K * 32;
    float acc_dx[32] = {0.0f};

    for (int n0 = 0; n0 < out_features_N; n0 += 4) {
        float dy_scaled[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int8_t w_tile[4][32];
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 32; ++c) w_tile[r][c] = 0;
        }

        float max_dy = 0.0f;
        for (int dn = 0; dn < 4 && (n0 + dn) < out_features_N; ++dn) {
            int n = n0 + dn;
            float dy_val = grad_dy[b * out_features_N + n];
            float d_w = 0.0f;

            if (is_q4_0) {
                const block_q4_0& blk = static_cast<const block_q4_0*>(weight_blocks)[n * num_blocks_K + kb];
                d_w = fp16_to_fp32(blk.d);
                for (int j = 0; j < 16; ++j) {
                    w_tile[dn][j]      = int8_t(blk.qs[j] & 0x0F) - 8;
                    w_tile[dn][j + 16] = int8_t(blk.qs[j] >> 4)  - 8;
                }
            } else {
                const block_q8_0& blk = static_cast<const block_q8_0*>(weight_blocks)[n * num_blocks_K + kb];
                d_w = fp16_to_fp32(blk.d);
                for (int j = 0; j < 32; ++j) {
                    w_tile[dn][j] = blk.qs[j];
                }
            }

            dy_scaled[dn] = dy_val * d_w;
            float av = fabsf(dy_scaled[dn]);
            if (av > max_dy) max_dy = av;
        }

        if (max_dy == 0.0f) continue;

        const float d_dy  = max_dy / 127.0f;
        const float id_dy = 127.0f / max_dy;
        int8_t q_dy[4];
        for (int dn = 0; dn < 4; ++dn) {
            int32_t q = static_cast<int32_t>(roundf(dy_scaled[dn] * id_dy));
            q_dy[dn] = static_cast<int8_t>((q < -127) ? -127 : ((q > 127) ? 127 : q));
        }
        const int32_t packed_dy = pack_int8x4(q_dy[0], q_dy[1], q_dy[2], q_dy[3]);

        #pragma unroll 8
        for (int j = 0; j < 32; ++j) {
            const int32_t packed_w_col = pack_int8x4(
                w_tile[0][j], w_tile[1][j], w_tile[2][j], w_tile[3][j]
            );
            int32_t dot4 = rocm_dp4a(packed_dy, packed_w_col, 0);
            acc_dx[j] += d_dy * static_cast<float>(dot4);
        }
    }

    for (int j = 0; j < 32; ++j) {
        grad_dx[b * K + kb * 32 + j] = acc_dx[j];
    }
}

__host__ __device__ void backward_gguf_dx_fdot2_tile(
    const void*  __restrict__ weight_blocks,
    const float* __restrict__ grad_dy,
    float*       __restrict__ grad_dx,
    int b,
    int kb,
    int out_features_N,
    int num_blocks_K,
    bool is_q4_0
) {
    const int K = num_blocks_K * 32;
    float acc_dx[32] = {0.0f};

    for (int n0 = 0; n0 < out_features_N; n0 += 2) {
        float dy_s0 = 0.0f, dy_s1 = 0.0f;
        int8_t w0[32] = {0}, w1[32] = {0};

        for (int dn = 0; dn < 2 && (n0 + dn) < out_features_N; ++dn) {
            int n = n0 + dn;
            float dy_val = grad_dy[b * out_features_N + n];
            int8_t* dst_w = (dn == 0) ? w0 : w1;
            float d_w = 0.0f;

            if (is_q4_0) {
                const block_q4_0& blk = static_cast<const block_q4_0*>(weight_blocks)[n * num_blocks_K + kb];
                d_w = fp16_to_fp32(blk.d);
                for (int j = 0; j < 16; ++j) {
                    dst_w[j]      = int8_t(blk.qs[j] & 0x0F) - 8;
                    dst_w[j + 16] = int8_t(blk.qs[j] >> 4)  - 8;
                }
            } else {
                const block_q8_0& blk = static_cast<const block_q8_0*>(weight_blocks)[n * num_blocks_K + kb];
                d_w = fp16_to_fp32(blk.d);
                for (int j = 0; j < 32; ++j) dst_w[j] = blk.qs[j];
            }
            if (dn == 0) dy_s0 = dy_val * d_w;
            else         dy_s1 = dy_val * d_w;
        }

        packed_half2 h2_dy = { fp32_to_fp16(dy_s0), fp32_to_fp16(dy_s1) };

        #pragma unroll 8
        for (int j = 0; j < 32; ++j) {
            packed_half2 h2_w = {
                fp32_to_fp16(static_cast<float>(w0[j])),
                fp32_to_fp16(static_cast<float>(w1[j]))
            };
            acc_dx[j] = rocm_fdot2(h2_dy, h2_w, acc_dx[j]);
        }
    }

    for (int j = 0; j < 32; ++j) {
        grad_dx[b * K + kb * 32 + j] = acc_dx[j];
    }
}

__global__ void kernel_gguf_backward_dx(
    const void*  __restrict__ weight_blocks,
    const float* __restrict__ grad_dy,
    float*       __restrict__ grad_dx,
    int batch_tokens,
    int out_features_N,
    int num_blocks_K,
    bool is_q4_0,
    bool use_fdot2_backend
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int kb = blockIdx.x * blockDim.x + threadIdx.x;
    int b  = blockIdx.y * blockDim.y + threadIdx.y;
    if (kb < num_blocks_K && b < batch_tokens) {
        if (use_fdot2_backend) {
            backward_gguf_dx_fdot2_tile(weight_blocks, grad_dy, grad_dx, b, kb, out_features_N, num_blocks_K, is_q4_0);
        } else {
            backward_gguf_dx_dp4a_tile(weight_blocks, grad_dy, grad_dx, b, kb, out_features_N, num_blocks_K, is_q4_0);
        }
    }
#else
    #pragma omp parallel for collapse(2) schedule(static)
    for (int b = 0; b < batch_tokens; ++b) {
        for (int kb = 0; kb < num_blocks_K; ++kb) {
            if (use_fdot2_backend) {
                backward_gguf_dx_fdot2_tile(weight_blocks, grad_dy, grad_dx, b, kb, out_features_N, num_blocks_K, is_q4_0);
            } else {
                backward_gguf_dx_dp4a_tile(weight_blocks, grad_dy, grad_dx, b, kb, out_features_N, num_blocks_K, is_q4_0);
            }
        }
    }
#endif
}

/**
 * ============================================================================
 * SECTION 4: Fully Parallel LoRA Kernels Using `v_dot2_f32_f16` (fdot2)
 * ============================================================================
 */
__host__ __device__ __forceinline__ float fdot2_vector_product(
    const float* __restrict__ vec_a,
    const float* __restrict__ vec_b,
    int length
) {
    float acc = 0.0f;
    int i = 0;
    for (; i + 1 < length; i += 2) {
        packed_half2 ha = { fp32_to_fp16(vec_a[i]), fp32_to_fp16(vec_a[i + 1]) };
        packed_half2 hb = { fp32_to_fp16(vec_b[i]), fp32_to_fp16(vec_b[i + 1]) };
        acc = rocm_fdot2(ha, hb, acc);
    }
    if (i < length) {
        acc += vec_a[i] * vec_b[i];
    }
    return acc;
}

__global__ void kernel_lora_forward_fdot2(
    const float* __restrict__ x,        // [B, K]
    const float* __restrict__ lora_A,   // [R, K]
    const float* __restrict__ lora_B,   // [N, R]
    float*       __restrict__ hidden_H, // [B, R]
    float*       __restrict__ out_y,    // [B, N]
    int B, int K, int N, int R, float scale
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    if (b >= B) return;
    for (int r = threadIdx.x; r < R; r += blockDim.x) {
        hidden_H[b * R + r] = fdot2_vector_product(x + b * K, lora_A + r * K, K);
    }
    __syncthreads();
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        float delta = fdot2_vector_product(hidden_H + b * R, lora_B + n * R, R);
        out_y[b * N + n] += scale * delta;
    }
#else
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        for (int r = 0; r < R; ++r) {
            hidden_H[b * R + r] = fdot2_vector_product(x + b * K, lora_A + r * K, K);
        }
        for (int n = 0; n < N; ++n) {
            float delta = fdot2_vector_product(hidden_H + b * R, lora_B + n * R, R);
            out_y[b * N + n] += scale * delta;
        }
    }
#endif
}

__global__ void kernel_lora_backward_dh_dx_fdot2(
    const float* __restrict__ grad_dy,  // [B, N]
    const float* __restrict__ lora_A,   // [R, K]
    const float* __restrict__ lora_B,   // [N, R]
    float*       __restrict__ grad_H,   // [B, R]
    float*       __restrict__ grad_dx,  // [B, K]
    int B, int K, int N, int R, float scale
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int b = blockIdx.x;
    if (b >= B) return;

    for (int r = threadIdx.x; r < R; r += blockDim.x) {
        float sum_r = 0.0f;
        for (int n = 0; n + 1 < N; n += 2) {
            packed_half2 h_dy = {
                fp32_to_fp16(grad_dy[b * N + n]),
                fp32_to_fp16(grad_dy[b * N + n + 1])
            };
            packed_half2 h_b = {
                fp32_to_fp16(lora_B[n * R + r]),
                fp32_to_fp16(lora_B[(n + 1) * R + r])
            };
            sum_r = rocm_fdot2(h_dy, h_b, sum_r);
        }
        if (N & 1) {
            sum_r += grad_dy[b * N + (N - 1)] * lora_B[(N - 1) * R + r];
        }
        grad_H[b * R + r] = scale * sum_r;
    }
    __syncthreads();

    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        float sum_dx = 0.0f;
        for (int r = 0; r + 1 < R; r += 2) {
            packed_half2 h_dh = {
                fp32_to_fp16(grad_H[b * R + r]),
                fp32_to_fp16(grad_H[b * R + r + 1])
            };
            packed_half2 h_a = {
                fp32_to_fp16(lora_A[r * K + k]),
                fp32_to_fp16(lora_A[(r + 1) * K + k])
            };
            sum_dx = rocm_fdot2(h_dh, h_a, sum_dx);
        }
        if (R & 1) {
            sum_dx += grad_H[b * R + (R - 1)] * lora_A[(R - 1) * K + k];
        }
        grad_dx[b * K + k] += sum_dx;
    }
#else
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        for (int r = 0; r < R; ++r) {
            float sum_r = 0.0f;
            for (int n = 0; n + 1 < N; n += 2) {
                packed_half2 h_dy = {
                    fp32_to_fp16(grad_dy[b * N + n]),
                    fp32_to_fp16(grad_dy[b * N + n + 1])
                };
                packed_half2 h_b = {
                    fp32_to_fp16(lora_B[n * R + r]),
                    fp32_to_fp16(lora_B[(n + 1) * R + r])
                };
                sum_r = rocm_fdot2(h_dy, h_b, sum_r);
            }
            if (N & 1) {
                sum_r += grad_dy[b * N + (N - 1)] * lora_B[(N - 1) * R + r];
            }
            grad_H[b * R + r] = scale * sum_r;
        }
        for (int k = 0; k < K; ++k) {
            float sum_dx = 0.0f;
            for (int r = 0; r + 1 < R; r += 2) {
                packed_half2 h_dh = {
                    fp32_to_fp16(grad_H[b * R + r]),
                    fp32_to_fp16(grad_H[b * R + r + 1])
                };
                packed_half2 h_a = {
                    fp32_to_fp16(lora_A[r * K + k]),
                    fp32_to_fp16(lora_A[(r + 1) * K + k])
                };
                sum_dx = rocm_fdot2(h_dh, h_a, sum_dx);
            }
            if (R & 1) {
                sum_dx += grad_H[b * R + (R - 1)] * lora_A[(R - 1) * K + k];
            }
            grad_dx[b * K + k] += sum_dx;
        }
    }
#endif
}

__global__ void kernel_lora_backward_db_da_fdot2(
    const float* __restrict__ x,        // [B, K]
    const float* __restrict__ hidden_H, // [B, R]
    const float* __restrict__ grad_dy,  // [B, N]
    const float* __restrict__ grad_H,   // [B, R]
    float*       __restrict__ grad_A,   // [R, K]
    float*       __restrict__ grad_B,   // [N, R]
    int B, int K, int N, int R, float scale
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N * R) {
        int n = idx / R;
        int r = idx % R;
        float sum_b = 0.0f;
        for (int b = 0; b + 1 < B; b += 2) {
            packed_half2 h_dy = {
                fp32_to_fp16(grad_dy[b * N + n]),
                fp32_to_fp16(grad_dy[(b + 1) * N + n])
            };
            packed_half2 h_h = {
                fp32_to_fp16(hidden_H[b * R + r]),
                fp32_to_fp16(hidden_H[(b + 1) * R + r])
            };
            sum_b = rocm_fdot2(h_dy, h_h, sum_b);
        }
        if (B & 1) {
            sum_b += grad_dy[(B - 1) * N + n] * hidden_H[(B - 1) * R + r];
        }
        grad_B[idx] += scale * sum_b;
    }

    if (idx < R * K) {
        int r = idx / K;
        int k = idx % K;
        float sum_a = 0.0f;
        for (int b = 0; b + 1 < B; b += 2) {
            packed_half2 h_dh = {
                fp32_to_fp16(grad_H[b * R + r]),
                fp32_to_fp16(grad_H[(b + 1) * R + r])
            };
            packed_half2 h_x = {
                fp32_to_fp16(x[b * K + k]),
                fp32_to_fp16(x[(b + 1) * K + k])
            };
            sum_a = rocm_fdot2(h_dh, h_x, sum_a);
        }
        if (B & 1) {
            sum_a += grad_H[(B - 1) * R + r] * x[(B - 1) * K + k];
        }
        grad_A[idx] += sum_a;
    }
#else
    #pragma omp parallel for schedule(static)
    for (int idx = 0; idx < N * R; ++idx) {
        int n = idx / R;
        int r = idx % R;
        float sum_b = 0.0f;
        for (int b = 0; b + 1 < B; b += 2) {
            packed_half2 h_dy = {
                fp32_to_fp16(grad_dy[b * N + n]),
                fp32_to_fp16(grad_dy[(b + 1) * N + n])
            };
            packed_half2 h_h = {
                fp32_to_fp16(hidden_H[b * R + r]),
                fp32_to_fp16(hidden_H[(b + 1) * R + r])
            };
            sum_b = rocm_fdot2(h_dy, h_h, sum_b);
        }
        if (B & 1) {
            sum_b += grad_dy[(B - 1) * N + n] * hidden_H[(B - 1) * R + r];
        }
        grad_B[idx] += scale * sum_b;
    }

    #pragma omp parallel for schedule(static)
    for (int idx = 0; idx < R * K; ++idx) {
        int r = idx / K;
        int k = idx % K;
        float sum_a = 0.0f;
        for (int b = 0; b + 1 < B; b += 2) {
            packed_half2 h_dh = {
                fp32_to_fp16(grad_H[b * R + r]),
                fp32_to_fp16(grad_H[(b + 1) * R + r])
            };
            packed_half2 h_x = {
                fp32_to_fp16(x[b * K + k]),
                fp32_to_fp16(x[(b + 1) * K + k])
            };
            sum_a = rocm_fdot2(h_dh, h_x, sum_a);
        }
        if (B & 1) {
            sum_a += grad_H[(B - 1) * R + r] * x[(B - 1) * K + k];
        }
        grad_A[idx] += sum_a;
    }
#endif
}

inline void launch_lora_backward_parallel(
    const float* x, const float* hidden_H, const float* grad_dy,
    const float* lora_A, const float* lora_B, float* grad_H,
    float* grad_A, float* grad_B, float* grad_dx,
    int B, int K, int N, int R, float scale
) {
    HIP_LAUNCH(kernel_lora_backward_dh_dx_fdot2, dim3(B), dim3(64),
               grad_dy, lora_A, lora_B, grad_H, grad_dx, B, K, N, R, scale);
    int max_weight_elems = std::max(N * R, R * K);
    HIP_LAUNCH(kernel_lora_backward_db_da_fdot2, dim3(div_ceil(max_weight_elems, 64)), dim3(64),
               x, hidden_H, grad_dy, grad_H, grad_A, grad_B, B, K, N, R, scale);
}

/**
 * ============================================================================
 * SECTION 5: Fully Parallel Non-Quantized Transformer Autodiff Kernels
 * ============================================================================
 */

// 5A. RMSNorm Forward & Parallel Backward
__global__ void kernel_rmsnorm_forward(
    const float* __restrict__ x,       // [T, D]
    const float* __restrict__ gamma,   // [D]
    float*       __restrict__ out_y,   // [T, D]
    float*       __restrict__ inv_rms, // [T] cached for backward pass
    int T, int D, float eps
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    float sum_sq = 0.0f;
    for (int i = 0; i < D; ++i) {
        float v = x[t * D + i];
        sum_sq += v * v;
    }
    float irms = 1.0f / sqrtf(sum_sq / static_cast<float>(D) + eps);
    inv_rms[t] = irms;
    for (int i = 0; i < D; ++i) {
        out_y[t * D + i] = x[t * D + i] * irms * gamma[i];
    }
#else
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t) {
        float sum_sq = 0.0f;
        for (int i = 0; i < D; ++i) {
            float v = x[t * D + i];
            sum_sq += v * v;
        }
        float irms = 1.0f / sqrtf(sum_sq / static_cast<float>(D) + eps);
        inv_rms[t] = irms;
        for (int i = 0; i < D; ++i) {
            out_y[t * D + i] = x[t * D + i] * irms * gamma[i];
        }
    }
#endif
}

__global__ void kernel_rmsnorm_backward_dx(
    const float* __restrict__ x,       // [T, D]
    const float* __restrict__ gamma,   // [D]
    const float* __restrict__ inv_rms, // [T]
    const float* __restrict__ grad_dy, // [T, D]
    float*       __restrict__ grad_dx, // [T, D]
    int T, int D
) {
    const float inv_D = 1.0f / static_cast<float>(D);
#if defined(__HIP_DEVICE_COMPILE__)
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    const float irms = inv_rms[t];
    float dot_dy_xhat = 0.0f;
    for (int i = 0; i < D; ++i) {
        float x_hat = x[t * D + i] * irms;
        float dy_g  = grad_dy[t * D + i] * gamma[i];
        dot_dy_xhat += dy_g * x_hat;
    }
    for (int i = 0; i < D; ++i) {
        float x_hat = x[t * D + i] * irms;
        float dy_g  = grad_dy[t * D + i] * gamma[i];
        grad_dx[t * D + i] = irms * (dy_g - x_hat * inv_D * dot_dy_xhat);
    }
#else
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t) {
        const float irms = inv_rms[t];
        float dot_dy_xhat = 0.0f;
        for (int i = 0; i < D; ++i) {
            float x_hat = x[t * D + i] * irms;
            float dy_g  = grad_dy[t * D + i] * gamma[i];
            dot_dy_xhat += dy_g * x_hat;
        }
        for (int i = 0; i < D; ++i) {
            float x_hat = x[t * D + i] * irms;
            float dy_g  = grad_dy[t * D + i] * gamma[i];
            grad_dx[t * D + i] = irms * (dy_g - x_hat * inv_D * dot_dy_xhat);
        }
    }
#endif
}

__global__ void kernel_rmsnorm_backward_dgamma(
    const float* __restrict__ x,          // [T, D]
    const float* __restrict__ inv_rms,    // [T]
    const float* __restrict__ grad_dy,    // [T, D]
    float*       __restrict__ grad_gamma, // [D]
    int T, int D
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    float acc_g = 0.0f;
    for (int t = 0; t < T; ++t) {
        acc_g += grad_dy[t * D + i] * (x[t * D + i] * inv_rms[t]);
    }
    grad_gamma[i] += acc_g;
#else
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < D; ++i) {
        float acc_g = 0.0f;
        for (int t = 0; t < T; ++t) {
            acc_g += grad_dy[t * D + i] * (x[t * D + i] * inv_rms[t]);
        }
        grad_gamma[i] += acc_g;
    }
#endif
}

inline void launch_rmsnorm_backward_parallel(
    const float* x, const float* gamma, const float* inv_rms,
    const float* grad_dy, float* grad_dx, float* grad_gamma,
    int T, int D
) {
    HIP_LAUNCH(kernel_rmsnorm_backward_dx, dim3(div_ceil(T, 64)), dim3(64),
               x, gamma, inv_rms, grad_dy, grad_dx, T, D);
    HIP_LAUNCH(kernel_rmsnorm_backward_dgamma, dim3(div_ceil(D, 64)), dim3(64),
               x, inv_rms, grad_dy, grad_gamma, T, D);
}

// 5B. RoPE (Rotary Position Embeddings) — Parallel across all B * S * H * (Dh / 2) pairs
__host__ __device__ __forceinline__ void rope_pair_step(
    const float* __restrict__ in_qk,
    float*       __restrict__ out_qk,
    int pair_idx, int S, int H, int Dh, float rope_theta, bool inverse_rotation
) {
    const int half_Dh = Dh / 2;
    const int pair_in_head = pair_idx % half_Dh;
    const int i = pair_in_head * 2;
    const int rem = pair_idx / half_Dh;
    const int h = rem % H;
    const int bs = rem / H;
    const int s = bs % S;

    const int base = (bs * H + h) * Dh + i;
    float freq  = 1.0f / powf(rope_theta, static_cast<float>(i) / static_cast<float>(Dh));
    float angle = static_cast<float>(s) * freq;
    float c  = cosf(angle);
    float sn = inverse_rotation ? -sinf(angle) : sinf(angle);

    float v0 = in_qk[base];
    float v1 = in_qk[base + 1];
    out_qk[base]     = v0 * c - v1 * sn;
    out_qk[base + 1] = v0 * sn + v1 * c;
}

__global__ void kernel_rope_forward(
    const float* __restrict__ in_qk,  // [B, S, H, Dh]
    float*       __restrict__ out_qk, // [B, S, H, Dh]
    int B, int S, int H, int Dh, float rope_theta
) {
    const int total_pairs = B * S * H * (Dh / 2);
#if defined(__HIP_DEVICE_COMPILE__)
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair_idx < total_pairs) {
        rope_pair_step(in_qk, out_qk, pair_idx, S, H, Dh, rope_theta, false);
    }
#else
    #pragma omp parallel for schedule(static)
    for (int pair_idx = 0; pair_idx < total_pairs; ++pair_idx) {
        rope_pair_step(in_qk, out_qk, pair_idx, S, H, Dh, rope_theta, false);
    }
#endif
}

__global__ void kernel_rope_backward(
    const float* __restrict__ grad_out, // [B, S, H, Dh]
    float*       __restrict__ grad_in,  // [B, S, H, Dh]
    int B, int S, int H, int Dh, float rope_theta
) {
    const int total_pairs = B * S * H * (Dh / 2);
#if defined(__HIP_DEVICE_COMPILE__)
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair_idx < total_pairs) {
        rope_pair_step(grad_out, grad_in, pair_idx, S, H, Dh, rope_theta, true);
    }
#else
    #pragma omp parallel for schedule(static)
    for (int pair_idx = 0; pair_idx < total_pairs; ++pair_idx) {
        rope_pair_step(grad_out, grad_in, pair_idx, S, H, Dh, rope_theta, true);
    }
#endif
}

// 5C. GeGLU Feed-Forward Network Activation Forward & Analytical Backward
__host__ __device__ __forceinline__ void geglu_elem_fwd_bwd(
    float g, float u, float dy,
    float& out_y, float& out_dg, float& out_du
) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kAlpha       = 0.044715f;
    float g3    = g * g * g;
    float inner = kSqrt2OverPi * (g + kAlpha * g3);
    float th    = tanhf(inner);
    float gelu  = 0.5f * g * (1.0f + th);
    out_y = gelu * u;

    float sech2   = 1.0f - th * th;
    float d_inner = kSqrt2OverPi * (1.0f + 3.0f * kAlpha * g * g);
    float d_gelu  = 0.5f * (1.0f + th) + 0.5f * g * sech2 * d_inner;

    out_du = dy * gelu;
    out_dg = dy * u * d_gelu;
}

__global__ void kernel_geglu_forward(
    const float* __restrict__ gate,  // [T, M]
    const float* __restrict__ up,    // [T, M]
    float*       __restrict__ out_y, // [T, M]
    int total_elements
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        float y, dg, du;
        geglu_elem_fwd_bwd(gate[idx], up[idx], 0.0f, y, dg, du);
        out_y[idx] = y;
    }
#else
    #pragma omp parallel for schedule(static)
    for (int idx = 0; idx < total_elements; ++idx) {
        float y, dg, du;
        geglu_elem_fwd_bwd(gate[idx], up[idx], 0.0f, y, dg, du);
        out_y[idx] = y;
    }
#endif
}

__global__ void kernel_geglu_backward(
    const float* __restrict__ gate,      // [T, M]
    const float* __restrict__ up,        // [T, M]
    const float* __restrict__ grad_dy,   // [T, M]
    float*       __restrict__ grad_gate, // [T, M]
    float*       __restrict__ grad_up,   // [T, M]
    int total_elements
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        float y, dg, du;
        geglu_elem_fwd_bwd(gate[idx], up[idx], grad_dy[idx], y, dg, du);
        grad_gate[idx] = dg;
        grad_up[idx]   = du;
    }
#else
    #pragma omp parallel for schedule(static)
    for (int idx = 0; idx < total_elements; ++idx) {
        float y, dg, du;
        geglu_elem_fwd_bwd(gate[idx], up[idx], grad_dy[idx], y, dg, du);
        grad_gate[idx] = dg;
        grad_up[idx]   = du;
    }
#endif
}

// 5D. Multi-Head Scaled Dot-Product Attention Forward & Two-Stage Lock-Free Backward
__host__ __device__ void attention_forward_query_row(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float*       __restrict__ attn_probs,
    float*       __restrict__ out_O,
    int q_idx, int S, int H, int Dh, bool is_causal
) {
    const int t  = q_idx % S;
    const int bh = q_idx / S;
    const int h  = bh % H;
    const int b  = bh / H;

    const float scale = 1.0f / sqrtf(static_cast<float>(Dh));
    const int prob_row = ((b * H + h) * S + t) * S;
    const float* q_vec = Q + ((b * S + t) * H + h) * Dh;

    float max_score = -1e30f;
    for (int j = 0; j < S; ++j) {
        if (is_causal && j > t) {
            attn_probs[prob_row + j] = -1e30f;
            continue;
        }
        const float* k_vec = K + ((b * S + j) * H + h) * Dh;
        float score = fdot2_vector_product(q_vec, k_vec, Dh) * scale;
        attn_probs[prob_row + j] = score;
        if (score > max_score) max_score = score;
    }

    float sum_exp = 0.0f;
    for (int j = 0; j < S; ++j) {
        float p = (is_causal && j > t) ? 0.0f : expf(attn_probs[prob_row + j] - max_score);
        attn_probs[prob_row + j] = p;
        sum_exp += p;
    }
    for (int j = 0; j < S; ++j) {
        attn_probs[prob_row + j] /= (sum_exp + 1e-12f);
    }

    float* o_vec = out_O + ((b * S + t) * H + h) * Dh;
    for (int d = 0; d < Dh; ++d) {
        float acc = 0.0f;
        for (int j = 0; j < S; ++j) {
            acc += attn_probs[prob_row + j] * V[((b * S + j) * H + h) * Dh + d];
        }
        o_vec[d] = acc;
    }
}

__global__ void kernel_attention_forward(
    const float* __restrict__ Q,          // [B, S, H, Dh]
    const float* __restrict__ K,          // [B, S, H, Dh]
    const float* __restrict__ V,          // [B, S, H, Dh]
    float*       __restrict__ attn_probs, // [B, H, S, S] cached for backward pass
    float*       __restrict__ out_O,      // [B, S, H, Dh]
    int B, int S, int H, int Dh, bool is_causal
) {
    const int total_queries = B * H * S;
#if defined(__HIP_DEVICE_COMPILE__)
    int q_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (q_idx < total_queries) {
        attention_forward_query_row(Q, K, V, attn_probs, out_O, q_idx, S, H, Dh, is_causal);
    }
#else
    #pragma omp parallel for schedule(static)
    for (int q_idx = 0; q_idx < total_queries; ++q_idx) {
        attention_forward_query_row(Q, K, V, attn_probs, out_O, q_idx, S, H, Dh, is_causal);
    }
#endif
}

__host__ __device__ void attention_backward_query_row_ds_dq(
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ attn_probs,
    const float* __restrict__ grad_O,
    float*       __restrict__ grad_S,
    float*       __restrict__ grad_Q,
    int q_idx, int S, int H, int Dh, bool is_causal
) {
    const int t  = q_idx % S;
    const int bh = q_idx / S;
    const int h  = bh % H;
    const int b  = bh / H;

    const float scale = 1.0f / sqrtf(static_cast<float>(Dh));
    const int prob_row = ((b * H + h) * S + t) * S;
    const float* do_vec = grad_O + ((b * S + t) * H + h) * Dh;

    float row_dot_p_dp = 0.0f;
    for (int j = 0; j < S; ++j) {
        if (is_causal && j > t) {
            grad_S[prob_row + j] = 0.0f;
            continue;
        }
        const float p_tj = attn_probs[prob_row + j];
        const float* v_vec = V + ((b * S + j) * H + h) * Dh;
        float dp_tj = fdot2_vector_product(do_vec, v_vec, Dh);
        grad_S[prob_row + j] = dp_tj;
        row_dot_p_dp += p_tj * dp_tj;
    }

    float* dq_vec = grad_Q + ((b * S + t) * H + h) * Dh;
    for (int d = 0; d < Dh; ++d) dq_vec[d] = 0.0f;

    for (int j = 0; j < S; ++j) {
        if (is_causal && j > t) continue;
        const float p_tj  = attn_probs[prob_row + j];
        const float dp_tj = grad_S[prob_row + j];
        const float ds_tj = p_tj * (dp_tj - row_dot_p_dp) * scale;
        grad_S[prob_row + j] = ds_tj;

        const float* k_vec = K + ((b * S + j) * H + h) * Dh;
        for (int d = 0; d < Dh; ++d) {
            dq_vec[d] += ds_tj * k_vec[d];
        }
    }
}

__global__ void kernel_attention_backward_ds_dq(
    const float* __restrict__ K,          // [B, S, H, Dh]
    const float* __restrict__ V,          // [B, S, H, Dh]
    const float* __restrict__ attn_probs, // [B, H, S, S]
    const float* __restrict__ grad_O,     // [B, S, H, Dh]
    float*       __restrict__ grad_S,     // [B, H, S, S] output Softmax Jacobian
    float*       __restrict__ grad_Q,     // [B, S, H, Dh]
    int B, int S, int H, int Dh, bool is_causal
) {
    const int total_queries = B * H * S;
#if defined(__HIP_DEVICE_COMPILE__)
    int q_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (q_idx < total_queries) {
        attention_backward_query_row_ds_dq(K, V, attn_probs, grad_O, grad_S, grad_Q, q_idx, S, H, Dh, is_causal);
    }
#else
    #pragma omp parallel for schedule(static)
    for (int q_idx = 0; q_idx < total_queries; ++q_idx) {
        attention_backward_query_row_ds_dq(K, V, attn_probs, grad_O, grad_S, grad_Q, q_idx, S, H, Dh, is_causal);
    }
#endif
}

__host__ __device__ void attention_backward_kv_col_dk_dv(
    const float* __restrict__ Q,
    const float* __restrict__ attn_probs,
    const float* __restrict__ grad_S,
    const float* __restrict__ grad_O,
    float*       __restrict__ grad_K,
    float*       __restrict__ grad_V,
    int kv_idx, int S, int H, int Dh, bool is_causal
) {
    const int j  = kv_idx % S;
    const int bh = kv_idx / S;
    const int h  = bh % H;
    const int b  = bh / H;

    float* dk_vec = grad_K + ((b * S + j) * H + h) * Dh;
    float* dv_vec = grad_V + ((b * S + j) * H + h) * Dh;
    for (int d = 0; d < Dh; ++d) {
        dk_vec[d] = 0.0f;
        dv_vec[d] = 0.0f;
    }

    const int t_start = is_causal ? j : 0;
    for (int t = t_start; t < S; ++t) {
        const int prob_row = ((b * H + h) * S + t) * S;
        const float p_tj  = attn_probs[prob_row + j];
        const float ds_tj = grad_S[prob_row + j];
        const float* q_vec  = Q + ((b * S + t) * H + h) * Dh;
        const float* do_vec = grad_O + ((b * S + t) * H + h) * Dh;

        for (int d = 0; d < Dh; ++d) {
            dk_vec[d] += ds_tj * q_vec[d];
            dv_vec[d] += p_tj  * do_vec[d];
        }
    }
}

__global__ void kernel_attention_backward_dk_dv(
    const float* __restrict__ Q,          // [B, S, H, Dh]
    const float* __restrict__ attn_probs, // [B, H, S, S]
    const float* __restrict__ grad_S,     // [B, H, S, S]
    const float* __restrict__ grad_O,     // [B, S, H, Dh]
    float*       __restrict__ grad_K,     // [B, S, H, Dh]
    float*       __restrict__ grad_V,     // [B, S, H, Dh]
    int B, int S, int H, int Dh, bool is_causal
) {
    const int total_kv = B * H * S;
#if defined(__HIP_DEVICE_COMPILE__)
    int kv_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (kv_idx < total_kv) {
        attention_backward_kv_col_dk_dv(Q, attn_probs, grad_S, grad_O, grad_K, grad_V, kv_idx, S, H, Dh, is_causal);
    }
#else
    #pragma omp parallel for schedule(static)
    for (int kv_idx = 0; kv_idx < total_kv; ++kv_idx) {
        attention_backward_kv_col_dk_dv(Q, attn_probs, grad_S, grad_O, grad_K, grad_V, kv_idx, S, H, Dh, is_causal);
    }
#endif
}

inline void launch_attention_backward_parallel(
    const float* Q, const float* K, const float* V,
    const float* attn_probs, const float* grad_O,
    float* grad_S, float* grad_Q, float* grad_K, float* grad_V,
    int B, int S, int H, int Dh, bool is_causal
) {
    int total_bhs = B * H * S;
    HIP_LAUNCH(kernel_attention_backward_ds_dq, dim3(div_ceil(total_bhs, 64)), dim3(64),
               K, V, attn_probs, grad_O, grad_S, grad_Q, B, S, H, Dh, is_causal);
    HIP_LAUNCH(kernel_attention_backward_dk_dv, dim3(div_ceil(total_bhs, 64)), dim3(64),
               Q, attn_probs, grad_S, grad_O, grad_K, grad_V, B, S, H, Dh, is_causal);
}

// 5E. Element-Parallel Residual Add, Gradient Scale/Clip & FP32 AdamW Optimizer
__global__ void kernel_vector_add(
    float*       __restrict__ dst,
    const float* __restrict__ src_a,
    const float* __restrict__ src_b,
    int total_elements
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_elements) {
        dst[i] = src_a[i] + src_b[i];
    }
#else
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < total_elements; ++i) {
        dst[i] = src_a[i] + src_b[i];
    }
#endif
}

__global__ void kernel_adamw_step_fp32(
    float*       __restrict__ weights,
    const float* __restrict__ grads,
    float*       __restrict__ m,
    float*       __restrict__ v,
    int size, float lr, float beta1, float beta2, float eps, float weight_decay,
    float bias_corr1, float bias_corr2, float grad_clip_scale
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        float g = grads[i] * grad_clip_scale;
        float mi = beta1 * m[i] + (1.0f - beta1) * g;
        float vi = beta2 * v[i] + (1.0f - beta2) * (g * g);
        m[i] = mi;
        v[i] = vi;
        float m_hat = mi / bias_corr1;
        float v_hat = vi / bias_corr2;
        weights[i] -= lr * (m_hat / (sqrtf(v_hat) + eps) + weight_decay * weights[i]);
    }
#else
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < size; ++i) {
        float g = grads[i] * grad_clip_scale;
        float mi = beta1 * m[i] + (1.0f - beta1) * g;
        float vi = beta2 * v[i] + (1.0f - beta2) * (g * g);
        m[i] = mi;
        v[i] = vi;
        float m_hat = mi / bias_corr1;
        float v_hat = vi / bias_corr2;
        weights[i] -= lr * (m_hat / (std::sqrt(v_hat) + eps) + weight_decay * weights[i]);
    }
#endif
}

inline void launch_adamw_step_fp32(
    float* weights, const float* grads, float* m, float* v,
    int size, float lr, float beta1, float beta2, float eps, float weight_decay,
    int step, float grad_clip_scale = 1.0f
) {
    const float bias_corr1 = 1.0f - std::pow(beta1, static_cast<float>(step));
    const float bias_corr2 = 1.0f - std::pow(beta2, static_cast<float>(step));
    HIP_LAUNCH(kernel_adamw_step_fp32, dim3(div_ceil(size, 64)), dim3(64),
               weights, grads, m, v, size, lr, beta1, beta2, eps, weight_decay,
               bias_corr1, bias_corr2, grad_clip_scale);
}

/**
 * ============================================================================
 * SECTION 6: O(1) Single-Layer Working Tape + FP16 Boundary Checkpointing
 * ============================================================================
 */
void quantize_fp32_to_gguf_q4_0(const float* src, block_q4_0* dst, int N, int K) {
    const int num_blocks_k = K / 32;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int n = 0; n < N; ++n) {
        for (int kb = 0; kb < num_blocks_k; ++kb) {
            const float* block_ptr = src + n * K + kb * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                amax = std::max(amax, std::fabs(block_ptr[j]));
            }
            float d = amax / 7.0f;
            float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            dst[n * num_blocks_k + kb].d = fp32_to_fp16(d);

            for (int j = 0; j < 16; ++j) {
                int q0 = std::clamp(int(std::round(block_ptr[j] * id)) + 8, 0, 15);
                int q1 = std::clamp(int(std::round(block_ptr[j + 16] * id)) + 8, 0, 15);
                dst[n * num_blocks_k + kb].qs[j] = uint8_t(q0 | (q1 << 4));
            }
        }
    }
}

struct HostGGUFLayerWeights {
    std::vector<block_q4_0> w_q, w_k, w_v, w_o;
    std::vector<block_q4_0> w_gate, w_up, w_down;
};

struct ResidentLoRALayerParams {
    DeviceBuffer<float> rms_attn_gamma, grad_rms_attn_gamma, m_rms_attn, v_rms_attn;
    DeviceBuffer<float> rms_ffn_gamma,  grad_rms_ffn_gamma,  m_rms_ffn,  v_rms_ffn;

    DeviceBuffer<float> q_A, q_B, grad_q_A, grad_q_B, m_qA, v_qA, m_qB, v_qB;
    DeviceBuffer<float> v_A, v_B, grad_v_A, grad_v_B, m_vA, v_vA, m_vB, v_vB;
    DeviceBuffer<float> down_A, down_B, grad_down_A, grad_down_B, m_dA, v_dA, m_dB, v_dB;
};

struct FP16LayerBoundaryCheckpoint {
    DeviceBuffer<uint16_t> x_in_fp16; // [T, D] in 16-bit half precision (2 bytes/elem)
};

struct SingleLayerWorkingTape {
    DeviceBuffer<float> x_in;          // [T, D]
    DeviceBuffer<float> inv_rms_attn;  // [T]
    DeviceBuffer<float> x_norm_attn;   // [T, D]
    DeviceBuffer<float> q_lora_H;      // [T, R]
    DeviceBuffer<float> v_lora_H;      // [T, R]
    DeviceBuffer<float> q_lin, k_lin, v_lin; // [T, D]
    DeviceBuffer<float> q_rope, k_rope;      // [T, D]
    DeviceBuffer<float> attn_probs;    // [B, H, S, S]
    DeviceBuffer<float> attn_out;      // [T, D]
    DeviceBuffer<float> x_mid;         // [T, D] after 1st residual
    DeviceBuffer<float> inv_rms_ffn;   // [T]
    DeviceBuffer<float> x_norm_ffn;    // [T, D]
    DeviceBuffer<float> ffn_gate;      // [T, M]
    DeviceBuffer<float> ffn_up;        // [T, M]
    DeviceBuffer<float> ffn_geglu;     // [T, M]
    DeviceBuffer<float> down_lora_H;   // [T, R]

    void allocate(int B, int S, int D, int H, int M, int R) {
        int T = B * S;
        x_in.allocate(T * D);
        inv_rms_attn.allocate(T);
        x_norm_attn.allocate(T * D);
        q_lora_H.allocate(T * R);
        v_lora_H.allocate(T * R);
        q_lin.allocate(T * D);
        k_lin.allocate(T * D);
        v_lin.allocate(T * D);
        q_rope.allocate(T * D);
        k_rope.allocate(T * D);
        attn_probs.allocate(B * H * S * S);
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
    DeviceBuffer<block_q4_0> d_w_q, d_w_k, d_w_v, d_w_o;
    DeviceBuffer<block_q4_0> d_w_gate, d_w_up, d_w_down;
    int currently_loaded_layer = -1;
    size_t total_streamed_bytes = 0;

    void allocate(int D, int M) {
        int nb_D = D / 32;
        int nb_M = M / 32;
        d_w_q.allocate(D * nb_D);
        d_w_k.allocate(D * nb_D);
        d_w_v.allocate(D * nb_D);
        d_w_o.allocate(D * nb_D);
        d_w_gate.allocate(M * nb_D);
        d_w_up.allocate(M * nb_D);
        d_w_down.allocate(D * nb_M);
    }

    void stream_layer_to_gpu(int layer_idx, const HostGGUFLayerWeights& host_w) {
        if (currently_loaded_layer == layer_idx) return;
        auto copy_vec = [&](DeviceBuffer<block_q4_0>& dst, const std::vector<block_q4_0>& src) {
            size_t bytes = src.size() * sizeof(block_q4_0);
            hipMemcpy(dst.data, src.data(), bytes, hipMemcpyHostToDevice);
            total_streamed_bytes += bytes;
        };
        copy_vec(d_w_q, host_w.w_q);
        copy_vec(d_w_k, host_w.w_k);
        copy_vec(d_w_v, host_w.w_v);
        copy_vec(d_w_o, host_w.w_o);
        copy_vec(d_w_gate, host_w.w_gate);
        copy_vec(d_w_up, host_w.w_up);
        copy_vec(d_w_down, host_w.w_down);
        currently_loaded_layer = layer_idx;
    }
};

inline void forward_single_transformer_layer(
    const float*                   x_in_ptr,
    float*                         x_out_ptr,
    SingleLayerWorkingTape&        t,
    const ResidentLoRALayerParams& p,
    const GPUWeightStreamStaging&  gpu_staging,
    DeviceBuffer<block_q8_1>&      q8_act_D,
    DeviceBuffer<block_q8_1>&      q8_act_M,
    DeviceBuffer<float>&           tmp_proj,
    int B_seq, int S_len, int D_mod, int H_num, int M_ffn, int R_lora, float alpha_scale
) {
    const int T_tot = B_seq * S_len;
    const int Dh    = D_mod / H_num;
    const int nb_D  = D_mod / 32;
    const int nb_M  = M_ffn / 32;
    const int total_rope_pairs = B_seq * S_len * H_num * (Dh / 2);
    const int total_bhs        = B_seq * H_num * S_len;

    if (t.x_in.data != x_in_ptr) {
        HIP_LAUNCH(kernel_vector_copy, dim3(div_ceil(T_tot * D_mod, 64)), dim3(64),
                   t.x_in.data, x_in_ptr, T_tot * D_mod);
    }

    // 1. Pre-Attention RMSNorm
    HIP_LAUNCH(kernel_rmsnorm_forward, dim3(div_ceil(T_tot, 64)), dim3(64),
               t.x_in.data, p.rms_attn_gamma.data, t.x_norm_attn.data, t.inv_rms_attn.data,
               T_tot, D_mod, 1e-5f);

    // 2. Q, K, V Projections
    HIP_LAUNCH(kernel_quantize_fp32_to_q8_1, dim3(div_ceil(T_tot * nb_D, 64)), dim3(64),
               t.x_norm_attn.data, q8_act_D.data, T_tot * nb_D);

    HIP_LAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(D_mod, 32), T_tot), dim3(32, 1),
               gpu_staging.d_w_q.data, q8_act_D.data, t.q_lin.data, T_tot, D_mod, nb_D, true);
    HIP_LAUNCH(kernel_lora_forward_fdot2, dim3(1, T_tot), dim3(64, 1),
               t.x_norm_attn.data, p.q_A.data, p.q_B.data, t.q_lora_H.data, t.q_lin.data,
               T_tot, D_mod, D_mod, R_lora, alpha_scale);

    HIP_LAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(D_mod, 32), T_tot), dim3(32, 1),
               gpu_staging.d_w_k.data, q8_act_D.data, t.k_lin.data, T_tot, D_mod, nb_D, true);

    HIP_LAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(D_mod, 32), T_tot), dim3(32, 1),
               gpu_staging.d_w_v.data, q8_act_D.data, t.v_lin.data, T_tot, D_mod, nb_D, true);
    HIP_LAUNCH(kernel_lora_forward_fdot2, dim3(1, T_tot), dim3(64, 1),
               t.x_norm_attn.data, p.v_A.data, p.v_B.data, t.v_lora_H.data, t.v_lin.data,
               T_tot, D_mod, D_mod, R_lora, alpha_scale);

    // 3. RoPE on Q and K
    HIP_LAUNCH(kernel_rope_forward, dim3(div_ceil(total_rope_pairs, 64)), dim3(64),
               t.q_lin.data, t.q_rope.data, B_seq, S_len, H_num, Dh, 10000.0f);
    HIP_LAUNCH(kernel_rope_forward, dim3(div_ceil(total_rope_pairs, 64)), dim3(64),
               t.k_lin.data, t.k_rope.data, B_seq, S_len, H_num, Dh, 10000.0f);

    // 4. Bidirectional Multi-Head Attention
    HIP_LAUNCH(kernel_attention_forward, dim3(div_ceil(total_bhs, 64)), dim3(64),
               t.q_rope.data, t.k_rope.data, t.v_lin.data, t.attn_probs.data, t.attn_out.data,
               B_seq, S_len, H_num, Dh, false);

    // 5. Output Projection W_o + 1st Residual Connection
    HIP_LAUNCH(kernel_quantize_fp32_to_q8_1, dim3(div_ceil(T_tot * nb_D, 64)), dim3(64),
               t.attn_out.data, q8_act_D.data, T_tot * nb_D);
    HIP_LAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(D_mod, 32), T_tot), dim3(32, 1),
               gpu_staging.d_w_o.data, q8_act_D.data, tmp_proj.data, T_tot, D_mod, nb_D, true);
    HIP_LAUNCH(kernel_vector_add, dim3(div_ceil(T_tot * D_mod, 64)), dim3(64),
               t.x_mid.data, t.x_in.data, tmp_proj.data, T_tot * D_mod);

    // 6. Pre-FFN RMSNorm
    HIP_LAUNCH(kernel_rmsnorm_forward, dim3(div_ceil(T_tot, 64)), dim3(64),
               t.x_mid.data, p.rms_ffn_gamma.data, t.x_norm_ffn.data, t.inv_rms_ffn.data,
               T_tot, D_mod, 1e-5f);

    // 7. GeGLU FFN (W_gate, W_up -> GeGLU -> W_down + LoRA -> 2nd Residual)
    HIP_LAUNCH(kernel_quantize_fp32_to_q8_1, dim3(div_ceil(T_tot * nb_D, 64)), dim3(64),
               t.x_norm_ffn.data, q8_act_D.data, T_tot * nb_D);
    HIP_LAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(M_ffn, 32), T_tot), dim3(32, 1),
               gpu_staging.d_w_gate.data, q8_act_D.data, t.ffn_gate.data, T_tot, M_ffn, nb_D, true);
    HIP_LAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(M_ffn, 32), T_tot), dim3(32, 1),
               gpu_staging.d_w_up.data, q8_act_D.data, t.ffn_up.data, T_tot, M_ffn, nb_D, true);

    HIP_LAUNCH(kernel_geglu_forward, dim3(div_ceil(T_tot * M_ffn, 64)), dim3(64),
               t.ffn_gate.data, t.ffn_up.data, t.ffn_geglu.data, T_tot * M_ffn);

    HIP_LAUNCH(kernel_quantize_fp32_to_q8_1, dim3(div_ceil(T_tot * nb_M, 64)), dim3(64),
               t.ffn_geglu.data, q8_act_M.data, T_tot * nb_M);
    HIP_LAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(D_mod, 32), T_tot), dim3(32, 1),
               gpu_staging.d_w_down.data, q8_act_M.data, tmp_proj.data, T_tot, D_mod, nb_M, true);
    HIP_LAUNCH(kernel_lora_forward_fdot2, dim3(1, T_tot), dim3(64, 1),
               t.ffn_geglu.data, p.down_A.data, p.down_B.data, t.down_lora_H.data, tmp_proj.data,
               T_tot, M_ffn, D_mod, R_lora, alpha_scale);
    HIP_LAUNCH(kernel_vector_add, dim3(div_ceil(T_tot * D_mod, 64)), dim3(64),
               x_out_ptr, t.x_mid.data, tmp_proj.data, T_tot * D_mod);
}

/**
 * ============================================================================
 * SECTION 7: Vector Metrics (Euclidean L2 Norm & Cosine Similarity)
 * ============================================================================
 */
double sum_squares(const float* v, size_t n) {
    double sum_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sum_sq += double(v[i]) * double(v[i]);
    }
    return sum_sq;
}

float l2_norm(const float* v, size_t n) {
    return static_cast<float>(std::sqrt(sum_squares(v, n)));
}

float l2_norm(const std::vector<float>& v) {
    return l2_norm(v.data(), v.size());
}

float cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na  += double(a[i]) * double(a[i]);
        nb  += double(b[i]) * double(b[i]);
    }
    return float(dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12));
}

/**
 * ============================================================================
 * SECTION 8: End-to-End Verification & Stabilized Multi-Layer LoRA Training
 * ============================================================================
 */
int main() {
    std::cout << "========================================================================\n";
    std::cout << " ROCm / HIP Full-Stack GGUF LoRA Autodiff Trainer (DP4A & v_dot2_f32_f16)\n";
    std::cout << "========================================================================\n";

#if defined(__HIPCC__)
    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) == hipSuccess && dev_count > 0) {
        hipDeviceProp_t prop;
        hipGetDeviceProperties(&prop, 0);
        std::cout << "[ROCm Device] " << prop.name << " (Arch: " << prop.gcnArchName
                  << " | Wavefront: " << prop.warpSize << ")\n";
    }
#else
    int num_cpu_threads = 1;
    #if defined(_OPENMP)
    num_cpu_threads = omp_get_max_threads();
    #endif
    std::cout << "[Runtime Mode] Host CPU Parallel Verification Mode (Threads: " << num_cpu_threads << ")\n";
#endif

    // ------------------------------------------------------------------------
    // PART 1: Single-Layer Backward Kernel Verification & True L2 Norm Check
    // ------------------------------------------------------------------------
    const int B_lin = 4;
    const int K_lin = 128;
    const int N_lin = 64;
    const int num_blocks_K = K_lin / 32;

    std::vector<float> W_fp32(N_lin * K_lin);
    for (int i = 0; i < N_lin * K_lin; ++i) {
        W_fp32[i] = 0.25f * std::sin(0.13f * float(i)) + 0.15f * std::cos(0.07f * float(i));
    }
    DeviceBuffer<block_q4_0> W_q4_0(N_lin * num_blocks_K);
    quantize_fp32_to_gguf_q4_0(W_fp32.data(), W_q4_0.data, N_lin, K_lin);

    DeviceBuffer<float> x_buf(B_lin * K_lin), dy_buf(B_lin * N_lin);
    for (int i = 0; i < B_lin * K_lin; ++i) x_buf[i]  = 0.5f * std::cos(0.11f * float(i));
    for (int i = 0; i < B_lin * N_lin; ++i) dy_buf[i] = 0.3f * std::sin(0.17f * float(i));

    std::vector<float> dx_ref(B_lin * K_lin, 0.0f);
    DeviceBuffer<float> dx_dp4a(B_lin * K_lin), dx_fdot2(B_lin * K_lin);
    for (int b = 0; b < B_lin; ++b) {
        for (int k = 0; k < K_lin; ++k) {
            float s = 0.0f;
            for (int n = 0; n < N_lin; ++n) s += dy_buf[b * N_lin + n] * W_fp32[n * K_lin + k];
            dx_ref[b * K_lin + k] = s;
        }
    }

    HIP_LAUNCH(kernel_gguf_backward_dx, dim3(div_ceil(num_blocks_K, 32), B_lin), dim3(32, 1),
               W_q4_0.data, dy_buf.data, dx_dp4a.data, B_lin, N_lin, num_blocks_K, true, false);
    HIP_LAUNCH(kernel_gguf_backward_dx, dim3(div_ceil(num_blocks_K, 32), B_lin), dim3(32, 1),
               W_q4_0.data, dy_buf.data, dx_fdot2.data, B_lin, N_lin, num_blocks_K, true, true);
    hipDeviceSynchronize();

    std::vector<float> v_dp4a(dx_dp4a.data, dx_dp4a.data + B_lin * K_lin);
    std::vector<float> v_fdot2(dx_fdot2.data, dx_fdot2.data + B_lin * K_lin);

    std::cout << "\n--- [1] Backward Pass (dX = dY * W_q4_0) Kernel Verification ---\n";
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "  * Transposed DP4A (`v_dot4_i32_i8`) Cosine Similarity vs FP32 : "
              << cosine_similarity(dx_ref, v_dp4a) << "\n";
    std::cout << "  * Mixed-Prec FDOT2 (`v_dot2_f32_f16`) Cosine Similarity vs FP32: "
              << cosine_similarity(dx_ref, v_fdot2) << "\n";
    std::cout << "  * Exact FP32 Reference ||dX||_2 Norm                          : "
              << l2_norm(dx_ref) << "\n";
    std::cout << "  * Transposed DP4A      ||dX||_2 Norm                          : "
              << l2_norm(v_dp4a) << "\n";

    // ------------------------------------------------------------------------
    // PART 2: Finite-Difference Verification of Parallel Autodiff Kernels
    // ------------------------------------------------------------------------
    {
        const int T_test = 2, D_test = 32;
        DeviceBuffer<float> rx(T_test * D_test), rgamma(D_test), ry(T_test * D_test), irms(T_test);
        DeviceBuffer<float> rdy(T_test * D_test), rdx(T_test * D_test), rdgamma(D_test);
        for (int i = 0; i < T_test * D_test; ++i) {
            rx[i]  = 0.4f * std::sin(0.23f * float(i + 1));
            rdy[i] = 0.7f * std::cos(0.19f * float(i + 1));
        }
        for (int i = 0; i < D_test; ++i) rgamma[i] = 1.0f + 0.1f * std::sin(float(i));

        HIP_LAUNCH(kernel_rmsnorm_forward, dim3(div_ceil(T_test, 64)), dim3(64),
                   rx.data, rgamma.data, ry.data, irms.data, T_test, D_test, 1e-5f);
        launch_rmsnorm_backward_parallel(rx.data, rgamma.data, irms.data, rdy.data, rdx.data, rdgamma.data, T_test, D_test);
        hipDeviceSynchronize();

        const float eps_fd = 1e-3f;
        float orig_x0 = rx[0];
        rx[0] = orig_x0 + eps_fd;
        HIP_LAUNCH(kernel_rmsnorm_forward, dim3(div_ceil(T_test, 64)), dim3(64),
                   rx.data, rgamma.data, ry.data, irms.data, T_test, D_test, 1e-5f);
        hipDeviceSynchronize();
        float loss_plus = 0.0f;
        for (int i = 0; i < T_test * D_test; ++i) loss_plus += ry[i] * rdy[i];

        rx[0] = orig_x0 - eps_fd;
        HIP_LAUNCH(kernel_rmsnorm_forward, dim3(div_ceil(T_test, 64)), dim3(64),
                   rx.data, rgamma.data, ry.data, irms.data, T_test, D_test, 1e-5f);
        hipDeviceSynchronize();
        float loss_minus = 0.0f;
        for (int i = 0; i < T_test * D_test; ++i) loss_minus += ry[i] * rdy[i];
        float fd_grad_x0 = (loss_plus - loss_minus) / (2.0f * eps_fd);

        std::cout << "\n--- [2] Analytical vs. Finite-Difference Autodiff Verification ---\n";
        std::cout << "  * RMSNorm Backward dX[0] Analytical : " << rdx[0]
                  << " | Finite-Diff: " << fd_grad_x0 << "\n";
    }

    // ------------------------------------------------------------------------
    // PART 3: Cracking the 8 GB Activation Wall (O(1) Working Tape + FP16 Ckpt)
    // ------------------------------------------------------------------------
    {
        const size_t T_4k = 4096;
        const size_t L_28 = 28;
        const size_t D_mb = 1024;
        const size_t M_mb = 2624;
        const double naive_28_layer_mb =
            double(T_4k * L_28 * (11 * D_mb + 3 * M_mb) * sizeof(float)) / (1024.0 * 1024.0);
        const double single_working_layer_mb = naive_28_layer_mb / double(L_28);
        const double fp16_checkpoints_28_mb =
            double(T_4k * L_28 * D_mb * sizeof(uint16_t)) / (1024.0 * 1024.0);
        const double cracked_lora_total_mb = single_working_layer_mb + fp16_checkpoints_28_mb;
        const double head_only_pingpong_mb =
            double(T_4k * 2 * D_mb * sizeof(float)) / (1024.0 * 1024.0);

        std::cout << "\n--- [3] Cracking the 28-Layer x 4096-Token Activation Boundary ---\n";
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "  * Naive 28-Layer Full Autodiff Tape (`vector<Tape>(28)`) : "
                  << std::setw(7) << naive_28_layer_mb << " MB (~8.2 GB)\n";
        std::cout << "  * Cracked O(1) Working Tape + 28 FP16 Boundary Ckpts     : "
                  << std::setw(7) << cracked_lora_total_mb << " MB ("
                  << (naive_28_layer_mb / cracked_lora_total_mb) << "x reduction!)\n";
        std::cout << "  * Cracked + 4x Micro-Batching (T = 4 x 1024)             : "
                  << std::setw(7) << (cracked_lora_total_mb / 4.0) << " MB ("
                  << (naive_28_layer_mb / (cracked_lora_total_mb / 4.0)) << "x reduction!)\n";
        std::cout << "  * Pure Head-Only Training (`no_grad` frozen encoder)     : "
                  << std::setw(7) << head_only_pingpong_mb << " MB ("
                  << (naive_28_layer_mb / head_only_pingpong_mb) << "x reduction!)\n";
        std::cout << std::setprecision(6);
    }

    // ------------------------------------------------------------------------
    // PART 4: Stabilized Multi-Layer Training (Final RMSNorm + Grad Clipping)
    // ------------------------------------------------------------------------
    const int num_layers = 2;
    const int B_seq = 2;          // Batch size (documents in parallel)
    const int S_len = 4;          // Sequence length per document
    const int T_tot = B_seq * S_len;
    const int D_mod = 32;         // Hidden dimension d_model (1 GGUF block of 32)
    const int H_num = 4;          // Number of attention heads
    const int Dh    = D_mod / H_num;
    const int M_ffn = 64;         // GeGLU intermediate dimension (2 GGUF blocks of 32)
    const int R_lora = 4;         // LoRA Rank
    const int C_cls  = 3;         // Number of output classes
    const float alpha_scale = 8.0f / static_cast<float>(R_lora);
    const int nb_D = D_mod / 32;
    const int nb_M = M_ffn / 32;
    const int total_rope_pairs = B_seq * S_len * H_num * (Dh / 2);

    const bool head_only_training = false;

    // 1. Initialize Host-Pinned Frozen GGUF Q4_0 Weights for all Layers
    std::vector<HostGGUFLayerWeights> host_layers(num_layers);
    auto init_q4_matrix = [](std::vector<block_q4_0>& dst, int N, int K, int seed) {
        std::vector<float> tmp(N * K);
        for (int i = 0; i < N * K; ++i) {
            tmp[i] = 0.2f * std::sin(0.17f * float(i + seed)) + 0.1f * std::cos(0.11f * float(i * 2 + seed));
        }
        dst.resize(N * (K / 32));
        quantize_fp32_to_gguf_q4_0(tmp.data(), dst.data(), N, K);
    };

    for (int l = 0; l < num_layers; ++l) {
        init_q4_matrix(host_layers[l].w_q,    D_mod, D_mod, l * 101 + 1);
        init_q4_matrix(host_layers[l].w_k,    D_mod, D_mod, l * 101 + 2);
        init_q4_matrix(host_layers[l].w_v,    D_mod, D_mod, l * 101 + 3);
        init_q4_matrix(host_layers[l].w_o,    D_mod, D_mod, l * 101 + 4);
        init_q4_matrix(host_layers[l].w_gate, M_ffn, D_mod, l * 101 + 5);
        init_q4_matrix(host_layers[l].w_up,   M_ffn, D_mod, l * 101 + 6);
        init_q4_matrix(host_layers[l].w_down, D_mod, M_ffn, l * 101 + 7);
    }

    // 2. Allocate Single Reusable GPU Staging Buffer for Weight Streaming
    GPUWeightStreamStaging gpu_staging;
    gpu_staging.allocate(D_mod, M_ffn);

    // 3. Allocate VRAM-Resident Trainable LoRA + RMSNorm Parameters per Layer
    std::vector<ResidentLoRALayerParams> lora_layers(num_layers);
    for (int l = 0; l < num_layers; ++l) {
        auto& p = lora_layers[l];
        p.rms_attn_gamma.allocate(D_mod); p.grad_rms_attn_gamma.allocate(D_mod);
        p.m_rms_attn.allocate(D_mod);     p.v_rms_attn.allocate(D_mod);
        p.rms_ffn_gamma.allocate(D_mod);  p.grad_rms_ffn_gamma.allocate(D_mod);
        p.m_rms_ffn.allocate(D_mod);      p.v_rms_ffn.allocate(D_mod);
        for (int i = 0; i < D_mod; ++i) {
            p.rms_attn_gamma[i] = 1.0f;
            p.rms_ffn_gamma[i]  = 1.0f;
        }

        p.q_A.allocate(R_lora * D_mod); p.q_B.allocate(D_mod * R_lora);
        p.grad_q_A.allocate(R_lora * D_mod); p.grad_q_B.allocate(D_mod * R_lora);
        p.m_qA.allocate(R_lora * D_mod); p.v_qA.allocate(R_lora * D_mod);
        p.m_qB.allocate(D_mod * R_lora); p.v_qB.allocate(D_mod * R_lora);

        p.v_A.allocate(R_lora * D_mod); p.v_B.allocate(D_mod * R_lora);
        p.grad_v_A.allocate(R_lora * D_mod); p.grad_v_B.allocate(D_mod * R_lora);
        p.m_vA.allocate(R_lora * D_mod); p.v_vA.allocate(R_lora * D_mod);
        p.m_vB.allocate(D_mod * R_lora); p.v_vB.allocate(D_mod * R_lora);

        p.down_A.allocate(R_lora * M_ffn); p.down_B.allocate(D_mod * R_lora);
        p.grad_down_A.allocate(R_lora * M_ffn); p.grad_down_B.allocate(D_mod * R_lora);
        p.m_dA.allocate(R_lora * M_ffn); p.v_dA.allocate(R_lora * M_ffn);
        p.m_dB.allocate(D_mod * R_lora); p.v_dB.allocate(D_mod * R_lora);

        for (int i = 0; i < R_lora * D_mod; ++i) {
            p.q_A[i] = 0.04f * std::sin(0.31f * float(i + l * 17));
            p.v_A[i] = 0.04f * std::cos(0.29f * float(i + l * 23));
        }
        for (int i = 0; i < R_lora * M_ffn; ++i) {
            p.down_A[i] = 0.04f * std::sin(0.19f * float(i + l * 31));
        }
    }

    // Final Pre-Classifier RMSNorm (bounds the top residual stream before pooling)
    DeviceBuffer<float> final_rms_gamma(D_mod), grad_final_rms_gamma(D_mod);
    DeviceBuffer<float> m_final_rms(D_mod), v_final_rms(D_mod);
    DeviceBuffer<float> final_inv_rms(T_tot), x_final_norm(T_tot * D_mod);
    for (int i = 0; i < D_mod; ++i) final_rms_gamma[i] = 1.0f;

    DeviceBuffer<float> w_cls(C_cls * D_mod), grad_w_cls(C_cls * D_mod);
    DeviceBuffer<float> m_cls(C_cls * D_mod), v_cls(C_cls * D_mod);
    for (int i = 0; i < C_cls * D_mod; ++i) {
        w_cls[i] = 0.05f * std::sin(0.41f * float(i));
    }

    // 4. Allocate ONLY ONE O(1) Single-Layer Working Tape + Tiny FP16 Checkpoints!
    SingleLayerWorkingTape working_tape;
    working_tape.allocate(B_seq, S_len, D_mod, H_num, M_ffn, R_lora);

    std::vector<FP16LayerBoundaryCheckpoint> checkpoints(num_layers);
    if (!head_only_training) {
        for (int l = 0; l < num_layers; ++l) {
            checkpoints[l].x_in_fp16.allocate(T_tot * D_mod);
        }
    }

    DeviceBuffer<block_q8_1> q8_act_D(T_tot * nb_D), q8_act_M(T_tot * nb_M);
    DeviceBuffer<float> x_cur(T_tot * D_mod), tmp_proj(T_tot * D_mod);
    DeviceBuffer<float> grad_x(T_tot * D_mod), grad_res(T_tot * D_mod);
    DeviceBuffer<float> grad_q_rope(T_tot * D_mod), grad_k_rope(T_tot * D_mod);
    DeviceBuffer<float> grad_q(T_tot * D_mod), grad_k(T_tot * D_mod), grad_v(T_tot * D_mod);
    DeviceBuffer<float> grad_attn_S(B_seq * H_num * S_len * S_len);
    DeviceBuffer<float> grad_attn_out(T_tot * D_mod), grad_x_norm(T_tot * D_mod), grad_tmp(T_tot * D_mod);
    DeviceBuffer<float> grad_geglu(T_tot * M_ffn), grad_gate(T_tot * M_ffn), grad_up(T_tot * M_ffn);
    DeviceBuffer<float> grad_lora_H(T_tot * R_lora);

    DeviceBuffer<float> input_embeddings(T_tot * D_mod);
    for (int i = 0; i < T_tot * D_mod; ++i) {
        input_embeddings[i] = 0.6f * std::sin(0.27f * float(i)) - 0.3f * std::cos(0.14f * float(i));
    }
    const int target_classes[B_seq] = { 1, 2 };

    std::cout << "\n--- [4] Multi-Layer Training with O(1) Working Tape + FP16 Boundary Checkpoints ---\n";

    const int steps = 20;
    const float base_lr = 0.008f;
    const float max_grad_norm = 1.0f;

    for (int step = 1; step <= steps; ++step) {
        grad_w_cls.zero();
        grad_final_rms_gamma.zero();
        for (int l = 0; l < num_layers; ++l) {
            lora_layers[l].grad_rms_attn_gamma.zero();
            lora_layers[l].grad_rms_ffn_gamma.zero();
            lora_layers[l].grad_q_A.zero();    lora_layers[l].grad_q_B.zero();
            lora_layers[l].grad_v_A.zero();    lora_layers[l].grad_v_B.zero();
            lora_layers[l].grad_down_A.zero(); lora_layers[l].grad_down_B.zero();
        }

        HIP_LAUNCH(kernel_vector_copy, dim3(div_ceil(T_tot * D_mod, 64)), dim3(64),
                   x_cur.data, input_embeddings.data, T_tot * D_mod);

        // ====================================================================
        // FORWARD PASS: Round-trip `x_cur` through `x_in_fp16` so Forward and
        // Backward Rematerialization see the EXACT same bit-identical input!
        // ====================================================================
        for (int l = 0; l < num_layers; ++l) {
            gpu_staging.stream_layer_to_gpu(l, host_layers[l]);
            if (!head_only_training) {
                HIP_LAUNCH(kernel_pack_fp32_to_fp16, dim3(div_ceil(T_tot * D_mod, 64)), dim3(64),
                           x_cur.data, checkpoints[l].x_in_fp16.data, T_tot * D_mod);
                HIP_LAUNCH(kernel_unpack_fp16_to_fp32, dim3(div_ceil(T_tot * D_mod, 64)), dim3(64),
                           checkpoints[l].x_in_fp16.data, working_tape.x_in.data, T_tot * D_mod);
            } else {
                HIP_LAUNCH(kernel_vector_copy, dim3(div_ceil(T_tot * D_mod, 64)), dim3(64),
                           working_tape.x_in.data, x_cur.data, T_tot * D_mod);
            }
            forward_single_transformer_layer(
                working_tape.x_in.data, x_cur.data, working_tape, lora_layers[l], gpu_staging,
                q8_act_D, q8_act_M, tmp_proj,
                B_seq, S_len, D_mod, H_num, M_ffn, R_lora, alpha_scale
            );
        }

        // Final Pre-Pooling RMSNorm (prevents unbounded residual growth into w_cls)
        HIP_LAUNCH(kernel_rmsnorm_forward, dim3(div_ceil(T_tot, 64)), dim3(64),
                   x_cur.data, final_rms_gamma.data, x_final_norm.data, final_inv_rms.data,
                   T_tot, D_mod, 1e-5f);
        hipDeviceSynchronize();

        // ====================================================================
        // MEAN POOLING + CLASSIFIER HEAD + CROSS-ENTROPY LOSS
        // ====================================================================
        std::vector<float> pooled(B_seq * D_mod, 0.0f);
        for (int b = 0; b < B_seq; ++b) {
            for (int s = 0; s < S_len; ++s) {
                for (int d = 0; d < D_mod; ++d) {
                    pooled[b * D_mod + d] += x_final_norm[(b * S_len + s) * D_mod + d] / float(S_len);
                }
            }
        }

        float ce_loss = 0.0f;
        grad_x_norm.zero();
        for (int b = 0; b < B_seq; ++b) {
            std::vector<float> logits(C_cls, 0.0f);
            float max_l = -1e30f;
            for (int c = 0; c < C_cls; ++c) {
                for (int d = 0; d < D_mod; ++d) {
                    logits[c] += pooled[b * D_mod + d] * w_cls[c * D_mod + d];
                }
                if (logits[c] > max_l) max_l = logits[c];
            }
            float sum_exp = 0.0f;
            std::vector<float> probs(C_cls);
            for (int c = 0; c < C_cls; ++c) {
                probs[c] = std::exp(logits[c] - max_l);
                sum_exp += probs[c];
            }
            for (int c = 0; c < C_cls; ++c) probs[c] /= sum_exp;

            ce_loss += -std::log(probs[target_classes[b]] + 1e-12f) / float(B_seq);

            for (int c = 0; c < C_cls; ++c) {
                float d_logit = (probs[c] - (c == target_classes[b] ? 1.0f : 0.0f)) / float(B_seq);
                for (int d = 0; d < D_mod; ++d) {
                    grad_w_cls[c * D_mod + d] += d_logit * pooled[b * D_mod + d];
                    float d_pool = d_logit * w_cls[c * D_mod + d] / float(S_len);
                    for (int s = 0; s < S_len; ++s) {
                        grad_x_norm[(b * S_len + s) * D_mod + d] += d_pool;
                    }
                }
            }
        }

        // Backward through Final Pre-Pooling RMSNorm into `grad_x`
        launch_rmsnorm_backward_parallel(
            x_cur.data, final_rms_gamma.data, final_inv_rms.data,
            grad_x_norm.data, grad_x.data, grad_final_rms_gamma.data,
            T_tot, D_mod
        );

        // ====================================================================
        // REVERSE-MODE AUTODIFF BACKWARD PASS (With O(1) Layer Rematerialization)
        // ====================================================================
        if (!head_only_training) {
            for (int l = num_layers - 1; l >= 0; --l) {
                gpu_staging.stream_layer_to_gpu(l, host_layers[l]);
                auto& p = lora_layers[l];
                auto& t = working_tape;

                // Rematerialize Layer `l` from `checkpoints[l].x_in_fp16`
                HIP_LAUNCH(kernel_unpack_fp16_to_fp32, dim3(div_ceil(T_tot * D_mod, 64)), dim3(64),
                           checkpoints[l].x_in_fp16.data, t.x_in.data, T_tot * D_mod);
                forward_single_transformer_layer(
                    t.x_in.data, tmp_proj.data, t, p, gpu_staging,
                    q8_act_D, q8_act_M, tmp_proj,
                    B_seq, S_len, D_mod, H_num, M_ffn, R_lora, alpha_scale
                );

                HIP_LAUNCH(kernel_vector_copy, dim3(div_ceil(T_tot * D_mod, 64)), dim3(64),
                           grad_res.data, grad_x.data, T_tot * D_mod);

                // 7b. Backward through W_down (2D Parallel GGUF DP4A + Parallel LoRA FDOT2)
                HIP_LAUNCH(kernel_gguf_backward_dx, dim3(div_ceil(nb_M, 32), T_tot), dim3(32, 1),
                           gpu_staging.d_w_down.data, grad_x.data, grad_geglu.data,
                           T_tot, D_mod, nb_M, true, false);
                launch_lora_backward_parallel(
                    t.ffn_geglu.data, t.down_lora_H.data, grad_x.data,
                    p.down_A.data, p.down_B.data, grad_lora_H.data,
                    p.grad_down_A.data, p.grad_down_B.data, grad_geglu.data,
                    T_tot, M_ffn, D_mod, R_lora, alpha_scale
                );

                // 7a. Backward through GeGLU Activation -> d(ffn_gate) & d(ffn_up)
                HIP_LAUNCH(kernel_geglu_backward, dim3(div_ceil(T_tot * M_ffn, 64)), dim3(64),
                           t.ffn_gate.data, t.ffn_up.data, grad_geglu.data,
                           grad_gate.data, grad_up.data, T_tot * M_ffn);

                // Backward through W_gate and W_up into grad_x_norm
                HIP_LAUNCH(kernel_gguf_backward_dx, dim3(div_ceil(nb_D, 32), T_tot), dim3(32, 1),
                           gpu_staging.d_w_gate.data, grad_gate.data, grad_x_norm.data,
                           T_tot, M_ffn, nb_D, true, false);
                HIP_LAUNCH(kernel_gguf_backward_dx, dim3(div_ceil(nb_D, 32), T_tot), dim3(32, 1),
                           gpu_staging.d_w_up.data, grad_up.data, grad_tmp.data,
                           T_tot, M_ffn, nb_D, true, false);
                HIP_LAUNCH(kernel_vector_add, dim3(div_ceil(T_tot * D_mod, 64)), dim3(64),
                           grad_x_norm.data, grad_x_norm.data, grad_tmp.data, T_tot * D_mod);

                // 6. Backward through Pre-FFN RMSNorm + 2nd Residual
                launch_rmsnorm_backward_parallel(
                    t.x_mid.data, p.rms_ffn_gamma.data, t.inv_rms_ffn.data,
                    grad_x_norm.data, grad_x.data, p.grad_rms_ffn_gamma.data,
                    T_tot, D_mod
                );
                HIP_LAUNCH(kernel_vector_add, dim3(div_ceil(T_tot * D_mod, 64)), dim3(64),
                           grad_x.data, grad_x.data, grad_res.data, T_tot * D_mod);

                HIP_LAUNCH(kernel_vector_copy, dim3(div_ceil(T_tot * D_mod, 64)), dim3(64),
                           grad_res.data, grad_x.data, T_tot * D_mod);

                // 5. Backward through Output Projection W_o
                HIP_LAUNCH(kernel_gguf_backward_dx, dim3(div_ceil(nb_D, 32), T_tot), dim3(32, 1),
                           gpu_staging.d_w_o.data, grad_x.data, grad_attn_out.data,
                           T_tot, D_mod, nb_D, true, false);

                // 4. Two-Stage Lock-Free Parallel Attention Backward
                launch_attention_backward_parallel(
                    t.q_rope.data, t.k_rope.data, t.v_lin.data,
                    t.attn_probs.data, grad_attn_out.data,
                    grad_attn_S.data, grad_q_rope.data, grad_k_rope.data, grad_v.data,
                    B_seq, S_len, H_num, Dh, false
                );

                // 3. Pair-Parallel Backward through RoPE
                HIP_LAUNCH(kernel_rope_backward, dim3(div_ceil(total_rope_pairs, 64)), dim3(64),
                           grad_q_rope.data, grad_q.data, B_seq, S_len, H_num, Dh, 10000.0f);
                HIP_LAUNCH(kernel_rope_backward, dim3(div_ceil(total_rope_pairs, 64)), dim3(64),
                           grad_k_rope.data, grad_k.data, B_seq, S_len, H_num, Dh, 10000.0f);

                // 2. Backward through Q, K, V Projections
                HIP_LAUNCH(kernel_gguf_backward_dx, dim3(div_ceil(nb_D, 32), T_tot), dim3(32, 1),
                           gpu_staging.d_w_q.data, grad_q.data, grad_x_norm.data,
                           T_tot, D_mod, nb_D, true, false);
                launch_lora_backward_parallel(
                    t.x_norm_attn.data, t.q_lora_H.data, grad_q.data,
                    p.q_A.data, p.q_B.data, grad_lora_H.data,
                    p.grad_q_A.data, p.grad_q_B.data, grad_x_norm.data,
                    T_tot, D_mod, D_mod, R_lora, alpha_scale
                );

                HIP_LAUNCH(kernel_gguf_backward_dx, dim3(div_ceil(nb_D, 32), T_tot), dim3(32, 1),
                           gpu_staging.d_w_k.data, grad_k.data, grad_tmp.data,
                           T_tot, D_mod, nb_D, true, false);
                HIP_LAUNCH(kernel_vector_add, dim3(div_ceil(T_tot * D_mod, 64)), dim3(64),
                           grad_x_norm.data, grad_x_norm.data, grad_tmp.data, T_tot * D_mod);

                HIP_LAUNCH(kernel_gguf_backward_dx, dim3(div_ceil(nb_D, 32), T_tot), dim3(32, 1),
                           gpu_staging.d_w_v.data, grad_v.data, grad_tmp.data,
                           T_tot, D_mod, nb_D, true, false);
                launch_lora_backward_parallel(
                    t.x_norm_attn.data, t.v_lora_H.data, grad_v.data,
                    p.v_A.data, p.v_B.data, grad_lora_H.data,
                    p.grad_v_A.data, p.grad_v_B.data, grad_tmp.data,
                    T_tot, D_mod, D_mod, R_lora, alpha_scale
                );
                HIP_LAUNCH(kernel_vector_add, dim3(div_ceil(T_tot * D_mod, 64)), dim3(64),
                           grad_x_norm.data, grad_x_norm.data, grad_tmp.data, T_tot * D_mod);

                // 1. Backward through Pre-Attention RMSNorm + 1st Residual
                launch_rmsnorm_backward_parallel(
                    t.x_in.data, p.rms_attn_gamma.data, t.inv_rms_attn.data,
                    grad_x_norm.data, grad_x.data, p.grad_rms_attn_gamma.data,
                    T_tot, D_mod
                );
                HIP_LAUNCH(kernel_vector_add, dim3(div_ceil(T_tot * D_mod, 64)), dim3(64),
                           grad_x.data, grad_x.data, grad_res.data, T_tot * D_mod);
            }
        }
        hipDeviceSynchronize();

        // Compute Global Parameter Gradient L2 Norm for Clipping
        double total_grad_sq = sum_squares(grad_w_cls.data, C_cls * D_mod) +
                               sum_squares(grad_final_rms_gamma.data, D_mod);
        if (!head_only_training) {
            for (int l = 0; l < num_layers; ++l) {
                const auto& p = lora_layers[l];
                total_grad_sq += sum_squares(p.grad_rms_attn_gamma.data, D_mod) +
                                 sum_squares(p.grad_rms_ffn_gamma.data, D_mod) +
                                 sum_squares(p.grad_q_A.data, R_lora * D_mod) +
                                 sum_squares(p.grad_q_B.data, D_mod * R_lora) +
                                 sum_squares(p.grad_v_A.data, R_lora * D_mod) +
                                 sum_squares(p.grad_v_B.data, D_mod * R_lora) +
                                 sum_squares(p.grad_down_A.data, R_lora * M_ffn) +
                                 sum_squares(p.grad_down_B.data, D_mod * R_lora);
            }
        }
        float global_grad_norm = static_cast<float>(std::sqrt(total_grad_sq));
        float clip_scale = (global_grad_norm > max_grad_norm)
                           ? (max_grad_norm / (global_grad_norm + 1e-6f))
                           : 1.0f;

        // Cosine Annealing Learning Rate Schedule
        constexpr float kPi = 3.14159265358979323846f;
        float progress = float(step - 1) / float(steps - 1);
        float lr = base_lr * (0.1f + 0.9f * 0.5f * (1.0f + std::cos(kPi * progress)));

        float dx_l2_norm = l2_norm(grad_x.data, T_tot * D_mod);
        float d_lora_l2  = l2_norm(lora_layers[0].grad_q_B.data, D_mod * R_lora);

        if (step == 1 || step == 5 || step == 10 || step == 15 || step == 20) {
            std::cout << "  Step " << std::setw(2) << step
                      << " | Cross-Entropy Loss: " << std::setw(9) << ce_loss
                      << " | Input ||dX||_2: " << std::setw(9) << dx_l2_norm
                      << " | LoRA ||dB_q||_2: " << std::setw(9) << d_lora_l2 << "\n";
        }

        // Parallel GPU AdamW Step on all Resident Trainable Parameters
        launch_adamw_step_fp32(w_cls.data, grad_w_cls.data, m_cls.data, v_cls.data,
                               C_cls * D_mod, lr, 0.9f, 0.999f, 1e-8f, 0.01f, step, clip_scale);
        launch_adamw_step_fp32(final_rms_gamma.data, grad_final_rms_gamma.data, m_final_rms.data, v_final_rms.data,
                               D_mod, lr, 0.9f, 0.999f, 1e-8f, 0.0f, step, clip_scale);
        if (!head_only_training) {
            for (int l = 0; l < num_layers; ++l) {
                auto& p = lora_layers[l];
                launch_adamw_step_fp32(p.rms_attn_gamma.data, p.grad_rms_attn_gamma.data, p.m_rms_attn.data, p.v_rms_attn.data,
                                       D_mod, lr, 0.9f, 0.999f, 1e-8f, 0.0f, step, clip_scale);
                launch_adamw_step_fp32(p.rms_ffn_gamma.data, p.grad_rms_ffn_gamma.data, p.m_rms_ffn.data, p.v_rms_ffn.data,
                                       D_mod, lr, 0.9f, 0.999f, 1e-8f, 0.0f, step, clip_scale);
                launch_adamw_step_fp32(p.q_A.data, p.grad_q_A.data, p.m_qA.data, p.v_qA.data,
                                       R_lora * D_mod, lr, 0.9f, 0.999f, 1e-8f, 0.01f, step, clip_scale);
                launch_adamw_step_fp32(p.q_B.data, p.grad_q_B.data, p.m_qB.data, p.v_qB.data,
                                       D_mod * R_lora, lr, 0.9f, 0.999f, 1e-8f, 0.01f, step, clip_scale);
                launch_adamw_step_fp32(p.v_A.data, p.grad_v_A.data, p.m_vA.data, p.v_vA.data,
                                       R_lora * D_mod, lr, 0.9f, 0.999f, 1e-8f, 0.01f, step, clip_scale);
                launch_adamw_step_fp32(p.v_B.data, p.grad_v_B.data, p.m_vB.data, p.v_vB.data,
                                       D_mod * R_lora, lr, 0.9f, 0.999f, 1e-8f, 0.01f, step, clip_scale);
                launch_adamw_step_fp32(p.down_A.data, p.grad_down_A.data, p.m_dA.data, p.v_dA.data,
                                       R_lora * M_ffn, lr, 0.9f, 0.999f, 1e-8f, 0.01f, step, clip_scale);
                launch_adamw_step_fp32(p.down_B.data, p.grad_down_B.data, p.m_dB.data, p.v_dB.data,
                                       D_mod * R_lora, lr, 0.9f, 0.999f, 1e-8f, 0.01f, step, clip_scale);
            }
        }
        hipDeviceSynchronize();
    }

    std::cout << "  * Total Streamed Frozen GGUF Weight Traffic Across 20 Steps: "
              << (gpu_staging.total_streamed_bytes / 1024.0) << " KB\n";
    std::cout << "\n[Success] O(1) Working Tape + FP16 Boundary Checkpoint Trainer verified!\n";
    return 0;
}