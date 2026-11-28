// ---------------------------------------------------------------------------
// Platform shims
// HIP launch macros, the host-build stubs for the HIP API, and the switch
// that selects plain device memory in the training path.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

#include <cmath>
#include <sys/resource.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <chrono>

// v1.5.4 (ROCm 10.1.0 forensics): heap-layout pad. ROCr zeroes an internal
// startup object with ALIGNED YMM stores (vmovdqa) on a main-arena chunk that
// glibc only 16B-aligns — whether the object lands 32B-aligned is decided by
// the binary's heap base (bss end), so some builds crash ~100% of queue
// startups while v1.5.3's binary was 8/8 stable. This pad shifts bss end by
// ROCR_HEAP_PAD bytes, moving every arena chunk to the good side without any
// runtime/env recipe. Build-tuned (-DROCR_HEAP_PAD=16 verified stable 8/8 on
// the green workload); Pure data,
// never read — removable once AMD fixes the unaligned store.
#ifndef ROCR_HEAP_PAD
#define ROCR_HEAP_PAD 16
#endif
extern "C" { volatile char g_rocr_heap_align_pad[ROCR_HEAP_PAD > 0 ? ROCR_HEAP_PAD : 1] = {1}; }

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
// ROCm marks every hipError_t-returning API [[nodiscard]]. Most call sites
// here ignore the result on purpose: errors surface at the per-step
// synchronization and through the fail-fast TRAINER_RT_ASSERT / envelope
// checks (docs/stability-rocm.md), and the few sites that do check use an
// explicit comparison. Silence the attribute warning for the rest.
#if defined(__clang__)
#pragma clang diagnostic ignored "-Wunused-value"
#endif
#define HIP_LAUNCH(kernel, grid, block, ...) \
    hipLaunchKernelGGL(kernel, grid, block, 0, 0, __VA_ARGS__)
// v1.5.4 (Phase C/Q5): stream-explicit launch. Suite call sites stay on the
// legacy HIP_LAUNCH (oracle untouched); the queue path launches everything
// on compute_stream through QLAUNCH -> HIP_LAUNCH_S.
#define HIP_LAUNCH_S(kernel, stream, grid, block, ...) \
    hipLaunchKernelGGL(kernel, grid, block, 0, stream, __VA_ARGS__)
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
#define HIP_LAUNCH_S(kernel, stream, grid, block, ...) kernel(__VA_ARGS__)

template <typename T>
inline hipError_t hipMalloc(T** ptr, size_t size) {
    *ptr = static_cast<T*>(std::aligned_alloc(64, (size + 63) & ~size_t(63)));
    std::memset(*ptr, 0, size);
    return (*ptr != nullptr) ? hipSuccess : -1;
}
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
inline hipError_t hipMemsetAsync(void* dst, int val, size_t size, int) {
    std::memset(dst, val, size);
    return hipSuccess;
}
inline hipError_t hipMemset(void* dst, int val, size_t size) {
    std::memset(dst, val, size);
    return hipSuccess;
}
// v1.5.2 (Phase D): restore the host-stub path — v1.5.1 referenced these
// HIP calls unguarded, breaking the g++ dual-compile mandated by §7.1.
#define hipHostMallocDefault 0x0
template <typename T>
inline hipError_t hipHostMalloc(T** ptr, size_t size, unsigned int) {
    *ptr = static_cast<T*>(std::aligned_alloc(4096, (size + 4095) & ~size_t(4095)));
    return (*ptr != nullptr) ? hipSuccess : -1;
}
inline hipError_t hipHostFree(void* ptr) {
    std::free(ptr);
    return hipSuccess;
}
inline hipError_t hipMemGetInfo(size_t* free_b, size_t* total_b) {
    *total_b = size_t(16) << 30;
    *free_b  = size_t(13) << 30;
    return hipSuccess;
}
inline hipError_t hipGetLastError() { return hipSuccess; }
inline hipError_t hipDeviceSynchronize() { return hipSuccess; }
// v1.5.4 (Phase C): stream/event stubs — the host build keeps exact program
// order (QLAUNCH/QMEMCPY collapse to direct calls), so host-stub outputs stay
// bit-identical to the pre-Phase-C host build.
typedef int hipStream_t;
typedef int hipEvent_t;
#define hipStreamNonBlocking 0x1
#define hipEventDisableTiming 0x2
inline hipError_t hipStreamCreateWithFlags(hipStream_t* s, unsigned) { *s = 1; return hipSuccess; }
inline hipError_t hipStreamDestroy(hipStream_t) { return hipSuccess; }
inline hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
inline hipError_t hipEventCreateWithFlags(hipEvent_t* e, unsigned) { *e = 1; return hipSuccess; }
inline hipError_t hipEventDestroy(hipEvent_t) { return hipSuccess; }
inline hipError_t hipEventRecord(hipEvent_t, hipStream_t) { return hipSuccess; }
inline hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned) { return hipSuccess; }
inline hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }
inline hipError_t hipMemcpyAsync(void* dst, const void* src, size_t size, int, hipStream_t) {
    std::memcpy(dst, src, size);
    return hipSuccess;
}
#endif

inline uint32_t div_ceil(int total, int block_size = 64) {
    return static_cast<uint32_t>((total + block_size - 1) / block_size);
}

// v1.5.2 (Phase D): false -> gate suite allocates managed buffers (hidden
// host-write contract); true -> training/queue path allocates plain VRAM.
// Flipped in main() after CLI parse, before any DeviceBuffer allocation.
inline bool g_train_alloc_vram = false;
