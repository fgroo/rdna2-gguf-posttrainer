// ---------------------------------------------------------------------------
// Elementwise vector kernels
// FP16 pack, unpack and copy kernels.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

__global__ void kernel_pack_fp32_to_fp16(
    const float* __restrict__ src_fp32,
    uint16_t*    __restrict__ dst_fp16,
    int total_elements
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_elements) dst_fp16[i] = fp32_to_fp16(src_fp32[i]);
#else
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < total_elements; ++i) dst_fp16[i] = fp32_to_fp16(src_fp32[i]);
#endif
}

__global__ void kernel_unpack_fp16_to_fp32(
    const uint16_t* __restrict__ src_fp16,
    float*          __restrict__ dst_fp32,
    int total_elements
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_elements) dst_fp32[i] = fp16_to_fp32(src_fp16[i]);
#else
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < total_elements; ++i) dst_fp32[i] = fp16_to_fp32(src_fp16[i]);
#endif
}

__global__ void kernel_vector_copy(
    float*       __restrict__ dst,
    const float* __restrict__ src,
    int total_elements
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_elements) dst[i] = src[i];
#else
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < total_elements; ++i) dst[i] = src[i];
#endif
}
