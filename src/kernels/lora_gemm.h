// ---------------------------------------------------------------------------
// LoRA kernels
// Mixed-precision LoRA forward and backward.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

/**
 * ============================================================================
 * SECTION 4: Parallel LoRA Kernels, Full-Rank Dense GEMM & Weighted BCE (`pw50`)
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
