// ---------------------------------------------------------------------------
// Dense GEMM kernels and BCE
// Full-rank FP16 GEMMs (plain, fused-residual, backward) and the
// gradient of the weighted binary cross-entropy.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

// 4B. Full-Rank Dense Head GEMM Kernels (`Y = X W^T + b`, `dX = dY W`, `dW = dY^T X`, `db`)
__global__ void kernel_dense_gemm_forward_fdot2(
    const float* __restrict__ x,    // [B, K]
    const float* __restrict__ w,    // [N, K]
    const float* __restrict__ bias, // [N] (nullable)
    float*       __restrict__ y,    // [B, N]
    int B, int K, int N
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    if (n < N && b < B) {
        float acc = (bias != nullptr) ? bias[n] : 0.0f;
        acc += fdot2_vector_product(x + b * K, w + n * K, K);
        y[b * N + n] = acc;
    }
#else
    #pragma omp parallel for collapse(2) schedule(static)
    for (int b = 0; b < B; ++b) {
        for (int n = 0; n < N; ++n) {
            float acc = (bias != nullptr) ? bias[n] : 0.0f;
            acc += fdot2_vector_product(x + b * K, w + n * K, K);
            y[b * N + n] = acc;
        }
    }
#endif
}

// v1.5.3 diet Stage 1 (Q3): forward GEMM with fused residual add —
// y = c_prev + x@w^T + bias in one pass so the pre-add tensor (attnp/f2)
// never materializes. Same tiling and add order as fwd-GEMM + vector_add,
// so results stay bit-identical to the two-kernel form. Queue path only.
__global__ void kernel_dense_gemm_forward_fdot2_residual(
    const float* __restrict__ x,      // [B, K]
    const float* __restrict__ w,      // [N, K]
    const float* __restrict__ bias,   // [N] (nullable)
    const float* __restrict__ c_prev, // [B, N] residual (may alias y)
    float*       __restrict__ y,      // [B, N]
    int B, int K, int N
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    if (n < N && b < B) {
        float acc = (bias != nullptr) ? bias[n] : 0.0f;
        acc += fdot2_vector_product(x + b * K, w + n * K, K);
        y[b * N + n] = c_prev[b * N + n] + acc;
    }
#else
    #pragma omp parallel for collapse(2) schedule(static)
    for (int b = 0; b < B; ++b) {
        for (int n = 0; n < N; ++n) {
            float acc = (bias != nullptr) ? bias[n] : 0.0f;
            acc += fdot2_vector_product(x + b * K, w + n * K, K);
            y[b * N + n] = c_prev[b * N + n] + acc;
        }
    }
#endif
}

__global__ void kernel_dense_gemm_backward_dx_fdot2(
    const float* __restrict__ grad_dy, // [B, N]
    const float* __restrict__ w,       // [N, K]
    float*       __restrict__ grad_dx, // [B, K]
    int B, int K, int N
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    if (k < K && b < B) {
        float sum_dx = 0.0f;
        for (int n = 0; n + 1 < N; n += 2) {
            packed_half2 h_dy = {
                fp32_to_fp16(grad_dy[b * N + n]),
                fp32_to_fp16(grad_dy[b * N + n + 1])
            };
            packed_half2 h_w = {
                fp32_to_fp16(w[n * K + k]),
                fp32_to_fp16(w[(n + 1) * K + k])
            };
            sum_dx = rocm_fdot2(h_dy, h_w, sum_dx);
        }
        if (N & 1) {
            sum_dx += grad_dy[b * N + (N - 1)] * w[(N - 1) * K + k];
        }
        grad_dx[b * K + k] = sum_dx;
    }
#else
    #pragma omp parallel for collapse(2) schedule(static)
    for (int b = 0; b < B; ++b) {
        for (int k = 0; k < K; ++k) {
            float sum_dx = 0.0f;
            for (int n = 0; n + 1 < N; n += 2) {
                packed_half2 h_dy = {
                    fp32_to_fp16(grad_dy[b * N + n]),
                    fp32_to_fp16(grad_dy[b * N + n + 1])
                };
                packed_half2 h_w = {
                    fp32_to_fp16(w[n * K + k]),
                    fp32_to_fp16(w[(n + 1) * K + k])
                };
                sum_dx = rocm_fdot2(h_dy, h_w, sum_dx);
            }
            if (N & 1) {
                sum_dx += grad_dy[b * N + (N - 1)] * w[(N - 1) * K + k];
            }
            grad_dx[b * K + k] = sum_dx;
        }
    }
#endif
}

__global__ void kernel_dense_gemm_backward_dw_db_fdot2(
    const float* __restrict__ x,         // [B, K]
    const float* __restrict__ grad_dy,   // [B, N]
    float*       __restrict__ grad_w,    // [N, K]
    float*       __restrict__ grad_bias, // [N] (nullable)
    int B, int K, int N
) {
#if defined(__HIP_DEVICE_COMPILE__)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * K) {
        int n = idx / K;
        int k = idx % K;
        float sum_w = 0.0f;
        for (int b = 0; b + 1 < B; b += 2) {
            packed_half2 h_dy = {
                fp32_to_fp16(grad_dy[b * N + n]),
                fp32_to_fp16(grad_dy[(b + 1) * N + n])
            };
            packed_half2 h_x = {
                fp32_to_fp16(x[b * K + k]),
                fp32_to_fp16(x[(b + 1) * K + k])
            };
            sum_w = rocm_fdot2(h_dy, h_x, sum_w);
        }
        if (B & 1) {
            sum_w += grad_dy[(B - 1) * N + n] * x[(B - 1) * K + k];
        }
        grad_w[idx] += sum_w;

        if (grad_bias != nullptr && k == 0) {
            float sum_b = 0.0f;
            for (int b = 0; b < B; ++b) sum_b += grad_dy[b * N + n];
            grad_bias[n] += sum_b;
        }
    }
#else
    #pragma omp parallel for schedule(static)
    for (int idx = 0; idx < N * K; ++idx) {
        int n = idx / K;
        int k = idx % K;
        float sum_w = 0.0f;
        for (int b = 0; b + 1 < B; b += 2) {
            packed_half2 h_dy = {
                fp32_to_fp16(grad_dy[b * N + n]),
                fp32_to_fp16(grad_dy[(b + 1) * N + n])
            };
            packed_half2 h_x = {
                fp32_to_fp16(x[b * K + k]),
                fp32_to_fp16(x[(b + 1) * K + k])
            };
            sum_w = rocm_fdot2(h_dy, h_x, sum_w);
        }
        if (B & 1) {
            sum_w += grad_dy[(B - 1) * N + n] * x[(B - 1) * K + k];
        }
        grad_w[idx] += sum_w;

        if (grad_bias != nullptr && k == 0) {
            float sum_b = 0.0f;
            for (int b = 0; b < B; ++b) sum_b += grad_dy[b * N + n];
            grad_bias[n] += sum_b;
        }
    }
#endif
}

// 4C. Numerically Stable Multi-Label `BCEWithLogitsLoss` with Per-Class `pos_weight` (`pw50`)
// Loss_i = (1 - y) * z + (1 + (pw - 1) * y) * (max(-z, 0) + log(1 + exp(-|z|)))
// dLoss/dz_i = ((1 + (pw - 1) * y) * sigmoid(z) - pw * y) / (B * C)
__global__ void kernel_bce_with_logits_loss_backward(
    const float* __restrict__ logits,      // [B, C]
    const float* __restrict__ targets,     // [B, C] in {0.0, 1.0}
    const float* __restrict__ pos_weights, // [C] (nullable; e.g., pw50 = 50.0f)
    float*       __restrict__ elem_losses, // [B, C]
    float*       __restrict__ grad_logits, // [B, C]
    int total_elements,
    int num_classes_C
) {
    const float inv_N = 1.0f / static_cast<float>(total_elements);
#if defined(__HIP_DEVICE_COMPILE__)
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_elements) {
        int c    = i % num_classes_C;
        float z  = logits[i];
        float y  = targets[i];
        float pw = (pos_weights != nullptr) ? pos_weights[c] : 1.0f;
        float log_weight = 1.0f + (pw - 1.0f) * y;
        float max_neg_z  = (-z > 0.0f) ? -z : 0.0f;
        elem_losses[i] = ((1.0f - y) * z + log_weight * (max_neg_z + logf(1.0f + expf(-fabsf(z))))) * inv_N;
        float sig = 1.0f / (1.0f + expf(-z));
        grad_logits[i] = (log_weight * sig - pw * y) * inv_N;
    }
#else
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < total_elements; ++i) {
        int c    = i % num_classes_C;
        float z  = logits[i];
        float y  = targets[i];
        float pw = (pos_weights != nullptr) ? pos_weights[c] : 1.0f;
        float log_weight = 1.0f + (pw - 1.0f) * y;
        float max_neg_z  = (-z > 0.0f) ? -z : 0.0f;
        elem_losses[i] = ((1.0f - y) * z + log_weight * (max_neg_z + std::log(1.0f + std::exp(-std::fabs(z))))) * inv_N;
        float sig = 1.0f / (1.0f + std::exp(-z));
        grad_logits[i] = (log_weight * sig - pw * y) * inv_N;
    }
#endif
}
