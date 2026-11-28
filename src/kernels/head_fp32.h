// ---------------------------------------------------------------------------
// Head kernels (FP32)
// LayerNorm, GELU, type-embedding add and gradient, row gather/scatter
// and the head's multi-head attention, forward and backward.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

// ---- 9.3 new fp32 kernels (real-model LayerNorm, GELU, head attention) ------
__global__ void kernel_layernorm_fwd(const float* __restrict__ x, const float* __restrict__ w,
                                     const float* __restrict__ b, float* __restrict__ out,
                                     float* __restrict__ mean, float* __restrict__ rstd,
                                     int T, int D, float eps) {
#if defined(__HIP_DEVICE_COMPILE__)
    int t = blockIdx.x;
    __shared__ float red[64];
    float s1 = 0.f, s2 = 0.f;
    for (int d = threadIdx.x; d < D; d += 64) { float v = x[t * D + d]; s1 += v; s2 += v * v; }
    red[threadIdx.x] = s1; __syncthreads();
    for (int s = 32; s > 0; s >>= 1) { if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s]; __syncthreads(); }
    float m = red[0] / D; red[threadIdx.x] = s2; __syncthreads();
    for (int s = 32; s > 0; s >>= 1) { if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s]; __syncthreads(); }
    float var = red[0] / D - m * m;
    float rs = rsqrtf(var + eps);
    if (threadIdx.x == 0) { mean[t] = m; rstd[t] = rs; }
    for (int d = threadIdx.x; d < D; d += 64) {
        float nh = (x[t * D + d] - m) * rs;
        out[t * D + d] = nh * w[d] + (b != nullptr ? b[d] : 0.f);
    }
#else
    // v1.5.2 (Phase D): CPU body restored — v1.4 added SECTION 9.3 without
    // host bodies, breaking the §7.1 dual-compile (g++ build).
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t) {
        float s1 = 0.f, s2 = 0.f;
        for (int d = 0; d < D; ++d) { float v = x[t * D + d]; s1 += v; s2 += v * v; }
        float m = s1 / D;
        float rs = 1.0f / std::sqrt(s2 / D - m * m + eps);
        mean[t] = m; rstd[t] = rs;
        for (int d = 0; d < D; ++d)
            out[t * D + d] = (x[t * D + d] - m) * rs * w[d] + (b != nullptr ? b[d] : 0.f);
    }
#endif
}

__global__ void kernel_layernorm_bwd_dx(const float* __restrict__ dy, const float* __restrict__ x,
                                        const float* __restrict__ w, const float* __restrict__ mean,
                                        const float* __restrict__ rstd, float* __restrict__ dx,
                                        int T, int D) {
#if defined(__HIP_DEVICE_COMPILE__)
    int t = blockIdx.x;
    __shared__ float red[64];
    float m = mean[t], rs = rstd[t];
    float a1 = 0.f, a2 = 0.f;
    for (int d = threadIdx.x; d < D; d += 64) {
        float dyw = dy[t * D + d] * w[d];
        a1 += dyw;
        a2 += dyw * (x[t * D + d] - m) * rs;
    }
    red[threadIdx.x] = a1; __syncthreads();
    for (int s = 32; s > 0; s >>= 1) { if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s]; __syncthreads(); }
    float s1 = red[0] / D; red[threadIdx.x] = a2; __syncthreads();
    for (int s = 32; s > 0; s >>= 1) { if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s]; __syncthreads(); }
    float s2 = red[0] / D;
    for (int d = threadIdx.x; d < D; d += 64) {
        float xhat = (x[t * D + d] - m) * rs;
        dx[t * D + d] = rs * (dy[t * D + d] * w[d] - s1 - xhat * s2);
    }
#else
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t) {
        float m = mean[t], rs = rstd[t];
        float a1 = 0.f, a2 = 0.f;
        for (int d = 0; d < D; ++d) {
            float dyw = dy[t * D + d] * w[d];
            a1 += dyw;
            a2 += dyw * (x[t * D + d] - m) * rs;
        }
        float s1 = a1 / D, s2 = a2 / D;
        for (int d = 0; d < D; ++d) {
            float xhat = (x[t * D + d] - m) * rs;
            dx[t * D + d] = rs * (dy[t * D + d] * w[d] - s1 - xhat * s2);
        }
    }
#endif
}

__global__ void kernel_layernorm_bwd_wb(const float* __restrict__ dy, const float* __restrict__ x,
                                        const float* __restrict__ mean, const float* __restrict__ rstd,
                                        float* __restrict__ dw, float* __restrict__ db, int T, int D) {
#if defined(__HIP_DEVICE_COMPILE__)
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float a1 = 0.f, a2 = 0.f;
    for (int t = 0; t < T; ++t) {
        float dyv = dy[t * D + d];
        a1 += dyv;
        a2 += dyv * (x[t * D + d] - mean[t]) * rstd[t];
    }
    dw[d] += a2;
    db[d] += a1;
#else
    #pragma omp parallel for schedule(static)
    for (int d = 0; d < D; ++d) {
        float a1 = 0.f, a2 = 0.f;
        for (int t = 0; t < T; ++t) {
            float dyv = dy[t * D + d];
            a1 += dyv;
            a2 += dyv * (x[t * D + d] - mean[t]) * rstd[t];
        }
        dw[d] += a2;
        db[d] += a1;
    }
#endif
}

__global__ void kernel_gelu_fwd(const float* __restrict__ x, float* __restrict__ y, int n) {
#if defined(__HIP_DEVICE_COMPILE__)
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = 0.5f * x[i] * (1.f + erff(x[i] * 0.70710678118f));
#else
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) y[i] = 0.5f * x[i] * (1.f + erff(x[i] * 0.70710678118f));
#endif
}

__global__ void kernel_gelu_bwd(const float* __restrict__ dy, const float* __restrict__ x,
                                float* __restrict__ dx, int n) {
#if defined(__HIP_DEVICE_COMPILE__)
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float xv = x[i];
        float e = erff(xv * 0.70710678118f);
        float dval = 0.5f * (1.f + e) + xv * expf(-0.5f * xv * xv) * 0.39894228040f;
        dx[i] = dy[i] * dval;
    }
#else
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        float xv = x[i];
        float e = erff(xv * 0.70710678118f);
        float dval = 0.5f * (1.f + e) + xv * expf(-0.5f * xv * xv) * 0.39894228040f;
        dx[i] = dy[i] * dval;
    }
#endif
}

__global__ void kernel_add_qtype_emb(float* __restrict__ h, const float* __restrict__ temb,
                                     const int* __restrict__ tok_qt, int T, int D) {
#if defined(__HIP_DEVICE_COMPILE__)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < T * D) h[idx] += temb[tok_qt[idx / D] * D + (idx % D)];
#else
    #pragma omp parallel for schedule(static)
    for (int idx = 0; idx < T * D; ++idx) h[idx] += temb[tok_qt[idx / D] * D + (idx % D)];
#endif
}

__global__ void kernel_type_emb_bwd(const float* __restrict__ dh, const int* __restrict__ tok_qt,
                                    float* __restrict__ dtemb, int T, int D) {
#if defined(__HIP_DEVICE_COMPILE__)
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    for (int qt = 0; qt < 3; ++qt) {
        float a = 0.f;
        for (int t = 0; t < T; ++t) if (tok_qt[t] == qt) a += dh[t * D + d];
        dtemb[qt * D + d] += a;
    }
#else
    #pragma omp parallel for schedule(static)
    for (int d = 0; d < D; ++d) {
        for (int qt = 0; qt < 3; ++qt) {
            float a = 0.f;
            for (int t = 0; t < T; ++t) if (tok_qt[t] == qt) a += dh[t * D + d];
            dtemb[qt * D + d] += a;
        }
    }
#endif
}

__global__ void kernel_gather_rows(const float* __restrict__ src, const int* __restrict__ pos,
                                   float* __restrict__ dst, int M, int D) {
#if defined(__HIP_DEVICE_COMPILE__)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M * D) dst[idx] = src[static_cast<int64_t>(pos[idx / D]) * D + (idx % D)];
#else
    #pragma omp parallel for schedule(static)
    for (int idx = 0; idx < M * D; ++idx) dst[idx] = src[static_cast<int64_t>(pos[idx / D]) * D + (idx % D)];
#endif
}

__global__ void kernel_add_rows(float* __restrict__ dst, const float* __restrict__ src,
                                const int* __restrict__ pos, int M, int D) {
#if defined(__HIP_DEVICE_COMPILE__)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M * D) dst[static_cast<int64_t>(pos[idx / D]) * D + (idx % D)] += src[idx];
#else
    #pragma omp parallel for schedule(static)
    for (int idx = 0; idx < M * D; ++idx) dst[static_cast<int64_t>(pos[idx / D]) * D + (idx % D)] += src[idx];
#endif
}

// head MHA per sequence: x [L,1024] -> qkv already projected; P [H,L,L] fp16 cache

// v1.5: softmax-prob recompute — the 452 MB Pcache is gone. Row stats (M_t, S_t)
// are written once by the forward and reused by every backward kernel, which
// recompute p(t,s) = exp(s(t,s)-M_t)/S_t on the fly. 64 lanes/block.

__global__ void kernel_head_mha_fwd(const float* __restrict__ qkv, float* __restrict__ attn_out,
                                    float* __restrict__ mrow, float* __restrict__ srow,
                                    int L, int H, int Dh) {
#if defined(__HIP_DEVICE_COMPILE__)
    const int t = blockIdx.x, h = blockIdx.y, e = threadIdx.x;
    if (t >= L || e >= Dh || Dh > 64) return;
    __shared__ float red[64];
    __shared__ float sc[3840];
    const float* q = qkv + (int64_t)t * 3 * H * Dh + h * Dh;
    const float inv8 = rsqrtf((float)Dh);
    for (int s = 0; s < L; ++s) {
        const float* k = qkv + (int64_t)s * 3 * H * Dh + H * Dh + h * Dh;
        red[e] = q[e] * k[e];
        __syncthreads();
        for (int o = 32; o > 0; o >>= 1) { if (e < o) red[e] += red[e + o]; __syncthreads(); }
        if (e == 0) sc[s] = red[0] * inv8;
        __syncthreads();
    }
    float mx = -3e30f;
    for (int s = e; s < L; s += 64) mx = fmaxf(mx, sc[s]);
    red[e] = mx;
    __syncthreads();
    for (int o = 32; o > 0; o >>= 1) { if (e < o) red[e] = fmaxf(red[e], red[e + o]); __syncthreads(); }
    const float M = red[0];
    __syncthreads();
    float su = 0.f;
    for (int s = e; s < L; s += 64) su += expf(sc[s] - M);
    red[e] = su;
    __syncthreads();
    for (int o = 32; o > 0; o >>= 1) { if (e < o) red[e] += red[e + o]; __syncthreads(); }
    const float S = red[0];
    if (e == 0) { mrow[(int64_t)t * H + h] = M; srow[(int64_t)t * H + h] = S; }
    const float invS = 1.f / S;
    float acc = 0.f;
    for (int s = 0; s < L; ++s) {
        const float p = expf(sc[s] - M) * invS;
        const float* v = qkv + (int64_t)s * 3 * H * Dh + 2 * H * Dh + h * Dh;
        acc += p * v[e];
    }
    attn_out[(int64_t)t * H * Dh + h * Dh + e] = acc;
#else
    // v1.5.2: CPU body — serial per-(t,h) lane emulation, one OMP row per t.
    (void)Dh; // guarded: callers pass Dh <= 64
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < L; ++t) {
        float sc[3840];
        for (int h = 0; h < H; ++h) {
            const float* q = qkv + (int64_t)t * 3 * H * Dh + h * Dh;
            const float inv8 = 1.0f / std::sqrt((float)Dh);
            for (int s = 0; s < L; ++s) {
                const float* k = qkv + (int64_t)s * 3 * H * Dh + H * Dh + h * Dh;
                float dsum = 0.f;
                for (int e = 0; e < Dh; ++e) dsum += q[e] * k[e];
                sc[s] = dsum * inv8;
            }
            float mx = -3e30f;
            for (int s = 0; s < L; ++s) mx = std::fmax(mx, sc[s]);
            float su = 0.f;
            for (int s = 0; s < L; ++s) su += expf(sc[s] - mx);
            mrow[(int64_t)t * H + h] = mx;
            srow[(int64_t)t * H + h] = su;
            const float invS = 1.f / su;
            for (int e = 0; e < Dh; ++e) {
                float acc = 0.f;
                for (int s = 0; s < L; ++s)
                    acc += expf(sc[s] - mx) * invS * qkv[(int64_t)s * 3 * H * Dh + 2 * H * Dh + h * Dh + e];
                attn_out[(int64_t)t * H * Dh + h * Dh + e] = acc;
            }
        }
    }
#endif
}

__global__ void kernel_head_mha_bwd_D(const float* __restrict__ dout, const float* __restrict__ qkv,
                                      float* __restrict__ Drow, const float* __restrict__ mrow,
                                      const float* __restrict__ srow, int L, int H, int Dh) {
#if defined(__HIP_DEVICE_COMPILE__)
    const int t = blockIdx.x, h = blockIdx.y, e = threadIdx.x;
    if (t >= L || e >= Dh || Dh > 64) return;
    __shared__ float red[64];
    __shared__ float sc[3840];
    const float* q = qkv + (int64_t)t * 3 * H * Dh + h * Dh;
    const float inv8 = rsqrtf((float)Dh);
    for (int s = 0; s < L; ++s) {
        const float* k = qkv + (int64_t)s * 3 * H * Dh + H * Dh + h * Dh;
        red[e] = q[e] * k[e]; __syncthreads();
        for (int o = 32; o > 0; o >>= 1) { if (e < o) red[e] += red[e + o]; __syncthreads(); }
        if (e == 0) sc[s] = red[0] * inv8;
        __syncthreads();
    }
    const float M = mrow[(int64_t)t * H + h], S = srow[(int64_t)t * H + h];
    const float* dol = dout + (int64_t)t * H * Dh + h * Dh;
    float acc = 0.f;
    for (int s = 0; s < L; ++s) {
        const float p = expf(sc[s] - M) / S;
        const float* v = qkv + (int64_t)s * 3 * H * Dh + 2 * H * Dh + h * Dh;
        red[e] = dol[e] * v[e]; __syncthreads();
        for (int o = 32; o > 0; o >>= 1) { if (e < o) red[e] += red[e + o]; __syncthreads(); }
        if (e == 0) acc += p * red[0];
        __syncthreads();
    }
    if (e == 0) Drow[(int64_t)t * H + h] = acc;
#else
    (void)Dh;
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < L; ++t) {
        float sc[3840];
        for (int h = 0; h < H; ++h) {
            const float* q = qkv + (int64_t)t * 3 * H * Dh + h * Dh;
            const float inv8 = 1.0f / std::sqrt((float)Dh);
            for (int s = 0; s < L; ++s) {
                const float* k = qkv + (int64_t)s * 3 * H * Dh + H * Dh + h * Dh;
                float dsum = 0.f;
                for (int e = 0; e < Dh; ++e) dsum += q[e] * k[e];
                sc[s] = dsum * inv8;
            }
            const float M = mrow[(int64_t)t * H + h], S = srow[(int64_t)t * H + h];
            const float* dol = dout + (int64_t)t * H * Dh + h * Dh;
            float acc = 0.f;
            for (int s = 0; s < L; ++s) {
                float inner = 0.f;
                const float* v = qkv + (int64_t)s * 3 * H * Dh + 2 * H * Dh + h * Dh;
                for (int e = 0; e < Dh; ++e) inner += dol[e] * v[e];
                acc += expf(sc[s] - M) / S * inner;
            }
            Drow[(int64_t)t * H + h] = acc;
        }
    }
#endif
}

__global__ void kernel_head_mha_bwd_dq(const float* __restrict__ dout, const float* __restrict__ qkv,
                                       const float* __restrict__ Drow, const float* __restrict__ mrow,
                                       const float* __restrict__ srow, float* __restrict__ dqkv,
                                       int L, int H, int Dh) {
#if defined(__HIP_DEVICE_COMPILE__)
    const int t = blockIdx.x, h = blockIdx.y, e = threadIdx.x;
    if (t >= L || e >= Dh || Dh > 64) return;
    __shared__ float red[64];
    __shared__ float sc[3840];
    const float* q = qkv + (int64_t)t * 3 * H * Dh + h * Dh;
    const float inv8 = rsqrtf((float)Dh);
    for (int s = 0; s < L; ++s) {
        const float* k = qkv + (int64_t)s * 3 * H * Dh + H * Dh + h * Dh;
        red[e] = q[e] * k[e]; __syncthreads();
        for (int o = 32; o > 0; o >>= 1) { if (e < o) red[e] += red[e + o]; __syncthreads(); }
        if (e == 0) sc[s] = red[0] * inv8;
        __syncthreads();
    }
    const float M = mrow[(int64_t)t * H + h], S = srow[(int64_t)t * H + h];
    const float Dt = Drow[(int64_t)t * H + h];
    const float* dol = dout + (int64_t)t * H * Dh + h * Dh;
    float acc = 0.f;
    for (int s = 0; s < L; ++s) {
        const float* v = qkv + (int64_t)s * 3 * H * Dh + 2 * H * Dh + h * Dh;
        red[e] = dol[e] * v[e]; __syncthreads();
        for (int o = 32; o > 0; o >>= 1) { if (e < o) red[e] += red[e + o]; __syncthreads(); }
        const float ds = expf(sc[s] - M) / S * (red[0] - Dt) * inv8;
        const float* k = qkv + (int64_t)s * 3 * H * Dh + H * Dh + h * Dh;
        acc += ds * k[e];
        __syncthreads();
    }
    dqkv[(int64_t)t * 3 * H * Dh + h * Dh + e] += acc;
#else
    (void)Dh;
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < L; ++t) {
        float sc[3840], inner[3840];
        for (int h = 0; h < H; ++h) {
            const float* q = qkv + (int64_t)t * 3 * H * Dh + h * Dh;
            const float inv8 = 1.0f / std::sqrt((float)Dh);
            for (int s = 0; s < L; ++s) {
                const float* k = qkv + (int64_t)s * 3 * H * Dh + H * Dh + h * Dh;
                float dsum = 0.f;
                for (int e = 0; e < Dh; ++e) dsum += q[e] * k[e];
                sc[s] = dsum * inv8;
            }
            const float M = mrow[(int64_t)t * H + h], S = srow[(int64_t)t * H + h];
            const float Dt = Drow[(int64_t)t * H + h];
            const float* dol = dout + (int64_t)t * H * Dh + h * Dh;
            for (int s = 0; s < L; ++s) {
                const float* v = qkv + (int64_t)s * 3 * H * Dh + 2 * H * Dh + h * Dh;
                float dsum = 0.f;
                for (int e = 0; e < Dh; ++e) dsum += dol[e] * v[e];
                inner[s] = expf(sc[s] - M) / S * (dsum - Dt) * inv8;
            }
            for (int e = 0; e < Dh; ++e) {
                float acc = 0.f;
                for (int s = 0; s < L; ++s)
                    acc += inner[s] * qkv[(int64_t)s * 3 * H * Dh + H * Dh + h * Dh + e];
                dqkv[(int64_t)t * 3 * H * Dh + h * Dh + e] += acc;
            }
        }
    }
#endif
}

__global__ void kernel_head_mha_bwd_dk(const float* __restrict__ dout, const float* __restrict__ qkv,
                                       const float* __restrict__ Drow, const float* __restrict__ mrow,
                                       const float* __restrict__ srow, float* __restrict__ dqkv,
                                       int L, int H, int Dh) {
#if defined(__HIP_DEVICE_COMPILE__)
    const int s = blockIdx.x, h = blockIdx.y, e = threadIdx.x;
    if (s >= L || e >= Dh || Dh > 64) return;
    __shared__ float red[64];
    const float* k = qkv + (int64_t)s * 3 * H * Dh + H * Dh + h * Dh;
    const float* v = qkv + (int64_t)s * 3 * H * Dh + 2 * H * Dh + h * Dh;
    const float inv8 = rsqrtf((float)Dh);
    float acc = 0.f;
    for (int t = 0; t < L; ++t) {
        const float* q = qkv + (int64_t)t * 3 * H * Dh + h * Dh;
        red[e] = q[e] * k[e]; __syncthreads();
        for (int o = 32; o > 0; o >>= 1) { if (e < o) red[e] += red[e + o]; __syncthreads(); }
        const float M = mrow[(int64_t)t * H + h], S = srow[(int64_t)t * H + h];
        const float p = expf(red[0] * inv8 - M) / S;
        const float* dol = dout + (int64_t)t * H * Dh + h * Dh;
        red[e] = dol[e] * v[e]; __syncthreads();
        for (int o = 32; o > 0; o >>= 1) { if (e < o) red[e] += red[e + o]; __syncthreads(); }
        const float Dl = Drow[(int64_t)t * H + h];
        const float ds = p * (red[0] - Dl) * inv8;
        acc += ds * q[e];
        __syncthreads();
    }
    dqkv[(int64_t)s * 3 * H * Dh + H * Dh + h * Dh + e] += acc;
#else
    (void)Dh;
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < L; ++s) {
        float acc[64];
        for (int h = 0; h < H; ++h) {
            const float* k = qkv + (int64_t)s * 3 * H * Dh + H * Dh + h * Dh;
            const float inv8 = 1.0f / std::sqrt((float)Dh);
            for (int e = 0; e < Dh; ++e) acc[e] = 0.f;
            for (int t = 0; t < L; ++t) {
                const float* q = qkv + (int64_t)t * 3 * H * Dh + h * Dh;
                float dsum = 0.f;
                for (int e = 0; e < Dh; ++e) dsum += q[e] * k[e];
                const float M = mrow[(int64_t)t * H + h], S = srow[(int64_t)t * H + h];
                const float p = expf(dsum * inv8 - M) / S;
                const float* dol = dout + (int64_t)t * H * Dh + h * Dh;
                const float* v = qkv + (int64_t)s * 3 * H * Dh + 2 * H * Dh + h * Dh;
                float inner = 0.f;
                for (int e = 0; e < Dh; ++e) inner += dol[e] * v[e];
                const float Dl = Drow[(int64_t)t * H + h];
                const float ds = p * (inner - Dl) * inv8;
                for (int e = 0; e < Dh; ++e) acc[e] += ds * q[e];
            }
            for (int e = 0; e < Dh; ++e)
                dqkv[(int64_t)s * 3 * H * Dh + H * Dh + h * Dh + e] += acc[e];
        }
    }
#endif
}

__global__ void kernel_head_mha_bwd_dv(const float* __restrict__ dout, const float* __restrict__ qkv,
                                       const float* __restrict__ mrow, const float* __restrict__ srow,
                                       float* __restrict__ dqkv, int L, int H, int Dh) {
#if defined(__HIP_DEVICE_COMPILE__)
    const int s = blockIdx.x, h = blockIdx.y, e = threadIdx.x;
    if (s >= L || e >= Dh || Dh > 64) return;
    __shared__ float red[64];
    const float* k = qkv + (int64_t)s * 3 * H * Dh + H * Dh + h * Dh;
    const float inv8 = rsqrtf((float)Dh);
    float acc = 0.f;
    for (int t = 0; t < L; ++t) {
        const float* q = qkv + (int64_t)t * 3 * H * Dh + h * Dh;
        red[e] = q[e] * k[e]; __syncthreads();
        for (int o = 32; o > 0; o >>= 1) { if (e < o) red[e] += red[e + o]; __syncthreads(); }
        const float M = mrow[(int64_t)t * H + h], S = srow[(int64_t)t * H + h];
        const float p = expf(red[0] * inv8 - M) / S;
        acc += p * dout[(int64_t)t * H * Dh + h * Dh + e];
        __syncthreads();
    }
    dqkv[(int64_t)s * 3 * H * Dh + 2 * H * Dh + h * Dh + e] += acc;
#else
    (void)Dh;
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < L; ++s) {
        for (int h = 0; h < H; ++h) {
            const float* k = qkv + (int64_t)s * 3 * H * Dh + H * Dh + h * Dh;
            const float inv8 = 1.0f / std::sqrt((float)Dh);
            for (int e = 0; e < Dh; ++e) {
                float acc = 0.f;
                for (int t = 0; t < L; ++t) {
                    const float* q = qkv + (int64_t)t * 3 * H * Dh + h * Dh;
                    float dsum = 0.f;
                    for (int e2 = 0; e2 < Dh; ++e2) dsum += q[e2] * k[e2];
                    const float M = mrow[(int64_t)t * H + h], S = srow[(int64_t)t * H + h];
                    const float p = expf(dsum * inv8 - M) / S;
                    acc += p * dout[(int64_t)t * H * Dh + h * Dh + e];
                }
                dqkv[(int64_t)s * 3 * H * Dh + 2 * H * Dh + h * Dh + e] += acc;
            }
        }
    }
#endif
}
