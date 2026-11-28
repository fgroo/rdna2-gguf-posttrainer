// ---------------------------------------------------------------------------
// FP16 conversions
// Conversions between FP32 and FP16 and the packed FP16 pair that the
// dot-product instructions consume.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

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
