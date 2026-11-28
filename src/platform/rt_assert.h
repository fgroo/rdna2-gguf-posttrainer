// ---------------------------------------------------------------------------
// Fail-fast assertions
// TRAINER_RT_ASSERT exits with code 2 before a bad batch can reach the GPU.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

// v1.5.2 (Q12): fail fast in userspace BEFORE launching bad GPU packets —
// this is the invariant that prevents amdgpu wedges (reboot-grade failures).
#define TRAINER_RT_ASSERT(cond, msg, ...) do { \
    if (__builtin_expect(!(cond), 0)) { \
        std::fprintf(stderr, "[FATAL INVARIANT %s:%d] " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        std::fflush(stderr); \
        std::_Exit(2); \
    } \
} while (0)
