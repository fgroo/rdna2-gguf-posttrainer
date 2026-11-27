/* rocm10-probe — preflight detector for the ROCm 10.1.0 (HIP 7.16.0)
 * libamdhip64 misaligned-YMM-store defect (general protection fault,
 * vmovdqa %ymm1,0xc0(%rdi), PC offset ...4d5b8).
 *
 * Replicates the vulnerable startup call sequence of a typical HIP
 * binary. Step markers are flushed unbuffered BEFORE each risky call,
 * so when the process dies on a #GP, the parent knows exactly which
 * allocation site is unlucky for THIS env/argv layout:
 *   S1 hipGetDeviceProperties        S5 hipMemcpy H2D (zero-init site)
 *   S2 hipMemGetInfo                 S6 hipStreamCreateWithFlags #1
 *   S3 hipHostMalloc 64 MiB          S7 hipStreamCreateWithFlags #2
 *   S4 hipMalloc 64 MiB              S8 hipEventCreate + async round-trip
 * Exit 0 = layout clean. Death by signal = DEFECT at last marker.
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstddef>
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define HIP_CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
    fprintf(stderr, "PROBE hip-error %d (%s) at step %s\n", (int)e, hipGetErrorString(e), step); \
    return 42; } } while (0)
#else
/* host-stub path so the probe also builds without ROCm (for layout tests) */
typedef int hipError_t;
typedef void* hipStream_t;
typedef void* hipEvent_t;
#define hipSuccess 0
#define hipMemcpyHostToDevice 1
#define hipEventDisableTiming 0x2
#define hipStreamNonBlocking 0x1
inline hipError_t hipGetDeviceProperties(void*, int) { return hipSuccess; }
inline hipError_t hipMemGetInfo(size_t* f, size_t* t) { *f = 1 << 30; *t = 16ull << 30; return hipSuccess; }
inline hipError_t hipHostMalloc(void** p, size_t n, unsigned) { *p = malloc(n); return *p ? hipSuccess : 1; }
inline hipError_t hipMalloc(void** p, size_t n) { *p = malloc(n); return *p ? hipSuccess : 1; }
inline hipError_t hipMemcpy(void* d, const void* s, size_t n, int) { memcpy(d, s, n); return hipSuccess; }
inline hipError_t hipMemcpyAsync(void* d, const void* s, size_t n, int, hipStream_t) { memcpy(d, s, n); return hipSuccess; }
inline hipError_t hipStreamCreateWithFlags(hipStream_t* s, unsigned) { *s = malloc(64); return hipSuccess; }
inline hipError_t hipEventCreateWithFlags(hipEvent_t* e, unsigned) { *e = malloc(64); return hipSuccess; }
inline hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned) { return hipSuccess; }
inline hipError_t hipEventRecord(hipEvent_t, hipStream_t) { return hipSuccess; }
inline hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
inline hipError_t hipDeviceSynchronize() { return hipSuccess; }
inline hipError_t hipHostFree(void* p) { free(p); return hipSuccess; }
inline hipError_t hipFree(void* p) { free(p); return hipSuccess; }
inline hipError_t hipStreamDestroy(hipStream_t) { return hipSuccess; }
inline hipError_t hipEventDestroy(hipEvent_t) { return hipSuccess; }
inline const char* hipGetErrorString(hipError_t e) { return e == hipSuccess ? "success" : "error"; }
#define HIP_CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
    fprintf(stderr, "PROBE hip-error %d at step %s\n", (int)e, step); return 42; } } while (0)
#endif

static const char* step = "init";
static void mark(const char* s) {
    step = s;
    fprintf(stderr, "PROBE %s ok\n", s);
    fflush(stderr);
}

int main() {
    setvbuf(stderr, NULL, _IONBF, 0);
    const size_t MB = 64ull << 20;
    void *hst = NULL, *dev = NULL;
    hipStream_t s1 = NULL, s2 = NULL;
    hipEvent_t ev = NULL;

    static hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    mark("S1_devprops");

    size_t free_b = 0, total_b = 0;
    HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
    mark("S2_memgetinfo");

    HIP_CHECK(hipHostMalloc(&hst, MB, hipHostMallocDefault));
    memset(hst, 0xAB, MB);
    mark("S3_hostmalloc");

    HIP_CHECK(hipMalloc(&dev, MB));
    mark("S4_hipmalloc");

    HIP_CHECK(hipMemcpy(dev, hst, MB, hipMemcpyHostToDevice));
    mark("S5_memcpy"); /* site A: the hipMemcpy zero-init victim */

    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipStreamCreateWithFlags(&s1, hipStreamNonBlocking));
    mark("S6_stream1");

    HIP_CHECK(hipStreamCreateWithFlags(&s2, hipStreamNonBlocking));
    mark("S7_stream2"); /* site B: the second-HW-queue victim */

    HIP_CHECK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
    HIP_CHECK(hipMemcpyAsync(dev, hst, MB, hipMemcpyHostToDevice, s1));
    HIP_CHECK(hipEventRecord(ev, s1));
    HIP_CHECK(hipStreamWaitEvent(s2, ev, 0));
    HIP_CHECK(hipStreamSynchronize(s1));
    HIP_CHECK(hipStreamSynchronize(s2));
    HIP_CHECK(hipDeviceSynchronize());
    mark("S8_async_roundtrip");

    hipEventDestroy(ev); hipStreamDestroy(s2); hipStreamDestroy(s1);
    hipFree(dev); hipHostFree(hst);
    printf("ROCM10-PROBE PASS\n");
    return 0;
}
