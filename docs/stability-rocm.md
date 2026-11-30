# Stability on ROCm and RDNA2

Every rule in this document corresponds to a crash that happened on real
hardware: a Radeon RX 6800 (gfx1030) that also drives a desktop, running
ROCm 10.1.0 unless stated otherwise. Several of those crashes wedged the
`amdgpu` kernel driver and needed a reboot. The rules are cheap to follow
and expensive to break.

## What was measured

| Memory pattern | Result |
|---|---|
| One persistent device allocation, partitioned by offset, plus bump arenas | **Stable** — never crashed |
| One pinned host block (`hipHostMalloc`), all uploads with `hipMemcpy` | **Stable** — 150-batch run without incident |
| `hipMallocManaged`, written from the host, no allocation churn | Worked when fresh; failed after heavy churn and a driver wedge |
| `hipHostRegister` on heap-allocated vectors | **Broken** — overlapping page registrations corrupt DMA |
| Freeing and reallocating per layer, synchronous `hipMemset` after allocation | **Broken** — kernel results came back zeroed |
| Writing past a batch-sized buffer | **Broken** — driver wedge |
| Plain device buffers written directly by the host | Corrupts data: device memory is not host-writable |

## The rules

1. **Allocate once.** Frozen weights, activation arenas and trainable
   tensors get one persistent allocation each. Nothing is allocated or
   freed inside the training loop.
2. **Partition by offset.** One allocation is split with 256-byte-aligned
   offsets rather than issuing many allocations.
3. **Pin the sources.** Every host-to-device upload starts in pinned memory
   (`hipHostMalloc`). Do not register existing heap pages instead.
4. **Zero asynchronously.** Use `hipMemsetAsync` in stream order. A
   synchronous `hipMemset` right after allocation once erased kernel
   results.
5. **Never exceed the batch capacity.** Sequence counts and token counts
   are checked against the chosen batch size before anything is uploaded;
   violations exit with code 2.
6. **Check data-dependent indices on the host.** Token ids, sequence bounds
   and marker positions are scanned on the CPU before each batch. Scanning
   32,768 integers takes microseconds; an out-of-range gather on the GPU
   can take the machine down.
7. **Use 64-bit index arithmetic.** At 32,768 tokens a byte offset
   expressed in a 32-bit integer overflows.
8. **Synchronize once per step, and before teardown.** A short launch queue
   leaves the display responsive; a final `hipDeviceSynchronize` before any
   free avoids faults from ROCm's background threads during exit.

## Sharing the GPU with a desktop

The display server allocates memory dynamically — opening a window can take
another 256–512 MiB. If a training run consumes everything else, the driver
silently moves its memory to system RAM, which is about twenty times slower,
or faults. The memory engine therefore always reserves
`max(1.5 GiB, 10 % of VRAM)`; see [memory-engine.md](memory-engine.md).

Also pin the discrete GPU. Desktop CPUs with integrated graphics expose a
second ROCm device; `HIP_VISIBLE_DEVICES=0` (or whichever index is the
discrete card) avoids it. Queue mode verifies the GPU is a gfx1030 and
refuses to run otherwise, unless `TRAINER_ALLOW_ANY_GPU=1` is set.

## The ROCm 10.1.0 runtime defect

### Symptom

Under ROCm 10.1.0 (HIP 7.16.0) a HIP program can die at startup with a
segmentation fault inside the runtime itself, before any of its own kernels
run:

```
kernel: traps: my_program[1234] general protection fault ip:…4d5b8 … in libamdhip64.so.7.16.0-…
```

Whether a given invocation crashes depends on the layout of its environment
and arguments: adding one byte to the environment can turn a crash into a
clean run and back. For one code path the outcome is random, about 50 %
per launch even with identical arguments. The failure is in the user
process; the driver and the GPU stay healthy.

### Cause

The runtime zero-initializes an internal object with *aligned* 256-bit
stores (`vmovdqa`) but obtains the memory with 16-byte alignment only. An
aligned store to an address that is not 32-byte aligned raises a general
protection fault. The first runtime call that allocates the affected object
is the one that crashes — `hipMemcpy` in one program, the second
`hipStreamCreateWithFlags` in another.

### What to do

- **ROCm 7.2 is not affected.** The probe below passes on every run.
- **On ROCm 10.1**, either avoid creating streams (the default here), or
  run with a patched copy of the runtime library in which the aligned
  256-bit stores are replaced by unaligned ones. The unaligned form has
  identical semantics and cannot fault. `tools/rocm-align-defect/` contains
  a probe that detects the defect for a given invocation and the script
  that produces the patched copy; see its README.

### Lessons from a failed dual-stream variant

A variant that copied layer *n+1* while layer *n* computes — a second
stream plus events — was built and removed. On ROCm 10.1 the second stream
creation hit the defect above. On ROCm 7.2 the run *appeared* to succeed:
exit code 0, a `DONE` line, eleven times the normal steps per second — with
an untrained model and ten `PERMISSION_FAULTS` page faults in the kernel
journal, because kernels faulted and the ignored return values swallowed
the errors. Three rules follow, and they apply to any future explicit-stream
work here:

- **Check every API return value on a path that uses explicit streams.**
  The single-stream path may rely on the per-step synchronization; an
  overlapped path may not.
- **Audit buffer lifetimes.** Freeing memory that a non-default stream still
  reads is not deferred the way it is for the legacy stream.
- **Treat a suspiciously fast run as a failure.** A step rate far above the
  measured baseline means work is not happening.
