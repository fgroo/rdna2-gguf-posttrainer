# HANDOFF v1.5.2 — Phase D+A (training-path memory hygiene + resident-first slab)

> 2026-11-18. Implements the Q&A directive phases D→A of the architecture
> consult (`HANDOFF-v1.5.1-architecture-consult.md`). Phase B (size_t
> kernel-index audit + head-arena diet) and Phase C (double-buffered prefetch)
> are NOT in this drop. Companion: `MERGE-CHECKLIST.md` (all 7 standing
> regressions re-checked, green).

## What changed (single file: `rocm_dp4a_and_fp16_dot2_gguf_lora_trainer_v1.5.cpp`)

### Phase D — training-path memory hygiene
1. **DeviceBuffer dual-mode** (`g_train_alloc_vram`, flipped in `main()` when
   `--rtok` is set, i.e. the queue/training path): plain `hipMalloc` +
   stream-ordered `hipMemsetAsync` zeroing. The suite path still allocates
   `hipMallocManaged` (hidden host-write contract, consult Q8a — rejected
   Option (b)). `set_view`/`owned` added so buffers can alias slab memory.
2. **Pinned staging for every per-batch H2D** (`meta_stage`, `(BT+2)*4` B):
   `d_ids`/`d_cu` (encode) and `d_tqt`/`d_mpos` (run_batch) now copy from one
   reused pinned buffer; the uploads are synchronous so sequential reuse is
   race-free (consult Q10 rule 2). Weight streams were already pinned via
   `HostFrozenGGUFMatrix::pinned_blocks`; `emb_stage` was already pinned.
3. **Fail-fast invariants** (consult Q12): `TRAINER_RT_ASSERT` (exit 2 in
   userspace before GPU packets) + host envelope scan per batch: T/B/M caps,
   `cu_seqlens` consistency, per-seq length ≤ 3840 (`sc[3840]`), every token
   id < vocab, every marker position < T. < 15 µs at T=16k on the X3D.
4. **Startup asserts**: discrete `gfx1030` agent check (`HIP_VISIBLE_DEVICES`
   guard, override `TRAINER_ALLOW_ANY_GPU=1`); `RLIMIT_MEMLOCK` printed.
5. **Queue depth / teardown**: one `hipDeviceSynchronize()` per training step
   and before queue-mode teardown (deterministic frees).
6. **Dual-compile restored** (§7.1 constraint, broken since v1.4's SECTION 9.3):
   host stubs for `hipHostMalloc`/`hipHostFree`/`hipMemGetInfo`/
   `hipGetLastError`; guarded CPU bodies for all SECTION 9.3 kernels
   (layernorm fwd/bwd-dx/bwd-wb, gelu fwd/bwd, add_qtype_emb, type_emb_bwd,
   gather/add rows, head MHA fwd/bwd_D/dq/dk/dv — serial per-(t,h) lane
   emulation, OMP over t/s); all 21 raw `<<<...>>>` launches converted to
   `HIP_LAUNCH(...)` (GPU path = `hipLaunchKernelGGL` on the default stream,
   semantics identical). g++ and hipcc both build clean again.

### Phase A — monolithic resident-first weight slab (Q2)
1. **Budget formula** (consult Q2a/Q3): after HIP init,
   `B_guard = max(1536 MiB, total/10)` (Xwayland DRM-BO spike floor),
   `B_param_opt = 256 MiB`, `C_tok = 239616` (enc 86016 + head 153600) +
   `C_meta = 64`. `BT = min(cap 16384, max(BT_floor, round256(BT_raw)))`;
   `BT_floor = --batch-tokens` (default 4096). Cap stays 16384 because the
   Q3 size_t kernel-index audit (overflow at BT ≥ 13,982 for 32-bit math) is
   Phase B work — arena math here uses `size_t(BT)` sizes that are safe at
   16384.
2. **Resident-first decision**: resident iff the streaming BT requirement is
   not strictly larger AND `B_weights + C_tok*BT <= free_b - B_guard`.
3. **Slab layout** (Q2c): ONE monolithic `hipMalloc` of
   `B_weights = L * (sum of per-tensor align256 bytes)`. Layer stride is the
   SUM of aligned tensor sizes — aligning only the layer sum (first draft)
   let the last tensor bleed into the next layer's first tensor; fixed.
   `DeviceFrozenGGUFMatrix::bind_view` binds slab views (no per-matrix
   allocations); uploads are one synchronous `hipMemcpy` per tensor from the
   pinned host shadow, ONCE at startup, then `hipDeviceSynchronize()`.
4. **Dispatch**: queue forward uses `gpu_staging.mat_for(l, k)` → resident
   slab views or the v1.5.1 streaming staging (fallback). The streaming path
   code is byte-identical to v1.5.1 behavior.
5. **Q2b fallback**: single slab `hipMalloc` attempt; on failure
   `(void)hipGetLastError()` clears state, mode flips to STREAMING, training
   proceeds. No OOM-retry loops (ROCr VMM churn). `TRAINER_FORCE_STREAMING=1`
   forces the fallback for testing without a VRAM-emptying second process.

## Verification (gfx1030, RX 6800, ROCm 10.1.0 / HIP 7.16.0)

| check | result |
|---|---|
| hipcc build (`-O3 -std=c++17 --offload-arch=gfx1030`) | clean, 0 errors |
| g++ build (`-O3 -std=c++17 -fopenmp -mavx2 -mf16c -mfma`) | clean, 0 errors (broken since v1.4, now restored) |
| Suite PARTs 1-9, `./v1.5.2 served_model_runtime.model_desc` | **exit 0**, `[Success] All Gate-Checked Audit Items (PARTs 1-9 ...)` |
| Queue smoke resident (tiny model, GPU) | 3/3 runs exit 0, val NLL 0.672362 / 0.672972 / 0.673527, RESIDENT slab 1 MiB / 14 tensors, BT=16384 |
| Queue smoke `TRAINER_FORCE_STREAMING=1` (GPU) | exit 0, val NLL 0.672793 (matches resident within float noise) |
| Queue smoke CPU (g++ build) | exit 0, val NLL 0.673359 |
| Exported snapshots NaN/Inf scan (5 runs × 124+46 tensors) | 0 NaN/Inf in all |
| MERGE-CHECKLIST grep audit | a: `sign_stream`=0 · b: 2× `d_neg_logpi * (` · c: X3D block present · d: desc-clobber guarded · e: `vw_nat_vec` · f: unconditional `allocate` in `copy_from_host` · g: no `st <= 25` |
| Oversize enforcement | old `train_oversize.rtok` (designed for BT=4096) now TRAINS CLEAN under BT auto-sizing — sequences ≤ 3840 are no longer oversize at BT=16384; the `L > BT` / `T > BT` / `M > BT` exits still fire at the auto-sized BT (asserted in run_batch) |

### Known issue (inherited, NOT introduced by v1.5.2)

The 30-seq × 3500-token long-sequence stress input
(`T=106,971`, all sequences ≤ 3840) crashes in queue mode **on committed
v1.5.1 identically** — verified: `26eb0a5` build SIGSEGVs (139) / Bus-errors
(135) on the same file. v1.5.2 core backtrace: SIGBUS inside `hipMemcpy` ←
`DeviceFrozenGGUFMatrix::copy_from_host` ←
`GPUWeightStreamStaging::stream_layer_and_gather_ple_to_gpu` (streaming
weight copy, batch 0, layer 0); crashes in RESIDENT mode too (surfaced at
layer-0 MLP ops) and with `TRAINER_FORCE_STREAMING=1`, so it is independent
of the Phase A slab. The v1.5 handoff documents the same input as "SIGSEGV
once, completed on a rerun with V14DBG=1" — flaky, both builds, first batch
only. Suspects for the Phase B/C backlog: batch-0 first-touch of the lazy
`hipHostMalloc` weight-staging buffers interacting with the 16 MiB pinned
emb stage under memory pressure, or the async layer-0 kernel stream racing
the first weight DMA. NOT diagnosed to root cause in this drop. Note: this
input was also being run while the desktop GPU showed amdgpu wedges
(`GPU reset(25)`, "device wedged" in the kernel log) — treat hardware-state
correlation as a live hypothesis.

## Deferred to Phase B/C

- size_t kernel-index audit → raises `BT_cap` to 32768/65536 (Q3/Q12 #1).
- Head-arena diet (36 → 21 → 12 BT*D slices) (Q3).
- Phase C double-buffered prefetch streams/events (Q5) — depends on D+A
  baseline residency, which this drop locks down.
- Long-seq SIGBUS root cause (above).
- Second consecutive suite PASS run (first pass green; repeat when the GPU
  is not showing desktop-wedge symptoms).

## Build / run (unchanged interfaces)

```bash
hipcc -O3 -std=c++17 --offload-arch=gfx1030 -fopenmp -mavx2 -mf16c -mfma \
  -o rocm_dp4a_trainer_v1.5_gpu rocm_dp4a_and_fp16_dot2_gguf_lora_trainer_v1.5.cpp -lpthread
g++ -O3 -std=c++17 -fopenmp -mavx2 -mf16c -mfma \
  -o rocm_dp4a_trainer_v1.5_omp rocm_dp4a_and_fp16_dot2_gguf_lora_trainer_v1.5.cpp -lpthread

# suite (regression oracle)
./rocm_dp4a_trainer_v1.5_gpu served_model_runtime.model_desc   # exit 0

# queue mode (unchanged CLI); residency + BT auto-size logged at startup
./rocm_dp4a_trainer_v1.5_gpu --weights <safetensors> --rtok <v2> \
  [--val-rtok <v2>] --out <dir> [--epochs N] [--lr F] [--batch-tokens T]
TRAINER_FORCE_STREAMING=1   # exercise the Q2b streaming fallback
TRAINER_ALLOW_ANY_GPU=1     # override the gfx1030 startup assert
```
