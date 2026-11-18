# HANDOFF-v1.5.4-phase-c.md — Phase C: double-buffered prefetch streaming fallback

Implements task-3 (Q5) on top of v1.5.3 (6354c02). Design plan:
`PHASE-C-PLAN.md` (patch specs P1–P7, verification matrix, deviations table).
Commit: "v1.5.4: Phase C — prefetch streaming (sync-default; dual-stream opt-in
pending ROCm fix)".

## 1. What shipped

- **`d_stage_slab` (Q5b):** one `hipMalloc` of `2 * layer_bytes` in streaming
  mode, split into `d_slot[0]` / `d_slot[1]` at per-tensor `a256` offsets that
  are byte-identical to the resident slab layout. Swapped in via ONE new
  `mat_for()` branch (`stream_layers` before `res_layers`) — all 14 encoder
  kernel call sites unchanged (the Q1 clean boundary, verified: zero
  `HIP_LAUNCH(` remaining in the queue body; suite staging untouched at
  8681/8827/8904/9212).
- **Packed host layout (Q5c):** one pinned `hipHostMalloc(B_weights)` slab
  mirroring the same `a256` offsets; `h_layer_ptr(l) = slab + l*layer_bytes`;
  streaming moves ONE contiguous transfer per layer. RLIMIT_MEMLOCK pre-check
  (soft-limit × 9/10 heuristic) with fallback to a pageable
  `aligned_alloc(4096, B_weights)` slab + 2-slot pinned bounce ring (blocking
  CPU fill + blocking DMA in default mode; event-fenced in async). No
  `hipHostRegister` anywhere (v1.5.1 lesson).
- **Execution modes** (the shipping decision — see §3):
  - **Default = legacy-serial:** zero streams, zero events; kernels on the
    v1.5.3 legacy stream in strict program order (which the v1.5.3 diet's
    aliased slice views W0/W1/W2/gG require); streaming transfers are blocking
    `hipMemcpy` from the packed pinned slab. Still strictly better than
    v1.5.3 streaming: 1 contiguous transfer/layer instead of 7 per-tensor
    copies, no allocation churn, and the budget/lottery-free startup.
  - **Opt-in `TRAINER_ASYNC_STREAM=1`:** two `hipStreamNonBlocking` streams +
    5 timing-disabled events; the exact Q5 fenced prologue/loop
    (`hipStreamWaitEvent(copy_stream, ev_comp_done[nxt])` before overwriting
    `d_slot[nxt]`; `hipStreamWaitEvent(compute_stream, ev_h2d_done[cur])`
    before reading `d_slot[cur]`; `ev_comp_done[cur]` recorded per layer;
    prologue fenced with `ev_comp_done[0]` because `--grad-accum K>1` has no
    per-micro-batch sync; `ev_upload` fence protects pinned
    `meta_stage`/`emb_stage` reuse). **Startup-crashing under ROCm 10.1.0 —
    see §3.** `TRAINER_SYNC_STREAM=1` accepted as a no-op.
- **Teardown (Q10 rule 6):** `hipDeviceSynchronize` → stream sync → destroy
  events/streams (async mode only) → then the `hipFree`/`hipHostFree`
  destructors run. Unchanged v1.5.2 teardown rule otherwise.
- **Backward-turnaround note (Q5 item 4 deviation):** queue-mode backward is
  head-only and never reads encoder weights, so the "keep d_slot[(L-1)&1]
  resident across fwd→bwd" requirement is trivially satisfied and FP16
  layer-input checkpointing is N/A — per-step PCIe traffic is W (one forward
  pass), not 2W.
- **Env/CLI:** `TRAINER_FORCE_STREAMING=1` (v1.5.2 knob, kept) and new
  `--force-streaming` force streaming on this machine (ModernBERT-large fits
  resident — the only way to exercise the path). `--grad-accum`, BT
  auto-size, diet, everything from v1.5.3 untouched.

## 2. Bug fix carried in this commit (pre-existing v1.5.3)

`ENC_TOK` used `9*(D+M_ffn)/8` (36 B per 32 Q8_1 elements); the real
`block_q8_1` is `float d + float s + int32 qs_packed[8]` = **40 B** (line 541).
Drift = 0.125×(D+M_ffn) B/token. ModernBERT-large survived only via the 1 MiB
arena-ctor slack (456 B/tok × 16384 = 7.3 MB > 1 MiB would have overflowed —
it never ran there post-v1.5.3 on GPU; the tiny_bitdiff D=128 input drifted
917 KiB < 1 MiB and got lucky). The GPU-green modernbert_tiny input
(D=256/M=512, drift 1.57 MB) overflowed deterministically:
`arena overflow (encoder): 259260544 > 258736128` → exit 3. Fixed to
`((D + M_ffn)/32) * sizeof(block_q8_1)` — exact by construction. Found by the
GPU-green bit-diff impl-b had to skip (their HANDOFF-v1.5.3 §"For Phase C").

## 3. ROCm 10.1.0 stream-creation forensics (why async is opt-in)

### 3.1 The defect

`libamdhip64.so.7` (ROCm 10.1.0, HIP 7.16.0) zeroes an internal object with
**ALIGNED AVX-256 stores** (`vmovdqa %ymm1,0xc0(%rdi)`; gdb, both binaries,
identical PC `0x7ffff674d5b8`) onto a chunk that glibc only 16-BYTE-aligns →
`#GP` → SIGSEGV. Whether a given invocation faults is decided by the heap
layout, which shifts with **total env/argv bytes and the binary's own
allocation sequence** (single-byte env changes flip crash↔clean; gdb with
ASLR off is deterministic). Not fixed by the lead's 64B-malloc-alignment
LD_PRELOAD shim for the stream-create site → that object is not plain-malloc'd
(most likely `posix_memalign(…, 16, …)`).

### 3.2 Site map (same fault instruction, different first victims)

| binary / mode | first victim call | note |
|---|---|---|
| v1.5.4 + `hipStreamCreateWithFlags` #2 | `hipStreamCreateWithFlags` | the original Anomaly-1 report |
| v1.5.4 + `TRAINER_FORCE_STREAMING=1` (setup allocs shift history) | `hipMemcpy` (line 6796, first norm upload — BEFORE the streaming block) | env bytes (`=26`) alone flip it |
| **committed v1.5.3** (no streams anywhere) | `hipMemcpy` (same line) | **8/8 crashes unpadded; proves inherited** |
| v1.5.3/v1.5.4 with env pad 16 (recipe `PAD=$(printf 'P%.0s' $(seq 1 16))`) | — | stable |

### 3.3 Shim results

- Lead's `align64` malloc shim: does NOT fix stream-create (object not
  plain-malloc'd).
- This phase's `alignfix.so` (raises `posix_memalign`/`aligned_alloc`/
  `memalign` alignment floor to 64B): **fixes the `hipMemcpy` site** —
  cursed BT8192+val command went 3/3 exit 0 (val NLL 0.670526) — but NOT the
  stream-create site. Both shims combined still crash stream-create.

### 3.4 Sleep-diagnostic evidence (upstream-bug evidence, not a fix)

500 ms `usleep` between the two stream creates produced **both HW queues +
a full encode pass** (died later at the separate `kernel_add_qtype_emb` UTCL2
page fault). First HWq allocation observed taking ~40 ms. Suggests ROCr has a
lazy background-thread allocation race around multi-queue creation on
gfx1030 + ROCm 10.1.0.

### 3.5 Upstream report draft (ready to file)

Title: "HIP 7.16.0 (ROCm 10.1.0), gfx1030: hipStreamCreateWithFlags and
hipMemcpy crash with misaligned vmovdqa on 16B-aligned internal allocation".
Body: faulting instruction `vmovdqa %ymm1,0xc0(%rdi)` with `%rdi ≡ 16 (mod 32)`
(heap chunk, PIE base + brk); sensitivity to total env/argv bytes (single-byte
env flips reproduce); repro = any binary whose startup sequence reaches the
affected zero-init (committed v1.5.3 trainer: 8/8 SIGSEGV in `hipMemcpy` at
process start; 4/4 under `setarch -R`); alignment-raising `LD_PRELOAD` for
`posix_memalign` fixes the `hipMemcpy` site but not `hipStreamCreateWithFlags`
(indicating ≥2 affected allocation paths); sleep-between-creates changes the
outcome (race hint). Happy to provide core dumps and straces.

### 3.6 Shipped mitigation

The zero-stream default allocates **nothing new** — the crash surface is
byte-identical to v1.5.3's, measured **8/8 stable** on the same recipe where
v1.5.3 is 8/8 stable. Additionally a build-time `ROCR_HEAP_PAD` (default 16,
BSS byte array) documents/absorbs layout sensitivity; and for GPU debugging
`LD_PRELOAD=/tmp/alignfix.so` (recipe in §3.3) makes every queue command
runnable regardless of argv. The suite path never allocates the affected
object and runs green with or without any recipe.

## 4. Verification numbers (gfx1030 RX 6800, ROCm 10.1.0 / HIP 7.16.0)

| check | result |
|---|---|
| hipcc build (`-O3 -std=c++17 --offload-arch=gfx1030 -fopenmp -mavx2 -mf16c -mfma`) | clean, 0 errors |
| g++ build (`-O3 -std=c++17 -fopenmp -mavx2 -mf16c -mfma`) | clean, 0 errors |
| Suite PARTs 1–9 ×2 (fresh, post-change) | exit 0 both; logs differ from v1.5.3's suite logs only in PART 9 p50 wall-clock lines (0.0064→0.0068 ms noise) |
| Host-stub bit-diff matrix (tiny_bitdiff, g++): v1.5.3-vs-v1.5.4 resident / resident-vs-forced-stream / async-vs-sync-stream / grad-accum K=2 | all logs identical, all exported checkpoints BYTE-identical (6 sim runs) |
| A/B green-model: v1.5.3 vs v1.5.4 (default BT) | v1.5.3 exit 3 `arena overflow` ×8 (its ENC_TOK bug, expected); v1.5.4 trains through, val NLL 0.670227 (BT 8192+val) / 0.670526 — reproduces impl-da's green-family NLL 0.672±0.001 |
| GPU determinism matrix (green, 2 epochs each): resident ×2, forced-stream ×2 | all exit 0; val NLL 0.653717 / 0.654774 / 0.653143 / 0.654224 — resident-vs-stream inside the run-to-run noise band |
| GPU ckpt fp-noise quantification (green soak ckpts, 32 F16 tensors) | fs×2 max|Δw| = 5.4e-3; fs-vs-resident max|Δw| = 4.7e-3 → resident-vs-stream delta == run-noise floor (GPU atomics), i.e. no streaming-specific discrepancy |
| Resident soak (green `--soak`, BT capped 256): **15 batches**, 30 steps | exit 0; 22.17 → 21.58 steps/s |
| **Forced-stream soak: 15 batches**, 30 steps ×2 | exit 0 both; 22.18 → 21.45 steps/s; **11 MiB streamed, ≈ B_weights/step (1W forward-only, see PHASE-C-PLAN §0)**; loss 1.05397 vs resident 1.05407 at step 10 (fp noise) |
| Grad-accum K=2 GPU smoke (green) | exit 0, val NLL 0.670239 (K=1: 0.670227) |
| Async opt-in startup attempt (recorded per plan) | exit 139 (§3 defect) — documented, not blocking |
| MERGE-CHECKLIST a–g | all pass (sign_stream=0/parity=4, d_neg_logpi sites=2, x3d present, desc guarded, vw_nat_vec=2, unconditional allocate, no `st <= 25`) |
| Phase C greps | 0 bare `HIP_LAUNCH(` in queue body; 0 sync `hipMemset(` in queue body; `hipHostRegister` mentions = comments only; all queue launches/copy-zeros carry `compute_stream` in async mode |

Known non-blocking inherited issues (documented, not introduced by v1.5.4):
`kernel_add_qtype_emb` UTCL2 "Page not present" (HANDOFF-v1.5 BUG 1 family —
fired once on v1.5.4 sync-stream and matches impl-b's `gpu_v152_*.log` NaN
entries on the same tiny input family) and tiny_bitdiff GPU NaN flakiness
(v1.5.3 run1 reproduced `val NLL nan` under identical invocation where v1.5.4
also NaN'd — same family; the green input family is the GPU-clean one).

## 5. Q5 PCIe/compute crossover table (7B Q4_K_M reference, directive Q5)

| BT | PCIe-only ceiling (2W) | compute ceiling (~24 TOPS) | bottleneck |
|---|---|---|---|
| 256 | 780 tok/s | ~570 tok/s | overlap transition ~520 tok/s |
| 1 024 | 3 120 tok/s | ~570 tok/s | compute-bound ~560 tok/s |
| 4 096 | 12 485 tok/s | ~570 tok/s | compute-bound ~570 tok/s |
| 16 384 | 49 950 tok/s | ~570 tok/s | compute-bound ~570 tok/s |

Crossover BT* ≈ 190–350 tokens. Measured on modernbert_tiny: streaming
steps/s == resident steps/s (22.2 vs 22.2; 21.5 vs 21.6) — confirms the
design target "streaming ≈ resident at every BT this trainer uses".
Queue-mode correction: head-only backward means PCIe traffic is **W/step**
(1 forward pass), halving the PCIe ceilings above; compute remains the
bottleneck at BT ≥ 1024 regardless.

## 6. Rollback

Single commit; `git revert` restores v1.5.3. The zero-stream default makes
v1.5.4's execution semantics v1.5.3-identical except for the packed-slab
streaming transfers and the ENC_TOK fix.
