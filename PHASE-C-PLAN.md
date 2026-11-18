# PHASE-C-PLAN.md — v1.5.4: double-buffered prefetch streaming fallback

Plan for task-3 (Phase C). Anchored against **HEAD = 6354c02 (v1.5.3)**, file
`rocm_dp4a_and_fp16_dot2_gguf_lora_trainer_v1.5.cpp` (10140 lines). Every patch
quotes 1–2 surrounding anchor lines; re-verify anchors before splicing (T1/T2
are already merged, so line numbers below are HEAD-accurate as of drafting).

## 0. Scope

- ONLY the queue-mode training path (`run_laya_queue_mode`, lines 6476–7430)
  gains two `hipStreamNonBlocking` streams + timing-disabled events and a
  double-buffered weight-stage slab for **non-resident** (streaming) runs.
- The SUITE (PARTs 1–9) is the regression oracle and stays **single-stream,
  managed-alloc, untouched**: `GPUWeightStreamStaging::allocate()` and
  `stream_layer_and_gather_ple_to_gpu()` keep their exact behavior (suite call
  sites: 8681/8682, 8827, 8904, 9212/9214). Queue-mode streaming switches to
  NEW methods + a new slab; the old per-tensor staging path becomes
  queue-unused but survives for the suite.
- Resident mode is untouched except for one stream-affinity change (all queue
  kernels move from the implicit null stream to `compute_stream`; program
  order and numerics are unchanged on a single in-order stream).
- Backward is **head-only** (7057: `// ---- backward: head only ---`): it never
  touches encoder weights, so Q5's FP16 layer-input checkpointing / 2W-vs-3W
  turnaround analysis collapses to **1W of PCIe per step (forward only)** and
  the "keep d_slot[(L-1)&1] resident across fwd→bwd" requirement is satisfied
  trivially — nothing overwrites the stage slab between `encode()` calls.
  Documented as an intentional deviation, not an omission.

### Deviations from the directive text (with reasons)

| Directive says | This repo does | Why |
|---|---|---|
| `TRAINER_FORCE_STREAM=1` | keep existing `TRAINER_FORCE_STREAMING` (line 6552, v1.5.2 knob) | knob already exists and is printed in logs; renaming breaks reproducibility |
| "FP16 layer-input checkpointing so backward uploads each layer once (2W)" | N/A — encoder is frozen; backward never reads encoder weights | queue-mode backward is head-only (7057–7186) |
| 4 events | 5 events (`ev_upload` added) | Q10 rule 2: fence host writes to pinned `meta_stage`/`emb_stage` before reuse across micro-batches (K>1 grad-accum has no per-micro-batch device sync) |
| Prologue copy into `d_slot[0]` unfenced | prologue fenced with `hipStreamWaitEvent(copy_stream, ev_comp_done[0])` | with `--grad-accum K>1` the host enqueues batch b+1's prologue while batch b's compute may still read slot 0 → TDR-style race; the fence costs nothing when idle (event already signaled) |

## 1. Current-state evidence (anchors)

- No streams/events exist anywhere: `hipStreamCreate|hipEventCreate` → 0 hits.
  All launches go through `HIP_LAUNCH(kernel, grid, block, ...)` =
  `hipLaunchKernelGGL(kernel, grid, block, 0, 0, ...)` (lines 164–165; host
  stub at 185). Stream argument is the **second** `0`.
- Streaming today = 7 per-tensor `hipMalloc`s + 7 **synchronous**
  `hipMemcpy` per layer switch, guarded by `currently_loaded_layer`:
  ```cpp
  3785:         if (!resident_weights && currently_loaded_layer != layer_idx) {
  3786:             total_streamed_bytes += d_w_q.copy_from_host(host_w.w_q);
  ```
  and `copy_from_host` (3651–3665) does `hipMemcpy(d_q8.data, pinned, bytes,
  hipMemcpyHostToDevice)` from lazily-pinned `pinned_blocks()` staging.
- The clean boundary Q1 predicted exists: every encoder GEMM reads weights via
  `gpu_staging.mat_for(l, k).ptr()` — e.g.
  ```cpp
  6763:                        gpu_staging.mat_for(l, 0).ptr(), q8D.data, ql.data, T, D, nb_D, gpu_staging.mat_for(l, 0).is_q4_0());
  ```
  (14 call sites: 6763, 6765, 6767, 6776, 6782, 6784, 6788 + dbg-gated twins).
  **No kernel call site changes in Phase C.**
- Resident slab layout, per-tensor `a256` strides (6520–6528):
  ```cpp
  6528:     size_t layer_bytes = lq + lk + lv + lo + lg + lu + ld;
  6529:     size_t B_weights = size_t(num_layers) * layer_bytes;
  ```
- Streaming VRAM budget already reserved for exactly the Phase C slab:
  ```cpp
  6556:     size_t B_vram_weights = is_resident ? B_weights : 2 * layer_bytes;
  ```
- Host weights live in `std::vector<block_q8_0/block_q4_0>` inside
  `host_layers[num_layers]` (quantized at 6614–6620); pinned per-tensor
  staging is created lazily only by `copy_from_host` — a packed host slab
  therefore never doubles the pinned footprint.
- Mid-flight host syncs that kill overlap (queue mode only):
  6749, 6792, 6794 (encode), 7004, 7041, 7053, 7096, 7106, 7114, 7144, 7160,
  7177, 7183 (run_batch). Per-step sync stays: 7261 (K=1) / 7279 (K>1).
- Per-batch pinned uploads (sync today): ids/cu/emb at 6742/6744/6747,
  tqt/mpos at 6976/6980. Host D2H readback of scorer logits at 7047; gsc
  grad upload at 7052.
- CPU-stub block ends at line 231 (`hipDeviceSynchronize` stub) — Phase C adds
  its stubs there so the `-fopenmp` host build keeps working.
- HANDOFF-v1.5.3 "For Phase C" notes: diet aliasing (W0/W1/W2/gG) assumes
  single-stream program order → **all arena kernels must share ONE
  compute_stream**; `B_vram_weights = 2*layer_bytes` already in the BT formula;
  grid-y = T launches cap BT (F3) — Phase C raises no caps.

## 2. Patches

### P1 — Stream/event infrastructure (task item 1)

**P1a** — `HIP_LAUNCH_S` beside `HIP_LAUNCH` (HIP branch, line 164):
```cpp
164: #define HIP_LAUNCH(kernel, grid, block, ...) \
165:     hipLaunchKernelGGL(kernel, grid, block, 0, 0, __VA_ARGS__)
```
→ add after 165: `#define HIP_LAUNCH_S(kernel, stream, grid, block, ...) \
    hipLaunchKernelGGL(kernel, grid, block, 0, stream, __VA_ARGS__)`.
Host-stub branch (line 185):
```cpp
185: #define HIP_LAUNCH(kernel, grid, block, ...) kernel(__VA_ARGS__)
```
→ add `#define HIP_LAUNCH_S(kernel, stream, grid, block, ...) kernel(__VA_ARGS__)`.

**P1b** — CPU stubs after line 231 (`inline hipError_t hipDeviceSynchronize() { return hipSuccess; }`):
`typedef int hipStream_t; typedef int hipEvent_t;` + no-op
`hipStreamCreateWithFlags/hipStreamDestroy/hipStreamSynchronize`,
`hipEventCreateWithFlags/hipEventDestroy/hipEventRecord/hipStreamWaitEvent/
hipEventSynchronize`, `hipMemcpyAsync(void*,const void*,size_t,int,hipStream_t)`
(stub = plain `std::memcpy`), `#define hipStreamNonBlocking 0x1`,
`#define hipEventDisableTiming 0x2`.

**P1c** — create streams/events in `run_laya_queue_mode` right after the
residency print:
```cpp
6563:     std::cout << "[queue] residency: " << (is_resident ? "RESIDENT (weights in VRAM)" : "STREAMING (weights in host RAM)")
6564:               << " | weights " << (B_weights >> 20) << " MiB | guard " << (B_guard >> 20)
```
Insert block: `hipStream_t compute_stream, copy_stream;` both
`hipStreamCreateWithFlags(&s, hipStreamNonBlocking)`; if
`getenv("TRAINER_SYNC_STREAM")` → `copy_stream = compute_stream` (Q12 rank-2
recovery, zero recompile) and print `[queue] TRAINER_SYNC_STREAM=1 ...`.
Events `ev_h2d_done[2], ev_comp_done[2], ev_upload` via
`hipEventCreateWithFlags(hipEventDisableTiming)`. Local launch/upload macros:
`#define QLAUNCH(k, g, b, ...) HIP_LAUNCH_S(k, compute_stream, g, b, __VA_ARGS__)`
and `QMEMCPY(dst, src, bytes, kind)` = `hipMemcpyAsync(dst, src, bytes, kind,
compute_stream)` — used by ALL queue-path patches below so the suite's
`HIP_LAUNCH` call sites stay byte-identical.

### P2 — `d_stage_slab` + slot views (task item 2)

**P2a** — new members + method on `GPUWeightStreamStaging` (after line 3749
`int currently_loaded_layer = -1;`):
```cpp
3748:     std::vector<DeviceFrozenGGUFMatrix> res_layers;  // [layer * 7 + k] views
3749:     int currently_loaded_layer = -1;
```
Add: `std::vector<DeviceFrozenGGUFMatrix> stream_layers;` (same `[layer*7+k]`
layout), `DeviceBuffer<char> stage_slab;` (owned), helper
`bind_stream_slab(void* slab, int L, size_t layer_stride, size_t b[7],
FrozenWeightDtype dt[7])` binding each stream_layers view at
`slab + (l & 1) * layer_stride + per-tensor a256 offsets` — the SAME offsets as
the resident slab (6521–6527), which is what makes the Q1 pointer-table swap
invisible to kernels. Extend `mat_for`:
```cpp
3751:     DeviceFrozenGGUFMatrix& mat_for(int layer_idx, int k) {
3752:         if (resident_weights) return res_layers[(size_t)layer_idx * 7 + (size_t)k];
```
→ `if (!stream_layers.empty()) return stream_layers[...];` between the two
existing lines (suite never fills `stream_layers`, so its path is unchanged).

**P2b** — queue mode allocates the slab instead of per-tensor staging. Replace
line 6674 `gpu_staging.allocate(model_desc, BT);` with: streaming →
`hipMalloc(&p, 2 * layer_bytes)` (one call, Q2b rule), clear error +
exit(3) on failure (VRAM was pre-checked by the BT formula, so failure here is
a hard invariant, not a retry case), `stage_slab.set_view(p, 2*layer_bytes)`,
`bind_stream_slab(...)`, `TRAINER_RT_ASSERT` every bound view inside
`slab_base <= ptr && ptr + bytes <= slab_base + total`; resident → no weight
staging at all (drop the wasted per-tensor allocations + unused
`d_ple_gathered_fp16` BT*D*2-B buffer; queue mode never passes a PLE table —
6754 passes `nullptr, 0`). Do NOT touch `allocate()` itself (suite oracle).

### P3 — packed host layer layout (task item 3)

After the encoder load (anchor 6632):
```cpp
6632:     std::cout << "[queue] real encoder loaded (" << tensors.size() << " tensors)\n";
```
Streaming branch builds `h_packed`: try ONE
`hipHostMalloc(&h_packed, B_weights, hipHostMallocDefault)` (RLIMIT_MEMLOCK
already logged at 6493–6496; Q10 rule 5 pre-check satisfied by that log +
failure fallback), fill per layer at the same a256 offsets with CPU
`std::memcpy` from `host_layers[l].w_*.q8/q4` — host layout now mirrors the
device layout, so `h_layer_ptr(l) = h_packed + size_t(l) * layer_bytes` and one
future hipMemcpyAsync moves a whole layer. On `hipHostMalloc` failure: pageable
`aligned_alloc(4096, B_weights)` slab + a pinned bounce ring
`hipHostMalloc(2 * layer_bytes)` split into 2 ring slots; the prefetch then
CPU-memcpys layer l+1 into ring slot (l+1)&1 (slot reuse fenced by
`ev_h2d_done` host-wait before overwrite) and DMA reads the ring. Ring mode
print: `[queue] streaming host: PAGEABLE + bounce ring`. No `hipHostRegister`
anywhere (v1.5.1 lesson, 3563–3566).

### P4 — prefetch pipeline in `encode()` (task items 1+4)

Inside `encode` (anchor 6750):
```cpp
6750:         float* xin = xb.data;
6751:         float* xout = xa.data;
6752:         for (int l = 0; l < num_layers; ++l) {
```
- Before the loop: prologue copy (streaming only), **fenced**:
  `hipStreamWaitEvent(copy_stream, ev_comp_done[0], 0);`
  `hipMemcpyAsync(slot_ptr(0), h_layer_ptr(0), layer_bytes, H2D, copy_stream);`
  `hipEventRecord(ev_h2d_done[0], copy_stream);`
- At the top of each iteration, replace the sync
  `6754: gpu_staging.stream_layer_and_gather_ple_to_gpu(l, host_layers[l], nullptr, 0, D);`
  with the prefetch block (streaming only): `cur = l & 1; nxt = (l + 1) & 1;`
  if `l + 1 < num_layers`: `hipStreamWaitEvent(copy_stream, ev_comp_done[nxt], 0);`
  async-copy layer l+1 into slot nxt (or bounce-ring variant), `hipEventRecord(ev_h2d_done[nxt], copy_stream);`
  then `hipStreamWaitEvent(compute_stream, ev_h2d_done[cur], 0);` — compute
  then launches on `compute_stream` against `mat_for(l,*)` views of slot `cur`.
  Resident mode: skip everything (no events recorded/waited, zero overhead).
- After the layer's final kernel (`6789: HIP_LAUNCH(kernel_vector_add, ... xout, xout, etmp.data, T * D);`
  before `6790: std::swap(xin, xout);`): `hipEventRecord(ev_comp_done[cur], compute_stream);` (streaming only).
- Uploads: `6742/6744/6747` `hipMemcpy` → `QMEMCPY`; before the host writes
  `meta_stage`/`emb_stage` at the top of `encode`, `hipEventSynchronize(ev_upload);`
  and after the xa upload: `hipEventRecord(ev_upload, compute_stream);`
  (covers tqt/mpos in `run_batch` too — same buffers, same stream).
- Delete mid-loop host syncs 6749, 6792, 6794 (single-stream program order
  makes them redundant; they would serialize the prefetch). Keep the V14DBG
  gated ones. Keep ONE `hipStreamSynchronize(compute_stream)` at the end of
  `encode` only in streaming mode? — NO: `encode` returns a device pointer
  consumed by later kernels on the same stream; no host readback happens until
  7047. Add nothing.

### P5 — head fwd/bwd onto compute_stream + host readbacks (run_batch)

- All `HIP_LAUNCH` inside `run_batch` (6988–7183) → `QLAUNCH`.
- `7074: hipMemsetAsync(G.data, 0, G.bytes(), 0);` and
  `7143: hipMemsetAsync(dqkv.data, 0, dqkv.bytes(), 0);` → last arg
  `compute_stream` (Q10 rule 3: no null-stream mixing).
- `zero_device_buffer_in_stream` (2749) and `launch_adamw_step_fp32` (2791):
  add trailing `hipStream_t st = 0` parameter, route their internal launches
  through `HIP_LAUNCH_S(..., st, ...)`; queue call sites (7059, 7181, 7269,
  7276) pass `compute_stream`; suite call sites unchanged via default.
- `7047: hipMemcpy(h_sc.data(), s3v.data, M * 4, hipMemcpyDeviceToHost);` →
  `QMEMCPY` + `hipStreamSynchronize(compute_stream)` (host CE needs the
  values; ordered after the scorer GEMMs on the same stream — the syncs at
  7041/7053 become unnecessary and are removed).
- `7052: if (with_grad) hipMemcpy(gsc.data, h_gr.data(), M * 4, hipMemcpyHostToDevice);` → `QMEMCPY`.
- Remove now-redundant unconditional syncs: 7004, 7096, 7106, 7114, 7144,
  7160, 7177, 7183. Keep 7261/7279 (the one-sync-per-step rule, Q10 rule 6).
- Host D2H in `save_head_ckpt` (7198) / resume (7219) / export (7345): keep
  sync `hipMemcpy` — every call site already runs after the per-step
  `hipDeviceSynchronize`, so no in-flight hazard; documented in the handoff.

### P6 — deterministic teardown (task item 6)

At the teardown anchor:
```cpp
7428:     hipDeviceSynchronize();  // v1.5.2 (Q10): deterministic teardown before frees
7429:     return 0;
```
Insert before `return 0`: `hipStreamSynchronize(copy_stream);` (no-op when
collapsed), `hipEventDestroy` × 5, `hipStreamDestroy(copy_stream);`
`hipStreamDestroy(compute_stream);` — destroy streams only if
`copy_stream != compute_stream`. Slab/staging frees then happen in destructors
after the device-wide sync (v1.5.2 rule intact). Explicitly destroy BEFORE the
local `DeviceBuffer`/`GpuBuf` destructors run so no SDMA/AQL packets are
unretired while `hipFree`/`hipHostFree` execute.

### P7 — stats + knobs

- `total_streamed_bytes` (3759) keeps counting (increment per enqueued layer
  copy, not per sync copy). Extend the 25-step loss print (7287) with elapsed
  steps/s and, in streaming mode, MiB streamed/step (expect ≈ `B_weights`/step
  = 1W forward-only, see §0 deviation note).
- Env knobs: `TRAINER_FORCE_STREAMING` (existing, 6552) forces the Phase C
  path on this machine; `TRAINER_SYNC_STREAM=1` collapses streams (P1c).
  No CLI changes, no BT cap changes (F3 out of scope).

## 3. Files touched by the implementation commit

- `rocm_dp4a_and_fp16_dot2_gguf_lora_trainer_v1.5.cpp` (only file with code)
- `README.md` (What v1.5.4 changed), `HANDOFF-v1.5.4-phase-c.md` (design,
  deviations table, Q5 PCIe/compute crossover table, measured soak numbers)
- No new deps; dual compile preserved (P1b stubs).

## 4. Q5 crossover table for the handoff (7B Q4_K_M, W=4.1 GiB, 2W=8.2 GB @ 25 GB/s ≈ 328 ms PCIe floor)

| BT | PCIe-only ceiling | Compute ceiling (~42 GOP/tok @ ~24 TOPS) | Bottleneck → effective |
|---|---|---|---|
| 256 | 780 tok/s | ~570 tok/s | overlap transition ~520 tok/s |
| 1 024 | 3 120 tok/s | ~570 tok/s | compute-bound ~560 tok/s (~98% resident) |
| 4 096 | 12 485 tok/s | ~570 tok/s | compute-bound ~570 tok/s (~99%) |
| 16 384 | 49 950 tok/s | ~570 tok/s | compute-bound ~570 tok/s (~99.5%) |

Crossover BT* ≈ 190–350 tokens; every BT this trainer uses (≥4096 floor) is
deep in the compute-bound regime → streaming throughput ≈ resident throughput.
NOTE (queue-mode correction): with head-only backward the per-step PCIe traffic
is **W (one forward pass over all layers)**, not 2W — i.e. ~164 ms/step at 7B,
halving the PCIe ceilings above; compute remains the bottleneck at BT ≥ 1024.

## 5. Verification protocol (order matters)

1. **Host-stub bit-diff** (no GPU): build v1.5.3 sim and v1.5.4 sim
   (`g++ -O3 -std=c++17 -fopenmp -mavx2 -mf16c -mfma`), tiny workload via
   `verification/gen_tiny_workload.py` (bb5c27c) — loss sequences must be
   **bit-identical** (stubs make QLAUNCH a direct call; ordering unchanged).
2. GPU build (T1 command, background job).
3. **Suite twice, exit 0 both** — suite paths are byte-identical by
   construction (oracle untouched), this proves it.
4. **Resident regression**: queue run vs v1.5.3 resident run — loss sequence
   bit-exact expected (same kernels, same program order on one in-order
   stream); report actual.
5. **Forced-stream soak** ≥ 10 batches: `TRAINER_FORCE_STREAMING=1`, then
   (a) `TRAINER_SYNC_STREAM=1` and (b) async double-buffer: (a) vs (b)
   **bit-exact required**; streaming vs resident bit-exact expected
   (identical weight bytes, same dp4a math) — report, and any mismatch is a
   fence bug, not fp noise.
6. **MERGE-CHECKLIST grep audit** + new greps: zero `HIP_LAUNCH(` remaining in
   6476–7430 (all QLAUNCH), zero bare `hipMemcpy(` / `hipMemsetAsync(..., 0);`
   in the queue body (except documented ckpt/export sites), `hipHostRegister`
   count still 0.
7. Numbers for the handoff: tok/s resident vs streaming at auto BT, PCIe
   MiB/step (expect ≈ B_weights), steps/s, wall-clock of soak.

## 6. Risks (Q12 mapping)

| # | Failure mode | Mitigation in this plan |
|---|---|---|
| 1 | DMA overwrites `d_slot[nxt]` before prior compute retires | `hipStreamWaitEvent(copy_stream, ev_comp_done[nxt])` fence (P4); failure recovery `TRAINER_SYNC_STREAM=1` (P1c) |
| 2 | Host overwrites pinned `meta_stage`/`emb_stage` mid-DMA | `ev_upload` recorded after each batch's uploads, `hipEventSynchronize` before next host write (P4) |
| 3 | Micro-batch turnaround race (K>1): prologue copy vs previous batch compute reading slot 0 | prologue fenced with `ev_comp_done[0]` (§0 deviation table) |
| 4 | Diet aliasing breaks under streams | ALL arena kernels on ONE compute_stream — program order preserved by construction (HANDOFF-v1.5.3 note) |
| 5 | RLIMIT_MEMLOCK rejects B_weights pinned slab | P3 fallback: pageable slab + 2-slot pinned bounce ring |
| 6 | Legacy-stream mixing | every queue launch/copy/zeroing carries `compute_stream`; per-step `hipDeviceSynchronize` retained |
| 7 | size_t offsets | slab strides already size_t (v1.5.3 audit); no BT change → no new overflow surface |

## 7. Addendum — shipping decision after forensics (v1.5.4.2)

GPU implementation revealed an upstream ROCm 10.1.0 / HIP 7.16.0 defect:
`libamdhip64` zeroes internal objects with ALIGNED YMM stores (`vmovdqa`) on
16-BYTE-aligned heap chunks; faulting depends on heap layout (total env/argv
bytes, binary allocation sequence). It fires at whichever hip call first
allocates the affected object — `hipStreamCreateWithFlags` in early v1.5.4
builds, the SAME instruction in committed v1.5.3's `hipMemcpy` (8/8 crashes,
gdb-confirmed). Full forensics: `HANDOFF-v1.5.4-phase-c.md` §3.

Consequently the shipped default is **legacy-serial** (zero streams, zero
events, blocking packed-slab transfers — v1.5.3 execution semantics plus the
Phase C memory-layout wins), and dual-stream prefetch ships OPT-IN via
`TRAINER_ASYNC_STREAM=1`. The P1–P7 structure (mat_for boundary, stage slab,
packed pinned layout, fences) is unchanged; only how many streams are created
flipped. Additional fixes landed with the implementation: the v1.5.3 `ENC_TOK`
Q8_1 36-vs-40 B drift bug and the `--force-streaming` CLI twin of the env
knob. Verification results: HANDOFF-v1.5.4-phase-c.md §4.
