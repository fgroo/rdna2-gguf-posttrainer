# ROCm DP4A + FP16 dot2 GGUF LoRA Trainer

Single-file HIP trainer for gfx1030 (RX 6800) + AMD X3D host. Validates itself:
running the binary with no mode flags executes the full PARTs 1–9 gate suite
and exits 0 only if every gate passes.

## Current version: **v1.5.4** (Phase C)

| file | what it is |
|---|---|
| `rocm_dp4a_and_fp16_dot2_gguf_lora_trainer_v1.5.cpp` | **current source** (v1.5.3 + Phase C: double-buffered streaming fallback — zero-stream legacy-serial default, dual-stream prefetch opt-in; dual-compiles hipcc/g++) |
| `HANDOFF-v1.5.4-phase-c.md` | v1.5.4 change list, ROCm 10.1.0 stream-creation forensics, Q5 crossover table, upstream-report draft |
| `PHASE-C-PLAN.md` | Phase C design plan (patch specs + verification matrix) |
| `verification/gen_green_workload.py` | GPU-green tiny workload generator (modernbert_tiny, impl-da recipe) + `--soak` 300-seq train set |
| `HANDOFF-v1.5.3-phase-b.md` | v1.5.3 change list, slice-lifetime diet table, size_t audit, verification numbers |
| `PHASE-B-PLAN.md` | Phase B design plan (patch specs + lifetime proofs) |
| `HANDOFF-v1.5.2-phase-d-a.md` | v1.5.2 change list, verification numbers, known issues |
| `HANDOFF-v1.5-queue-mode-bugs.md` | v1.5 queue-mode bug history (fixed by 362c704) |
| `HANDOFF-v1.5.1-architecture-consult.md` | the redesign Q&A this implements (phases D→A→B→C) |
| `HANDOFF-v1.5.1-long-sequence.md` | v1.5.1 queue enforcement |
| `rocm_dp4a_trainer_v1.4_gpu` | v1.4-era binary (superseded) |
| `rocm_dp4a_and_fp16_dot2_gguf_lora_trainer_v0.8..v1.3.cpp` | frozen prior versions, keep for reference/bisect |
| `PART9-SPEC-lowrank-predictor.md` | PART 9 design spec (+ errata matching the shipped implementation) |
| `served_model_runtime.model_desc` | model description input used by all modes |
| `archive/` | one-off spikes and debug snapshots (`v13_bisect.cpp`, `wmma_rdna2_spike.cpp`) |
| `merge-to-1.3/`, `merge_v13.py`, `MERGE-*.md` | how v1.3 was assembled (history) |
| `pytorch_safetensors_to_64b_aligned_mmap_rlora_converter.py` | .rlora converter tool |
| `GPU_FAULT_REPORT.md` | resolved GPU page-fault root cause + verification (keep) |

Author delivery note: v1.4 arrived as `rocm_gguf_lora_trainer_v1.4_laya_queue.cpp`;
it was promoted into the uniform `rocm_dp4a_and_fp16_dot2_gguf_lora_trainer_*`
series when PART 9 was integrated (2025-10-15).

## Build

```bash
hipcc -O3 -std=c++17 --offload-arch=gfx1030 -fopenmp -mavx2 -mf16c -mfma \
    -o rocm_dp4a_trainer_v1.5_gpu rocm_dp4a_and_fp16_dot2_gguf_lora_trainer_v1.5.cpp -lpthread

# CPU/OpenMP dual-compile (restored in v1.5.2)
g++ -O3 -std=c++17 -fopenmp -mavx2 -mf16c -mfma \
    -o rocm_dp4a_trainer_v1.5_omp rocm_dp4a_and_fp16_dot2_gguf_lora_trainer_v1.5.cpp -lpthread
```

`-mavx2 -mf16c -mfma` are required: they activate the X3D AVX2+F16C host path
(`RGGUF_HAS_X86_AVX2_SIMD`), including PART 9's `dot4_f16_f32`. Without them
the trainer silently falls back to scalar fdot2 dots.

## Run

```bash
# full self-check gate suite (PARTs 1-9), exit 0 == all gates pass
./rocm_dp4a_trainer_v1.5_gpu served_model_runtime.model_desc

# PART 9 standalone: train low-rank predictor head from captured traces
./rocm_dp4a_trainer_v1.5_gpu --predictor-train \
    --warmstart warmstart-predictor-lowrank-f16.npz \
    --router-trace router-trace.bin --moe-trace moe-trace.bin \
    --rank9 64 --epochs9 6 --out9 best-predictor-lowrank-f16.npz

# warm-start-only re-export (omit both trace flags)
./rocm_dp4a_trainer_v1.5_gpu --predictor-train --warmstart <npz> --out9 <npz>

# laya queue training mode (weights auto-resident in a VRAM slab when they fit;
# TRAINER_FORCE_STREAMING=1 exercises the streaming fallback)
./rocm_dp4a_trainer_v1.5_gpu --weights <safetensors> --rtok <v2> \
    [--val-rtok <v2>] --out <dir> [--epochs N] [--lr F] [--batch-tokens T]
```

## What v1.5.4 changed vs v1.5.3 (Phase C)

- **Double-buffered streaming fallback (Q5), shipped zero-stream serial:** one
  `d_stage_slab = 2 * layer_bytes` VRAM slab with `d_slot[l & 1]` views swapped
  in via a single `mat_for()` branch (Q1 clean boundary — zero kernel call-site
  changes); host weights packed into one contiguous pinned slab mirroring the
  resident `a256` offsets, so streaming moves ONE contiguous transfer per layer
  instead of v1.5.3's seven per-tensor copies. RLIMIT_MEMLOCK pre-check with
  pageable-slab + 2-slot pinned bounce-ring fallback. No `hipHostRegister`.
- **Dual-stream prefetch (2 × `hipStreamNonBlocking` + 5 timing-disabled
  events, fenced prologue/loop per the Q5 skeleton) is OPT-IN via
  `TRAINER_ASYNC_STREAM=1`** — any `hipStreamCreateWithFlags` in this binary is
  a ~50%-fatal startup lottery under ROCm 10.1.0 / HIP 7.16.0 (upstream defect:
  ROCr zeroes an internal object with ALIGNED YMM `vmovdqa` stores on a
  16-BYTE-aligned heap chunk; forensic details + upstream-report draft in
  `HANDOFF-v1.5.4-phase-c.md`). The default path allocates nothing new and is
  8/8 stable. Re-enable async after an AMD fix — kernel call sites will not
  change (that is the Q1 boundary).
- **Streaming throughput measured = resident throughput** (22.2 → 21.5 steps/s
  both modes, 15-batch soak): the packed-slab serial path already hides PCIe
  behind compute at every BT this trainer uses (Q5 crossover BT* ≈ 350).
- **`TRAINER_FORCE_STREAMING=1` / `--force-streaming`** force the streaming
  path for testing (ModernBERT-large fits resident; this is the only way to
  exercise it). `TRAINER_SYNC_STREAM=1` is a documented no-op (legacy serial
  IS the default).
- **Bug fix (pre-existing v1.5.3):** `ENC_TOK` assumed Q8_1 = 36 B/block; the
  real `block_q8_1` is 40 B (`fp32 d + fp32 s + 8×i32`). Drift
  0.125×(D+M_ffn) B/token — ModernBERT-large-era inputs survived only via the
  1 MiB arena-ctor slack; D=256/M=512 inputs overflowed `enc_arena` by
  512 KiB (`Arena::check` exit 3). Now uses `sizeof(block_q8_1)`.
- **Throughput line:** the periodic loss print now includes steps/s and
  cumulative streamed MiB (fires every 10 steps; was 25).
- **CLI:** new `--force-streaming` (argv twin of the env knob).

## What v1.5.3 changed vs v1.5.2 (Phase B)

- **Parametric arena budget (Q3):** per-token costs `ENC_TOK`/`HEAD_TOK` computed
  from model dims + slice tables (was hardcoded 239,616 B/tok); arena allocations
  consume the same constants. ModernBERT-large: 76,568 + 94,452 = 171,020 B/tok.
- **BT auto-size (Q3/Q4):** `BT = min(cap, max(floor, round256(raw)))`, auto
  ceiling 16384, `--batch-tokens-cap` default 32768 (>32768 rejected: grid-y
  launch limit). Resident-first decision (deferred v1.5.2 gap): stream only when
  weights + a floor-sized arena cannot fit VRAM.
- **Head-arena diet Stage 1 (Q3, zero recompute):** 36 → 23 full-D slices
  (153.6 → 94.5 KB/tok). Strictly-ordered lifetime groups W0/W1/W2/gG as non-owning
  views; `dqkv` views `f1[0:3]`; out_proj/linear2 residuals fused into
  `kernel_dense_gemm_forward_fdot2_residual` (attnp/f2 gone); scorer logits share
  `gsc`. Bit-identical training verified against v1.5.2 (checkpoint md5s).
- **Grad accumulation (Q4):** `--grad-accum K` accumulates unnormalized loss/grads
  across K micro-batches and scales once by 1/ΣN_valid at the AdamW step. K=1 is
  the untouched legacy path. Required fixing two latent overwrite-style grad
  kernels (`kernel_layernorm_bwd_wb`, `kernel_type_emb_bwd` → `+=`, queue-only)
  and adding a fail-fast assert for zero-marker sequences (pre-existing host OOB).
- **Verification:** host-stub synthetic bit-diff (6 checkpoints + export byte-identical
  vs v1.5.2), 31/31 params exact-2× accumulation probe, suite PARTs 1–9 exit 0 ×2
  (suite logs identical to v1.5.2 except PART 9 wall-clock latency lines),
  MERGE-CHECKLIST 7/7, size_t audit green (BT_cap 32768 unlocked). Details:
  HANDOFF-v1.5.3-phase-b.md.

## What v1.4 changed vs v1.3

1. **PART 9 integrated** (Section 9.5): low-rank routing-predictor head
   `h[2560] -> U -> z[64] -> V -> [512] + exact M[1536,512] multihot skip`,
   pw50 BCE-with-logits, exact sparse dM, decoupled AdamW, FP16 weight mirrors,
   trace loaders (`router-trace.bin` / `moe-trace.bin`), uncompressed
   ZIP+CRC32 `.npz` export, acceptance gates (conf hits/waste >= 2.0x,
   latency p50 < 0.5 ms).
2. **Laya-queue trainer fixes** (`run_laya_queue_mode`):
   - MHA probs cache (`Pcache`) now uses per-(layer, sequence) slots —
     previously offset 0 was shared, so backward read clobbered probs.
   - norm2 input is saved before the in-place residual add; backward reads
     the saved buffer instead of the clobbered layer output.
   - Gradient double-add fixed: attention branch consumes
     `dL/dout1 = G + LN2dx(G)` (was plain `G`), and `G` is replaced (not
     re-added) by `dL/dout1`.
   - `rl_agent_config.json` export: splice at the key (`pos`), not at `{`;
     canonical key `choice:6+`.
3. **npz writer fixed**: real IEEE 802.3 CRC-32 per member — Python
   `np.load` used to throw `BadZipFile` on trainer-written `.npz` files.
4. **0-D `.npy` scalars** (e.g. `lr_act.npy`) read back as 1 element, not 0.
5. **AVX2 toggle fixed**: `RGGUF_HAS_X86_AVX2_SIMD` was defined `1` then
   redefined `0` (silently disabling the F16C path); now `#ifndef`-guarded.
6. **OMP spin contention fixed**: `KMP_BLOCKTIME=0` is set before the OpenMP
   runtime initializes; spinning workers otherwise inflate the microsecond-
   scale PART 9 validation p50 ~100x and flake the gate.

## Gate status (2025-10-15, v1.4, gfx1030)

- Full suite PASS, 3 consecutive runs, default env.
- PART 9 gate: loss 2.15 -> 0.0029, hits@10 10/10, recall@10 1.0,
  conf hits/waste 48/0, latency p50 ~6.6–7.2 us (gate: < 500 us).
- Gate-run artifacts (`part9_gate_*`, `crystal_routing_dataset.npz`,
  `*.rlora` checkpoints, `trained_crystal_head.*`, `bridge_batch_ids.rtok`,
  `best-predictor-lowrank-f16.npz`) are regenerated by every suite run and
  are git-ignored — do not commit them.

## Related

- hwprune side (predictor consumer, MoE bank cache, split-miss): see
  `infrastructure/hwprune-spec/strata-migration-kit/author-handoff/` and
  `infrastructure/hwprune-spec/trainer-handoff/` in the hackathon-agent tree.
