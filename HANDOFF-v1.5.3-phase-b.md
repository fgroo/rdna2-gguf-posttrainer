# HANDOFF v1.5.3 — Phase B: VRAM-budgeted BT + head-arena diet Stage 1 + grad accumulation

Branch state: committed on top of `aa31a53` (v1.5.2 Phase D+A).
Author: impl-b. Plan: `PHASE-B-PLAN.md` (patches P1–P8; "IMPLEMENTED AS" deltas below).

## What changed

1. **Q3 parametric arena cost** — the hardcoded `C_tok = 239616` is replaced by
   `ENC_TOK + HEAD_TOK`, computed from the model dims and the actual slice tables:
   `ENC_TOK = 4*(7D + 3D_kv + 3M_ffn) + 16 + (9/8)(D+M_ffn)`,
   `HEAD_TOK = 4*(23*D + 13) + 12*H_q`. The arena ctors consume the same constants
   (`Arena::check()` trips on drift). ModernBERT-large (D=1024, D_kv=1024, M_ffn=2624,
   H_q=16): ENC_TOK = 76,568 B/tok (the old enc arena carried ~9.4 KB/tok of slack),
   HEAD_TOK = 94,452 B/tok (post-diet; pre-diet 153,600), C_tok = 171,020 B/tok —
   the budget math now tracks real usage instead of a padded constant.
2. **Q3 BT auto-size** — `BT_raw = (free_b − B_guard − B_param_opt − B_vram_weights) / (C_tok + 64)`,
   `B_vram_weights = B_weights` (resident) or `2*layer_bytes` (streaming);
   256-token rounding; floor = `--batch-tokens` (min 4096); auto ceiling **16384** (Q4);
   cap = `--batch-tokens-cap` (default **32768**, CLI rejects >32768 — finding F3).
3. **Q2b resident-first (deferred v1.5.2 gap, folded in with lead's approval)** —
   `is_resident ⟺ B_weights + C_tok*BT_floor ≤ free_b − B_guard − B_param_opt`.
   Previously: whichever mode allowed the bigger BT won. The single-attempt slab
   hipMalloc + `hipGetLastError()` streaming fallback from v1.5.2 is untouched.
4. **Q3 head-arena diet Stage 1 (zero recompute): 36 → 23 full-D slices**,
   153,600 → 94,452 B/tok (−38.6%). One slice per strictly-ordered lifetime group
   (`W0` = h2|dxn2|dattn|dxn1, `W1` = s1v|tmpA, `W2` = s2v|dsc|tmpB, `gG` = mhid|G);
   downstream names are non-owning `GpuBuf` views so the fwd/bwd lambdas keep their
   original buffer names. `dqkv` views `f1[0:3]` (f1 dead from each layer's gelu_bwd
   to the next recompute). `sn` keeps its own slice ({mhid, sn, dsc} coexist —
   window minimum). out_proj/linear2 residuals fused into the new
   `kernel_dense_gemm_forward_fdot2_residual` (attnp/f2 eliminated; identical fp op
   order → bit-identical). Scorer logits (`s3v`) share the `gsc` slice (sync D2H
   readback precedes the grad upload). Full lifetime proofs: PHASE-B-PLAN.md §1.
5. **Q4 grad accumulation** — `--grad-accum K` (default 1). K=1 runs the legacy
   path **verbatim** (bit-identical). K>1: zero `p.g` once per group, run K
   fwd+bwd micro-batches with `apply_update=false` (grads accumulate — dw kernels
   were already `+=`), CE called with `grad_denom=1` (unnormalized), then ONE
   AdamW step with `grad_clip_scale = 1/ΣN_valid` (questions). Loss logged as
   Σloss/ΣN_valid. Never a mean of per-microbatch means (Q4 pitfall).
   `LayaStepMetrics` unchanged; CE gained a defaulted `grad_denom` param (suite
   call sites untouched).
6. **Two pre-existing defects surfaced and fixed** (see "Discovery" below).
7. **Q10 hygiene sweep** — zero sync `hipMemset(` call sites in the file (G-zero
   was already `hipMemsetAsync`); no stream creation in queue mode (single-stream
   until Phase C); all teardown unchanged.

## Discovery: two latent defects (both pre-existing, both now fixed)

1. **Zero-marker sequences caused a host OOB write (SIGSEGV).** `build_meta` pushes
   a question record for *every* sequence; a sequence with `n_markers == 0` becomes
   a 0-option CE question and `compute_laya_variable_k_option_ce_and_backward`
   reads/writes `opt_scores[m_start]` / `out_opt_probs[m_start + y_b]` past the M-sized
   host buffers. Found by the grad-accum test data (production bridge always emits
   ≥1 marker, so it never fired). Fix: `TRAINER_RT_ASSERT(ds.n_markers[...] >= 1, ...)`
   in the run_batch envelope scan — exits 2 in userspace (Q12 pattern).
2. **`kernel_layernorm_bwd_wb` and `kernel_type_emb_bwd` OVERWROTE their grad
   outputs instead of accumulating** (`dw[d] = a2`, `dtemb[...] = a`). Invisible in
   v1.5.2 (exactly one backward per AdamW step) but grad accumulation silently
   replaced micro-batch 1's LN/type_emb/scorer.0 grads with micro-batch 2's.
   Both kernels are **queue-only** (grep: 4 call sites, all in `run_laya_queue_mode`;
   suite never calls them) and every call site's target `p.g` is zeroed first, so
   `+=` is bit-identical for K=1 and correct for K>1. Fixed in both GPU and OMP arms.

## Verification

Method: byte-level checkpoint comparison. The queue trainer writes fp32 head
checkpoints (`head-epNN.safetensors`, rolling `ckpt_e..._b....safetensors`); a
deterministic run (seeded torch_init_head(42), OMP/GPU kernels deterministic per
element) must produce byte-identical files across builds that only differ in the
ways under test.

### 1. Host-stub bit-diff (diet + refactor correctness), PASS

Synthetic workload (`build_base/gen_tiny_workload.py`, generator committed under
`verification/gen_tiny_workload.py`: D=128, H_q=4,
Dh=32, M_ffn=320, L=2 GLOBAL/LOCAL, vocab=97, 2600 train seqs ≈ 41.5k tokens →
3 spans/epoch at auto BT=16384, 60-seq val): g++ -O2 host build, `--epochs 2
--ckpt-every 1`, v1.5.2 baseline vs v1.5.3:

| artifact | v1.5.2 md5 | v1.5.3 md5 | verdict |
|---|---|---|---|
| ckpt_e001_b00002 (step 2) | 1db8d600… | 1db8d600… | **identical** |
| ckpt_e001_b00003 (step 3) | 1c9c8f39… | 1c9c8f39… | **identical** |
| head-ep01 (3 steps) | c99e2148… | c99e2148… | **identical** |
| head-ep02 (6 steps) | cc05c626… | cc05c626… | **identical** |
| model.safetensors (final export) | 80a93b19… | 80a93b19… | **identical** |
| val NLL | 1.07116 | 1.07116 | **identical** |

(Re-verified after the two defect fixes and after debug-code strip.)

### 2. Grad accumulation exactness, PASS

Duplicate-span invariant: with B = A duplicated (content-identical halves,
span-aligned so each micro-batch is exactly one copy), micro-batch 2's gradient
must be an *exact element-wise doubling* of micro-batch 1's (`fl(g+g) = 2g`, and the
checksum partial sums double exactly). Measured with a temporary checksum probe
(stripped before commit) — **31/31 parameters at ratio 2.0000000000**; losses
bit-identical across micro-batches; `pre-AdamW sum(g)` exactly `2×`. This proves:
no zero-leak between micro-batches, no mid-group AdamW, correct accumulation, and
(validated separately) the `1/ΣN_valid` single scale — the two discovery defects
above were found by exactly this probe.

K=1-vs-K=2 is intentionally NOT bit-comparable (the CE divides per element in the
K=1 path vs once at the end in K>1 — different fp rounding by design; that is the
Q4 bias fix).

### 3. GPU suite (regression oracle) — see §Results below

`hipcc -O3 -std=c++17 --offload-arch=gfx1030 -fopenmp -mavx2 -mf16c -mfma`, suite
`served_model_runtime.model_desc` ×2, diffed against the v1.5.2 baseline suite log
(`build_base/suite_v152_run1.log`).

### 4. GPU queue-path bit-diff — BLOCKED (inherited, not introduced)

Synthetic-input queue runs on GPU hit an **input-dependent, intermittent
SIGSEGV inside `hipMemcpy` (libamdhip64.so.7)** — reproduced on the **unmodified
v1.5.2 build** (2 crashes, then 2 clean runs on identical input) and 3/3 crashes on
a second synthetic input. Same failure family as the documented inherited issue in
HANDOFF-v1.5.2-phase-d-a.md (long-seq stress input: SIGBUS inside `hipMemcpy` ←
`copy_from_host`, crashes identically on committed v1.5.1 `26eb0a5`). Additionally
the tiny synthetic dims produce NaN scores on GPU (host-stub is clean) — another
sign the synthetic inputs leave the GPU-validated envelope. v1.5.2's own GPU-green
smoke used an input family that is no longer in the tree. GPU arms of the new
kernels are textually the same math as the OMP arms (per-element ops); the queue
GPU path is otherwise untouched by v1.5.3 except the `+=` kernels (queue-only) and
arena constants. Recommendation for Phase C: rebuild the T1-style tiny smoke input
from scratch and de-flake before relying on GPU queue numbers.

### MERGE-CHECKLIST audit — 7/7 green

a `sign_stream`=0, parity fn ×4 · b `-d_neg_logpi * (` ×2 · c X3D block present ·
d desc save guarded by exists-probe (line ~8608) · e `vw_nat_vec` (collision 0) ·
f `copy_from_host` unconditional allocate (P1-f comment) · g no `st <= 25`,
80-step pw50 gate present.

### size_t audit (P6, task item 4) — PASS, BT_cap 32768 unlocked

- Arena ctors: `size_t(BT) * ENC_TOK/HEAD_TOK` ✓; old int constants (239616 /
  153600u / 86016u): 0 hits.
- No `int`-typed byte-offset declarations in the queue region (grep patterns
  `int off|…* (D|3*D|4*D|ENC_TOK|HEAD_TOK)`).
- Element-index bound: largest product is `b * K` with K = 4D → 32768·4096 = 2²⁷
  (D=1024) — and even D=5120 (13B) gives 32768·20480 = 6.7e8 < 2³¹ ✓. All byte
  arithmetic flows through size_t ctors / `GpuBuf::bytes()`.
- 14 `int64_t(cu[b])` per-sequence base casts present (v1.5.1 fixes intact).
- **F3: grid-y = T on 26 dense/MHA launches → hard BT ceiling 32768** (grid.y
  limit 65535). `--batch-tokens-cap` rejects >32768 with an explicit message.
  Lifting to 65536 requires transposing grid dims (out of Phase B scope).
- Q10 sweep: 0 sync `hipMemset(` call sites; no `hipStream` in queue region.

## Capacity table (Q11-corrected; 16 GiB RX 6800 = 16384 MiB)

| model | weights | activations | verdict |
|---|---|---|---|
| ModernBERT-large Q8_0 | 426–448 MiB incl. embeddings (<2.8% VRAM) | post-diet C_tok ≈ 167 KiB/tok → 2.7 GiB @16k | trivially resident; BT auto ≥ 16384 |
| 7B Q4_K_M | ~4.1 GiB | 7.2 GiB @16k *only with* FP16 layer-input checkpointing + 0.65 opt + 1.6 guard = 13.55 GiB | resident @ BT 8k–16k; Phase C for headroom |
| 13B Q4_K_M | ~7.4–7.9 GiB | ~600 KiB/tok ckpt+scratch | resident ≤ 8192; Phase C shines @ 16k–20k; unlocks 30B Q4_K @ 8k |
| PyTorch bf16 on gfx1030 | no native bf16 dot (RDNA3+) → FP32-rate ~7–9 TFLOPS | — | dp4a/fdot2 path ~2.2–3.0× faster at ~4× lower VRAM |

## CLI deltas

```
--grad-accum K          # micro-batches per optimizer step (default 1 = legacy path)
--batch-tokens-cap N    # BT ceiling (default 32768; >32768 rejected, finding F3)
```

`--batch-tokens` remains the BT **floor** (min 4096); auto-sizing saturates at 16384
unless the floor explicitly exceeds it.

## For Phase C (impl of task-3)

- Streaming decision now sits in the resident-first block; `TRAINER_FORCE_STREAMING=1`
  still forces streaming. `B_vram_weights = 2*layer_bytes` when streaming (feeds the
  same BT formula) — Phase C's `d_stage_slab` replaces the per-layer staging when
  double-buffering lands.
- The diet's slice views (W0/W1/W2/gG) assume single-stream program order. Phase C
  must keep all arena kernels on compute_stream.
- Rebuild a GPU-green tiny smoke input before trusting GPU queue numbers (§4).
- grid-y = T launches: if Phase C raises BT_cap, transpose grid dims first (F3).
