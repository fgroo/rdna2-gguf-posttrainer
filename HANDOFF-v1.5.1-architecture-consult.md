# ARCHITECTURE CONSULT — rocm_dp4a_and_fp16_dot2_gguf_lora_trainer: redesign for ROCm 10 stability + bigger batches + bigger models

> 2026-11-18. Prepared by the implementing agent; will be answered by an
> external AI; the implementing agent then implements the answers.
> Companion documents (already applied & committed on `master`):
> - `HANDOFF-v1.5-queue-mode-bugs.md`  -> fixed, commit `362c704`
> - `HANDOFF-v1.5.1-long-sequence.md`  -> enforcement applied, commit `ca4bf91`
> - `26eb0a5`                          -> suite stabilized (managed restore)
> This file asks for an ARCHITECTURE DECISION, not a bug fix.

## 1. What this project is

A single-file C++/HIP GGUF quantized-weight trainer for AMD gfx1030
(RX 6800, 16 GB VRAM), dual-compiling as HIP (GPU) and a host-only path.
It trains: LoRA + classifier heads + GRPO/MOPD/distillation objectives on a
frozen ModernBERT-large encoder (28 layers, D=1024, M_ffn=2624, 16/16 heads,
421 M params, weights quantized Q8_0/Q4_0/Q4_K/IQ3_XXS/IQ1_S), plus a Laya
option-marker decision head (the SFT/queue mode), validated by a 9-part
self-check gate suite that must keep passing (exit 0).

Current release: v1.5.1 (`master`, commit `26eb0a5`). The suite PARTs 1-9
passes; queue enforcement works; the machine previously suffered repeated
driver wedges (amdgpu page faults / aperture violations requiring reboot)
which motivated this redesign.

## 2. Machine & performance facts (for your math)

| item | value |
|---|---|
| GPU | RX 6800 (gfx1030, RDNA2), 16 GB GDDR6, ~512 GB/s VRAM bandwidth |
| Host link | PCIe 4.0 x16 (~32 GB/s theoretical, ~26 GB/s realistic) |
| Host | AMD X3D 16 cores, 62 GB RAM (frozen weights live here) |
| ROCm | 10.1.0 (upgraded from 7.2.4 same day; 10.1 behaves differently) |
| Suites certify | sequence length S = 2048 max |
| Production data | <=512-token sequences, batch default BT=4096 |

**Measured-stable vs measured-broken memory patterns on ROCm 10.1 (this
machine, this week, several crashes each):**

| pattern | verdict |
|---|---|
| one big VRAM slab (`hipMalloc`) + bump arenas, persistent | STABLE (all clean runs) |
| pinned host slab (`hipHostMalloc`) + all H2D via `hipMemcpy` | STABLE (150-batch run clean) |
| `hipMallocManaged` + host writes, no churn | OK when fresh; broke after heavy churn + wedge |
| `hipHostRegister` on heap-vector pages | BROKEN (overlapping page regs corrupt DMA) |
| per-layer `hipFree`+`hipMalloc` churn + `hipMemset` after malloc | BROKEN (zeroed/erased kernel results — PART gates read all-zero buffers once) |
| BT-buffer overflow (T > batch_tokens) | BROKEN (wedged amdgpu, needed reboot) |
| plain `hipMalloc` buffers host-written by suite code | BROKE THE SUITE (suite treats DeviceBuffer as host-accessible unified memory — hidden contract) |

## 3. Current queue-mode architecture (what we would change)

Per training batch (queue/SFT mode):
1. For each encoder layer l (0..27): H2D-copy that layer's frozen quantized
   weights from a HOST-resident pinned shadow into per-matrix device
   allocations (7 `hipMemcpy` calls), then launch the layer's kernels
   (Q8_1 quantize, dp4a GEMMs, rope, windowed flash attention, geglu MLP).
   I.e. **the frozen model lives in host RAM and streams over PCIe every
   batch, layer by layer, synchronously.**
2. Activations live in two pre-allocated bump arenas sized by
   `--batch-tokens` (BT): `enc_arena = BT*86016 B`, `head_arena =
   BT*153600 B` (~240 KB/token total at production dims) — allocated ONCE
   at startup, never resized.
3. Trainable head (2-layer attention + scorer, ~1-2 M params) + LoRA
   adapters + AdamW m/v live in `hipMallocManaged` buffers today.
4. BT default 4096 (hardcoded default; user-overridable; sequences >
   3840 tokens rejected; sequences > BT rejected).

Observed consequences:
- PCIe streaming stalls per layer per batch (no prefetch overlap).
- The per-layer free/malloc churn inside the staging allocation is the
  pattern that correlates with the driver wedges under ROCm 10.1.
- BT is conservative relative to free VRAM (arenas at BT=4096 use ~1 GB
  of 16 GB).

## 4. Goals (what "better" means)

G1. **Stability**: no more driver wedges / reboots under normal training.
G2. **Bigger batch sizes**: use the mostly-idle 16 GB VRAM for much larger
    token batches than BT=4096.
G3. **Bigger models than the Python bf16 stack allows on this card**:
    e.g. train LoRA/heads on 7B-13B models quantized to Q4/Q8 that PyTorch
    bf16 could not even hold, leveraging 62 GB host RAM + quantization.
G4. Throughput (tokens/s) on the current ModernBERT-large workload should
    not regress; ideally improves.

## 5. Strawman plan (critique, improve, or replace this)

- **Phase A — resident-first scheduler**: at startup, sum frozen weight
  bytes; if model fits a VRAM budget (free VRAM minus activations, params,
  optimizer states, 20% headroom), load ALL layer weights into one
  persistent VRAM slab once — zero per-batch streaming. Else fall back to
  streaming.
- **Phase B — VRAM-budgeted BT**: derive BT at startup from free VRAM and
  the measured per-token arena cost (~240 KB/token at production dims),
  instead of hardcoded 4096. Optionally a head-buffer diet (the head phase
  allocates ~36 `BT*D`-scale buffers; fusing/recomputing some could reduce
  per-token cost).
- **Phase C — prefetch streaming for bigger-than-VRAM models**: keep the
  host-resident weights but double-buffer: a dedicated copy stream
  (hipMemcpyAsync from pinned slabs) loads layer N+1 while layer N
  computes; events fence the dependency. Two staging slabs ping-pong.
- **Phase D — hygiene enforcement**: no managed memory in the training
  path, no hipHostRegister, persistent allocations only (zero churn),
  pinned sources for all H2D, async (stream-ordered) zeroing only,
  upfront shape validation (already committed).

## 6. Questions for you (answer ALL, numbered)

**Q1 — Phase priority.** Given G1-G4 and a one-engineer budget: which order
maximizes value? Our guess: A -> B -> C. Is there an argument to go
straight to C (prefetch streaming), e.g. if resident-first is pointless
because the target models (7B+) never fit VRAM anyway?

**Q2 — Resident-first scheduler.** Exact design: (a) VRAM budget formula —
what should be reserved beyond weights+arenas (display usage on this
desktop shares the card: Xwayland holds it; typically ~300-600 MB)? (b)
should resident weights be loaded per-tensor with fallback to streaming if
a single `hipMalloc` fails, or pre-flight-checked? (c) is one monolithic
slab + offsets safer than N allocations (given this week's finding that a
single big allocation + arenas is the only pattern that never corrupted)?

**Q3 — BT auto-sizing.** Propose the exact formula: BT = f(free VRAM,
per-token arena bytes, resident weights, params+optimizer, headroom) with
the per-token arena cost as a function of (D, M_ffn, H_q, H_kv). Also: is
240 KB/token right, and which head buffers can be fused or recomputed to
shrink it (list them — ~36 `BT*D`-scale slices exist in head_arena)?
Target: largest safe BT on 16 GB for the current model.

**Q4 — Gradient accumulation vs bigger BT.** The training loss averages
per batch; accumulation over K micro-batches is the cheap alternative to
BT=16k. Which actually benefits GRPO-style objectives and throughput on
one GPU here, and by how much? Does anything in this trainer (full-sequence
attention, MHA over the packed batch, AdamW step cadence) make big-BT
strictly better than accumulation?

**Q5 — Prefetch streaming design (Phase C).** Concrete scheme: pinned slab
count/sizes, copy-stream + event graph, how to fence weight-buffer reuse
against in-flight kernels on the null stream, whether
`hipMemcpyAsync` H2D from pinned host into VRAM overlaps compute on
gfx1030 (or whether the copy engine contends with shader queues), and the
bandwidth math: for a 7B Q4_K_M model (~4 GB streamed per batch) at BT
tokens, what tokens/s ceiling does PCIe 4.0 x16 impose vs VRAM-resident?

**Q6 — Weight format for residency.** Frozen weights are stored Q8_0
today (suite also covers Q4_K/IQ3). For resident mode: keep Q8_0 (1 byte/w
+ fp16 scale, fastest dequant-free dp4a) vs Q4_K (0.5 byte/w, 2x capacity,
more ALU per dot)? Which wins for G2/G3 on gfx1030, and does dequant
on-the-fly into fp16 (fdot2) change the answer?

**Q7 — Optimizer/param placement.** LoRA + head + AdamW m/v are in
`hipMallocManaged` today. After a purge: plain VRAM + hipMemcpy for the
rare host reads (checkpoint save), or pinned host? Include the memory
math: LoRA r=16 on q/v/down of 28 layers (D=1024, M=2624) + 1-2 M-param
head + AdamW — total fp32 bytes.

**Q8 — Managed-memory purge in the SUITE.** The suite (PARTs 1-9) relies
on managed buffers being host-writable (it quantizes on host into
DeviceBuffer.data and kernels read it). Options: (a) keep managed in the
suite only, (b) convert suite buffers to pinned host memory
(`hipHostMalloc` — host-writable AND GPU-readable via zero-copy; is
zero-copy GPU read of pinned memory reliable/fast enough for the gates on
gfx1030?), (c) convert to VRAM + hipMemcpy (touches many sites). Which is
safest given the suite is our regression oracle?

**Q9 — ROCm version.** Should we A/B test ROCm 9.x LTS (or 6.4.x) vs 10.1
on this machine before/while doing the redesign, or is the redesign
(pattern hygiene: persistent pools, no managed, no register, no churn)
expected to be version-robust? Any known gfx1030-specific regressions in
ROCm 10.x affecting hipMalloc/hipMemcpy/queue semantics we should design
around?

**Q10 — Stability rules audit.** Our enforced do/don't list: persistent
pools; no managed in training path; no hipHostRegister; pinned sources for
all H2D; async/stream-ordered zeroing only (sync hipMemset after malloc
erased kernel results once); upfront shape validation; never exceed BT.
What is MISSING from this list — known ROCm pitfalls (esp. 10.x, gfx1030)
for long-running single-process training: e.g. hipMemcpyAsync paging
behavior, queue depth limits, event/sync semantics, malloc lifetime vs
in-flight kernels (hipFree deferred semantics), pin-memory limits
(ulimit -l), display-GPU contention (Xwayland on same card)?

**Q11 — Sanity-check our math.** (a) Frozen ModernBERT-large Q8_0 ~421 MB
— resident on 16 GB trivially? (b) 7B Q4_K_M ~4 GB + activations 4 GB
(BT=16k) + LoRA/AdamW 0.6 GB + headroom — fits 16 GB? (c) 13B Q4_K_M
~7-8 GB — fits? (d) tokens/s estimate for current workload (28L, D=1024,
BT=4096, dp4a/fdot2 kernels) vs PyTorch bf16 on the same card, roughly?
Correct anything wrong.

**Q12 — Risk.** Rank the failure modes of the redesign itself (e.g. pool
fragmentation, event misuse, PCIe-saturating prefetch starving compute,
zero-copy read slowdowns) and how to make each recoverable. Given this
week's history, what invariant should we ASSERT at runtime to fail fast
instead of wedging the driver?

## 7. Constraints on any proposed design

1. Single file, dual compile (hipcc GPU path / host-stub path) — no new
   dependencies beyond HIP + OpenMP + pthread.
2. Suite PARTs 1-9 must stay green (exit 0); MERGE-CHECKLIST standing
   regressions (GRPO sign sites, IQ3 quantizer, X3D/AVX2 block,
   unconditional copy_from_host allocate, 80-step pw50) must not regress.
3. The applied v1.5.1 fixes must not regress: Wqkv V-row extraction
   (D + D_kv + r), d_tqt/d_mpos H2D uploads, per-seq MHA stat offsets,
   linear2 gradients, layer-0 recompute, sc[3840] guard, oversize
   enforcement (exit 2 with message), hipHostMalloc staging (no
   hipHostRegister), int kernel flag.
4. Production data is <=512-token sequences; BT default must stay sane.
5. Patch style: spliceable line-anchored diffs for code; explicit
   directives for design.

## 8. Answer format

Answer Q1-Q12 numbered. For any code-level answer: give splice patches
anchored on the line numbers in §8 of this repo's current file (we will
paste exact regions on request — line numbers shift between builds, so
also quote 1-2 lines of surrounding context per patch). For design
answers: give the directive plus the reasoning in <=5 bullet points.
We implement, rebuild, and run the full verification battery (suite,
oversize rejection, 10x long-sequence soak, in-envelope controls) and
report back numbers.
