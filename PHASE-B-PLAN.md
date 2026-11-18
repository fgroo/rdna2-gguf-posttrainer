# PHASE-B-PLAN.md — v1.5.3: VRAM-budgeted BT + head-arena diet Stage 1 + grad accumulation

> **STATUS: IMPLEMENTED (v1.5.3).** Deltas vs this draft, recorded per the plan's §0
> re-anchor step:
> 1. P1/P2 applied on T1's committed block (`aa31a53`); the resident-first decision
>    (T1 gap #1, missing from the T1 commit) was folded into P2 with lead's approval.
> 2. P3's alias set came out slightly richer than drafted: `dqkv` views `f1[0:3]`,
>    `mhid` shares `gG` with `G`, `s1v`→W1, `s2v`/`dsc`→W2 — all with the §1 proofs.
> 3. P6 audit unlocked BT_cap 32768 (finding F3: grid-y = T caps 65536, CLI rejects).
> 4. Two pre-existing defects found by the verification probes and fixed: zero-marker
>    CE host OOB (now TRAINER_RT_ASSERT) and `kernel_layernorm_bwd_wb` /
>    `kernel_type_emb_bwd` overwriting instead of accumulating (queue-only, now `+=`).
> 5. GPU queue bit-diff on synthetic inputs blocked by the inherited input-dependent
>    `hipMemcpy` SIGSEGV family (reproduces on unmodified v1.5.2; §6 risk realized —
>    documented in HANDOFF-v1.5.3-phase-b.md §4).

Status: DRAFT (impl-b). Implementation starts only after task-1 (v1.5.2 Phase D+A) lands.
Baseline: working tree at draft time = uncommitted v1.5.2 (impl-da), file `rocm_dp4a_and_fp16_dot2_gguf_lora_trainer_v1.5.cpp` (9985 lines).
Line numbers below are from that tree; **each patch anchors on quoted context, not bare line numbers** — re-grep anchors at implementation time because T1 will shift them.

Directive sources: lead's Q1–Q12 memo; task-2 on the team board. Hard constraints carried over from T1: single file, dual compile (HIP + host stub), no new deps, suite = regression oracle (staging instances untouched, suite buffers stay managed), all v1.5.1 fixes intact, no hipHostRegister, no per-batch alloc/free churn, no sync hipMemset in training path, 64-bit-safe pointer math.

---

## 0. Scope

| Task-2 item | Plan section | New kernels/files |
|---|---|---|
| 1. Q3 parametric C_tok | P1 | none (host math only) |
| 2. Q3 BT auto-size formula + caps | P2 | none |
| 3. Head-arena diet Stage 1 (36→~23 full-D slices, zero recompute) | P3, P4, P5 | 2 new `__global__` fused-GEMM kernels |
| 4. Q10 size_t audit before BT_cap 32768 | P6 (audit protocol §5) | none (assertions + docs) |
| 5. Q4 grad accumulation `--grad-accum K` | P7 | none (CE fn gains defaulted param) |
| 6. Q10 hygiene sweep | P8 | none |

Everything targets **queue mode only** (`laya_queue` namespace, `run_laya_queue_mode`). Suite PARTs 1–9 byte-for-byte untouched.

---

## 1. Head-arena slice lifetime map (evidence)

Current declaration block (anchor; ~line 6725 in draft tree):

```cpp
    // activation scratch
    Arena head_arena(size_t(BT) * 153600u + (1u << 20));
    GpuBuf<float> r0(head_arena.slice<float>(BT * D), BT * D), h1(head_arena.slice<float>(BT * D), BT * D), h2(head_arena.slice<float>(BT * D), BT * D);
```

Units below are BT×D fp32 slices ("u"); 1 u = 4096 B/token at D=1024. Lifetimes are read off the fwd lambda (`for (int l = 0; l < 2; ++l)` block) and bwd loop (`for (int l = 1; l >= 0; --l)`), all on the default stream (program order = stream order — this is what makes aliasing sound; Phase B stays single-stream).

| Slice | u | Born | Last read | Fate in Stage 1 |
|---|---|---|---|---|
| `r0` | 1 | fwd r0=enc+type_emb | bwd l=0 `res_in`/`attn_in` | keep (saved) |
| `h1` | 1 | fwd l0 out (`out_r`) | bwd l=1 `res_in` | keep (saved) |
| `h2` | 1 | fwd l1 out | `kernel_gather_rows` src (scorer gather) | **alias → W0 head tenant** (dead before bwd's first W0 write) |
| `xn1` | 1 | fwd LN1 out | bwd `in_proj dw` (+l0 recompute) | keep (saved) |
| `xn2` | 1 | fwd LN2 out | bwd `linear1 dw` | keep (saved) |
| `qkv` | 3 | fwd in_proj | bwd MHA bwd (+l0 recompute) | keep (saved) |
| `attn` | 1 | fwd MHA out | bwd `out_proj dw` | keep (saved) |
| `attnp` | 1 | fwd out_proj out | consumed by `kernel_vector_add(out_r, res, attnp)` same line | **drop** — fused out_proj epilogue (P4) |
| `f1` | 4 | fwd linear1 pre-act | bwd `kernel_gelu_bwd(..., f1, ...)` of same layer (in-place read; l0 rewrites it first) | keep (saved) + **dqkv views f1[0:3]** (P3) |
| `g1` | 4 | fwd gelu out | bwd linear2 dw, then in-place dx/gelu' workspace | keep (saved) |
| `f2` | 1 | fwd linear2 out | consumed by `kernel_vector_add(out_r, out_r, f2)` | **drop** — fused linear2 epilogue (P4) |
| `G` | 1 | bwd `hipMemsetAsync(G.data,0,...)` before `kernel_add_rows` | `kernel_type_emb_bwd` (end of bwd) | **alias → renamed `gG`, shared with `mhid`** (P5) |
| `tmpA` | 1 | bwd LN2 `bwd_dx` out | `G = tmpA + tmpB` update, same layer | → **W1** (reused l=1 then l=0; live spans overlap nothing) |
| `tmpB` | 1 | bwd LN1 `bwd_dx` out | `G = tmpA + tmpB` | → **W2 tail** |
| `dqkv` | 3 | bwd `hipMemsetAsync(dqkv.data,0,...)` at MHA-bwd start | bwd `in_proj dw/dx` | **view onto f1.data, 3·BT·D** (P3) |
| `dxn2` | 1 | bwd `linear1 dx` | LN2 `bwd_wb` (ends before `out_proj dx`) | → **W0** |
| `dattn` | 1 | bwd `out_proj dx` | MHA-bwd `dout` reads (ends at `hipDeviceSynchronize()` after dv) | → **W0** |
| `dxn1` | 1 | bwd `in_proj dx` | LN1 `bwd_wb` | → **W0 tail** |
| `mhid` | 1 | scorer gather | scorer LN `bwd_wb` | **alias = gG slice** (dead before G's `hipMemsetAsync`) |
| `sn` | 1 | scorer LN fwd | scorer LN `bwd_wb` | keep own slice (overlaps mhid → cannot share W0/gG) |
| `s1v` | 1 | scorer.1 fwd | scorer.1 `bwd_dx` (gelu_bwd overwrites it in place first) | → **W1 head tenant** (dead before tmpA born) |
| `s2v` | 1 | scorer gelu fwd | gelu_bwd read | → **W2 head tenant** |
| `dsc` | 1 | scorer LN `bwd_dx` | `kernel_add_rows(G, dsc, d_mpos)` | → **W2 mid tenant** |
| `n2in_a/b` | 2 | fwd copy of `out_r` pre-LN2 | LN2 `bwd_dx`/`bwd_wb` | keep (saved) |
| `Drow/Mrow/Srow` | ≈0.05 | MHA fwd stats | MHA bwd | keep |
| `m1a..r2b` (8), `gsc/mm/rr/s3v`, `d_mpos/d_tqt` | ≈0.08 | LN stats / scorer scalars / markers | as used | keep; `s3v`→`gsc` merge only (P5c) |

### Disjointness proofs (per-alias, all program-ordered on the default stream)

1. **W0 = h2 → dxn2 → dattn → dxn1.** h2's last read is the scorer gather; dxn2 is written first at l=1 `linear1 dx` — every intervening launch (scorer fwd, host CE roundtrip, scorer bwd, MLP bwd) touches only slices outside W0. Inside a layer: `dxn2` dies at LN2 `bwd_wb` before `dattn` is written by `out_proj dx`; `dattn` dies at the post-dv `hipDeviceSynchronize()` before `dxn1` is written by `in_proj dx`. Across layers: l=1's `dxn1` dies at LN1 `bwd_wb` before l=0's timeline restarts (l=0 also *recomputes* its fwd activations first, which touches only kept slices).
2. **W1 = s1v → tmpA.** s1v's last read is scorer.1 `bwd_dx` (line: `HIP_LAUNCH(kernel_dense_gemm_backward_dx_fdot2, ..., s1v.data, head.get(p + "scorer.1.weight")->w.data, sn.data, M, D, D);`), which precedes the first LN2 `bwd_dx` that writes tmpA.
3. **W2 = s2v → dsc → tmpB.** s2v dies at `kernel_gelu_bwd(..., s2v.data, s1v.data, s1v.data, ...)`; dsc is born at scorer LN `bwd_dx` and dies at `kernel_add_rows`; tmpB is born at l=1 LN1 `bwd_dx`, strictly later. All three events are ordered without interleaved use of the shared slice.
4. **gG = mhid → G.** mhid's last read is scorer LN `bwd_wb` (`HIP_LAUNCH(kernel_layernorm_bwd_wb, ..., sn.data, mhid.data, mm.data, rr.data, ...)`); G's first write is the `hipMemsetAsync(G.data, 0, G.bytes(), 0)` immediately after it. Note G is a *different slice from h2* — the gather `kernel_gather_rows(res, d_mpos, mhid, M, D)` reads h2 and writes mhid concurrently, so h2 and mhid must remain distinct (they do: h2→W0, mhid→gG).
5. **dqkv = view(f1.data, 3·BT·D).** `dqkv` is zeroed at MHA-bwd start (`hipMemsetAsync(dqkv.data, 0, dqkv.bytes(), 0)`), i.e. after that layer's `kernel_gelu_bwd` consumed f1. l=0 rewrites f1 in full during its fwd-recompute block (anchored by `HIP_LAUNCH(kernel_dense_gemm_forward_fdot2, dim3(div_ceil(4 * D, 32), T), dim3(32, 1), xn2.data, head.get(p + "linear1.weight")->w.data, head.get(p + "linear1.bias")->w.data, f1.data, T, D, 4 * D);`) before its MLP bwd reads f1 — that recompute happens *before* l=0's own dqkv memset. The memset clobbers f1[0:3] only while f1 is dead; f1[3rd unit] is never aliased.
6. `sn` stays separate: at t = scorer LN `bwd_dx`, live set = {mhid, sn, dsc} — three distinct slices (gG, sn, W2) is the minimum for that window.

### Resulting arena math (D=1024, H_q=16, M_ffn=2624)

- Kept full-D slices: r0, h1, xn1, xn2, qkv(3), attn, f1(4), g1(4), n2in_a, n2in_b, W0, W1, W2, sn, gG = **23 u** = 23·D·4 = **94,208 B/tok**
- BT-sized residue: 8 LN stats + mm, rr, gsc (s3v merged into gsc) = 11 fp32 + 2 int = **52 B/tok**; Drow/Mrow/Srow = 3·H_q·4 = **192 B/tok**
- **head_arena post-diet = 94,208 + 52 + 192 = 94,452 B/tok = 92.24 KiB/tok** (directive target "~92.2 KB/tok" ✓; draft today: 153,600 B/tok)
- enc_arena unchanged: 86,016 B/tok + 1 MiB fixed slack (Stage 1 does not touch the encoder arena)
- **C_tok post-diet = 180,468 B/tok vs 239,616 (-24.7%)**; theoretical BT max at ~13,900 MiB free rises 57,344 → 76,000+; we still cap at 32768/16384-soft per §P2/P6.

Zero recompute: every saved activation (xn1, xn2, qkv, attn, f1, g1, n2in_a/b, LN stats, r0, h1) survives; the l=0 fwd-recompute block stays exactly as today. Only backward *scratch* is aliased, plus two forward tensors whose producer-consumer pair fuses into one kernel (P4). Numerics are untouched by construction — bit-identity is verified per §6.

---

## 2. Patches

### P1 — Parametric C_tok (task item 1)

Anchor (draft line ~6455-6459; T1 may have rewritten the BT decision lines — re-anchor on the two stable lines below):

```cpp
    size_t B_guard = std::max(size_t(1536) << 20, total_b / 10);
    size_t B_param_opt = size_t(256) << 20;  // LoRA + head + AdamW m/v reserve
    const size_t C_tok = 239616, C_meta = 64;
    const size_t BT_cap = 16384;  // 32k+ requires the full size_t kernel-index audit
```

Replace the `C_tok` constant with two compile-time expressions derived from the same slice tables that size the arenas (single source of truth — arena ctors must consume these constants so they cannot drift):

```cpp
    // v1.5.3 (Q3): parametric per-token arena costs, in bytes/token.
    // enc: 7*D (xa,xb,xn,ql,qr,ao,etmp... etmp is 1) + 2*D_kv (kl,vl) + 3*M_ffn (fa,fb,fg)
    //      fp32 slices + (9/8)*(D+M_ffn) for the Q8_1 activation copies (36 B / 32 elems),
    //      + 2 int (cu_seqlens, ids) + 2 fp32 (emn, ers) per token.
    const size_t ENC_TOK = 4 * (7 * size_t(D) + 2 * size_t(D_kv) + 3 * size_t(M_ffn))
                         + (9 * (size_t(D) + size_t(M_ffn))) / 8
                         + 8 + 8;
    // head: post-diet table from PHASE-B-PLAN.md §1 (94,452 B/tok at D=1024,H_q=16).
    const size_t HEAD_TOK = 4 * (23 * size_t(D))          // 23 full-D fp32 slices
                          + 4 * (11 + 2)                  // BT-sized fp32 stats + int markers
                          + 4 * 3 * size_t(H_q);          // Drow/Mrow/Srow
    const size_t C_tok = ENC_TOK + HEAD_TOK, C_meta = 64;
```

Then make the arenas consume the constants (anchors: `Arena enc_arena(size_t(BT) * 86016u + (1u << 20));` → `Arena enc_arena(size_t(BT) * ENC_TOK + (1u << 20));` and `Arena head_arena(size_t(BT) * 153600u + (1u << 20));` → `Arena head_arena(size_t(BT) * HEAD_TOK + (1u << 20));`), and add a startup consistency assert so slice-table drift trips in userspace:

```cpp
    // slice-table vs C_tok consistency: ENC_TOK must cover the enc slice set at
    // minimum (it carries 1 MiB slack), HEAD_TOK must match it exactly.
    TRAINER_RT_ASSERT(HEAD_TOK == 4 * (23 * size_t(D)) + 4 * 13 + 12 * size_t(H_q),
                      "HEAD_TOK %zu drifted from the post-diet slice table", HEAD_TOK);
```

Extend the residency print (anchor: `<< " (floor " << BT_floor << ", cap " << BT_cap << ")\n";`) to show both components:

```cpp
    std::cout << "[queue] arena cost/tok: enc " << ENC_TOK << " B + head " << HEAD_TOK
              << " B = " << C_tok << " B (pre-diet head was 153600)\n";
```

Note: the Q3 memo's closed form `2·L_ckpt·D + 4·(D + 2D_kv + 2D) + 8·M_ffn + (9/8)(D+M)` is the *generic* decomposition; this codebase's slice table is the ground truth, so P1 computes from the table (same numbers for ModernBERT-large: 86,016 + 94,452). The handoff will tabulate both.

### P2 — BT auto-size, resident-first, caps (task item 2)

Builds on T1's resident-first decision (task-1 gap #1: `is_resident ⟺ B_weights + C_tok·BT_floor ≤ free_b − B_guard − B_param_opt`). Phase B changes only the BT math around it:

```cpp
    const size_t BT_floor = size_t(cli.batch_tokens > 0 ? cli.batch_tokens : 4096);
    // v1.5.3 (Q3): exact auto-size; B_vram_weights = B_weights (resident) or
    // 2*layer_bytes (streaming). Q4: auto-sizing saturates at 16384; BT_cap is
    // reachable only via explicit --batch-tokens / --batch-tokens-cap.
    size_t B_vram_weights = is_resident ? B_weights : 2 * layer_bytes;
    size_t BT_raw = (free_b > B_guard + B_param_opt + B_vram_weights)
                  ? (free_b - B_guard - B_param_opt - B_vram_weights) / (C_tok + C_meta) : 0;
    const size_t BT_soft = 16384;  // Q4 default physical ceiling
    size_t chosen_bt = std::min(BT_cap, std::max(BT_floor,
                       std::min(BT_soft, (BT_raw / 256) * 256)));
```

Caps: `BT_cap` default becomes 32768 **only after the §5 audit passes on the final file** (the draft's `const size_t BT_cap = 16384;` line carries that comment — keep cap at 16384 until P6 is signed off, then flip in the same commit as the audit note). New CLI (P7 patch adds both flags): `--batch-tokens-cap N` overrides BT_cap; values >32768 are rejected at parse with the grid-limit message from §5 finding F3.

Keep T1's clean fallback semantics untouched: if the monolithic slab `hipMalloc` fails → `(void)hipGetLastError();` → streaming. Phase B adds no allocation changes.

### P3 — Workspace slices + dqkv/f1 view (task item 3a)

Replace the bwd-scratch declarations (anchor, draft ~6726-6738):

```cpp
    GpuBuf<float> G(head_arena.slice<float>(BT * D), BT * D), tmpA(head_arena.slice<float>(BT * D), BT * D), tmpB(head_arena.slice<float>(BT * D), BT * D);
    GpuBuf<float> dqkv(head_arena.slice<float>(BT * 3 * D), BT * 3 * D), dxn1(head_arena.slice<float>(BT * D), BT * D), dxn2(head_arena.slice<float>(BT * D), BT * D), dattn(head_arena.slice<float>(BT * D), BT * D);
```

with:

```cpp
    // v1.5.3 diet Stage 1: backward scratch collapses to W0/W1/W2 + gG
    // (lifetime proof: PHASE-B-PLAN.md §1). h2 doubles as W0's forward tenant;
    // dqkv aliases f1's first 3 units (f1 is dead from each layer's gelu_bwd
    // until the next layer's recompute).
    GpuBuf<float> W0(head_arena.slice<float>(BT * D), BT * D);   // h2 | dxn2 | dattn | dxn1
    GpuBuf<float> W1(head_arena.slice<float>(BT * D), BT * D);   // s1v | tmpA
    GpuBuf<float> W2(head_arena.slice<float>(BT * D), BT * D);   // s2v | dsc | tmpB
    GpuBuf<float> gG(head_arena.slice<float>(BT * D), BT * D);   // mhid | G
    GpuBuf<float> dqkv(f1.data, BT * 3 * D);                     // view, never freed here
```

(`GpuBuf(T* p, size_t count)` non-owning view ctor already exists — anchor `GpuBuf(T* p, size_t count) : data(p), n(count), owned(false) {}  // non-owning view`.)

Declaration-order caveat: `h2`, `f1` must still be declared (they are the forward tenants); declarations become:

```cpp
    GpuBuf<float> r0(...), h1(...), h2(...);          // h2 = W0 fwd tenant (name kept for the fwd lambda)
    GpuBuf<float> f1(...), g1(...), f2del;            // f2 removed entirely (P4)
```

Concrete renames inside the two lambdas (pure textual, no logic change): `dxn2→`W0 use 1, `dattn→`W0 use 2, `dxn1→`W0 use 3, `tmpA→W1`, `tmpB→W2`, `mhid→gG`, `G→gG`, `s1v→W1`, `s2v→W2`, `dsc→W2`. Keep the `GpuBuf` names `h2`/`f1` for the forward tenants. To keep the bwd lambda readable without a big rename blast, use references at the top of the bwd block:

```cpp
        float* dxn2 = W0.data; float* dattn = W0.data; float* dxn1 = W0.data;  // disjoint lifetimes (§1)
        float* tmpA = W1.data, *tmpB = W2.data, *G = gG.data;
```

### P4 — Fused residual epilogue, drop attnp/f2 (task item 3b)

New kernel, queue-only, placed next to `kernel_dense_gemm_forward_fdot2` (anchor: the fwd kernel's closing brace before `__global__ void kernel_dense_gemm_backward_dx_fdot2`). Body = copy of the fwd kernel with one extra input and epilogue line; tiling/index math identical so FP results are bit-identical to (GEMM+bias) then separate add:

```cpp
__global__ void kernel_dense_gemm_forward_fdot2_residual(
    const float* __restrict__ x,    const float* __restrict__ w,
    const float* __restrict__ bias, const float* __restrict__ c_prev,
    float* __restrict__ y,          // y = c_prev + x@w^T + bias  (single write, no f2/attnp materialization)
    int B, int K, int N) {
    ... float acc = (bias != nullptr) ? bias[n] : 0.0f;
        acc += fdot2_vector_product(x + b * K, w + n * K, K);
        y[b * N + n] = c_prev[b * N + n] + acc;   // same add order as kernel_vector_add today
}
```

(OMP `#else` arm mirrors it, as every kernel in the file does.) Host-OMP path must produce identical results to the GPU path — same per-element op order holds.

Call-site edits (forward lambda):
- out_proj (anchor: `HIP_LAUNCH(kernel_vector_add, dim3(div_ceil(T * D, 64)), dim3(64), out_r, res, attnp.data, T * D);` directly after the out_proj GEMM writing `attnp.data`) → one launch: `kernel_dense_gemm_forward_fdot2_residual(xn1-ish attn src, W, b, res, out_r, T, D, D)`; delete the attnp GEMM's separate output + the vector_add; delete `attnp` declaration.
- linear2 (anchor: `HIP_LAUNCH(kernel_vector_add, dim3(div_ceil(T * D, 64)), dim3(64), out_r, out_r, f2.data, T * D);`) → `kernel_dense_gemm_forward_fdot2_residual(g1.data, linear2.w, linear2.b, out_r, out_r, T, 4 * D, D)`; delete `f2` declaration.

Bit-identity argument: today `attnp = W·x + b` (fp32 acc), then `out_r = res + attnp` elementwise. Fused: identical acc, identical one add, same rounding — no reassociation. Verified empirically per §6.

### P5 — Scorer scratch merge (task item 3c) + kept-slice plumbing

- (c) `s3v` → alias `gsc`: declare `GpuBuf<float> gsc(head_arena.slice<float>(BT), BT);` and view `GpuBuf<float> s3v(gsc.data, BT);`. Anchor for the order proof — s3v's last host read is the sync D2H (`hipMemcpy(h_sc.data(), s3v.data, M * 4, hipMemcpyDeviceToHost);`) which precedes gsc's H2D write (`if (with_grad) hipMemcpy(gsc.data, h_gr.data(), M * 4, hipMemcpyHostToDevice);`). Evaluation path (`with_grad=false`, `scores_out` swap) reads only `h_sc` — unaffected. Saves 1 BT word (cosmetic; done because the directive's item (c) asks for the merge and it is provably free).
- Validation/eval path needs no changes: aliases are inert when bwd doesn't run (W0/W1/W2/gG are scratch from the previous batch; every tenant is rewritten before use within a batch — verified per-tenant in §1 table: every "Born" is a full write, none read-before-write across batches; `dqkv` is memset at each layer's MHA-bwd start before any read).

### P6 — size_t audit + cap flip (task item 4)

Protocol (executed on the final v1.5.3 file; results recorded in HANDOFF-v1.5.3-phase-b.md):

1. Grep the queue region + the kernels the queue launches for 32-bit byte-offset arithmetic: patterns `int off`, `bt *`, `batch_tokens *`, `153600`, `86016`, `* 3 * D`, `* 4 * D`, `b * K`, `b * N`, `(int64_t)` coverage at per-sequence bases.
2. Element-index bound argument (documented, not just grepped): largest per-element index is `b * K` with K = 4D; at BT = 32768 → 32768·4096 = 2²⁷ ≪ 2³¹. All byte-level sizes go through `size_t` arena ctors / `GpuBuf::bytes()` / `hipMemsetAsync` (already `size_t`).
3. Launch-geometry bound: every dense GEMM/MHA launch uses `dim3(x, T)` — grid.y limit is 65535, so **T ≤ 32768 passes, T = 65536 would fail launches**. Finding F3: BT_cap 65536 is *not* unlockable by casting alone; it needs grid-dim transposition (follow-up, out of Phase B scope). `--batch-tokens-cap` therefore rejects >32768 with: `"[queue] --batch-tokens-cap > 32768 requires the grid-y transposition audit (HANDOFF-v1.5.3-phase-b.md F3)"`.
4. Host pointer math: `emb_stage + size_t(t) * D`, `meta_stage` paths, `attn.data + int64_t(cu[b]) * D` — verified 64-bit (already present since v1.5.1).
5. Flip `BT_cap` default to 32768 in the same commit only after 1–4 are recorded.

Pre-audit findings (from this draft pass, to be re-verified on the final file):
- F1: no `int`-typed byte offsets found in the queue path; arena sizing already `size_t(BT) * ...`.
- F2: head MHA kernels index within one sequence (L ≤ 3840, `int64_t` bases) — safe at any BT.
- F3: grid-y = T caps BT at 32768 regardless of dtype math (see 3).

### P7 — Grad accumulation (task item 5)

CE function gains a defaulted denominator (suite call sites untouched — default reproduces today's numbers exactly). Anchor (draft ~6128-6134):

```cpp
            if (out_grad_scores != nullptr) {
                float ind = (k == y_b) ? 1.0f : 0.0f;
                out_grad_scores[m_start + k] = (p - ind) * inv_T / static_cast<float>(B);
            }
        }

        metrics.loss += -std::log(out_opt_probs[m_start + y_b] + 1e-12f) / static_cast<float>(B);
```

→ signature `(..., int B, const float* per_question_temp = nullptr, float grad_denom = 0.0f)` with `const float denom = (grad_denom > 0.f) ? grad_denom : static_cast<float>(B);` used in both lines, plus `metrics.loss_sum` (new field in `LayaStepMetrics`, default 0 — additive struct change is call-site compatible):

```cpp
        metrics.loss     += -std::log(out_opt_probs[m_start + y_b] + 1e-12f) / denom;
        metrics.loss_sum += -std::log(out_opt_probs[m_start + y_b] + 1e-12f);
```

Queue plumbing:
- CLI (anchor: `} else if (arg == "--batch-tokens" && i + 1 < argc) {` … `} else if (arg == "--lr" && i + 1 < argc) {`) → add `--grad-accum K` (int, default 1, reject <1) and `--batch-tokens-cap N` (P2); fields in `TrainerCLIOptions` next to `int batch_tokens = 4096;`.
- `run_batch` split: extract everything from the `zero_device_buffer_in_stream(p.g)` line (bwd start) through the AdamW loop into the caller's control. Cleanest minimal-diff shape: `run_batch` gains `bool apply_update` — when false it runs fwd+bwd and **skips** the zero (zeroing moves to the caller) and **skips** AdamW; when true it behaves exactly as today. K=1 default → identical behavior.
- Training loop (anchor: `++global_step;` / `float loss = run_batch(train, batches[bi], true, nullptr);`) → group spans into steps of `cli.grad_accum`:

```cpp
        for (size_t gi = 0; gi < batches.size(); gi += size_t(cli.grad_accum)) {
            ++global_step;
            float loss_sum = 0.f; long long nq_sum = 0;
            const size_t g_end = std::min(batches.size(), gi + size_t(cli.grad_accum));
            for (auto& p : head.params) zero_device_buffer_in_stream(p.g);
            for (size_t k = gi; k < g_end; ++k) {
                loss_sum += run_batch(train, batches[k], /*with_grad=*/true, /*apply_update=*/false, nullptr, /*grad_denom=*/1.0f, &nq_sum);
            }
            const float scale = 1.0f / float(nq_sum);   // Q4: one 1/ΣN_valid scale, never mean-of-means
            for (auto& p : head.params)
                launch_adamw_step_fp32(p.w.data, p.g.data, p.m.data, p.v.data,
                                       p.rows * p.cols, cli.lr, 0.9f, 0.999f, 1e-8f, 0.01f, global_step, scale);
            hipDeviceSynchronize();
            loss_acc += loss_sum / float(nq_sum); ++loss_n;
            maybe_rolling(epoch, int(g_end));
        }
```

- The AdamW call already takes `float grad_clip_scale = 1.0f` and the kernel does `float g = grads[i] * grad_clip_scale;` — that is the single scale point. dw kernels accumulate (`grad_w[idx] += sum_w;`) so multi-micro-batch sums are exact; dx/CE scratch is per-micro-batch.
- `N_valid` mapping note for the handoff: this model's loss unit is one *question* (option group), so ΣN_valid = Σ questions per step (`Bq`); the directive's token-marker framing maps 1:1 because each question contributes exactly its option markers to M and the CE denominator today is `B` questions.
- K=1 bit-identity: default path passes `grad_denom=0` → denom = B (identical floats), `scale = 1/Bq = 1` — wait, careful: with K=1, nq_sum = Bq and scale = 1/Bq ≠ 1. **Decision: when `grad_accum == 1`, keep the legacy branch verbatim** (zero inside run_batch, AdamW with scale 1.0f, CE denom = B) so the default run is bit-identical to v1.5.2; the grouped loop above is used only for K ≥ 2. Q4's math is identical either way because denom·scale = 1 in both.

### P8 — Hygiene sweep (task item 6)

- Grep queue region for `hipMemset(` (sync) → must be zero hits (the G-zero is already `hipMemsetAsync(..., 0)`; `zero_device_buffer_in_stream` launches `kernel_vector_zero`). Fix anything the sweep finds (expected: none).
- Stream discipline: queue path launches without explicit stream (legacy 0) everywhere; Phase B introduces **no** second stream. Record in handoff: "single-stream until Phase C; no mixed-stream call sites" (grep `hipStream` in queue region → expect only Phase-C placeholders, none).
- Teardown: no new allocations escape (all slices come from the two Arenas; `dqkv` view is non-owning) — no teardown changes.

---

## 3. Files/docs touched by the implementation commit

- `rocm_dp4a_and_fp16_dot2_gguf_lora_trainer_v1.5.cpp` (only file with code)
- `PHASE-B-PLAN.md` → finalized deltas marked "IMPLEMENTED AS" where reality diverged
- `HANDOFF-v1.5.3-phase-b.md` (new): design, lifetime table, audit findings F1–F3, verification numbers, Q11 corrected-capacity table (copied below)
- `README.md`: "What v1.5.3 changed" section
- Commit message: `v1.5.3: Phase B — VRAM-budgeted BT + head-arena diet Stage 1 + grad accumulation`

## 4. Capacity table for the handoff (Q11-corrected, 16 GiB RX 6800)

| Model | Weights | Activations @16k | Resident verdict |
|---|---|---|---|
| ModernBERT-large Q8_0 | 426–448 MiB incl. embeddings (<2.8% VRAM) | post-diet 180,468 B/tok → 2.75 GiB @16k | trivially resident, BT auto ≥ 16384 |
| 7B Q4_K_M | ~4.1 GiB | only with FP16 layer-input checkpointing (7.2 GiB @16k) + 0.65 opt + 1.6 guard = 13.55 GiB | resident @ BT 8k–16k, Phase C for headroom |
| 13B Q4_K_M | ~7.4–7.9 GiB | ~600 KiB/tok ckpt+scratch | resident ≤ 8192; Phase C shines @ 16k–20k |
| PyTorch bf16 on gfx1030 | no native bf16 dot (RDNA3+) → FP32-rate fallbacks ~7–9 TFLOPS | — | our dp4a/fdot2 path ~2.2–3.0× faster at ~4× lower VRAM |

## 5. Verification protocol (order matters)

1. **CPU host-stub bit-exactness (diet + accum core, before any GPU run).** The file dual-compiles: `g++ -O2 -std=c++17 -mavx2 -mf16c -mfma -fopenmp -o trainer_host rocm_dp4a_and_fp16_dot2_gguf_lora_trainer_v1.5.cpp -lpthread` (kernels take their OMP arms; HIP calls are stubbed). Build pre-diet (v1.5.2 HEAD) and post-diet binaries. Generate a tiny synthetic queue workload (python: `served_model_runtime.model_desc` clone with D=128, L=2, M=320 + matching `encoder.layers.*` safetensors + a 6-sequence rtok v2 with markers) and run `--epochs 1 --batch-tokens 512` on both. **stdout loss sequences must be bit-identical** (diff full logs). This catches any aliasing bug deterministically, without needing real queue inputs.
2. **GPU build**: `hipcc -O3 -std=c++17 --offload-arch=gfx1030 -fopenmp -mavx2 -mf16c -mfma -o rocm_dp4a_trainer_v1.5_gpu rocm_dp4a_and_fp16_dot2_gguf_lora_trainer_v1.5.cpp -lpthread` (background job, minutes).
3. **Suite ×2**: `./rocm_dp4a_trainer_v1.5_gpu served_model_runtime.model_desc` — exit 0 both runs, PARTs 1–9 PASS banners, and **diff the two suite logs against each other and against a v1.5.2-suite log** (suite untouched → prints must be identical).
4. **MERGE-CHECKLIST.md grep audit items a..g** on the new file.
5. **Resident queue smoke at BT auto** (expect ≥ 8192 post-diet) if queue inputs are available (T1 task leaves `.safetensors` export + `bridge_batch_ids.rtok` route open; reuse whatever T1 produced). If input assembly stays blocked, state exactly what blocked it and rely on (1) + (3).
6. `--grad-accum 2` smoke (GPU or host-stub): grouped loss = Σloss/Σnq printed once per 2 spans; verify against K=1 run on same data: after an even number of spans, weights must match the K=1 path to fp tolerance (exact identity expected on host-stub: same accumulation order — dw += per span then one scale).

Rollback: single commit; `git revert` restores v1.5.2. `TRAINER_DIET_POISON=1` debug mode (implementation detail of P3): before each W0/W1/W2/gG tenant hand-off, `hipMemsetAsync(slice, 0x7FC00000, bytes, 0)` NaN-poison the released range; any read-before-write then surfaces as NaN loss within a step (host-stub arm: fill with NaN in the OMP path). Enabled only in the smoke runs, never default.

## 6. Risks

| Risk | Mitigation |
|---|---|
| Alias lifetime mistake → silent wrong grads | §1 per-tenant proof + poison mode + host-stub bit-diff (1) before GPU |
| T1 lands differently than drafted (resident-first text, C_tok line rewritten) | patches are context-anchored; §0 re-anchor step at impl start; T1's decision line is consumed, not duplicated |
| Grid-y limit misjudged → launch fail at 32768 | F3 caps cap at 32768 with explicit CLI rejection above |
| Grad-accum denominator drift | K=1 legacy branch kept verbatim; K≥2 path has denom·scale = 1 invariant asserted in code (`TRAINER_RT_ASSERT(nq_sum > 0, ...)`) |
| Suite drift | suite region untouched; suite-log diff vs v1.5.2 required in step 3 |
