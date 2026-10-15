# PART 9 SPEC — Low-Rank Predictor-Head Training (U/V/M/b per layer)

Trainer: `rocm_dp4a_and_fp16_dot2_gguf_lora_trainer_v1.4.cpp` (implemented &
gated; see ERRATA below for corrections made during implementation).
New scope: **PART 9** gate block + CLI flags + two binary trace loaders +
an uncompressed-npz writer. Everything else in the trainer is untouched.

## What this PART trains and why

The llama.cpp fork's MoE prefetch predictor (per-layer linear head
[512, 4096] FP16 = 2.6 MB DDR4 streamed per call) measures p50 = 1.63 ms —
3x the 0.5 ms/layer budget. The fix is a per-layer low-rank backbone
**U[64, 2560] → V[512, 64]** (~196K MACs, ~414 KiB, L2/L3-resident) plus an
exact transposed multihot **M[1536, 512]** (0 MACs, ~30 contiguous 512-row
adds). This PART trains U/V/M/b per layer on captured router traces and
exports `best-predictor-lowrank-f16.npz` for the C++ predictor
(`moe_predictor::load` in llama-moe-prefetch.h probes `U%d.npy` first).

## 1. CLI flags (add to `parse()`)

```cpp
// PART 9: low-rank predictor-head training
if (arg == "--predictor-train") { part9_mode = true; continue; }
if (arg == "--warmstart" && i + 1 < argc) { part9_warmstart = argv[++i]; continue; }
if (arg == "--router-trace" && i + 1 < argc) { part9_router = argv[++i]; continue; }
if (arg == "--moe-trace" && i + 1 < argc) { part9_moe = argv[++i]; continue; }
if (arg == "--rank9" && i + 1 < argc) { part9_rank = atoi(argv[++i]); continue; }
if (arg == "--epochs9" && i + 1 < argc) { part9_epochs = atoi(argv[++i]); continue; }
if (arg == "--out9" && i + 1 < argc) { part9_out = argv[++i]; continue; }
// defaults: part9_rank=64, part9_epochs=6, part9_out="best-predictor-lowrank-f16.npz"
```

## 2. Input formats (both little-endian binary)

### router-trace.bin (the router hidden states, 2560 f32 per record)
```
[u32 layer][u32 ne0][u32 tok_read][f32 × ne0 × tok_read]
```
Keep records where `ne0 == 2560`. Record value block = `hidden[t][0..2559]`
flattened; per-layer occurrence index (count records per layer in file
order) = the token index `t`.

### moe-trace.bin (the routed expert ids, 10 u32 per record)
```
[u32 layer][u64 step][u32 n][u32 × n ids]
```
Keep records where `n == 10`. Per-layer occurrence index = the token index.

## 3. Sample construction (per target layer il, horizon = 1)

For each token `t` where both (t, il-1) and (t, il) records exist:

```cpp
struct pred_sample {
    std::vector<float>   h;         // [2560]  router hidden of layer il-1
    std::vector<int32_t> mh_cols;   // <= 30 columns in [0, 1536)
    std::vector<float>   y;         // [512]   multihot target of layer il
};
// mh_cols: slot s (0..2) covers layer il-1+s:
//   col = s * 512 + expert_id   for each expert in layer (il-1+s)'s ids
// y[e] = 1.0 for e in layer il's routed ids
```

Validation split: last 20% of tokens per layer, time-ordered (no shuffle
across the split).

## 4. Model state (per layer il, FP32 master weights)

```cpp
struct lowrank_head {
    // master weights (FP32)
    std::vector<float> U;    // [64, 2560]  bottleneck projection
    std::vector<float> V;    // [512, 64]   expansion
    std::vector<float> M;    // [1536, 512] transposed full-rank multihot
    std::vector<float> b;    // [512]       bias
    // AdamW moments
    std::vector<float> U_m, V_m, M_m, b_m;      // first moment
    std::vector<float> U_v, V_v, M_v, b_v;      // second moment
};
```

Warm-start load (from the SVD warm-start npz — produced by the 10-line
python pre-step in §7; the trainer does NOT do the SVD itself):

| member | from |
|---|---|
| `U[il]` | `U{il}` [64, 2560] FP16 → FP32 |
| `V[il]` | `V{il}` [512, 64] FP16 → FP32 |
| `M[il]` | `M{il}` [1536, 512] FP16 → FP32 |
| `b[il]` | `b{il}` [512] FP32 |

## 5. Forward pass (per sample; reuse the trainer's dot2_f16_f32 / AVX2 dots)

```cpp
// Step 1: bottleneck z[64]
//   z[r] = sum_j U[il][r][j] * h[j]                  // 163,840 MACs
//   z[r] += sum_c U_mh_part[il][mh_cols[c]][r]       // ~30 rows x 64 adds
//   activation (lr_act: 0 linear, 1 SiLU, 2 LeakyReLU 0.01)
// Step 2: score[512]
//   score[o] = b[il][o] + sum_r V[il][o][r] * z[r]   // 32,768 MACs
//            + sum_c M[il][mh_cols[c]][o]            // exact multihot skip
// LUT boost: score[e] += scale * cooc(il, hist_e, e)  (existing lut_ if wired;
//            optional — omit in v1 of this PART)
```

The inner loops are the existing FP16 dot2/AVX2 dots — no new kernels. The
4-row register-blocked variant from `dot4_f16_f32` may be reused if present.

## 6. Loss + gradients

```cpp
// pw50 BCE-with-logits over all 512 experts:
//   p = sigmoid(score[o]);
//   d[o] = p - y[o];
//   loss += 50 * y[o] * -log(1+exp(-score[o]))
//         + (1-y[o]) * log(1+exp(score[o]));
// Gradients:
//   dscore[o] = d[o] * 50 * (y[o] ? 1 : 0 weighting per BCE)
//   dV[o][r] += dscore[o] * z[r];
//   dz[r]     = sum_o dscore[o] * V[il][o][r];
//   dU[r][j] += dz[r] * h[j];
//   dM[c][o] += dscore[o] * h_active[c] * z-grad pass-through (multihot input: no z grad)
//   db[o]    += dscore[o];
```
AdamW update per weight: `m = b1*m + (1-b1)*g; v = b2*v + (1-b2)*g*g;`
`w -= lr * m / (sqrt(v) + eps)` with b1 = 0.9, b2 = 0.999, eps = 1e-8,
lr = 1.5e-3, wd = 1e-4 (decoupled: `w -= lr * wd * w` before the m/v term).

## 7. Validation (per epoch)

- hits@10 / recall@10 per layer on the held-out tail
- **conf gate**: top-4 predictions with logit > 0.5 → hits vs waste;
  acceptance: hits/waste ≥ 2.0×
- report mean predict latency per call (acceptance: p50 < 0.5 ms — the
  low-rank forward should measure ~0.04-0.06 ms on Zen 3)

## 8. npz export (uncompressed zip of .npy members)

The C++ writer (new ~120-line function `write_npz_uncompressed`):

```cpp
// zip local file header (method 0, stored), .npy payload, central directory.
// .npy v1.0: magic "\x93NUMPY" + u16 ver(1,0) + u16 hdrlen + header dict
//   "{'descr': '<f2', 'fortran_order': False, 'shape': (64, 2560), }" padded
//   to a 64-byte boundary, then raw little-endian payload.
```

Members written exactly as the C++ loader probes them:
`U{il}.npy` [64, 2560] F16, `V{il}.npy` [512, 64] F16,
`M{il}.npy` [1536, 512] F16, `b{il}.npy` [512] F32,
`lr_act.npy` [1] = 0.0, optional `horizon.npy`.

## 9. PART 9 gate block (main integration point)

Add after the PART 8 block in the training pipeline:

```cpp
// ------------------------------------------------------------------------
// PART 9: Low-Rank (2560 -> 64 -> 512 + exact [1536, 512] multihot)
//         Routing-Predictor Head Training on Captured Traces
// ------------------------------------------------------------------------
if (part9_mode) {
    // 1. load traces (§2), build samples per layer (§3)
    // 2. load warm-start U/V/M/b (§4)
    // 3. train per layer: forward (§5), loss+grad (§6), AdamW (§6)
    // 4. validate per epoch (§7): hits@10, conf gate, latency
    // 5. export npz (§8)
    // gates: conf hits/waste >= 2.0x, latency p50 < 0.5 ms
}
```

## 10. Acceptance gates

| gate | target |
|---|---|
| SVD warm-start spectral energy @ rank 64 | ≥ 90% mean (reported by the pre-step) |
| held-out conf hits/waste | ≥ 2.0× |
| C++ predict latency | p50 < 0.5 ms |
| production soak delta vs 24.9 baseline | +3 tok/s minimum |

## 11. Notes

- FP32 master weights throughout; FP16/BF16 only in the dot kernels.
- The multihot input needs no gradient (binary input features).
- If `moe-trace` is missing, PART 9 runs warm-start-only export (skip §6-7).
- All new symbols snake_case; no anonymous-namespace linkage for anything
  the main pipeline references.

---

## ERRATA (2025-10-15) — corrections applied in the shipped v1.4 implementation

The pseudocode above predates implementation; five bugs were caught in audit
and fixed in `rocm_dp4a_and_fp16_dot2_gguf_lora_trainer_v1.4.cpp` (Section 9.5).
Where the text and the code disagree, **the code is correct**.

1. **§6 pw50 BCE gradient (critical).** The spec line
   `dscore[o] = d[o] * 50 * (y[o] ? 1 : 0 weighting per BCE)` reads as a
   multiplicative mask, which zeroes every negative expert's gradient and
   lets all logits diverge to +inf (fails the ≥2.0× hits/waste gate).
   Correct derivative of the weighted loss:
   `dscore[o] = (p[o] - y[o]) * w`, with `w = (y[o] > 0.5f) ? 50.0f : 1.0f`.
2. **§3 causal target leakage (critical).** History slots must look
   *backwards*: slot s (0..2) covers layer `(il - 1) - s`, never `il - 1 + s`.
   The spec comment (`il-1+s`) fed the target layer's own routed IDs into
   the input multihot, leaking the label into `M[512..1023]` and collapsing
   at inference.
3. **§5 phantom `U_mh_part`.** There is no `U_mh_part` matrix; multihot
   features bypass the rank-64 bottleneck through the exact transposed skip
   `M[1536, 512]` in Step 2. Comment removed.
4. **§5–6 activation derivative.** With `score[o] = b + V·φ(z)`, backprop is
   `dV[o][r] += dscore[o] * φ(z[r])` and
   `dz[r] = (Σ_o dscore[o] * V[o][r]) * φ'(z[r])`,
   φ ∈ {linear, SiLU, LeakyReLU(0.01)} via `lr_act`.
5. **§2 filtered-record desync.** Trace loaders `fseek` past the payload of
   rejected records (`ne0 != 2560`, `n != 10`), and `tok_read > 1` prefill
   batches append each of the `tok_read` `[2560]` rows as one token each.
6. **Latency reality check (§7).** The ~0.04–0.06 ms estimate assumed the
   AVX2+F16C path active. Two environment traps had to be fixed first:
   `RGGUF_HAS_X86_AVX2_SIMD` was double-defined (`1` then `0`) silently
   demoting all dots to the scalar fallback, and default `KMP_BLOCKTIME`
   spin-wait inflated the measured p50 ~100x (scheduling-dependent). With
   both fixed: measured p50 ≈ **6.6–7.2 µs** per forward on the 5800X3D —
   ~70x under the 0.5 ms budget.
