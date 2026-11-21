# FUTURE GOAL — Native NVFP4 / MXFP8 training on RDNA2 (gfx1030)

**Status:** PROPOSED — not started. Saved 2026-11-18 from an external-AI
design consult (verbatim source in §7). The three bit-identity formulas are
**UNVERIFIED on our hardware until the Stage-0 benchmark passes** — treat
everything below as a spec to prove, not a fact.

**Target:** this repo, `rocm_dp4a_and_fp16_dot2_gguf_lora_trainer_v1.5.cpp`
(v1.5.4+ lineage). Same constraints as every phase: single file, dual
compile, suite PARTs 1–9 green, MERGE-CHECKLIST standing regressions intact.

---

## 0. Goal statement

Enable the trainer to **load and fine-tune models whose frozen weights are
natively NVFP4 (E2M1 + E4M3 block scales) or MXFP8 (E4M3 + ue8m0 scales)**
without requantization to our legacy Q8_0/Q4_0 formats and without
dequantizing to FP16 on disk — using three zero-LUT bit-identity formulas
that repackage FP4/FP8 bits directly into RDNA2's native `v_dot4_i32_i8`
(dp4a) and `v_dot2_f32_f16` (fdot2) pipelines.

Delivery order: **QLoRA first** (frozen NVFP4/MXFP8 base + FP16/FP32 LoRA),
**QAT-LoRA snap second** (STE fake-quant in the last ~20% of steps so the
merged weights fold loss-free back onto the E2M1 grid). Full-parameter FP4/FP8
training stays out of scope (needs FP32 master weights + AdamW; see §5).

Reference workload from the consult: Inkling-2-Mini-style MoE
(128 experts/layer, 8 active, gate_up 2304×2304, K = 9·256 = 18·128 exact),
looped transformer (layers 6–17 run 3× — shared or per-pass LoRA optional).

## 1. Why (context)

- Decode on RX 6000 is brutally memory-bandwidth-limited (~512 GB/s vs
  ~40 TFLOPS FP16 / ~80 TOPS dp4a). Per loaded byte there are 40–70 idle
  VALU cycles, so 1.5–2 one-cycle bit-ops per weight vanish in the VRAM
  shadow → ~95–100% of native throughput at decode; 85–95% in tiled GEMM
  (weight tile unpacked once per 32–64-token tile → unpack cost < 5%).
- New model generations ship natively as NVFP4 + MXFP8 (QAT-quantized). A
  trainer that can consume them directly skips the requant-to-Q8_0 loss step
  entirely (consult claims KLD 0.003 vs 0.010 for requantized IQ4_NL).
- On RDNA2, PyTorch/bitsandbytes/transformer-engine FP4 paths are
  CUDA-sm90/sm120-wired and fall back to slow eager FP32 — our C++ trainer
  has no such fallback trap.

## 2. The three formulas (design — VERIFY at Stage 0)

### F1 — FP8 E4M3 → bit-exact FP16 × 2⁻⁸ in ~4 clocks (fdot2 path)

Leave the sign bit, shift exponent+mantissa up into the FP16 layout. Bias
delta 15−7 = 8 becomes a constant ×2⁻⁸ that folds for free into the MXFP8
ue8m0 block scale: `2^(ue8m0-127)` decodes as `(ue8m0 + 8) << 23` bits of an
FP32 (i.e. `*256` pre-folded).

```cpp
// 2 FP8 bytes -> __half2 * 2^-8:  v_perm_b32 (1 clk) + and/shr/and-or (3 clk)
__device__ __forceinline__ __half2 fp8_lo2_to_half2_scaled(uint32_t raw4) {
    const uint32_t u  = __builtin_amdgcn_perm(0u, raw4, 0x01040004u);
    const uint32_t h2 = (u & 0x80008000u) | ((u >> 1) & 0x3F803F80u);
    return *reinterpret_cast<const __half2 *>(&h2);
}
// upper bytes: selector 0x03040204u
// MXFP8 ue8m0 scale with *256 folded in (2 clk):
__device__ __forceinline__ float decode_mxfp8_scale_x256(uint8_t ue8m0) {
    return __uint_as_float(static_cast<uint32_t>(ue8m0 + 8u) << 23);
}
```

Lead's derivation check (2026-11-18): identity is **mathematically exact**
for all 254 finite E4M3 values incl. subnormals (E_fp8 field stays the FP16
exponent field; e=0 maps E4M3 subnormal 2⁻⁶·(m/8) → FP16 subnormal
2⁻¹⁴·(m/8) = 2⁻⁸×). ±0 stays ±0. 0x7F/0xFF are NaN (skip).

### F2 — NVFP4 (E2M1) → bit-exact FP16 × 2⁻¹⁴ in ~2 clocks/weight

Sign `<<12` to bit 15, magnitude `<<9` to bits 11..9. All 16 E2M1 codes map
exactly (0.5 → 0x0200 FP16-subnormal … 6.0 → 0x0E00). NVFP4 16-block scales
are themselves E4M3 → decode via F1 → total constant 2⁻¹⁴·2⁻⁸ = 2⁻²², folded
once into the per-expert global scale (`*4194304.0f`). Flagged: the four
`nvfp4_pair*` shift snippets in the source consult were NOT covered by the
consult's own unit tests (only F1/F3 were) — if we want F2, extend the
benchmark's exhaustive test first.

### F3 — NVFP4 → exact int8×2 dp4a, register-only LUT (lead's favorite too)

Every E2M1 value ×2 is an exact int8: ±{0,1,2,3,4,6,8,12}. A 32-byte SGPR
pair is a 1-clock `v_perm_b32` LUT (0 LDS, 0 cache, −0.0→0 handled):

```cpp
__device__ __forceinline__ int32_t nvfp4_lo4_to_i8x4_x2(uint32_t raw) {
    const uint32_t mag =  raw       & 0x07070707u;
    const uint32_t sgn = (raw >> 3) & 0x01010101u;
    const uint32_t pos = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, mag); // {0,1,2,3}{4,6,8,12}
    const uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, mag); // {0,-1,-2,-3}{-4,-6,-8,-12}
    const uint32_t msk = __builtin_amdgcn_perm(0x00000000u, 0x0000FF00u, sgn);
    return static_cast<int32_t>((neg & msk) | (pos & ~msk)); // v_bfi_b32
}
// 16-block = 2x sdot4 (w_even/x_even, w_odd/x_odd), block scale folds the *0.5
```

Lead's check: LUT constants {0,1,2,3|4,6,8,12} / {0,−1,−2,−3|−4,−6,−8,−12}
verified exact. Why NOT F3 for FP8: E4M3 dynamic range ~230000:1 vs int8's
127:1 — clean split: **FP4 → dp4a, FP8 → fdot2**.

### ⚠ Known implementation risk (must clear at Stage 0)

`__builtin_amdgcn_perm(s0, s1, sel)` byte-selector index convention (which
argument is indexed by nibbles 0–7 vs 8–15, and LSB/MSB nibble order) must be
validated in hardware — the consult's selectors (`0x01040004u`,
`0x03040204u`, SGPR LUT pairs) encode a specific convention that may need
swapping/remapping on our compiler. The math identities are convention-
independent; only the selector constants can be wrong. The exhaustive unit
test catches any such error immediately.

Also: FP16 denormals must stay enabled (0x0200 = FP4's ±0.5; 7 smallest FP8
values are FP16-subnormals). Never build with denormal-flush flags for these
kernels; if the benchmark reports flushed subnormals, fix flags (consult
suggests `-fgpu-denormal-fp-math-f32=preserve-sign`-family controls).

## 3. Stage plan (execution order, each stage gated)

- **Stage 0 — benchmark gate.** Save `bench_rdna2_fp4_fp8.hip` (full source:
  §7 of this file, also worth committing as `bench/` material). Build with
  `hipcc -O3 --offload-arch=gfx1030 -mwavefrontsize32 bench_rdna2_fp4_fp8.hip`
  (gfx1031/1032 for 6700/6600 class). ACCEPTANCE: unit tests 1–3 all PASS
  bit-exact incl. subnormals; GEMV check max_abs_err ~1e-5 (FP32 add order
  only), rel_L2 vs FP32-X in the ~0.1% band expected of Q8_0 activations;
  cold NVFP4 M=1 within ~75–88% of the measured raw uint4 read peak; hot
  (Infinity Cache) BW well above VRAM peak → proves ALU cost is hidden.
  **STOP and re-derive if anything fails. Post the numbers before proceeding.**
- **Stage 1 — formats.** New `FrozenWeightDtype` values
  (`FROZEN_NVFP4`, `FROZEN_MXFP8`) in `DeviceFrozenGGUFMatrix`; zero-upcast
  loader (bytes stay exactly as on disk); slab layout with align256 strides
  goes through the existing residency planner (K%16==0 / K%32==0 constraints
  asserted per tensor; `HostGGUFLayerWeights` gains NVFP4/MXFP8 GGUF readers).
- **Stage 2 — forward.** NT GEMM kernels (F3+dp4a / F1+fdot2) integrated via
  the existing `mat_for()` layer-view boundary (Phase A/C pattern — zero
  call-site churn), LDS-packed activations, per-32-block scale folding.
- **Stage 3 — backward.** dX = dY·W (NN) via 32×32 LDS tiles: unpack W-tile
  along K (where scales live) with F1/F2, store TRANSPOSED into LDS with +1
  padding (`s_W[32][33]`), run the tile GEMM in fp16-vdot2; dW-LoRA grads in
  FP16/FP32 (never dp4a on dY — gradient dynamic range, see §6 crux 2).
- **Stage 4 — QAT snap.** Final ~20% of steps: forward through
  `Q_NVFP4(W_base + (α/r)·BA)` with straight-through estimator; export snaps
  loss-free onto the E2M1 grid → output GGUF runs on the same Stage-2 kernels.
- **Stage 5 — gates.** New PART(s): NVFP4/MXFP8 quant-format round-trip +
  finite-difference gradient gates for the new backward paths; extend
  MERGE-CHECKLIST with the standing-regression rows for the new dtypes and
  the denormal-flags trap. Full suite green before any commit lands.

## 4. Hard constraints (repo rules — unchanged)

Single file, dual compile (HIP + host-stub; host path may stub the FP4/FP8
kernels CPU-side for bit-diff). Suite staging instances stay untouched
(regression oracle). Keep the v1.5.2–v1.5.4 memory engine: one persistent
slab + align256 offsets, no per-batch churn, no managed in the training path,
no `hipHostRegister`, hipMemsetAsync only, size_t offsets, resident-first
with streaming fallback, sync-default execution (dual-stream stays opt-in).
Note: machine now runs a **downgraded ROCm** (was 10.1.0; the libamdhip64
misaligned-YMM defect motivated `../rocm10-defect-kit/` — re-run its probe
after the downgrade; the formulas here are pure ISA and ROCm-version-
independent, but rebuild everything and re-baseline the suite).

## 5. Trainer-mode reality check (from the consult, numbers theirs)

| mode | verdict on RX 6000 16 GB | VRAM | speed |
|---|---|---|---|
| QLoRA on native NVFP4/MXFP8 | **build first — biggest lever** | base 4/8-bit + ~100–300 MB adapters/AdamW | ~2–3× FP32 |
| QAT-LoRA + STE snap | gold standard when the output must be a clean NVFP4 GGUF | same | ≈ QLoRA |
| full FP4/FP8 fine-tune | only 1B–3B models (or CPU-AdamW offload) | 12–16 B/param master+AdamW | compute-bound, NVFP4 saves nothing |

Why full FT fails without FP32 master weights: typical gradient steps
(10⁻⁵–10⁻³) are far below one E2M1 step (0.5 × block scale) — training
starves. Even NVIDIA's NVFP4 QAT pipeline never updates 4-bit weights
directly.

Three cruxes moving decode GEMV → training GEMM: (1) **transpose trap** —
dX reduces along N, across scale blocks → tiled LDS unpack-and-transpose;
(2) **forward may dp4a, backward wants fp16-vdot2** with dynamic loss
scaling (~35–42 TFLOPS on RX 6800/6900 XT); (3) **STE-QAT snap** (§3
Stage 4). Bonus for looped MoE: shared vs per-pass LoRA adapters
(A_p, B_p, p∈{1,2,3}) — per-pass = more capacity, still tiny VRAM.

## 6. Expected Stage-0 numbers (consult's targets for RX 6800-class)

- Cold (128-expert pool rotation, 365 MiB NVFP4 / 675 MiB MXFPB — defeats the
  128 MiB Infinity Cache): NVFP4 M=1 ≈ 55–68 µs (75–88% of real uint4 read
  peak); NVFP4 M=4 ≈ 17–21 µs/token; MXFP8 similar band.
- Hot (Infinity Cache): BW above raw VRAM peak (700–1100+ GB/s effective) —
  the proof that F1/F3 cost ~0 ALU.

## 7. ORIGINAL CONSULT — verbatim source (unedited, authoritative spec)

> The text below is the complete conversation this goal was saved from.
> It is the specification; §0–§6 above is only its index.

### Consult part 1 — the three formulas

du bist ja sehr kreativ und weißt viel. gibt es eine formel um fp4 oder fp8
instructionen in code paths to zu umleiten dass diese gelesen werden können
wie fp16 oder dp4a ohne emulation? fast gleiche performance ohne ständiges
hin und her konvertieren?

Ja – genau dafür gibt es drei extrem elegante Bit-Identitäten, mit denen du
FP8 (E4M3) und FP4 (NVFP4 / E2M1) auf RDNA2 ohne Software-Emulation, ohne
Speicher-Lookup-Tables und ohne Branches direkt in die nativen
`v_dot2_f32_f16`- und dp4a (`v_dot4_i32_i8`)-Pipelines fütterst.

Der Grund, warum du damit im Decode fast 100 % native Performance bekommst:
Deine RX 6000 ist beim Decode brutal speicherbandbreiten-limitiert
(~512 GB/s vs. ~40 TFLOPS FP16 / ~80 TOPS dp4a). Pro geladenem Byte stehen
dir 40–70 freie VALU-Takte zur Verfügung – 1,5 bis 2 Ein-Takt-Bit-Ops pro
Gewicht verschwinden komplett im Schatten der VRAM-Latenz.

**Formel 1: FP8 (E4M3 / MXFP8) → bit-exaktes FP16 in 4 Takten (× 2^-8-Invariante)**

Vergleiche das Bit-Layout von FP8 E4M3 (1 Sign | 4 Exp (Bias 7) | 3 Mantissa)
mit FP16 (1 Sign | 5 Exp (Bias 15) | 10 Mantissa):

Wenn du das Sign-Bit an Bit 15 lässt und die übrigen 7 Bits (Exp + Mantissa)
einfach um 7 Bit nach links (auf Bit 13..7, mit 0 an Bit 14) schiebst,
passiert etwas mathematisch Perfektes:

- Jede normale FP8-Zahl: 2^(e−7)·(1+m/8) wird zu 2^(e−15)·(1+m/8) = 2⁻⁸×FP8
- Jede subnormale FP8-Zahl (e = 0): 2⁻⁶·(m/8) wird zu 2⁻¹⁴·(m/8) = 2⁻⁸×FP8
- Null (±0.0): bleibt exakt ±0.0

Das Ergebnis ist für alle 254 numerischen FP8-Werte (inkl. Subnormals!)
bit-exakt um genau 2⁻⁸ = 1/256 skaliert. Du konvertierst also nie zurück –
sondern faltest einmal am Ende des 32er-Blocks × 256 kostenlos in den
MXFP8-ue8m0-Exponenten ((ue8m0 + 8) << 23)!

RDNA2-Code (2 FP8-Gewichte → __half2 für v_dot2_f32_f16 in 4 Takten):

```cpp
// raw4 hält 4x FP8-E4M3-Gewichte (b3 b2 b1 b0).
// 1) 2 Bytes mit Null-Lücken platzieren via 1-Takt-Befehl v_perm_b32 -> [b1, 0x00, b0, 0x00]
// 2) Sign bleibt an Bit 15/31, E+M wandern 1 Bit nach rechts auf Bit 13..7 / 29..23:
__device__ __forceinline__ __half2 fp8_lo2_to_half2_scaled(uint32_t raw4) {
    const uint32_t u  = __builtin_amdgcn_perm(0u, raw4, 0x01040004u); // 1 Takt
    const uint32_t h2 = (u & 0x80008000u) | ((u >> 1) & 0x3F803F80u); // 3 Takte
    return *reinterpret_cast<const __half2 *>(&h2);
}
// Für die oberen beiden Bytes b3, b2 einfach Selector 0x03040204u nehmen!
// Und der MXFP8 ue8m0-Blockscale schluckt das * 256.0f komplett kostenlos:
__device__ __forceinline__ float decode_mxfp8_scale_x256(uint8_t ue8m0) {
    return __uint_as_float(static_cast<uint32_t>(ue8m0 + 8u) << 23); // 2 Takte
}
// Inner Loop (akkumuliert direkt in FP32, kein FP16-Underflow!):
// acc = __builtin_amdgcn_fdot2(fp8_lo2_to_half2_scaled(raw4), x_h2, acc, false);
```

**Formel 2: FP4 (NVFP4 / E2M1) → bit-exaktes FP16 in ~2 Takten/Gewicht (× 2^-14-Invariante)**

Dieselbe Exponent-Geometrie funktioniert exakt genauso für NVFP4
(1 Sign | 2 Exp (Bias 1) | 1 Mantissa):

Schiebe Sign auf Bit 15 (<< 12) und E2M1 auf Bits 11..9 (<< 9):

- 001 (FP4-Subnormal 0.5) → 0x0200 (FP16-Subnormal 2⁻¹⁴×0.5)
- 010 (1.0) → 0x0400 (2⁻¹⁴×1.0) ... bis 111 (6.0) → 0x0E00 (2⁻¹⁴×6.0)

Alle 16 Werte von NVFP4 werden ohne eine einzige Tabelle bit-exakt auf
2⁻¹⁴×FP4 abgebildet. Und der Clou bei NVFP4: Die 16er-Block-Scales sind
selbst FP8 E4M3! Decodierst du sie mit Formel 1 (× 2⁻⁸), ergibt sich
insgesamt nur ein konstanter Faktor 2⁻¹⁴·2⁻⁸ = 2⁻²² – den faltest du einmal
beim Laden in den Per-Expert-Global-Scale (global_scale *= 4194304.0f).

```cpp
// Pre-pack beim Laden (0 Extra-Bytes): w0 in Bit 3..0, w1 in Bit 19..16, w2 in 7..4, w3 in 23..20 ...
// 8 NVFP4-Gewichte in 1x uint32_t -> 4x __half2 in insgesamt 15 Ein-Takt-Ops (1,88 Takte/Gewicht!):
__device__ __forceinline__ __half2 nvfp4_pair0_to_half2(uint32_t raw8) {
    const uint32_t h2 = ((raw8 & 0x00080008u) << 12) | ((raw8 & 0x00070007u) << 9);
    return *reinterpret_cast<const __half2 *>(&h2);
}
__device__ __forceinline__ __half2 nvfp4_pair1_to_half2(uint32_t raw8) {
    const uint32_t h2 = ((raw8 & 0x00800080u) << 8)  | ((raw8 & 0x00700070u) << 5);
    return *reinterpret_cast<const __half2 *>(&h2);
}
__device__ __forceinline__ __half2 nvfp4_pair2_to_half2(uint32_t raw8) {
    const uint32_t h2 = ((raw8 & 0x08000800u) << 4)  | ((raw8 & 0x07000700u) << 1);
    return *reinterpret_cast<const __half2 *>(&h2);
}
__device__ __forceinline__ __half2 nvfp4_pair3_to_half2(uint32_t raw8) {
    const uint32_t h2 =  (raw8 & 0x80008000u)        | ((raw8 & 0x70007000u) >> 3);
    return *reinterpret_cast<const __half2 *>(&h2);
}
```

Ein wichtiger Haken bei Formel 1 & 2 (Denormals!): 0x0200 (FP4 ±0.5) und die
7 kleinsten FP8-Werte sind FP16-Subnormals. Auf RDNA2-HIP sind FP16-Denormals
standardmäßig aktiv (werden also korrekt erhalten) – aber niemals mit
Compiler-Flags bauen, die FP16-Denormals auf Null flushen (sonst verschwindet
jedes ±0.5!). Unter Vulkan zwingend SPV_KHR_float_controls (DenormPreserve
für FP16) setzen.

**Formel 3: FP4 (NVFP4) → exaktes dp4a (v_dot4_i32_i8) rein in Registern (mein Favorit für RDNA2!)**

Wenn du weder Denormal-Risiko noch FP16-Limit willst und die vollen 4×-INT8-TOPS
(dp4a) deiner RX 6000 nutzen willst, hilft eine noch simplere Eigenschaft von NVFP4:

Die 16 Werte von E2M1 sind ±{0, 0.5, 1, 1.5, 2, 3, 4, 6}. Multipliziert mit 2
ist jeder einzelne FP4-Wert eine exakte int8-Ganzzahl: ±{0, 1, 2, 3, 4, 6, 8, 12}.

Und weil 8 Bytes exakt in zwei 32-Bit-Register passen, macht RDNA2s
`v_perm_b32` daraus eine 1-Takt-Hardware-Lookup-Table rein in SGPRs
(0 LDS, 0 L0-Cache, 0 Speicherzugriffe, inklusive -0.0 → 0!):

```cpp
// Wandelt 4 NVFP4-Nibbles (in den Low-Nibbles der 4 Bytes von raw) in 4x int8 -> direkt für sdot4!
// Kosten: 6 Ein-Takt-VALU-Ops für 4 Gewichte = 1,5 Takte/Gewicht, ZERO Memory-LUT!
__device__ __forceinline__ int32_t nvfp4_lo4_to_i8x4_x2(uint32_t raw) {
    const uint32_t mag =  raw       & 0x07070707u; // 4x Betrag 0..7
    const uint32_t sgn = (raw >> 3) & 0x01010101u; // 4x Vorzeichen 0 oder 1

    // Register-LUT via 1-Takt v_perm_b32:
    //   pos: { 0,  1,  2,  3} und { 4,  6,  8, 12}
    //   neg: { 0, -1, -2, -3} und {-4, -6, -8,-12}  (0x00 für -0.0 -> kein Carry-Bug!)
    const uint32_t pos = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, mag);
    const uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, mag);
    const uint32_t msk = __builtin_amdgcn_perm(0x00000000u, 0x0000FF00u, sgn); // 0->0x00, 1->0xFF

    // Kompiliert auf RDNA2 zu einem einzigen v_bfi_b32(msk, neg, pos):
    return static_cast<int32_t>((neg & msk) | (pos & ~msk));
}

// Verwendung im Inner-Loop (16er NVFP4-Block = 4x sdot4, danach * 0.5f in den Block-Scale falten):
// int32_t dot = __builtin_amdgcn_sdot4(nvfp4_lo4_to_i8x4_x2(raw), x_q8_0, 0, false);
// dot         = __builtin_amdgcn_sdot4(nvfp4_lo4_to_i8x4_x2(raw >> 4), x_q8_1, dot, false);
```

(Und warum geht derselbe dp4a-Trick nicht für FP8 E4M3? Weil FP8 E4M3 einen
Dynamikbereich von ~230.000 : 1 hat (0.002 bis 448), ein 8-Bit-Integer aber
nur 127 : 1. Deshalb die saubere Arbeitsteilung: FP4 → dp4a (Formel 3) und
FP8 → v_dot2_f32_f16 (Formel 1)!)

**Realistische Performance-Einschätzung auf deiner RX 6000**

| Workload | FP4 via Formel 3 (v_perm_b32 + dp4a) | FP8 via Formel 1 (Bit-Shift + fdot2) | Warum? |
|---|---|---|---|
| Decode (M = 1..4, inkl. DSpark) | ~95–100 % von nativer Hardware (voll am VRAM-Limit) | ~95–100 % von nativer Hardware (voll am VRAM-Limit) | 1,5–2 VALU-Takte/Gewicht werden komplett hinter dem VRAM-Fetch versteckt |
| Prefill (Tiled GEMM, M >= 64) | ~85–95 % von reinem INT8-dp4a (4× FP32-Peak) | ~85–95 % von reinem FP16-fdot2 (2× FP32-Peak) | In einer 32×32-Tile-GEMM entpackst du den Gewichts-Tile 1× ins LDS/Register und verwendest ihn für alle 32–64 Tokens wieder → Entpack-Kosten fallen auf unter 5 %! |

Das Spannende für dich bei Inkling 2 Mini: Mit Formel 3 (NVFP4 → dp4a) für
Layer 0–19 und Formel 1 (MXFP8 → FP16) für Layer 20–23 könntest du auf deiner
RX 6000 theoretisch sogar den originalen Thinking-Machines-Checkpoint (bzw.
das Basalt-Pack) bit-exakt ohne Requantisierung fahren – im Decode praktisch
genauso schnell wie IQ4_NL, aber mit KLD 0.003 statt 0.010! Für dein 16-GB-VRAM
Budget inklusive 100K+ Kontext bleibt UD-IQ3_XXS wegen der 11,66 GB
Gesamtgröße trotzdem kompakter – aber die beiden Formeln gehören definitiv in
deine RDNA2-Toolbox, weil immer mehr neue Modelle (Inkling 2, Qwen3.8,
Nemotron 3.5) nativ als NVFP4 + MXFP8 erscheinen.

Soll ich dir den kompletten RDNA2-NVFP4-dp4a-GEMV-Kernel (inkl. E4M3-Blockscale
über Formel 1 + Per-Expert-Scale) als Drop-in-Benchmark für deine RX 6000
zusammenschreiben?

Ja.

### Consult part 2 — the benchmark (Stage-0 gate source)

Schreib mir einen vollständigen, eigenständigen HIP-Microbenchmark für RDNA2
Wave32, der Formel 3 (NVFP4 via v_perm_b32 + sdot4) und Formel 1 (FP8 E4M3
Block-Scale) verifiziert und die echte GB/s-Auslastung auf meiner RX 6000 misst.

Speichere den Code als `bench_rdna2_fp4_fp8.hip`. Die Datei braucht keinerlei
externe Bibliotheken und führt drei Prüfungen auf deiner RX 6000 aus:

1. Bit-exakter GPU-Unit-Test für alle 16 NVFP4-Codes (Formel 3 via
   v_perm_b32) und alle 254 endlichen FP8-E4M3-Codes inkl. Subnormals
   (Formel 1 – erkennt sofort, falls Treiber/Compiler FP16-Denormals falsch
   flushen).
2. End-to-End-GEMV-Verifikation auf
   Inkling-2-Mini-gate_up-Dimension (8 Experts × 2304 × 2304) gegen eine
   CPU-Referenz – ohne Nibble-Umordnung der NVFP4-Gewichte
   (Standard-Safetensors-/GGUF-Layout, durch Even/Odd-Packen von x_q8 im
   Aktivierungs-Quantizer).
3. Echter Bandbreiten-Benchmark (Cold VRAM vs. Hot Infinity Cache): Da RDNA2
   bis zu 128 MiB Infinity Cache hat, allokiert der Test einen vollen
   128-Expert-Pool (~365 MiB NVFP4 / ~675 MiB MXFP8) und rotiert durch die
   Experten, um die echte VRAM-Auslastung gegen eine rohe uint4-Read-Baseline
   für M = 1 (Decode) und M = 4 (DSpark) zu messen.

Kompilieren & Ausführen:

```bash
# RX 6800 / 6800 XT / 6900 XT / 6950 XT -> gfx1030
# RX 6700 XT / 6750 XT                  -> gfx1031
# RX 6600 / 6600 XT / 6650 XT           -> gfx1032
hipcc -O3 --offload-arch=gfx1030 -mwavefrontsize32 bench_rdna2_fp4_fp8.hip -o bench_rdna2_fp4_fp8
./bench_rdna2_fp4_fp8
```

```cpp
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#define HIP_CHECK(call)                                                                     \
    do {                                                                                    \
        hipError_t err__ = (call);                                                          \
        if (err__ != hipSuccess) {                                                          \
            std::fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__,               \
                         hipGetErrorString(err__));                                         \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

using f16x2 = _Float16 __attribute__((ext_vector_type(2)));

// Inkling 2 Mini MoE gate_up Dimensionen (128 Experts/Layer, 8 aktiv)
static constexpr int N_EXPERTS_POOL = 128;
static constexpr int ACTIVE_E       = 8;
static constexpr int N_ROWS         = 2304;
static constexpr int K_DIM          = 2304; // 9 * 256 (NVFP4) und 18 * 128 (MXFP8) exakt!

// ============================================================================
// FORMEL 1: FP8 (E4M3) -> bit-exaktes FP16 * 2^-8 (inkl. aller Subnormals)
// ============================================================================
__device__ __forceinline__ f16x2 u32_to_f16x2(uint32_t u) {
    union { uint32_t i; f16x2 v; } cvt;
    cvt.i = u;
    return cvt.v;
}

__device__ __forceinline__ float u16_to_f32_from_f16(uint16_t u) {
    union { uint16_t i; _Float16 h; } cvt;
    cvt.i = u;
    return static_cast<float>(cvt.h);
}

// 2 FP8-Bytes (b0, b1) -> f16x2 * 2^-8 in 4 Takten (v_perm_b32 + Bit-Ops)
__device__ __forceinline__ f16x2 fp8_lo2_to_f16x2_x2m8(uint32_t raw4) {
    const uint32_t u  = __builtin_amdgcn_perm(0u, raw4, 0x01040004u);
    const uint32_t h2 = (u & 0x80008000u) | ((u >> 1) & 0x3F803F80u);
    return u32_to_f16x2(h2);
}

// 2 FP8-Bytes (b2, b3) -> f16x2 * 2^-8 in 4 Takten
__device__ __forceinline__ f16x2 fp8_hi2_to_f16x2_x2m8(uint32_t raw4) {
    const uint32_t u  = __builtin_amdgcn_perm(0u, raw4, 0x03040204u);
    const uint32_t h2 = (u & 0x80008000u) | ((u >> 1) & 0x3F803F80u);
    return u32_to_f16x2(h2);
}

// Einzelner NVFP4 E4M3-Block-Scale -> FP32 * 2^-8 in 3 Takten
__device__ __forceinline__ float fp8_e4m3_to_f32_x2m8(uint8_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 8;
    const uint16_t h = static_cast<uint16_t>((u & 0x8000u) | ((u >> 1) & 0x3F80u));
    return u16_to_f32_from_f16(h);
}

// MXFP8 ue8m0-Scale (2^(e-127)) mit kostenlos eingefaltetem * 256 (fuer ue8m0 <= 246)
__device__ __forceinline__ float decode_mxfp8_scale_x256(uint8_t ue8m0) {
    return __uint_as_float(static_cast<uint32_t>(ue8m0 + 8u) << 23);
}

// ============================================================================
// FORMEL 3: NVFP4 (E2M1) -> bit-exaktes int8x4 * 2 rein in Registern (v_perm_b32)
// ============================================================================
__device__ __forceinline__ int32_t nvfp4_lo4_to_i8x4_x2(uint32_t raw) {
    const uint32_t mag =  raw       & 0x07070707u; // 4x Betrag 0..7
    const uint32_t sgn = (raw >> 3) & 0x01010101u; // 4x Vorzeichen 0/1

    // 1-Takt-Register-LUT via v_perm_b32 (0 LDS, 0 L0-Cache, -0.0 -> 0x00)
    const uint32_t pos = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, mag);
    const uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, mag);
    const uint32_t msk = __builtin_amdgcn_perm(0x00000000u, 0x0000FF00u, sgn);

    return static_cast<int32_t>((neg & msk) | (pos & ~msk)); // v_bfi_b32
}

// ============================================================================
// STAGE 1: Exhaustiver GPU-Unit-Test fuer Formel 1 & Formel 3
// ============================================================================
__global__ void verify_formulas_kernel(
    int8_t * out_e2m1_x2,   // [16]
    float  * out_e4m3_f32,  // [256] ueber fp8_e4m3_to_f32_x2m8
    float  * out_e4m3_h2)   // [256] ueber fp8_lo2/hi2_to_f16x2_x2m8
{
    const int tid = threadIdx.x;
    if (tid < 4) {
        const uint32_t b0 = static_cast<uint32_t>(tid * 4 + 0);
        const uint32_t b1 = static_cast<uint32_t>(tid * 4 + 1);
        const uint32_t b2 = static_cast<uint32_t>(tid * 4 + 2);
        const uint32_t b3 = static_cast<uint32_t>(tid * 4 + 3);
        const uint32_t raw = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        const int32_t  res = nvfp4_lo4_to_i8x4_x2(raw);
        out_e2m1_x2[tid * 4 + 0] = static_cast<int8_t>(res & 0xFF);
        out_e2m1_x2[tid * 4 + 1] = static_cast<int8_t>((res >> 8) & 0xFF);
        out_e2m1_x2[tid * 4 + 2] = static_cast<int8_t>((res >> 16) & 0xFF);
        out_e2m1_x2[tid * 4 + 3] = static_cast<int8_t>((res >> 24) & 0xFF);
    }
    if (tid < 256) {
        out_e4m3_f32[tid] = fp8_e4m3_to_f32_x2m8(static_cast<uint8_t>(tid));
    }
    if (tid < 64) {
        const uint32_t base = static_cast<uint32_t>(tid * 4);
        const uint32_t raw4 = (base + 0) | ((base + 1) << 8) | ((base + 2) << 16) | ((base + 3) << 24);
        const f16x2 lo = fp8_lo2_to_f16x2_x2m8(raw4);
        const f16x2 hi = fp8_hi2_to_f16x2_x2m8(raw4);
        out_e4m3_h2[base + 0] = static_cast<float>(lo[0]);
        out_e4m3_h2[base + 1] = static_cast<float>(lo[1]);
        out_e4m3_h2[base + 2] = static_cast<float>(hi[0]);
        out_e4m3_h2[base + 3] = static_cast<float>(hi[1]);
    }
}

// ============================================================================
// KERNEL A: NVFP4 (Formel 3 + dp4a) mit E4M3-Blockscale (Formel 1)
// Grid: ((N_ROWS + 7) / 8, ACTIVE_E), Block: 256 (8 Wave32s, 1 Wave32/Zeile)
// Standard-NVFP4-Gewichts-Layout (0 Repack!): Byte i = (w[2i+1] << 4) | w[2i]
// ============================================================================
template <int M>
__launch_bounds__(256, 2)
__global__ void nvfp4_dp4a_gemv_rdna2(
    const uint32_t * __restrict__ W_u32,         // [POOL, N_ROWS, K/8]  (288 u32/Zeile)
    const uint8_t  * __restrict__ S_e4m3,        // [POOL, N_ROWS, K/16] (144 u8/Zeile)
    const float    * __restrict__ G_scale_x128,  // [POOL] global_scale * 128.0f
    const int32_t  * __restrict__ X_even,        // [M, K/8] int8x4: [x0,x2,x4,x6]
    const int32_t  * __restrict__ X_odd,         // [M, K/8] int8x4: [x1,x3,x5,x7]
    const float    * __restrict__ X_d,           // [M, K/32] Q8_0 Block-Scales
    float          * __restrict__ Y_out,         // [ACTIVE_E, M, N_ROWS]
    const int                     expert_base)
{
    constexpr int K8  = K_DIM / 8;   // 288
    constexpr int K16 = K_DIM / 16;  // 144
    constexpr int K32 = K_DIM / 32;  // 72
    constexpr int STEPS = K8 / 32;   // 9 exakte Wave32-Schritte

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = blockIdx.x * 8 + wave_id;
    const int exp_slot = blockIdx.y;
    const int e       = (expert_base + exp_slot) % N_EXPERTS_POOL;

    // Aktivierung bankkonfliktfrei ins LDS (bei M=4 nur ~10,1 KiB)
    __shared__ int32_t s_xe[M * K8];
    __shared__ int32_t s_xo[M * K8];
    __shared__ float   s_xd[M * K32];

    for (int i = tid; i < M * K8; i += 256) {
        s_xe[i] = X_even[i];
        s_xo[i] = X_odd[i];
    }
    for (int i = tid; i < M * K32; i += 256) {
        s_xd[i] = X_d[i];
    }
    __syncthreads();

    if (row >= N_ROWS) return;

    const size_t row_idx = static_cast<size_t>(e) * N_ROWS + row;
    const uint32_t * __restrict__ w_row = W_u32  + row_idx * K8;
    const uint8_t  * __restrict__ s_row = S_e4m3 + row_idx * K16;
    const float g_scale = G_scale_x128[e];

    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    #pragma unroll 3
    for (int s = 0; s < STEPS; ++s) {
        const int grp8  = s * 32 + lane;    // 0..287 -> 128-Byte-coalesced Load!
        const int blk16 = grp8 >> 1;        // 0..143 (2 Nachbar-Lanes teilen 1 E4M3-Scale)
        const int blk32 = grp8 >> 2;        // 0..71  (4 Nachbar-Lanes teilen 1 Q8_0-Scale)

        const uint32_t raw8  = w_row[grp8];
        const float    s_blk = fp8_e4m3_to_f32_x2m8(s_row[blk16]);

        const int32_t w_even = nvfp4_lo4_to_i8x4_x2(raw8);
        const int32_t w_odd  = nvfp4_lo4_to_i8x4_x2(raw8 >> 4);

        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const int32_t xe = s_xe[m * K8  + grp8];
            const int32_t xo = s_xo[m * K8  + grp8];
            const float   xd = s_xd[m * K32 + blk32];

            int32_t dot = __builtin_amdgcn_sdot4(w_even, xe, 0,   false);
            dot         = __builtin_amdgcn_sdot4(w_odd,  xo, dot, false);
            acc[m]      = fmaf(static_cast<float>(dot), s_blk * xd, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor(v, off, 32);
        }
        if (lane == 0) {
            Y_out[(exp_slot * M + m) * N_ROWS + row] = v * g_scale;
        }
    }
}

// ============================================================================
// KERNEL B (Bonus Layer 20-23): MXFP8 E4M3 (Formel 1 + v_dot2_f32_f16)
// ============================================================================
template <int M>
__launch_bounds__(256, 2)
__global__ void mxfp8_fdot2_gemv_rdna2(
    const uint32_t * __restrict__ W_fp8_u32,  // [POOL, N_ROWS, K/4]  (576 u32/Zeile)
    const uint8_t  * __restrict__ S_ue8m0,    // [POOL, N_ROWS, K/32] (72 u8/Zeile)
    const f16x2    * __restrict__ X_lo,       // [M, K/4] {x[4i+0], x[4i+1]}
    const f16x2    * __restrict__ X_hi,       // [M, K/4] {x[4i+2], x[4i+3]}
    float          * __restrict__ Y_out,      // [ACTIVE_E, M, N_ROWS]
    const int                     expert_base)
{
    constexpr int K4    = K_DIM / 4;  // 576
    constexpr int K32   = K_DIM / 32; // 72
    constexpr int STEPS = K4 / 32;    // 18 exakte Wave32-Schritte

    const int tid      = threadIdx.x;
    const int wave_id  = tid >> 5;
    const int lane     = tid & 31;
    const int row      = blockIdx.x * 8 + wave_id;
    const int exp_slot = blockIdx.y;
    const int e        = (expert_base + exp_slot) % N_EXPERTS_POOL;

    __shared__ f16x2 s_xlo[M * K4];
    __shared__ f16x2 s_xhi[M * K4];

    for (int i = tid; i < M * K4; i += 256) {
        s_xlo[i] = X_lo[i];
        s_xhi[i] = X_hi[i];
    }
    __syncthreads();

    if (row >= N_ROWS) return;

    const size_t row_idx = static_cast<size_t>(e) * N_ROWS + row;
    const uint32_t * __restrict__ w_row = W_fp8_u32 + row_idx * K4;
    const uint8_t  * __restrict__ s_row = S_ue8m0   + row_idx * K32;

    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    #pragma unroll 6
    for (int s = 0; s < STEPS; ++s) {
        const int idx4  = s * 32 + lane; // 0..575 -> 128-Byte-coalesced Load!
        const int blk32 = idx4 >> 3;     // 0..71  (8 Nachbar-Lanes teilen 1 ue8m0-Scale)

        const uint32_t raw4  = w_row[idx4];
        const f16x2    w_lo  = fp8_lo2_to_f16x2_x2m8(raw4);
        const f16x2    w_hi  = fp8_hi2_to_f16x2_x2m8(raw4);
        const float    scale = decode_mxfp8_scale_x256(s_row[blk32]);

        #pragma unroll
        for (int m = 0; m < M; ++m) {
            float sub = __builtin_amdgcn_fdot2(w_lo, s_xlo[m * K4 + idx4], 0.0f, false);
            sub       = __builtin_amdgcn_fdot2(w_hi, s_xhi[m * K4 + idx4], sub,  false);
            acc[m]    = fmaf(sub, scale, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor(v, off, 32);
        }
        if (lane == 0) {
            Y_out[(exp_slot * M + m) * N_ROWS + row] = v;
        }
    }
}

// ============================================================================
// Rohe VRAM-Read-Baseline (256 MiB uint4 Stream) zum echten %Peak-Vergleich
// ============================================================================
__global__ void vram_read_baseline_kernel(
    const uint4 * __restrict__ buf,
    size_t n_u4,
    uint32_t * __restrict__ sink)
{
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_u4; i += stride) {
        const uint4 v = buf[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xDEADBEEFu) *sink = acc;
}

// ============================================================================
// CPU-Referenz-Decoder & Hilfsfunktionen
// ============================================================================
static float cpu_decode_e2m1(uint8_t nib) {
    static constexpr float LUT[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = LUT[nib & 7u];
    return (nib & 8u) ? -v : v;
}

static float cpu_decode_e4m3(uint8_t b) {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const int   exp  = (b >> 3) & 0x0F;
    const int   man  = b & 0x07;
    if (exp == 0) return sign * std::ldexp(static_cast<float>(man) / 8.0f, -6);
    if (exp == 15 && man == 7) return std::numeric_limits<float>::quiet_NaN();
    return sign * std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
}

static uint32_t pack_i8x4(int8_t a, int8_t b, int8_t c, int8_t d) {
    return  static_cast<uint32_t>(static_cast<uint8_t>(a))        |
           (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8)  |
           (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

template <typename Fn>
static float measure_avg_us(Fn && fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn(i);
    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t t0, t1;
    HIP_CHECK(hipEventCreate(&t0));
    HIP_CHECK(hipEventCreate(&t1));
    HIP_CHECK(hipEventRecord(t0, 0));
    for (int i = 0; i < iters; ++i) fn(i);
    HIP_CHECK(hipEventRecord(t1, 0));
    HIP_CHECK(hipEventSynchronize(t1));

    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, t0, t1));
    HIP_CHECK(hipEventDestroy(t0));
    HIP_CHECK(hipEventDestroy(t1));
    return (ms * 1000.0f) / static_cast<float>(iters);
}

int main() {
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("=== RDNA2 FP4/FP8 Zero-LUT Benchmark ===\n");
    std::printf("GPU: %s (%s), CUs: %d, WaveSize: %d, VRAM: %.1f GiB\n\n",
                prop.name, prop.gcnArchName, prop.multiProcessorCount,
                prop.warpSize, prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    // ------------------------------------------------------------------------
    // 1. Exhaustiver Formel-1 & Formel-3 Unit-Test auf der GPU
    // ------------------------------------------------------------------------
    int8_t *d_e2m1 = nullptr;
    float  *d_e4m3_f32 = nullptr, *d_e4m3_h2 = nullptr;
    HIP_CHECK(hipMalloc(&d_e2m1, 16));
    HIP_CHECK(hipMalloc(&d_e4m3_f32, 256 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_e4m3_h2,  256 * sizeof(float)));

    verify_formulas_kernel<<<1, 256>>>(d_e2m1, d_e4m3_f32, d_e4m3_h2);
    HIP_CHECK(hipDeviceSynchronize());

    int8_t h_e2m1[16];
    float  h_e4m3_f32[256], h_e4m3_h2[256];
    HIP_CHECK(hipMemcpy(h_e2m1,     d_e2m1,     16,                  hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_e4m3_f32, d_e4m3_f32, 256 * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_e4m3_h2,  d_e4m3_h2,  256 * sizeof(float), hipMemcpyDeviceToHost));

    int err_f3 = 0, err_f1_scalar = 0, err_f1_h2 = 0, err_denorm = 0;
    for (int i = 0; i < 16; ++i) {
        const int ref = static_cast<int>(std::lrintf(cpu_decode_e2m1(static_cast<uint8_t>(i)) * 2.0f));
        if (static_cast<int>(h_e2m1[i]) != ref) {
            err_f3++;
            std::printf("  [FEHLER F3] nib=%d got=%d ref=%d\n", i, (int)h_e2m1[i], ref);
        }
    }
    for (int i = 0; i < 256; ++i) {
        if (i == 0x7F || i == 0xFF) continue; // E4M3 NaN
        const float ref = cpu_decode_e4m3(static_cast<uint8_t>(i)) * (1.0f / 256.0f);
        if (h_e4m3_f32[i] != ref) {
            err_f1_scalar++;
            if ((i & 0x78) == 0 && (i & 0x07) != 0) err_denorm++;
        }
        if (h_e4m3_h2[i] != ref) {
            err_f1_h2++;
        }
    }
    std::printf("[Unit-Test 1] Formel 3 (alle 16 NVFP4 E2M1 -> int8*2):    %s (Fehler: %d)\n",
                err_f3 == 0 ? "PASS (bit-exakt)" : "FAIL", err_f3);
    std::printf("[Unit-Test 2] Formel 1 (alle 254 FP8 E4M3 -> f32*2^-8):  %s (Fehler: %d, Subnormals: %d)\n",
                err_f1_scalar == 0 ? "PASS (bit-exakt)" : "FAIL", err_f1_scalar, err_denorm);
    std::printf("[Unit-Test 3] Formel 1 (alle 254 FP8 E4M3 -> f16x2):     %s (Fehler: %d)\n",
                err_f1_h2 == 0 ? "PASS (bit-exakt)" : "FAIL", err_f1_h2);
    if (err_denorm > 0) {
        std::printf("  WARNUNG: FP16-Denormals wurden auf 0 geflusht! Compiler-/Driver-Flags pruefen!\n");
    }
    HIP_CHECK(hipFree(d_e2m1));
    HIP_CHECK(hipFree(d_e4m3_f32));
    HIP_CHECK(hipFree(d_e4m3_h2));

    // ------------------------------------------------------------------------
    // 2. Daten fuer 128 Experts (364 MiB NVFP4 + 675 MiB MXFP8 -> sprengt 128 MiB Infinity Cache)
    // ------------------------------------------------------------------------
    std::mt19937 rng(42);
    std::uniform_int_distribution<uint32_t> dist_u32(0, 0xFFFFFFFFu);
    std::uniform_real_distribution<float>   dist_x(-1.5f, 1.5f);

    const size_t nv_w_elems = static_cast<size_t>(N_EXPERTS_POOL) * N_ROWS * (K_DIM / 8);
    const size_t nv_s_elems = static_cast<size_t>(N_EXPERTS_POOL) * N_ROWS * (K_DIM / 16);
    std::vector<uint32_t> h_nv_w(nv_w_elems);
    std::vector<uint8_t>  h_nv_s(nv_s_elems);
    std::vector<float>    h_nv_g(N_EXPERTS_POOL);
    std::vector<float>    h_nv_g_x128(N_EXPERTS_POOL);

    // Nur den ersten Block zufaellig fuellen und fuer schnellen Startup replizieren
    for (size_t i = 0; i < static_cast<size_t>(ACTIVE_E) * N_ROWS * (K_DIM / 8); ++i) {
        h_nv_w[i] = dist_u32(rng);
    }
    for (size_t e = ACTIVE_E; e < N_EXPERTS_POOL; ++e) {
        std::memcpy(h_nv_w.data() + e * N_ROWS * (K_DIM / 8),
                    h_nv_w.data() + (e % ACTIVE_E) * N_ROWS * (K_DIM / 8),
                    N_ROWS * (K_DIM / 8) * sizeof(uint32_t));
    }
    // Positive, realistische E4M3 Block-Scales inkl. Subnormals (0x01..0x48)
    for (size_t i = 0; i < static_cast<size_t>(ACTIVE_E) * N_ROWS * (K_DIM / 16); ++i) {
        h_nv_s[i] = static_cast<uint8_t>(1 + (rng() % 0x48));
    }
    for (size_t e = ACTIVE_E; e < N_EXPERTS_POOL; ++e) {
        std::memcpy(h_nv_s.data() + e * N_ROWS * (K_DIM / 16),
                    h_nv_s.data() + (e % ACTIVE_E) * N_ROWS * (K_DIM / 16),
                    N_ROWS * (K_DIM / 16));
    }
    for (int e = 0; e < N_EXPERTS_POOL; ++e) {
        h_nv_g[e]      = 0.015f + 0.0001f * e;
        h_nv_g_x128[e] = h_nv_g[e] * 128.0f; // 2^7 einmalig beim Laden eingefaltet
    }

    // Aktivierung X fuer M=4 Tokens (FP32 -> Q8_0 even/odd + FP16 lo/hi)
    constexpr int M_MAX = 4;
    std::vector<float>   h_x_f32(M_MAX * K_DIM);
    std::vector<int32_t> h_x_even(M_MAX * (K_DIM / 8));
    std::vector<int32_t> h_x_odd(M_MAX * (K_DIM / 8));
    std::vector<float>   h_x_d(M_MAX * (K_DIM / 32));
    std::vector<f16x2>   h_x_lo(M_MAX * (K_DIM / 4));
    std::vector<f16x2>   h_x_hi(M_MAX * (K_DIM / 4));

    for (float & v : h_x_f32) v = dist_x(rng);
    for (int m = 0; m < M_MAX; ++m) {
        const float * xm = h_x_f32.data() + m * K_DIM;
        for (int b = 0; b < K_DIM / 32; ++b) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(xm[b * 32 + j]));
            const float d     = amax / 127.0f;
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            h_x_d[m * (K_DIM / 32) + b] = d;
            int8_t q[32];
            for (int j = 0; j < 32; ++j) {
                q[j] = static_cast<int8_t>(std::clamp<long>(std::lrintf(xm[b * 32 + j] * inv_d), -127, 127));
            }
            for (int g = 0; g < 4; ++g) {
                const int idx = m * (K_DIM / 8) + b * 4 + g;
                h_x_even[idx] = static_cast<int32_t>(pack_i8x4(q[g*8+0], q[g*8+2], q[g*8+4], q[g*8+6]));
                h_x_odd[idx]  = static_cast<int32_t>(pack_i8x4(q[g*8+1], q[g*8+3], q[g*8+5], q[g*8+7]));
            }
        }
        for (int i = 0; i < K_DIM / 4; ++i) {
            h_x_lo[m * (K_DIM / 4) + i] = f16x2{static_cast<_Float16>(xm[i*4+0]), static_cast<_Float16>(xm[i*4+1])};
            h_x_hi[m * (K_DIM / 4) + i] = f16x2{static_cast<_Float16>(xm[i*4+2]), static_cast<_Float16>(xm[i*4+3])};
        }
    }

    // GPU-Allokation NVFP4
    uint32_t *d_nv_w = nullptr;
    uint8_t  *d_nv_s = nullptr;
    float    *d_nv_g = nullptr, *d_x_d = nullptr, *d_y = nullptr;
    int32_t  *d_x_even = nullptr, *d_x_odd = nullptr;

    HIP_CHECK(hipMalloc(&d_nv_w,   nv_w_elems * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_nv_s,   nv_s_elems * sizeof(uint8_t)));
    HIP_CHECK(hipMalloc(&d_nv_g,   N_EXPERTS_POOL * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_x_even, h_x_even.size() * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_x_odd,  h_x_odd.size()  * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_x_d,    h_x_d.size()    * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_y,      ACTIVE_E * M_MAX * N_ROWS * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_nv_w,   h_nv_w.data(),      nv_w_elems * sizeof(uint32_t),     hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_nv_s,   h_nv_s.data(),      nv_s_elems * sizeof(uint8_t),      hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_nv_g,   h_nv_g_x128.data(), N_EXPERTS_POOL * sizeof(float),    hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_x_even, h_x_even.data(),    h_x_even.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_x_odd,  h_x_odd.data(),     h_x_odd.size()  * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_x_d,    h_x_d.data(),       h_x_d.size()    * sizeof(float),   hipMemcpyHostToDevice));

    // ------------------------------------------------------------------------
    // 3. End-to-End GEMV Genauigkeitspruefung (Expert 0, erste 64 Zeilen)
    // ------------------------------------------------------------------------
    const dim3 grid((N_ROWS + 7) / 8, ACTIVE_E);
    const dim3 block(256);
    nvfp4_dp4a_gemv_rdna2<1><<<grid, block>>>(d_nv_w, d_nv_s, d_nv_g, d_x_even, d_x_odd, d_x_d, d_y, 0);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> h_y_gpu(N_ROWS);
    HIP_CHECK(hipMemcpy(h_y_gpu.data(), d_y, N_ROWS * sizeof(float), hipMemcpyDeviceToHost));

    double max_abs_q8 = 0.0, l2_err_fp32 = 0.0, l2_ref_fp32 = 0.0;
    for (int r = 0; r < 64; ++r) {
        const uint8_t * wb = reinterpret_cast<const uint8_t *>(h_nv_w.data() + static_cast<size_t>(r) * (K_DIM / 8));
        const uint8_t * sb = h_nv_s.data() + static_cast<size_t>(r) * (K_DIM / 16);
        double ref_fp32 = 0.0, ref_q8 = 0.0;
        for (int k = 0; k < K_DIM; ++k) {
            const uint8_t nib = (k & 1) ? (wb[k >> 1] >> 4) : (wb[k >> 1] & 0x0F);
            const double  w   = static_cast<double>(cpu_decode_e2m1(nib)) *
                                static_cast<double>(cpu_decode_e4m3(sb[k >> 4])) * h_nv_g[0];
            ref_fp32 += w * h_x_f32[k];

            const int b32 = k >> 5;
            const double d = h_x_d[b32];
            const double xq = std::clamp<double>(std::rint(h_x_f32[k] / (d > 0.0 ? d : 1.0)), -127.0, 127.0) * d;
            ref_q8 += w * xq;
        }
        max_abs_q8  = std::max(max_abs_q8, std::fabs(static_cast<double>(h_y_gpu[r]) - ref_q8));
        const double diff = static_cast<double>(h_y_gpu[r]) - ref_fp32;
        l2_err_fp32 += diff * diff;
        l2_ref_fp32 += ref_fp32 * ref_fp32;
    }
    const double rel_l2_pct = 100.0 * std::sqrt(l2_err_fp32 / std::max(l2_ref_fp32, 1e-12));
    std::printf("[GEMV Check ] NVFP4*Q8_0 max_abs_err = %.2e (FP32-Rundung), vs FP32-X rel_L2 = %.3f%%\n\n",
                max_abs_q8, rel_l2_pct);

    // ------------------------------------------------------------------------
    // 4. Rohe VRAM-Read-Baseline (256 MiB)
    // ------------------------------------------------------------------------
    const size_t base_bytes = 256ull * 1024 * 1024;
    uint4 *d_base = nullptr;
    uint32_t *d_sink = nullptr;
    HIP_CHECK(hipMalloc(&d_base, base_bytes));
    HIP_CHECK(hipMalloc(&d_sink, sizeof(uint32_t)));
    HIP_CHECK(hipMemset(d_base, 0x5A, base_bytes));

    const float base_us = measure_avg_us([&](int) {
        vram_read_baseline_kernel<<<prop.multiProcessorCount * 8, 256>>>(d_base, base_bytes / sizeof(uint4), d_sink);
    }, 10, 60);
    const double peak_vram_gbs = (static_cast<double>(base_bytes) / 1e9) / (base_us * 1e-6);
    std::printf("=== VRAM-Read-Baseline (256 MiB uint4) ===\n");
    std::printf("  Real messbarer VRAM-Read-Peak: %6.1f GB/s (%.1f us)\n\n", peak_vram_gbs, base_us);
    HIP_CHECK(hipFree(d_base));
    HIP_CHECK(hipFree(d_sink));

    // ------------------------------------------------------------------------
    // 5. NVFP4 dp4a Benchmarks (8 aktive Experts = 23,89 MB Gewichte+Scales)
    // ------------------------------------------------------------------------
    const double nv_bytes = static_cast<double>(ACTIVE_E) * N_ROWS * (K_DIM / 2 + K_DIM / 16);

    auto run_nv_bench = [&](const char * label, auto launch_fn, int m_tokens) {
        const float us = measure_avg_us(launch_fn, 32, 256);
        const double gbs = (nv_bytes / 1e9) / (us * 1e-6);
        std::printf("  %-34s | %6.1f us | %6.1f GB/s | %5.1f%% VRAM-Peak | %.1f us/tok\n",
                    label, us, gbs, 100.0 * gbs / peak_vram_gbs, us / m_tokens);
    };

    std::printf("=== NVFP4 (Formel 3 v_perm_b32 + sdot4, Formel 1 E4M3-Scales) [8x 2304x2304 = %.2f MB] ===\n",
                nv_bytes / 1e6);
    run_nv_bench("NVFP4 M=1 Cold (VRAM, 128E Pool)", [&](int it) {
        nvfp4_dp4a_gemv_rdna2<1><<<grid, block>>>(d_nv_w, d_nv_s, d_nv_g, d_x_even, d_x_odd, d_x_d, d_y, (it * ACTIVE_E) % N_EXPERTS_POOL);
    }, 1);
    run_nv_bench("NVFP4 M=4 Cold (DSpark, 128E Pool)", [&](int it) {
        nvfp4_dp4a_gemv_rdna2<4><<<grid, block>>>(d_nv_w, d_nv_s, d_nv_g, d_x_even, d_x_odd, d_x_d, d_y, (it * ACTIVE_E) % N_EXPERTS_POOL);
    }, 4);
    run_nv_bench("NVFP4 M=1 Hot  (Infinity Cache)", [&](int) {
        nvfp4_dp4a_gemv_rdna2<1><<<grid, block>>>(d_nv_w, d_nv_s, d_nv_g, d_x_even, d_x_odd, d_x_d, d_y, 0);
    }, 1);
    run_nv_bench("NVFP4 M=4 Hot  (DSpark, InfCache)", [&](int) {
        nvfp4_dp4a_gemv_rdna2<4><<<grid, block>>>(d_nv_w, d_nv_s, d_nv_g, d_x_even, d_x_odd, d_x_d, d_y, 0);
    }, 4);

    HIP_CHECK(hipFree(d_nv_w));
    HIP_CHECK(hipFree(d_nv_s));
    HIP_CHECK(hipFree(d_nv_g));

    // ------------------------------------------------------------------------
    // 6. MXFP8 fdot2 Benchmarks (Layer 20-23, 8 aktive Experts = 43,79 MB)
    // ------------------------------------------------------------------------
    const size_t mx_w_elems = static_cast<size_t>(N_EXPERTS_POOL) * N_ROWS * (K_DIM / 4);
    const size_t mx_s_elems = static_cast<size_t>(N_EXPERTS_POOL) * N_ROWS * (K_DIM / 32);
    uint32_t *d_mx_w = nullptr;
    uint8_t  *d_mx_s = nullptr;
    f16x2    *d_x_lo = nullptr, *d_x_hi = nullptr;
    HIP_CHECK(hipMalloc(&d_mx_w, mx_w_elems * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_mx_s, mx_s_elems * sizeof(uint8_t)));
    HIP_CHECK(hipMalloc(&d_x_lo, h_x_lo.size() * sizeof(f16x2)));
    HIP_CHECK(hipMalloc(&d_x_hi, h_x_hi.size() * sizeof(f16x2)));
    HIP_CHECK(hipMemset(d_mx_w, 0x38, mx_w_elems * sizeof(uint32_t))); // E4M3 1.0
    HIP_CHECK(hipMemset(d_mx_s, 127,  mx_s_elems * sizeof(uint8_t)));  // ue8m0 2^0 = 1.0
    HIP_CHECK(hipMemcpy(d_x_lo, h_x_lo.data(), h_x_lo.size() * sizeof(f16x2), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_x_hi, h_x_hi.data(), h_x_hi.size() * sizeof(f16x2), hipMemcpyHostToDevice));

    const double mx_bytes = static_cast<double>(ACTIVE_E) * N_ROWS * (K_DIM + K_DIM / 32);
    auto run_mx_bench = [&](const char * label, auto launch_fn, int m_tokens) {
        const float us = measure_avg_us(launch_fn, 32, 256);
        const double gbs = (mx_bytes / 1e9) / (us * 1e-6);
        std::printf("  %-34s | %6.1f us | %6.1f GB/s | %5.1f%% VRAM-Peak | %.1f us/tok\n",
                    label, us, gbs, 100.0 * gbs / peak_vram_gbs, us / m_tokens);
    };

    std::printf("\n=== MXFP8 (Formel 1 v_perm_b32 + v_dot2_f32_f16) [8x 2304x2304 = %.2f MB] ===\n",
                mx_bytes / 1e6);
    run_mx_bench("MXFP8 M=1 Cold (VRAM, 128E Pool)", [&](int it) {
        mxfp8_fdot2_gemv_rdna2<1><<<grid, block>>>(d_mx_w, d_mx_s, d_x_lo, d_x_hi, d_y, (it * ACTIVE_E) % N_EXPERTS_POOL);
    }, 1);
    run_mx_bench("MXFP8 M=4 Cold (DSpark, 128E Pool)", [&](int it) {
        mxfp8_fdot2_gemv_rdna2<4><<<grid, block>>>(d_mx_w, d_mx_s, d_x_lo, d_x_hi, d_y, (it * ACTIVE_E) % N_EXPERTS_POOL);
    }, 4);
    run_mx_bench("MXFP8 M=1 Hot  (Infinity Cache)", [&](int) {
        mxfp8_fdot2_gemv_rdna2<1><<<grid, block>>>(d_mx_w, d_mx_s, d_x_lo, d_x_hi, d_y, 0);
    }, 1);

    HIP_CHECK(hipFree(d_mx_w));
    HIP_CHECK(hipFree(d_mx_s));
    HIP_CHECK(hipFree(d_x_lo));
    HIP_CHECK(hipFree(d_x_hi));
    HIP_CHECK(hipFree(d_x_even));
    HIP_CHECK(hipFree(d_x_odd));
    HIP_CHECK(hipFree(d_x_d));
    HIP_CHECK(hipFree(d_y));
    return 0;
}
```

Worauf du bei der Ausgabe achten solltest:

- Unit-Tests 1–3: Alle drei müssen PASS (bit-exakt) melden und
  [GEMV Check] eine max_abs_err um ~1e-5 (reine FP32-Additionsreihenfolge)
  zeigen. Falls Subnormals > 0 gemeldet wird, zwinge FP16-Denormals explizit
  über `-fgpu-denormal-fp-math-f32=preserve-sign` / `-munsafe-fp-atomics` aus.
- Realistische Zielwerte (Cold VRAM):
  - RX 6800 / 6900 XT (~440–470 GB/s realer Read-Peak): NVFP4 M=1 Cold sollte
    bei ~55–68 µs (~75–88 % VRAM-Peak) liegen; NVFP4 M=4 Cold (DSpark) nur
    knapp darüber (~65–85 µs → ~17–21 µs pro Token!).
  - RX 6700 XT (~330–350 GB/s realer Read-Peak): NVFP4 M=1 Cold bei ~75–90 µs,
    M=4 bei ~22–28 µs pro Token.
- Hot-Zeile (Infinity Cache): Zeigt dir direkt, ob die ALU-Instruktionen
  (v_perm_b32 + sdot4 bzw. fdot2) wirklich nicht bremsen – liegt Hot deutlich
  über Peak VRAM (z. B. 700–1100+ GB/s), ist der Beweis erbracht, dass die
  beiden Zero-LUT-Formeln auf deiner Karte zu 100 % speicherbandbreiten-
  limitiert sind und null Emulations-Strafe kosten.

Wenn du die Ausgabe von deiner Karte hier reinpostest, sehen wir sofort, ob
noch Luft bei der Occupancy (__launch_bounds__ / 2 Zeilen pro Wave32) ist
oder ob du schon voll am Hardware-Limit klebst.

das wäre natürlich ein traum wenn das aufgeht weil nvidia momentan nvfp4
quants rausbringt die quant aware training sind.

### Consult part 3 — trainer integration (QLoRA / QAT / full-FT reality check)

und diese direkt laufen zu lassen auf meinen forks wäre sehr cool und dann
frage ich mich auch ob ich meinen cpp llm gguf trainer dafür verwenden kann.
und auch modelle direkt trainieren kann die in fp8 oder fp4 oder mxfp8
trainiert worden.

Ja – für QLoRA und QAT-LoRA auf eingefrorenen NVFP4-/MXFP8-Modellen geht das
in deinem C++-GGUF-Trainer extrem gut auf. Für Full-Parameter-Training direkt
in FP4/FP8 gibt es dagegen eine harte mathematische Grenze, an der selbst
NVIDIA auf Blackwell nicht vorbeikommt.

**1. Die drei Trainings-Modi im Realitäts-Check (RX 6000, 16 GB VRAM)**

| Modus in deinem C++-Trainer | Machbarkeit auf RX 6000 | VRAM-Bedarf (z. B. 14B–26B) | Rechen-Geschwindigkeit | Urteil |
|---|---|---|---|---|
| QLoRA auf nativem NVFP4 / MXFP8 (Basis eingefroren, Adapter A,B in FP16/FP32) | Hervorragend | Basis in 4/8-Bit + ~100–300 MB Adapter/AdamW | ~2×–3× schneller als FP32 (über Tiled fdot2 / dp4a) | Sofort bauen – größter Hebel! |
| QAT-LoRA mit STE-Merge (Adapter am Ende sauber in NVFP4 zurückfalten) | Sehr gut | Gleich wie QLoRA + winziger STE-Overhead | Fast identisch zu QLoRA | Goldstandard, wenn du danach wieder eine reine NVFP4-GGUF willst |
| Full Fine-Tuning / Pretraining direkt in NVFP4/FP8 | Nur für sehr kleine Modelle (1B–3B) | 12–16 Byte/Param für FP32 Master-Weights + AdamW (m, v)! | Compute-limitiert (~40 TFLOPS FP16 auf 6800/6900 XT) | NVFP4 spart keinen Optimizer-RAM |

Warum Full-Training ohne FP32-Master-Weights scheitert: Selbst NVIDIAs eigene
NVFP4-QAT-Pipeline aktualisiert niemals direkt die 4-Bit-Gewichte. Ein
typischer Gradient-Schritt liegt bei 10⁻⁵ bis 10⁻³ – weit unter der kleinsten
Stufe von E2M1 (0.5 mal Block-Scale) oder E4M3. Ohne FP32-Master-Weights
(plus AdamW-Momente m und v) verhungert das Training sofort. Bei einem
26B-Modell wären allein die Master-Weights + AdamW über 300 GB – bei einem
1B–3B-Modell (oder mit CPU-AdamW-Offload) kannst du dagegen echtes
QAT-Training auch auf deiner RX 6000 fahren.

**2. Die 3 technischen Knackpunkte für deinen C++-GGUF-Trainer**

Wenn du deine Formel-1- und Formel-3-Unpacker vom Inference-GEMV (M = 1) in
deinen C++-Trainer (M = Batch × SeqLen) übernimmst, musst du genau drei
Dinge anders bauen als beim Decode:

Knackpunkt 1 — **Die Transpose-Falle im Backward-Pass** (dX = dY·W):
Im Forward-Pass rechnest du Y = X·Wᵀ – die Reduktion läuft entlang K, also
exakt entlang der 16er-NVFP4- und 32er-MXFP8-Scale-Blöcke. Im Backward-Pass
für den Eingangs-Gradienten brauchst du aber dX = dY·W – hier reduzierst du
entlang N, also quer zu den Scale-Blöcken! Jedes Element in deiner
Reduktions-Spalte hat plötzlich seinen eigenen E4M3-Blockscale, sodass ein
direktes dp4a über 4 Elemente scheitert.

Die elegante RDNA2-Lösung (Tiled LDS Unpack & Transpose): Da Training eine
GEMM (M = 512..4096) ist, lädst du einen 32×32-Gewichts-Tile aus W_NVFP4
bzw. W_MXFP8 in die Workgroup: Jede Wave entpackt ihre 16er-/32er-Zeilen
entlang K (wo der Block-Scale gilt!) mittels Formel 1 / Formel 2 direkt zu
FP16 (multipliziert mit dem Block-Scale) und schreibt den Tile transponiert
ins LDS (s_W[32][33] mit +1 Padding gegen Bankkonflikte). Danach laufen alle
32–64 Tokens der Sequenz als ganz normale, hochoptimierte
FP16-v_dot2_f32_f16-Tile-GEMM über diesen LDS-Tile. Kosten: Das Entpacken
passiert nur einmal pro 32–64 Tokens – der Entpack-Overhead fällt im gesamten
Backward-Pass auf unter 3–5 %.

Knackpunkt 2 — **Forward darf dp4a, Backward will FP16 (v_dot2_f32_f16)**:
Forward (Y = X·Wᵀ): Aktivierungen X sind gutmütig. Hier kannst du wahlweise
Formel 3 (NVFP4 → dp4a) oder Formel 2 (NVFP4 → FP16 fdot2) nutzen. Backward
(dX und dW-LoRA): Gradienten dY haben riesige Dynamikspannen und winzige
Werte (10⁻⁶ bis 10¹). Q8_0/dp4a auf dY erzeugt starkes Quantisierungsrauschen
und lässt Loss-Kurven stagnieren. Sauberste Architektur für RDNA2: Nutze im
Training durchgängig FP16-GEMM mit FP32-Akkumulation (v_dot2_f32_f16) +
dynamischem Loss-Scaling. Auf einer RX 6800/6900 XT bekommst du damit stabile
~35–42 TFLOPS (doppelte FP32-Rate!), und dank Formel 1 & 2 entpacken sich
sowohl NVFP4 als auch MXFP8 in 2–4 Takten direkt in genau dieses FP16-Format.

Knackpunkt 3 — **QAT-sauberes Zurück-Mergen in NVFP4 (STE-QAT-LoRA)**: Der
große Vorteil von NVIDIAs QAT-NVFP4-Checkpoints ist, dass ihre Gewichte genau
auf das E2M1-Gitter eintrainiert sind. Wenn du nach normalem QLoRA einfach
W_merged = W_base + (α/r)·BA naiv nach NVFP4 zurückquantisierst, verlierst du
einen Teil der Fine-Tuning-Qualität. Mit STE-QAT-LoRA in deinem C++-Trainer
(inspiriert von QA-LoRA / QAT-Adaptern) umgehst du das komplett: Phase 1
(erste ~80 % der Steps): Normales QLoRA – W_base bleibt eingefroren in
NVFP4/MXFP8, nur A und B werden trainiert (super schnell, weil W_base nie
angefasst wird). Phase 2 (letzte ~20 % der Steps – „QAT-Snap"): Für die
Adapter-Skalen oder gemergten Blöcke schiebst du im Forward-Pass eine
Fake-Quant-Projektion auf das echte NVFP4-16er-Gitter rein:
W̃ = Q_NVFP4(W_base + (α/r)·BA), ∂W̃/∂(BA) = 1 (Straight-Through Estimator).
Beim Export nach dem Training snapt W_merged dann verlustfrei auf das
NVFP4-Gitter – und deine GGUF-Datei läuft danach mit denselben
Zero-LUT-RDNA2-Kernels weiter.

**3. Warum dein C++-Trainer hier sogar einen Vorteil gegenüber PyTorch hat**

In PyTorch / bitsandbytes / unsloth ist AMD RDNA2 beim NVFP4-/MXFP8-Fine-Tuning
aktuell eine Katastrophe, weil fast alle QAT-/FP4-Kernels (transformer-engine,
modelopt, triton-fp4) hart auf CUDA sm_90 / sm_120 verdrahtet sind und auf
gfx1030 auf extrem langsames PyTorch-Eager-FP32 zurückfallen.

In deinem eigenen C++-GGUF-Trainer brauchst du dafür dagegen nur vier
überschaubare Bausteine:

1. Zero-Upcast-Loader: Basis-Tensoren (NVFP4 / MXFP8) bleiben exakt so im
   VRAM liegen wie beim Inference-Loader – du verschwendest kein einziges
   Byte durch Dequantisieren beim Laden.
2. Ein einziger gemeinsamer Tiled-GEMM-Kernel (M × N × K) mit zwei Modi:
   NT-Modus (Forward X·Wᵀ): Formel 1/2 entpackt W-Tile direkt in
   Register/LDS → v_dot2_f32_f16. NN-Modus (Backward dY·W): Formel 1/2
   entpackt W-Tile entlang K und legt ihn transponiert ins LDS →
   v_dot2_f32_f16.
3. Winzige LoRA-Pfade (A, B in FP16/FP32): Laufen über deinen normalen
   FP16/FP32-Matmul + FP32-AdamW + Activation-Checkpointing (sonst fressen
   die Aktivierungen bei 48 Visits von Inkling 2 Mini den VRAM schneller auf
   als die Gewichte!).
4. Spezial-Bonus für Inkling 2 Mini (Looped Transformer): Weil Layer 6–17
   dreimal durchlaufen werden, teilen sich alle drei Passes die
   Basisgewichte, aber für starkes Fine-Tuning kannst du wahlweise geteilte
   LoRA-Adapter (spart Parameter) oder Per-Pass-LoRA-Adapter (A_p, B_p für
   p ∈ {1,2,3}) anhängen – das gibt dir enorme Lernkapazität bei winzigem
   VRAM-Bedarf.
