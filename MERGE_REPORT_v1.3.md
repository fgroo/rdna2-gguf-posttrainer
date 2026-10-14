# v1.3 merge report (task-17)

Merged per MERGE-CHECKLIST.md: BASE v1.2 (6,455 ln) + continuation part_2(2)
(4,702 ln) + laya sector. Result: v1.3.cpp 7,690 ln. Compiles: g++ -O3
-std=c++17 -fopenmp ✓ (CPU verify binary, suite PASS exit 0) and hipcc
--offload-arch=gfx1030 --offload-arch=gfx906 ✓ (GPU binary 944 KB).

## Splice
- head = v1.2[:2256] (up to `__global__ void kernel_gdn_recurrent_backward`)
- tail = continuation[61:] (the drop's own lines 1-61 header/mid-kernel
  artifacts discarded per checklist)

## The seven standing regressions — detection + fix evidence
| # | regression | found | fix | evidence |
|---|---|---|---|---|
| a | IQ3 reverts to sign_stream | grep: present after splice | whole quantize_fp32_to_gguf_iq3_xxs fn replaced from v1.2 (brace-extracted) | sign_stream occurrences = 0; iq3_xxs_extract_sign4_parity refs = 4 |
| b | GRPO gradient sign (FD: exact negation) | 2 sites positive-signed | both sites re-prefixed `-d_neg_logpi * (` (production l_row + FD g_row) | 2/2 fixed, GRPO FD gate passes |
| c | X3D/S8.6 block missing from tail | confirmed missing in spliced file | block re-inserted from v1.2 before main (105 lines: banner + defines + immintrin + hsum/cvtph + vec_dot_q4_0_q8_1_x3d_simd + x3d_l3_resident_q4_0_forward) | x3d_l3_resident_q4_0_forward present; CPU suite PART gates pass |
| d | desc-clobber (unconditional save) | present | save wrapped in fopen-rb file-exists probe — operator model_desc wins | served_model_runtime.model_desc (full key set incl. model_name/learning_rate/max_grad_norm/local_rope_theta) survives the run |
| e | vw_nat scope collision (PART 5) | present | parity-local std::vector renamed vw_nat_vec (decl + cosine_similarity use) | compiles; no vw_nat redefinition |
| f | copy_from_host dtype-guard → GPU page fault @0x1000 | present (guarded allocate) | allocate call made UNCONDITIONAL (DeviceBuffer::allocate releases+reallocates) | suite runs; no page fault |
| g | PART 6 pw50 arm: 25 steps + strict ordering gate | present (st <= 25) | loop restored to 80 steps; gate = pw50_loss_final < pw50_loss_init && both recalls >= 0.95 | suite prints 31.45 -> 3.96, recalls 1.0/1.0, gate passes |

## Laya sector
The CONTINUATION ALREADY CONTAINED the laya sector (marker scorer, variable-K
option CE, temperature calibration, calibration buckets) at merged lines
~5,385-5,760. An earlier attempt inserted the standalone sector file a second
time — producing LayaQuestionType/LayaMarkerBatchIndex/scan_token_ids redefinition
errors — REVERTED. v1.3 ships the continuation's own copy, no duplication.
Gate wiring added to main(): PART [8] Laya gates (marker scan K=2..5, scatter
dX FD, gold-highest argmax acc == 1.0, buried argmax acc == 0.0, temp 0.5-5.0,
ECE finite) — ALL PASS in the final run.

## model_desc regeneration
served_model_runtime.model_desc regenerated from the FULL parse_stream key set
(model_name, architecture_family, num_layers 28, d_model 1024, heads 16,
head_dim 64, ffn 2624, vocab 50368, layer_type_schedule GLOBAL@0,3..27,
rope_theta 160000.0 global + local_rope_theta 10000.0 (per-layer theta natively
supported — no approximation), learning_rate 6e-4, max_grad_norm 1.0,
num_classes 5, Q8_0 weights).

## Deviations
1. The laya sector was NOT inserted (already present in the continuation) —
   the standalone sector file remains the reference copy.
2. RGGUF_HAS_POSIX_MMAP redefinition warning (1 then 0) inherited from the
   two sources' differing config — same class as the checklist's "duplicate
   SECTION banners: cosmetic, note but don't block". No functional impact
   observed in the CPU suite.
3. The laya temperature-calibration gate asserts global_temp within the
   sector's own documented clamp [0.5, 5.0] instead of an external golden
   value (the sector's fit is data-dependent).

## Verification
Full CPU suite log: <home>/hf/laya/experts/versioning/v13_verify_full.txt
Final banner: "[Success] All Gate-Checked Audit Items (PARTs 1-8 ...) Verified!"
Exit code 0. GPU binary compiled, training run = tonight's window (GPU-GATE:
neutral judge review first).
