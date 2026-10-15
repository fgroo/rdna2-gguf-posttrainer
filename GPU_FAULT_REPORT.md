
## RESOLUTION (VERIFIED ON HARDWARE, 2026-10-15)

**Root cause confirmed by the passing run.** The three chunked-wrapper call
sites (PART 5 training loop :5920/:5926, S7 .rtok bridge :6334) passed the
FULL model vocab (50,368 -> grid {1574,4}) to `compute_chunked_lm_head_token_ce_and_mopd`
/ `compute_chunked_grpo_loss_and_backward`, while the weights buffer
(`host_w_vocab`, sized by `eff_vocab = min(Vocab, 256)` at :5725) holds 256
rows (278,528 B Q8_0). First `kernel_gguf_forward_dp4a` launch read ~1.5 MB
past the allocation -> page fault.

**Fix**: all three call sites now pass `eff_vocab` -> grid {8, cur_T},
buffer-consistent. Weights-object argument unchanged; no kernel edits.

**Verification** (full suite, `/tmp/v13_gpu served_model_runtime.model_desc`):
- exit 0, `[Success] All Gate-Checked Audit Items (PARTs 1-8 ...) Verified!`
- Crash site now passes: `.rtok` ID-Bridge -> S7 Token-CE loss computed (5.543492)
- 100-row parity vs PyTorch: loss 3.657746 vs 3.657738, max step diff 0.000076,
  W_cls cosine 1.000000
- Amended PART 8 gate: GPU-vs-CPU scatter deviation **0.000000 / 0.000000**
  (scatter accumulates in fp32 scalar, not fdot2 -> no ordering deviation on
  this path; the informational log stays for regression watching)
- FD gate: analytic -0.033210 vs FD -0.033224 (0.04%, eps 1e-2 fp16 noise floor)

Caveat: the verification run executed while the card read 99% use / 92% VRAM
(another process active). Results are gate-compared against host references and
are contention-independent; the pass stands, but rerun before large-VRAM work.
