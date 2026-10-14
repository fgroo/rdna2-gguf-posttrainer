# MERGE CHECKLIST — standing regressions to re-check on EVERY continuation drop

Validated across v0.9→v1.0→v1.1→v1.2 merges. The continuation lineage
reverts these items on ~every drop. Check all seven before accepting a merge;
each re-applies from the previous version's file (exact-match function/line
blocks, verify counts before and after).

| # | regression | detection | fix |
|---|---|---|---|
| a | IQ3 quantizer reverts to `sign_stream` encoding | grep `sign_stream` in tail | replace whole `quantize_fp32_to_gguf_iq3_xxs` fn with the parity-octet version; verify `iq3_xxs_extract_sign4_parity` count >= 4 and `sign_stream` == 0 |
| b | GRPO gradient sign reverts (FD-caught: analytic was exact negation of FD) | grep `d_neg_logpi * (` | both sites must read `-d_neg_logpi * (` — one in the FD-gate harness (`g_row[v] = ... probs[v]`), one in production `compute_chunked_grpo_loss_and_backward` (`l_row[v] = ... l_row[v]`) |
| c | X3D / SECTION 8.6 block missing from tail | grep `x3d_l3_resident_q4_0_forward` | re-insert the S8.6 block (banner + defines + immintrin + hsum/cvtph helpers + `vec_dot_q4_0_q8_1_x3d_simd` + `x3d_l3_resident_q4_0_forward`) before main |
| d | desc-clobber: unconditional `default_desc.save_to_file(desc_path)` | grep | wrap in file-exists probe (fopen rb / ifstream) so an operator-supplied `.model_desc` wins |
| e | `vw_nat` scope collision in PART 5 (DeviceBuffer + std::vector in one scope → compile error) | grep `std::vector<float> vw_nat(` | rename the parity-local vector to `vw_nat_vec` (decl + cosine_similarity use) |
| f | `DeviceFrozenGGUFMatrix::copy_from_host` reverts to dtype-mismatch-guarded allocate → GPU page fault @ 0x1000 when the struct's DEFAULT dtype equals the target dtype (hipMemcpy into nullptr) | grep `if (dtype != h.dtype)` inside copy_from_host | make the allocate call UNCONDITIONAL (DeviceBuffer::allocate releases+reallocates, so always-allocate is safe) |
| g | PART 6 pw50 arm reverts to 25 steps + strict ordering gate (`pw50_pos_recall > pw1_pos_recall`) — untestable: both arms saturate at recall 1.0 on the synthetic set | grep `st <= 25` / `pw1_pos_recall &&` | restore 80-step loop + gate `pw50_loss_final < pw50_loss_init && both recalls >= 0.95`; strict ordering belongs to the real-data B1 run |

## Merge-procedure notes (all bite-tested)

- Splice: head = BASE up to `__global__ void kernel_gdn_recurrent_backward`;
  tail = continuation from that marker (discard the continuation's own
  lines 1–61 header/mid-kernel artifacts — one drop began mid-kernel-body).
- Locate main with regex `int main\([^)]*\)\s*\{` — a drop used
  `int main(int argc, char** argv)` and the literal-anchor variant
  corrupted the tail via negative-index slicing.
- I/O-sector drops are usually ~90 % superseded by the tail's own S8.5/S8.6
  (mmap+safetensors+rtok+iq1_s). Dedupe: insert ONLY what the tail lacks
  (historically just the X3D section). Watch for duplicate SECTION-number
  banners — cosmetic, note but don't block.
- Regenerate `served_model_runtime.model_desc` from the drop's modernbert
  template filtered to the FULL parse_stream key set (extract keys from the
  ENTIRE function — a truncated window silently dropped model_name,
  learning_rate, max_grad_norm, local_rope_theta). Append
  `learning_rate`/`max_grad_norm` explicitly if the template lacks them.
- Validate the procedure by reconstructing the previous version from
  BASE+previous-continuation first and diffing against the actual previous
  file (v1.2 merge did this: matched except the 11 known merge hunks).

## Gate expectations per version

- v1.2 gates: PARTs 1–7 — quant formats (Q8_0/Q4_0/Q4_K/IQ3_XXS/IQ1_S),
  GDN FD, MoE FD, GRPO FD, real-scale S=2048/E=512, 28L windowed profile,
  .rlora/.safetensors bit-exact export, .npz crystal reproduction,
  3-arm skew (Q8_0 within 3x of FP32, Q4_0 not), rolling checkpoints
  (keep-last retention), PART 7 resume parity (max|diff| == 0.000000 on
  W_cls / LoRA_qB / m_qB / v_qB / loss / data_pos).
- Exit code 1 + `[FAILED]` banner = at least one gate failed — never accept
  a run whose banner says Success while any gate printed a mismatch.
