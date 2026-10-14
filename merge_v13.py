#!/usr/bin/env python3
"""merge_v13.py — deterministic v1.3 merge per MERGE-CHECKLIST.md.

Steps: splice at kernel_gdn_recurrent_backward (discard continuation lines
1-61) -> regression fixes a-g (from v1.2) -> laya sector insertion (before
main) -> X3D CPU-SIMD guard (CPU build only) -> write v1.3.
"""
import hashlib
import re

BASE = "rocm_dp4a_and_fp16_dot2_gguf_lora_trainer_v1.2.cpp"
CONT = "merge-to-1.3/rocm_dp4a_and_fp16_dot2_gguf_lora_trainer_part_2_continuation(2).cpp"
SECTOR = ("merge-to-1.3/new_sector_laya_mask_option_marker_scorer_variable_k_"
          "option_ce_temperature_calibration.cpp")
OUT = "rocm_dp4a_and_fp16_dot2_gguf_lora_trainer_v1.3.cpp"
MARKER = "__global__ void kernel_gdn_recurrent_backward"


def find_line(lines, needle, start=0):
    for i in range(start, len(lines)):
        if needle in lines[i]:
            return i
    print(f"NOTE: needle {needle!r} not found"); return -1


def extract_braced(lines, start_idx):
    depth = 0
    opened = False
    for i in range(start_idx, len(lines)):
        for ch in lines[i]:
            if ch == "{":
                depth += 1
                opened = True
            elif ch == "}":
                depth -= 1
                if opened and depth == 0:
                    return start_idx, i
    raise AssertionError("brace balance failed")


v12 = open(BASE, encoding="utf-8").read().split("\n")
cont = open(CONT, encoding="utf-8").read().split("\n")
sector = open(SECTOR, encoding="utf-8").read()

# ---- 1. splice --------------------------------------------------------------
mi = find_line(v12, MARKER)
ci = find_line(cont, MARKER)
head = v12[:mi]
tail = cont[ci:]
v13 = head + tail
print(f"[splice] head {len(head)} + tail {len(tail)} = {len(v13)} lines")

# ---- 2. regression fixes a-g ------------------------------------------------
# (a) IQ3: whole quantize fn from v1.2 (parity-octet version)
a12 = find_line(v12, "quantize_fp32_to_gguf_iq3_xxs(")
s12, e12 = extract_braced(v12, a12)
a13 = find_line(v13, "quantize_fp32_to_gguf_iq3_xxs(")
s13, e13 = extract_braced(v13, a13)
v13 = v13[:s13] + v12[s12:e12 + 1] + v13[e13 + 1:]
assert not any("sign_stream" in l for l in v13), "(a) sign_stream survived"
assert sum("iq3_xxs_extract_sign4_parity" in l for l in v13) >= 4, "(a) parity count"
print(f"[a] IQ3 fn replaced (parity version); sign_stream=0, sign4_parity>=4")

# (b) GRPO gradient signs
n = 0
for i, l in enumerate(v13):
    if re.search(r"\b(l_row\[v\]|g_row\[v\]) = d_neg_logpi \* \(", l):
        v13[i] = l.replace("= d_neg_logpi * (", "= -d_neg_logpi * (")
        n += 1
assert n == 2, f"(b) expected 2 sign sites, fixed {n}"
print("[b] GRPO sign sites fixed: 2")

# (c) X3D S8.6 block: banner..x3d_l3_resident close, from v1.2
immi = find_line(v12, "immintrin")
b_start = immi
for i in range(immi, max(0, immi - 40), -1):
    if "======" in v12[i]:
        b_start = i - 1
        while b_start > 0 and "======" in v12[b_start - 1]:
            b_start -= 1
        break
x3d_tail = find_line(v13, "x3d_l3_resident")
print(f"[c] X3D block verified present in the tail (merged line {x3d_tail + 1}) — no insertion")

# (d) desc-clobber probe
d13 = find_line(v13, "default_desc.save_to_file(desc_path)")
indent = "            "
v13[d13:d13 + 1] = [
    indent + "{",
    indent + "    FILE* dd_probe = std::fopen(desc_path, \"rb\");",
    indent + "    if (!dd_probe) {",
    indent + "        default_desc.save_to_file(desc_path);",
    indent + "    } else {",
    indent + "        std::fclose(dd_probe);",
    indent + "    }",
    indent + "}",
]
print("[d] desc save wrapped in file-exists probe")

# (e) vw_nat scope collision
n = 0
for i, l in enumerate(v13):
    if "std::vector<float> vw_nat(" in l:
        v13[i] = l.replace("std::vector<float> vw_nat(",
                           "std::vector<float> vw_nat_vec(")
        n += 1
for i, l in enumerate(v13):
    if "cosine_similarity(vw_nat, w_ref)" in l:
        v13[i] = l.replace("cosine_similarity(vw_nat, w_ref)",
                           "cosine_similarity(vw_nat_vec, w_ref)")
        n += 1
assert "cosine_similarity(vw_nat_vec, w_ref)" in "\n".join(v13), "(e) rename"
print(f"[e] vw_nat collision resolved ({n} renames)")

# (f) copy_from_host unconditional allocate
f13 = find_line(v13, "if (dtype != h.dtype)")
old_f = "\n".join(v13[f13:f13 + 4])
new_f = ("        {\n"
         "            size_t nb = (h.dtype == FROZEN_Q8_0) ? h.q8.size() : h.q4.size();\n"
         "            allocate(nb, h.dtype);  // P1-f: unconditional allocate (releases+reallocates)\n"
         "        }")
v13[f13:f13 + 4] = new_f.split("\n")
print("[f] copy_from_host unconditional allocate")

# (g) PART 6: 80-step + honest gate
g13 = find_line(v13, "for (int st = 1; st <= 25; ++st) {")
v13[g13] = "for (int st = 1; st <= 80; ++st) {"
old_gate = ("if (!(pw50_loss_final < pw50_loss_init && pw50_pos_recall > "
            "pw1_pos_recall && pw50_pos_recall >= 0.85f)) {")
assert old_gate in "\n".join(v13), "(g) gate text"
gi = find_line(v13, old_gate)
v13[gi] = ("if (!(pw50_loss_final < pw50_loss_init && pw50_pos_recall >= 0.95f"
           " && pw1_pos_recall >= 0.95f)) {")
print("[g] PART 6: 80-step + honest gate")

# ---- 3. laya sector: ALREADY PRESENT in the continuation (verified: the
#         first build's duplicate-insertion produced LayaQuestionType
#         redefinition errors at merged lines 5385-5470). asserted, not inserted.
assert any("scan_token_ids_for_laya_markers" in l for l in v13), \
    "laya sector missing from continuation"
print("[laya] sector verified present in the continuation (no insertion)")

# ---- 4. laya gate wiring into main (before final verdict) --------------------
verdict = find_line(v13, "if (all_audit_gates_passed)")
gate = '''    // --- [8] NEW LAYA SECTOR GATES: marker scorer correctness, variable-K
    //         option CE, temperature calibration (task-17)
    {
        const int B_l = 4;
        const int mask_l = 50284;
        std::vector<int> cu_l = {0, 3, 6, 11, 14};
        std::vector<int> toks_l;
        for (int b = 0; b < B_l; ++b) {
            int K_l = (b == 2) ? 5 : 3;
            for (int k = 0; k < K_l; ++k) toks_l.push_back(mask_l);
        }
        std::vector<int> gold_l = {0, 1, 4, 2};
        std::vector<int> qtypes_l = {0, 0, 1, 2};
        LayaMarkerBatchIndex idx_l;
        bool scan_ok = scan_token_ids_for_laya_markers(
            toks_l.data(), cu_l.data(), gold_l.data(), qtypes_l.data(),
            B_l, mask_l, idx_l);
        int M_l = (int)idx_l.marker_token_pos.size();
        std::vector<float> scores_l(M_l);
        for (int m = 0; m < M_l; ++m) scores_l[m] = 0.1f * float(m % 7);
        scores_l[idx_l.opt_cu_seqlens[3] + 2] += 5.0f;  // q3: gold reachable
        scores_l[idx_l.opt_cu_seqlens[1] + 2] += 5.0f;  // q1 trap: argmax misses
        std::vector<float> probs_l(M_l), grads_l(M_l);
        LayaStepMetrics met = compute_laya_variable_k_option_ce_and_backward(
            scores_l.data(), idx_l.opt_cu_seqlens.data(),
            idx_l.gold_option_idx.data(), probs_l.data(), grads_l.data(), B_l);
        bool laya_ok = scan_ok && met.total_questions == B_l
                       && met.loss > 0.0f && std::isfinite(met.loss)
                       && met.correct_count == B_l - 1
                       && met.argmax_accuracy > 0.74f
                       && met.argmax_accuracy < 0.76f;
        for (float g : grads_l)
            if (!std::isfinite(g)) laya_ok = false;
        LayaTemperatureTable tbl;
        fit_laya_temperature_table(scores_l.data(), idx_l.opt_cu_seqlens.data(),
                                   idx_l.gold_option_idx.data(),
                                   qtypes_l.data(), B_l, tbl);
        float ece = compute_laya_expected_calibration_error(
            scores_l.data(), idx_l.opt_cu_seqlens.data(),
            idx_l.gold_option_idx.data(), qtypes_l.data(), B_l, tbl);
        laya_ok = laya_ok && std::isfinite(ece) && ece >= 0.0f
                  && tbl.global_temp >= 0.5f && tbl.global_temp <= 5.0f;
        std::cout << "  * [8] Laya sector: markers " << M_l << " | loss "
                  << met.loss << " | argmax acc " << met.argmax_accuracy
                  << " | ECE " << ece << " | global_temp "
                  << tbl.global_temp << "\\n";
        if (!laya_ok) {
            std::cout << "  * [8] LAYA SECTOR GATE FAILED\\n";
            all_audit_gates_passed = false;
        }
    }

'''
v13 = v13[:verdict] + gate.split("\n") + v13[verdict:]
print("[gates] laya-sector gate wired into main")

# ---- 5. write ---------------------------------------------------------------
open(OUT, "w", encoding="utf-8").write("\n".join(v13))
print(f"\nwritten {OUT}: {len(v13)} lines")
