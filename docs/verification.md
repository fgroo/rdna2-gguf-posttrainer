# Verification

The program is its own test suite. Started with nothing but a model
description, it runs nine parts and exits 0 only if every gate passes:

```bash
./build/rdna2-gguf-posttrainer examples/model_desc/modernbert-large-q8_0.model_desc
echo $?        # 0
```

It takes several minutes on an RX 6800. Artifacts it produces (checkpoints,
`.npz` files, a default description) land in the current directory and are
git-ignored.

## What the nine parts check

| Part | Checks | Pass criterion |
|---|---|---|
| 1 | Quantized GEMMs: forward and input-gradient for Q8_0, Q4_0, Q4_K, IQ3_XXS, IQ1_S | cosine similarity against the FP32 reference (printed) |
| 2 | Gated DeltaNet, MoE router and GRPO gradients; real-scale attention (2048 tokens) and MoE (512 experts) | analytic gradient against central finite differences |
| 3 | End-to-end training with all objectives on a description-driven model | losses step; classifier gradient norm is reported |
| 4 | `.rlora` and `.safetensors` round trip; rolling snapshots; 28-layer operator profile; sliding-window leak | round-trip difference 0, window leak 0 |
| 5 | `.rtok` data loader; 100-row parity against a stored PyTorch reference | loss within tolerance; head weights cosine 1 |
| 6 | classifier-head reproduction from a routing dataset; quantization skew (FP32 vs Q8_0 vs Q4_0) | positive recall on both weightings |
| 7 | checkpoint save, interrupt, resume | loss and every optimizer tensor bit-identical to an uninterrupted run |
| 8 | option-marker head: marker-scatter gradient, variable-option cross-entropy, calibration | finite-difference gate; accuracy rises to 100 % on the synthetic set |
| 9 | low-rank predictor-head training and `.npz` export ([predictor-head.md](predictor-head.md)) | hits/waste ≥ 2, recall 1.0, export readable |

## Reference values

From a passing run on an RX 6800 with ROCm 7.2. Finite-difference values
are the analytic gradient followed by the numerical one; they agree to the
FP16/FP32 noise floor of the kernel.

| Gate | Analytic | Finite difference |
|---|---|---|
| Gated DeltaNet recurrent dK | 0.035693 | 0.035718 |
| MoE router dW | −0.001988 | −0.001932 |
| GRPO, unclipped | −0.477409 | −0.477374 |
| GRPO, clipped | 0.011253 | 0.011265 |
| Marker-scatter dX | −0.033210 | −0.033224 |

| Gate | Value |
|---|---|
| Q8_0 forward cosine vs FP32 (backward) | 1.000000 (1.000000) |
| Q4_K forward cosine vs FP32 (backward) | 0.999996 (0.999978) |
| IQ3_XXS forward cosine vs FP32 (backward) | 0.999925 (0.999633) |
| IQ1_S forward cosine vs FP32 (backward) | 0.999819 (0.971995) |
| 100-row parity loss, native vs PyTorch reference | 3.657746 vs 3.657738 |
| Resume: step-8 loss, uninterrupted vs resumed | 0.000000 difference |

Numbers other than timings and latencies repeat exactly from run to run
with the same binary on the same GPU. A passing run ends with:

```
[Success] All Gate-Checked Audit Items (PARTs 1-9: …) Verified!
```

If any gate fails the program prints the mismatch and exits 1. Do not
dismiss a single failing line because the rest looks fine.

## The GPU checklist

Run this after every build, and before any training run whose result
matters:

1. `./build.sh gpu` completes.
2. The gate suite exits 0 with the `[Success]` line — **twice** for changes
   to kernels, memory layout or the optimizer.
3. Queue-mode smoke in both residency modes — resident and
   `--force-streaming` — exits 0 with a finite validation NLL. Commands:
   [verification/README.md](../verification/README.md).
4. The known bad inputs are still refused: a batch larger than the chosen
   batch size or a sequence over 3840 tokens exits with code 2 and a
   message, before any upload.

## What the CPU build can and cannot show

The host build runs the same logic with CPU kernels. Comparing its
checkpoints before and after a change proves the *math* is unchanged. It
proves nothing about GPU kernels, device memory layout, stream ordering or
driver behavior — which is where nearly every real failure in this project
happened. CPU evidence is a fast check between steps, never a substitute
for the checklist above.
