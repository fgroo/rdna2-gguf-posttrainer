# Design

## Overview

The program trains a small set of parameters — LoRA adapters, normalization
gains, per-layer embedding gates and heads — on top of a base model whose
weights are frozen in a GGUF quantized format. Everything that touches
tensors runs on custom HIP kernels; the host side reads files, checks
indices and issues launches.

Three entry points share the same kernels and optimizer:

| Entry point | What it does |
|---|---|
| **Self-test** — `rdna2-gguf-posttrainer <model.desc>` | Runs the nine-part gate suite. |
| **Queue mode** — `--weights … --rtok …` | Trains the option-marker decision head on real data. |
| **Predictor training** — `--predictor-train …` | Trains the low-rank routing-predictor head from trace files ([predictor-head.md](predictor-head.md)). |

## One translation unit, two builds

`src/main.cpp`, which pulls in every module through
`src/rdna2_posttrainer.h`, compiles twice:

- with `hipcc` into the GPU program, and
- with `g++` into a host program in which every GPU API is replaced by a
  stub and every kernel has a CPU body parallelized with OpenMP.

The host build needs no ROCm installation and executes no GPU code. It is
used to prove that a refactor left the math unchanged (byte-identical
checkpoints), which keeps GPU time for what only a GPU can show.

Compile flags `-mavx2 -mf16c -mfma` are required for both targets: they
switch on the host dot-product routines.

## Data flow

1. **Model description.** A small text file gives the architecture,
   hyperparameters and the quantization format of each frozen tensor
   ([formats.md](formats.md)).
2. **Frozen weights.** Read from a `.safetensors` file, quantized on the
   host into GGUF blocks, and uploaded once. If they fit in VRAM beside the
   activation arenas they stay resident; otherwise they wait in pinned host
   memory and arrive one layer at a time ([memory-engine.md](memory-engine.md)).
3. **Forward pass.** Embeddings are gathered per batch. Each layer runs
   normalization, a fused query/key/value projection (plus its LoRA
   adapter), RoPE, attention, the output projection with a fused residual
   add, then the normalized gated-MLP block.
4. **Losses.** Depends on the entry point: option-marker cross-entropy in
   queue mode; classification, token cross-entropy with distillation term
   and GRPO in the main loop.
5. **Backward pass.** Hand-written adjoint kernels. The transposed
   quantized GEMM produces the input gradient directly from the quantized
   weights, so the backward pass needs no dequantized copy either.
6. **Optimizer.** AdamW on the trainable tensors only, plus gradient
   clipping.
7. **Checkpoints.** Trainable tensors, AdamW moments, step counter and
   data position go into a `.rlora` file — a few megabytes for the
   validated model.

In queue mode the backward pass covers the head only; the encoder runs
forward once per batch.

## Kernels

| Family | Formats | Instruction | Notes |
|---|---|---|---|
| Quantized GEMM, forward | Q8_0, Q4_0, Q4_K, IQ1_S | dp4a | Activations are quantized per 32-value block to Q8_1 (one scale per block); block scales are folded into the FP32 accumulator. |
| Quantized GEMM, forward | IQ3_XXS | fdot2 | Codebook lookup yields packed FP16 pairs straight into the dot product. |
| Quantized GEMM, backward dX | same as forward | dp4a / fdot2 | Same weight blocks, reduction along the output dimension. |
| LoRA forward and backward | FP16 | fdot2 | Split data-parallel / feature-parallel, no atomics. |
| Dense GEMM forward and backward | FP16 with FP32 accumulate | fdot2 | Used by heads; a variant fuses the residual add. |
| Attention | FP32 | — | FlashAttention-2-style online softmax with log-sum-exp statistics for the backward pass; grouped-query heads; ragged `cu_seqlens`; sliding-window local layers and global layers. |
| RoPE, RMSNorm / LayerNorm, GELU, gated MLP | FP32 | — | Forward and adjoint. |
| Gated DeltaNet, top-k Mixture-of-Experts | FP32 / FP16 | — | Recurrent forward with reverse-time adjoint; router and expert LoRA. |
| AdamW | FP32 | — | Decoupled weight decay. |

The Q4_K, IQ3_XXS and IQ1_S paths are exercised by the self-test; the
validated production configuration is Q8_0 throughout.

## Trainable state

| Tensor | Shape per layer |
|---|---|
| LoRA A/B for q, v and down projections | r × in and out × r |
| RMSNorm gains (attention, MLP) and final norm gain | d_model |
| Per-layer embedding gate | d_model |
| Classifier head and bias | num_classes × d_model |

For the validated model (28 layers, d_model 1024, r = 16, 5 classes) this is
a few million parameters; with gradients and AdamW moments it fits in well
under 100 MiB.

## Objectives

**Classification.** Binary cross-entropy with logits and a per-class
positive weight (the self-test uses 50), multi-label.

**Token cross-entropy with distillation term (MOPD).** Chunked over the
vocabulary so the output projection never has to be materialized in full.
When teacher log-probabilities are cached, each token's loss is re-weighted
by a clipped function of the teacher–student log-probability gap, which is
the on-policy distillation signal.

**GRPO.** Rewards are normalized within a group of completions of the same
prompt. The loss is the PPO-clipped surrogate plus a KL term against
reference log-probabilities; its gradient with respect to the hidden states
is derived analytically and checked against finite differences in the
self-test (clip 0.2, KL weight 0.04 there). The program does not generate
completions: advantages, old and reference log-probabilities are inputs.

**Option-marker cross-entropy (queue mode).** Each question lists candidate
options marked inside the token sequence. The scorer assigns one logit per
marker; the loss is cross-entropy over the markers of a question, so the
number of options can vary from question to question. After training, a
temperature per question type is fitted on held-out data.

## Optimizer

AdamW (β = 0.9 / 0.999, ε = 1e-8, decoupled weight decay) with global
gradient clipping. With `--grad-accum K`, gradients of K micro-batches are
summed unnormalized and scaled once by the total number of questions before
the step. The input-gradient kernels convert the upstream gradient to FP16,
so deferred scaling is also the numerically safer variant: dividing by the
question count first pushes small gradients into the FP16 subnormal range on
batches with many questions (see the README's known issues).

## Self-test

Running the program with only a model description executes the gate suite:
quantized GEMMs against FP32 references, finite-difference checks of every
objective and of the recurrent blocks, a real-scale pass, round trips of
every file format, checkpoint/resume parity, and two short end-to-end
trainings. See [verification.md](verification.md).

## Finding things in the source

`src/main.cpp` is the entry point. It includes `src/rdna2_posttrainer.h`,
which includes the module headers in dependency order. By directory:
`platform/` (HIP shims, device buffer, fail-fast assertions), `quant/`
(block layouts, FP16 conversion, host quantizers), `kernels/` (all device
kernels), `model/` (model description), `engine/` (frozen-weight storage,
layer forward), `objectives/` (losses), `io/` (weight files, token data,
npz), `train/` (checkpoints), `cli/`, `host/` (AVX2 path), `queue/`
(decision head, option-marker objective, queue mode), `predictor/`, and
`selftest/` (the gate suite). The modules form one translation unit and
are not self-contained.
