# rdna2-gguf-posttrainer

**Post-training for GGUF-quantized transformers on AMD RDNA2 GPUs.** LoRA
adapters, normalization gains and full-rank heads are trained on top of a
*frozen* quantized base model, with supervised (SFT), reinforcement-learning
(GRPO) and on-policy distillation objectives — in one C++/HIP program that
checks its own gradients before every run.

The same source also builds as a plain OpenMP program that needs no ROCm
installation, so the math can be verified on a CPU.

> **Status: pre-release.** Validated on a single machine (Radeon RX 6800,
> ROCm 7.2 and ROCm 10.1). Read [Limits and known issues](#limits-and-known-issues)
> before relying on it.

## Why

- **Larger models on a 16 GB card.** The base model stays in its quantized
  format (0.5–1.06 bytes per weight) and is never updated. Only adapters,
  heads and their optimizer state are trained.
- **Native RDNA2 math.** Quantized matrix products run on the hardware int8
  dot product (`v_dot4_i32_i8`, "dp4a") and packed-FP16 dot product
  (`v_dot2_f32_f16`, "fdot2") instructions. Weights are never dequantized
  into an FP16 copy of the model.
- **It proves itself.** A nine-part gate suite compares every kernel and
  objective against finite differences and reference values, and exits
  non-zero on any mismatch.
- **No framework.** One C++ source file; HIP, OpenMP and pthread only.

## What it can train

The base model's weights are **never** updated. This is parameter-efficient
post-training, not full fine-tuning.

| Path | Trained parameters | Objectives | Status |
|---|---|---|---|
| **Queue mode** — the command-line trainer for real data | the whole option-marker decision head: two transformer layers, type embeddings, marker scorer | option-marker cross-entropy with a variable number of options per question; temperature calibration at the end of training | **production path**: validation, rolling checkpoints, resume, export |
| **Main training loop** — description-driven | LoRA on the q, v and down projections of every layer, RMSNorm gains, per-layer embedding gates, classifier head | token cross-entropy, binary cross-entropy, GRPO (PPO clipping plus a reference-KL term), on-policy distillation (MOPD); Gated DeltaNet and Mixture-of-Experts LoRA layers | gradients verified by finite differences; runs end to end in the self-test at real scale — **no command line for real data yet** |
| **Predictor training** — `--predictor-train` | a low-rank routing-predictor head | weighted binary cross-entropy, sparse updates | has a command line; trains from captured trace files ([docs/predictor-head.md](docs/predictor-head.md)) |

## Requirements

| | GPU build | Host build |
|---|---|---|
| Compiler | `hipcc` from a ROCm installation | `g++` (tested) or clang, with OpenMP |
| Tested with | ROCm 7.2 (HIP 7.2) and ROCm 10.1 (HIP 7.16) | GCC on Linux |
| Hardware | AMD RDNA2 — validated on Radeon RX 6800 (gfx1030, 16 GB). Queue mode refuses other GPUs unless `TRAINER_ALLOW_ANY_GPU=1` (untested elsewhere) | any x86-64 CPU with AVX2, F16C and FMA (tested on AMD Ryzen X3D) |

Python 3 is needed only for the synthetic-workload generators (standard
library) and for `tools/` (NumPy).

## Build

```bash
./build.sh          # both targets, about 20 seconds each
./build.sh gpu      # build/rdna2-gguf-posttrainer      (HIP)
./build.sh cpu      # build/rdna2-gguf-posttrainer-cpu  (host build)
```

`GPU_ARCH` selects another offload target (default `gfx1030`). The HIP build
currently prints a few hundred compiler warnings; they are pre-existing and
scheduled for removal.

## Quickstart

### 1. Thirty seconds, no GPU

```bash
./build.sh cpu
python3 verification/gen_green_workload.py /tmp/rgp-smoke
./build/rdna2-gguf-posttrainer-cpu \
    --weights  /tmp/rgp-smoke/tiny.safetensors \
    --desc     /tmp/rgp-smoke/tiny.desc \
    --rtok     /tmp/rgp-smoke/train.rtok \
    --val-rtok /tmp/rgp-smoke/val.rtok \
    --out      /tmp/rgp-smoke/run \
    --epochs 1 --batch-tokens 256
```

This trains the decision head of a tiny two-layer model for one epoch. It
ends with a `[queue] val NLL …` line and exit code 0.

### 2. On a GPU: run the gate suite

```bash
./build.sh gpu
./build/rdna2-gguf-posttrainer examples/model_desc/modernbert-large-q8_0.model_desc
```

This takes about three minutes on an RX 6800 and **must** finish with exit code 0 and the line
`[Success] All Gate-Checked Audit Items (PARTs 1-9: …) Verified!`. Run it
after every build and before any training run you care about. It writes
regenerated artifacts into the current directory (all git-ignored). Without
an argument the program uses — or, if missing, creates —
`served_model_runtime.model_desc` in the current directory. Details:
[docs/verification.md](docs/verification.md).

To watch queue mode run on a real GPU, repeat the commands from step 1 with
`./build/rdna2-gguf-posttrainer` in place of the `-cpu` binary. The log then
shows `residency: RESIDENT` (weights kept in VRAM). Add `--force-streaming`
to exercise the streaming path, which logs `residency: STREAMING`.

### 3. Train on your own data

You need three inputs, described in [docs/formats.md](docs/formats.md):

- **Base weights** — a `.safetensors` file (F32 or F16) with the frozen
  encoder, using the tensor names the loader expects.
- **Model description** — a small text file with the architecture and
  hyperparameters; start from
  [examples/model_desc/modernbert-large-q8_0.model_desc](examples/model_desc/modernbert-large-q8_0.model_desc).
- **Data** — `.rtok` files of tokenized sequences. The layout is in
  [docs/formats.md](docs/formats.md) and `verification/gen_green_workload.py`
  contains a minimal writer; this repository does not include a tokenizer.

```bash
./build/rdna2-gguf-posttrainer \
    --weights  encoder-q8_0.safetensors \
    --desc     my_model.model_desc \
    --rtok     train.rtok --val-rtok val.rtok \
    --out      runs/exp-01 --epochs 4 --lr 6e-4
```

The output directory receives:

- `head-epNN.safetensors` — the trained head after each epoch, with its
  gradients;
- `ckpt_eNNN_bNNNNN.safetensors` — rolling checkpoints every
  `--ckpt-every` batches, keeping the last `--keep-last`; `--resume`
  restores one;
- `model.safetensors` — the frozen weights passed through unchanged plus
  the trained head;
- `rl_agent_config.json` — a copy of the agent config found next to the
  weights file with the fitted temperatures inserted (empty if there is
  none), plus a copy of the `tokenizer` directory if one is there.

`tools/pytorch_safetensors_to_64b_aligned_mmap_rlora_converter.py` extracts
a model description from a Hugging Face `config.json` and converts `.rlora`
checkpoints to and from `.safetensors`, `.pt` or `.npz`. Run it with
`--help`.

## Queue-mode reference

| Option | Default | Meaning |
|---|---|---|
| `--weights FILE` | — | frozen base weights, `.safetensors` (required) |
| `--rtok FILE` | — | training data, `.rtok` version 2 (required) |
| `--val-rtok FILE` | none | validation data |
| `--desc FILE` | `served_model_runtime.model_desc` | model description; a bare positional argument works too |
| `--out DIR` | `native_out` | output directory |
| `--epochs N` | 6 | training epochs |
| `--lr F` | 0.0006 | learning rate |
| `--batch-tokens T` | 4096 | lower bound for the automatically chosen batch size |
| `--batch-tokens-cap N` | 32768 | upper bound; values above 32768 are rejected |
| `--grad-accum K` | 1 | micro-batches per optimizer step. With K > 1 the loss gradient keeps full scale until the optimizer step — see *Gradient precision* under known issues |
| `--ckpt-every N` | 4 | batches between checkpoints |
| `--keep-last N` | 2 | checkpoints to retain |
| `--resume FILE` | none | restore a checkpoint and continue |
| `--force-streaming` | off | keep weights in host memory and stream them layer by layer |

| Environment variable | Effect |
|---|---|
| `TRAINER_FORCE_STREAMING=1` | same as `--force-streaming` |
| `TRAINER_ALLOW_ANY_GPU=1` | skip the gfx1030 check |
| `V14DBG=1` | verbose trace of the encoder, head and backward passes |
| `HIP_VISIBLE_DEVICES` | standard HIP setting; pin the discrete GPU on machines that also have an iGPU |

The batch size is chosen at startup from free VRAM; the log line
`[queue] residency: …` reports the decision, the weight size, the memory
reserved for the desktop and the chosen batch size.

## How it works

The frozen base model is loaded once. If it fits in VRAM beside the
activation arenas it is kept resident; otherwise it stays in pinned host
memory and is streamed one layer at a time. Forward and backward passes run
on custom HIP kernels: quantized GEMMs on dp4a/fdot2, LoRA and dense GEMMs,
FlashAttention-2-style attention with sliding-window layers and grouped-query
attention, RoPE, normalization and Gated DeltaNet/MoE blocks. Losses and the
AdamW step run on the GPU as well.

Only the trainable tensors have gradients and optimizer state, which keeps a
checkpoint at a few megabytes for the validated model.

Full description: [docs/design.md](docs/design.md) and
[docs/memory-engine.md](docs/memory-engine.md).

## Repository layout

```
.
├── build.sh               builds both targets into build/
├── src/
│   ├── main.cpp           entry point: parse options, pick a mode
│   ├── rdna2_posttrainer.h  includes every module below, in dependency order
│   ├── platform/          HIP shims, device buffer, fail-fast assertions
│   ├── quant/             block layouts, FP16 conversion, host quantizers
│   ├── kernels/           all device kernels
│   ├── model/             model description
│   ├── engine/            frozen-weight storage, layer forward
│   ├── objectives/        losses
│   ├── io/                weight files, token data, npz
│   ├── train/             checkpoints
│   ├── cli/               command line
│   ├── host/              AVX2 + F16C host path
│   ├── queue/             decision head, option-marker objective, queue mode
│   ├── predictor/         low-rank routing-predictor head
│   └── selftest/          the gate suite (PARTs 1-9)
├── examples/model_desc/   a ready-made model description
├── tools/                 checkpoint converter, ROCm runtime probe
├── verification/          synthetic workload generators and check procedures
└── docs/                  design, memory engine, ROCm stability, formats, verification, roadmap
```

The modules are compiled as one translation unit, in the original
dependency order, and are deliberately not self-contained; include
`src/rdna2_posttrainer.h`, never a single module.
## Documentation

| Document | Contents |
|---|---|
| [docs/design.md](docs/design.md) | architecture, kernels, objectives, trainable state |
| [docs/memory-engine.md](docs/memory-engine.md) | VRAM budget, automatic batch size, arenas, streaming |
| [docs/stability-rocm.md](docs/stability-rocm.md) | allocation rules learned from driver crashes; the ROCm 10.1 runtime defect and its workaround |
| [docs/formats.md](docs/formats.md) | model description, weights, `.rtok` data, `.rlora` checkpoints |
| [docs/verification.md](docs/verification.md) | what the gate suite checks, reference values, the GPU checklist |
| [docs/predictor-head.md](docs/predictor-head.md) | the low-rank routing-predictor head |
| [docs/roadmap.md](docs/roadmap.md) | planned work, including native NVFP4/MXFP8 support |

## Limits and known issues

- **One GPU.** Sharing it with a desktop is fine; 1.5 GiB is reserved for
  the display.
- **Sequence and batch limits.** Sequences up to 3840 tokens, batches up to
  32768 tokens.
- **A long-sequence stress input crashed under ROCm 10.1.** Thirty
  sequences of 3500 tokens each crashed queue mode on that runtime, for
  reasons never found. The same input trains through on ROCm 7.2 (eight
  steps, about 85 s). If it crashes for you, please report GPU and ROCm
  version.
- **Gradient precision on batches with many questions.** With the default
  `--grad-accum 1`, the option-marker gradient is divided by the number of
  questions in the batch before it enters the FP16 backward kernels, and
  small values lose precision there. Measured on the host build:
  negligible up to about 64 questions per batch (gradient-direction cosine
  ≥ 0.9997), 0.99 at 256 questions, 0.72 at 1024. Sequences of a few
  hundred tokens give a few dozen questions per batch even at the largest
  batch size. `--grad-accum 2` avoids the loss but changes numerics
  relative to earlier releases; making it the default is on the roadmap.
- **RL and distillation have no real-data command line.** Their gradients
  are verified and they run end to end in the self-test, but only the
  option-marker head has a production data path.
- **Generation is out of scope.** The program trains on token sequences read
  from files; it does not sample.
- **Strict command line.** Unknown options are rejected with exit code 2;
  `--help` lists every flag. The model description goes in `--desc` (a bare
  positional argument also works).
- **Smallest synthetic workload is host-only.** `gen_tiny_workload.py`
  produces NaN scores on a GPU; use `gen_green_workload.py` there.
- **No full-parameter training, no multi-GPU, no bf16.**

## Status and roadmap

Pre-release. Next: real-data command line for the RL and distillation
objectives, activation checkpointing for multi-gigabyte models, and native
NVFP4/MXFP8 weights — see [docs/roadmap.md](docs/roadmap.md).

## License

[MIT](LICENSE). Third-party notices: [THIRD_PARTY.md](THIRD_PARTY.md).
