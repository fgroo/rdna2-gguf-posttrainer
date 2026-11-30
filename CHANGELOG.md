# Changelog

Notable user-visible changes. The complete history is in the git log.

## Unreleased

Repository groundwork for the first public release. No change in training
behavior.

- Source moved to `src/trainer.cpp`. The per-version patch notes that used
  to be stacked at the top of that file now live here.
- Added `build.sh`, the MIT `LICENSE`, `THIRD_PARTY.md`,
  `CONTRIBUTING.md`, a CI workflow for the host build, and the `docs/` set.
- Removed compiled binaries, superseded source versions and internal
  working documents from the tree (all still available in the history).
- Documented a precision loss in the default gradient path on batches with
  hundreds of questions (README, known issues). No code change.
- Source split into module headers under `src/` (one translation unit,
  `src/main.cpp`); the single-file source is gone. Zero compiler warnings
  in both targets.
- Neutral names throughout the code and program output; serialized names
  (tensor names, file formats, config keys) are unchanged.
- The command line is strict: unknown options are rejected with exit code 2
  and `--help` lists the flags. Note: `--model-desc` was never a real flag —
  earlier versions silently ignored it.
- GPU-verified on an RX 6800 with ROCm 7.2: gate suite reproduced with every
  reference number verbatim, queue smoke in both residency modes,
  determinism within the measured noise floor, all refusal cases. The
  long-sequence stress input that crashed under ROCm 10.1 trains through.
- **Removed the opt-in dual-stream prefetch** (`TRAINER_ASYNC_STREAM`,
  `TRAINER_SYNC_STREAM`). It never produced a correct training step: startup
  crash under ROCm 10.1; under 7.2 GPU page faults and an untrained result
  while reporting success. Queue mode always runs on a single stream.

## v1.5.4 — 2026-11-18

*Streaming fallback and execution mode.*

- Streaming mode keeps the frozen weights in one packed pinned host block
  and transfers a whole layer per copy. Previously it issued seven
  synchronous per-tensor copies per layer.
- Queue mode executes on a single stream by default. Dual-stream prefetch
  is opt-in through `TRAINER_ASYNC_STREAM=1`, because stream creation
  crashed at startup on about half of all runs under ROCm 10.1.0 — an
  upstream runtime defect (see `docs/stability-rocm.md`).
- **Fixed:** the per-token encoder arena estimate assumed 36-byte Q8_1
  activation blocks; they are 40 bytes. The estimate was too low by
  0.125 × (d_model + ffn_dim) bytes per token, which overflowed the arena
  on some models.
- Progress line every ten steps with steps per second and streamed MiB.

## v1.5.3 — 2026-11-18

*VRAM-budgeted batches and gradient accumulation.*

- The batch size is derived at startup from free VRAM using parametric
  per-token arena costs. `--batch-tokens` is the floor,
  `--batch-tokens-cap` the ceiling (default 32768; larger values are
  rejected because kernels launch one block per token).
- Weights are kept resident in VRAM whenever they fit beside a
  minimum-size batch; streaming is the fallback.
- Head activation arena reduced from 36 to 23 slices per token
  (153.6 → 94.5 KiB per token) without any recomputation, by sharing
  slices whose lifetimes do not overlap and fusing residual adds into the
  GEMMs.
- `--grad-accum K` accumulates unnormalized gradients over K micro-batches
  and scales once before the optimizer step.
- **Fixed:** sequences without markers wrote past host buffers in the
  option cross-entropy; they are now rejected with a clear error.
- **Fixed:** two gradient kernels overwrote their output instead of
  accumulating. Harmless with one micro-batch per step, wrong with more.

## v1.5.2 — 2026-11-18

*Memory hygiene and resident weights.*

- The training path uses plain device memory and stream-ordered zeroing.
  (The self-test keeps host-writable buffers: it writes quantized weights
  from the host.)
- One resident block holds all frozen layer weights at 256-byte-aligned
  offsets, uploaded once. When the model fits, no weights cross PCIe during
  training.
- Per-batch uploads go through pinned staging buffers.
- Fail-fast host checks before every batch: token ids against the
  vocabulary, sequence bounds, marker positions.
- The discrete gfx1030 GPU is verified at startup; one device
  synchronization per training step and a deterministic teardown.
- The host-only build works again (it had been broken since v1.4).

## v1.5.1 — 2026-11-17

*Queue-mode correctness.*

- **Fixed:** value-projection rows were read at the wrong offset for models
  with fewer key/value heads than query heads.
- **Fixed:** two index buffers were never uploaded to the GPU; kernels read
  uninitialized memory.
- **Fixed:** attention statistics were shared between sequences of a batch.
- **Fixed:** the second head layer's weights and bias received no
  gradients; the first layer's backward pass read stale activations.
- Oversized batches and sequences longer than 3840 tokens are rejected with
  exit code 2 instead of faulting.

## v1.5 — 2026-11-17

*Stability release for queue mode; shipped together with the v1.5.1 fixes below it in the history.*

- Queue-mode activations moved from managed memory to device memory after
  managed allocation destabilized the display driver.
- The 452 MiB attention-probability cache was removed; probabilities are
  recomputed in the backward pass from saved statistics.
- Head attention kernels are lane-parallel instead of one thread per block.
- Activations live in two bump arenas; the 206 MiB resident embedding
  table was replaced by per-batch gathers.

## v1.4 — 2026-10-16

- New self-test part and command line for a low-rank routing-predictor head
  (`--predictor-train`, see `docs/predictor-head.md`).
- Queue mode: fixed a shared probability cache, a clobbered normalization
  input and a double-added gradient.
- `.npz` files written by the program carry a correct CRC-32 and load in
  NumPy.
- Fixed the compile-time switch that silently disabled the AVX2 host path,
  and OpenMP spin-wait that inflated latency measurements.

## v1.3 — 2026-10-14

Integration release.

## v1.2 — 2026-10-14

- Checkpoints contain only the trainable tensors plus AdamW moments and the
  data position (`.rlora`). Rolling snapshots with `--ckpt-every` and
  `--keep-last`, mid-run `--resume`, and a bit-exact resume gate.

## v1.1 — 2026-10-14

- Windowed (sliding) attention forward and backward for local layers.
- 28-layer operator-profile gate, `.npz` round trip, classifier-head
  reproduction gate, quantization skew comparison.

## v1.0 — 2026-10-14

- Model description files drive the configuration.
- Tokenizer bridge and a 100-row parity gate against a PyTorch reference.
- `.safetensors` export.

## v0.9 — 2026-10-14

- Memory-mapped weight I/O, AVX2 host path, IQ1_S weights, real-scale
  gates, GRPO finite-difference gate.

## v0.8 — 2026-10-14

- IQ3_XXS encoder, stream-ordered GPU zeroing, GRPO with reference KL,
  first end-to-end training run.

## v0.2 – v0.7 — 2026-10-14

Early iterations; see the git history.
