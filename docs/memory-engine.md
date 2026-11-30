# Memory engine

How the program decides what lives in VRAM, how large a batch may be, and
what happens when a model does not fit.

All sizes below are computed at startup from the model description and from
`hipMemGetInfo`, before anything large is allocated.

## Residency decision

```
B_guard     = max(1536 MiB, 10% of total VRAM)     # display / desktop
B_param_opt = 256 MiB                              # trainable tensors + AdamW
resident    ⇔  B_weights + C_tok × BT_floor  ≤  free − B_guard − B_param_opt
```

- `B_weights` is the sum of all frozen tensors, each rounded up to a
  multiple of 256 bytes.
- `BT_floor` is the `--batch-tokens` value (4096 by default).
- `B_guard` exists because the GPU is shared with a desktop: window
  managers allocate display buffers dynamically, and a training run that
  takes the last gigabyte evicts its own memory to system RAM.

**Resident mode.** One device allocation holds every frozen tensor at fixed
256-byte-aligned offsets. It is filled once at startup; afterwards no weight
  crosses PCIe. One allocation also means one kernel buffer object for the
  driver to validate on every submission, instead of seven per layer.

If the pre-flight check passes but the allocation fails, the HIP error state
is cleared and the program falls back to streaming mode. It never retries
allocation tensor by tensor.

**Streaming mode.** The weights stay in one packed pinned host block laid
out with the same per-layer offsets as the resident block, so that a whole
layer is a single contiguous copy. A two-slot device staging block receives
them; the layer-view table is the only thing that differs from resident
mode, which is why no kernel call site needs to know the mode.

`--force-streaming` (or `TRAINER_FORCE_STREAMING=1`) selects streaming mode
regardless of fit, for testing.

## Automatic batch size

```
BT_raw = (free − B_param_opt − B_guard − B_vram_weights) / (C_tok + 64)
BT     = min(cap, max(floor, BT_raw rounded down to a multiple of 256))
```

- `B_vram_weights` is `B_weights` in resident mode, or two layers' worth in
  streaming mode.
- `C_tok` is the per-token cost of the activation arenas (below); the extra
  64 bytes per token cover index tables in the worst case of one-token
  sequences.
- `floor` is `--batch-tokens`. The automatic choice never exceeds 16384
  tokens unless `--batch-tokens` asks for more.
- `cap` is `--batch-tokens-cap` (default 32768). Larger values are rejected:
  kernels launch one thread block per token in the grid's y dimension,
  which is limited to 65535.

Batches that do not fit the chosen size are refused with exit code 2 before
any data is uploaded.

## Activation arenas

Activations live in two bump arenas — one for the encoder phase, one for the
head phase — allocated once at startup and never resized. Their size
follows the same per-token constants as the batch-size formula, and the
allocator aborts if the slice table ever disagrees with the constants.

At ModernBERT-large dimensions (d_model 1024, 28 layers, ffn 2624):

| Arena | Bytes per token | Contents |
|---|---|---|
| Encoder | 77,024 | 7 fp32 slices of size d_model, 3 of size d_kv, 3 of ffn size, row statistics, Q8_1 activation copies (40 bytes per 32 values) |
| Head | 94,452 | 23 fp32 slices of size d_model, 13 batch-sized values, 3 statistics per query head |
| **Total** | **≈ 171 kB** | about 2.6 GiB at 16,384 tokens |

**Head-arena diet.** The head originally saved 36 slices of size
batch × d_model. Its backward pass visits sub-blocks in a fixed order
(scorer, second MLP, second attention, first MLP, first attention), so
buffers whose lifetimes never overlap now share one slice, and the two
pre-residual outputs were folded into the producing GEMMs. That removed 13
slices — 39 % of the head arena — with no recomputation and bit-identical
results. The remaining slices keep their own memory because they are all
live inside the scorer window.

## Execution

Queue mode runs everything on one stream in program order. That order is
what makes the shared slices above safe. Dual-stream prefetch (copying the
weights of layer *n+1* while layer *n* computes) is not part of the engine:
an attempt was removed after it failed to produce a correct training step on
every runtime it was tried on ([roadmap.md](roadmap.md)).

There is one device synchronization per training step and one before
teardown. No per-batch allocations happen anywhere in the training loop.

## What this does and does not enable

The formulas are parametric, but the arenas hold full activations: there is
no layer-input checkpointing yet. A model much larger than ModernBERT-large
(≈ 350 MiB of weights) will therefore see its automatic batch size shrink
to the floor and, past that, fall back to streaming. The engine has so far
only been exercised with models of a few hundred megabytes; multi-gigabyte
models are on the [roadmap](roadmap.md).
