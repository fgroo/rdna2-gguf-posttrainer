# Contributing

## Definition of done

A change is done when all of this holds:

1. **Both targets build**: `./build.sh` (HIP and host).
2. **The gate suite passes on the GPU** — exit code 0 with the `[Success]`
   line. Run it twice for anything that touches kernels, memory layout or
   the optimizer. See [docs/verification.md](docs/verification.md).
3. **Queue-mode smoke passes on the GPU**, resident *and* with
   `--force-streaming`: finite validation NLL, exit code 0.
4. **Behavior-preserving changes prove it**: the host build produces
   byte-identical checkpoints before and after
   ([verification/README.md](verification/README.md)).

Evidence from the CPU build alone never counts as verification of GPU
behavior — the host build executes no GPU code. It is the fast check you run
between steps.

If you have no suitable GPU, say so in the pull request and mark the change
as unverified; do not describe it as tested.

## Branches

This repository holds released versions only: `main` and tags. Day-to-day
development — the integration branch and every GPU-gated commit leading up
to a release — happens in a separate repository; each release arrives here
as a fast-forward of `main`. Pull requests against `main` are welcome and
go through the same checks.

## House rules

- No new dependencies beyond HIP, OpenMP and pthread in the trainer itself.
- Keep serialized names stable: tensor names, file-format fields, checkpoint
  keys and exported config keys are consumed by other tools.
- 64-bit index arithmetic everywhere, persistent allocations, no per-batch
  allocation churn — see [docs/stability-rocm.md](docs/stability-rocm.md).
  These rules exist because each of them corresponds to a crash observed on
  real hardware.
- Comments explain *why*, not *what*. Reference documents by path, never by
  line number.

## Reporting a problem

Include the GPU model, the ROCm/HIP version (`hipcc --version`), the exact
command line, the complete program output, and whether the gate suite passes
on your machine.
