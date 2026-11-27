# ROCm aligned-store defect: probe and runtime patch

A HIP program on ROCm 10.1.0 (HIP 7.16.0) can crash at startup inside the
runtime library itself, before any of its own kernels run, because the
runtime zero-fills an internal object with *aligned* 256-bit stores on
memory that is only 16-byte aligned. Whether a given launch crashes depends
on the layout of its environment and arguments. Background:
[docs/stability-rocm.md](../../docs/stability-rocm.md).

This directory has two small tools for it. Both are standalone; nothing here
is built by `build.sh`.

## `probe.cpp` — does this launch hit the defect?

It performs the startup sequence a typical HIP program performs — device
properties, memory info, a pinned host allocation, a device allocation, a
large copy, two stream creations, an event round trip — and prints a line
after every step, so if it dies the last line names the step.

```bash
hipcc -O2 -std=c++17 -o /tmp/rocm-probe probe.cpp
/tmp/rocm-probe            # exit 0 and "ROCM10-PROBE PASS": this launch is clean
```

A segmentation fault is the defect. Repeat a few times: for one code path
the outcome is random per launch.

## `patch_vmovdqa.py` — make a copy of the runtime that cannot fault

Rewrites every aligned 256-bit `vmovdqa` load and store in a *copy* of
`libamdhip64.so.7` to the unaligned form `vmovdqu`. The two instructions
differ only in their alignment requirement; results are identical. The
installed runtime is not modified.

```bash
python3 patch_vmovdqa.py                      # writes ./libamdhip64.so.7.patched
LD_PRELOAD=$PWD/libamdhip64.so.7.patched /tmp/rocm-probe
```

The script finds the installed `libamdhip64.so.7.*` under `/opt/rocm` by
itself; pass a different library as the first argument. The patched copy
must come from the same ROCm installation it is used with — re-run the
script after every ROCm upgrade.

On the machine this was developed on, the patched copy turned ten of ten
crashing probe launches into ten clean ones, and the trainer's gate suite
and queue-mode training ran normally under it.

## When you do not need this

ROCm 7.2 does not have the defect: the probe passes on every run. The
trainer avoids it by default anyway (queue mode creates no streams).
