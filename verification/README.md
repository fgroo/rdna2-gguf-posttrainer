# Verification helpers

Synthetic workloads and procedures used to check a build. All generators
are plain Python 3; two of them need NumPy. Each creates its output
directory.

| Script | Needs | Purpose |
|---|---|---|
| `gen_green_workload.py <outdir> [--soak]` | standard library | The small model used for **GPU** smoke tests and soaks: two layers, d_model 256. `--soak` adds a 300-sequence training file. |
| `gen_tiny_workload.py <outdir>` | NumPy | A still smaller model (d_model 128) with a ~41k-token training set, for **host-build** bit-diffs. Do not use it on a GPU: it produces NaN scores there. |
| `gen_accum_pair.py <outdir>` | NumPy | Two datasets for comparing the two gradient paths (single batch vs `--grad-accum`); uses the tiny model's weights and description. |
| `gen_edge_cases.py <outdir> [--stress]` | standard library | Out-of-contract datasets that must be refused with exit code 2; with `--stress` also the long-sequence stress input. |
| `compare_exports.py <runA> <runB>` | standard library | Compares two queue-mode output directories tensor by tensor — largest difference and cosine similarity, weights and gradients summarized separately. |

`--batch-tokens` is only a lower bound for the automatic batch size. To
force small batches, lower the upper bound with `--batch-tokens-cap`.

## GPU smoke (the minimum before trusting a GPU build)

```bash
./build.sh gpu
python3 verification/gen_green_workload.py /tmp/rgp-smoke --soak
B=./build/rdna2-gguf-posttrainer
W="/tmp/rgp-smoke/tiny.safetensors --desc /tmp/rgp-smoke/tiny.desc"
$B --weights $W --rtok /tmp/rgp-smoke/train_soak.rtok --val-rtok /tmp/rgp-smoke/val.rtok \
   --out /tmp/rgp-smoke/run-resident --epochs 1 --batch-tokens 256 --batch-tokens-cap 256
$B --weights $W --rtok /tmp/rgp-smoke/train_soak.rtok --val-rtok /tmp/rgp-smoke/val.rtok \
   --out /tmp/rgp-smoke/run-stream --epochs 1 --batch-tokens 256 --batch-tokens-cap 256 --force-streaming
```

Both runs must exit 0 with a finite `val NLL`. The first logs
`residency: RESIDENT`, the second `residency: STREAMING`. Each trains
15 batches and reports throughput every ten steps (about 22 steps per
second for these 256-token batches on an RX 6800; a far higher rate means
GPU work is not happening — see docs/stability-rocm.md).

To compare two runs — the same command twice, or resident against
streaming — run `python3 verification/compare_exports.py <runA> <runB>`:
it prints the largest difference and the cosine similarity per file. The
host build gives exactly identical files. On a GPU (RX 6800) two runs of
the same command differ by at most about 5e-3 in trained weights, 6e-3 in
gradients and 1e-3 in optimizer moments, while the fitted calibration
temperature moves by up to about 0.5; anything well beyond that deserves a
look.

## Refusals must happen before any upload

These checks run on the host, so either binary can be used. Each command
must print a reason and exit with code 2:

```bash
python3 verification/gen_green_workload.py /tmp/rgp-smoke
python3 verification/gen_edge_cases.py /tmp/rgp-edge
B=./build/rdna2-gguf-posttrainer
E="--weights /tmp/rgp-smoke/tiny.safetensors --desc /tmp/rgp-smoke/tiny.desc --epochs 1 --batch-tokens 256 --batch-tokens-cap 256"
$B $E --rtok /tmp/rgp-edge/seq_over_bt.rtok   --out /tmp/rgp-edge/o1   # sequence longer than the batch
$B $E --rtok /tmp/rgp-edge/seq_over_3840.rtok --out /tmp/rgp-edge/o2   # sequence over 3840 tokens
$B $E --rtok /tmp/rgp-edge/zero_marker.rtok   --out /tmp/rgp-edge/o3   # sequence without option markers
$B --weights /tmp/rgp-smoke/tiny.safetensors --desc /tmp/rgp-smoke/tiny.desc \
   --rtok /tmp/rgp-smoke/train.rtok --out /tmp/rgp-edge/o4 --batch-tokens-cap 40000   # cap above 32768
```

## Host-build bit-diff (behavior-preserving changes)

Run the same workload through the host build of the old and the new source
and compare everything they export, byte for byte:

```bash
python3 verification/gen_tiny_workload.py /tmp/rgp-diff
g++ -O3 -std=c++17 -fopenmp -mavx2 -mf16c -mfma -o /tmp/rgp-diff/old path/to/old/trainer.cpp -lpthread
./build.sh cpu
D="--weights /tmp/rgp-diff/tiny_weights.safetensors --desc /tmp/rgp-diff/tiny.model_desc --val-rtok /tmp/rgp-diff/tiny_val.rtok"
OMP_NUM_THREADS=8 /tmp/rgp-diff/old $D --rtok /tmp/rgp-diff/tiny_train.rtok --out /tmp/rgp-diff/run-old --epochs 2
OMP_NUM_THREADS=8 ./build/rdna2-gguf-posttrainer-cpu $D --rtok /tmp/rgp-diff/tiny_train.rtok --out /tmp/rgp-diff/run-new --epochs 2
for f in $(ls /tmp/rgp-diff/run-old); do cmp /tmp/rgp-diff/run-old/$f /tmp/rgp-diff/run-new/$f && echo "identical: $f"; done
```

Any difference means the change altered numerics. Limit OpenMP threads when
the machine is busy.

The gate suite on the GPU is still required afterwards: a byte-identical
host run shows the *math* is unchanged, not that GPU kernels and memory
layout are.

## Comparing the two gradient paths

With `--grad-accum 1` the loss gradient is divided by the question count
before the FP16 backward kernels; with K > 1 that division happens at the
optimizer step. Both compute the same objective, so for a small batch their
exports agree to rounding, and the comparison widens as batches hold more
questions:

```bash
python3 verification/gen_tiny_workload.py /tmp/rgp-diff
python3 verification/gen_accum_pair.py /tmp/rgp-acc
B=./build/rdna2-gguf-posttrainer-cpu
D="--weights /tmp/rgp-diff/tiny_weights.safetensors --desc /tmp/rgp-diff/tiny.model_desc --epochs 1"
$B $D --rtok /tmp/rgp-acc/accumA.rtok --out /tmp/rgp-acc/run-K1 --grad-accum 1
$B $D --rtok /tmp/rgp-acc/accumA.rtok --out /tmp/rgp-acc/run-K2 --grad-accum 2
```

`accumA.rtok` holds 1024 questions; `accumB.rtok` the same sequences twice
(two micro-batches at K = 2, which must give exactly twice one
micro-batch's gradient). On the current code the two exports above differ in
gradient direction — the known issue described in the README. Once the
normalization is unified they should become identical, which makes this the
regression test for that fix.
