#!/usr/bin/env bash
# Build rdna2-gguf-posttrainer.
#
#   ./build.sh          both targets
#   ./build.sh gpu      build/rdna2-gguf-posttrainer      (HIP; needs a ROCm installation)
#   ./build.sh cpu      build/rdna2-gguf-posttrainer-cpu  (OpenMP host build; no ROCm needed)
#
# GPU_ARCH overrides the HIP offload target (default gfx1030: Radeon RX 6800 / 6900).
#
# -mavx2 -mf16c -mfma are required for BOTH targets: they enable the host
# AVX2 + F16C dot paths. Without them the host side silently falls back to
# scalar code.
set -euo pipefail
cd "$(dirname "$0")"

SRC="src/main.cpp"
OUT="build"
GPU_ARCH="${GPU_ARCH:-gfx1030}"
FLAGS=(-O3 -std=c++17 -fopenmp -mavx2 -mf16c -mfma)
target="${1:-all}"

case "$target" in
  gpu|cpu|all) ;;
  *) echo "usage: $0 [gpu|cpu|all]" >&2; exit 2 ;;
esac
mkdir -p "$OUT"
# Remove previous binaries first: a failed build must never leave a stale
# binary that looks like a fresh one.
rm -f "$OUT/rdna2-gguf-posttrainer" "$OUT/rdna2-gguf-posttrainer-cpu"

if [[ "$target" == cpu || "$target" == all ]]; then
  echo "[build] cpu -> $OUT/rdna2-gguf-posttrainer-cpu"
  g++ "${FLAGS[@]}" -o "$OUT/rdna2-gguf-posttrainer-cpu" "$SRC" -lpthread
fi

if [[ "$target" == gpu || "$target" == all ]]; then
  if ! command -v hipcc >/dev/null; then
    echo "[build] hipcc not found (ROCm not installed?) — './build.sh cpu' builds the host target" >&2
    exit 1
  fi
  echo "[build] gpu -> $OUT/rdna2-gguf-posttrainer ($GPU_ARCH)"
  hipcc "${FLAGS[@]}" --offload-arch="$GPU_ARCH" -o "$OUT/rdna2-gguf-posttrainer" "$SRC" -lpthread
fi

echo "[build] done"
