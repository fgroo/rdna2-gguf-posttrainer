/*
 * rdna2-gguf-posttrainer — post-training for GGUF-quantized transformers on
 * AMD RDNA2 (gfx1030), plus an OpenMP host build that runs with no GPU.
 *
 * One source, compiled two ways (see build.sh):
 *   hipcc -O3 -std=c++17 --offload-arch=gfx1030 -fopenmp -mavx2 -mf16c -mfma
 *   g++   -O3 -std=c++17                        -fopenmp -mavx2 -mf16c -mfma
 * (-mavx2 -mf16c -mfma enable the host SIMD path; without them the host
 * build silently falls back to scalar dots). Every GPU API used here has a
 * host stub, so the host build needs no ROCm installation.
 *
 * What it trains: LoRA adapters, norm gains, per-layer embedding gates and
 * full-rank heads on top of a FROZEN GGUF-quantized base model (Q8_0, Q4_0,
 * Q4_K, IQ3_XXS, IQ1_S). Base weights are never updated. Objectives: SFT
 * (token cross-entropy, option-marker cross-entropy, BCE), RL (GRPO with PPO
 * clipping and a reference-KL term) and on-policy distillation (MOPD).
 *
 * Modes:
 *   <model.desc>                              self-test: gate suite, PARTs 1-9
 *   --weights --rtok [--val-rtok] --out ...   queue mode: option-marker head
 *   --predictor-train ...                     low-rank routing-predictor head
 *
 * Overview and quickstart: README.md. Design notes: docs/. History: CHANGELOG.md. *
 * Layout: the program is one translation unit, split into module headers
 * that are included below in dependency order. They are deliberately not
 * self-contained; include this file, never a single module. main() lives in
 * main.cpp.
 */
#pragma once

#include "platform/hip_compat.h"
#include "platform/device_buffer.h"
#include "quant/fp16.h"
#include "kernels/vector.h"
#include "kernels/intrinsics.h"
#include "quant/blocks.h"
#include "kernels/gguf_gemm.h"
#include "kernels/lora_gemm.h"
#include "kernels/dense_gemm.h"
#include "kernels/transformer.h"
#include "quant/quantize.h"
#include "model/weight_types.h"
#include "kernels/windowed_attention.h"
#include "model/model_desc.h"
#include "engine/weights.h"
#include "engine/layer_forward.h"
#include "objectives/losses.h"
#include "core/metrics.h"
#include "io/weight_files.h"
#include "io/token_data.h"
#include "io/npz.h"
#include "train/checkpoint.h"
#include "cli/options.h"
#include "io/weights_safetensors.h"
#include "io/token_data_v2.h"
#include "kernels/head_fp32.h"
#include "queue/head.h"
#include "queue/option_marker.h"
#include "host/simd.h"
#include "platform/rt_assert.h"
#include "queue/queue_mode.h"
#include "predictor/predictor.h"
