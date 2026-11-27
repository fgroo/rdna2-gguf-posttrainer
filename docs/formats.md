# File formats

All multi-byte values are little-endian.

## Model description (`.model_desc`)

A text file of `key = value` lines. `#` starts a comment, `:` works in
place of `=`. A ready example is
[examples/model_desc/modernbert-large-q8_0.model_desc](../examples/model_desc/modernbert-large-q8_0.model_desc).

| Key | Hugging Face alias accepted | Meaning |
|---|---|---|
| `model_name` | `name`, `model_id`, `_name_or_path` | label |
| `architecture_family` | `model_type` | `modernbert_encoder` selects local/global attention layers; anything else selects the Gated DeltaNet / grouped-query schedule |
| `num_layers` | `num_hidden_layers` | |
| `d_model` | `hidden_size` | |
| `num_q_heads` | `num_attention_heads` | |
| `num_kv_heads` | `num_key_value_heads` | fewer than `num_q_heads` enables grouped-query attention |
| `head_dim` | | |
| `ffn_hidden_dim` | `intermediate_size` | |
| `vocab_size` | | |
| `num_classes` | `num_labels` | classifier head size |
| `full_attention_interval` | `global_attn_every_n_layers` | every n-th layer attends globally |
| `attention_window_size` | `local_attention` | sliding window of the other layers |
| `layer_type_schedule` | | comma list: `ATTN_GLOBAL`, `ATTN_LOCAL`, `GDN`, `ATTN_GQA`; a shorter list is extended automatically |
| `rope_theta`, `local_rope_theta`, `rope_partial_rotary_factor` | | |
| `moe_num_experts`, `moe_top_k` | | 0 disables MoE |
| `lora_rank`, `lora_alpha` | | |
| `bce_pos_weight` | | positive-class weight of the classifier loss |
| `learning_rate` | `base_lr` | if absent, a depth/width-calibrated default is derived |
| `max_grad_norm` | | |
| `w_q_dtype`, `w_k_dtype`, `w_v_dtype`, `w_o_dtype`, `w_gate_dtype`, `w_up_dtype`, `w_down_dtype`, `w_vocab_dtype`, `w_expert_dtype` | | one of `Q8_0`, `Q4_0`, `Q4_K`, `IQ3_XXS`, `IQ1_S` |

Run the program with **no** arguments and it uses
`served_model_runtime.model_desc` in the current directory, writing a small
default description first if that file does not exist.

## Frozen weights (`.safetensors`)

A standard safetensors file with F32 (or F16) tensors. Queue mode loads
these names; `{l}` is the layer index:

| Tensor | Shape |
|---|---|
| `encoder.embeddings.tok_embeddings.weight` | vocab_size × d_model |
| `encoder.embeddings.norm.weight` | d_model |
| `encoder.final_norm.weight` | d_model |
| `encoder.layers.{l}.attn.Wqkv.weight` | (d_model + 2 · d_kv) × d_model, rows q, k, v |
| `encoder.layers.{l}.attn.Wo.weight` | d_model × d_model |
| `encoder.layers.{l}.mlp.Wi.weight` | 2 · ffn_hidden_dim × d_model, gate rows then up rows |
| `encoder.layers.{l}.mlp.Wo.weight` | d_model × ffn_hidden_dim |
| `encoder.layers.{l}.attn_norm.weight` | d_model |
| `encoder.layers.{l}.mlp_norm.weight` | d_model |

The tensors are quantized on the host into the format named in the model
description before they are uploaded.

`verification/gen_green_workload.py` writes a complete small example.

## Training data (`.rtok`, version 2)

A token-id file holding packed sequences:

| Field | Type | Count |
|---|---|---|
| magic `RTOK`, version (2), `num_sequences`, `total_tokens`, `vocab_size`, `has_teacher_lp` | 4-byte characters, then five `uint32` | 64-byte header including padding |
| sequence offsets | `int32` | num_sequences + 1, starting at 0 and ending at total_tokens |
| token ids | `int32` | total_tokens |
| target ids (legacy, ignored) | `int32` | total_tokens |
| marker count | `int32` | per sequence |
| gold option | `int32` | per sequence |
| question type | `int32` | per sequence |
| marker positions | `int32` | sum of marker counts; positions relative to the sequence start |

A sequence without markers is invalid and is rejected.

## Checkpoints (`.rlora`)

A 64-byte-aligned container for named FP32/FP16 tensors, memory-mappable:

| Field | Type |
|---|---|
| magic, version, tensor count, reserved, data start, total bytes, padding | 4 + 4 + 4 + 4 + 8 + 8 + 32 bytes |
| per tensor: name (32 bytes, NUL-padded), dtype (0 = FP32, 1 = FP16), ndim, shape0, shape1, byte offset, byte length | 64 bytes |

A training checkpoint holds `__ckpt_meta__` (step, data position, layer
count and dimensions as eight `int32`), the classifier head and final norm
with their AdamW moments, and for every layer `L{l}.*`: the embedding gate,
both norm gains, and the A/B matrices of the q, v and down LoRA adapters,
each with its moments.

Queue mode does not write `.rlora` files: its rolling checkpoints and
per-epoch exports are `.safetensors` files (listed in the README).

`tools/pytorch_safetensors_to_64b_aligned_mmap_rlora_converter.py` converts
between `.rlora`, `.safetensors`, `.pt` and `.npz`.

## Routing-predictor exports

Trace inputs and the `.npz` export of the predictor head are described in
[predictor-head.md](predictor-head.md).
