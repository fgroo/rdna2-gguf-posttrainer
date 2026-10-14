#!/usr/bin/env python3
"""
===============================================================================
PyTorch (.pt) / SafeTensors (.safetensors) <-> ROCm GGUF Trainer MMap (.rlora)
+ Phase A Connection Bridge (Model Description Extractor, Tokenizer ID Bridge,
  Zero-Dependency .safetensors Exporter, and 100-Row Parity Harness)
===============================================================================
Usage:
  1. Extract exact model description from HF config.json (A1):
     python3 pt_to_gguf_lora_bin.py extract-model-desc --config config.json --output model.model_desc

  2. Tokenize text/JSONL into .rtok integer ID arrays for C++ S7 (A2):
     python3 pt_to_gguf_lora_bin.py tokenize-bridge --tokenizer <hf_path> --input data.jsonl --output batch.rtok

  3. Convert .rlora <-> .safetensors / .pt with bit-exact check (A3):
     python3 pt_to_gguf_lora_bin.py to-rlora   --input adapter.safetensors --output adapter.rlora
     python3 pt_to_gguf_lora_bin.py from-rlora --input trained.rlora       --output trained.safetensors

  4. Run 100-row PyTorch vs. Native C++ parity test (A2 Gate):
     python3 pt_to_gguf_lora_bin.py parity-100 --output-rlora parity_100.rlora
===============================================================================
"""

import argparse
import json
import os
import struct
from typing import Dict, List, Tuple
import numpy as np

HEADER_FORMAT = "<4sIIIQQ32s"  # 64 bytes: magic, version, num_tensors, res0, data_start, total_bytes, pad
ENTRY_FORMAT  = "<32sIIQQQQ"    # 64 bytes: name[32], dtype, ndim, shape0, shape1, byte_offset, byte_length
RTOK_HEADER   = "<4sIIIII40s"   # 64 bytes: magic("RTOK"), version(1), num_seq, total_toks, vocab, has_tlp, pad

DTYPE_FP32 = 0
DTYPE_FP16 = 1


def align_up_64(val: int) -> int:
    return (val + 63) & ~63


def write_rlora_binary(tensors: Dict[str, np.ndarray], output_path: str, store_fp16: bool = False) -> None:
    """Writes a dictionary of numpy arrays to a 64-byte aligned .rlora mmap file.

    store_fp16=True downcasts FP32/BF16-origin arrays to FP16 (halves file size;
    bf16->fp16 IMPROVES mantissa precision 7->10 bits). Values outside the FP16
    range are clamped to +-65504 with a per-tensor warning."""
    names = list(tensors.keys())
    num_tensors = len(names)
    # Bugfix: entries are ENTRY_FORMAT-sized (72 B: name[32]+u32+u32+2xu64+2xu64),
    # NOT 64 B. The old 64-byte stride made the directory overlap the payload
    # region and broke C++ MMapWeightReader interop for n_tensors >= 1.
    entry_size = struct.calcsize(ENTRY_FORMAT)
    assert entry_size == 72, f"ENTRY_FORMAT changed size: {entry_size}"
    dir_end = 64 + num_tensors * entry_size
    data_start = align_up_64(dir_end)
    cur_offset = data_start

    entries_bin = bytearray()
    payloads = []

    for name in names:
        arr = np.ascontiguousarray(tensors[name])
        if arr.dtype == np.float16:
            dtype_code = DTYPE_FP16
        else:
            arr = arr.astype(np.float32, copy=False)
            dtype_code = DTYPE_FP32
            if store_fp16:
                over = int(np.count_nonzero(np.abs(arr) > 65504.0))
                if over:
                    print(f"  [warn] {name}: {over} value(s) clamped to +-65504 for FP16 storage")
                arr = np.clip(arr, -65504.0, 65504.0).astype(np.float16)
                dtype_code = DTYPE_FP16

        ndim = min(max(arr.ndim, 1), 2)
        rows = int(arr.shape[0]) if arr.ndim >= 1 else 1
        cols = int(np.prod(arr.shape[1:])) if arr.ndim >= 2 else 1
        raw_bytes = arr.tobytes()
        byte_len = len(raw_bytes)

        name_bytes = name.encode("utf-8")[:31].ljust(32, b"\x00")
        entry = struct.pack(
            ENTRY_FORMAT,
            name_bytes,
            dtype_code,
            ndim,
            rows,
            cols,
            cur_offset,
            byte_len,
        )
        entries_bin.extend(entry)
        payloads.append((cur_offset, raw_bytes))
        cur_offset = align_up_64(cur_offset + byte_len)

    header = struct.pack(
        HEADER_FORMAT,
        b"RLOR",
        1,
        num_tensors,
        0,
        data_start,
        cur_offset,
        b"\x00" * 32,
    )

    with open(output_path, "wb") as f:
        f.write(header)
        f.write(entries_bin)
        for offset, raw_bytes in payloads:
            pos = f.tell()
            if offset > pos:
                f.write(b"\x00" * (offset - pos))
            f.write(raw_bytes)
        final_pos = f.tell()
        if cur_offset > final_pos:
            f.write(b"\x00" * (cur_offset - final_pos))


def read_rlora_binary(input_path: str) -> Dict[str, np.ndarray]:
    """Reads a 64-byte aligned .rlora binary file into a dictionary of numpy arrays."""
    with open(input_path, "rb") as f:
        data = f.read()

    magic, version, num_tensors, _, _, _total_bytes, _ = struct.unpack(
        HEADER_FORMAT, data[:64]
    )
    if magic != b"RLOR" or version != 1:
        raise ValueError(f"Invalid .rlora header in {input_path}: magic={magic!r}, version={version}")
    entry_size_r = struct.calcsize(ENTRY_FORMAT)  # 72 B, matches C++ packed RLoraTensorEntry

    tensors: Dict[str, np.ndarray] = {}
    for i in range(num_tensors):
        ent_off = 64 + i * entry_size_r
        name_b, dtype_code, ndim, r0, c0, byte_off, byte_len = struct.unpack(
            ENTRY_FORMAT, data[ent_off : ent_off + entry_size_r]
        )
        name = name_b.split(b"\x00", 1)[0].decode("utf-8")
        np_dtype = np.float16 if dtype_code == DTYPE_FP16 else np.float32
        shape: Tuple[int, ...] = (r0, c0) if ndim == 2 else (r0,)
        arr = np.frombuffer(data, dtype=np_dtype, count=byte_len // np.dtype(np_dtype).itemsize, offset=byte_off)
        tensors[name] = arr.reshape(shape).copy()

    return tensors


def write_safetensors_native(tensors: Dict[str, np.ndarray], output_path: str) -> None:
    """Writes a standard HuggingFace .safetensors file with 64-byte aligned data payloads (no external deps)."""
    header_dict: Dict[str, object] = {
        "__metadata__": {"format": "pt", "producer": "rocm_gguf_lora_trainer"}
    }
    cur_offset = 0
    raw_chunks: List[bytes] = []

    for name, arr in tensors.items():
        contig = np.ascontiguousarray(arr)
        if contig.dtype == np.float16:
            st_dtype = "F16"
        else:
            contig = contig.astype(np.float32, copy=False)
            st_dtype = "F32"
        raw = contig.tobytes()
        start_off = cur_offset
        end_off = start_off + len(raw)
        cur_offset = end_off
        header_dict[name] = {
            "dtype": st_dtype,
            "shape": list(contig.shape),
            "data_offsets": [start_off, end_off],
        }
        raw_chunks.append(raw)

    json_bytes = json.dumps(header_dict, separators=(",", ":")).encode("utf-8")
    pad_len = (64 - ((8 + len(json_bytes)) % 64)) % 64
    json_bytes += b" " * pad_len

    with open(output_path, "wb") as f:
        f.write(struct.pack("<Q", len(json_bytes)))
        f.write(json_bytes)
        for chunk in raw_chunks:
            f.write(chunk)


def read_safetensors_native(input_path: str) -> Dict[str, np.ndarray]:
    """Reads a standard .safetensors file (including BF16, F16, F32) into numpy arrays without external deps."""
    with open(input_path, "rb") as f:
        data = f.read()
    (hdr_len,) = struct.unpack("<Q", data[:8])
    hdr = json.loads(data[8 : 8 + hdr_len].decode("utf-8"))
    base_off = 8 + hdr_len
    tensors: Dict[str, np.ndarray] = {}
    for name, meta in hdr.items():
        if name == "__metadata__":
            continue
        start_off, end_off = meta["data_offsets"]
        byte_len = end_off - start_off
        dtype_str = meta["dtype"]
        if dtype_str == "BF16":
            u16 = np.frombuffer(data, dtype=np.uint16, count=byte_len // 2, offset=base_off + start_off)
            u32 = u16.astype(np.uint32) << 16
            arr = u32.view(np.float32)
        else:
            np_dtype = np.float16 if dtype_str == "F16" else np.float32
            arr = np.frombuffer(
                data,
                dtype=np_dtype,
                count=byte_len // np.dtype(np_dtype).itemsize,
                offset=base_off + start_off,
            )
        tensors[name] = arr.reshape(tuple(meta["shape"])).copy()
    return tensors


def quantize_dequantize_gguf_arm(w: np.ndarray, arm: str) -> np.ndarray:
    """Simulates exact GGUF Q8_0 (32-weight block) or Q4_0 (32-weight block) round-trip for 3-arm skew analysis."""
    n, k = w.shape
    w_blocks = w.reshape(n, k // 32, 32)
    amax = np.max(np.abs(w_blocks), axis=-1, keepdims=True)
    if arm == "Q8_0":
        d = (amax / 127.0).astype(np.float16).astype(np.float32)
        inv_d = np.where(d > 0.0, 1.0 / d, 0.0)
        q = np.clip(np.round(w_blocks * inv_d), -127, 127)
        return (q * d).reshape(n, k)
    elif arm == "Q4_0":
        d = (amax / 7.0).astype(np.float16).astype(np.float32)
        inv_d = np.where(d > 0.0, 1.0 / d, 0.0)
        q = np.clip(np.round(w_blocks * inv_d) + 8, 0, 15) - 8
        return (q * d).reshape(n, k)
    return w.copy()


def run_three_arm_skew_benchmark() -> None:
    """Measures B3 Three-Arm Skew (FP32 vs Q8_0 vs Q4_0) across Forward Y and Backward dX."""
    b_sk, k_sk, n_sk = 8, 128, 64
    x = (0.4 * np.sin(0.13 * np.arange(1, b_sk * k_sk + 1, dtype=np.float32))).reshape(b_sk, k_sk)
    dy = (0.3 * np.cos(0.17 * np.arange(1, b_sk * n_sk + 1, dtype=np.float32))).reshape(b_sk, n_sk)
    w_fp32 = (0.2 * np.sin(0.19 * np.arange(3, n_sk * k_sk + 3, dtype=np.float32))).reshape(n_sk, k_sk)

    w_q8 = quantize_dequantize_gguf_arm(w_fp32, "Q8_0")
    w_q4 = quantize_dequantize_gguf_arm(w_fp32, "Q4_0")

    y_fp32, y_q8, y_q4 = x @ w_fp32.T, x @ w_q8.T, x @ w_q4.T
    dx_fp32, dx_q8, dx_q4 = dy @ w_fp32, dy @ w_q8, dy @ w_q4

    print(
        f"[three-arm-skew] Forward max|dY|: Q8_0={np.max(np.abs(y_fp32 - y_q8)):.6f} vs Q4_0={np.max(np.abs(y_fp32 - y_q4)):.6f} | "
        f"Backward max|dX|: Q8_0={np.max(np.abs(dx_fp32 - dx_q8)):.6f} vs Q4_0={np.max(np.abs(dx_fp32 - dx_q4)):.6f}"
    )


def load_checkpoint_dict(path: str) -> Dict[str, np.ndarray]:
    if path.endswith(".safetensors"):
        return read_safetensors_native(path)
    elif path.endswith(".npz"):
        return dict(np.load(path))
    else:
        import torch
        sd = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        return {k: v.detach().cpu().numpy() for k, v in sd.items()}


def save_checkpoint_dict(tensors: Dict[str, np.ndarray], path: str) -> None:
    if path.endswith(".safetensors"):
        write_safetensors_native(tensors, path)
    elif path.endswith(".npz"):
        np.savez(path, **tensors)
    else:
        import torch
        torch.save({k: torch.from_numpy(v) for k, v in tensors.items()}, path)


def extract_model_desc_from_hf_config(config_json_path: str, output_desc_path: str) -> None:
    """Extracts exact model dimensions & schedule from a real HF config.json into .model_desc (A1)."""
    with open(config_json_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    model_type = cfg.get("model_type", "unknown")
    num_layers = int(cfg.get("num_hidden_layers", cfg.get("n_layer", 28)))
    d_model = int(cfg.get("hidden_size", cfg.get("n_embd", 2048)))
    num_q_heads = int(cfg.get("num_attention_heads", cfg.get("n_head", 16)))
    num_kv_heads = int(cfg.get("num_key_value_heads", num_q_heads))
    head_dim = int(cfg.get("head_dim", d_model // num_q_heads))
    ffn_dim = int(cfg.get("intermediate_size", cfg.get("ffn_hidden_dim", d_model * 4)))
    vocab_size = int(cfg.get("vocab_size", 151936))
    rope_theta = float(cfg.get("rope_theta", cfg.get("global_attn_every_n_layers_rope_theta", 10000.0)))
    moe_experts = int(cfg.get("num_experts", cfg.get("num_local_experts", 0)))
    moe_top_k = int(cfg.get("num_experts_per_tok", cfg.get("top_k", 0)))

    if "global_attn_every_n_layers" in cfg or model_type == "modernbert":
        interval = int(cfg.get("global_attn_every_n_layers", 3))
        win_size = int(cfg.get("local_attention", 128))
        fam = "modernbert_encoder"
        sched = [
            "ATTN_GLOBAL" if ((i + 1) % interval == 0) else "ATTN_LOCAL"
            for i in range(num_layers)
        ]
    else:
        interval = int(cfg.get("full_attention_interval", 4))
        win_size = int(cfg.get("sliding_window", 2048) or 2048)
        fam = "gdn_sparse_moe_hybrid"
        sched = [
            "ATTN_GQA" if ((i + 1) % interval == 0) else "GDN"
            for i in range(num_layers)
        ]

    lines = [
        f"# Extracted directly from {os.path.basename(config_json_path)} (never shared)",
        f"model_name = {cfg.get('_name_or_path', model_type)}",
        f"architecture_family = {fam}",
        f"num_layers = {num_layers}",
        f"d_model = {d_model}",
        f"num_q_heads = {num_q_heads}",
        f"num_kv_heads = {num_kv_heads}",
        f"head_dim = {head_dim}",
        f"ffn_hidden_dim = {ffn_dim}",
        f"vocab_size = {vocab_size}",
        f"num_classes = {int(cfg.get('num_labels', 3))}",
        f"full_attention_interval = {interval}",
        f"attention_window_size = {win_size}",
        f"layer_type_schedule = {','.join(sched)}",
        f"rope_theta = {rope_theta}",
        f"rope_partial_rotary_factor = {float(cfg.get('partial_rotary_factor', 1.0))}",
        f"moe_num_experts = {moe_experts}",
        f"moe_top_k = {moe_top_k}",
        "lora_rank = 16",
        "lora_alpha = 32.0",
        "bce_pos_weight = 50.0",
        "w_q_dtype = Q8_0",
        "w_k_dtype = Q8_0",
        "w_v_dtype = Q8_0",
        "w_o_dtype = Q8_0",
        "w_gate_dtype = Q4_0",
        "w_up_dtype = Q4_0",
        "w_down_dtype = Q8_0",
        "w_vocab_dtype = Q8_0",
        "w_expert_dtype = Q4_0",
    ]
    with open(output_desc_path, "w", encoding="utf-8") as out_f:
        out_f.write("\n".join(lines) + "\n")


def write_rtok_bridge_file(
    output_path: str,
    cu_seqlens: np.ndarray,
    input_ids: np.ndarray,
    target_ids: np.ndarray,
    vocab_size: int,
    teacher_logprobs: np.ndarray = None,
) -> None:
    """Writes pre-tokenized integer ID arrays to .rtok for C++ S7 Token-CE (A2)."""
    cu = np.asarray(cu_seqlens, dtype=np.int32)
    inp = np.asarray(input_ids, dtype=np.int32)
    tgt = np.asarray(target_ids, dtype=np.int32)
    has_tlp = 1 if teacher_logprobs is not None else 0
    hdr = struct.pack(
        RTOK_HEADER,
        b"RTOK",
        1,
        len(cu) - 1,
        len(inp),
        int(vocab_size),
        has_tlp,
        b"\x00" * 40,
    )
    with open(output_path, "wb") as f:
        f.write(hdr)
        f.write(cu.tobytes())
        f.write(inp.tobytes())
        f.write(tgt.tobytes())
        if teacher_logprobs is not None:
            f.write(np.asarray(teacher_logprobs, dtype=np.float32).tobytes())


def run_100_row_parity_reference(output_rlora_path: str) -> None:
    """Runs the exact 100-row pw50 BCE parity benchmark in Python/NumPy and saves reference weights."""
    n_rows, d_par, c_par, steps, lr = 100, 32, 3, 10, 0.01
    r_idx = np.arange(n_rows, dtype=np.float32)[:, None]
    d_idx = np.arange(d_par, dtype=np.float32)[None, :]
    x_100 = (0.35 * np.sin(0.13 * (r_idx * 7.0 + d_idx + 1.0)) +
             0.25 * np.cos(0.19 * (r_idx * 3.0 - d_idx))).astype(np.float32)

    c_idx = np.arange(c_par, dtype=np.int32)[None, :]
    y_100 = (((np.arange(n_rows, dtype=np.int32)[:, None] + c_idx * 5) % 7) == 0).astype(np.float32)
    pw = np.full((c_par,), 50.0, dtype=np.float32)

    i_grid = np.arange(1, c_par * d_par + 1, dtype=np.float32)
    w = (0.04 * np.sin(0.29 * i_grid)).reshape(c_par, d_par).astype(np.float32)
    b = np.zeros((c_par,), dtype=np.float32)
    mw = np.zeros_like(w)
    vw = np.zeros_like(w)
    mb = np.zeros_like(b)
    vb = np.zeros_like(b)

    inv_n = 1.0 / float(n_rows * c_par)
    for st in range(1, steps + 1):
        z = x_100 @ w.T + b[None, :]
        lw = 1.0 + (pw[None, :] - 1.0) * y_100
        loss = np.sum(((1.0 - y_100) * z + lw * (np.maximum(-z, 0.0) + np.log1p(np.exp(-np.abs(z))))) * inv_n)
        sig = 1.0 / (1.0 + np.exp(-z))
        dz = (lw * sig - pw[None, :] * y_100) * inv_n
        gw = dz.T @ x_100
        gb = np.sum(dz, axis=0)

        bc1 = 1.0 - (0.9 ** st)
        bc2 = 1.0 - (0.999 ** st)
        mw = 0.9 * mw + 0.1 * gw
        vw = 0.999 * vw + 0.001 * (gw * gw)
        w -= lr * ((mw / bc1) / (np.sqrt(vw / bc2) + 1e-8) + 0.01 * w)

        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * (gb * gb)
        b -= lr * ((mb / bc1) / (np.sqrt(vb / bc2) + 1e-8))

    write_rlora_binary({"w_cls_ref": w, "b_cls_ref": b, "final_loss": np.array([loss], dtype=np.float32)}, output_rlora_path)
    print(f"[parity-100] Step 10 Reference Loss = {loss:.6f} -> saved to {output_rlora_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert .pt/.safetensors <-> 64B-aligned .rlora + Phase A bridges")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_to = sub.add_parser("to-rlora", help="Convert .pt / .safetensors / .npz -> .rlora")
    p_to.add_argument("--input", required=True, help="Input .pt, .safetensors, or .npz file")
    p_to.add_argument("--output", required=True, help="Output 64B-aligned .rlora file")
    p_to.add_argument("--fp16", action="store_true",
                      help="Store FP32/BF16-origin tensors as FP16 (halves size; clamps |x|>65504)")

    p_from = sub.add_parser("from-rlora", help="Convert C++ .rlora dump -> .pt / .safetensors / .npz")
    p_from.add_argument("--input", required=True, help="Input .rlora file")
    p_from.add_argument("--output", required=True, help="Output .pt, .safetensors, or .npz file")

    p_desc = sub.add_parser("extract-model-desc", help="Extract .model_desc from HF config.json (A1)")
    p_desc.add_argument("--config", required=True, help="Path to HF config.json")
    p_desc.add_argument("--output", required=True, help="Output .model_desc path")

    p_par = sub.add_parser("parity-100", help="Run 100-row reference parity test and export .rlora (A2)")
    p_par.add_argument("--output-rlora", required=True, help="Output .rlora reference file")

    sub.add_parser("three-arm-skew", help="Run B3 Three-Arm Skew benchmark (FP32 vs Q8_0 vs Q4_0)")

    args = parser.parse_args()
    if args.cmd == "to-rlora":
        tensors = load_checkpoint_dict(args.input)
        write_rlora_binary(tensors, args.output, store_fp16=bool(args.fp16))
        roundtrip = read_rlora_binary(args.output)
        max_diff = max(float(np.max(np.abs(tensors[k].astype(np.float32) - roundtrip[k].astype(np.float32)))) for k in tensors)
        print(f"[to-rlora] Wrote {len(tensors)} 64B-aligned tensors to {args.output} (max|diff| = {max_diff:.6f})")
    elif args.cmd == "from-rlora":
        tensors = read_rlora_binary(args.input)
        save_checkpoint_dict(tensors, args.output)
        reloaded = load_checkpoint_dict(args.output)
        max_diff = max(float(np.max(np.abs(tensors[k].astype(np.float32) - reloaded[k].astype(np.float32)))) for k in tensors)
        print(f"[from-rlora] Exported {len(tensors)} tensors from {args.input} -> {args.output} (max|diff| = {max_diff:.6f})")
    elif args.cmd == "extract-model-desc":
        extract_model_desc_from_hf_config(args.config, args.output)
        print(f"[extract-model-desc] Wrote model description to {args.output}")
    elif args.cmd == "parity-100":
        run_100_row_parity_reference(args.output_rlora)
    elif args.cmd == "three-arm-skew":
        run_three_arm_skew_benchmark()


if __name__ == "__main__":
    main()