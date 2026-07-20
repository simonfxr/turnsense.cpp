#!/usr/bin/env python3
"""
turnsense ONNX-to-GGUF converter.

Converts a turnsense LoRA-finetuned ONNX model (SmolLM2-135M architecture)
to GGUF v3 format with merged LoRA weights.

Supports:
  --type f32   : FP32 weights (from model_preprocessed.onnx)
  --type q8_0  : Q8_0 quantized weights (quantize merged FP32 from either source)

Usage:
  python -m tools.converter.convert --model-dir models/ --type f32 --output model.gguf
  python -m tools.converter.convert --model-dir models/ --type q8_0 --output model_q8.gguf
  python -m tools.converter.convert --model-dir models/ --type q8_0 --source quantized --output model_q8.gguf
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import List

import numpy as np

from .onnx_parser import (
    OnnxModelParser, N_LAYERS, HIDDEN_SIZE, INTERMEDIATE_SIZE,
    NUM_HEADS, NUM_KV_HEADS, HEAD_DIM, VOCAB_SIZE, NUM_LABELS, PROJ_SHAPES,
)
from .gguf_writer import (
    GGUFWriter, GGML_TYPE_F32, GGML_TYPE_Q8_0,
)
from .quantize import quantize_q8_0_fast

PINNED_SOURCE_HASHES = {
    "preprocessed": "ef6f383f3b15d3ff1477d690aed80dbfc7915f121f975457feef08b4b02804ba",
    "quantized": "a423adf55f5f33cf4ee9e3fe73ec133d0106affae3aa14693417b4a1c79e2df8",
}
PINNED_TOKENIZER_HASH = (
    "f41789312f1e8ba7c3d23aed1506bafa29e298c0061d9c6bdc002bde3ef620b3"
)


# GGUF tensor names following llama.cpp convention
def _tensor_name_embed() -> str:
    return "token_embd.weight"

def _tensor_name_attn_norm(layer: int) -> str:
    return f"blk.{layer}.attn_norm.weight"

def _tensor_name_ffn_norm(layer: int) -> str:
    return f"blk.{layer}.ffn_norm.weight"

def _tensor_name_output_norm() -> str:
    return "output_norm.weight"

def _tensor_name_score() -> str:
    return "classifier.weight"

# Projection tensor names
PROJ_GGUF_NAMES = {
    "q_proj": "attn_q.weight",
    "k_proj": "attn_k.weight",
    "v_proj": "attn_v.weight",
    "o_proj": "attn_output.weight",
    "gate_proj": "ffn_gate.weight",
    "up_proj": "ffn_up.weight",
    "down_proj": "ffn_down.weight",
}


def compute_file_sha256(path: str) -> str:
    """Compute SHA256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def load_tokenizer(model_dir: str) -> dict:
    """Load and parse tokenizer.json."""
    tok_path = os.path.join(model_dir, "tokenizer.json")
    if not os.path.exists(tok_path):
        raise FileNotFoundError(f"tokenizer.json not found in {model_dir}")
    with open(tok_path) as f:
        return json.load(f)


def load_tokenizer_config(model_dir: str) -> dict:
    """Load tokenizer_config.json."""
    cfg_path = os.path.join(model_dir, "tokenizer_config.json")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"tokenizer_config.json not found in {model_dir}")
    with open(cfg_path) as f:
        return json.load(f)


def write_tokenizer_metadata(writer: GGUFWriter, model_dir: str):
    """Embed tokenizer vocabulary, merges, and special token data into GGUF metadata."""
    tokenizer = load_tokenizer(model_dir)
    tok_config = load_tokenizer_config(model_dir)

    model_data = tokenizer.get("model", {})
    vocab = model_data.get("vocab", {})
    merges = model_data.get("merges", [])

    # Build token list ordered by ID
    # vocab is {token_str: id}
    max_id = max(vocab.values()) if vocab else 0
    n_vocab = max_id + 1

    # Create ordered token list
    tokens: List[str] = [""] * n_vocab
    scores: List[float] = [0.0] * n_vocab
    token_types: List[int] = [0] * n_vocab  # 0=normal, 1=unknown, 2=control, 3=user_defined, 4=unused, 5=byte

    for token_str, token_id in vocab.items():
        tokens[token_id] = token_str
        # BPE: score is negative merge priority (lower = more common)
        scores[token_id] = -float(token_id)

    # Mark special tokens
    added_tokens = tokenizer.get("added_tokens", [])
    for at in added_tokens:
        tid = at["id"]
        tokens[tid] = at["content"]
        if at.get("special", False):
            token_types[tid] = 2  # control token
        scores[tid] = -float(tid)

    # Tokenizer type
    writer.add_kv_str("tokenizer.ggml.model", "gpt2")

    # Token data
    writer.add_kv_arr_str("tokenizer.ggml.tokens", tokens)
    writer.add_kv_arr_f32("tokenizer.ggml.scores", scores)
    writer.add_kv_arr_i32("tokenizer.ggml.token_type", token_types)

    # Merges
    merge_strings = [f"{p[0]} {p[1]}" if isinstance(p, list) else p for p in merges]
    writer.add_kv_arr_str("tokenizer.ggml.merges", merge_strings)

    # Special token IDs
    # BOS = <|im_start|> = 1, EOS = <|im_end|> = 2, UNK = <|endoftext|> = 0
    bos_token = tok_config.get("bos_token", "")
    if isinstance(bos_token, dict):
        bos_token = bos_token.get("content", "")
    eos_token = tok_config.get("eos_token", "")
    if isinstance(eos_token, dict):
        eos_token = eos_token.get("content", "")
    unk_token = tok_config.get("unk_token", "")
    if isinstance(unk_token, dict):
        unk_token = unk_token.get("content", "")
    pad_token = tok_config.get("pad_token", "")
    if isinstance(pad_token, dict):
        pad_token = pad_token.get("content", "")

    # Find token IDs
    bos_id = vocab.get(bos_token, next((t["id"] for t in added_tokens if t["content"] == bos_token), 1))
    eos_id = vocab.get(eos_token, next((t["id"] for t in added_tokens if t["content"] == eos_token), 2))
    unk_id = vocab.get(unk_token, next((t["id"] for t in added_tokens if t["content"] == unk_token), 0))
    pad_id = vocab.get(pad_token, next((t["id"] for t in added_tokens if t["content"] == pad_token), eos_id))

    writer.add_kv_u32("tokenizer.ggml.bos_token_id", bos_id)
    writer.add_kv_u32("tokenizer.ggml.eos_token_id", eos_id)
    writer.add_kv_u32("tokenizer.ggml.unknown_token_id", unk_id)
    writer.add_kv_u32("tokenizer.ggml.padding_token_id", pad_id)

    # Chat template
    chat_template = tok_config.get("chat_template", "")
    if chat_template:
        writer.add_kv_str("tokenizer.chat_template", chat_template)

    print(f"  Tokenizer: {n_vocab} tokens, {len(merges)} merges")
    print(f"  Special tokens: BOS={bos_id} EOS={eos_id} UNK={unk_id} PAD={pad_id}")


def write_architecture_metadata(writer: GGUFWriter, source_hash: str, source_variant: str, quant_type: str):
    """Write model architecture metadata."""
    writer.add_kv_str("general.architecture", "turnsense")
    writer.add_kv_str("general.name", "turnsense-v1")
    writer.add_kv_str("general.description", "TurnSense end-of-utterance classifier (SmolLM2-135M + LoRA)")
    writer.add_kv_u32("general.file_type", 0 if quant_type == "f32" else 7)  # 0=F32, 7=Q8_0
    writer.add_kv_u32("turnsense.file_version", 1)

    # Architecture parameters
    writer.add_kv_u32("turnsense.block_count", N_LAYERS)
    writer.add_kv_u32("turnsense.context_length", 256)
    writer.add_kv_u32("turnsense.embedding_length", HIDDEN_SIZE)
    writer.add_kv_u32("turnsense.feed_forward_length", INTERMEDIATE_SIZE)
    writer.add_kv_u32("turnsense.attention.head_count", NUM_HEADS)
    writer.add_kv_u32("turnsense.attention.head_count_kv", NUM_KV_HEADS)
    writer.add_kv_u32("turnsense.attention.key_length", HEAD_DIM)
    writer.add_kv_u32("turnsense.attention.value_length", HEAD_DIM)
    writer.add_kv_f32("turnsense.attention.layer_norm_rms_epsilon", 1e-5)
    writer.add_kv_f32("turnsense.rope.freq_base", 100000.0)
    writer.add_kv_u32("turnsense.vocab_size", VOCAB_SIZE)
    writer.add_kv_str("turnsense.prompt_prefix", "<|user|> ")

    # Classifier metadata
    writer.add_kv_u32("classifier.num_labels", NUM_LABELS)
    writer.add_kv_arr_str("classifier.labels", ["NON_EOU", "EOU"])

    # Source provenance
    writer.add_kv_str("general.source.hash_sha256", source_hash)
    writer.add_kv_str("general.source.variant", source_variant)
    writer.add_kv_str("general.source.revision", "1ddc8f679abf3d9a42a93373b0e709f0c9d7fe63")
    writer.add_kv_str("general.quantization", quant_type)


def convert(
    model_dir: str,
    output_path: str,
    quant_type: str = "f32",
    source: str = "auto",
    allow_unpinned: bool = False,
):
    """
    Main conversion pipeline.

    Args:
        model_dir: Directory containing ONNX model + tokenizer files
        output_path: Output GGUF file path
        quant_type: "f32" or "q8_0"
        source: "preprocessed", "quantized", or "auto"
    """
    start_time = time.time()

    # Determine source ONNX file
    fp32_path = os.path.join(model_dir, "model_preprocessed.onnx")
    quant_path = os.path.join(model_dir, "model_quantized.onnx")

    if source == "auto":
        if quant_type == "f32":
            source = "preprocessed"
        else:
            # For Q8_0 output, prefer quantized source if available
            source = "quantized" if os.path.exists(quant_path) else "preprocessed"

    if source == "preprocessed":
        onnx_path = fp32_path
        is_quantized = False
    elif source == "quantized":
        onnx_path = quant_path
        is_quantized = True
    else:
        raise ValueError(f"Unknown source: {source}")

    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    source_variant = f"{'quantized' if is_quantized else 'fp32'}-onnx"
    source_hash = compute_file_sha256(onnx_path)
    tokenizer_hash = compute_file_sha256(
        os.path.join(model_dir, "tokenizer.json"))
    if not allow_unpinned:
        expected_source_hash = PINNED_SOURCE_HASHES[source]
        if source_hash != expected_source_hash:
            raise ValueError(
                f"source model SHA-256 mismatch: expected "
                f"{expected_source_hash}, got {source_hash}; use "
                f"--allow-unpinned only for an intentionally compatible model")
        if tokenizer_hash != PINNED_TOKENIZER_HASH:
            raise ValueError(
                f"tokenizer SHA-256 mismatch: expected "
                f"{PINNED_TOKENIZER_HASH}, got {tokenizer_hash}; use "
                f"--allow-unpinned only for an intentionally compatible tokenizer")
    print(f"Source: {onnx_path}")
    print(f"  SHA256: {source_hash}")
    print(f"  Variant: {source_variant}")
    print(f"  Output type: {quant_type}")

    # Parse ONNX model
    parser = OnnxModelParser(onnx_path, is_quantized=is_quantized)

    # Validate model structure
    print("Validating model structure...")
    parser.validate()

    # Create GGUF writer
    writer = GGUFWriter()

    # Write metadata
    print("Writing metadata...")
    write_architecture_metadata(writer, source_hash, source_variant, quant_type)
    write_tokenizer_metadata(writer, model_dir)

    # Determine ggml type for tensors
    if quant_type == "f32":
        ggml_weight_type = GGML_TYPE_F32
    elif quant_type == "q8_0":
        ggml_weight_type = GGML_TYPE_Q8_0
    else:
        raise ValueError(f"Unknown quantization type: {quant_type}")

    # Add tensors
    print("Converting tensors...")
    tensor_count = 0

    # 1. Embedding: always F32 (not quantized in standard practice for small vocabs)
    #    Actually for Q8_0 we quantize everything including embedding
    emb = parser.get_embedding_weight()
    assert emb.shape == (VOCAB_SIZE, HIDDEN_SIZE), f"Embedding shape: {emb.shape}"
    emb_gguf = emb  # Keep [vocab_size, hidden_size] - no transpose for embedding
    _add_tensor(writer, _tensor_name_embed(), emb_gguf, ggml_weight_type)
    tensor_count += 1
    print(f"  {_tensor_name_embed()}: {emb_gguf.shape}")

    # 2. Per-layer tensors
    for layer_idx in range(N_LAYERS):
        # Attention norm
        attn_norm = parser.get_norm_weight(layer_idx, "input_layernorm")
        writer.add_tensor(_tensor_name_attn_norm(layer_idx), attn_norm, GGML_TYPE_F32)
        tensor_count += 1

        # Attention projections
        for proj_name in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            key = f"layers.{layer_idx}.self_attn.{proj_name}"
            merged = parser.get_merged_projection(key)
            # Transpose: ONNX [in, out] -> GGUF [out, in]
            merged_t = merged.T.copy()
            gguf_name = f"blk.{layer_idx}.{PROJ_GGUF_NAMES[proj_name]}"
            _add_tensor(writer, gguf_name, merged_t, ggml_weight_type)
            tensor_count += 1

        # FFN norm
        ffn_norm = parser.get_norm_weight(layer_idx, "post_attention_layernorm")
        writer.add_tensor(_tensor_name_ffn_norm(layer_idx), ffn_norm, GGML_TYPE_F32)
        tensor_count += 1

        # MLP projections
        for proj_name in ["gate_proj", "up_proj", "down_proj"]:
            key = f"layers.{layer_idx}.mlp.{proj_name}"
            merged = parser.get_merged_projection(key)
            # Transpose: ONNX [in, out] -> GGUF [out, in]
            merged_t = merged.T.copy()
            gguf_name = f"blk.{layer_idx}.{PROJ_GGUF_NAMES[proj_name]}"
            _add_tensor(writer, gguf_name, merged_t, ggml_weight_type)
            tensor_count += 1

        if (layer_idx + 1) % 10 == 0:
            print(f"    Layer {layer_idx + 1}/{N_LAYERS} done")

    # 3. Output norm
    output_norm = parser.get_final_norm_weight()
    writer.add_tensor(_tensor_name_output_norm(), output_norm, GGML_TYPE_F32)
    tensor_count += 1

    # 4. Classifier/score
    score = parser.get_merged_projection("score")
    # Transpose: ONNX [hidden, num_labels] -> GGUF [num_labels, hidden]
    score_t = score.T.copy()
    _add_tensor(writer, _tensor_name_score(), score_t, ggml_weight_type)
    tensor_count += 1

    print(f"  Total tensors: {tensor_count}")
    print(f"  Expected: 212 merged projections + 61 norms = 273")

    # Write file
    print(f"Writing GGUF to: {output_path}")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    writer.write_to_file(output_path)

    # Report
    file_size = os.path.getsize(output_path)
    elapsed = time.time() - start_time
    output_hash = compute_file_sha256(output_path)
    print(f"  Output size: {file_size / 1024 / 1024:.1f} MB")
    print(f"  Output SHA256: {output_hash}")
    print(f"  Elapsed: {elapsed:.1f}s")
    print("Done.")

    return output_hash


def _add_tensor(writer: GGUFWriter, name: str, data: np.ndarray, ggml_type: int):
    """Add a tensor, quantizing if needed."""
    if ggml_type == GGML_TYPE_F32:
        writer.add_tensor(name, data.astype(np.float32), GGML_TYPE_F32)
    elif ggml_type == GGML_TYPE_Q8_0:
        # Quantize FP32 to Q8_0
        data_f32 = data.astype(np.float32)
        # Ensure innermost dimension is divisible by 32
        shape = data_f32.shape
        n_elements = data_f32.size
        if n_elements % 32 != 0:
            raise ValueError(
                f"Tensor {name} has {n_elements} elements, not divisible by 32 "
                f"(shape {shape}). Cannot quantize to Q8_0."
            )
        raw = quantize_q8_0_fast(data_f32)
        writer.add_tensor_raw(name, raw, shape, GGML_TYPE_Q8_0)
    else:
        raise ValueError(f"Unsupported type: {ggml_type}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert turnsense ONNX model to GGUF format"
    )
    parser.add_argument(
        "--model-dir", required=True,
        help="Directory containing model_preprocessed.onnx / model_quantized.onnx + tokenizer.json"
    )
    parser.add_argument(
        "--output", required=True,
        help="Output GGUF file path"
    )
    parser.add_argument(
        "--type", choices=["f32", "q8_0"], default="f32",
        help="Output tensor type (default: f32)"
    )
    parser.add_argument(
        "--source", choices=["preprocessed", "quantized", "auto"], default="auto",
        help="Which ONNX to use as source (default: auto)"
    )
    parser.add_argument(
        "--inspect", action="store_true",
        help="After conversion, print tensor info from the output file"
    )
    parser.add_argument(
        "--allow-unpinned", action="store_true",
        help="allow structurally compatible inputs with hashes other than the pinned release"
    )

    args = parser.parse_args()

    try:
        output_hash = convert(
            model_dir=args.model_dir,
            output_path=args.output,
            quant_type=args.type,
            source=args.source,
            allow_unpinned=args.allow_unpinned,
        )

        if args.inspect:
            inspect_gguf(args.output)

    except (ValueError, FileNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)


def inspect_gguf(path: str):
    """Print summary of a GGUF file."""
    import struct

    print(f"\n{'='*60}")
    print(f"GGUF Inspection: {path}")
    print(f"{'='*60}")

    with open(path, "rb") as f:
        magic = f.read(4)
        version = struct.unpack("<I", f.read(4))[0]
        n_tensors = struct.unpack("<q", f.read(8))[0]
        n_kv = struct.unpack("<q", f.read(8))[0]

        print(f"  Magic: {magic}")
        print(f"  Version: {version}")
        print(f"  Tensors: {n_tensors}")
        print(f"  KV pairs: {n_kv}")

        def read_string(f):
            length = struct.unpack("<Q", f.read(8))[0]
            return f.read(length).decode("utf-8")

        # Read KV pairs (just keys and types, skip large arrays)
        print(f"\n  Key-Value pairs:")
        for i in range(n_kv):
            key = read_string(f)
            vtype = struct.unpack("<i", f.read(4))[0]
            type_names = {
                0: "u8", 1: "i8", 2: "u16", 3: "i16", 4: "u32", 5: "i32",
                6: "f32", 7: "bool", 8: "str", 9: "array", 10: "u64", 11: "i64", 12: "f64"
            }
            tname = type_names.get(vtype, f"?{vtype}")

            if vtype == 9:  # array
                arr_type = struct.unpack("<i", f.read(4))[0]
                arr_n = struct.unpack("<Q", f.read(8))[0]
                arr_tname = type_names.get(arr_type, f"?{arr_type}")
                # Skip array data
                if arr_type == 8:  # string array
                    for _ in range(arr_n):
                        read_string(f)
                else:
                    type_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                    f.read(arr_n * type_sizes.get(arr_type, 4))
                print(f"    {key}: [{arr_tname} × {arr_n}]")
            elif vtype == 8:  # string
                val = read_string(f)
                if len(val) > 60:
                    val = val[:60] + "..."
                print(f"    {key}: \"{val}\"")
            elif vtype == 4:  # u32
                val = struct.unpack("<I", f.read(4))[0]
                print(f"    {key}: {val}")
            elif vtype == 5:  # i32
                val = struct.unpack("<i", f.read(4))[0]
                print(f"    {key}: {val}")
            elif vtype == 6:  # f32
                val = struct.unpack("<f", f.read(4))[0]
                print(f"    {key}: {val}")
            elif vtype == 7:  # bool
                val = struct.unpack("<b", f.read(1))[0]
                print(f"    {key}: {bool(val)}")
            else:
                # Skip other scalar types
                type_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                f.read(type_sizes.get(vtype, 4))
                print(f"    {key}: <{tname}>")

        # Read tensor info
        ggml_type_names = {0: "F32", 1: "F16", 8: "Q8_0"}
        print(f"\n  Tensors:")
        for i in range(n_tensors):
            tname = read_string(f)
            n_dims = struct.unpack("<I", f.read(4))[0]
            dims = []
            for _ in range(n_dims):
                dims.append(struct.unpack("<q", f.read(8))[0])
            dtype = struct.unpack("<i", f.read(4))[0]
            offset = struct.unpack("<Q", f.read(8))[0]
            dtype_str = ggml_type_names.get(dtype, f"type_{dtype}")
            print(f"    [{i:3d}] {tname:40s} {str(dims):20s} {dtype_str}")

    print(f"\n  File size: {os.path.getsize(path) / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
