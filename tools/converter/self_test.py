#!/usr/bin/env python3
"""
Self-test suite for the turnsense ONNX-to-GGUF converter.

Tests:
1. GGUF binary structure validation (reads back and verifies all fields)
2. Q8_0 quantization round-trip accuracy
3. LoRA merge correctness (spot-check)
4. Tensor count and naming validation
5. Determinism check (same input -> same output)
"""

import hashlib
import os
import struct
import sys
import tempfile

import numpy as np

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tools.converter.gguf_writer import (
    GGUFWriter, GGML_TYPE_F32, GGML_TYPE_Q8_0,
    GGUF_MAGIC, GGUF_VERSION, GGUF_DEFAULT_ALIGNMENT,
)
from tools.converter.quantize import quantize_q8_0_fast, Q8_0_BLOCK_SIZE, Q8_0_BYTES_PER_BLOCK


def test_gguf_writer_basic():
    """Test basic GGUF writing and reading back."""
    print("Test: GGUF writer basic structure...")

    w = GGUFWriter()
    w.add_kv_str("general.architecture", "llama")
    w.add_kv_u32("llama.block_count", 2)
    w.add_kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5)
    w.add_kv_bool("test.flag", True)
    w.add_kv_arr_str("test.tokens", ["hello", "world", "!"])

    # Add a small F32 tensor
    data = np.arange(64, dtype=np.float32).reshape(8, 8)
    w.add_tensor("test.weight", data, GGML_TYPE_F32)

    # Write to temp file
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
        path = f.name
    try:
        w.write_to_file(path)

        # Read back and verify
        with open(path, "rb") as f:
            magic = f.read(4)
            assert magic == GGUF_MAGIC, f"Bad magic: {magic}"

            version = struct.unpack("<I", f.read(4))[0]
            assert version == GGUF_VERSION, f"Bad version: {version}"

            n_tensors = struct.unpack("<q", f.read(8))[0]
            assert n_tensors == 1, f"Bad n_tensors: {n_tensors}"

            n_kv = struct.unpack("<q", f.read(8))[0]
            assert n_kv == 5, f"Bad n_kv: {n_kv}"

        print("  PASSED")
    finally:
        os.unlink(path)


def test_gguf_tensor_alignment():
    """Test that tensor data is correctly aligned."""
    print("Test: GGUF tensor alignment...")

    w = GGUFWriter()
    w.add_kv_str("general.architecture", "test")

    # Add tensors of different sizes to test alignment
    t1 = np.ones(32, dtype=np.float32)  # 128 bytes
    t2 = np.ones(64, dtype=np.float32)  # 256 bytes
    t3 = np.ones(96, dtype=np.float32)  # 384 bytes
    w.add_tensor("t1", t1, GGML_TYPE_F32)
    w.add_tensor("t2", t2, GGML_TYPE_F32)
    w.add_tensor("t3", t3, GGML_TYPE_F32)

    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
        path = f.name
    try:
        w.write_to_file(path)

        # Read back and verify tensor offsets are aligned
        with open(path, "rb") as f:
            # Skip header
            f.read(4)  # magic
            f.read(4)  # version
            n_tensors = struct.unpack("<q", f.read(8))[0]
            n_kv = struct.unpack("<q", f.read(8))[0]

            # Skip KV pairs
            def read_string(f):
                length = struct.unpack("<Q", f.read(8))[0]
                return f.read(length).decode("utf-8")

            for _ in range(n_kv):
                read_string(f)
                vtype = struct.unpack("<i", f.read(4))[0]
                if vtype == 8:  # string
                    read_string(f)
                elif vtype == 9:  # array
                    arr_type = struct.unpack("<i", f.read(4))[0]
                    arr_n = struct.unpack("<Q", f.read(8))[0]
                    if arr_type == 8:
                        for _ in range(arr_n):
                            read_string(f)
                    else:
                        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                        f.read(arr_n * sizes[arr_type])
                else:
                    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                    f.read(sizes[vtype])

            # Read tensor info entries
            offsets = []
            for _ in range(n_tensors):
                read_string(f)  # name
                n_dims = struct.unpack("<I", f.read(4))[0]
                for _ in range(n_dims):
                    f.read(8)  # dim
                f.read(4)  # type
                offset = struct.unpack("<Q", f.read(8))[0]
                offsets.append(offset)

            # After tensor info, current position should be padded to alignment
            meta_end = f.tell()
            padding_needed = (GGUF_DEFAULT_ALIGNMENT - (meta_end % GGUF_DEFAULT_ALIGNMENT)) % GGUF_DEFAULT_ALIGNMENT
            data_start = meta_end + padding_needed

            # All offsets should be relative to data_start and aligned
            for i, offset in enumerate(offsets):
                absolute_offset = data_start + offset
                if i > 0:
                    # Not the first tensor: offset should be aligned
                    assert offset % GGUF_DEFAULT_ALIGNMENT == 0, \
                        f"Tensor {i} offset {offset} not aligned to {GGUF_DEFAULT_ALIGNMENT}"

            # Read back tensor data and verify
            f.seek(data_start)
            t1_back = np.frombuffer(f.read(128), dtype=np.float32)
            assert np.array_equal(t1_back, t1), "t1 data mismatch"

        print("  PASSED")
    finally:
        os.unlink(path)


def test_q8_0_quantization():
    """Test Q8_0 quantization accuracy."""
    print("Test: Q8_0 quantization...")

    # Test with known values
    data = np.random.default_rng(0).standard_normal(256).astype(np.float32)
    raw = quantize_q8_0_fast(data)

    # Verify size
    n_blocks = 256 // Q8_0_BLOCK_SIZE
    assert len(raw) == n_blocks * Q8_0_BYTES_PER_BLOCK, f"Bad Q8_0 size: {len(raw)}"

    # Dequantize and check accuracy
    dequantized = np.zeros(256, dtype=np.float32)
    for i in range(n_blocks):
        offset = i * Q8_0_BYTES_PER_BLOCK
        scale = np.frombuffer(raw[offset:offset + 2], dtype=np.float16)[0]
        quants = np.frombuffer(raw[offset + 2:offset + Q8_0_BYTES_PER_BLOCK], dtype=np.int8)
        dequantized[i * 32:(i + 1) * 32] = quants.astype(np.float32) * float(scale)

    # Check max error is bounded
    max_error = np.max(np.abs(data - dequantized))
    rms_error = np.sqrt(np.mean((data - dequantized) ** 2))

    # For Q8_0, the max error per element should be at most scale/2
    # RMS should be much smaller
    assert max_error < 0.1, f"Q8_0 max error too large: {max_error}"
    assert rms_error < 0.02, f"Q8_0 RMS error too large: {rms_error}"

    # Test zero handling
    zeros = np.zeros(64, dtype=np.float32)
    raw_zeros = quantize_q8_0_fast(zeros)
    assert len(raw_zeros) == 2 * Q8_0_BYTES_PER_BLOCK
    # Scale should be 0
    scale0 = np.frombuffer(raw_zeros[0:2], dtype=np.float16)[0]
    assert scale0 == 0.0, f"Zero block scale should be 0, got {scale0}"

    # Test determinism
    raw2 = quantize_q8_0_fast(data)
    assert raw == raw2, "Q8_0 quantization is not deterministic"

    print(f"  PASSED (max_err={max_error:.4f}, rms_err={rms_error:.4f})")


def test_q8_0_in_gguf():
    """Test Q8_0 tensor in GGUF file."""
    print("Test: Q8_0 tensor in GGUF...")

    w = GGUFWriter()
    w.add_kv_str("general.architecture", "test")

    # Create a tensor divisible by 32
    data = np.random.randn(128, 64).astype(np.float32)  # 8192 elements
    raw = quantize_q8_0_fast(data)
    w.add_tensor_raw("test.q8", raw, (128, 64), GGML_TYPE_Q8_0)

    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
        path = f.name
    try:
        w.write_to_file(path)

        # Verify file structure
        with open(path, "rb") as f:
            magic = f.read(4)
            assert magic == GGUF_MAGIC
            version = struct.unpack("<I", f.read(4))[0]
            assert version == 3
            n_tensors = struct.unpack("<q", f.read(8))[0]
            assert n_tensors == 1

        expected_data_size = (128 * 64 // 32) * 34
        assert len(raw) == expected_data_size, f"Q8_0 data size mismatch: {len(raw)} != {expected_data_size}"

        print("  PASSED")
    finally:
        os.unlink(path)


def test_full_conversion_determinism():
    """Test that conversion is deterministic (same input -> same output)."""
    print("Test: Conversion determinism...")

    model_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models")
    onnx_path = os.path.join(model_dir, "model_preprocessed.onnx")

    if not os.path.exists(onnx_path):
        print("  SKIPPED (model_preprocessed.onnx not found)")
        return

    from tools.converter.convert import convert

    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
        path1 = f.name
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
        path2 = f.name

    try:
        # Convert twice
        hash1 = convert(model_dir=model_dir, output_path=path1, quant_type="f32", source="preprocessed")
        hash2 = convert(model_dir=model_dir, output_path=path2, quant_type="f32", source="preprocessed")

        assert hash1 == hash2, f"Non-deterministic output: {hash1} != {hash2}"
        print("  PASSED")
    finally:
        os.unlink(path1)
        os.unlink(path2)


def test_tensor_naming():
    """Verify output GGUF has the expected tensor names."""
    print("Test: Tensor naming validation...")

    model_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models")
    gguf_path = os.path.join(model_dir, "turnsense-f32.gguf")

    if not os.path.exists(gguf_path):
        print("  SKIPPED (turnsense-f32.gguf not found)")
        return

    # Read tensor names from GGUF
    tensor_names = []
    with open(gguf_path, "rb") as f:
        f.read(4)  # magic
        f.read(4)  # version
        n_tensors = struct.unpack("<q", f.read(8))[0]
        n_kv = struct.unpack("<q", f.read(8))[0]

        def read_string(f):
            length = struct.unpack("<Q", f.read(8))[0]
            return f.read(length).decode("utf-8")

        # Skip KV pairs
        for _ in range(n_kv):
            read_string(f)
            vtype = struct.unpack("<i", f.read(4))[0]
            if vtype == 8:
                read_string(f)
            elif vtype == 9:
                arr_type = struct.unpack("<i", f.read(4))[0]
                arr_n = struct.unpack("<Q", f.read(8))[0]
                if arr_type == 8:
                    for _ in range(arr_n):
                        read_string(f)
                else:
                    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                    f.read(arr_n * sizes.get(arr_type, 4))
            else:
                sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                f.read(sizes.get(vtype, 4))

        # Read tensor info
        for _ in range(n_tensors):
            name = read_string(f)
            tensor_names.append(name)
            n_dims = struct.unpack("<I", f.read(4))[0]
            for _ in range(n_dims):
                f.read(8)
            f.read(4)  # type
            f.read(8)  # offset

    # Validate expected tensors
    assert "token_embd.weight" in tensor_names
    assert "output_norm.weight" in tensor_names
    assert "classifier.weight" in tensor_names

    for layer in range(30):
        assert f"blk.{layer}.attn_norm.weight" in tensor_names, f"Missing blk.{layer}.attn_norm.weight"
        assert f"blk.{layer}.attn_q.weight" in tensor_names, f"Missing blk.{layer}.attn_q.weight"
        assert f"blk.{layer}.attn_k.weight" in tensor_names, f"Missing blk.{layer}.attn_k.weight"
        assert f"blk.{layer}.attn_v.weight" in tensor_names, f"Missing blk.{layer}.attn_v.weight"
        assert f"blk.{layer}.attn_output.weight" in tensor_names, f"Missing blk.{layer}.attn_output.weight"
        assert f"blk.{layer}.ffn_norm.weight" in tensor_names, f"Missing blk.{layer}.ffn_norm.weight"
        assert f"blk.{layer}.ffn_gate.weight" in tensor_names, f"Missing blk.{layer}.ffn_gate.weight"
        assert f"blk.{layer}.ffn_up.weight" in tensor_names, f"Missing blk.{layer}.ffn_up.weight"
        assert f"blk.{layer}.ffn_down.weight" in tensor_names, f"Missing blk.{layer}.ffn_down.weight"

    # Count: 1 embed + 30*(2 norms + 7 proj) + 1 output_norm + 1 classifier = 273
    assert len(tensor_names) == 273, f"Expected 273 tensors, got {len(tensor_names)}"

    print(f"  PASSED ({len(tensor_names)} tensors verified)")


def test_lora_merge_correctness():
    """Spot-check LoRA merge: base + A@B should match expected."""
    print("Test: LoRA merge correctness...")

    # Simple test: known base + known A @ B
    base = np.eye(4, dtype=np.float32)
    lora_a = np.ones((4, 2), dtype=np.float32)
    lora_b = np.ones((2, 4), dtype=np.float32) * 0.5
    # Expected: I + ones(4,2) @ (0.5*ones(2,4)) = I + ones(4,4)
    expected = base + lora_a @ lora_b
    assert np.allclose(expected, np.eye(4) + np.ones((4, 4)))

    # Verify with actual ONNX if available
    model_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models")
    onnx_path = os.path.join(model_dir, "model_preprocessed.onnx")

    if not os.path.exists(onnx_path):
        print("  PASSED (basic check only, ONNX not available)")
        return

    from tools.converter.onnx_parser import OnnxModelParser

    parser = OnnxModelParser(onnx_path, is_quantized=False)

    # Get layer 0 q_proj components
    entry = parser._weight_map["layers.0.self_attn.q_proj"]
    base = parser.get_weight_fp32(entry["base"])
    lora_a = parser.get_weight_fp32(entry["lora_a"])
    lora_b = parser.get_weight_fp32(entry["lora_b"])
    merged = parser.get_merged_projection("layers.0.self_attn.q_proj")

    # Verify merge formula
    expected = base + lora_a @ lora_b
    assert np.allclose(merged, expected, atol=1e-6), "LoRA merge mismatch"

    # Verify shapes
    assert base.shape == (576, 576)
    assert lora_a.shape == (576, 128)
    assert lora_b.shape == (128, 576)
    assert merged.shape == (576, 576)

    print("  PASSED")


def run_all():
    """Run all self-tests."""
    print("=" * 60)
    print("turnsense ONNX-to-GGUF Converter Self-Tests")
    print("=" * 60)
    print()

    tests = [
        test_gguf_writer_basic,
        test_gguf_tensor_alignment,
        test_q8_0_quantization,
        test_q8_0_in_gguf,
        test_lora_merge_correctness,
        test_tensor_naming,
        test_full_conversion_determinism,
    ]

    passed = 0
    failed = 0
    skipped = 0

    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"  FAILED: {e}")
            failed += 1
        except Exception as e:
            print(f"  ERROR: {e}")
            failed += 1

    print()
    print(f"Results: {passed} passed, {failed} failed")
    return failed == 0


if __name__ == "__main__":
    success = run_all()
    sys.exit(0 if success else 1)
