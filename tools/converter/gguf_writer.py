"""
Deterministic GGUF v3 binary writer.

Implements the GGUF specification:
- Magic: b"GGUF"
- Version: 3
- Header: n_tensors (int64), n_kv (int64)
- KV pairs with typed values
- Tensor info entries
- Aligned tensor data blob

All multi-byte integers are little-endian.
Strings are length-prefixed (uint64) without null terminator.
"""

import struct
from typing import List, Tuple, Dict, Any
import numpy as np

# GGUF type enum
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

# ggml_type enum
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32


def _pack_string(s: str) -> bytes:
    """Pack a GGUF string: uint64 length + raw bytes (no null terminator)."""
    encoded = s.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _pack_kv_value(vtype: int, value) -> bytes:
    """Pack a single KV value (non-array)."""
    if vtype == GGUF_TYPE_UINT8:
        return struct.pack("<B", value)
    elif vtype == GGUF_TYPE_INT8:
        return struct.pack("<b", value)
    elif vtype == GGUF_TYPE_UINT16:
        return struct.pack("<H", value)
    elif vtype == GGUF_TYPE_INT16:
        return struct.pack("<h", value)
    elif vtype == GGUF_TYPE_UINT32:
        return struct.pack("<I", value)
    elif vtype == GGUF_TYPE_INT32:
        return struct.pack("<i", value)
    elif vtype == GGUF_TYPE_FLOAT32:
        return struct.pack("<f", value)
    elif vtype == GGUF_TYPE_BOOL:
        return struct.pack("<b", 1 if value else 0)
    elif vtype == GGUF_TYPE_STRING:
        return _pack_string(value)
    elif vtype == GGUF_TYPE_UINT64:
        return struct.pack("<Q", value)
    elif vtype == GGUF_TYPE_INT64:
        return struct.pack("<q", value)
    elif vtype == GGUF_TYPE_FLOAT64:
        return struct.pack("<d", value)
    else:
        raise ValueError(f"Unknown GGUF type: {vtype}")


class GGUFWriter:
    """
    Deterministic GGUF v3 file writer.

    Usage:
        w = GGUFWriter()
        w.add_kv_str("general.architecture", "llama")
        w.add_kv_u32("llama.block_count", 30)
        w.add_tensor("token_embd.weight", data_f32, shape=(49152, 576), dtype=GGML_TYPE_F32)
        w.write_to_file("model.gguf")
    """

    def __init__(self, alignment: int = GGUF_DEFAULT_ALIGNMENT):
        self.alignment = alignment
        self._kv_pairs: List[Tuple[str, int, Any]] = []
        # Tensors: (name, shape, ggml_type, data_bytes)
        self._tensors: List[Tuple[str, Tuple[int, ...], int, bytes]] = []

    # --- KV setters ---

    def add_kv_u8(self, key: str, val: int):
        self._kv_pairs.append((key, GGUF_TYPE_UINT8, val))

    def add_kv_i8(self, key: str, val: int):
        self._kv_pairs.append((key, GGUF_TYPE_INT8, val))

    def add_kv_u16(self, key: str, val: int):
        self._kv_pairs.append((key, GGUF_TYPE_UINT16, val))

    def add_kv_i16(self, key: str, val: int):
        self._kv_pairs.append((key, GGUF_TYPE_INT16, val))

    def add_kv_u32(self, key: str, val: int):
        self._kv_pairs.append((key, GGUF_TYPE_UINT32, val))

    def add_kv_i32(self, key: str, val: int):
        self._kv_pairs.append((key, GGUF_TYPE_INT32, val))

    def add_kv_f32(self, key: str, val: float):
        self._kv_pairs.append((key, GGUF_TYPE_FLOAT32, val))

    def add_kv_bool(self, key: str, val: bool):
        self._kv_pairs.append((key, GGUF_TYPE_BOOL, val))

    def add_kv_str(self, key: str, val: str):
        self._kv_pairs.append((key, GGUF_TYPE_STRING, val))

    def add_kv_u64(self, key: str, val: int):
        self._kv_pairs.append((key, GGUF_TYPE_UINT64, val))

    def add_kv_i64(self, key: str, val: int):
        self._kv_pairs.append((key, GGUF_TYPE_INT64, val))

    def add_kv_f64(self, key: str, val: float):
        self._kv_pairs.append((key, GGUF_TYPE_FLOAT64, val))

    def add_kv_arr_str(self, key: str, values: List[str]):
        """Add a string array KV pair."""
        self._kv_pairs.append((key, GGUF_TYPE_ARRAY, ("str", values)))

    def add_kv_arr_f32(self, key: str, values: List[float]):
        """Add a float32 array KV pair."""
        self._kv_pairs.append((key, GGUF_TYPE_ARRAY, ("f32", values)))

    def add_kv_arr_i32(self, key: str, values: List[int]):
        """Add an int32 array KV pair."""
        self._kv_pairs.append((key, GGUF_TYPE_ARRAY, ("i32", values)))

    def add_kv_arr_u32(self, key: str, values: List[int]):
        """Add a uint32 array KV pair."""
        self._kv_pairs.append((key, GGUF_TYPE_ARRAY, ("u32", values)))

    # --- Tensor addition ---

    def add_tensor(self, name: str, data: np.ndarray, ggml_type: int):
        """
        Add a tensor with pre-encoded data.

        For GGML_TYPE_F32: data should be float32 ndarray in row-major order.
        For GGML_TYPE_Q8_0: data should be pre-quantized bytes.

        Shape is stored in GGUF dimension order (ggml convention):
        ne[0] = innermost dimension (number of columns).
        For a 2D weight [rows, cols], ne = [cols, rows] in ggml.
        BUT we store shape as the numpy shape directly — ggml dimensions are
        ne[0]=shape[-1], ne[1]=shape[-2], etc.
        """
        if ggml_type == GGML_TYPE_F32:
            raw = data.astype(np.float32).tobytes()
            shape = data.shape
        elif ggml_type == GGML_TYPE_Q8_0:
            # data is raw Q8_0 bytes, shape is the logical shape
            if isinstance(data, tuple):
                raw, shape = data
            else:
                raise ValueError("Q8_0 tensor must be (bytes, shape) tuple")
        else:
            raise ValueError(f"Unsupported ggml_type: {ggml_type}")

        self._tensors.append((name, shape, ggml_type, raw))

    def add_tensor_raw(self, name: str, raw_bytes: bytes, shape: Tuple[int, ...], ggml_type: int):
        """Add a tensor with raw pre-encoded bytes and explicit shape."""
        self._tensors.append((name, shape, ggml_type, raw_bytes))

    # --- Serialization ---

    def _serialize_kv_pairs(self) -> bytes:
        """Serialize all KV pairs to bytes."""
        parts = []
        for key, vtype, value in self._kv_pairs:
            parts.append(_pack_string(key))

            if vtype == GGUF_TYPE_ARRAY:
                parts.append(struct.pack("<i", GGUF_TYPE_ARRAY))
                arr_type_str, arr_values = value
                if arr_type_str == "str":
                    parts.append(struct.pack("<i", GGUF_TYPE_STRING))
                    parts.append(struct.pack("<Q", len(arr_values)))
                    for s in arr_values:
                        parts.append(_pack_string(s))
                elif arr_type_str == "f32":
                    parts.append(struct.pack("<i", GGUF_TYPE_FLOAT32))
                    parts.append(struct.pack("<Q", len(arr_values)))
                    for v in arr_values:
                        parts.append(struct.pack("<f", v))
                elif arr_type_str == "i32":
                    parts.append(struct.pack("<i", GGUF_TYPE_INT32))
                    parts.append(struct.pack("<Q", len(arr_values)))
                    for v in arr_values:
                        parts.append(struct.pack("<i", v))
                elif arr_type_str == "u32":
                    parts.append(struct.pack("<i", GGUF_TYPE_UINT32))
                    parts.append(struct.pack("<Q", len(arr_values)))
                    for v in arr_values:
                        parts.append(struct.pack("<I", v))
                else:
                    raise ValueError(f"Unknown array type: {arr_type_str}")
            else:
                parts.append(struct.pack("<i", vtype))
                parts.append(_pack_kv_value(vtype, value))

        return b"".join(parts)

    def _tensor_data_size(self, ggml_type: int, shape: Tuple[int, ...]) -> int:
        """Calculate expected tensor data size."""
        n_elements = 1
        for d in shape:
            n_elements *= d
        if ggml_type == GGML_TYPE_F32:
            return n_elements * 4
        elif ggml_type == GGML_TYPE_Q8_0:
            # Q8_0: blocks of 32 elements, each block = 2 bytes (f16 scale) + 32 bytes (int8) = 34 bytes
            assert n_elements % 32 == 0, f"Q8_0 requires element count divisible by 32, got {n_elements}"
            return (n_elements // 32) * 34
        else:
            raise ValueError(f"Unsupported ggml_type: {ggml_type}")

    def _serialize_tensor_info(self) -> Tuple[bytes, int]:
        """
        Serialize tensor info entries and return (info_bytes, total_data_size).
        Computes offsets with alignment.
        """
        parts = []
        offset = 0
        for name, shape, ggml_type, raw in self._tensors:
            # Tensor name
            parts.append(_pack_string(name))
            # Number of dimensions
            n_dims = len(shape)
            parts.append(struct.pack("<I", n_dims))
            # Dimensions in ggml order: ne[0] = last dim, ne[1] = second-to-last, etc.
            # GGUF stores dimensions as: for i in range(n_dims): ne[i]
            # where ne[0] is the innermost (fastest-varying) dimension
            # For a 2D tensor with numpy shape (rows, cols):
            #   ne[0] = cols, ne[1] = rows
            for dim in reversed(shape):
                parts.append(struct.pack("<q", dim))
            # ggml type
            parts.append(struct.pack("<i", ggml_type))
            # Data offset (relative to start of data section)
            parts.append(struct.pack("<Q", offset))
            # Advance offset with alignment
            data_size = len(raw)
            offset += data_size
            # Align to boundary (except for last tensor)
            padding = (self.alignment - (offset % self.alignment)) % self.alignment
            offset += padding

        return b"".join(parts), offset

    def write_to_file(self, path: str):
        """Write the complete GGUF file deterministically."""
        # Serialize KV pairs
        kv_bytes = self._serialize_kv_pairs()

        # Serialize tensor info (need to know data section start for alignment)
        tensor_info_bytes, _ = self._serialize_tensor_info()

        # Header
        header = b""
        header += GGUF_MAGIC
        header += struct.pack("<I", GGUF_VERSION)
        header += struct.pack("<q", len(self._tensors))
        header += struct.pack("<q", len(self._kv_pairs))

        # Meta section = header + kv + tensor_info
        meta_size = len(header) + len(kv_bytes) + len(tensor_info_bytes)
        # Pad meta section to alignment
        meta_padding = (self.alignment - (meta_size % self.alignment)) % self.alignment

        with open(path, "wb") as f:
            f.write(header)
            f.write(kv_bytes)
            f.write(tensor_info_bytes)
            f.write(b"\x00" * meta_padding)

            # Write tensor data with alignment padding between tensors
            for i, (name, shape, ggml_type, raw) in enumerate(self._tensors):
                f.write(raw)
                # Pad after each tensor (except last)
                if i < len(self._tensors) - 1:
                    cur_pos = f.tell()
                    # We need to pad relative to data section start
                    # Since we track offsets from data start, just pad to alignment
                    padding = (self.alignment - (len(raw) % self.alignment)) % self.alignment
                    f.write(b"\x00" * padding)

    @property
    def n_tensors(self) -> int:
        return len(self._tensors)

    @property
    def n_kv(self) -> int:
        return len(self._kv_pairs)
