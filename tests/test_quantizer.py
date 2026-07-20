#!/usr/bin/env python3
"""Regression tests for the native canonical-F32-to-Q8_0 quantizer."""

from __future__ import annotations

import argparse
import hashlib
import struct
import subprocess
import tempfile
from pathlib import Path

CANONICAL_F32_SHA256 = "0eb7d0ea7bccbcd2f9aa4b722ee202efbf53b4e430ba90c527548f8578d2460e"
CANONICAL_Q8_SHA256 = "e978f2462e1887c2959173066e2f534f3c02fea686323bfc454aa37842970966"
GGUF_SCALAR_SIZES = {
    0: 1,  # uint8
    1: 1,  # int8
    2: 2,  # uint16
    3: 2,  # int16
    4: 4,  # uint32
    5: 4,  # int32
    6: 4,  # float32
    7: 1,  # bool
    10: 8,  # uint64
    11: 8,  # int64
    12: 8,  # float64
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def invoke(quantizer: Path, source: Path, output: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(quantizer), str(source), str(output)],
        capture_output=True,
        text=True,
        timeout=180,
    )


def require_rejection(process: subprocess.CompletedProcess[str], description: str) -> None:
    if process.returncode == 0:
        raise RuntimeError(f"quantizer accepted {description}")
    if "error:" not in process.stderr.lower():
        raise RuntimeError(
            f"quantizer rejected {description} without an actionable error: "
            f"{process.stderr!r}"
        )


def read_string(data: bytes | bytearray, offset: int) -> tuple[str, int, int]:
    length = struct.unpack_from("<Q", data, offset)[0]
    start = offset + 8
    end = start + length
    return bytes(data[start:end]).decode("utf-8"), start, end


def skip_value(data: bytes | bytearray, offset: int, value_type: int) -> int:
    if value_type == 8:
        return read_string(data, offset)[2]
    if value_type == 9:
        element_type = struct.unpack_from("<I", data, offset)[0]
        count = struct.unpack_from("<Q", data, offset + 4)[0]
        offset += 12
        if element_type == 8:
            for _ in range(count):
                offset = read_string(data, offset)[2]
            return offset
        return offset + count * GGUF_SCALAR_SIZES[element_type]
    return offset + GGUF_SCALAR_SIZES[value_type]


def tensor_metadata_offsets(data: bytes | bytearray, wanted: str) -> tuple[int, int, int]:
    if data[:4] != b"GGUF":
        raise RuntimeError("canonical model has invalid GGUF magic")
    tensor_count, metadata_count = struct.unpack_from("<QQ", data, 8)
    offset = 24
    for _ in range(metadata_count):
        _, _, offset = read_string(data, offset)
        value_type = struct.unpack_from("<I", data, offset)[0]
        offset = skip_value(data, offset + 4, value_type)

    for _ in range(tensor_count):
        name, name_offset, offset = read_string(data, offset)
        dimensions = struct.unpack_from("<I", data, offset)[0]
        dimension_offset = offset + 4
        type_offset = dimension_offset + 8 * dimensions
        offset = type_offset + 4 + 8
        if name == wanted:
            return name_offset, dimension_offset, type_offset
    raise RuntimeError(f"tensor metadata not found: {wanted}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("quantizer", type=Path)
    parser.add_argument("helper", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()

    quantizer = args.quantizer.resolve()
    helper = args.helper.resolve()
    model = args.model.resolve()
    input_hash = sha256(model)

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)

        bad_magic = root / "bad-magic.gguf"
        bad_magic.write_bytes(b"NOPE")
        require_rejection(invoke(quantizer, bad_magic, root / "bad-output.gguf"), "bad magic")

        truncated = root / "truncated.gguf"
        with model.open("rb") as source, truncated.open("wb") as target:
            target.write(source.read(8 * 1024 * 1024))
        require_rejection(
            invoke(quantizer, truncated, root / "truncated-output.gguf"),
            "truncated tensor data",
        )

        metadata = bytearray(truncated.read_bytes())
        name_offset, dimension_offset, type_offset = tensor_metadata_offsets(
            metadata, "token_embd.weight"
        )

        wrong_name_data = bytearray(metadata)
        wrong_name_data[name_offset] = ord("x")
        wrong_name = root / "wrong-name.gguf"
        wrong_name.write_bytes(wrong_name_data)
        require_rejection(
            invoke(quantizer, wrong_name, root / "wrong-name-output.gguf"),
            "a wrong tensor name",
        )

        wrong_shape_data = bytearray(metadata)
        first_dimension = struct.unpack_from("<Q", wrong_shape_data, dimension_offset)[0]
        struct.pack_into("<Q", wrong_shape_data, dimension_offset, first_dimension - 1)
        wrong_shape = root / "wrong-shape.gguf"
        wrong_shape.write_bytes(wrong_shape_data)
        require_rejection(
            invoke(quantizer, wrong_shape, root / "wrong-shape-output.gguf"),
            "a wrong tensor shape",
        )

        wrong_type_data = bytearray(metadata)
        struct.pack_into("<I", wrong_type_data, type_offset, 1)  # F16 instead of F32
        wrong_type = root / "wrong-type.gguf"
        wrong_type.write_bytes(wrong_type_data)
        require_rejection(
            invoke(quantizer, wrong_type, root / "wrong-type-output.gguf"),
            "a wrong tensor type",
        )

        collision = root / "collision.gguf"
        marker = b"do not overwrite\n"
        collision.write_bytes(marker)
        require_rejection(invoke(quantizer, model, collision), "an existing output")
        if collision.read_bytes() != marker:
            raise RuntimeError("quantizer modified an existing output")

        stale_output = root / "stale.gguf"
        stale_temporary = root / "stale.gguf.tmp"
        stale_temporary.write_bytes(marker)
        require_rejection(invoke(quantizer, model, stale_output), "an existing temporary output")
        if stale_temporary.read_bytes() != marker or stale_output.exists():
            raise RuntimeError("quantizer modified a stale temporary output")

        first = root / "first.gguf"
        first_run = invoke(quantizer, model, first)
        if first_run.returncode != 0:
            raise RuntimeError(f"first quantization failed: {first_run.stderr}")
        first_hash = sha256(first)
        if first.stat().st_size >= model.stat().st_size:
            raise RuntimeError("Q8_0 output did not reduce model size")

        runtime = subprocess.run(
            [str(helper), str(first), "44", "108", "4093", "108", "46", "38699"],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if runtime.returncode != 0:
            raise RuntimeError(f"runtime rejected quantizer output: {runtime.stderr}")

        require_rejection(
            invoke(quantizer, first, root / "requantized.gguf"),
            "a non-F32 source model",
        )

        first.unlink()
        second = root / "second.gguf"
        second_run = invoke(quantizer, model, second)
        if second_run.returncode != 0:
            raise RuntimeError(f"second quantization failed: {second_run.stderr}")
        second_hash = sha256(second)
        if first_hash != second_hash:
            raise RuntimeError(f"non-deterministic output: {first_hash} != {second_hash}")

        if input_hash == CANONICAL_F32_SHA256 and second_hash != CANONICAL_Q8_SHA256:
            raise RuntimeError(
                f"canonical output hash mismatch: {second_hash} != {CANONICAL_Q8_SHA256}"
            )

        print(f"native Q8_0 quantizer validation passed: {second_hash}")


if __name__ == "__main__":
    main()
