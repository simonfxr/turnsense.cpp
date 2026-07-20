#!/usr/bin/env python3
"""Generate deterministic ONNX Runtime parity fixtures for TurnSense.

This is reference tooling only. The production library has no ONNX dependency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODEL_REVISION = "1ddc8f679abf3d9a42a93373b0e709f0c9d7fe63"
MODEL_HASHES = {
    "fp32": "ef6f383f3b15d3ff1477d690aed80dbfc7915f121f975457feef08b4b02804ba",
    "quantized": "a423adf55f5f33cf4ee9e3fe73ec133d0106affae3aa14693417b4a1c79e2df8",
}
SAMPLES = [
    ("complete_question", "Hello, how are you?"),
    ("incomplete_clause", "I think we should"),
    ("complete_statement", "I think we should go to the store."),
    ("hesitation", "Well, I was thinking that maybe"),
    ("short_greeting", "Hello"),
    ("self_correction", "I need the blue one, no, actually the red one."),
    ("unicode", "¿Puedes ayudarme con esto?"),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_model(path: Path, input_ids: np.ndarray, attention_mask: np.ndarray,
              threads: int) -> np.ndarray:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    actual_inputs = [(item.name, item.type) for item in session.get_inputs()]
    actual_outputs = [(item.name, item.type) for item in session.get_outputs()]
    expected_inputs = [("input_ids", "tensor(int64)"),
                       ("attention_mask", "tensor(int64)")]
    if actual_inputs != expected_inputs or actual_outputs != [
        ("probabilities", "tensor(float)")
    ]:
        raise RuntimeError(
            f"unexpected ONNX interface: inputs={actual_inputs}, "
            f"outputs={actual_outputs}"
        )
    # Run each fixture as batch size 1, matching the native runtime. This is
    # semantically important for the dynamically quantized model: ONNX
    # DynamicQuantizeLinear reduces over the whole activation tensor, so
    # unrelated samples in one batch change each other's scale and zero point.
    outputs = [
        session.run(
            ["probabilities"],
            {
                "input_ids": input_ids[index:index + 1],
                "attention_mask": attention_mask[index:index + 1],
            },
        )[0]
        for index in range(len(SAMPLES))
    ]
    result = np.concatenate(outputs, axis=0)
    if result.shape != (len(SAMPLES), 2) or not np.isfinite(result).all():
        raise RuntimeError(f"unexpected ONNX output shape/value: {result!r}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument(
        "--output", type=Path, default=Path("tests/fixtures/onnx_reference.json")
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--allow-unpinned", action="store_true",
        help="accept model files whose SHA-256 does not match the pinned revision",
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")

    paths = {
        "fp32": args.models_dir / "model_preprocessed.onnx",
        "quantized": args.models_dir / "model_quantized.onnx",
    }
    tokenizer_path = args.models_dir / "tokenizer.json"
    for variant, path in paths.items():
        actual_hash = sha256(path)
        if not args.allow_unpinned and actual_hash != MODEL_HASHES[variant]:
            raise RuntimeError(
                f"{variant} model SHA-256 mismatch: expected "
                f"{MODEL_HASHES[variant]}, got {actual_hash}"
            )

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    rows: list[dict[str, object]] = []
    all_ids: list[list[int]] = []
    all_masks: list[list[int]] = []
    for name, text in SAMPLES:
        encoding = tokenizer.encode(f"<|user|> {text}", add_special_tokens=True)
        ids = encoding.ids[:256]
        mask = encoding.attention_mask[:256]
        if len(ids) != 256 or len(mask) != 256:
            raise RuntimeError("pinned tokenizer must right-pad encodings to 256")
        token_count = sum(mask)
        if mask != [1] * token_count + [0] * (256 - token_count):
            raise RuntimeError("pinned tokenizer produced a non-contiguous mask")
        all_ids.append(ids)
        all_masks.append(mask)
        rows.append({"name": name, "text": text, "token_ids": ids[:token_count]})

    input_ids = np.asarray(all_ids, dtype=np.int64)
    attention_mask = np.asarray(all_masks, dtype=np.int64)
    for variant, path in paths.items():
        output = run_model(path, input_ids, attention_mask, args.threads)
        for row, probabilities in zip(rows, output, strict=True):
            row[f"{variant}_probabilities"] = [float(x) for x in probabilities]

    fixture = {
        "schema_version": 1,
        "model_revision": MODEL_REVISION,
        "model_sha256": MODEL_HASHES,
        "prompt_prefix": "<|user|> ",
        "max_length": 256,
        "pad_token_id": 2,
        "samples": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
