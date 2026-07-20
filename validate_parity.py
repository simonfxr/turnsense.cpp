#!/usr/bin/env python3
"""Compare native TurnSense GGUF inference with pinned ONNX fixtures."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path


def run(helper: Path, model: Path, token_ids: list[int], vulkan: bool) -> list[float]:
    backend = ["--vulkan"] if vulkan else []
    process = subprocess.run(
        [str(helper), *backend, str(model), *(str(value) for value in token_ids)],
        check=True, capture_output=True, text=True,
    )
    fields = process.stdout.split()
    if len(fields) != 3:
        raise RuntimeError(f"unexpected helper output: {process.stdout!r}")
    result = [float(fields[0]), float(fields[1])]
    if not all(math.isfinite(value) for value in result):
        raise RuntimeError(f"non-finite native result: {result}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--helper", type=Path, default=Path("build-cpu/test_parity_helper"))
    parser.add_argument("--fixture", type=Path, default=Path("tests/fixtures/onnx_reference.json"))
    parser.add_argument("--fp32", type=Path, default=Path("models/turnsense-f32.gguf"))
    parser.add_argument(
        "--quantized",
        type=Path,
        help="optionally validate an experimental quantized GGUF",
    )
    parser.add_argument("--fp32-tolerance", type=float, default=1e-6)
    parser.add_argument("--quantized-tolerance", type=float, default=6.0e-2)
    parser.add_argument("--vulkan", action="store_true")
    args = parser.parse_args()

    fixture = json.loads(args.fixture.read_text())
    failures: list[str] = []
    variants = [("fp32", args.fp32, args.fp32_tolerance)]
    if args.quantized is not None:
        variants.append(("quantized", args.quantized, args.quantized_tolerance))
    for variant, model, tolerance in variants:
        maximum = 0.0
        print(f"{variant} ({model}):")
        for sample in fixture["samples"]:
            expected = sample[f"{variant}_probabilities"]
            actual = run(args.helper, model, sample["token_ids"], args.vulkan)
            delta = max(abs(a - b) for a, b in zip(actual, expected, strict=True))
            maximum = max(maximum, delta)
            expected_label = int(expected[1] > expected[0])
            actual_label = int(actual[1] > actual[0])
            print(f"  {sample['name']:<20} EOU={actual[1]:.9f} delta={delta:.3g}")
            if delta > tolerance or actual_label != expected_label:
                failures.append(
                    f"{variant}/{sample['name']}: delta={delta} labels="
                    f"{actual_label}/{expected_label}"
                )
        print(f"  maximum delta: {maximum:.9g} (limit {tolerance:.9g})")
    if failures:
        raise SystemExit("parity failures:\n  " + "\n  ".join(failures))


if __name__ == "__main__":
    main()
