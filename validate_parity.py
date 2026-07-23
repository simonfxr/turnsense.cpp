#!/usr/bin/env python3
"""Validate F32 against ONNX and optional Q8_0 against native F32."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path


def run(helper: Path, model: Path, token_ids: list[int], backend_flag: str | None) -> list[float]:
    backend = [backend_flag] if backend_flag else []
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
        help="optionally validate a selective Q8_0 GGUF against native F32",
    )
    parser.add_argument("--fp32-tolerance", type=float, default=1e-6)
    parser.add_argument("--quantized-tolerance", type=float, default=5.0e-2)
    parser.add_argument("--vulkan", action="store_true")
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()

    backend_flag = None
    if args.vulkan:
        backend_flag = "--vulkan"
    elif args.cuda:
        backend_flag = "--cuda"

    fixture = json.loads(args.fixture.read_text())
    failures: list[str] = []
    fp32_results: dict[str, list[float]] = {}
    maximum = 0.0
    print(f"fp32 ({args.fp32}) against ONNX Runtime:")
    for sample in fixture["samples"]:
        expected = sample["fp32_probabilities"]
        actual = run(args.helper, args.fp32, sample["token_ids"], backend_flag)
        fp32_results[sample["name"]] = actual
        delta = max(abs(a - b) for a, b in zip(actual, expected, strict=True))
        maximum = max(maximum, delta)
        expected_label = int(expected[1] > expected[0])
        actual_label = int(actual[1] > actual[0])
        print(f"  {sample['name']:<20} EOU={actual[1]:.9f} delta={delta:.3g}")
        if delta > args.fp32_tolerance or actual_label != expected_label:
            failures.append(
                f"fp32/{sample['name']}: delta={delta} labels="
                f"{actual_label}/{expected_label}"
            )
    print(f"  maximum delta: {maximum:.9g} (limit {args.fp32_tolerance:.9g})")

    if args.quantized is not None:
        maximum = 0.0
        print(f"q8_0 ({args.quantized}) against native F32:")
        for sample in fixture["samples"]:
            expected = fp32_results[sample["name"]]
            actual = run(args.helper, args.quantized, sample["token_ids"], backend_flag)
            delta = max(abs(a - b) for a, b in zip(actual, expected, strict=True))
            maximum = max(maximum, delta)
            expected_label = int(expected[1] > expected[0])
            actual_label = int(actual[1] > actual[0])
            print(f"  {sample['name']:<20} EOU={actual[1]:.9f} delta={delta:.3g}")
            if delta > args.quantized_tolerance or actual_label != expected_label:
                failures.append(
                    f"q8_0/{sample['name']}: delta={delta} labels="
                    f"{actual_label}/{expected_label}"
                )
        print(f"  maximum delta: {maximum:.9g} (limit {args.quantized_tolerance:.9g})")
    if failures:
        raise SystemExit("parity failures:\n  " + "\n  ".join(failures))


if __name__ == "__main__":
    main()
