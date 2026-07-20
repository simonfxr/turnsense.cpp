#!/usr/bin/env python3
"""Exercise strict native rejection of malformed GGUF files."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path


def must_reject(helper: Path, model: Path, description: str) -> None:
    process = subprocess.run(
        [str(helper), str(model), "44", "108", "4093", "108", "46", "38699"],
        capture_output=True, text=True,
    )
    if process.returncode == 0:
        raise RuntimeError(f"runtime accepted {description}")
    if "failed" not in process.stderr.lower():
        raise RuntimeError(
            f"runtime rejected {description} without actionable error: "
            f"{process.stderr!r}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("helper", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    prefix = args.model.read_bytes()[: 8 * 1024 * 1024]

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        bad_magic = root / "bad-magic.gguf"
        bad_magic.write_bytes(b"NOPE")
        must_reject(args.helper, bad_magic, "invalid GGUF magic")

        marker = b"turnsense"
        offset = prefix.find(marker)
        if offset < 0:
            raise RuntimeError("architecture value not found in GGUF metadata")
        wrong_arch_data = bytearray(prefix)
        wrong_arch_data[offset : offset + len(marker)] = b"badmodelx"
        wrong_arch = root / "wrong-architecture.gguf"
        wrong_arch.write_bytes(wrong_arch_data)
        must_reject(args.helper, wrong_arch, "wrong architecture metadata")

        truncated = root / "truncated.gguf"
        truncated.write_bytes(prefix)
        must_reject(args.helper, truncated, "truncated tensor data")


if __name__ == "__main__":
    main()
