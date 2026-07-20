"""
Q8_0 block quantization encoder.

Q8_0 format: blocks of 32 values
  - 1 × float16 scale (2 bytes)
  - 32 × int8 quantized values (32 bytes)
  Total: 34 bytes per block

Quantization: for each block of 32 floats:
  scale = max(abs(block)) / 127.0
  quantized[i] = round(block[i] / scale)  (clamped to [-128, 127])

This is deterministic: uses nearest-even rounding via numpy.
"""

import numpy as np

Q8_0_BLOCK_SIZE = 32
Q8_0_BYTES_PER_BLOCK = 34  # 2 (f16 scale) + 32 (int8 values)


def quantize_q8_0(data: np.ndarray) -> bytes:
    """
    Quantize a float32 array to Q8_0 format.

    Args:
        data: float32 array, total elements must be divisible by 32.
              Typically shape is (rows, cols) where cols % 32 == 0.

    Returns:
        Raw Q8_0 encoded bytes.
    """
    flat = data.astype(np.float32).ravel()
    n = flat.shape[0]
    if n % Q8_0_BLOCK_SIZE != 0:
        raise ValueError(
            f"Q8_0 quantization requires element count divisible by {Q8_0_BLOCK_SIZE}, "
            f"got {n}"
        )

    n_blocks = n // Q8_0_BLOCK_SIZE
    blocks = flat.reshape(n_blocks, Q8_0_BLOCK_SIZE)

    # Compute scale per block: max absolute value / 127
    amax = np.abs(blocks).max(axis=1)
    # Avoid division by zero
    scales = np.where(amax == 0, 0.0, amax / 127.0).astype(np.float32)

    # Quantize: round to nearest int8
    # Use safe division (where scale is 0, quantized values are 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        inv_scales = np.where(scales == 0, 0.0, 1.0 / scales)
    quantized = np.clip(
        np.round(blocks * inv_scales[:, np.newaxis]), -128, 127
    ).astype(np.int8)

    # Clamp to [-128, 127] (should already be in range but be safe)
    quantized = np.clip(quantized, -128, 127).astype(np.int8)

    # Pack: f16 scale + 32 int8 values per block
    # Convert scales to float16
    scales_f16 = scales.astype(np.float16)

    # Build output buffer
    out = bytearray(n_blocks * Q8_0_BYTES_PER_BLOCK)
    for i in range(n_blocks):
        offset = i * Q8_0_BYTES_PER_BLOCK
        out[offset:offset + 2] = scales_f16[i].tobytes()
        out[offset + 2:offset + Q8_0_BYTES_PER_BLOCK] = quantized[i].tobytes()

    return bytes(out)


def quantize_q8_0_fast(data: np.ndarray) -> bytes:
    """
    Vectorized Q8_0 quantization (faster for large tensors).

    Same semantics as quantize_q8_0 but uses bulk memory operations.
    """
    flat = data.astype(np.float32).ravel()
    n = flat.shape[0]
    if n % Q8_0_BLOCK_SIZE != 0:
        raise ValueError(
            f"Q8_0 quantization requires element count divisible by {Q8_0_BLOCK_SIZE}, "
            f"got {n}"
        )

    n_blocks = n // Q8_0_BLOCK_SIZE
    blocks = flat.reshape(n_blocks, Q8_0_BLOCK_SIZE)

    # Compute scales
    amax = np.abs(blocks).max(axis=1)
    scales = np.where(amax == 0, 0.0, amax / 127.0).astype(np.float32)
    with np.errstate(divide='ignore', invalid='ignore'):
        inv_scales = np.where(scales == 0, 0.0, 1.0 / scales)

    # Quantize all blocks at once
    quantized = np.round(blocks * inv_scales[:, np.newaxis]).astype(np.int8)

    # Convert scales to f16
    scales_f16 = scales.astype(np.float16)

    # Interleave into output buffer
    # Each block: [2 bytes scale][32 bytes quants]
    out = np.empty(n_blocks * Q8_0_BYTES_PER_BLOCK, dtype=np.uint8)

    # Write scales (2 bytes each)
    scale_bytes = scales_f16.view(np.uint8).reshape(n_blocks, 2)
    quant_bytes = quantized.view(np.uint8).reshape(n_blocks, Q8_0_BLOCK_SIZE)

    for i in range(n_blocks):
        offset = i * Q8_0_BYTES_PER_BLOCK
        out[offset:offset + 2] = scale_bytes[i]
        out[offset + 2:offset + Q8_0_BYTES_PER_BLOCK] = quant_bytes[i]

    return out.tobytes()
