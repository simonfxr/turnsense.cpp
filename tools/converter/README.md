# TurnSense model conversion

TurnSense uses a two-stage, deterministic GGUF workflow:

1. Convert the pinned F32 ONNX model to the **canonical F32 GGUF** while merging
   LoRA projections.
2. Optionally quantize that validated F32 GGUF with the native
   `turnsense_quantize` executable and official upstream ggml.

The dynamically quantized ONNX graph is not a production conversion source.
The Python converter deliberately emits F32 only and contains no quantizer.

## Prerequisites

```bash
python -m venv tools/converter/.venv
source tools/converter/.venv/bin/activate
pip install -r tools/converter/requirements.txt
```

The model directory must contain:

- `model_preprocessed.onnx`
- `tokenizer.json`
- `tokenizer_config.json`

The converter verifies the pinned model and tokenizer SHA-256 hashes by default.
`--allow-unpinned` is intended only for deliberately compatible development
inputs.

## Create the canonical F32 GGUF

From the repository root:

```bash
python -m tools.converter.convert \
  --model-dir models \
  --output models/turnsense-f32.gguf
```

The converter:

- validates the fixed SmolLM2/TurnSense topology;
- merges each projection as `base + lora_a @ lora_b` in F32;
- writes all 273 tensors in the canonical naming and shape layout;
- embeds the exact tokenizer vocabulary, merges, special tokens, and metadata;
- records source revision and SHA-256 provenance.

For the pinned inputs, the canonical artifact is:

| Artifact | Size | SHA-256 |
|---|---:|---|
| `turnsense-f32.gguf` | 540,047,168 bytes | `0eb7d0ea7bccbcd2f9aa4b722ee202efbf53b4e430ba90c527548f8578d2460e` |

## Create the selective Q8_0 GGUF

Build the native tool and quantize only from the canonical F32 artifact:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target turnsense_quantize

./build/turnsense_quantize \
  models/turnsense-f32.gguf \
  models/turnsense-q8_0.gguf
```

`turnsense_quantize` uses upstream `ggml_quantize_chunk`. It applies this exact
storage policy:

- **Q8_0:** token embedding and every transformer attention/FFN projection
  matrix (`attn_q`, `attn_k`, `attn_v`, `attn_output`, `ffn_gate`, `ffn_up`,
  `ffn_down`);
- **F32:** all attention and FFN RMS norm vectors, final output norm, and the
  classifier.

This quantizes 211 tensors and retains 62 as F32. The runtime rejects any Q8_0
GGUF that does not match this policy exactly.

For the pinned canonical F32 artifact, the output is deterministic:

| Artifact | Size | SHA-256 |
|---|---:|---|
| `turnsense-q8_0.gguf` | 145,012,704 bytes | `e978f2462e1887c2959173066e2f534f3c02fea686323bfc454aa37842970966` |

Tensor payload decreases from 513.14 MiB to 136.40 MiB (3.76x). Repeated native
quantization produces a byte-identical file.

## Validation

Run converter self-tests:

```bash
python tools/converter/self_test.py
```

Validate runtime parity, including Q8_0 against the native F32 baseline:

```bash
python validate_parity.py \
  --helper build/test_parity_helper \
  --fp32 models/turnsense-f32.gguf \
  --quantized models/turnsense-q8_0.gguf \
  --quantized-tolerance 0.05
```

Add `--vulkan` and use a Vulkan-enabled helper for Vulkan validation. Model
binaries are ignored by Git and are never installed with the library.
