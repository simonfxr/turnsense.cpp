# turnsense ONNX-to-GGUF Converter

Deterministic converter for turnsense LoRA-finetuned ONNX models (SmolLM2-135M
architecture) to GGUF v3 format with merged LoRA weights.

## Usage

```bash
# Activate the converter venv
source tools/converter/.venv/bin/activate

# Convert FP32 model (from model_preprocessed.onnx)
python -m tools.converter.convert \
    --model-dir models/ \
    --type f32 \
    --output models/turnsense-f32.gguf

# Convert to Q8_0 (quantize merged weights from quantized ONNX source)
python -m tools.converter.convert \
    --model-dir models/ \
    --type q8_0 \
    --source quantized \
    --output models/turnsense-q8_0.gguf

# Inspect a GGUF file
python -m tools.converter.convert \
    --model-dir models/ \
    --type f32 \
    --output models/turnsense-f32.gguf \
    --inspect
```

### Options

| Flag | Description |
|------|-------------|
| `--model-dir` | Directory with ONNX model + tokenizer.json |
| `--type` | Output type: `f32` or `q8_0` |
| `--source` | Source ONNX: `preprocessed`, `quantized`, or `auto` |
| `--output` | Output GGUF file path |
| `--inspect` | Print GGUF contents after conversion |

### Self-Tests

```bash
python -m tools.converter.self_test
```

## Architecture

### Source Model: SmolLM2-135M + LoRA (SEQ_CLS)

- **Base**: HuggingFaceTB/SmolLM2-135M-Instruct
- **Task**: Sequence Classification (2 labels: NON_EOU, EOU)
- **LoRA**: r=128, alpha=128 (scale factor = 1.0)
- **Targets**: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj

### Model Dimensions

| Parameter | Value |
|-----------|-------|
| hidden_size | 576 |
| intermediate_size | 1536 |
| num_attention_heads | 9 |
| num_kv_heads | 3 |
| head_dim | 64 |
| num_layers | 30 |
| vocab_size | 49152 |
| num_labels | 2 |
| max_position | 8192 |

## Tensor Layout

The output GGUF contains **273 tensors**:
- 1 token embedding
- 30 layers × 9 tensors (2 norms + 7 projections) = 270
- 1 output norm
- 1 classifier

Of these, **212 are merged linear projections** (210 LoRA-merged layer weights +
1 embedding + 1 classifier) and **61 are RMSNorm vectors** (30×2 per-layer + 1 final).

### Tensor Names and Shapes

All 2D weight tensors are stored in GGUF row-major convention:
**[out_features, in_features]** (transposed from ONNX [in_features, out_features]).

```
token_embd.weight              [49152, 576]    # NOT transposed (embedding lookup)

blk.{i}.attn_norm.weight       [576]           # RMSNorm (F32 always)
blk.{i}.attn_q.weight          [576, 576]      # = (base_q + loraA_q @ loraB_q).T
blk.{i}.attn_k.weight          [192, 576]      # = (base_k + loraA_k @ loraB_k).T
blk.{i}.attn_v.weight          [192, 576]      # = (base_v + loraA_v @ loraB_v).T
blk.{i}.attn_output.weight     [576, 576]      # = (base_o + loraA_o @ loraB_o).T
blk.{i}.ffn_norm.weight        [576]           # RMSNorm (F32 always)
blk.{i}.ffn_gate.weight        [1536, 576]     # = (base_gate + loraA_gate @ loraB_gate).T
blk.{i}.ffn_up.weight          [1536, 576]     # = (base_up + loraA_up @ loraB_up).T
blk.{i}.ffn_down.weight        [576, 1536]     # = (base_down + loraA_down @ loraB_down).T

output_norm.weight             [576]           # Final RMSNorm (F32 always)
classifier.weight              [2, 576]        # Score head (transposed)
```

### Weight Orientation

| Context | Convention | Example (q_proj) |
|---------|-----------|-----------------|
| ONNX source | [in, out] | [576, 576] |
| LoRA A (ONNX) | [in, rank] | [576, 128] |
| LoRA B (ONNX) | [rank, out] | [128, 576] |
| Merged (ONNX) | [in, out] | [576, 576] |
| **GGUF output** | **[out, in]** | **[576, 576]** |

Merge formula: `merged = (base + A @ B).T`

Alpha/r = 128/128 = 1.0, so no LoRA scaling is applied.

## LoRA Merge Process

For FP32 source (`model_preprocessed.onnx`):
1. Extract base weight from `{proj}/base_layer/MatMul` node
2. Extract LoRA A from `{proj}/default/MatMul` node
3. Extract LoRA B from `{proj}/default_1/MatMul` node
4. Compute: `merged = base + A @ B` (all FP32)
5. Transpose to GGUF orientation

For quantized source (`model_quantized.onnx`):
1. Dequantize each weight: `float = (quantized - zero_point) * scale`
2. Then merge as above (all operations in FP32)

## Quantization (Q8_0)

When `--type q8_0` is specified, merged FP32 weights are quantized to Q8_0:

- Block size: 32 elements
- Per-block: 1× float16 scale + 32× int8 values = 34 bytes
- Algorithm: `scale = max(|block|) / 127; q[i] = round(x[i] / scale)`
- Norm vectors are always kept as F32

## GGUF Metadata

The output includes full architecture and tokenizer metadata:

```
general.architecture        = "turnsense"
general.name                = "turnsense-v1"
general.file_type           = 0 (F32) or 7 (Q8_0)
general.source.hash_sha256  = <sha256 of source ONNX>
general.source.variant      = "fp32-onnx" or "quantized-onnx"
general.source.revision     = "1ddc8f679abf3d9a42a93373b0e709f0c9d7fe63"
general.quantization        = "f32" or "q8_0"

turnsense.file_version      = 1
turnsense.block_count       = 30
turnsense.context_length    = 256
turnsense.embedding_length  = 576
turnsense.feed_forward_length = 1536
turnsense.attention.head_count = 9
turnsense.attention.head_count_kv = 3
turnsense.attention.key_length = 64
turnsense.attention.value_length = 64
turnsense.attention.layer_norm_rms_epsilon = 1e-5
turnsense.rope.freq_base    = 100000
turnsense.vocab_size        = 49152
turnsense.prompt_prefix     = "<|user|> "

classifier.num_labels       = 2
classifier.labels           = ["NON_EOU", "EOU"]

tokenizer.ggml.model        = "gpt2"
tokenizer.ggml.tokens       = [49152 strings]
tokenizer.ggml.scores       = [49152 floats]
tokenizer.ggml.token_type   = [49152 ints]
tokenizer.ggml.merges       = [48900 strings]
tokenizer.ggml.bos_token_id = 1   (<|im_start|>)
tokenizer.ggml.eos_token_id = 2   (<|im_end|>)
tokenizer.ggml.unknown_token_id = 0 (<|endoftext|>)
tokenizer.ggml.padding_token_id = 2 (<|im_end|>)
tokenizer.chat_template     = "{% for message in messages %}..."
```

## Source Hashes

| File | SHA256 |
|------|--------|
| model_preprocessed.onnx | `ef6f383f3b15d3ff1477d690aed80dbfc7915f121f975457feef08b4b02804ba` |
| model_quantized.onnx | `a423adf55f5f33cf4ee9e3fe73ec133d0106affae3aa14693417b4a1c79e2df8` |

## Output Hashes

| Output | SHA256 |
|--------|--------|
| turnsense-f32.gguf (from FP32 ONNX) | `0eb7d0ea7bccbcd2f9aa4b722ee202efbf53b4e430ba90c527548f8578d2460e` |
| turnsense-q8_0.gguf (from quantized ONNX) | `e8c009050d6a89d7fe2357bda8f5d3ddf88493a1a114282caf2cdceb17aae705` |

## ONNX Node Name Parsing

The converter uses semantic MatMul node names to identify weights:

```
Pattern (attention):
  /model/model/layers.{L}/self_attn/{proj}/base_layer/MatMul  → base weight
  /model/model/layers.{L}/self_attn/{proj}/default/MatMul     → LoRA A
  /model/model/layers.{L}/self_attn/{proj}/default_1/MatMul   → LoRA B

Pattern (MLP):
  /model/model/layers.{L}/mlp/{proj}/base_layer/MatMul  → base weight
  /model/model/layers.{L}/mlp/{proj}/default/MatMul     → LoRA A
  /model/model/layers.{L}/mlp/{proj}/default_1/MatMul   → LoRA B

Pattern (score/classifier):
  /model/score/default/MatMul  → classifier weight (no LoRA)
```

For quantized models, the suffix `_quant` is stripped from node names, and weights
are found via `{name}_quantized`, `{name}_scale`, `{name}_zero_point` initializers.

## Validation

The converter strictly validates:
- Source ONNX and tokenizer SHA-256 hashes match the pinned release (override
  only with `--allow-unpinned` for an intentionally compatible revision)
- All 210 projections are present with correct LoRA decomposition (base + A + B)
- All weight shapes match expected dimensions
- All 61 norm vectors exist with correct shape [576]
- Score/classifier weight exists with shape [576, 2]
- Token embedding exists with shape [49152, 576]

Any missing or malformed tensor causes conversion to abort with a detailed error message.

## Files

```
tools/converter/
├── __init__.py        # Package marker
├── __main__.py        # Entry point for `python -m tools.converter`
├── convert.py         # Main conversion pipeline
├── gguf_writer.py     # Deterministic GGUF v3 binary writer
├── onnx_parser.py     # ONNX graph parser with LoRA/quantized support
├── quantize.py        # Q8_0 block quantization encoder
├── self_test.py       # Self-test suite
├── verify_gguf.c      # Optional C verification tool (requires ggml)
└── README.md          # This file
```
