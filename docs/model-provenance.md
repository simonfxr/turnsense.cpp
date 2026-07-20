# Model provenance

TurnSense conversion and parity are pinned to the following immutable upstream
artifacts. The F32 ONNX file is the canonical conversion input. The dynamically
quantized ONNX file is retained only for historical/reference parity and is
never used to derive a production GGUF. Neither is part of the production
runtime or source distribution.

- TurnSense source repository: `latishab/turnsense`
- Source revision: `b40a25b4da94c961b64393752e507f59295061ad`
- Hugging Face repository: `latishab/turnsense`
- Model revision: `1ddc8f679abf3d9a42a93373b0e709f0c9d7fe63`

| Artifact | SHA-256 |
|---|---|
| `model_preprocessed.onnx` | `ef6f383f3b15d3ff1477d690aed80dbfc7915f121f975457feef08b4b02804ba` |
| `model_quantized.onnx` | `a423adf55f5f33cf4ee9e3fe73ec133d0106affae3aa14693417b4a1c79e2df8` |
| `tokenizer.json` | `f41789312f1e8ba7c3d23aed1506bafa29e298c0061d9c6bdc002bde3ef620b3` |
| `tokenizer_config.json` | `7cf288b2d58efff99267a3e2147c5f05338966e185e4d91d799692bf06c00549` |
| `config.json` | `f08d8c8615563f9b8ae589eb8e8b1b9859a6044722e3db8f6a8a400348c188db` |
| `vocab.json` | `82b84012e3add4d01d12ba14442026e49b8cbbaead1f79ecf3d919784f82dc79` |
| `merges.txt` | `0b54e8aa4e53d5383e2e4bc635a56b43f9647f7b13832d5d9ecd8f82dac4f510` |

Download an artifact without following a moving branch:

```sh
revision=1ddc8f679abf3d9a42a93373b0e709f0c9d7fe63
base=https://huggingface.co/latishab/turnsense/resolve/$revision
curl --fail --location --output models/model_preprocessed.onnx \
  "$base/model_preprocessed.onnx"
# Optional reference artifact; not a production conversion source:
curl --fail --location --output models/model_quantized.onnx \
  "$base/model_quantized.onnx"
curl --fail --location --output models/tokenizer.json \
  "$base/tokenizer.json"
sha256sum models/*
```

## Reference semantics

The documented model input is the literal prefix `<|user|> ` followed by the
STT transcript. It is tokenized with the repository's byte-level BPE tokenizer,
right-padded to 256 tokens with token ID 2, and passed with an attention mask.
No `<|im_end|>` marker is appended. Output index 0 is `NON_EOU`; index 1 is
`EOU`.

`tools/generate_onnx_reference.py` validates the pinned hashes before producing
`tests/fixtures/onnx_reference.json` (SHA-256
`3f408e2e83278eb66b05f11f277b2ea5db94c4fbc2e9a1483a7befdca0043c97`).
Each fixture is evaluated independently at batch size 1, matching the native
runtime. This matters because `DynamicQuantizeLinear` reduces over the activation
tensor, so batching unrelated samples changes quantization scales. FP32 and
quantized outputs are stored separately because the upstream quantized graph
performs dynamic UINT8 activation quantization and is not numerically equivalent
to the FP32 graph.

## Canonical production artifacts

Production conversion is intentionally one-way:

```text
model_preprocessed.onnx
  -> deterministic merged F32 GGUF
  -> native upstream-ggml selective Q8_0 GGUF
```

The Python converter cannot emit Q8_0 and does not parse the dynamically
quantized ONNX graph. `turnsense_quantize` accepts only the strictly validated
canonical F32 layout and uses upstream `ggml_quantize_chunk`.

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `turnsense-f32.gguf` | 540,047,168 | `0eb7d0ea7bccbcd2f9aa4b722ee202efbf53b4e430ba90c527548f8578d2460e` |
| `turnsense-q8_0.gguf` | 145,012,704 | `e978f2462e1887c2959173066e2f534f3c02fea686323bfc454aa37842970966` |

The selective Q8_0 policy quantizes `token_embd.weight` and all 210 transformer
attention/FFN projection matrices. All 61 norm vectors and
`classifier.weight` stay F32. This policy is embedded in metadata and enforced
exactly by the runtime. Model binaries are ignored by Git.
