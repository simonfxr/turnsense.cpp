# TurnSense.cpp

A production C/C++ runtime for [TurnSense](https://github.com/latishab/turnsense),
a semantic end-of-utterance detector for voice agents. It converts the upstream
FP32 ONNX model to deterministic GGUF and runs a model-specific native graph
using official upstream ggml. ONNX is not present in the production library.

## Features

- Native SmolLM2 classifier graph over canonical F32 GGUF weights
- Exact embedded GPT-2 byte-level BPE tokenizer and required `<|user|> ` prompt
- Stable C ABI and command-line tool
- CPU and Vulkan backends with CPU fallback scheduling
- Strict GGUF metadata, tensor, tokenizer, type, and shape validation
- Deterministic LoRA merge and ONNX-to-GGUF conversion
- Independent FP32 ONNX Runtime reference fixtures
- Installable static/shared CMake package

The production graph uses only official ggml operations and backend scheduling;
there are no `ggml_map_custom*` callbacks or CPU-only custom graph operations.
The same graph runs through ggml's CPU and Vulkan backends. Vulkan has been
validated on an AMD Radeon RX 7900 XTX.

## Build

Initialize dependencies, then build:

```sh
git submodule update --init --recursive
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Vulkan is enabled by default when its SDK and loader are available. Disable it
for a CPU-only build:

```sh
cmake -S . -B build-cpu -G Ninja -DTURNSENSE_VULKAN=OFF
```

Useful options:

| Option | Default | Purpose |
|---|---:|---|
| `TURNSENSE_VULKAN` | `ON` | Build ggml's Vulkan backend |
| `TURNSENSE_BUILD_CLI` | `ON` | Build `turnsense_cli` |
| `TURNSENSE_BUILD_TESTS` | `ON` | Build tests and parity helper |
| `TURNSENSE_INSTALL` | `ON` | Generate install/package targets |
| `TURNSENSE_WERROR` | `OFF` | Treat warnings in project sources as errors |
| `TURNSENSE_MODEL_PATH` | empty | Enable model-dependent CTest cases |

## Obtain and convert the model

Download the immutable artifacts listed in
[`docs/model-provenance.md`](docs/model-provenance.md). Conversion requires
Python 3, NumPy, and ONNX but production inference does not.

```sh
python -m venv .venv
.venv/bin/pip install -r tools/converter/requirements.txt

# FP32 ONNX -> merged F32 GGUF
.venv/bin/python -m tools.converter \
  --model-dir models --source preprocessed --type f32 \
  --output models/turnsense-f32.gguf
```

The converter verifies pinned input hashes by default and rejects incompatible
or malformed graph structures. Use `--allow-unpinned` only for an intentionally
compatible model revision.

Pinned deterministic outputs from the current converter are:

| Model | Size | SHA-256 |
|---|---:|---|
| `turnsense-f32.gguf` | 515 MiB | `0eb7d0ea7bccbcd2f9aa4b722ee202efbf53b4e430ba90c527548f8578d2460e` |

## CLI

```sh
./build/turnsense_cli --model models/turnsense-f32.gguf \
  --backend cpu --json "I think we should go now."
# {"non_eou":...,"eou":...,"label":1}

echo "I think we should" | ./build/turnsense_cli \
  --model models/turnsense-f32.gguf --backend vulkan
```

`label=0` means `NON_EOU`; `label=1` means `EOU`. Applications should generally
use `prob_eou` with a product-specific threshold rather than treating the model's
argmax as an unchangeable policy.

## C API

```c
#include <turnsense.h>
#include <stdio.h>

turnsense_params params = turnsense_default_params();
params.model_path = "turnsense-f32.gguf";
params.backend = TURNSENSE_BACKEND_AUTO;
params.n_threads = 4;

turnsense_ctx *ctx = turnsense_load(&params);
if (!ctx) {
    fprintf(stderr, "%s\n", turnsense_last_error());
    return 1;
}

turnsense_result result = turnsense_predict_text(ctx,
    "Could you send that report tomorrow?");
printf("EOU probability: %.6f\n", result.prob_eou);
turnsense_free(ctx);
```

`turnsense_predict_text` automatically prepends the exact prompt used upstream.
`turnsense_tokenize` and `turnsense_predict_tokens` are available for systems
that cache or manage tokens themselves. A custom tokenizer callback can override
the embedded tokenizer, but the caller then owns exact prompt compatibility.

Each context is reusable and internally serializes concurrent calls. Do not free
a context while a call using it is active. For parallel inference rather than
serialized access, use one context per worker; each context owns a model copy,
so size the pool deliberately for the selected model and backend.

## Voice-agent integration

TurnSense operates on **text**, not audio. Feed it the latest punctuated STT
utterance when VAD indicates a candidate pause:

1. Keep collecting partial STT text while speech is active.
2. At a candidate pause, pass the best current punctuated transcript to
   `turnsense_predict_text`.
3. Combine `prob_eou` with VAD duration, latency budget, and application policy.
4. If below threshold, continue listening and evaluate the updated transcript.

The upstream model is punctuation-dependent and English-focused. Do not append
`<|im_end|>`; the runtime applies only the documented literal `<|user|> ` prefix.

## Validation

Generate immutable ONNX Runtime fixtures:

```sh
.venv/bin/python tools/generate_onnx_reference.py
```

Compare the native F32 runtime with its source model:

```sh
python validate_parity.py
python validate_parity.py --helper build-vulkan/test_parity_helper \
  --vulkan --fp32-tolerance 1e-3
```

Measured maximum absolute probability differences on the bundled fixtures:

| Backend / GGUF | Corresponding ONNX reference | Max delta | Labels |
|---|---|---:|---|
| CPU F32 | FP32 ONNX | `9.84e-7` | identical |
| Vulkan F32 | FP32 ONNX | `5.69e-4` | identical |

Quantized GGUF generation is deliberately deferred. A future quantizer will use
the validated F32 GGUF as its source of truth and upstream ggml quantization
formats and kernels, rather than reproducing the dynamically quantized ONNX
execution graph.

## Installation

```sh
cmake --install build --prefix /usr/local
```

Consumers can use:

```cmake
find_package(turnsense CONFIG REQUIRED)
target_link_libraries(my_agent PRIVATE turnsense::turnsense)
```

For static installs, the package installs and resolves the pinned ggml package as
a transitive dependency. Shared installs expose only the documented TurnSense C
symbols.

## Licenses

Project code is MIT licensed. Upstream TurnSense model artifacts are Apache-2.0.
See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for pinned dependency and
model notices.
