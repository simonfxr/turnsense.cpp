# Third-Party Notices

## ggml

- Source: <https://github.com/ggml-org/ggml>
- Revision: `9be313313c8ecb9488911bd64550190e3ed80f38` (v0.17.0)
- License: MIT
- Copyright: Georgi Gerganov and contributors

The production library uses the official pinned ggml source at `ggml/` for
GGUF loading, graph execution, and CPU/Vulkan backends. See
`ggml/LICENSE`.

## TurnSense model and upstream repository

- Source: <https://github.com/latishab/turnsense>
- Source revision: `b40a25b4da94c961b64393752e507f59295061ad`
- Model: <https://huggingface.co/latishab/turnsense>
- Model revision: `1ddc8f679abf3d9a42a93373b0e709f0c9d7fe63`
- License: Apache License 2.0
- Copyright: Latisha Besariani Hendra

The ONNX and tokenizer artifacts are user-downloaded conversion/reference
inputs and are not distributed in this source repository. Exact provenance and
hashes are recorded in `docs/model-provenance.md`.

## Python conversion/reference dependencies

The optional converter and reference scripts use NumPy, ONNX, ONNX Runtime,
and Hugging Face tokenizers under their respective licenses. These packages
are not vendored or linked into the production library.
