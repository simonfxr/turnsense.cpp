"""
ONNX model parser for turnsense LoRA-merged models.

Extracts weights from the ONNX graph by parsing semantic MatMul node names.
Supports both FP32 (model_preprocessed.onnx) and quantized (model_quantized.onnx) models.

ONNX graph structure for LoRA projections:
  - base_layer/MatMul: base weight [in_features, out_features]
  - default/MatMul: LoRA A weight [in_features, rank]
  - default_1/MatMul: LoRA B weight [rank, out_features]

Merge formula: merged = base + A @ B (alpha/r = 1)
ONNX weight orientation: [in_features, out_features]
GGUF weight orientation: [out_features, in_features] (transposed)
"""

import re
from typing import Dict, Tuple, Optional
import numpy as np


# Expected architecture
N_LAYERS = 30
HIDDEN_SIZE = 576
INTERMEDIATE_SIZE = 1536
NUM_HEADS = 9
NUM_KV_HEADS = 3
HEAD_DIM = 64
VOCAB_SIZE = 49152
NUM_LABELS = 2
LORA_RANK = 128

# Projection shapes: (in_features, out_features) in ONNX orientation
PROJ_SHAPES = {
    "q_proj": (HIDDEN_SIZE, HIDDEN_SIZE),        # (576, 576)
    "k_proj": (HIDDEN_SIZE, NUM_KV_HEADS * HEAD_DIM),  # (576, 192)
    "v_proj": (HIDDEN_SIZE, NUM_KV_HEADS * HEAD_DIM),  # (576, 192)
    "o_proj": (HIDDEN_SIZE, HIDDEN_SIZE),        # (576, 576)
    "gate_proj": (HIDDEN_SIZE, INTERMEDIATE_SIZE),  # (576, 1536)
    "up_proj": (HIDDEN_SIZE, INTERMEDIATE_SIZE),    # (576, 1536)
    "down_proj": (INTERMEDIATE_SIZE, HIDDEN_SIZE),  # (1536, 576)
}

# Node name pattern for LoRA projections
# e.g. /model/model/layers.0/self_attn/q_proj/base_layer/MatMul
#      /model/model/layers.0/self_attn/q_proj/default/MatMul
#      /model/model/layers.0/self_attn/q_proj/default_1/MatMul
#      /model/model/layers.0/mlp/gate_proj/base_layer/MatMul
ATTN_PROJ_RE = re.compile(
    r"/model/model/layers\.(\d+)/self_attn/([qkvo]_proj)/(base_layer|default|default_1)/MatMul"
)
MLP_PROJ_RE = re.compile(
    r"/model/model/layers\.(\d+)/mlp/(gate_proj|up_proj|down_proj)/(base_layer|default|default_1)/MatMul"
)
SCORE_RE = re.compile(r"/model/score/default/MatMul")


def _get_numpy_from_initializer(init, onnx_module) -> np.ndarray:
    """Extract numpy array from ONNX TensorProto initializer."""
    return np.array(onnx_module.numpy_helper.to_array(init))


class OnnxModelParser:
    """Parse ONNX model and extract LoRA-decomposed weights."""

    def __init__(self, model_path: str, is_quantized: bool = False):
        import onnx
        from onnx import numpy_helper

        self.onnx = onnx
        self.numpy_helper = numpy_helper
        self.is_quantized = is_quantized

        print(f"Loading ONNX model: {model_path}")
        self.model = onnx.load(model_path)
        print(f"  Graph: {self.model.graph.name}")
        print(f"  Initializers: {len(self.model.graph.initializer)}")

        # Build initializer lookup
        self._inits: Dict[str, any] = {}
        for init in self.model.graph.initializer:
            self._inits[init.name] = init

        # Build node lookup by name
        self._nodes_by_name: Dict[str, any] = {}
        for node in self.model.graph.node:
            if node.name:
                self._nodes_by_name[node.name] = node

        # Parse the graph to map semantic names -> weight initializer names
        self._weight_map = self._build_weight_map()

    def _build_weight_map(self) -> Dict[str, Dict[str, str]]:
        """
        Build mapping from semantic projection names to their ONNX initializer names.

        Returns dict like:
        {
            "layers.0.self_attn.q_proj": {
                "base": "onnx::MatMul_10866",
                "lora_a": "onnx::MatMul_10867",
                "lora_b": "onnx::MatMul_10868",
            },
            ...
        }
        """
        weight_map = {}

        if self.is_quantized:
            # In quantized model, look for MatMulInteger nodes
            nodes = [n for n in self.model.graph.node
                     if n.op_type in ("MatMulInteger", "MatMul")]
        else:
            nodes = [n for n in self.model.graph.node if n.op_type == "MatMul"]

        for node in nodes:
            name = node.name

            # Strip _quant suffix for quantized model
            clean_name = name.replace("_quant", "")

            # Try attention projection pattern
            m = ATTN_PROJ_RE.match(clean_name)
            if m:
                layer_idx = int(m.group(1))
                proj = m.group(2)
                role = m.group(3)
                key = f"layers.{layer_idx}.self_attn.{proj}"

                if key not in weight_map:
                    weight_map[key] = {}

                # Get the weight input (second input for MatMul, or for quantized)
                weight_name = self._get_weight_input(node)
                if role == "base_layer":
                    weight_map[key]["base"] = weight_name
                elif role == "default":
                    weight_map[key]["lora_a"] = weight_name
                elif role == "default_1":
                    weight_map[key]["lora_b"] = weight_name
                continue

            # Try MLP projection pattern
            m = MLP_PROJ_RE.match(clean_name)
            if m:
                layer_idx = int(m.group(1))
                proj = m.group(2)
                role = m.group(3)
                key = f"layers.{layer_idx}.mlp.{proj}"

                if key not in weight_map:
                    weight_map[key] = {}

                weight_name = self._get_weight_input(node)
                if role == "base_layer":
                    weight_map[key]["base"] = weight_name
                elif role == "default":
                    weight_map[key]["lora_a"] = weight_name
                elif role == "default_1":
                    weight_map[key]["lora_b"] = weight_name
                continue

            # Try score layer
            m = SCORE_RE.match(clean_name)
            if m:
                weight_name = self._get_weight_input(node)
                weight_map["score"] = {"base": weight_name}
                continue

        return weight_map

    def _get_weight_input(self, node) -> str:
        """Get the weight initializer name from a MatMul/MatMulInteger node."""
        if node.op_type == "MatMulInteger":
            # MatMulInteger inputs: [A_quantized, B_quantized, A_zero_point, B_zero_point]
            # The B (weight) is input[1], which is the quantized weight
            # Strip _quantized suffix to get base name
            weight_name = node.input[1]
            if weight_name.endswith("_quantized"):
                weight_name = weight_name[:-len("_quantized")]
            return weight_name
        else:
            # MatMul inputs: [activation, weight]
            return node.input[1]

    def get_weight_fp32(self, init_name: str) -> np.ndarray:
        """
        Get a weight as FP32 numpy array.
        For quantized models, dequantizes using scale and zero_point.
        """
        if self.is_quantized:
            # Look for quantized version
            q_name = init_name + "_quantized"
            s_name = init_name + "_scale"
            z_name = init_name + "_zero_point"

            if q_name in self._inits:
                q_data = _get_numpy_from_initializer(self._inits[q_name], self)
                scale = _get_numpy_from_initializer(self._inits[s_name], self)
                zero_point = _get_numpy_from_initializer(self._inits[z_name], self)

                # Dequantize: float = (quantized - zero_point) * scale
                dequantized = (q_data.astype(np.float32) - zero_point.astype(np.float32)) * scale.astype(np.float32)
                return dequantized
            elif init_name in self._inits:
                # Non-quantized initializer (e.g., norms)
                return _get_numpy_from_initializer(self._inits[init_name], self).astype(np.float32)
            else:
                raise KeyError(f"Initializer not found: {init_name} (tried {q_name})")
        else:
            if init_name not in self._inits:
                raise KeyError(f"Initializer not found: {init_name}")
            return _get_numpy_from_initializer(self._inits[init_name], self).astype(np.float32)

    def get_merged_projection(self, semantic_key: str) -> np.ndarray:
        """
        Get a merged projection weight (base + A @ B) in FP32.

        For the score layer (no LoRA), returns just the base weight.
        Returns weight in ONNX orientation [in_features, out_features].
        """
        entry = self._weight_map[semantic_key]

        base = self.get_weight_fp32(entry["base"])

        if "lora_a" in entry and "lora_b" in entry:
            lora_a = self.get_weight_fp32(entry["lora_a"])
            lora_b = self.get_weight_fp32(entry["lora_b"])

            # Merge: merged = base + A @ B
            # A is [in_features, rank], B is [rank, out_features]
            # alpha/r = 128/128 = 1, so no scaling needed
            merged = base + lora_a @ lora_b
            return merged
        else:
            return base

    def get_embedding_weight(self) -> np.ndarray:
        """Get the token embedding weight [vocab_size, hidden_size]."""
        init_name = "model.model.embed_tokens.weight"
        return self.get_weight_fp32(init_name)

    def get_norm_weight(self, layer_idx: int, norm_type: str) -> np.ndarray:
        """
        Get a layer norm weight.
        norm_type: "input_layernorm" or "post_attention_layernorm"
        """
        init_name = f"model.model.layers.{layer_idx}.{norm_type}.weight"
        return self.get_weight_fp32(init_name)

    def get_final_norm_weight(self) -> np.ndarray:
        """Get the final RMSNorm weight."""
        return self.get_weight_fp32("model.model.norm.weight")

    def validate(self):
        """
        Validate that all expected tensors are present with correct shapes.
        Raises ValueError if validation fails.
        """
        errors = []

        # Check embedding
        try:
            emb = self.get_embedding_weight()
            if emb.shape != (VOCAB_SIZE, HIDDEN_SIZE):
                errors.append(f"Embedding shape mismatch: {emb.shape} != ({VOCAB_SIZE}, {HIDDEN_SIZE})")
        except KeyError as e:
            errors.append(f"Missing embedding: {e}")

        # Check all layer projections
        for layer_idx in range(N_LAYERS):
            for proj_group, projs in [
                ("self_attn", ["q_proj", "k_proj", "v_proj", "o_proj"]),
                ("mlp", ["gate_proj", "up_proj", "down_proj"]),
            ]:
                for proj in projs:
                    key = f"layers.{layer_idx}.{proj_group}.{proj}"
                    if key not in self._weight_map:
                        errors.append(f"Missing projection: {key}")
                        continue

                    entry = self._weight_map[key]
                    expected_roles = {"base", "lora_a", "lora_b"}
                    actual_roles = set(entry.keys())
                    if actual_roles != expected_roles:
                        errors.append(f"Projection {key}: expected roles {expected_roles}, got {actual_roles}")

                    # Validate shapes
                    try:
                        in_dim, out_dim = PROJ_SHAPES[proj]
                        base = self.get_weight_fp32(entry["base"])
                        if base.shape != (in_dim, out_dim):
                            errors.append(f"{key} base shape: {base.shape} != ({in_dim}, {out_dim})")

                        lora_a = self.get_weight_fp32(entry["lora_a"])
                        if lora_a.shape != (in_dim, LORA_RANK):
                            errors.append(f"{key} lora_a shape: {lora_a.shape} != ({in_dim}, {LORA_RANK})")

                        lora_b = self.get_weight_fp32(entry["lora_b"])
                        if lora_b.shape != (LORA_RANK, out_dim):
                            errors.append(f"{key} lora_b shape: {lora_b.shape} != ({LORA_RANK}, {out_dim})")
                    except KeyError as e:
                        errors.append(f"{key} missing weight: {e}")

            # Check norms
            for norm_type in ["input_layernorm", "post_attention_layernorm"]:
                try:
                    norm = self.get_norm_weight(layer_idx, norm_type)
                    if norm.shape != (HIDDEN_SIZE,):
                        errors.append(f"Layer {layer_idx} {norm_type}: shape {norm.shape} != ({HIDDEN_SIZE},)")
                except KeyError as e:
                    errors.append(f"Layer {layer_idx} {norm_type}: {e}")

        # Check score layer
        if "score" not in self._weight_map:
            errors.append("Missing score layer")
        else:
            try:
                score = self.get_merged_projection("score")
                if score.shape != (HIDDEN_SIZE, NUM_LABELS):
                    errors.append(f"Score shape: {score.shape} != ({HIDDEN_SIZE}, {NUM_LABELS})")
            except KeyError as e:
                errors.append(f"Score layer: {e}")

        # Check final norm
        try:
            fnorm = self.get_final_norm_weight()
            if fnorm.shape != (HIDDEN_SIZE,):
                errors.append(f"Final norm shape: {fnorm.shape} != ({HIDDEN_SIZE},)")
        except KeyError as e:
            errors.append(f"Final norm: {e}")

        if errors:
            raise ValueError(
                f"Model validation failed with {len(errors)} error(s):\n"
                + "\n".join(f"  - {e}" for e in errors)
            )

        # Summary
        n_projections = len([k for k in self._weight_map if k != "score"])
        print(f"  Validation passed: {n_projections} projections + 1 score + "
              f"{N_LAYERS * 2 + 1} norms + 1 embedding")
