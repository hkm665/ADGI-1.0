"""Evidence-based reverse inference for Transformer architecture hypotheses.

This module infers only properties supported by configuration and tensor shapes.
It never claims to recover training data, objectives, intent, or a unique architecture
from weights alone.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Mapping, Sequence, Any


@dataclass(frozen=True)
class ArchitectureHypothesis:
    family: str
    components: tuple[str, ...]
    inferred: Mapping[str, Any]
    evidence: tuple[str, ...]
    unknowns: tuple[str, ...]
    confidence: str
    limitations: tuple[str, ...] = (
        "Tensor shapes do not uniquely identify an architecture.",
        "Weights alone do not reveal training data, training objective, or design intent.",
        "Behavioral equivalence does not prove structural equivalence.",
    )

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["components"] = list(self.components)
        value["evidence"] = list(self.evidence)
        value["unknowns"] = list(self.unknowns)
        value["limitations"] = list(self.limitations)
        return value


def _shape(value: Any) -> tuple[int, ...] | None:
    if isinstance(value, (tuple, list)) and all(isinstance(x, int) and x >= 0 for x in value):
        return tuple(value)
    shape = getattr(value, "shape", None)
    if shape is not None:
        try:
            result = tuple(int(x) for x in shape)
            return result if all(x >= 0 for x in result) else None
        except (TypeError, ValueError):
            return None
    return None


def infer_transformer_architecture(
    config: Mapping[str, Any] | None,
    tensor_shapes: Mapping[str, Any],
) -> ArchitectureHypothesis:
    """Infer a conservative architecture hypothesis from config and state-dict shapes."""
    if not isinstance(tensor_shapes, Mapping):
        raise TypeError("tensor_shapes must be a mapping of parameter names to shapes")
    cfg = dict(config or {})
    shapes = {str(k): _shape(v) for k, v in tensor_shapes.items()}
    shapes = {k: v for k, v in shapes.items() if v is not None}
    evidence: list[str] = []
    unknowns: list[str] = []
    inferred: dict[str, Any] = {}

    for key in ("d_model", "n_layers", "n_heads", "n_kv_heads", "d_ff", "vocab_size", "max_seq_len"):
        if isinstance(cfg.get(key), int):
            inferred[key] = cfg[key]
            evidence.append(f"config.{key}={cfg[key]}")

    layer_ids = set()
    for name in shapes:
        parts = name.split(".")
        for i, part in enumerate(parts[:-1]):
            if part == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                layer_ids.add(int(parts[i + 1]))
    if layer_ids:
        inferred["observed_layer_count"] = max(layer_ids) + 1
        evidence.append(f"parameter names expose {len(layer_ids)} distinct layer indices")
        if "n_layers" not in inferred:
            inferred["n_layers"] = max(layer_ids) + 1

    def first_shape(suffixes: Sequence[str]):
        for name, shape in shapes.items():
            if any(name.endswith(s) for s in suffixes):
                return name, shape
        return None, None

    token_name, token_shape = first_shape(("token_embedding.weight", "embed_tokens.weight", "wte.weight"))
    if token_shape and len(token_shape) == 2:
        inferred.setdefault("vocab_size", token_shape[0])
        inferred.setdefault("d_model", token_shape[1])
        evidence.append(f"{token_name} shape={token_shape} identifies embedding vocabulary and width")

    q_name, q_shape = first_shape(("q_proj.weight", "query.weight", "Wq.weight"))
    k_name, k_shape = first_shape(("k_proj.weight", "key.weight", "Wk.weight"))
    v_name, v_shape = first_shape(("v_proj.weight", "value.weight", "Wv.weight"))
    if q_shape and len(q_shape) == 2:
        evidence.append(f"{q_name} shape={q_shape} exposes query projection dimensions")
        inferred.setdefault("query_projection_shape", list(q_shape))
    if k_shape and len(k_shape) == 2:
        evidence.append(f"{k_name} shape={k_shape} exposes key projection dimensions")
        inferred.setdefault("key_projection_shape", list(k_shape))
    if v_shape and len(v_shape) == 2:
        inferred.setdefault("value_projection_shape", list(v_shape))

    if q_shape and k_shape and len(q_shape) == 2 and len(k_shape) == 2 and q_shape[1] == k_shape[1] and q_shape[0] % k_shape[0] == 0:
        ratio = q_shape[0] // k_shape[0]
        if ratio > 1:
            inferred["query_to_kv_projection_ratio"] = ratio
            evidence.append(f"query/key output-width ratio={ratio}; consistent with grouped-query or multi-query attention")
        else:
            evidence.append("query and key projection widths match; consistent with multi-head attention")
    else:
        unknowns.append("attention head and KV grouping cannot be uniquely recovered from available shapes")

    has_rope = any("inv_freq" in name or "rotary" in name.lower() for name in shapes)
    if has_rope or cfg.get("rope_theta") is not None:
        inferred["positional_encoding"] = "rotary_embedding"
        evidence.append("rotary configuration/buffer marker found")
    else:
        unknowns.append("positional encoding method is not identifiable from supplied evidence")

    has_norm = any("norm" in name.lower() for name in shapes)
    has_gate = any("gate_proj" in name for name in shapes)
    has_up = any("up_proj" in name for name in shapes)
    has_down = any("down_proj" in name for name in shapes)
    if has_norm:
        evidence.append("normalization parameter names found")
    if has_gate and has_up and has_down:
        inferred["feed_forward_family"] = "gated_mlp_candidate"
        evidence.append("gate/up/down projection triplet is consistent with a gated MLP such as SwiGLU")
    elif not (has_gate or has_up or has_down):
        unknowns.append("feed-forward activation and exact MLP form are not identifiable")

    if "n_heads" in inferred and "d_model" in inferred and inferred["d_model"] % inferred["n_heads"] == 0:
        inferred["head_dim_candidate"] = inferred["d_model"] // inferred["n_heads"]
    if "n_kv_heads" in cfg:
        inferred["n_kv_heads"] = cfg["n_kv_heads"]

    components = ["decoder_only_candidate"] if any("causal" in str(k).lower() for k in cfg) else []
    if q_shape:
        components.append("attention_projection")
    if has_rope or cfg.get("rope_theta") is not None:
        components.append("rotary_position_encoding")
    if has_gate and has_up and has_down:
        components.append("gated_feed_forward_candidate")
    if not components:
        family = "transformer_like_unknown"
    else:
        family = "transformer_family_candidate"
    confidence = "high_for_explicit_config_fields" if cfg else "low_to_moderate_from_tensor_shapes"
    if not cfg and len(evidence) >= 5:
        confidence = "moderate_for_observed_structure_only"
    return ArchitectureHypothesis(
        family=family,
        components=tuple(components),
        inferred=inferred,
        evidence=tuple(evidence),
        unknowns=tuple(unknowns),
        confidence=confidence,
    )



def estimate_native_transformer_parameters(*, vocab_size: int, d_model: int,
        n_layers: int, n_heads: int, n_kv_heads: int, d_ff: int,
        context_types: int = 6, tie_embeddings: bool = True) -> int:
    """Exact trainable parameter count for the current ADGI native model layout."""
    dims = (vocab_size, d_model, n_layers, n_heads, n_kv_heads, d_ff, context_types)
    if any(type(x) is not int or x <= 0 for x in dims):
        raise ValueError("all dimensions must be positive integers")
    if d_model % n_heads or n_heads % n_kv_heads or (d_model // n_heads) % 2:
        raise ValueError("incompatible attention dimensions")
    head_dim = d_model // n_heads
    embeddings = (vocab_size + context_types) * d_model
    attention = 2 * d_model * d_model + 2 * n_kv_heads * head_dim * d_model
    norms = 2 * d_model
    swiglu = 3 * d_model * d_ff
    output_head = 0 if tie_embeddings else vocab_size * d_model
    return embeddings + n_layers * (attention + norms + swiglu) + d_model + output_head


def propose_architecture_candidates(
    *,
    vocab_size: int,
    parameter_budget: int,
    widths: Sequence[int] = (128, 256, 384, 512),
    depths: Sequence[int] = (2, 4, 6, 8),
    head_counts: Sequence[int] = (4, 8),
    kv_head_counts: Sequence[int] = (1, 2, 4),
    max_candidates: int = 32,
) -> list[dict[str, int]]:
    """Enumerate valid decoder Transformer candidates under a rough parameter budget.

    This is a search-space generator, not an architecture optimizer. Candidates
    require training and benchmark measurements before any ranking is meaningful.
    """
    if vocab_size <= 0 or parameter_budget <= 0 or max_candidates <= 0:
        raise ValueError("vocab_size, parameter_budget, and max_candidates must be positive")
    candidates = []
    for width in widths:
        for depth in depths:
            for heads in head_counts:
                for kv_heads in kv_head_counts:
                    if width <= 0 or depth <= 0 or heads <= 0 or width % heads:
                        continue
                    if heads % kv_heads or (width // heads) % 2:
                        continue
                    head_dim = width // heads
                    ff = int((8 * width / 3 + 63) // 64 * 64)
                    params = estimate_native_transformer_parameters(
                        vocab_size=vocab_size, d_model=width, n_layers=depth,
                        n_heads=heads, n_kv_heads=kv_heads, d_ff=ff,
                    )
                    if params <= parameter_budget:
                        candidates.append({
                            "vocab_size": vocab_size, "d_model": width, "n_layers": depth,
                            "n_heads": heads, "n_kv_heads": kv_heads, "d_ff": ff,
                            "estimated_parameters": params,
                        })
    candidates.sort(key=lambda x: (x["estimated_parameters"], x["d_model"], x["n_layers"]))
    return candidates[:max_candidates]
