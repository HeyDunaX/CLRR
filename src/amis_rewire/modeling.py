"""Model factory for standard fine-tuning, CLRR, LSR, and Middle-Layer Alignment."""

from __future__ import annotations

from torch import nn
from transformers import AutoModelForSeq2SeqLM

from .clrr import CrossLayerResidualRewire, _find_stack_layers, _hidden_and_repack
from .lsr import JEPAGuidedSeq2SeqLM, LatentSemanticRegularization, _masked_mean_pool

VALID_METHODS = (
    "baseline",
    "middle-align",
    "clrr-enc",
    "clrr-dec",
    "clrr-both",
    "lsr",
    "clrr-enc-lsr",
    "clrr-dec-lsr",
    "clrr-both-lsr",
    "clrr-lsr",
    # Legacy aliases kept for backward compatibility
    "clrr",
    "rewire",
    "jepa",
    "jepa-clrr",
    "jepa-clrr-enc",
)


def wrap_model(
    base_model: nn.Module,
    method: str,
    *,
    distance: int = 2,
    strength: float = 0.1,
    stack: str = "encoder",
    align_weight: float | None = None,
    jepa_weight: float | None = None,
    middle_layer_idx: int | None = None,
    alignment_temperature: float = 0.1,
) -> nn.Module:
    """Wrap an instantiated Seq2Seq model with the requested adaptation method."""
    weight = 0.1 if (align_weight is None and jepa_weight is None) else (
        float(align_weight) if align_weight is not None else float(jepa_weight)
    )
    method_clean = method.lower().strip()

    if method_clean in ("baseline", "none"):
        return base_model

    if method_clean == "middle-align":
        from comparative_baselines.middle_align_acl2025.model import MiddleAlignMT5

        if middle_layer_idx is None:
            num_layers = len(_find_stack_layers(base_model, "encoder"))
            middle_layer_idx = max(1, num_layers // 2)
        pad_id = getattr(base_model.config, "pad_token_id", 0) or 0
        return MiddleAlignMT5(
            base_model,
            middle_layer_idx=middle_layer_idx,
            temperature=alignment_temperature,
            align_weight=weight,
            pad_token_id=pad_id,
        )

    if method_clean in ("clrr-enc", "clrr", "rewire"):
        resolved_stack = "encoder" if method_clean == "clrr-enc" else stack
        return CrossLayerResidualRewire(base_model, distance=distance, strength=strength, stack=resolved_stack)

    if method_clean == "clrr-dec":
        return CrossLayerResidualRewire(base_model, distance=distance, strength=strength, stack="decoder")

    if method_clean == "clrr-both":
        return CrossLayerResidualRewire(base_model, distance=distance, strength=strength, stack="both")

    if method_clean in ("lsr", "jepa"):
        return LatentSemanticRegularization(base_model, align_weight=weight)

    if method_clean in ("clrr-enc-lsr", "jepa-clrr-enc"):
        rewired = CrossLayerResidualRewire(base_model, distance=distance, strength=strength, stack="encoder")
        return LatentSemanticRegularization(rewired, align_weight=weight)

    if method_clean == "clrr-dec-lsr":
        rewired = CrossLayerResidualRewire(base_model, distance=distance, strength=strength, stack="decoder")
        return LatentSemanticRegularization(rewired, align_weight=weight)

    if method_clean == "clrr-both-lsr":
        rewired = CrossLayerResidualRewire(base_model, distance=distance, strength=strength, stack="both")
        return LatentSemanticRegularization(rewired, align_weight=weight)

    if method_clean in ("clrr-lsr", "jepa-clrr"):
        rewired = CrossLayerResidualRewire(base_model, distance=distance, strength=strength, stack=stack)
        return LatentSemanticRegularization(rewired, align_weight=weight)

    raise ValueError(f"Unknown method '{method}'. Valid options: {', '.join(VALID_METHODS)}")


def load_model(
    model_name: str,
    method: str,
    distance: int = 2,
    strength: float = 0.1,
    stack: str = "encoder",
    align_weight: float | None = None,
    jepa_weight: float | None = None,
    revision: str | None = None,
    middle_layer_idx: int | None = None,
    alignment_temperature: float = 0.1,
) -> nn.Module:
    """Load a pretrained Seq2Seq checkpoint and apply the requested method wrapper."""
    base_model = AutoModelForSeq2SeqLM.from_pretrained(model_name, revision=revision)
    return wrap_model(
        base_model,
        method,
        distance=distance,
        strength=strength,
        stack=stack,
        align_weight=align_weight,
        jepa_weight=jepa_weight,
        middle_layer_idx=middle_layer_idx,
        alignment_temperature=alignment_temperature,
    )


__all__ = [
    "CrossLayerResidualRewire",
    "JEPAGuidedSeq2SeqLM",
    "LatentSemanticRegularization",
    "VALID_METHODS",
    "_find_stack_layers",
    "_hidden_and_repack",
    "_masked_mean_pool",
    "load_model",
    "wrap_model",
]
