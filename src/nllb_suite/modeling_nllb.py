"""NLLB-200 model factory supporting all Table 1 baselines and CLRR + LSR variants."""

from __future__ import annotations

from typing import Any

from torch import nn
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

try:
    from amis_rewire.modeling import CrossLayerResidualRewire, LatentSemanticRegularization
    from comparative_baselines.middle_align_acl2025.model import MiddleAlignMT5
    from peft_baselines.bitfit_adapter import apply_bitfit_to_model
    from peft_baselines.lora_adapter import apply_lora_to_model
except ImportError:
    from src.amis_rewire.modeling import CrossLayerResidualRewire, LatentSemanticRegularization
    from src.comparative_baselines.middle_align_acl2025.model import MiddleAlignMT5
    from src.peft_baselines.bitfit_adapter import apply_bitfit_to_model
    from src.peft_baselines.lora_adapter import apply_lora_to_model


DEFAULT_NLLB_MODEL = "facebook/nllb-200-distilled-600M"
DEFAULT_TGT_LANG = "zho_Hant"

SUPPORTED_NLLB_METHODS = (
    "baseline",
    "bitfit",
    "lora",
    "strong_lora_a",
    "strong_lora_b",
    "middle_align",
    "clrr_enc",
    "clrr_dec",
)


def get_nllb_tokenizer(
    model_name: str = DEFAULT_NLLB_MODEL,
    src_lang: str = DEFAULT_TGT_LANG,
    tgt_lang: str = DEFAULT_TGT_LANG,
) -> Any:
    """Load and configure the NLLB SentencePiece tokenizer."""
    return AutoTokenizer.from_pretrained(
        model_name,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        use_fast=True,
    )


def load_nllb_model(
    method: str,
    model_name: str = DEFAULT_NLLB_MODEL,
    distance: int = 2,
    strength: float = 0.1,
    align_weight: float | None = None,
    jepa_weight: float | None = None,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    middle_layer_idx: int = 6,
    middle_align_weight: float = 0.1,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load NLLB-200 and apply the specified experimental configuration.

    Supported methods (Table 1):
      - ``baseline``: Standard full-parameter fine-tuning
      - ``bitfit``: BitFit bias-only tuning (Ben Zaken et al., 2022)
      - ``lora``: Narrow LoRA on ``q_proj, v_proj`` (r=8, alpha=16; Hu et al., 2022)
      - ``strong_lora_a``: All-linear LoRA (r=16, alpha=32, frozen embeddings)
      - ``strong_lora_b``: All-linear LoRA + unfrozen embeddings and LM head
      - ``middle_align``: Middle-Layer Alignment at Layer 6 (Liu & Niehues, 2025)
      - ``clrr_enc``: CLRR on encoder (d=2, alpha=0.1) + LSR (lambda=0.1)
      - ``clrr_dec``: CLRR on decoder (d=2, alpha=0.1) + LSR (lambda=0.1)
    """
    lsr_weight = 0.1 if (align_weight is None and jepa_weight is None) else (
        float(align_weight) if align_weight is not None else float(jepa_weight)
    )
    print(f"[NLLB-200] Loading base model: {model_name}...", flush=True)
    base_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    metadata: dict[str, Any] = {
        "model": model_name,
        "method": method,
        "added_params": 0,
    }

    if method == "baseline":
        model = base_model
        metadata["description"] = "Standard Full Fine-Tuning"

    elif method == "bitfit":
        model, stats = apply_bitfit_to_model(base_model)
        metadata.update(stats)
        metadata["added_params"] = 0
        metadata["description"] = "BitFit Bias-Only Tuning (Ben Zaken et al., 2022)"

    elif method == "lora":
        model, stats = apply_lora_to_model(
            base_model,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["q_proj", "v_proj"],
        )
        metadata.update(stats)
        metadata["description"] = f"Narrow LoRA (r={lora_r}, alpha={lora_alpha}, q/v)"

    elif method == "strong_lora_a":
        model, stats = apply_lora_to_model(
            base_model,
            r=16,
            lora_alpha=32,
            lora_dropout=lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
            modules_to_save=None,
        )
        metadata.update(stats)
        metadata["description"] = "Strong LoRA A: All-Linear (r=16, alpha=32, frozen embeddings)"

    elif method == "strong_lora_b":
        model, stats = apply_lora_to_model(
            base_model,
            r=16,
            lora_alpha=32,
            lora_dropout=lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
            modules_to_save=["shared", "embed_tokens", "lm_head"],
        )
        metadata.update(stats)
        metadata["description"] = "Strong LoRA B: All-Linear + Unfrozen Embeddings (r=16, alpha=32)"

    elif method == "middle_align":
        pad_id = getattr(base_model.config, "pad_token_id", 0) or 0
        model = MiddleAlignMT5(
            base_model,
            middle_layer_idx=middle_layer_idx,
            align_weight=middle_align_weight,
            pad_token_id=pad_id,
        )
        metadata["middle_layer_idx"] = middle_layer_idx
        metadata["align_weight"] = middle_align_weight
        metadata["description"] = f"Middle-Layer Alignment (Layer {middle_layer_idx}, Liu & Niehues, 2025)"

    elif method == "clrr_enc":
        rewired = CrossLayerResidualRewire(
            base_model,
            distance=distance,
            strength=strength,
            stack="encoder",
        )
        model = LatentSemanticRegularization(rewired, align_weight=lsr_weight)
        metadata["rewire_stack"] = "encoder"
        metadata["distance"] = distance
        metadata["strength"] = strength
        metadata["lsr_weight"] = lsr_weight
        metadata["description"] = "CLRR-Enc + LSR"

    elif method == "clrr_dec":
        rewired = CrossLayerResidualRewire(
            base_model,
            distance=distance,
            strength=strength,
            stack="decoder",
        )
        model = LatentSemanticRegularization(rewired, align_weight=lsr_weight)
        metadata["rewire_stack"] = "decoder"
        metadata["distance"] = distance
        metadata["strength"] = strength
        metadata["lsr_weight"] = lsr_weight
        metadata["description"] = "CLRR-Dec + LSR"

    else:
        raise ValueError(
            f"Unknown method '{method}'. Supported methods: {list(SUPPORTED_NLLB_METHODS)}"
        )

    return model, metadata
