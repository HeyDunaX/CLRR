"""Latent Semantic Regularization (LSR) via shared-encoder bilingual alignment.

Implements Section 3.3–3.4 and Appendix A of:
  "Cross-Layer Residual Rewiring and Latent Semantic Regularization for
   Endangered-Language Translation: A Case Study on Amis-Mandarin"

For each parallel pair (X, Y), the shared encoder produces final hidden states
H_X and H_Y (with the target branch encoded under torch.no_grad()). Masked
mean-pooling and L2 normalization yield unit vectors z_bar_X and z_bar_Y,
optimized with the joint objective:
    L = L_NMT + lambda_align * mean(1 - cos(z_bar_X, z_bar_Y))

No projection layers or momentum teachers are introduced (P_add = 0), and the
target-encoding pass is omitted completely at inference.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Iterable

import torch
import torch.nn.functional as F
from torch import nn


def _masked_mean_pool(hidden_states: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Mean-pool hidden states over non-padding sequence positions."""
    if mask is None:
        return hidden_states.mean(dim=1)
    mask_float = mask.to(dtype=hidden_states.dtype).unsqueeze(-1)
    return (hidden_states * mask_float).sum(dim=1) / mask_float.sum(dim=1).clamp(min=1e-6)


class LatentSemanticRegularization(nn.Module):
    """Shared-encoder sentence-level cosine alignment for Seq2Seq NMT.

    Adds zero trainable parameters (P_add = 0) and is active only when
    ``labels`` are supplied during training.
    """

    accepts_loss_kwargs = False

    def __init__(
        self,
        base_model: nn.Module,
        align_weight: float | None = None,
        *,
        jepa_weight: float | None = None,
    ) -> None:
        super().__init__()
        if align_weight is None and jepa_weight is None:
            weight = 0.1
        elif align_weight is not None:
            weight = align_weight
        else:
            weight = float(jepa_weight)
        if weight < 0.0:
            raise ValueError(f"align_weight must be >= 0, got {weight}")
        self.base_model = base_model
        self.align_weight = float(weight)

    @property
    def jepa_weight(self) -> float:
        """Backward-compatible alias for ``align_weight``."""
        return self.align_weight

    @jepa_weight.setter
    def jepa_weight(self, value: float) -> None:
        self.align_weight = float(value)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base_model, name)

    @property
    def config(self) -> Any:
        return self.base_model.config

    def extra_parameter_count(self) -> int:
        return 0

    def num_parameters(self, only_trainable: bool = False, exclude_embeddings: bool = False, **kwargs: Any) -> int:
        if hasattr(self.base_model, "num_parameters"):
            return self.base_model.num_parameters(
                only_trainable=only_trainable,
                exclude_embeddings=exclude_embeddings,
                **kwargs,
            )
        parameters: Iterable[nn.Parameter] = self.parameters()
        if only_trainable:
            parameters = (parameter for parameter in parameters if parameter.requires_grad)
        return sum(parameter.numel() for parameter in parameters)

    def get_encoder(self) -> nn.Module:
        if hasattr(self.base_model, "get_encoder"):
            return self.base_model.get_encoder()
        if hasattr(self.base_model, "encoder"):
            return self.base_model.encoder
        raise AttributeError("Underlying model has no encoder attribute.")

    def get_decoder(self) -> nn.Module:
        if hasattr(self.base_model, "get_decoder"):
            return self.base_model.get_decoder()
        if hasattr(self.base_model, "decoder"):
            return self.base_model.decoder
        raise AttributeError("Underlying model has no decoder attribute.")

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        decoder_input_ids: torch.Tensor | None = None,
        decoder_attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        output_hidden_states: bool | None = None,
        **kwargs: Any,
    ) -> Any:
        kwargs.pop("num_items_in_batch", None)
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask,
            labels=labels,
            output_hidden_states=True if (labels is not None and self.align_weight > 0.0) else output_hidden_states,
            **kwargs,
        )

        if labels is not None and self.align_weight > 0.0:
            encoder_outputs = getattr(outputs, "encoder_last_hidden_state", None)
            if encoder_outputs is None and hasattr(outputs, "encoder_hidden_states") and outputs.encoder_hidden_states:
                encoder_outputs = outputs.encoder_hidden_states[-1]

            if encoder_outputs is not None:
                # Map label ignore index (-100) to pad_token_id and exclude padding from pooling.
                pad_token_id = getattr(self.config, "pad_token_id", 0)
                if pad_token_id is None:
                    pad_token_id = 0
                target_ids = labels.clone()
                target_ids[target_ids == -100] = pad_token_id
                target_mask = (target_ids != pad_token_id).long()

                encoder = self.get_encoder()
                fresh_cache_ctx = (
                    self.base_model._fresh_cache()
                    if hasattr(self.base_model, "_fresh_cache")
                    else nullcontext()
                )
                with fresh_cache_ctx:
                    with torch.no_grad():
                        target_out = encoder(input_ids=target_ids, attention_mask=target_mask)
                        target_hidden = (
                            target_out.last_hidden_state
                            if hasattr(target_out, "last_hidden_state")
                            else target_out[0]
                        ).detach()

                src_rep = F.normalize(_masked_mean_pool(encoder_outputs, attention_mask), p=2, dim=-1)
                tgt_rep = F.normalize(_masked_mean_pool(target_hidden, target_mask), p=2, dim=-1)
                align_loss = (1.0 - (src_rep * tgt_rep).sum(dim=-1)).mean()

                if hasattr(outputs, "loss") and outputs.loss is not None:
                    outputs.loss = outputs.loss + self.align_weight * align_loss.to(outputs.loss.dtype)

        return outputs

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        return self.base_model.generate(*args, **kwargs)

    def save_pretrained(self, *args: Any, **kwargs: Any) -> Any:
        return self.base_model.save_pretrained(*args, **kwargs)

    def prepare_decoder_input_ids_from_labels(self, labels: torch.Tensor) -> torch.Tensor:
        if hasattr(self.base_model, "prepare_decoder_input_ids_from_labels"):
            return self.base_model.prepare_decoder_input_ids_from_labels(labels=labels)
        decoder_start_token_id = getattr(self.config, "decoder_start_token_id", None)
        pad_token_id = getattr(self.config, "pad_token_id", None)
        shifted_input_ids = labels.new_zeros(labels.shape)
        shifted_input_ids[:, 1:] = labels[:, :-1].clone()
        if decoder_start_token_id is not None:
            shifted_input_ids[:, 0] = decoder_start_token_id
        if pad_token_id is not None:
            shifted_input_ids.masked_fill_(shifted_input_ids == -100, pad_token_id)
        return shifted_input_ids

    def gradient_checkpointing_enable(self, *args: Any, **kwargs: Any) -> Any:
        return self.base_model.gradient_checkpointing_enable(*args, **kwargs)

    def gradient_checkpointing_disable(self) -> Any:
        return self.base_model.gradient_checkpointing_disable()

    def get_input_embeddings(self) -> Any:
        return self.base_model.get_input_embeddings()

    def get_output_embeddings(self) -> Any:
        return self.base_model.get_output_embeddings()

    def enable_input_require_grads(self) -> Any:
        return self.base_model.enable_input_require_grads()

    def disable_input_require_grads(self) -> Any:
        return self.base_model.disable_input_require_grads()

    def state_dict(self, *args: Any, **kwargs: Any) -> Any:
        return self.base_model.state_dict(*args, **kwargs)

    def load_state_dict(self, state_dict: Any, strict: bool = True) -> Any:
        if state_dict and all(key.startswith("base_model.") for key in state_dict):
            state_dict = {key.removeprefix("base_model."): value for key, value in state_dict.items()}
        return self.base_model.load_state_dict(state_dict, strict=strict)


# Backward-compatible class alias used in earlier training scripts.
JEPAGuidedSeq2SeqLM = LatentSemanticRegularization
