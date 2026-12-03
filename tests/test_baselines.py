"""Unit tests for Middle-Layer Alignment, BitFit, Narrow LoRA, and Strong LoRA A/B."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

try:
    import peft  # noqa: F401
    import torch
    from transformers import M2M100Config, M2M100ForConditionalGeneration, MBartConfig, MBartForConditionalGeneration
    _HAS_DEPS = True
except ImportError:
    _HAS_DEPS = False


def _tiny_mbart():
    return MBartForConditionalGeneration(
        MBartConfig(
            vocab_size=64,
            d_model=16,
            encoder_layers=2,
            decoder_layers=2,
            encoder_attention_heads=2,
            decoder_attention_heads=2,
            encoder_ffn_dim=32,
            decoder_ffn_dim=32,
            forced_bos_token_id=4,
        )
    )


def _tiny_nllb():
    return M2M100ForConditionalGeneration(
        M2M100Config(
            vocab_size=64,
            d_model=16,
            encoder_layers=2,
            decoder_layers=2,
            encoder_attention_heads=2,
            decoder_attention_heads=2,
            encoder_ffn_dim=32,
            decoder_ffn_dim=32,
            forced_bos_token_id=4,
            pad_token_id=1,
            bos_token_id=0,
            eos_token_id=2,
        )
    )


@unittest.skipUnless(_HAS_DEPS, "Requires torch, transformers, and peft")
class TestBaselines(unittest.TestCase):
    def test_bitfit_updates_only_bias_tensors(self) -> None:
        from peft_baselines.bitfit_adapter import apply_bitfit_to_model

        model, stats = apply_bitfit_to_model(_tiny_mbart())
        self.assertGreater(stats["trainable_params"], 0)
        self.assertLess(stats["trainable_params"], stats["all_params"])

        ids = torch.randint(5, 60, (2, 8))
        mask = torch.ones_like(ids)
        loss = model(input_ids=ids, attention_mask=mask, labels=ids).loss
        loss.backward()
        for name, param in model.named_parameters():
            if "bias" not in name:
                self.assertIsNone(param.grad, f"Non-bias parameter received gradient: {name}")

    def test_narrow_and_strong_lora_configurations(self) -> None:
        from peft_baselines.lora_adapter import apply_lora_to_model

        ids = torch.randint(5, 60, (2, 8))
        mask = torch.ones_like(ids)

        # Narrow LoRA (r=8, q/v)
        narrow, narrow_stats = apply_lora_to_model(_tiny_mbart(), r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"])
        self.assertGreater(narrow_stats["added_params"], 0)
        narrow(input_ids=ids, attention_mask=mask, labels=ids).loss.backward()

        # Strong LoRA A (all-linear, frozen embeddings)
        strong_a, stats_a = apply_lora_to_model(
            _tiny_mbart(),
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
            modules_to_save=None,
        )
        self.assertGreater(stats_a["added_params"], narrow_stats["added_params"])
        self.assertFalse(strong_a.get_base_model().model.encoder.embed_tokens.weight.requires_grad)

        # Strong LoRA B (all-linear + shared unfrozen embeddings & LM head)
        strong_b, stats_b = apply_lora_to_model(
            _tiny_mbart(),
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
            modules_to_save=["shared", "embed_tokens", "lm_head"],
        )
        self.assertEqual(stats_b["added_params"], stats_a["added_params"])
        self.assertGreater(stats_b["trainable_params"], stats_a["trainable_params"])
        core = strong_b.get_base_model()
        self.assertIs(core.model.shared.weight, core.model.encoder.embed_tokens.weight)
        self.assertIs(core.model.shared.weight, core.model.decoder.embed_tokens.weight)
        self.assertIs(core.model.shared.weight, core.lm_head.weight)
        strong_b(input_ids=ids, attention_mask=mask, labels=ids).loss.backward()
        self.assertIsNotNone(core.model.shared.weight.grad)

    def test_middle_layer_alignment_and_nllb_clrr(self) -> None:
        from amis_rewire.modeling import CrossLayerResidualRewire, LatentSemanticRegularization
        from comparative_baselines.middle_align_acl2025.model import MiddleAlignMT5

        ids = torch.randint(5, 60, (2, 8))
        mask = torch.ones_like(ids)

        ma_model = MiddleAlignMT5(_tiny_mbart(), middle_layer_idx=1, align_weight=0.1, pad_token_id=1)
        ma_loss = ma_model(input_ids=ids, attention_mask=mask, labels=ids).loss
        self.assertFalse(torch.isnan(ma_loss))
        ma_loss.backward()

        nllb_clrr = LatentSemanticRegularization(
            CrossLayerResidualRewire(_tiny_nllb(), distance=1, strength=0.1, stack="encoder"),
            align_weight=0.1,
        )
        nllb_loss = nllb_clrr(input_ids=ids, attention_mask=mask, labels=ids).loss
        self.assertFalse(torch.isnan(nllb_loss))
        nllb_loss.backward()


if __name__ == "__main__":
    unittest.main()
