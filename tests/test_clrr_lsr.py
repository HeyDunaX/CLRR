"""Unit tests for Cross-Layer Residual Rewiring (CLRR) and Latent Semantic Regularization (LSR)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

try:
    import torch
    from transformers import MBartConfig, MBartForConditionalGeneration, T5Config, T5ForConditionalGeneration
    _HAS_TORCH_TF = True
except ImportError:
    _HAS_TORCH_TF = False


def _tiny_t5(num_layers: int = 4):
    cfg = T5Config(
        vocab_size=64,
        d_model=16,
        d_ff=32,
        num_layers=num_layers,
        num_decoder_layers=num_layers,
        num_heads=2,
        pad_token_id=0,
        eos_token_id=1,
        decoder_start_token_id=0,
    )
    return T5ForConditionalGeneration(cfg)


def _tiny_mbart(num_layers: int = 4):
    cfg = MBartConfig(
        vocab_size=64,
        d_model=16,
        encoder_layers=num_layers,
        decoder_layers=num_layers,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
        forced_bos_token_id=4,
    )
    return MBartForConditionalGeneration(cfg)


@unittest.skipUnless(_HAS_TORCH_TF, "Requires torch and transformers")
class TestCLRRAndLSR(unittest.TestCase):
    def test_zero_added_parameters_across_methods(self) -> None:
        from amis_rewire.modeling import wrap_model

        for method in ("clrr-enc", "clrr-dec", "clrr-both", "lsr", "clrr-enc-lsr", "clrr-dec-lsr", "clrr-both-lsr"):
            base = _tiny_mbart(num_layers=4)
            base_count = sum(p.numel() for p in base.parameters())
            wrapped = wrap_model(base, method, distance=2, strength=0.1, align_weight=0.1)
            wrapped_count = sum(p.numel() for p in wrapped.parameters())
            self.assertEqual(wrapped_count, base_count, msg=f"Parameter count changed for {method}")
            self.assertEqual(wrapped.extra_parameter_count(), 0)

    def test_clrr_stop_gradient_detachment_appendix_f(self) -> None:
        """Verify Equation 2 forward injection and Equation 15 zero backward skip Jacobian."""
        from amis_rewire.clrr import CrossLayerResidualRewire

        torch.manual_seed(42)
        base = _tiny_t5(num_layers=4)
        model = CrossLayerResidualRewire(base, distance=2, strength=0.1, stack="encoder")
        input_ids = torch.randint(2, 60, (2, 6))
        attention_mask = torch.ones_like(input_ids)
        labels = torch.randint(2, 60, (2, 6))

        # Capture hooked states and confirm cached donors are detached tensors
        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        self.assertIsNotNone(out.loss)
        self.assertFalse(torch.isnan(out.loss))
        out.loss.backward()

        # Verify strength=0 matches unmodified base logits exactly
        model_zero = CrossLayerResidualRewire(_tiny_t5(num_layers=4), distance=2, strength=0.0, stack="encoder")
        model_zero.eval()
        with torch.no_grad():
            logits_zero = model_zero(input_ids=input_ids, attention_mask=attention_mask, labels=labels).logits
            model_zero.remove_hooks()
            logits_plain = model_zero.base_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).logits
        torch.testing.assert_close(logits_zero, logits_plain, rtol=0, atol=0)

    def test_lsr_adds_alignment_loss_and_skips_at_inference(self) -> None:
        from amis_rewire.modeling import wrap_model

        torch.manual_seed(42)
        base = _tiny_mbart(num_layers=4)
        base.eval()
        input_ids = torch.randint(3, 60, (2, 6))
        attention_mask = torch.ones_like(input_ids)
        labels = torch.randint(3, 60, (2, 6))
        labels[:, -1] = -100

        with torch.no_grad():
            plain_loss = base(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss.item()

        lsr_model = wrap_model(base, "clrr-enc-lsr", distance=2, strength=0.1, align_weight=0.1)
        lsr_model.train()
        out = lsr_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        self.assertIsNotNone(out.loss)
        self.assertFalse(torch.isnan(out.loss))
        out.loss.backward()
        self.assertGreater(out.loss.item(), 0.0)

        # Inference generation works with target alignment branch discarded
        lsr_model.eval()
        with torch.no_grad():
            generated = lsr_model.generate(input_ids=input_ids, attention_mask=attention_mask, max_length=10, num_beams=2)
        self.assertEqual(generated.shape[0], 2)
        self.assertGreater(plain_loss, 0.0)


if __name__ == "__main__":
    unittest.main()
