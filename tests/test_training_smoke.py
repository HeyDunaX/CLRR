"""End-to-end offline CLI smoke test for amis_rewire.train without Hugging Face Hub access."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

try:
    import pandas as pd
    import sacrebleu  # noqa: F401
    import torch  # noqa: F401
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import T5Config, T5ForConditionalGeneration, T5TokenizerFast
    _HAS_ALL = True
except ImportError:
    _HAS_ALL = False


@unittest.skipUnless(_HAS_ALL, "Requires full training stack (torch, transformers, tokenizers, pandas, sacrebleu)")
class TestTrainingCLI(unittest.TestCase):
    def test_tiny_local_training_and_evaluation_cli(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pretrained = root / "pretrained"
            pretrained.mkdir()
            vocab = {"[PAD]": 0, "[UNK]": 1, "</s>": 2, "a": 3, "b": 4, "x": 5, "y": 6}
            backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
            backend.pre_tokenizer = pre_tokenizers.Whitespace()
            backend.save(str(pretrained / "tokenizer.json"))
            tokenizer = T5TokenizerFast(
                tokenizer_file=str(pretrained / "tokenizer.json"),
                extra_ids=0,
                pad_token="[PAD]",
                unk_token="[UNK]",
                eos_token="</s>",
            )
            tokenizer.save_pretrained(pretrained)
            T5ForConditionalGeneration(
                T5Config(
                    vocab_size=len(tokenizer),
                    d_model=16,
                    d_ff=32,
                    num_layers=2,
                    num_decoder_layers=2,
                    num_heads=2,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    decoder_start_token_id=tokenizer.pad_token_id,
                )
            ).save_pretrained(pretrained)

            data_dir = root / "data"
            data_dir.mkdir()
            examples = pd.DataFrame({"source": ["a b", "b a", "a a", "b b"], "target": ["x y", "y x", "x x", "y y"]})
            for split, rows in (("train", 4), ("validation", 2), ("test", 2)):
                examples.iloc[:rows].to_csv(data_dir / f"{split}.csv", index=False)

            for method in ("baseline", "clrr-enc-lsr"):
                run = f"tiny-mt5-{method}"
                command = [
                    sys.executable, "-m", "amis_rewire.train",
                    "--model", "mt5-small",
                    "--model-name", str(pretrained),
                    "--method", method,
                    "--rewire-distance", "1",
                    "--data-dir", str(data_dir),
                    "--output-dir", str(root / "outputs"),
                    "--backup-dir", str(root / "backups"),
                    "--run-name", run,
                    "--num-train-epochs", "1",
                    "--early-stopping-patience", "1",
                    "--per-device-train-batch-size", "2",
                    "--per-device-eval-batch-size", "2",
                    "--gradient-accumulation-steps", "1",
                    "--max-source-length", "8",
                    "--max-target-length", "8",
                    "--num-beams", "1",
                    "--eval-beams", "1",
                    "--dataloader-num-workers", "0",
                    "--no-bf16",
                    "--no-gradient-checkpointing",
                ]
                result = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, msg=f"{run} failed:\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}")
                output = root / "outputs" / run
                archive = root / "backups" / run / f"{run}-best.zip"
                self.assertTrue((output / "best_model" / "training_args.bin").exists())
                self.assertTrue((output / "metrics.json").exists())
                self.assertEqual(len(pd.read_csv(output / "test_predictions.csv")), 2)
                self.assertTrue(archive.exists())
                with zipfile.ZipFile(archive) as zipped:
                    self.assertIn("pytorch_model.bin", zipped.namelist())
                metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
                self.assertIn("test_bleu", metrics)
                self.assertIn("test_chrf++", metrics)
                self.assertIn("test_chrf++_zh", metrics)
                self.assertEqual(metrics["added_parameters"], 0)


if __name__ == "__main__":
    unittest.main()
