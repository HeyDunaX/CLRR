"""Tests for dataset splits, prefix subsets (Table 7), effective rank (Appendix E), and metrics."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analysis.eval_prefix_subsets import classify_prefix_subsets
from scripts.analysis.measure_effective_rank import compute_effective_rank, summarize_spectrum

try:
    import sacrebleu  # noqa: F401
    _HAS_SACREBLEU = True
except ImportError:
    _HAS_SACREBLEU = False


class TestDatasetAndAnalysis(unittest.TestCase):
    def test_amis_mandarin_splits_and_checksums(self) -> None:
        data_dir = ROOT / "data_processed" / "amis_mandarin"
        manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
        expected_counts = {"train.csv": 4600, "validation.csv": 576, "test.csv": 575}
        for filename, expected_rows in expected_counts.items():
            path = data_dir / filename
            self.assertTrue(path.is_file(), f"Missing {path}")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(digest, manifest["files_sha256"][filename], f"Checksum mismatch for {filename}")
            with path.open(encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(reader.fieldnames, ["source", "target"])
                rows = list(reader)
            self.assertEqual(len(rows), expected_rows)

    def test_prefix_subset_counts_match_table_7(self) -> None:
        """Verify exact word-boundary prefix counts from Table 7 & Figure 2 of the paper."""
        test_csv = ROOT / "data_processed" / "amis_mandarin" / "test.csv"
        with test_csv.open(encoding="utf-8", newline="") as handle:
            sources = [row["source"] for row in csv.DictReader(handle)]

        subsets = classify_prefix_subsets(sources)
        self.assertEqual(len(subsets["Full test"]), 575)
        self.assertEqual(len(subsets["mi- match"]), 195)
        self.assertEqual(len(subsets["ma- match"]), 246)
        self.assertEqual(len(subsets["pa- match"]), 127)
        self.assertEqual(len(subsets["No match group"]), 161)

        unique_matched = set(subsets["mi- match"]) | set(subsets["ma- match"]) | set(subsets["pa- match"])
        self.assertEqual(len(unique_matched), 414)
        self.assertEqual(len(unique_matched) + len(subsets["No match group"]), 575)

    def test_effective_rank_bounds_and_collapse_detection(self) -> None:
        # Uniform singular values of length k -> effective rank == k
        self.assertAlmostEqual(compute_effective_rank(np.ones(8)), 8.0, places=6)
        # Rank-1 collapsed matrix -> effective rank == 1.0, top1 variance == 100%
        rng = np.random.default_rng(42)
        base_vec = rng.normal(size=(1, 16))
        scales = rng.normal(size=(50, 1))
        collapsed = scales @ base_vec
        stats_collapsed = summarize_spectrum(collapsed, center=True)
        self.assertAlmostEqual(stats_collapsed["effective_rank"], 1.0, places=4)
        self.assertAlmostEqual(stats_collapsed["top1_variance_percent"], 100.0, places=4)

        # Isotropic Gaussian -> high effective rank
        diverse = rng.normal(size=(200, 32))
        stats_diverse = summarize_spectrum(diverse, center=True)
        self.assertGreater(stats_diverse["effective_rank"], 25.0)
        self.assertLess(stats_diverse["top1_variance_percent"], 15.0)


@unittest.skipUnless(_HAS_SACREBLEU, "Requires sacrebleu")
class TestTranslationMetrics(unittest.TestCase):
    def test_bleu_chrfpp_and_chrfpp_zh_metrics(self) -> None:
        from amis_rewire.metrics import generation_metrics, paired_bootstrap_test, score_prediction_csv

        refs = ["那個小孩在看書。", "小孩在窗邊睡著了。", "媽媽給小孩喝水。"]
        perfect = generation_metrics(refs, refs, tokenize="zh")
        self.assertAlmostEqual(perfect["bleu"], 100.0, places=3)
        self.assertAlmostEqual(perfect["chrf++"], 100.0, places=3)
        self.assertAlmostEqual(perfect["chrf++_zh"], 100.0, places=3)

        weak = ["那裡的小孩書。", "小孩子窗戶。", "媽媽水小孩。"]
        improved = ["那個小孩在看書。", "小孩在窗邊睡覺。", "媽媽讓小孩喝水。"]
        boot = paired_bootstrap_test(weak, improved, refs, metric_name="chrf++", n_iterations=200, seed=42)
        self.assertGreater(boot["delta"], 0.0)
        self.assertLessEqual(boot["ci_95_low"], boot["ci_95_high"])
        self.assertGreater(boot["p_value"], 0.0)
        self.assertLessEqual(boot["p_value"], 1.0)

        with tempfile.TemporaryDirectory() as folder:
            ref_path = Path(folder) / "ref.csv"
            pred_path = Path(folder) / "pred.csv"
            with ref_path.open("w", encoding="utf-8", newline="") as handle:
                w = csv.writer(handle)
                w.writerow(["source", "target"])
                w.writerow(["s1", "甲"])
                w.writerow(["s2", "乙"])
            with pred_path.open("w", encoding="utf-8", newline="") as handle:
                w = csv.writer(handle)
                w.writerow(["source", "prediction"])
                w.writerow(["s2", "乙"])
                w.writerow(["s1", "甲"])
            with self.assertRaisesRegex(ValueError, "source order mismatch"):
                score_prediction_csv(pred_path, ref_path)


if __name__ == "__main__":
    unittest.main()
