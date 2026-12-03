"""Score translation predictions on BLEU, chrF++, chrF++ (Zh) and run paired bootstrap tests.

Reproduces the automatic evaluation protocol (Section 4.3, Appendix B) and
10,000-iteration non-parametric paired bootstrap resampling (Appendix C.1).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[2]
if str(repo_root / "src") not in sys.path:
    sys.path.insert(0, str(repo_root / "src"))

from amis_rewire.metrics import (
    generation_metrics,
    load_prediction_csv,
    paired_bootstrap_test,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, help="Candidate test_predictions.csv.")
    parser.add_argument("--baseline", default=None, help="Optional baseline test_predictions.csv for paired bootstrap.")
    parser.add_argument("--reference", default="data_processed/amis_mandarin/test.csv", help="Reference split CSV.")
    parser.add_argument("--tokenize", default="zh", help="SacreBLEU BLEU tokenizer (default: zh).")
    parser.add_argument("--n-iterations", type=int, default=10000, help="Bootstrap iterations (default: 10000).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-json", default=None, help="Optional output JSON report path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ref_path = Path(args.reference) if args.reference else None
    _sources, references, cand_preds = load_prediction_csv(args.predictions, ref_path)
    cand_scores = generation_metrics(cand_preds, references, tokenize=args.tokenize)

    report: dict[str, object] = {
        "predictions": str(args.predictions),
        "reference": str(args.reference),
        "n_sentences": len(references),
        "scores": cand_scores,
    }
    print(f"Candidate ({args.predictions}):")
    for metric_key, value in cand_scores.items():
        print(f"  {metric_key:<10}: {value:.2f}")

    if args.baseline:
        _b_src, b_refs, base_preds = load_prediction_csv(args.baseline, ref_path)
        if b_refs != references:
            raise ValueError("Baseline and candidate references do not match.")
        base_scores = generation_metrics(base_preds, references, tokenize=args.tokenize)
        report["baseline"] = str(args.baseline)
        report["baseline_scores"] = base_scores
        metrics_to_test = ["bleu", "chrf++", "chrf++_zh"] if args.tokenize == "zh" else ["bleu", "chrf++"]
        bootstrap_results = {}
        print(f"\nPaired Bootstrap ({args.n_iterations} iterations, seed={args.seed}):")
        for metric_name in metrics_to_test:
            res = paired_bootstrap_test(
                base_preds,
                cand_preds,
                references,
                metric_name=metric_name,
                n_iterations=args.n_iterations,
                seed=args.seed,
                tokenize=args.tokenize,
            )
            bootstrap_results[metric_name] = res
            print(
                f"  {metric_name:<10}: base={res['baseline_score']:.2f}, cand={res['candidate_score']:.2f}, "
                f"delta={res['delta']:+.2f}, 95% CI=[{res['ci_95_low']:.2f}, {res['ci_95_high']:.2f}], "
                f"p={res['p_value']:.4f}"
            )
        report["paired_bootstrap"] = bootstrap_results

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved report to {out_path}")


if __name__ == "__main__":
    main()
