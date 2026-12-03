"""Evaluate Amis-to-Mandarin translations across surface-prefix subsets (Figure 2 & Appendix G).

Groups the 575 test sentences using the exact word-boundary patterns from Table 7:
- mi- (actor voice):       \\b(mi|Mi)[a-z']+\\b  (M = 195)
- ma- (patient / stative): \\b(ma|Ma)[a-z']+\\b  (M = 246)
- pa- (causative):         \\b(pa|Pa)[a-z']+\\b  (M = 127)
- No match group:          remaining 161 sentences (complement of 414 unique matched rows)
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[2]
if str(repo_root / "src") not in sys.path:
    sys.path.insert(0, str(repo_root / "src"))


PREFIX_PATTERNS: dict[str, re.Pattern[str]] = {
    "mi-": re.compile(r"\b(mi|Mi)[a-z']+\b"),
    "ma-": re.compile(r"\b(ma|Ma)[a-z']+\b"),
    "pa-": re.compile(r"\b(pa|Pa)[a-z']+\b"),
}


def classify_prefix_subsets(sources: list[str]) -> dict[str, list[int]]:
    """Return index lists for Full test, mi-, ma-, pa-, and No match groups."""
    subsets: dict[str, list[int]] = {"Full test": list(range(len(sources)))}
    matched_any: set[int] = set()
    for prefix, pattern in PREFIX_PATTERNS.items():
        indices = [idx for idx, text in enumerate(sources) if pattern.search(text)]
        subsets[f"{prefix} match"] = indices
        matched_any.update(indices)
    subsets["No match group"] = [idx for idx in range(len(sources)) if idx not in matched_any]
    return subsets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, help="Baseline test_predictions.csv.")
    parser.add_argument("--candidate", required=True, help="CLRR + LSR test_predictions.csv.")
    parser.add_argument("--reference", default="data_processed/amis_mandarin/test.csv", help="Reference test CSV.")
    parser.add_argument("--save-csv", default=None, help="Optional path to save subset breakdown CSV.")
    return parser.parse_args()


def main() -> None:
    import pandas as pd
    from amis_rewire.metrics import generation_metrics, load_prediction_csv

    args = parse_args()
    ref_path = Path(args.reference)
    sources, refs, base_preds = load_prediction_csv(args.baseline, ref_path)
    _cand_sources, cand_refs, cand_preds = load_prediction_csv(args.candidate, ref_path)
    if cand_refs != refs:
        raise ValueError("Baseline and candidate predictions do not align with the same references.")

    subsets = classify_prefix_subsets(sources)
    rows = []
    for subset_name, indices in subsets.items():
        sub_refs = [refs[i] for i in indices]
        sub_base = [base_preds[i] for i in indices]
        sub_cand = [cand_preds[i] for i in indices]
        base_scores = generation_metrics(sub_base, sub_refs, tokenize="zh")
        cand_scores = generation_metrics(sub_cand, sub_refs, tokenize="zh")
        rows.append(
            {
                "subset": subset_name,
                "M": len(indices),
                "baseline_bleu": round(base_scores["bleu"], 2),
                "candidate_bleu": round(cand_scores["bleu"], 2),
                "delta_bleu": round(cand_scores["bleu"] - base_scores["bleu"], 2),
                "baseline_chrf++": round(base_scores["chrf++"], 2),
                "candidate_chrf++": round(cand_scores["chrf++"], 2),
                "delta_chrf++": round(cand_scores["chrf++"] - base_scores["chrf++"], 2),
                "baseline_chrf++_zh": round(base_scores["chrf++_zh"], 2),
                "candidate_chrf++_zh": round(cand_scores["chrf++_zh"], 2),
                "delta_chrf++_zh": round(cand_scores["chrf++_zh"] - base_scores["chrf++_zh"], 2),
            }
        )

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    if args.save_csv:
        out_path = Path(args.save_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False, encoding="utf-8")
        print(f"\nSaved prefix-subset table to {out_path}")


if __name__ == "__main__":
    main()
