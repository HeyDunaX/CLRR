"""Compute sentence-level effective rank of pooled encoder representations (Table 6 & Appendix E).

Implements Equation 12 (Roy & Vetterli, 2007) over the M x D matrix of
mean-pooled source and target encoder representations on the held-out test set,
reporting effective rank and leading singular-component variance share.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

repo_root = Path(__file__).resolve().parents[2]
if str(repo_root / "src") not in sys.path:
    sys.path.insert(0, str(repo_root / "src"))


def compute_effective_rank(singular_values: np.ndarray) -> float:
    """Compute effective rank exp(-sum_j q_j ln q_j) from singular values (Equation 12)."""
    values = np.asarray(singular_values, dtype=np.float64)
    total = float(np.sum(values))
    if total <= 0.0:
        return 0.0
    probs = values / total
    nonzero = probs[probs > 1e-12]
    entropy = -float(np.sum(nonzero * np.log(nonzero)))
    return float(np.exp(entropy))


def summarize_spectrum(representations: np.ndarray, *, center: bool = True) -> dict[str, Any]:
    """Run SVD on an (M, D) matrix of pooled sentence embeddings and compute diversity statistics."""
    matrix = np.asarray(representations, dtype=np.float64)
    n_samples, hidden_dim = matrix.shape
    work = matrix - np.mean(matrix, axis=0, keepdims=True) if center else matrix
    _, singular_values, _ = np.linalg.svd(work, full_matrices=False)

    eff_rank = compute_effective_rank(singular_values)
    total_var = float(np.sum(singular_values ** 2))
    top1_var_pct = float((singular_values[0] ** 2) / total_var * 100.0) if total_var > 0.0 else 0.0
    top10_var_pct = float(np.sum(singular_values[:10] ** 2) / total_var * 100.0) if total_var > 0.0 else 0.0

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    normed = matrix / np.maximum(norms, 1e-12)
    cos_matrix = normed @ normed.T
    triu = cos_matrix[np.triu_indices(n_samples, k=1)]

    return {
        "n_samples": int(n_samples),
        "hidden_dim": int(hidden_dim),
        "effective_rank": eff_rank,
        "top1_variance_percent": top1_var_pct,
        "top10_variance_percent": top10_var_pct,
        "mean_pairwise_cosine": float(np.mean(triu)) if len(triu) else 0.0,
    }


def extract_pooled_representations(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    *,
    batch_size: int = 16,
    max_length: int = 256,
) -> np.ndarray:
    """Extract masked mean-pooled final encoder hidden states for a list of sentences."""
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    encoder = model.get_encoder()
    pooled_chunks: list[np.ndarray] = []

    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            fresh_ctx = model._fresh_cache() if hasattr(model, "_fresh_cache") else nullcontext()
            with fresh_ctx:
                outputs = encoder(input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"])
            hidden = outputs.last_hidden_state.float()
            mask = encoded["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            pooled_chunks.append(pooled.cpu().numpy())

    return np.vstack(pooled_chunks)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Path to fine-tuned best_model directory.")
    parser.add_argument(
        "--backbone",
        choices=("mbart-50", "nllb-200", "mt5-small"),
        default="nllb-200",
        help="Backbone architecture of the checkpoint (default: nllb-200).",
    )
    parser.add_argument(
        "--method",
        choices=("baseline", "clrr-enc", "clrr-enc-lsr", "lsr"),
        default="clrr-enc-lsr",
        help="Whether to attach CLRR hooks during representation extraction.",
    )
    parser.add_argument("--data-csv", default="data_processed/amis_mandarin/test.csv")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--rewire-distance", type=int, default=2)
    parser.add_argument("--rewire-strength", type=float, default=0.1)
    parser.add_argument("--save-json", default=None, help="Optional JSON report path.")
    return parser.parse_args()


def main() -> None:
    import pandas as pd
    from transformers import AutoTokenizer

    from amis_rewire.modeling import load_model
    from amis_rewire.train import configure_mbart

    args = parse_args()
    ckpt = Path(args.checkpoint)
    df_test = pd.read_csv(args.data_csv, encoding="utf-8", dtype=str, keep_default_na=False)
    source_texts = [str(s).strip() for s in df_test["source"]]
    target_texts = [str(t).strip() for t in df_test["target"]]

    tokenizer = AutoTokenizer.from_pretrained(ckpt, use_fast=True)
    if args.backbone == "nllb-200":
        tokenizer.src_lang = "zho_Hant"
        tokenizer.tgt_lang = "zho_Hant"

    load_method = "clrr-enc" if args.method in ("clrr-enc", "clrr-enc-lsr") else "baseline"
    model = load_model(
        str(ckpt),
        load_method,
        distance=args.rewire_distance,
        strength=args.rewire_strength,
        stack="encoder",
    )
    if args.backbone == "mbart-50":
        configure_mbart(tokenizer, model.base_model if hasattr(model, "base_model") else model)

    src_reps = extract_pooled_representations(model, tokenizer, source_texts, batch_size=args.batch_size)
    tgt_reps = extract_pooled_representations(model, tokenizer, target_texts, batch_size=args.batch_size)
    src_stats = summarize_spectrum(src_reps, center=True)
    tgt_stats = summarize_spectrum(tgt_reps, center=True)

    report = {
        "checkpoint": str(ckpt),
        "backbone": args.backbone,
        "method": args.method,
        "source": src_stats,
        "target": tgt_stats,
    }
    print(f"Source Effective Rank: {src_stats['effective_rank']:.2f} (Top-1 variance: {src_stats['top1_variance_percent']:.2f}%)")
    print(f"Target Effective Rank: {tgt_stats['effective_rank']:.2f} (Top-1 variance: {tgt_stats['top1_variance_percent']:.2f}%)")

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved effective rank report to {out_path}")


if __name__ == "__main__":
    main()
