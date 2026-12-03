"""Measure layer-wise average pairwise token cosine similarity (Figure 3 & Appendix D.3).

Implements Equation 11 of the paper: for each encoder layer i and each source
sentence X with K_X >= 2 non-padding tokens, computes the mean cosine similarity
across all distinct token pairs and averages across the evaluation set.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[2]
if str(repo_root / "src") not in sys.path:
    sys.path.insert(0, str(repo_root / "src"))


def sentence_token_cosines(hidden, valid_mask) -> list[float | None]:
    """Compute Equation 11 mean pairwise cosine similarity per sentence in a batch."""
    import torch.nn.functional as F

    scores: list[float | None] = []
    for states, valid in zip(hidden, valid_mask):
        vectors = F.normalize(states[valid].float(), p=2, dim=-1)
        count = len(vectors)
        if count < 2:
            scores.append(None)
            continue
        total = vectors.sum(dim=0)
        diagonal = (vectors * vectors).sum()
        mean_cos = ((total * total).sum() - diagonal) / (count * (count - 1))
        scores.append(float(mean_cos.item()))
    return scores


def measure_checkpoint_cosines(
    checkpoint_dir: Path,
    method: str,
    sources: list[str],
    *,
    batch_size: int = 16,
    max_length: int = 256,
    distance: int = 2,
    strength: float = 0.1,
    stack: str = "encoder",
):
    """Run encoder forward passes with layer hooks and return per-layer mean cosine similarities."""
    import pandas as pd
    import torch
    from transformers import AutoTokenizer

    from amis_rewire.modeling import _find_stack_layers, load_model
    from amis_rewire.train import configure_mbart

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, use_fast=True)
    model = load_model(
        str(checkpoint_dir),
        method,
        distance=distance,
        strength=strength,
        stack=stack,
    )
    configure_mbart(tokenizer, model.base_model if hasattr(model, "base_model") else model)
    model.to(device).eval()

    layers = _find_stack_layers(model, "encoder")
    captured: dict[int, torch.Tensor] = {}
    handles = []
    for index, layer in enumerate(layers):
        def make_capture(layer_index: int):
            def _capture(_module, _inputs, output):
                captured[layer_index] = (output[0] if isinstance(output, (tuple, list)) else output).detach()
            return _capture
        handles.append(layer.register_forward_hook(make_capture(index)))

    records = []
    try:
        with torch.inference_mode():
            for start in range(0, len(sources), batch_size):
                batch_texts = sources[start : start + batch_size]
                encoded = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                valid = encoded["attention_mask"].bool()
                for special_id in tokenizer.all_special_ids:
                    valid &= encoded["input_ids"] != special_id
                inputs = {k: encoded[k].to(device) for k in ("input_ids", "attention_mask")}
                fresh_ctx = model._fresh_cache() if hasattr(model, "_fresh_cache") else nullcontext()
                captured.clear()
                with fresh_ctx:
                    model.get_encoder()(**inputs, return_dict=True)
                for layer_idx in range(len(layers)):
                    values = sentence_token_cosines(captured[layer_idx], valid.to(device))
                    for offset, value in enumerate(values):
                        if value is not None:
                            records.append({"index": start + offset, "layer": layer_idx + 1, "cosine": value})
    finally:
        for handle in handles:
            handle.remove()

    df = pd.DataFrame(records)
    return df.groupby("layer", as_index=False)["cosine"].mean()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-checkpoint", required=True, help="Path to standard fine-tuning best_model directory.")
    parser.add_argument("--clrr-checkpoint", required=True, help="Path to CLRR-Enc best_model directory.")
    parser.add_argument("--data-csv", default="data_processed/amis_mandarin/test.csv")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--rewire-distance", type=int, default=2)
    parser.add_argument("--rewire-strength", type=float, default=0.1)
    parser.add_argument("--save-csv", default="outputs/analysis/token_similarity.csv")
    parser.add_argument("--save-plot", default=None, help="Optional PNG plot path (Figure 3).")
    return parser.parse_args()


def main() -> None:
    import pandas as pd

    args = parse_args()
    df_test = pd.read_csv(args.data_csv, encoding="utf-8", dtype=str, keep_default_na=False)
    sources = [str(s).strip() for s in df_test["source"]]

    base_df = measure_checkpoint_cosines(
        Path(args.baseline_checkpoint),
        "baseline",
        sources,
        batch_size=args.batch_size,
    ).rename(columns={"cosine": "standard_fine_tuning"})

    clrr_df = measure_checkpoint_cosines(
        Path(args.clrr_checkpoint),
        "clrr-enc",
        sources,
        batch_size=args.batch_size,
        distance=args.rewire_distance,
        strength=args.rewire_strength,
    ).rename(columns={"cosine": "clrr_enc"})

    merged = base_df.merge(clrr_df, on="layer")
    merged["delta"] = merged["clrr_enc"] - merged["standard_fine_tuning"]
    print(merged.to_string(index=False))

    out_csv = Path(args.save_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"\nSaved layer-wise token similarity to {out_csv}")

    if args.save_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        ax.plot(merged["layer"], merged["standard_fine_tuning"], marker="o", label="Standard fine-tuning")
        ax.plot(merged["layer"], merged["clrr_enc"], marker="s", label="CLRR-Enc (Ours)")
        ax.set_xlabel("Encoder layer")
        ax.set_ylabel("Average pairwise cosine similarity")
        ax.set_ylim(0.3, 1.02)
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        plot_path = Path(args.save_plot)
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(plot_path, dpi=200)
        plt.close(fig)
        print(f"Saved plot to {plot_path}")


if __name__ == "__main__":
    main()
