"""Benchmark per-sentence GPU and CPU inference latency at batch size 1 (Table 3).

Measures average per-sentence decoding latency (beam width 4, length penalty 1.0)
for mBART-50 across Standard fine-tuning, BitFit, Narrow LoRA, Strong LoRA A/B,
Middle-Layer Alignment, and CLRR-Enc + LSR (LSR target pass omitted at inference).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

repo_root = Path(__file__).resolve().parents[2]
if str(repo_root / "src") not in sys.path:
    sys.path.insert(0, str(repo_root / "src"))


METHODS = (
    "baseline",
    "bitfit",
    "narrow_lora",
    "strong_lora_a",
    "strong_lora_b",
    "middle_align",
    "clrr_enc_lsr",
)


def build_method_model(model_name: str, method: str) -> Any:
    from transformers import MBartForConditionalGeneration

    from amis_rewire.modeling import CrossLayerResidualRewire
    from comparative_baselines.middle_align_acl2025.model import MiddleAlignMT5
    from peft_baselines.bitfit_adapter import apply_bitfit_to_model
    from peft_baselines.lora_adapter import apply_lora_to_model

    base = MBartForConditionalGeneration.from_pretrained(model_name)
    if method == "baseline":
        return base
    if method == "bitfit":
        model, _ = apply_bitfit_to_model(base)
        return model
    if method == "narrow_lora":
        model, _ = apply_lora_to_model(base, r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"])
        return model
    if method == "strong_lora_a":
        model, _ = apply_lora_to_model(
            base, r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]
        )
        return model
    if method == "strong_lora_b":
        model, _ = apply_lora_to_model(
            base,
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
            modules_to_save=["shared", "embed_tokens", "lm_head"],
        )
        return model
    if method == "middle_align":
        return MiddleAlignMT5(base, middle_layer_idx=6, align_weight=0.1, pad_token_id=base.config.pad_token_id or 0)
    if method == "clrr_enc_lsr":
        # At inference the LSR target branch is discarded; only CLRR hooks remain.
        return CrossLayerResidualRewire(base, distance=2, strength=0.1, stack="encoder")
    raise ValueError(f"Unsupported method: {method}")


def measure_latency_ms(
    model: Any,
    tokenizer: Any,
    sentences: list[str],
    *,
    device_str: str,
    num_beams: int = 4,
    max_new_tokens: int = 32,
    warmup: int = 3,
) -> float:
    import torch

    device = torch.device(device_str)
    model.to(device).eval()
    forced_bos = tokenizer.lang_code_to_id.get("zh_CN")

    def run_one(text: str) -> None:
        encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(device)
        with torch.inference_mode():
            model.generate(
                **encoded,
                num_beams=num_beams,
                length_penalty=1.0,
                max_new_tokens=max_new_tokens,
                forced_bos_token_id=forced_bos,
            )

    for text in sentences[:warmup]:
        run_one(text)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for text in sentences:
        run_one(text)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms / len(sentences)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default="facebook/mbart-large-50-many-to-many-mmt")
    parser.add_argument("--data-csv", default="data_processed/amis_mandarin/test.csv")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--save-json", default=None)
    return parser.parse_args()


def main() -> None:
    import pandas as pd
    import torch
    from transformers import AutoTokenizer

    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; pass --device cpu.")

    df_test = pd.read_csv(args.data_csv, encoding="utf-8", dtype=str, keep_default_na=False)
    sentences = [str(s).strip() for s in df_test["source"].iloc[: args.num_samples]]
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    tokenizer.src_lang = "tl_XX"
    tokenizer.tgt_lang = "zh_CN"

    results = []
    for method in args.methods:
        model = build_method_model(args.model_name, method)
        ms = measure_latency_ms(
            model,
            tokenizer,
            sentences,
            device_str=args.device,
            num_beams=args.num_beams,
            max_new_tokens=args.max_new_tokens,
        )
        print(f"{method:<18} | {args.device.upper()} latency: {ms:.2f} ms / sentence", flush=True)
        results.append({"method": method, "device": args.device, "ms_per_sentence": round(ms, 2)})
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved latency benchmark to {out_path}")


if __name__ == "__main__":
    main()
