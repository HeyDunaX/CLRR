"""Train PEFT baselines (BitFit, Narrow LoRA, Strong LoRA A & B) on mBART-50.

Implements the exact PEFT configurations evaluated in Table 1 and Appendix A:
- ``bitfit``: Bias vectors only (335,872 trainable params, 0 added)
- ``narrow_lora``: LoRA on ``q_proj, v_proj`` (r=8, alpha=16, dropout=0.05)
- ``strong_lora_a``: LoRA on all six linear projections (r=16, alpha=32, lr=2e-4)
- ``strong_lora_b``: Strong LoRA A + unfrozen embeddings & LM head (lr=1e-4)
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import time
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from datasets import Dataset
from huggingface_hub import HfApi
from transformers import (
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    MBartForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
    set_seed,
)

try:
    from amis_rewire.evaluation import PrecisionSeq2SeqTrainer
    from amis_rewire.metrics import (
        build_compute_metrics as original_reference_metrics,
        generation_metrics,
        metric_protocol,
        safe_decode_inputs,
    )
except ImportError:
    from src.amis_rewire.evaluation import PrecisionSeq2SeqTrainer
    from src.amis_rewire.metrics import (
        build_compute_metrics as original_reference_metrics,
        generation_metrics,
        metric_protocol,
        safe_decode_inputs,
    )

from .bitfit_adapter import apply_bitfit_to_model
from .lora_adapter import apply_lora_to_model


PEFT_PRESETS: dict[str, dict[str, Any]] = {
    "bitfit": {
        "method": "bitfit",
        "learning_rate": 1e-4,
    },
    "narrow_lora": {
        "method": "lora",
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "target_modules": "q_proj,v_proj",
        "unfreeze_embeddings": False,
        "learning_rate": 2e-4,
    },
    "strong_lora_a": {
        "method": "lora",
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "target_modules": "q_proj,k_proj,v_proj,out_proj,fc1,fc2",
        "unfreeze_embeddings": False,
        "learning_rate": 2e-4,
    },
    "strong_lora_b": {
        "method": "lora",
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "target_modules": "q_proj,k_proj,v_proj,out_proj,fc1,fc2",
        "unfreeze_embeddings": True,
        "learning_rate": 1e-4,
    },
}


class ConsoleMetricsCallback(TrainerCallback):
    def __init__(self, method_name: str) -> None:
        self.method_name = method_name

    def on_epoch_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        epoch_idx = int(state.epoch or 0) + 1
        total_epochs = int(args.num_train_epochs)
        print(f"[{self.method_name}] [Epoch {epoch_idx}/{total_epochs}] starting training...", flush=True)

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, float] | None = None, **kwargs: Any) -> None:
        if not logs:
            return
        fields = [
            f"{name}={logs[name]:.4f}"
            for name in ("loss", "eval_loss", "eval_bleu", "eval_chrf++", "eval_chrf++_zh")
            if name in logs
        ]
        if fields:
            epoch_str = f"epoch={state.epoch:.2f}" if state.epoch is not None else ""
            prefix = f"[{self.method_name}] [step={state.global_step}" + (f" | {epoch_str}] " if epoch_str else "] ")
            print(prefix + " | ".join(fields), flush=True)


def configure_mbart(tokenizer: Any, model: Any, src_lang: str = "tl_XX", tgt_lang: str = "zh_CN") -> None:
    if tgt_lang not in tokenizer.lang_code_to_id:
        raise ValueError(f"The selected mBART tokenizer does not expose {tgt_lang}.")
    if src_lang not in tokenizer.lang_code_to_id:
        src_lang = "en_XX"
    tokenizer.src_lang = src_lang
    tokenizer.tgt_lang = tgt_lang
    zh_id = tokenizer.lang_code_to_id[tgt_lang]
    for target in (model, getattr(model, "base_model", None)):
        if target is None:
            continue
        if hasattr(target, "config") and target.config is not None:
            target.config.forced_bos_token_id = zh_id
        if hasattr(target, "generation_config") and target.generation_config is not None:
            target.generation_config.forced_bos_token_id = zh_id


def load_split(data_dir: Path, split: str) -> Dataset:
    path = data_dir / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run scripts/unpack_parallel_data.py first.")
    frame = pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False).fillna("")
    return Dataset.from_pandas(frame, preserve_index=False)


def tokenize_dataset(dataset: Dataset, tokenizer: Any, args: argparse.Namespace) -> Dataset:
    def tokenize(batch: dict[str, list[str]]) -> dict[str, Any]:
        model_inputs = tokenizer(batch["source"], max_length=args.max_source_length, truncation=True)
        labels = tokenizer(text_target=batch["target"], max_length=args.max_target_length, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preset",
        choices=sorted(PEFT_PRESETS),
        default=None,
        help="Paper baseline preset (overrides method/LoRA/LR defaults).",
    )
    parser.add_argument("--method", choices=("lora", "bitfit"), default=None)
    parser.add_argument("--model-name", default="facebook/mbart-large-50-many-to-many-mmt")
    parser.add_argument("--data-dir", default="data_processed/amis_mandarin")
    parser.add_argument("--output-dir", default="outputs/peft")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-train-epochs", type=float, default=20.0)
    parser.add_argument("--early-stopping-patience", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--per-device-train-batch-size", type=int, default=16)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--max-source-length", type=int, default=256)
    parser.add_argument("--max-target-length", type=int, default=256)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--length-penalty", type=float, default=1.0)
    parser.add_argument("--eval-beams", type=int, default=1)
    parser.add_argument("--generation-precision", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--auto-resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--hf-backup-repo", default=None, help="Optional HF model repo for uploading backups.")
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", type=str, default="q_proj,v_proj")
    parser.add_argument("--unfreeze-embeddings", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()

    if args.preset is not None:
        preset_cfg = PEFT_PRESETS[args.preset]
        args.method = preset_cfg["method"]
        if args.learning_rate is None:
            args.learning_rate = preset_cfg["learning_rate"]
        if args.method == "lora":
            args.lora_r = preset_cfg["lora_r"]
            args.lora_alpha = preset_cfg["lora_alpha"]
            args.lora_dropout = preset_cfg["lora_dropout"]
            args.target_modules = preset_cfg["target_modules"]
            args.unfreeze_embeddings = preset_cfg["unfreeze_embeddings"]
    if args.method is None:
        parser.error("Provide either --preset or --method")
    return args


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO)
    set_seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    short_name = args.model_name.split("/")[-1].replace("-many-to-many-mmt", "")
    tag = args.preset or args.method
    run_name = args.run_name or f"{short_name}-{tag}"
    output_dir = Path(args.output_dir) / run_name
    data_dir = Path(args.data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    learning_rate = args.learning_rate if args.learning_rate is not None else (2e-4 if args.method == "lora" else 1e-4)
    print(
        f"[PEFT] method={tag} lr={learning_rate} seed={args.seed} "
        f"eff_batch={args.per_device_train_batch_size * args.gradient_accumulation_steps}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    raw_model = MBartForConditionalGeneration.from_pretrained(args.model_name)

    if args.method == "lora":
        target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]
        modules_to_save = ["shared", "embed_tokens", "lm_head"] if args.unfreeze_embeddings else None
        model, peft_stats = apply_lora_to_model(
            raw_model,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=target_modules,
            modules_to_save=modules_to_save,
        )
    else:
        model, peft_stats = apply_bitfit_to_model(raw_model, bias_components=["bias"])
        peft_stats["added_params"] = 0

    configure_mbart(tokenizer, model)
    for target in (model, getattr(model, "base_model", None)):
        if target is not None and getattr(target, "generation_config", None) is not None:
            target.generation_config.length_penalty = args.length_penalty

    train_dataset = tokenize_dataset(load_split(data_dir, "train"), tokenizer, args)
    validation_dataset = tokenize_dataset(load_split(data_dir, "validation"), tokenizer, args)
    test_dataset = tokenize_dataset(load_split(data_dir, "test"), tokenizer, args)
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, pad_to_multiple_of=8)

    training_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "run_name": run_name,
        "seed": args.seed,
        "data_seed": args.seed,
        "num_train_epochs": args.num_train_epochs,
        "learning_rate": learning_rate,
        "weight_decay": args.weight_decay,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "save_strategy": "epoch",
        "logging_strategy": "steps",
        "logging_steps": 10,
        "save_total_limit": args.save_total_limit,
        "predict_with_generate": True,
        "generation_num_beams": args.eval_beams,
        "generation_max_length": args.max_target_length,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_chrf++",
        "greater_is_better": True,
        "fp16": False,
        "bf16": args.bf16 and torch.cuda.is_available(),
        "tf32": torch.cuda.is_available(),
        "optim": "adamw_torch_fused" if torch.cuda.is_available() else "adamw_torch",
        "report_to": [],
        "remove_unused_columns": False,
        "save_safetensors": False,
    }
    valid_params = set(inspect.signature(Seq2SeqTrainingArguments.__init__).parameters.keys())
    if "eval_strategy" in valid_params:
        training_kwargs["eval_strategy"] = "epoch"
    elif "evaluation_strategy" in valid_params:
        training_kwargs["evaluation_strategy"] = "epoch"
    if "warmup_ratio" in valid_params:
        training_kwargs["warmup_ratio"] = args.warmup_ratio
    elif "warmup_steps" in valid_params:
        eff_bs = args.per_device_train_batch_size * args.gradient_accumulation_steps
        steps_per_epoch = max(1, len(train_dataset) // eff_bs)
        training_kwargs["warmup_steps"] = max(1, int(steps_per_epoch * args.num_train_epochs * args.warmup_ratio))

    training_args = Seq2SeqTrainingArguments(**{k: v for k, v in training_kwargs.items() if k in valid_params})
    val_refs = load_split(data_dir, "validation")["target"]
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": validation_dataset,
        "data_collator": collator,
        "compute_metrics": original_reference_metrics(tokenizer, val_refs, tokenize="zh"),
        "callbacks": [
            ConsoleMetricsCallback(tag.upper()),
            EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience),
        ],
    }
    trainer_sig = inspect.signature(Seq2SeqTrainer.__init__)
    if "processing_class" in trainer_sig.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig.parameters:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = PrecisionSeq2SeqTrainer(**trainer_kwargs, generation_dtype=args.generation_precision)

    resume_checkpoint = True if (args.auto_resume and any(output_dir.glob("checkpoint-*"))) else None
    start_time = time.time()
    trainer.train(resume_from_checkpoint=resume_checkpoint)
    training_time = time.time() - start_time

    val_metrics = trainer.evaluate(validation_dataset, metric_key_prefix="eval")
    trainer.args.generation_num_beams = args.num_beams
    test_refs = load_split(data_dir, "test")["target"]
    trainer.compute_metrics = original_reference_metrics(tokenizer, test_refs, tokenize="zh")
    test_output = trainer.predict(test_dataset, metric_key_prefix="test")

    test_predictions = test_output.predictions
    if isinstance(test_predictions, tuple):
        test_predictions = test_predictions[0]
    decoded_predictions = tokenizer.batch_decode(
        safe_decode_inputs(test_predictions, tokenizer.pad_token_id or 0),
        skip_special_tokens=True,
    )
    clean_preds = [p.strip() for p in decoded_predictions]

    raw_test = pd.read_csv(data_dir / "test.csv", encoding="utf-8", dtype=str, keep_default_na=False).fillna("")
    pred_path = output_dir / "test_predictions.csv"
    pd.DataFrame(
        {
            "index": range(len(raw_test)),
            "source": raw_test["source"],
            "target": raw_test["target"],
            "prediction": clean_preds,
        }
    ).to_csv(pred_path, index=False, encoding="utf-8")

    scores = generation_metrics(clean_preds, raw_test["target"].tolist(), tokenize="zh")
    all_metrics = {
        "configuration": vars(args),
        "peft_configuration": peft_stats,
        "model": args.model_name,
        "run_name": run_name,
        "method": tag,
        "trainable_parameters": peft_stats.get("trainable_params"),
        "added_parameters": peft_stats.get("added_params", 0),
        "total_parameters": peft_stats.get("all_params"),
        "trainable_percent": peft_stats.get("trainable_percent"),
        "training_time_seconds": training_time,
        "eval_bleu": val_metrics.get("eval_bleu"),
        "eval_chrf++": val_metrics.get("eval_chrf++"),
        "evaluation_protocol": metric_protocol("zh"),
        **{f"test_{k}": v for k, v in scores.items()},
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(all_metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[{tag.upper()}] Test BLEU={scores['bleu']:.4f} | chrF++={scores['chrf++']:.4f} | "
        f"chrF++ (Zh)={scores['chrf++_zh']:.4f}",
        flush=True,
    )

    best_model_dir = output_dir / "best_model"
    trainer.save_model(str(best_model_dir))
    tokenizer.save_pretrained(str(best_model_dir))

    if args.hf_backup_repo and os.environ.get("HF_TOKEN"):
        zip_path = output_dir / "best_model.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for file_p in best_model_dir.rglob("*"):
                if file_p.is_file():
                    archive.write(file_p, file_p.relative_to(best_model_dir))
        api = HfApi(token=os.environ["HF_TOKEN"])
        api.create_repo(args.hf_backup_repo, repo_type="model", private=True, exist_ok=True)
        for artifact in (metrics_path, pred_path, zip_path):
            api.upload_file(
                path_or_fileobj=str(artifact),
                path_in_repo=f"peft_baselines/{run_name}/{artifact.name}",
                repo_id=args.hf_backup_repo,
                repo_type="model",
            )


if __name__ == "__main__":
    main()
