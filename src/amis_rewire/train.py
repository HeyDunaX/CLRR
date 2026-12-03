"""Train and evaluate CLRR, LSR, standard fine-tuning, and Middle-Layer Alignment.

Supports mBART-50 (main backbone) and mT5-small (auxiliary backbone) on
Amis-to-Mandarin translation following Appendix A of the paper:
- AdamW (beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01)
- Effective batch size 128 (16 per device x 8 gradient accumulation steps)
- 20 epochs, linear warmup ratio 0.06, BF16 + TF32, seed 42
- Checkpoint selection by validation chrF++; beam search width 4, length penalty 1.0
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import logging
import os
import platform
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
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

from .evaluation import PrecisionSeq2SeqTrainer
from .metrics import (
    build_compute_metrics as original_reference_metrics,
    generation_metrics,
    metric_protocol,
    safe_decode_inputs,
)
from .modeling import VALID_METHODS, load_model


MODEL_DEFAULTS = {
    "mbart-large-50": "facebook/mbart-large-50-many-to-many-mmt",
    "mt5-small": "google/mt5-small",
}

DEFAULT_LR_BY_MODEL = {
    "mbart-large-50": 5e-5,
    "mt5-small": 3e-4,
}


class ConsoleMetricsCallback(TrainerCallback):
    """Stream concise epoch, training loss, and validation metric updates to stdout."""

    def on_epoch_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        epoch_idx = int(state.epoch or 0) + 1
        total_epochs = int(args.num_train_epochs)
        print(f"[epoch {epoch_idx}/{total_epochs}] starting training...", flush=True)

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, float] | None = None, **kwargs: Any) -> None:
        if not logs:
            return
        fields = []
        for name in ("loss", "eval_loss", "eval_bleu", "eval_chrf++", "eval_chrf++_zh", "test_loss"):
            if name in logs:
                fields.append(f"{name}={logs[name]:.4f}")
        if fields:
            epoch_str = f"epoch={state.epoch:.2f}" if state.epoch is not None else ""
            prefix = f"[step={state.global_step}" + (f" | {epoch_str}] " if epoch_str else "] ")
            print(prefix + " | ".join(fields), flush=True)

    def on_evaluate(self, args: Any, state: Any, control: Any, metrics: dict[str, float] | None = None, **kwargs: Any) -> None:
        if metrics:
            eval_fields = [
                f"{k}={v:.4f}"
                for k, v in metrics.items()
                if k in ("eval_loss", "eval_bleu", "eval_chrf++", "eval_chrf++_zh")
            ]
            if eval_fields:
                print(f"[eval @ step {state.global_step}] " + " | ".join(eval_fields), flush=True)


def safe_hf_upload(
    api: Any,
    path: Path,
    repo_id: str,
    path_in_repo: str,
    max_retries: int = 3,
    initial_delay: float = 5.0,
) -> bool:
    """Upload an artifact to Hugging Face Hub with backoff on transient errors."""
    for attempt in range(1, max_retries + 1):
        try:
            api.upload_file(
                path_or_fileobj=str(path),
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type="model",
            )
            return True
        except Exception as exc:
            print(
                f"[backup] upload attempt {attempt}/{max_retries} for {path_in_repo} failed ({type(exc).__name__}): {exc}",
                flush=True,
            )
            if attempt < max_retries:
                time.sleep(initial_delay * attempt)
    return False


def remote_path(prefix: str, run_name: str, filename: str) -> str:
    return "/".join(part for part in (prefix.strip("/"), run_name, filename) if part)


def archive_best_model(
    best_model_dir: Path,
    backup_dir: Path,
    run_name: str,
    hf_backup_repo: str | None,
    hf_backup_prefix: str = "",
) -> None:
    """Zip the selected best checkpoint and optionally upload to a user-provided HF repo."""
    backup_run_dir = backup_dir / run_name
    backup_run_dir.mkdir(parents=True, exist_ok=True)
    archive_path = backup_run_dir / f"{run_name}-best.zip"
    temporary_path = archive_path.with_suffix(".tmp.zip")
    with zipfile.ZipFile(temporary_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file_path in best_model_dir.rglob("*"):
            if file_path.is_file():
                archive.write(file_path, file_path.relative_to(best_model_dir))
    temporary_path.replace(archive_path)
    print(f"[backup] best model saved to {archive_path}", flush=True)

    if hf_backup_repo:
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError("HF_TOKEN is required when --hf-backup-repo is set.")
        target = remote_path(hf_backup_prefix, run_name, archive_path.name)
        api = HfApi(token=token)
        api.create_repo(hf_backup_repo, repo_type="model", private=True, exist_ok=True)
        if not safe_hf_upload(api, archive_path, hf_backup_repo, target, max_retries=5, initial_delay=5.0):
            raise RuntimeError(f"Best checkpoint upload failed; local archive retained: {archive_path}")
        print(f"[backup] best model uploaded to {hf_backup_repo}/{target}", flush=True)


def check_training_run(args: argparse.Namespace, output_dir: Path, data_dir: Path) -> str | None:
    """Prevent accidental overwrite or incompatible checkpoint resume."""
    import accelerate
    import transformers

    excluded = {
        "output_dir",
        "backup_dir",
        "hf_backup_repo",
        "hf_backup_prefix",
        "run_name",
        "data_dir",
        "resume_from_checkpoint",
        "auto_resume",
    }
    receipt = {
        "configuration": {k: v for k, v in vars(args).items() if k not in excluded},
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "accelerate": accelerate.__version__,
        },
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(__file__).parent.glob("*.py"))
        },
        "data_sha256": {
            split: hashlib.sha256((data_dir / f"{split}.csv").read_bytes()).hexdigest()
            for split in (("train", "validation") if args.validation_only else ("train", "validation", "test"))
        },
    }
    resume = args.resume_from_checkpoint
    if resume is None and args.auto_resume and output_dir.exists():
        resume = get_last_checkpoint(str(output_dir))
    if resume:
        checkpoint = Path(resume)
        saved = checkpoint / "training_receipt.json"
        if not saved.exists() or json.loads(saved.read_text(encoding="utf-8")) != receipt:
            raise ValueError("Resume rejected: missing or mismatched training receipt; use a new run directory")
        if not all(
            (checkpoint / name).exists()
            for name in ("optimizer.pt", "scheduler.pt", "trainer_state.json", "rng_state.pth", "config.json")
        ):
            raise ValueError("Resume rejected: checkpoint lacks optimizer/scheduler/trainer/RNG/config state")
        if not any((checkpoint / name).exists() for name in ("pytorch_model.bin", "model.safetensors")):
            raise ValueError("Resume rejected: checkpoint lacks model weights")
    elif output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Training output directory '{output_dir}' is nonempty; choose a new --run-name or pass --auto-resume"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "training_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return resume


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODEL_DEFAULTS), default="mbart-large-50")
    parser.add_argument("--model-name", default=None, help="Optional Hugging Face checkpoint override.")
    parser.add_argument("--method", choices=VALID_METHODS, default="clrr-enc-lsr")
    parser.add_argument("--data-dir", default="data_processed/amis_mandarin")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--backup-dir", default="backups")
    parser.add_argument("--hf-backup-repo", default=None, help="Optional HF model repo for uploading backups.")
    parser.add_argument("--hf-backup-prefix", default="", help="Optional subfolder inside --hf-backup-repo.")
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-train-epochs", type=float, default=20.0)
    parser.add_argument("--early-stopping-patience", type=int, default=4)
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Learning rate (defaults to 5e-5 for mBART-50 and 3e-4 for mT5-small).",
    )
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--label-smoothing-factor", type=float, default=0.0)
    parser.add_argument("--per-device-train-batch-size", type=int, default=16)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--max-source-length", type=int, default=256)
    parser.add_argument("--max-target-length", type=int, default=256)
    parser.add_argument("--num-beams", type=int, default=4, help="Beam width for test decoding (default: 4).")
    parser.add_argument("--length-penalty", type=float, default=1.0, help="Beam search length penalty (default: 1.0).")
    parser.add_argument("--eval-beams", type=int, default=1, help="Beam width during per-epoch validation.")
    parser.add_argument("--source-prefix", type=str, default="", help="Optional prefix prepended to source text.")
    parser.add_argument("--rewire-distance", type=int, default=2, help="CLRR skip distance d (default: 2).")
    parser.add_argument("--rewire-strength", type=float, default=0.1, help="CLRR rewiring strength alpha (default: 0.1).")
    parser.add_argument(
        "--rewire-stack",
        default="encoder",
        choices=["encoder", "decoder", "both"],
        help="Stack placement for CLRR (used with --method clrr-lsr/clrr).",
    )
    parser.add_argument(
        "--lsr-weight",
        "--jepa-weight",
        dest="lsr_weight",
        type=float,
        default=0.1,
        help="Alignment loss weight lambda_align for LSR / Middle-Layer Alignment (default: 0.1).",
    )
    parser.add_argument("--middle-layer-idx", type=int, default=None, help="Encoder layer index for middle-align.")
    parser.add_argument("--alignment-temperature", type=float, default=0.1)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--src-lang", default=None, help="mBART source language code (default: tl_XX for Amis).")
    parser.add_argument("--tgt-lang", default=None, help="mBART target language code (default: zh_CN for Mandarin).")
    parser.add_argument("--bleu-tokenizer", default="zh", help="SacreBLEU tokenizer ('zh' for Mandarin, '13a' for Latin).")
    parser.add_argument("--validation-only", action="store_true", help="Evaluate validation split only (for sweeps).")
    parser.add_argument("--auto-resume", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--generation-precision",
        choices=["fp32", "bf16"],
        default="fp32",
        help="Precision used during autoregressive generation.",
    )
    parser.add_argument("--dataloader-num-workers", type=int, default=4)
    parser.add_argument("--dataloader-pin-memory", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def load_split(data_dir: Path, split: str) -> Dataset:
    path = data_dir / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run scripts/unpack_parallel_data.py or amis-rewire-prepare first.")
    frame = pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False).fillna("")
    if list(frame.columns) != ["source", "target"]:
        raise ValueError(f"{path} must have exactly columns source,target")
    return Dataset.from_pandas(frame, preserve_index=False)


def configure_mbart(tokenizer: Any, model: Any, src_lang: str = "tl_XX", tgt_lang: str = "zh_CN") -> None:
    if not tokenizer.__class__.__name__.lower().startswith("mbart"):
        return
    if tgt_lang not in tokenizer.lang_code_to_id:
        raise ValueError(f"The selected mBART tokenizer does not expose {tgt_lang}.")
    if src_lang not in tokenizer.lang_code_to_id:
        src_lang = "en_XX"
    tokenizer.src_lang = src_lang
    tokenizer.tgt_lang = tgt_lang
    if hasattr(model, "config") and hasattr(model.config, "forced_bos_token_id"):
        model.config.forced_bos_token_id = None
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.forced_bos_token_id = tokenizer.lang_code_to_id[tgt_lang]


def tokenize_dataset(dataset: Dataset, tokenizer: Any, args: argparse.Namespace) -> Dataset:
    prefix = getattr(args, "source_prefix", "") or ""

    def tokenize(batch: dict[str, list[str]]) -> dict[str, Any]:
        sources = [prefix + text for text in batch["source"]] if prefix else batch["source"]
        model_inputs = tokenizer(sources, max_length=args.max_source_length, truncation=True)
        labels = tokenizer(text_target=batch["target"], max_length=args.max_target_length, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)


def build_compute_metrics(tokenizer: Any, bleu_tokenizer: str = "zh", references: list[str] | None = None):
    if references is None:
        raise ValueError("Original references for the evaluation split are required")
    return original_reference_metrics(tokenizer, references, tokenize=bleu_tokenizer)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO)
    set_seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    model_name = args.model_name or MODEL_DEFAULTS[args.model]
    learning_rate = args.learning_rate if args.learning_rate is not None else DEFAULT_LR_BY_MODEL[args.model]
    run_name = args.run_name or f"{args.model}-{args.method}-seed{args.seed}"
    output_dir = Path(args.output_dir) / run_name
    data_dir = Path(args.data_dir)
    resume_checkpoint = check_training_run(args, output_dir, data_dir)

    src_lang = args.src_lang or "tl_XX"
    tgt_lang = args.tgt_lang or "zh_CN"
    bleu_tokenizer = args.bleu_tokenizer or "zh"

    print(f"[init] loading tokenizer and model: {model_name} (method={args.method}, lr={learning_rate})", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, revision=args.model_revision)
    model = load_model(
        model_name,
        args.method,
        distance=args.rewire_distance,
        strength=args.rewire_strength,
        stack=args.rewire_stack,
        align_weight=args.lsr_weight,
        revision=args.model_revision,
        middle_layer_idx=args.middle_layer_idx,
        alignment_temperature=args.alignment_temperature,
    )
    configure_mbart(tokenizer, model, src_lang=src_lang, tgt_lang=tgt_lang)
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.length_penalty = args.length_penalty
    if args.gradient_checkpointing:
        model.config.use_cache = False

    print(f"[init] tokenizing dataset splits from {data_dir}...", flush=True)
    train_dataset = tokenize_dataset(load_split(data_dir, "train"), tokenizer, args)
    validation_dataset = tokenize_dataset(load_split(data_dir, "validation"), tokenizer, args)
    test_dataset = None if args.validation_only else tokenize_dataset(load_split(data_dir, "test"), tokenizer, args)
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, pad_to_multiple_of=8)

    training_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "run_name": run_name,
        "seed": args.seed,
        "data_seed": args.seed,
        "num_train_epochs": args.num_train_epochs,
        "learning_rate": learning_rate,
        "weight_decay": args.weight_decay,
        "label_smoothing_factor": args.label_smoothing_factor,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "save_strategy": "epoch",
        "logging_strategy": "steps",
        "logging_steps": args.logging_steps,
        "save_total_limit": args.save_total_limit,
        "predict_with_generate": True,
        "generation_num_beams": args.eval_beams,
        "generation_max_length": args.max_target_length,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_chrf++",
        "greater_is_better": True,
        "fp16": args.fp16 and torch.cuda.is_available(),
        "bf16": args.bf16 and torch.cuda.is_available(),
        "tf32": torch.cuda.is_available(),
        "gradient_checkpointing": args.gradient_checkpointing,
        "dataloader_num_workers": args.dataloader_num_workers,
        "dataloader_pin_memory": args.dataloader_pin_memory,
        "optim": "adamw_torch_fused" if torch.cuda.is_available() else "adamw_torch",
        "report_to": [],
        "remove_unused_columns": False,
    }
    sig = inspect.signature(Seq2SeqTrainingArguments.__init__)
    if "save_safetensors" in sig.parameters:
        training_kwargs["save_safetensors"] = False
    if "eval_strategy" in sig.parameters:
        training_kwargs["eval_strategy"] = "epoch"
    else:
        training_kwargs["evaluation_strategy"] = "epoch"
    if "warmup_ratio" in sig.parameters:
        training_kwargs["warmup_ratio"] = args.warmup_ratio
    else:
        steps_per_epoch = max(1, len(train_dataset) // (args.per_device_train_batch_size * args.gradient_accumulation_steps))
        training_kwargs["warmup_steps"] = max(1, int(steps_per_epoch * args.num_train_epochs * args.warmup_ratio))

    training_args = Seq2SeqTrainingArguments(**training_kwargs)
    training_args.save_safetensors = False

    val_refs = load_split(data_dir, "validation")["target"]
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": validation_dataset,
        "data_collator": collator,
        "compute_metrics": build_compute_metrics(tokenizer, bleu_tokenizer=bleu_tokenizer, references=val_refs),
        "callbacks": [
            ConsoleMetricsCallback(),
            EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience),
        ],
    }
    trainer_sig = inspect.signature(Seq2SeqTrainer.__init__)
    if "processing_class" in trainer_sig.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig.parameters:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = PrecisionSeq2SeqTrainer(
        **trainer_kwargs,
        generation_dtype=args.generation_precision,
        eval_rewire_strength=args.rewire_strength,
    )

    parameter_count = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    extra_count = model.extra_parameter_count() if hasattr(model, "extra_parameter_count") else 0
    print(
        f"[run] model={model_name} method={args.method} params={parameter_count:,} "
        f"trainable={trainable_count:,} added={extra_count:,}",
        flush=True,
    )
    print(
        f"[run] clrr(stack={args.rewire_stack}, d={args.rewire_distance}, alpha={args.rewire_strength}) "
        f"lsr(lambda={args.lsr_weight})",
        flush=True,
    )
    if resume_checkpoint:
        print(f"[resume] continuing from verified checkpoint {resume_checkpoint}", flush=True)

    start_time = time.time()
    trainer.train(resume_from_checkpoint=resume_checkpoint)
    training_time_seconds = time.time() - start_time

    if args.validation_only:
        validation_output = trainer.predict(validation_dataset, metric_key_prefix="eval")
        predictions = validation_output.predictions
        if isinstance(predictions, tuple):
            predictions = predictions[0]
        decoded = tokenizer.batch_decode(
            safe_decode_inputs(predictions, tokenizer.pad_token_id or 0),
            skip_special_tokens=True,
        )
        raw_val = pd.read_csv(data_dir / "validation.csv", encoding="utf-8", dtype=str, keep_default_na=False).fillna("")
        predictions_path = output_dir / "validation_predictions.csv"
        pd.DataFrame(
            {
                "index": range(len(decoded)),
                "source": raw_val["source"],
                "target": raw_val["target"],
                "prediction": [p.strip() for p in decoded],
            }
        ).to_csv(predictions_path, index=False, encoding="utf-8")

        best_model_dir = output_dir / "best_model"
        trainer.save_model(str(best_model_dir))
        tokenizer.save_pretrained(best_model_dir)
        model.config.save_pretrained(best_model_dir)
        model.generation_config.save_pretrained(best_model_dir)
        archive_best_model(best_model_dir, Path(args.backup_dir), run_name, args.hf_backup_repo, args.hf_backup_prefix)

        val_scores = generation_metrics(decoded, raw_val["target"].tolist(), tokenize=bleu_tokenizer)
        final_metrics: dict[str, Any] = {
            "model": model_name,
            "method": args.method,
            "stack": args.rewire_stack,
            "rewire_distance": args.rewire_distance,
            "rewire_strength": args.rewire_strength,
            "lsr_weight": args.lsr_weight,
            "seed": args.seed,
            "parameters": parameter_count,
            "trainable_parameters": trainable_count,
            "added_parameters": extra_count,
            "training_time_seconds": training_time_seconds,
            "best_model_checkpoint": trainer.state.best_model_checkpoint,
            "completed_epochs": trainer.state.epoch,
            "test_evaluated": False,
            "evaluation_protocol": metric_protocol(bleu_tokenizer),
            **{f"eval_{k}": v for k, v in val_scores.items()},
        }
        metrics_path = output_dir / "metrics.json"
        metrics_path.write_text(json.dumps(final_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(final_metrics, indent=2), flush=True)
        return

    validation_metrics = trainer.evaluate(validation_dataset, metric_key_prefix="eval")
    trainer.args.generation_num_beams = args.num_beams
    test_refs = load_split(data_dir, "test")["target"]
    trainer.compute_metrics = build_compute_metrics(tokenizer, bleu_tokenizer=bleu_tokenizer, references=test_refs)
    test_output = trainer.predict(test_dataset, metric_key_prefix="test")
    test_metrics = test_output.metrics
    test_predictions = test_output.predictions
    if isinstance(test_predictions, tuple):
        test_predictions = test_predictions[0]
    decoded_predictions = tokenizer.batch_decode(
        safe_decode_inputs(test_predictions, tokenizer.pad_token_id or 0),
        skip_special_tokens=True,
    )
    raw_test = pd.read_csv(data_dir / "test.csv", encoding="utf-8", dtype=str, keep_default_na=False).fillna("")
    if len(raw_test) != len(decoded_predictions):
        raise ValueError("Test prediction count does not match test.csv")
    predictions_path = output_dir / "test_predictions.csv"
    pd.DataFrame(
        {
            "index": range(len(raw_test)),
            "source": raw_test["source"],
            "target": raw_test["target"],
            "prediction": [p.strip() for p in decoded_predictions],
        }
    ).to_csv(predictions_path, index=False, encoding="utf-8")

    best_model_dir = output_dir / "best_model"
    trainer.save_model(str(best_model_dir))
    tokenizer.save_pretrained(best_model_dir)
    model.config.save_pretrained(best_model_dir)
    model.generation_config.save_pretrained(best_model_dir)
    archive_best_model(best_model_dir, Path(args.backup_dir), run_name, args.hf_backup_repo, args.hf_backup_prefix)

    official_scores = generation_metrics(decoded_predictions, raw_test["target"].tolist(), tokenize=bleu_tokenizer)
    final_metrics = {
        "model": model_name,
        "method": args.method,
        "stack": args.rewire_stack,
        "rewire_distance": args.rewire_distance,
        "rewire_strength": args.rewire_strength,
        "lsr_weight": args.lsr_weight,
        "seed": args.seed,
        "parameters": parameter_count,
        "trainable_parameters": trainable_count,
        "added_parameters": extra_count,
        "training_time_seconds": training_time_seconds,
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "completed_epochs": trainer.state.epoch,
        "test_reference": "original_csv",
        "evaluation_protocol": metric_protocol(bleu_tokenizer),
        **{k: float(v) for k, v in validation_metrics.items() if isinstance(v, (int, float))},
        **{k: float(v) for k, v in test_metrics.items() if isinstance(v, (int, float))},
        **{f"test_{k}": v for k, v in official_scores.items()},
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(final_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.hf_backup_repo:
        api = HfApi(token=os.environ["HF_TOKEN"])
        for artifact in (metrics_path, predictions_path):
            safe_hf_upload(api, artifact, args.hf_backup_repo, remote_path(args.hf_backup_prefix, run_name, artifact.name))
    print(json.dumps(final_metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
