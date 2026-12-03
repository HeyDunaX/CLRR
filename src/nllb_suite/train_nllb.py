"""Train and evaluate NLLB-200 (distilled 600M) across all Table 1 methods."""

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
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    PreTrainedModel,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

try:
    from peft import PeftModel
except ImportError:
    PeftModel = None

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

from .modeling_nllb import (
    DEFAULT_NLLB_MODEL,
    DEFAULT_TGT_LANG,
    SUPPORTED_NLLB_METHODS,
    get_nllb_tokenizer,
    load_nllb_model,
)


DEFAULT_LR_BY_METHOD = {
    "baseline": 5e-5,
    "bitfit": 1e-4,
    "lora": 2e-4,
    "strong_lora_a": 2e-4,
    "strong_lora_b": 1e-4,
    "middle_align": 5e-5,
    "clrr_enc": 5e-5,
    "clrr_dec": 5e-5,
}


class SafeSeq2SeqTrainer(PrecisionSeq2SeqTrainer):
    """Seq2SeqTrainer that cleanly serializes custom wrappers with tied embeddings."""

    def _save(self, output_dir: str | None = None, state_dict: dict | None = None) -> None:
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        unwrapped = self.accelerator.unwrap_model(self.model, keep_torch_compile=False)

        supported = (PreTrainedModel, PeftModel) if PeftModel is not None else (PreTrainedModel,)
        if isinstance(unwrapped, supported):
            super()._save(output_dir=output_dir, state_dict=state_dict)
            return

        if state_dict is None:
            state_dict = unwrapped.state_dict()
        torch.save(state_dict, os.path.join(output_dir, "pytorch_model.bin"))
        unwrapped.config.save_pretrained(output_dir)
        unwrapped.generation_config.save_pretrained(output_dir)
        if getattr(self, "processing_class", None) is not None:
            self.processing_class.save_pretrained(output_dir)
        elif getattr(self, "tokenizer", None) is not None:
            self.tokenizer.save_pretrained(output_dir)
        torch.save(self.args, os.path.join(output_dir, "training_args.bin"))


class ConsoleMetricsCallback(TrainerCallback):
    """Stream concise epoch, loss, and validation metric updates to stdout."""

    def on_epoch_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        epoch_idx = int(state.epoch or 0) + 1
        total_epochs = int(args.num_train_epochs)
        print(f"[epoch {epoch_idx}/{total_epochs}] starting training...", flush=True)

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, float] | None = None, **kwargs: Any) -> None:
        if not logs:
            return
        fields = [
            f"{name}={logs[name]:.4f}"
            for name in ("loss", "eval_loss", "eval_bleu", "eval_chrf++", "eval_chrf++_zh", "test_loss")
            if name in logs
        ]
        if fields:
            epoch_str = f"epoch={state.epoch:.2f}" if state.epoch is not None else ""
            prefix = f"[step={state.global_step}" + (f" | {epoch_str}] " if epoch_str else "] ")
            print(prefix + " | ".join(fields), flush=True)


def load_split(data_dir: Path, split: str) -> Dataset:
    path = data_dir / f"{split}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing split CSV at {path}")
    dataframe = pd.read_csv(path, dtype=str, keep_default_na=False)
    return Dataset.from_pandas(dataframe, preserve_index=False)


def tokenize_dataset(dataset: Dataset, tokenizer: Any, args: argparse.Namespace) -> Dataset:
    def tokenize(batch: dict[str, list[str]]) -> dict[str, Any]:
        model_inputs = tokenizer(batch["source"], max_length=args.max_source_length, truncation=True)
        labels = tokenizer(text_target=batch["target"], max_length=args.max_target_length, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=list(SUPPORTED_NLLB_METHODS))
    parser.add_argument("--model-name", default=DEFAULT_NLLB_MODEL)
    parser.add_argument("--data-dir", default="data_processed/amis_mandarin")
    parser.add_argument("--src-lang", default=DEFAULT_TGT_LANG)
    parser.add_argument("--tgt-lang", default=DEFAULT_TGT_LANG)
    parser.add_argument("--bleu-tokenizer", default="zh")
    parser.add_argument("--output-dir", default="outputs/nllb-200")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-train-epochs", type=float, default=20.0)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--per-device-train-batch-size", type=int, default=16)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--early-stopping-patience", type=int, default=4)
    parser.add_argument("--rewire-distance", type=int, default=2)
    parser.add_argument("--rewire-strength", type=float, default=0.1)
    parser.add_argument("--lsr-weight", "--jepa-weight", dest="lsr_weight", type=float, default=0.1)
    parser.add_argument("--middle-layer-idx", type=int, default=6)
    parser.add_argument("--generation-precision", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--eval-beams", type=int, default=4)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--length-penalty", type=float, default=1.0)
    parser.add_argument("--max-source-length", type=int, default=128)
    parser.add_argument("--max-target-length", type=int, default=128)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-total-limit", type=int, default=1)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--dataloader-num-workers", type=int, default=2)
    parser.add_argument("--hf-backup-repo", default=None, help="Optional HF model repo for uploading backups.")
    parser.add_argument("--hf-backup-prefix", default="nllb-200")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO)
    set_seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data_dir = Path(args.data_dir)
    lr = args.learning_rate if args.learning_rate is not None else DEFAULT_LR_BY_METHOD[args.method]
    run_name = args.run_name or args.method
    output_dir = Path(args.output_dir) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[init] NLLB-200: method={args.method}, lr={lr}, seed={args.seed}, "
        f"src={args.src_lang}, tgt={args.tgt_lang}, tok={args.bleu_tokenizer}",
        flush=True,
    )
    tokenizer = get_nllb_tokenizer(args.model_name, src_lang=args.src_lang, tgt_lang=args.tgt_lang)
    forced_bos_token_id = tokenizer.convert_tokens_to_ids(args.tgt_lang)

    model, method_metadata = load_nllb_model(
        args.method,
        model_name=args.model_name,
        distance=args.rewire_distance,
        strength=args.rewire_strength,
        align_weight=args.lsr_weight,
        middle_layer_idx=args.middle_layer_idx,
        middle_align_weight=args.lsr_weight,
    )
    if args.gradient_checkpointing:
        model.config.use_cache = False
    for target in (model, getattr(model, "base_model", None)):
        if target is not None and getattr(target, "generation_config", None) is not None:
            target.generation_config.forced_bos_token_id = forced_bos_token_id
            target.generation_config.length_penalty = args.length_penalty

    trainable_params = method_metadata.get(
        "trainable_params",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
    total_params = method_metadata.get(
        "all_params",
        sum(p.numel() for p in model.parameters()),
    )
    added_params = method_metadata.get("added_params", 0)
    print(
        f"[init] Trainable params: {trainable_params:,} / {total_params:,} "
        f"({100.0 * trainable_params / total_params:.4f}%), added={added_params:,}",
        flush=True,
    )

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
        "learning_rate": lr,
        "weight_decay": args.weight_decay,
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
        "remove_unused_columns": False,
        "save_safetensors": False,
        "report_to": "none",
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
        "generation_dtype": args.generation_precision,
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": validation_dataset,
        "data_collator": collator,
        "compute_metrics": original_reference_metrics(tokenizer, val_refs, tokenize=args.bleu_tokenizer),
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
    trainer = SafeSeq2SeqTrainer(**trainer_kwargs)

    last_checkpoint = get_last_checkpoint(str(output_dir))
    start_time = time.time()
    trainer.train(resume_from_checkpoint=last_checkpoint)
    training_time_seconds = time.time() - start_time

    val_metrics = trainer.evaluate(eval_dataset=validation_dataset, metric_key_prefix="eval")
    test_refs = load_split(data_dir, "test")["target"]
    trainer.compute_metrics = original_reference_metrics(tokenizer, test_refs, tokenize=args.bleu_tokenizer)
    trainer.args.generation_num_beams = args.num_beams
    test_predictions = trainer.predict(test_dataset=test_dataset, metric_key_prefix="test")

    raw_preds = test_predictions.predictions
    if isinstance(raw_preds, tuple):
        raw_preds = raw_preds[0]
    decoded_preds = tokenizer.batch_decode(
        safe_decode_inputs(raw_preds, tokenizer.pad_token_id or 0),
        skip_special_tokens=True,
    )
    clean_preds = [p.strip() for p in decoded_preds]

    test_raw_df = pd.read_csv(data_dir / "test.csv", dtype=str, keep_default_na=False)
    test_targets = [str(t).strip() for t in test_raw_df["target"].tolist()]
    preds_path = output_dir / "test_predictions.csv"
    pd.DataFrame(
        {
            "index": range(len(test_raw_df)),
            "source": test_raw_df["source"].tolist(),
            "target": test_targets,
            "prediction": clean_preds,
        }
    ).to_csv(preds_path, index=False, encoding="utf-8")

    scores = generation_metrics(clean_preds, test_targets, tokenize=args.bleu_tokenizer)
    report: dict[str, Any] = {
        "model": args.model_name,
        "method": args.method,
        "seed": args.seed,
        "configuration": vars(args),
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "completed_epochs": trainer.state.epoch,
        "test_reference": "original_csv",
        "trainable_parameters": trainable_params,
        "total_parameters": total_params,
        "added_parameters": added_params,
        "trainable_percent": (100.0 * trainable_params / total_params) if total_params > 0 else 0.0,
        "training_time_seconds": training_time_seconds,
        "eval_bleu": val_metrics.get("eval_bleu", 0.0),
        "eval_chrf++": val_metrics.get("eval_chrf++", 0.0),
        "evaluation_protocol": metric_protocol(args.bleu_tokenizer),
        **{f"test_{k}": v for k, v in scores.items()},
        "metadata": method_metadata,
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"=== RESULT for NLLB-200 / {args.method} ===", flush=True)
    print(f"Test BLEU:        {scores['bleu']:.4f}", flush=True)
    print(f"Test chrF++:      {scores['chrf++']:.4f}", flush=True)
    if "chrf++_zh" in scores:
        print(f"Test chrF++ (Zh): {scores['chrf++_zh']:.4f}", flush=True)

    best_dir = Path(trainer.state.best_model_checkpoint) if trainer.state.best_model_checkpoint else output_dir
    model.config.save_pretrained(best_dir)
    model.generation_config.save_pretrained(best_dir)
    archive_path = output_dir / f"nllb-200-{args.method}-best.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zipf:
        for file in best_dir.rglob("*"):
            if file.is_file() and not file.name.endswith(".zip"):
                zipf.write(file, file.relative_to(best_dir))
        for artifact in (preds_path, metrics_path):
            if artifact.is_file():
                zipf.write(artifact, artifact.name)

    if args.hf_backup_repo and os.environ.get("HF_TOKEN"):
        api = HfApi(token=os.environ["HF_TOKEN"])
        api.create_repo(args.hf_backup_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(archive_path),
            path_in_repo=f"{args.hf_backup_prefix}/{archive_path.name}",
            repo_id=args.hf_backup_repo,
            repo_type="model",
        )


if __name__ == "__main__":
    main()
