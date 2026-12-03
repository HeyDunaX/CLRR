#!/usr/bin/env bash
# Reproduce all mBART-50 experiments reported in Table 1 and Table 2 of the paper.
# Completed runs (with metrics.json) are automatically skipped.
set -euo pipefail

DATA_DIR="${DATA_DIR:-data_processed/amis_mandarin}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/mbart-50}"
BACKUP_DIR="${BACKUP_DIR:-backups/mbart-50}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-20}"
TRAIN_BS="${PER_DEVICE_TRAIN_BATCH_SIZE:-16}"
EVAL_BS="${PER_DEVICE_EVAL_BATCH_SIZE:-16}"
GRAD_ACC="${GRADIENT_ACCUMULATION_STEPS:-8}"

mkdir -p "$OUTPUT_DIR" "$BACKUP_DIR"

# 1. Full-parameter methods & component ablations (Tables 1 & 2)
FULL_METHODS=(
  "baseline"
  "middle-align"
  "clrr-enc"
  "lsr"
  "clrr-dec-lsr"
  "clrr-enc-lsr"
)

for METHOD in "${FULL_METHODS[@]}"; do
  RUN_NAME="mbart-50-${METHOD}-seed${SEED}"
  if [[ -f "${OUTPUT_DIR}/${RUN_NAME}/metrics.json" ]]; then
    echo "[skip] ${RUN_NAME} already completed"
    continue
  fi
  echo "=== Running mBART-50: ${METHOD} ==="
  python -m amis_rewire.train \
    --model mbart-large-50 \
    --method "$METHOD" \
    --data-dir "$DATA_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --backup-dir "$BACKUP_DIR" \
    --run-name "$RUN_NAME" \
    --seed "$SEED" \
    --num-train-epochs "$EPOCHS" \
    --early-stopping-patience 4 \
    --learning-rate 5e-5 \
    --weight-decay 0.01 \
    --warmup-ratio 0.06 \
    --per-device-train-batch-size "$TRAIN_BS" \
    --per-device-eval-batch-size "$EVAL_BS" \
    --gradient-accumulation-steps "$GRAD_ACC" \
    --rewire-distance 2 \
    --rewire-strength 0.1 \
    --lsr-weight 0.1 \
    --middle-layer-idx 6 \
    --num-beams 4 \
    --length-penalty 1.0 \
    --bf16
done

# 2. PEFT baselines (Table 1)
PEFT_PRESETS=(
  "bitfit"
  "narrow_lora"
  "strong_lora_a"
  "strong_lora_b"
)

for PRESET in "${PEFT_PRESETS[@]}"; do
  RUN_NAME="mbart-50-${PRESET}-seed${SEED}"
  if [[ -f "${OUTPUT_DIR}/${RUN_NAME}/metrics.json" ]]; then
    echo "[skip] ${RUN_NAME} already completed"
    continue
  fi
  echo "=== Running mBART-50 PEFT: ${PRESET} ==="
  python -m peft_baselines.train_peft \
    --preset "$PRESET" \
    --data-dir "$DATA_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --run-name "$RUN_NAME" \
    --seed "$SEED" \
    --num-train-epochs "$EPOCHS" \
    --early-stopping-patience 4 \
    --weight-decay 0.01 \
    --warmup-ratio 0.06 \
    --per-device-train-batch-size "$TRAIN_BS" \
    --per-device-eval-batch-size "$EVAL_BS" \
    --gradient-accumulation-steps "$GRAD_ACC" \
    --num-beams 4 \
    --length-penalty 1.0 \
    --bf16
done

python scripts/summarize_results.py --outputs-dir "$OUTPUT_DIR" --save "${OUTPUT_DIR}/summary.csv"
