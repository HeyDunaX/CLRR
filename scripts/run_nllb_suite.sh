#!/usr/bin/env bash
# Reproduce all 8 NLLB-200 (distilled 600M) experiments reported in Table 1.
# Completed runs (with metrics.json) are automatically skipped.
set -euo pipefail

DATA_DIR="${DATA_DIR:-data_processed/amis_mandarin}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/nllb-200}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-20}"
TRAIN_BS="${PER_DEVICE_TRAIN_BATCH_SIZE:-16}"
EVAL_BS="${PER_DEVICE_EVAL_BATCH_SIZE:-16}"
GRAD_ACC="${GRADIENT_ACCUMULATION_STEPS:-8}"

mkdir -p "$OUTPUT_DIR"

METHODS=(
  "bitfit"
  "lora"
  "strong_lora_a"
  "strong_lora_b"
  "baseline"
  "middle_align"
  "clrr_dec"
  "clrr_enc"
)

for METHOD in "${METHODS[@]}"; do
  RUN_NAME="nllb-200-${METHOD}-seed${SEED}"
  if [[ -f "${OUTPUT_DIR}/${RUN_NAME}/metrics.json" ]]; then
    echo "[skip] ${RUN_NAME} already completed"
    continue
  fi
  echo "=== Running NLLB-200: ${METHOD} ==="
  python -m nllb_suite.train_nllb \
    --method "$METHOD" \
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
    --rewire-distance 2 \
    --rewire-strength 0.1 \
    --lsr-weight 0.1 \
    --middle-layer-idx 6 \
    --num-beams 4 \
    --length-penalty 1.0 \
    --bf16
done

python scripts/summarize_results.py --outputs-dir "$OUTPUT_DIR" --save "${OUTPUT_DIR}/summary.csv"
