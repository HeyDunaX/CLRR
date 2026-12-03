#!/usr/bin/env bash
# Reproduce auxiliary mT5-small experiments in Appendix D (Table 5).
# Pass --sweep to additionally run the validation hyperparameter sweeps (Figure 4).
set -euo pipefail

RUN_SWEEP=false
if [[ "${1:-}" == "--sweep" ]]; then
  RUN_SWEEP=true
fi

DATA_DIR="${DATA_DIR:-data_processed/amis_mandarin}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/mt5-small}"
BACKUP_DIR="${BACKUP_DIR:-backups/mt5-small}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-20}"
TRAIN_BS="${PER_DEVICE_TRAIN_BATCH_SIZE:-16}"
EVAL_BS="${PER_DEVICE_EVAL_BATCH_SIZE:-16}"
GRAD_ACC="${GRADIENT_ACCUMULATION_STEPS:-8}"

mkdir -p "$OUTPUT_DIR" "$BACKUP_DIR"

# 1. Table 5: Component ablation and stack placement on mT5-small
METHODS=(
  "baseline"
  "middle-align"
  "clrr-enc"
  "lsr"
  "clrr-enc-lsr"
  "clrr-dec-lsr"
  "clrr-both-lsr"
)

for METHOD in "${METHODS[@]}"; do
  RUN_NAME="mt5-small-${METHOD}-seed${SEED}"
  if [[ -f "${OUTPUT_DIR}/${RUN_NAME}/metrics.json" ]]; then
    echo "[skip] ${RUN_NAME} already completed"
    continue
  fi
  echo "=== Running mT5-small: ${METHOD} ==="
  python -m amis_rewire.train \
    --model mt5-small \
    --method "$METHOD" \
    --data-dir "$DATA_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --backup-dir "$BACKUP_DIR" \
    --run-name "$RUN_NAME" \
    --seed "$SEED" \
    --num-train-epochs "$EPOCHS" \
    --early-stopping-patience 4 \
    --learning-rate 3e-4 \
    --weight-decay 0.01 \
    --warmup-ratio 0.06 \
    --per-device-train-batch-size "$TRAIN_BS" \
    --per-device-eval-batch-size "$EVAL_BS" \
    --gradient-accumulation-steps "$GRAD_ACC" \
    --rewire-distance 2 \
    --rewire-strength 0.1 \
    --lsr-weight 0.1 \
    --middle-layer-idx 4 \
    --num-beams 4 \
    --length-penalty 1.0 \
    --bf16
done

# 2. Optional Figure 4 validation hyperparameter sweeps around defaults (d=2, alpha=0.1, lambda=0.1)
if [[ "$RUN_SWEEP" == "true" ]]; then
  SWEEP_DIR="${OUTPUT_DIR}/sweeps"
  mkdir -p "$SWEEP_DIR"
  run_sweep_point() {
    local d="$1"
    local alpha="$2"
    local lam="$3"
    local run_name="mt5-small-sweep-d${d}-a${alpha}-l${lam}"
    if [[ -f "${SWEEP_DIR}/${run_name}/metrics.json" ]]; then
      echo "[skip] ${run_name} already completed"
      return
    fi
    echo "=== Running mT5-small validation sweep: d=${d}, alpha=${alpha}, lambda=${lam} ==="
    python -m amis_rewire.train \
      --model mt5-small \
      --method clrr-enc-lsr \
      --data-dir "$DATA_DIR" \
      --output-dir "$SWEEP_DIR" \
      --backup-dir "$BACKUP_DIR" \
      --run-name "$run_name" \
      --seed "$SEED" \
      --num-train-epochs "$EPOCHS" \
      --early-stopping-patience 4 \
      --learning-rate 3e-4 \
      --weight-decay 0.01 \
      --warmup-ratio 0.06 \
      --per-device-train-batch-size "$TRAIN_BS" \
      --per-device-eval-batch-size "$EVAL_BS" \
      --gradient-accumulation-steps "$GRAD_ACC" \
      --rewire-distance "$d" \
      --rewire-strength "$alpha" \
      --lsr-weight "$lam" \
      --validation-only \
      --bf16
  }

  for D in 1 2 3 4; do run_sweep_point "$D" "0.1" "0.1"; done
  for ALPHA in 0.05 0.20; do run_sweep_point "2" "$ALPHA" "0.1"; done
  for LAM in 0.05 0.20; do run_sweep_point "2" "0.1" "$LAM"; done
fi

python scripts/summarize_results.py --outputs-dir "$OUTPUT_DIR" --save "${OUTPUT_DIR}/summary.csv"
