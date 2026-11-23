#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ "$#" -ne 1 ]]; then
  echo "Usage: DATA_DIR=/path/to/original/retro [INFERENCE_ROOT=inference/remove75] bash $0 <seed>" >&2
  exit 2
fi

SEED="$1"
if [[ ! "$SEED" =~ ^[0-9]+$ ]]; then
  echo "Seed must be a non-negative integer." >&2
  exit 2
fi

DATA_DIR="${DATA_DIR:-$PROJECT_ROOT/dataset}"
DATA_DIR="$(cd "$DATA_DIR" && pwd)"
RESOURCE_DIR="$PROJECT_ROOT/resources"
CHECKPOINT="$RESOURCE_DIR/ckpts/remove75/retro/element/seed$SEED/best_val_mrr.pt"
MODEL_CONFIG="$RESOURCE_DIR/configs/retro/element/stage2/model_config.json"
INFERENCE_PARAMS_DIR="$RESOURCE_DIR/configs/retro/element/precursor_library"
INFERENCE_ROOT="${INFERENCE_ROOT:-$PROJECT_ROOT/inference/remove75}"
OUTPUT_DIR="$INFERENCE_ROOT/retro/element/seed$SEED"
DRY_RUN="${DRY_RUN:-0}"

if [[ "$INFERENCE_ROOT" != /* ]]; then
  INFERENCE_ROOT="$PROJECT_ROOT/$INFERENCE_ROOT"
  OUTPUT_DIR="$INFERENCE_ROOT/retro/element/seed$SEED"
fi

for required in \
  "$DATA_DIR/retro_split.csv" \
  "$DATA_DIR/retro_precursor_id.json" \
  "$CHECKPOINT" \
  "$MODEL_CONFIG" \
  "$INFERENCE_PARAMS_DIR/precursor_table.json" \
  "$INFERENCE_PARAMS_DIR/marginal_distribution.json"
do
  if [[ ! -f "$required" ]]; then
    echo "Required file not found: $required" >&2
    exit 1
  fi
done

if [[ "$DRY_RUN" != "1" ]]; then
  mkdir -p "$OUTPUT_DIR"
  OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"
  if [[ -e "$OUTPUT_DIR/samples.jsonl" || -e "$OUTPUT_DIR/metrics.json" ]]; then
    echo "Inference output already exists under $OUTPUT_DIR; choose another INFERENCE_ROOT." >&2
    exit 1
  fi
fi

export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
command=(
  "$PYTHON_BIN" scripts/infer_usd3.py
  --checkpoint "$CHECKPOINT"
  --model-config "$MODEL_CONFIG"
  --inference-params-dir "$INFERENCE_PARAMS_DIR"
  --data-dir "$DATA_DIR"
  --dataset retro
  --split test
  --output-path "$OUTPUT_DIR/samples.jsonl"
  --metrics-path "$OUTPUT_DIR/metrics.json"
  --batch-size "${BATCH_SIZE:-15}"
  --num-workers "${NUM_WORKERS:-0}"
  --max-precursors 5
  --num-steps 1000
  --num-backward-steps 100
  --sample-times 500
  --store-gap 100
  --topk 20
  --device "${DEVICE:-cuda}"
)

cd "$PROJECT_ROOT"
if [[ "$DRY_RUN" == "1" ]]; then
  printf 'DRY_RUN:'
  printf ' %q' "${command[@]}"
  printf '\nNo inference was started.\n'
else
  "${command[@]}"
  echo "Inference completed under $OUTPUT_DIR."
fi
