#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ "$#" -ne 3 ]]; then
  echo "Usage: DATA_DIR=/path/to/data [INFERENCE_ROOT=inference] bash $0 <retro|ceder> <element|element_global> <seed>" >&2
  exit 2
fi

DATASET="$1"
ARCHITECTURE="$2"
SEED="$3"
DATA_DIR="${DATA_DIR:-${PROJECT_ROOT}/dataset}"
INFERENCE_ROOT="${INFERENCE_ROOT:-${PROJECT_ROOT}/inference}"
case "$DATASET" in
  retro) DEFAULT_BATCH_SIZE=16 ;;
  ceder) DEFAULT_BATCH_SIZE=12 ;;
esac

case "$DATASET" in
  retro|ceder) ;;
  *) echo "Dataset must be retro or ceder." >&2; exit 2 ;;
esac
case "$ARCHITECTURE" in
  element|element_global) ;;
  *) echo "Architecture must be element or element_global." >&2; exit 2 ;;
esac
if [[ ! "$SEED" =~ ^[0-9]+$ ]]; then
  echo "Seed must be a non-negative integer." >&2
  exit 2
fi

DATA_DIR="$(cd "$DATA_DIR" && pwd)"
RESOURCE_DIR="$PROJECT_ROOT/resources"
CONFIG_DIR="$RESOURCE_DIR/configs/$DATASET/$ARCHITECTURE"
CHECKPOINT="$RESOURCE_DIR/ckpts/$DATASET/$ARCHITECTURE/seed$SEED/best_val_mrr.pt"
INFERENCE_CONFIG="$RESOURCE_DIR/configs/inference_standard.json"
OUTPUT_DIR="$INFERENCE_ROOT/$DATASET/$ARCHITECTURE/seed$SEED"

for required in \
  "$DATA_DIR/$DATASET"_split.csv \
  "$DATA_DIR/$DATASET"_precursor_id.json \
  "$CHECKPOINT" \
  "$INFERENCE_CONFIG" \
  "$CONFIG_DIR/stage2/model_config.json" \
  "$CONFIG_DIR/stage2/schedule_config.json" \
  "$CONFIG_DIR/precursor_library/precursor_table.json" \
  "$CONFIG_DIR/precursor_library/marginal_distribution.json"
do
  if [[ ! -f "$required" ]]; then
    echo "Required file not found: $required" >&2
    exit 1
  fi
done

json_value() {
  "$PYTHON_BIN" -c 'import json, sys; value = json.load(open(sys.argv[1], encoding="utf-8"))[sys.argv[2]]; print("" if value is None else str(value).lower() if isinstance(value, bool) else value)' "$1" "$2"
}

OUTPUT_DIR="$(mkdir -p "$OUTPUT_DIR" && cd "$OUTPUT_DIR" && pwd)"
if [[ -e "$OUTPUT_DIR/samples.jsonl" || -e "$OUTPUT_DIR/metrics.json" ]]; then
  echo "Inference output already exists under $OUTPUT_DIR; choose another INFERENCE_ROOT." >&2
  exit 1
fi

export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$PROJECT_ROOT"
"$PYTHON_BIN" scripts/infer_usd3.py \
  --checkpoint "$CHECKPOINT" \
  --model-config "$CONFIG_DIR/stage2/model_config.json" \
  --schedule-config "$CONFIG_DIR/stage2/schedule_config.json" \
  --inference-params-dir "$CONFIG_DIR/precursor_library" \
  --data-dir "$DATA_DIR" \
  --dataset "$DATASET" \
  --split "$(json_value "$INFERENCE_CONFIG" split)" \
  --output-path "$OUTPUT_DIR/samples.jsonl" \
  --metrics-path "$OUTPUT_DIR/metrics.json" \
  --batch-size "${BATCH_SIZE:-$DEFAULT_BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS:-0}" \
  --max-precursors 5 \
  --num-steps "$(json_value "$INFERENCE_CONFIG" training_diffusion_steps)" \
  --num-backward-steps "$(json_value "$INFERENCE_CONFIG" reverse_steps)" \
  --sample-times "$(json_value "$INFERENCE_CONFIG" samples_per_target)" \
  --store-gap "$(json_value "$INFERENCE_CONFIG" storage_gap)" \
  --topk "$(json_value "$INFERENCE_CONFIG" stored_top_k)" \
  --device "${DEVICE:-cuda}"
echo "Inference completed under $OUTPUT_DIR."
