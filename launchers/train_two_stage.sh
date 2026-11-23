#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ "$#" -ne 3 ]]; then
  echo "Usage: DATA_DIR=/path/to/data [OUTPUT_ROOT=runs] [NPROC_PER_NODE=4] bash $0 <retro|ceder> <element|element_global> <seed>" >&2
  exit 2
fi

DATASET="$1"
ARCHITECTURE="$2"
SEED="$3"
DATA_DIR="${DATA_DIR:-${PROJECT_ROOT}/dataset}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/runs}"
DRY_RUN="${DRY_RUN:-0}"
SPLIT_CSV="${SPLIT_CSV:-}"
PRECURSOR_ID_JSON="${PRECURSOR_ID_JSON:-}"
VAL_PRECURSOR_ID_JSON="${VAL_PRECURSOR_ID_JSON:-}"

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
CONFIG_DIR="$PROJECT_ROOT/resources/configs/$DATASET/$ARCHITECTURE"
STAGE1_CONFIG="$CONFIG_DIR/stage1/training.json"
STAGE2_CONFIG="$CONFIG_DIR/stage2/training.json"
RUN_ROOT="$OUTPUT_ROOT/$DATASET/$ARCHITECTURE/seed$SEED"

if [[ -n "$SPLIT_CSV" && -z "$PRECURSOR_ID_JSON" ]] || \
  [[ -z "$SPLIT_CSV" && -n "$PRECURSOR_ID_JSON" ]]; then
  echo "SPLIT_CSV and PRECURSOR_ID_JSON must be set together." >&2
  exit 2
fi

required=(
  "$STAGE1_CONFIG" \
  "$STAGE2_CONFIG" \
  "$CONFIG_DIR/stage1/model_config.json" \
  "$CONFIG_DIR/stage1/schedule_config.json" \
  "$CONFIG_DIR/stage1/ema_config.json" \
  "$CONFIG_DIR/stage2/model_config.json" \
  "$CONFIG_DIR/stage2/schedule_config.json" \
  "$CONFIG_DIR/stage2/ema_config.json"
)
if [[ -n "$SPLIT_CSV" ]]; then
  required+=("$SPLIT_CSV" "$PRECURSOR_ID_JSON")
else
  required+=("$DATA_DIR/$DATASET"_split.csv "$DATA_DIR/$DATASET"_precursor_id.json)
fi
if [[ -n "$VAL_PRECURSOR_ID_JSON" ]]; then
  required+=("$VAL_PRECURSOR_ID_JSON")
fi

for required_file in "${required[@]}"; do
  if [[ ! -f "$required_file" ]]; then
    echo "Required file not found: $required_file" >&2
    exit 1
  fi
done

json_value() {
  "$PYTHON_BIN" -c 'import json, sys; value = json.load(open(sys.argv[1], encoding="utf-8")).get(sys.argv[2]); print("" if value is None else str(value).lower() if isinstance(value, bool) else value)' "$1" "$2"
}

NPROC_PER_NODE="${NPROC_PER_NODE:-$(json_value "$STAGE1_CONFIG" world_size)}"
DEVICE="${DEVICE:-$(json_value "$STAGE1_CONFIG" device)}"
if [[ "$OUTPUT_ROOT" != /* ]]; then
  OUTPUT_ROOT="$PROJECT_ROOT/$OUTPUT_ROOT"
  RUN_ROOT="$OUTPUT_ROOT/$DATASET/$ARCHITECTURE/seed$SEED"
fi
if [[ "$DRY_RUN" != "1" ]]; then
  if [[ -e "$RUN_ROOT" ]]; then
    echo "Run output already exists under $RUN_ROOT; choose another OUTPUT_ROOT or seed." >&2
    exit 1
  fi
  mkdir -p "$RUN_ROOT"
  RUN_ROOT="$(cd "$RUN_ROOT" && pwd)"
fi

export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES
fi

append_training_config_args() {
  local training_config="$1"
  local config_stage="$2"
  local result_name="$3"
  local model_config="$CONFIG_DIR/$config_stage/model_config.json"
  local -n result="$result_name"
  local -a fields=(
    "batch_size:--batch-size"
    "val_bs:--val-bs"
    "epochs:--epochs"
    "lr:--lr"
    "lrgamma:--lrgamma"
    "lr_decay_start:--lr-decay-start"
    "warmup:--warmup"
    "weight_decay:--weight-decay"
    "num_workers:--num-workers"
    "max_precursors:--max-precursors"
    "num_steps:--num-steps"
    "num_backward_steps:--num-backward-steps"
    "coeff_ce:--coeff-ce"
    "coeff_vlb:--coeff-vlb"
    "set_loss_mode:--set-loss-mode"
    "grad_clip:--grad-clip"
    "simplified_max_val:--simplified-max-val"
    "save_start:--save-start"
    "save_every:--save-every"
    "eval_every:--eval-every"
    "eval_sample_time:--eval-sample-time"
  )
  local item key option value

  result=(
    --data-dir "$DATA_DIR"
    --dataset "$DATASET"
    --model-config "$model_config"
    --schedule-config "$CONFIG_DIR/$config_stage/schedule_config.json"
    --ema-config "$CONFIG_DIR/$config_stage/ema_config.json"
    --output-dir "$RUN_ROOT"
    --log-name "$(json_value "$training_config" log_name)"
    --seed "$SEED"
    --device "$DEVICE"
  )
  if [[ -n "$SPLIT_CSV" ]]; then
    result+=(--split-csv "$SPLIT_CSV" --precursor-id-json "$PRECURSOR_ID_JSON")
  fi
  local val_precursor_id_json="$VAL_PRECURSOR_ID_JSON"
  if [[ -z "$val_precursor_id_json" ]]; then
    val_precursor_id_json="$(json_value "$training_config" val_precursor_id_json)"
  fi
  if [[ -n "$val_precursor_id_json" ]]; then
    result+=(--val-precursor-id-json "$val_precursor_id_json")
  fi
  for item in "${fields[@]}"; do
    IFS=: read -r key option <<< "$item"
    value="$(json_value "$training_config" "$key")"
    if [[ "$key" == "val_bs" && -n "${VAL_BS:-}" ]]; then
      value="$VAL_BS"
    fi
    if [[ -n "$value" ]]; then
      result+=("$option" "$value")
    fi
  done
  value="$(json_value "$training_config" exact_vlb)"
  if [[ "$value" == "true" ]]; then
    result+=(--exact-vlb)
  fi
  value="$(json_value "$training_config" scilence)"
  if [[ "$value" == "true" ]]; then
    result+=(--scilence)
  fi
  value="$(json_value "$training_config" pin_memory)"
  if [[ "$value" == "true" ]]; then
    result+=(--pin-memory)
  fi
  value="$(json_value "$training_config" marginal_json)"
  if [[ -n "$value" ]]; then
    result+=(--marginal-json "$value")
  fi
}

run_stage() {
  local training_config="$1"
  local config_stage="$2"
  local checkpoint="${3:-}"
  local -a stage_args
  local -a command
  append_training_config_args "$training_config" "$config_stage" stage_args
  if [[ -n "$checkpoint" ]]; then
    stage_args+=(--checkpoint "$checkpoint")
  fi
  echo "Starting $config_stage for $DATASET/$ARCHITECTURE, seed $SEED."
  command=(
    "$PYTHON_BIN" -m torch.distributed.run \
    --nproc_per_node "$NPROC_PER_NODE" \
    scripts/train_usd3_ddp.py \
    "${stage_args[@]}"
  )
  if [[ "$DRY_RUN" == "1" ]]; then
    printf 'DRY_RUN:'
    printf ' %q' "${command[@]}"
    printf '\n'
  else
    "${command[@]}"
  fi
}

cd "$PROJECT_ROOT"
run_stage "$STAGE1_CONFIG" stage1
STAGE1_CHECKPOINT="$RUN_ROOT/$(json_value "$STAGE1_CONFIG" log_name)/best_val_mrr.pt"
if [[ "$DRY_RUN" != "1" && ! -f "$STAGE1_CHECKPOINT" ]]; then
  echo "Stage I completed without the expected checkpoint: $STAGE1_CHECKPOINT" >&2
  exit 1
fi
run_stage "$STAGE2_CONFIG" stage2 "$STAGE1_CHECKPOINT"
if [[ "$DRY_RUN" == "1" ]]; then
  echo "Dry run complete; no training was started."
else
  echo "Two-stage training completed under $RUN_ROOT."
fi
